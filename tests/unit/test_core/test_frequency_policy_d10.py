"""Off-grid frequency policy (owner decision D10, queue rows 84 and 141).

Every path that reads a sampled spectrum or cube at a requested frequency uses
one RadioSim match rule (absolute, 1 Hz by default, user-settable) and refuses
off-grid and out-of-band requests; resampling is a separate, explicit
operation with a stated rule. Oracles are closed forms, hand arithmetic or
pyradiosky's own ``SkyModel.at_frequencies`` (the rule pyuvsim applies to a
``subband`` file), never a second call of the code under test.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import astropy.units as u
import numpy as np
import pytest
from astropy.coordinates import Latitude, Longitude, SkyCoord
from astropy.io import fits

from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky import (
    SkyModel,
    materialize_point_sources_model,
    prepare_sky_model,
    resample_sky_frequencies,
)
from radiosim.core.sky.containers.healpix import HealpixData
from radiosim.core.sky.containers.point import (
    PointPiecewiseSpectrum,
    PointPolarization,
    PointPolarizationTable,
    PointSourceData,
    PointSpectrum,
)
from radiosim.core.sky.io.serialization import load_skyh5, save_skyh5
from radiosim.core.sky.loaders.fits import load_fits_image
from radiosim.core.sky.loaders.pyradiosky import load_pyradiosky_file
from radiosim.core.sky.loaders.skyh5_multifile import load_skyh5_multifile
from radiosim.core.sky.operations.frequency_grid import resample_frequency_planes
from radiosim.core.sky.support.frequencies import OffGridFrequencyError
from radiosim.io.config import RadioSimConfig

pyradiosky = pytest.importorskip("pyradiosky")

P = PrecisionConfig.double()
EPS = float(np.finfo(np.float64).eps)
K_B = 1.380649e-23
C = 299792458.0


def _healpix_sky(freqs: np.ndarray, *, beta: float = -2.5) -> SkyModel:
    nside = 1
    npix = 12
    base = 1000.0 + np.arange(npix, dtype=np.float64)
    maps = np.stack([base * (f / 100e6) ** beta for f in freqs])
    return SkyModel(
        healpix=HealpixData(maps=maps, frequencies=freqs, nside=nside),
        model_name="cube",
        brightness_conversion="rayleigh-jeans",
        precision=P,
    )


def _point_sky(
    spectrum_freqs: np.ndarray, flux: np.ndarray, *, name: str = "pts"
) -> SkyModel:
    n = flux.shape[1]
    point = PointSourceData(
        ra_rad=np.linspace(0.1, 0.2, n),
        dec_rad=np.full(n, -0.5),
        flux=flux[0].copy(),
        spectral_index=np.zeros(n),
        stokes_q=np.zeros(n),
        stokes_u=np.zeros(n),
        stokes_v=np.zeros(n),
        ref_freq=np.full(n, spectrum_freqs[0]),
        spectrum=PointSpectrum(flux=flux, frequencies=spectrum_freqs),
    )
    return SkyModel(point=point, model_name=name, precision=P)


# =============================================================================
# The match rule on the solver paths
# =============================================================================


class TestHealpixToPointMislabel:
    """Major 10: a map channel was converted and labelled at another frequency."""

    def test_off_grid_request_is_refused(self):
        sky = _healpix_sky(np.array([100e6, 200e6]))
        for frequency in (150e6, 151e6, 100e6 + 50e3):
            with pytest.raises(OffGridFrequencyError, match="matches no channel"):
                materialize_point_sources_model(sky, frequency=frequency, lossy=True)

    def test_matched_channel_converts_at_its_own_frequency(self):
        freqs = np.array([100e6, 200e6])
        sky = _healpix_sky(freqs)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = materialize_point_sources_model(
                sky, frequency=100e6 + 0.5, lossy=True
            )
        point = out.point
        assert point is not None
        # The label is the channel's own frequency, not the request.
        np.testing.assert_array_equal(point.ref_freq, np.full(point.n_sources, 100e6))
        # Rayleigh-Jeans Jy of channel 0 at 100 MHz (hand formula).
        omega = 4 * np.pi / 12
        expected = 2 * K_B * sky.healpix.maps[0] * (100e6 / C) ** 2 * omega / 1e-26
        np.testing.assert_allclose(
            np.sort(point.flux), np.sort(expected), rtol=4 * EPS, atol=0.0
        )


class TestHybridPathGridCheck:
    def test_hybrid_combine_refuses_an_off_grid_cube(self):
        cube = _healpix_sky(np.array([100e6, 200e6]))
        points = _point_sky(np.array([100e6, 200e6]), np.array([[1.0], [0.5]]))
        with pytest.raises(OffGridFrequencyError, match="140000000"):
            prepare_sky_model(
                [points, cube],
                frequencies=np.array([140e6, 160e6]),
                mixed_model_policy="allow",
                assume_disjoint=True,
            )

    def test_hybrid_combine_puts_matching_cube_on_the_requested_grid(self):
        cube = _healpix_sky(np.array([100e6, 150e6, 200e6]))
        points = _point_sky(
            np.array([100e6, 150e6, 200e6]), np.array([[1.0], [0.7], [0.5]])
        )
        requested = np.array([100e6 + 0.25, 200e6 - 1.0])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            hybrid = prepare_sky_model(
                [points, cube],
                frequencies=requested,
                mixed_model_policy="allow",
                assume_disjoint=True,
            )
        assert hybrid.healpix is not None and hybrid.point is not None
        np.testing.assert_array_equal(hybrid.healpix.frequencies, requested)
        np.testing.assert_array_equal(
            hybrid.healpix.maps,
            cube.healpix.maps[[0, 2]],  # type: ignore[union-attr]
        )
        spectrum = hybrid.point.spectrum
        assert spectrum is not None
        np.testing.assert_array_equal(spectrum.frequencies, requested)
        np.testing.assert_array_equal(spectrum.flux, [[1.0], [0.5]])

    def test_tolerance_is_user_settable_and_absolute(self):
        cube = _healpix_sky(np.array([100e6, 200e6]))
        requested = np.array([100e6 + 5.0])
        with pytest.raises(OffGridFrequencyError, match="within 1 Hz"):
            prepare_sky_model([cube], frequencies=requested)
        loose = prepare_sky_model(
            [cube], frequencies=requested, frequency_match_tolerance_hz=5.0
        )
        np.testing.assert_array_equal(loose.healpix.frequencies, requested)  # type: ignore[union-attr]
        with pytest.raises(OffGridFrequencyError, match="within 0 Hz"):
            prepare_sky_model(
                [cube],
                frequencies=np.array([100e6 + 1e-6]),
                frequency_match_tolerance_hz=0.0,
            )


# =============================================================================
# The explicit resampling operation
# =============================================================================


class TestResamplingRules:
    def test_loglog_follows_a_power_law_exactly(self):
        source = np.array([100e6, 150e6, 200e6, 300e6])
        values = (10.0 * (source / 100e6) ** -0.7)[:, None]
        target = np.array([120e6, 170e6, 250e6, 299e6])
        got = resample_frequency_planes(values, source, target, rule="loglog")[:, 0]
        expected = 10.0 * (target / 100e6) ** -0.7
        np.testing.assert_allclose(got, expected, rtol=16 * EPS, atol=0.0)

    def test_loglog_is_linear_where_a_value_is_not_positive(self):
        source = np.array([100e6, 200e6])
        values = np.array([[-1.0, 0.0, 2.0], [3.0, 4.0, 8.0]])
        got = resample_frequency_planes(
            values, source, np.array([125e6]), rule="loglog"
        )[0]
        # Hand arithmetic: a quarter of the way along, linear for the first
        # two columns; log-log for the third, 2 * 4 ** (log 1.25 / log 2).
        assert got[0] == -1.0 + 4.0 * 0.25
        assert got[1] == 0.0 + 4.0 * 0.25
        np.testing.assert_allclose(
            got[2], 2.0 * 4.0 ** (np.log(1.25) / np.log(2.0)), rtol=8 * EPS
        )

    def test_nearest_ties_to_the_lower_sample(self):
        source = np.array([100e6, 200e6])
        values = np.array([[1.0], [2.0]])
        got = resample_frequency_planes(
            values, source, np.array([149e6, 150e6, 151e6]), rule="nearest"
        )[:, 0]
        np.testing.assert_array_equal(got, [1.0, 1.0, 2.0])

    def test_cubic_needs_four_samples(self):
        with pytest.raises(ValueError, match="at least 4 samples"):
            resample_frequency_planes(
                np.ones((3, 1)),
                np.array([1e8, 2e8, 3e8]),
                np.array([1.5e8]),
                rule="cubic",
            )

    @pytest.mark.parametrize("rule", ["cubic", "loglog", "nearest"])
    def test_out_of_band_needs_extrapolation(self, rule):
        source = np.array([100e6, 150e6, 200e6, 250e6])
        values = (source / 100e6)[:, None] ** -1.0
        with pytest.raises(OffGridFrequencyError, match="outside the sampled band"):
            resample_frequency_planes(values, source, np.array([260e6]), rule=rule)
        out = resample_frequency_planes(
            values, source, np.array([260e6]), rule=rule, extrapolate=True
        )
        assert np.isfinite(out).all()

    def test_loglog_extrapolates_with_the_edge_pair(self):
        source = np.array([100e6, 200e6])
        values = np.array([[4.0], [1.0]])  # slope -2 in log-log
        got = resample_frequency_planes(
            values, source, np.array([400e6]), rule="loglog", extrapolate=True
        )[0, 0]
        np.testing.assert_allclose(got, 0.25, rtol=8 * EPS)

    def test_no_default_rule(self):
        sky = _healpix_sky(np.array([100e6, 200e6]))
        with pytest.raises(ValueError, match="There is no default rule"):
            resample_sky_frequencies(sky, [150e6], rule=None)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="one of cubic, loglog, nearest"):
            resample_sky_frequencies(sky, [150e6], rule="linear")

    def test_resampling_is_recorded_in_provenance(self):
        sky = _healpix_sky(np.array([100e6, 200e6]))
        out = resample_sky_frequencies(sky, [150e6], rule="loglog", label="cube.fits")
        conventions = set(out.provenance.reader_conventions)
        assert ("cube.fits", "frequency_resampling", "loglog") in conventions
        assert ("cube.fits", "frequency_extrapolation", "false") in conventions
        # beta = -2.5 cube: log-log is exact for a power law.
        np.testing.assert_allclose(
            out.healpix.maps[0],  # type: ignore[union-attr]
            (1000.0 + np.arange(12)) * 1.5**-2.5,
            rtol=16 * EPS,
        )

    def test_cubic_matches_pyradiosky_subband(self):
        """The ``cubic`` rule is pyradiosky's subband interpolation."""
        rng = np.random.default_rng(84)
        source = np.array([100e6, 120e6, 150e6, 170e6, 200e6])
        stokes = np.zeros((4, source.size, 6))
        stokes[0] = rng.uniform(1.0, 10.0, (source.size, 6))
        stokes[1] = rng.uniform(-1.0, 1.0, (source.size, 6))
        target = np.array([105e6, 133.3e6, 161e6, 199e6])
        psky = pyradiosky.SkyModel(
            name=[f"s{i}" for i in range(6)],
            skycoord=SkyCoord(
                ra=Longitude(np.linspace(1, 6, 6), unit="deg"),
                dec=Latitude(np.full(6, -30.0), unit="deg"),
                frame="icrs",
            ),
            stokes=stokes * u.Jy,
            spectral_type="subband",
            freq_array=source * u.Hz,
            freq_edge_array=np.stack([source - 1e6, source + 1e6]) * u.Hz,
        )
        reference = psky.at_frequencies(target * u.Hz, inplace=False).stokes.value
        got = resample_frequency_planes(stokes[0], source, target, rule="cubic")
        np.testing.assert_allclose(got, reference[0], rtol=4 * EPS, atol=0.0)


# =============================================================================
# Loaders
# =============================================================================


def _write_point_file(
    path: Path, spectral_type: str, freqs: np.ndarray, flux: np.ndarray
) -> None:
    n = flux.shape[1]
    stokes = np.zeros((4, freqs.size, n))
    stokes[0] = flux
    pyradiosky.SkyModel(
        name=[f"s{i}" for i in range(n)],
        skycoord=SkyCoord(
            ra=Longitude(np.linspace(10, 20, n), unit="deg"),
            dec=Latitude(np.full(n, -30.0), unit="deg"),
            frame="icrs",
        ),
        stokes=stokes * u.Jy,
        spectral_type=spectral_type,
        freq_array=freqs * u.Hz,
    ).write_skyh5(str(path), clobber=True)


def _write_healpix_file(path: Path, freqs: np.ndarray, beta: float = -2.5) -> None:
    npix = 12
    stokes = np.zeros((4, freqs.size, npix))
    stokes[0] = (1000.0 + np.arange(npix))[None, :] * (freqs[:, None] / 100e6) ** beta
    pyradiosky.SkyModel(
        component_type="healpix",
        nside=1,
        hpx_order="ring",
        hpx_inds=np.arange(npix),
        spectral_type="full",
        freq_array=freqs * u.Hz,
        stokes=stokes * u.K,
        frame="icrs",
    ).write_skyh5(str(path), clobber=True)


FILE_FREQS = np.array([100e6, 150e6, 200e6, 250e6])
FILE_FLUX = np.array([[10.0, 4.0], [7.0, 3.0], [5.0, 2.5], [4.0, 2.0]])


class TestPyradioskyFile:
    def test_full_point_file_refuses_off_grid(self, tmp_path):
        path = tmp_path / "full.skyh5"
        _write_point_file(path, "full", FILE_FREQS, FILE_FLUX)
        with pytest.raises(OffGridFrequencyError, match="140000000"):
            load_pyradiosky_file(str(path), precision=P, frequencies=[140e6])

    def test_full_point_file_keeps_the_matching_channels(self, tmp_path):
        path = tmp_path / "full.skyh5"
        _write_point_file(path, "full", FILE_FREQS, FILE_FLUX)
        requested = np.array([100e6, 200e6 + 0.5])
        sky = load_pyradiosky_file(str(path), precision=P, frequencies=requested)
        spectrum = sky.point.spectrum  # type: ignore[union-attr]
        assert spectrum is not None
        np.testing.assert_array_equal(spectrum.frequencies, requested)
        np.testing.assert_array_equal(spectrum.flux, FILE_FLUX[[0, 2]])

    def test_subband_point_file_uses_pyradiosky_cubic(self, tmp_path):
        path = tmp_path / "subband.skyh5"
        _write_point_file(path, "subband", FILE_FREQS, FILE_FLUX)
        requested = np.array([120e6, 180e6, 240e6])
        sky = load_pyradiosky_file(str(path), precision=P, frequencies=requested)
        psky = pyradiosky.SkyModel.from_file(str(path))
        reference = psky.at_frequencies(requested * u.Hz, inplace=False).stokes.value
        spectrum = sky.point.spectrum  # type: ignore[union-attr]
        assert spectrum is not None
        np.testing.assert_allclose(spectrum.flux, reference[0], rtol=4 * EPS, atol=0.0)
        label = "pyradiosky_file:subband.skyh5"
        assert (label, "frequency_resampling", "cubic") in (
            sky.provenance.reader_conventions
        )
        with pytest.raises(OffGridFrequencyError, match="outside the sampled band"):
            load_pyradiosky_file(str(path), precision=P, frequencies=[260e6])

    def test_full_healpix_file_has_no_relative_slack(self, tmp_path):
        path = tmp_path / "cube.skyh5"
        _write_healpix_file(path, FILE_FREQS)
        # pyradiosky's own match accepts 900 Hz at 100 MHz (rtol 1e-5).
        with pytest.raises(OffGridFrequencyError, match="within 1 Hz"):
            load_pyradiosky_file(str(path), precision=P, frequencies=[100e6 + 900.0])
        sky = load_pyradiosky_file(
            str(path), precision=P, frequencies=[150e6 - 0.5, 250e6]
        )
        np.testing.assert_array_equal(sky.healpix.frequencies, [150e6 - 0.5, 250e6])  # type: ignore[union-attr]

    def test_declared_resampling_on_a_full_cube(self, tmp_path):
        path = tmp_path / "cube.skyh5"
        _write_healpix_file(path, FILE_FREQS)
        sky = load_pyradiosky_file(
            str(path),
            precision=P,
            frequencies=[125e6, 300e6],
            frequency_resampling="loglog",
            frequency_extrapolation=True,
        )
        expected = (1000.0 + np.arange(12))[None, :] * (
            np.array([125e6, 300e6])[:, None] / 100e6
        ) ** -2.5
        np.testing.assert_allclose(sky.healpix.maps, expected, rtol=64 * EPS)  # type: ignore[union-attr]
        assert (
            "pyradiosky_file:cube.skyh5",
            "frequency_extrapolation",
            "true",
        ) in sky.provenance.reader_conventions

    def test_resampling_refused_without_a_sampled_spectrum(self, tmp_path):
        path = tmp_path / "flat.skyh5"
        _write_point_file(path, "flat", np.array([100e6]), np.array([[1.0, 2.0]]))
        with pytest.raises(ValueError, match="no sampled"):
            load_pyradiosky_file(
                str(path),
                precision=P,
                frequencies=[150e6],
                frequency_resampling="cubic",
            )


def _native_point() -> PointSourceData:
    piecewise = PointPiecewiseSpectrum.from_rows(
        [[100e6, 300e6], [], []],
        [[-0.5, -0.8, -1.2], [], []],
        lower_bound_hz=[50e6, np.nan, np.nan],
        upper_bound_hz=[1e9, 600e6, np.nan],
    )
    table = PointPolarizationTable.from_rows(
        [[], [60e6, 200e6, 400e6], []],
        [[], [0.1, 0.3, -0.2], []],
        [[], [0.0, 0.02, 0.1], []],
        [[], [0.0, 0.05, 0.01], []],
        ["", "intrinsic", ""],
    )
    return PointSourceData(
        ra_rad=np.array([0.1, 0.2, 0.3]),
        dec_rad=np.array([-0.5, -0.4, -0.3]),
        flux=np.array([2.0, 1.0, 0.01]),
        spectral_index=np.array([-0.8, -0.7, -0.7]),
        stokes_q=np.array([0.3, 0.0, 0.0]),
        stokes_u=np.array([-0.2, 0.0, 0.0]),
        stokes_v=np.array([0.05, 0.0, 0.0]),
        ref_freq=np.array([150e6, 150e6, 150e6]),
        piecewise=piecewise,
        polarization_table=table,
        polarization=PointPolarization(rotation_measure=np.array([3.0, 1.5, 0.0])),
    )


class TestNativeSkyh5ThroughPyradioskyFile:
    """Row 141: ``pyradiosky_file`` used to drop ``radiosim_point_spectrum``."""

    def _save(self, tmp_path) -> tuple[str, PointSourceData]:
        path = str(tmp_path / "native.skyh5")
        point = _native_point()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            save_skyh5(SkyModel(point=point, precision=P), path)
        return path, point

    def test_same_payload_as_load_skyh5(self, tmp_path):
        path, point = self._save(tmp_path)
        via_skyh5 = load_skyh5(path, precision=P).point
        via_pyradiosky = load_pyradiosky_file(path, precision=P).point
        assert via_skyh5 is not None and via_pyradiosky is not None
        assert via_pyradiosky.piecewise == point.piecewise
        assert via_pyradiosky.polarization_table == point.polarization_table
        assert via_pyradiosky.polarization == point.polarization
        assert via_pyradiosky.piecewise == via_skyh5.piecewise
        assert via_pyradiosky.polarization_table == via_skyh5.polarization_table

    def test_rows_cut_by_the_flux_limit_keep_their_blocks(self, tmp_path):
        path, point = self._save(tmp_path)
        kept = load_pyradiosky_file(path, precision=P, flux_limit=0.5).point
        assert kept is not None and kept.n_sources == 2
        assert kept.piecewise is not None and kept.polarization_table is not None
        np.testing.assert_array_equal(
            kept.piecewise.break_frequencies[:, :2],
            point.piecewise.break_frequencies[:2, :2],  # type: ignore[union-attr]
        )
        assert kept.polarization_table.faraday_rotation.tolist() == ["", "intrinsic"]
        np.testing.assert_array_equal(
            kept.polarization.rotation_measure,  # type: ignore[union-attr]
            [3.0, 1.5],
        )


def _write_fits(
    path: Path, data: np.ndarray, *, freqs: np.ndarray | None, bunit: str = "Jy/pixel"
) -> str:
    hdu = fits.PrimaryHDU(data)
    h = hdu.header
    h["CTYPE1"] = "RA---SIN"
    h["CTYPE2"] = "DEC--SIN"
    h["CRVAL1"] = 30.0
    h["CRVAL2"] = -30.0
    h["CRPIX1"] = 2.0
    h["CRPIX2"] = 2.0
    h["CDELT1"] = -0.1
    h["CDELT2"] = 0.1
    if freqs is not None:
        h["CTYPE3"] = "FREQ"
        h["CRVAL3"] = float(freqs[0])
        h["CRPIX3"] = 1.0
        h["CDELT3"] = float(freqs[1] - freqs[0])
        h["CUNIT3"] = "Hz"
    else:
        h["RESTFRQ"] = 100e6
    h["BUNIT"] = bunit
    hdu.writeto(path)
    return str(path)


class TestFitsImage:
    def test_two_dimensional_image_needs_a_stated_spectrum(self, tmp_path):
        path = _write_fits(tmp_path / "img.fits", np.full((3, 3), 2.0), freqs=None)
        with pytest.raises(ValueError, match="state its spectrum with image_spectrum"):
            load_fits_image(
                path,
                representation="point_sources",
                frequencies=np.array([100e6, 200e6]),
                precision=P,
            )
        single = load_fits_image(
            path,
            representation="point_sources",
            frequencies=np.array([150e6]),
            precision=P,
        )
        np.testing.assert_array_equal(single.point.spectrum.frequencies, [150e6])  # type: ignore[union-attr]

    def test_flat_and_power_law_statements(self, tmp_path):
        path = _write_fits(tmp_path / "img.fits", np.full((3, 3), 2.0), freqs=None)
        freqs = np.array([100e6, 200e6])
        flat = load_fits_image(
            path,
            representation="point_sources",
            frequencies=freqs,
            image_spectrum="flat",
            precision=P,
        )
        np.testing.assert_array_equal(flat.point.spectrum.flux, np.full((2, 9), 2.0))  # type: ignore[union-attr]
        power = load_fits_image(
            path,
            representation="point_sources",
            frequencies=freqs,
            image_spectrum="power_law",
            image_frequency_hz=100e6,
            image_spectral_index=-0.5,
            precision=P,
        )
        expected = 2.0 * (freqs / 100e6) ** -0.5
        np.testing.assert_allclose(
            power.point.spectrum.flux,  # type: ignore[union-attr]
            np.repeat(expected[:, None], 9, axis=1),
            rtol=EPS,
        )

    def test_cube_frequencies_select_planes_and_refuse_off_grid(self, tmp_path):
        planes = np.stack([np.full((3, 3), v) for v in (1.0, 2.0, 3.0, 4.0)])
        path = _write_fits(
            tmp_path / "cube.fits", planes, freqs=np.array([100e6, 110e6, 120e6, 130e6])
        )
        sky = load_fits_image(
            path,
            representation="point_sources",
            frequencies=np.array([110e6, 130e6]),
            precision=P,
        )
        spectrum = sky.point.spectrum  # type: ignore[union-attr]
        np.testing.assert_array_equal(spectrum.frequencies, [110e6, 130e6])
        np.testing.assert_array_equal(
            spectrum.flux, np.stack([np.full(9, 2.0), np.full(9, 4.0)])
        )
        with pytest.raises(OffGridFrequencyError, match="115000000"):
            load_fits_image(
                path,
                representation="point_sources",
                frequencies=np.array([115e6]),
                precision=P,
            )
        with pytest.raises(ValueError, match="apply only to a 2-D image"):
            load_fits_image(
                path,
                representation="point_sources",
                frequencies=np.array([110e6]),
                image_spectrum="flat",
                precision=P,
            )
        nearest = load_fits_image(
            path,
            representation="point_sources",
            frequencies=np.array([114e6]),
            frequency_resampling="nearest",
            precision=P,
        )
        np.testing.assert_array_equal(nearest.point.spectrum.flux, np.full((1, 9), 2.0))  # type: ignore[union-attr]


def _write_single(path: Path, freq_hz: float) -> str:
    stokes = np.zeros((4, 1, 12))
    stokes[0, 0] = 1.0 + freq_hz * 1e-9
    pyradiosky.SkyModel(
        component_type="healpix",
        nside=1,
        hpx_order="ring",
        hpx_inds=np.arange(12),
        spectral_type="full",
        freq_array=np.array([freq_hz]) * u.Hz,
        stokes=stokes * u.K,
        frame="icrs",
    ).write_skyh5(str(path), clobber=True)
    return str(path)


class TestSkyh5Multifile:
    def test_no_relative_slack_and_extra_channels_allowed(self, tmp_path):
        files = [
            _write_single(tmp_path / f"f{i}.skyh5", f)
            for i, f in enumerate((100e6, 110e6, 120e6))
        ]
        with pytest.raises(OffGridFrequencyError, match="within 1 Hz"):
            load_skyh5_multifile(
                filenames=files,
                frequencies=[100e6 + 900.0, 110e6, 120e6],
                precision=P,
            )
        sky = load_skyh5_multifile(filenames=files, frequencies=[110e6], precision=P)
        np.testing.assert_array_equal(sky.healpix.frequencies, [110e6])  # type: ignore[union-attr]
        np.testing.assert_array_equal(sky.healpix.maps, np.full((1, 12), 1.0 + 0.11))  # type: ignore[union-attr]


# =============================================================================
# Configuration
# =============================================================================


class TestConfiguration:
    def _sources(self, **fields: Any) -> list[dict[str, Any]]:
        return [{"kind": "pyradiosky_file", "filename": "sky.skyh5", **fields}]

    def test_extrapolation_needs_a_rule(self, tmp_path):
        from radiosim.io.config import RadioSimConfig
        from tests.fixtures.configs import valid_config_mapping

        mapping = valid_config_mapping(
            tmp_path, sky_sources=self._sources(frequency_extrapolation=True)
        )
        with pytest.raises(ValueError, match="needs frequency_resampling"):
            RadioSimConfig.model_validate(mapping)

    def test_tolerance_is_validated_and_resolved(self, tmp_path):
        from radiosim.io.config import RadioSimConfig
        from tests.fixtures.configs import resolved_config, valid_config_mapping

        mapping = valid_config_mapping(tmp_path)
        mapping["sky_model"]["frequency_match_tolerance_hz"] = -1.0
        with pytest.raises(ValueError, match="frequency_match_tolerance_hz"):
            RadioSimConfig.model_validate(mapping)
        resolved = resolved_config(
            tmp_path, sky_model={"frequency_match_tolerance_hz": 0.25}
        )
        assert resolved.runtime.sky_model.frequency_match_tolerance_hz == 0.25

    def test_fits_power_law_needs_its_fields(self, tmp_path):
        from radiosim.io.config import RadioSimConfig
        from tests.fixtures.configs import valid_config_mapping

        mapping = valid_config_mapping(
            tmp_path,
            sky_sources=[
                {
                    "kind": "fits_image",
                    "filename": "img.fits",
                    "representation": "point_sources",
                    "image_spectrum": "power_law",
                    "image_frequency_hz": 1e8,
                }
            ],
        )
        with pytest.raises(ValueError, match="image_spectral_index"):
            RadioSimConfig.model_validate(mapping)


class TestYamlRoute:
    """``frequency_resampling`` on a source entry reaches the solver (D10.10)."""

    def _config(self, tmp_path: Path, **source: Any) -> dict[str, Any]:
        from tests.fixtures.configs import valid_config_mapping

        path = tmp_path / "table.skyh5"
        # Samples at 99.5, 101.5, 103.5 and 105.5 MHz; the run observes 100,
        # 101 and 102 MHz, none of which is a sample.
        freqs = np.array([99.5e6, 101.5e6, 103.5e6, 105.5e6])
        flux = (8.0 * (freqs / 100e6) ** -0.7)[:, None]
        _write_point_file(path, "full", freqs, flux)
        return valid_config_mapping(
            tmp_path,
            sky_sources=[{"kind": "pyradiosky_file", "filename": str(path), **source}],
        )

    def test_off_grid_table_is_refused_at_setup(self, tmp_path):
        from radiosim.api import Simulator

        sim = Simulator.from_config(
            RadioSimConfig.model_validate(self._config(tmp_path))
        )
        from radiosim.core.sky.operations.parallel import SkyLoadAggregateError

        # The loader's OffGridFrequencyError, reported by the strict loader.
        with pytest.raises(
            SkyLoadAggregateError,
            match=r"match no channel within 1 Hz: \[100000000, 101000000, 102000000\]",
        ):
            sim.setup()

    def test_declared_loglog_resampling_runs_and_is_recorded(self, tmp_path):
        from radiosim.api import Simulator

        sim = Simulator.from_config(
            RadioSimConfig.model_validate(
                self._config(
                    tmp_path,
                    frequency_resampling="loglog",
                    frequency_extrapolation=True,
                )
            )
        )
        sim.setup()
        sky = sim.build_solve_request().sky_model
        spectrum = sky.point.spectrum  # type: ignore[union-attr]
        assert spectrum is not None
        obs = np.array([100e6, 101e6, 102e6])
        np.testing.assert_array_equal(spectrum.frequencies, obs)
        np.testing.assert_allclose(
            spectrum.flux[:, 0], 8.0 * (obs / 100e6) ** -0.7, rtol=16 * EPS
        )
        assert (
            "pyradiosky_file:table.skyh5",
            "frequency_resampling",
            "loglog",
        ) in sky.provenance.reader_conventions


class TestNoSilentNearestChannel:
    """Review B1: three lookups still took the nearest channel without a word."""

    CHANNELS = np.array([100e6, 150e6, 200e6])

    def _arrays(self, frequency: float, freq_index: int | None = None):
        from radiosim.core.sky.operations.convert import healpix_map_to_point_arrays

        npix = 12
        q_planes = np.stack([np.full(npix, v) for v in (1.0, 2.0, 3.0)])
        return healpix_map_to_point_arrays(
            np.full(npix, 10.0),
            frequency,
            "rayleigh-jeans",
            healpix_q_maps=q_planes,
            healpix_u_maps=np.zeros_like(q_planes),
            observation_frequencies=self.CHANNELS,
            freq_index=freq_index,
            warn=False,
        )

    def test_healpix_map_to_point_arrays_refuses_off_grid(self):
        for frequency in (170e6, 400e6):
            with pytest.raises(OffGridFrequencyError, match="matches no channel"):
                self._arrays(frequency)
        with pytest.raises(OffGridFrequencyError, match="its own frequency"):
            self._arrays(150e6, freq_index=0)
        arrays = self._arrays(150e6)
        # Rayleigh-Jeans Jy of the 2 K plane at 150 MHz (hand formula).
        expected = 2 * K_B * 2.0 * (150e6 / C) ** 2 * (4 * np.pi / 12) / 1e-26
        np.testing.assert_allclose(arrays["stokes_q"], expected, rtol=4 * EPS)

    def test_pyradiosky_reference_frequency_must_be_a_channel(self, tmp_path):
        path = tmp_path / "full.skyh5"
        freqs = np.array([100e6, 110e6, 125e6, 150e6])
        _write_point_file(path, "full", freqs, np.array([[10.0], [8.0], [5.0], [2.0]]))
        for reference in (116e6, 300e6):
            with pytest.raises(OffGridFrequencyError, match="reference_frequency_hz"):
                load_pyradiosky_file(
                    str(path), precision=P, reference_frequency_hz=reference
                )
        point = load_pyradiosky_file(
            str(path), precision=P, reference_frequency_hz=110e6 + 0.5
        ).point
        assert point is not None
        np.testing.assert_array_equal(point.flux, [8.0])

    def test_multifile_reference_frequency_must_be_a_channel(self, tmp_path):
        files = []
        for i, (freq, flux) in enumerate(((100e6, 10.0), (110e6, 8.0), (150e6, 2.0))):
            path = tmp_path / f"p{i}.skyh5"
            _write_point_file(path, "full", np.array([freq]), np.array([[flux]]))
            files.append(str(path))
        for reference in (116e6, 300e6):
            with pytest.raises(OffGridFrequencyError, match="reference_frequency_hz"):
                load_skyh5_multifile(
                    filenames=files, precision=P, reference_frequency_hz=reference
                )
        point = load_skyh5_multifile(
            filenames=files, precision=P, reference_frequency_hz=110e6
        ).point
        assert point is not None
        np.testing.assert_array_equal(point.flux, [8.0])
        np.testing.assert_array_equal(point.ref_freq, [110e6])
