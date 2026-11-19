"""Tests for the ``skyh5_multifile`` loader.

The loader reads a set of single-frequency skyh5 files and stacks them along
the frequency axis.  These tests exercise both the HEALPix and point-source
branches with minimal fixtures written through pyradiosky.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import astropy.units as u
import healpy as hp
import numpy as np
import pytest
from astropy.coordinates import Latitude, Longitude, SkyCoord
from pyradiosky import SkyModel as PyRadioSkyModel

from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky.containers.constants import (
    BrightnessConversion,
    flux_density_to_brightness_temp,
)
from radiosim.core.sky.containers.model import SkyFormat
from radiosim.core.sky.operations.region import ConeRegion
from radiosim.core.sky.registry import loader_registry
from radiosim.core.sky.support.brightness import skyh5_stokes_slice_to_kelvin

# Trigger lazy registration of built-in loaders (including skyh5_multifile).
loader_registry.names()

# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #


@pytest.fixture
def precision() -> PrecisionConfig:
    return PrecisionConfig.standard()


def _write_healpix_skyh5(
    path: Path,
    freq_hz: float,
    *,
    nside: int = 8,
    include_pol: bool = True,
    hpx_order: str = "ring",
    hpx_inds: np.ndarray | None = None,
    coord_frame: str = "icrs",
    fill: float = 1.0,
) -> None:
    """Write a minimal single-channel HEALPix skyh5 file."""
    npix = hp.nside2npix(nside)
    inds = hpx_inds if hpx_inds is not None else np.arange(npix)
    n_stored = len(inds)
    i_map = np.full(n_stored, fill, dtype=np.float64)
    # Offset each pixel so we can distinguish channel contents in tests.
    i_map = i_map + np.arange(n_stored) * 1e-3 + freq_hz * 1e-12
    stokes = np.zeros((4, 1, n_stored))
    stokes[0, 0, :] = i_map
    if include_pol:
        stokes[1, 0, :] = i_map * 0.1
        stokes[2, 0, :] = i_map * 0.2
        stokes[3, 0, :] = i_map * 0.05
    sky = PyRadioSkyModel(
        component_type="healpix",
        nside=nside,
        hpx_order=hpx_order,
        hpx_inds=inds,
        spectral_type="full",
        freq_array=np.array([freq_hz]) * u.Hz,
        stokes=stokes * (u.Jy / u.sr),
        frame=coord_frame,
    )
    sky.write_skyh5(str(path), clobber=True)


def _write_point_skyh5(
    path: Path,
    freq_hz: float,
    *,
    ra_deg: Iterable[float] | None = None,
    dec_deg: Iterable[float] | None = None,
    flux_jy: Iterable[float] | None = None,
    include_pol: bool = True,
) -> None:
    """Write a minimal single-channel point-source skyh5 file."""
    ra = np.asarray(ra_deg) if ra_deg is not None else np.array([10.0, 120.0, 250.0])
    dec = np.asarray(dec_deg) if dec_deg is not None else np.array([-20.0, 0.0, 30.0])
    flux = (
        np.asarray(flux_jy)
        if flux_jy is not None
        else np.array([1.0, 2.0, 3.0]) * (freq_hz / 100e6) ** -0.7
    )
    n = len(ra)
    skycoord = SkyCoord(
        ra=Longitude(ra, unit="deg"),
        dec=Latitude(dec, unit="deg"),
        frame="icrs",
    )
    stokes = np.zeros((4, 1, n)) * u.Jy
    stokes[0, 0, :] = flux * u.Jy
    if include_pol:
        stokes[1, 0, :] = flux * 0.1 * u.Jy
        stokes[2, 0, :] = flux * 0.2 * u.Jy
        stokes[3, 0, :] = flux * 0.05 * u.Jy
    sky = PyRadioSkyModel(
        name=np.array([f"src{i}" for i in range(n)]),
        skycoord=skycoord,
        stokes=stokes,
        spectral_type="full",
        freq_array=np.array([freq_hz]) * u.Hz,
    )
    sky.write_skyh5(str(path), clobber=True)


def test_stokes_slice_to_kelvin_converts_jy_per_sr_with_rayleigh_jeans():
    stokes_slice = np.array([[1.0, 2.0], [0.1, 0.2]], dtype=np.float64)
    converted = skyh5_stokes_slice_to_kelvin(
        stokes_slice,
        unit="Jy / sr",
        freq_hz=150e6,
    )
    expected = flux_density_to_brightness_temp(
        stokes_slice,
        150e6,
        1.0,
        method="rayleigh-jeans",
    )
    np.testing.assert_allclose(converted, expected)


# --------------------------------------------------------------------------- #
# Shared invariants
# --------------------------------------------------------------------------- #


class TestInputValidation:
    def test_neither_glob_nor_list_rejected(self, precision: PrecisionConfig) -> None:
        loader = loader_registry.loader("skyh5_multifile")
        with pytest.raises(ValueError, match="exactly one"):
            loader(precision=precision)

    def test_both_glob_and_list_rejected(
        self, tmp_path: Path, precision: PrecisionConfig
    ) -> None:
        f = tmp_path / "only.skyh5"
        _write_healpix_skyh5(f, 100e6)
        loader = loader_registry.loader("skyh5_multifile")
        with pytest.raises(ValueError, match="exactly one"):
            loader(
                file_glob=str(tmp_path / "*.skyh5"),
                filenames=[str(f)],
                precision=precision,
            )

    def test_empty_glob_rejected(
        self, tmp_path: Path, precision: PrecisionConfig
    ) -> None:
        loader = loader_registry.loader("skyh5_multifile")
        with pytest.raises(ValueError, match="matched no files"):
            loader(
                file_glob=str(tmp_path / "nope*.skyh5"),
                precision=precision,
            )

    def test_missing_explicit_file_rejected(
        self, tmp_path: Path, precision: PrecisionConfig
    ) -> None:
        loader = loader_registry.loader("skyh5_multifile")
        with pytest.raises(FileNotFoundError):
            loader(
                filenames=[str(tmp_path / "does_not_exist.skyh5")],
                precision=precision,
            )

    def test_duplicate_frequencies_rejected(
        self, tmp_path: Path, precision: PrecisionConfig
    ) -> None:
        _write_healpix_skyh5(tmp_path / "a.skyh5", 100e6)
        _write_healpix_skyh5(tmp_path / "b.skyh5", 100e6)
        loader = loader_registry.loader("skyh5_multifile")
        with pytest.raises(ValueError, match="duplicate"):
            loader(
                filenames=[str(tmp_path / "a.skyh5"), str(tmp_path / "b.skyh5")],
                precision=precision,
            )


# --------------------------------------------------------------------------- #
# HEALPix branch
# --------------------------------------------------------------------------- #


class TestHealpixBranch:
    def test_stacks_sorted_frequencies(
        self, tmp_path: Path, precision: PrecisionConfig
    ) -> None:
        freqs = [200e6, 100e6, 150e6]  # scrambled write order
        for f in freqs:
            _write_healpix_skyh5(tmp_path / f"c_{int(f):09d}.skyh5", f)
        loader = loader_registry.loader("skyh5_multifile")
        sky = loader(
            file_glob=str(tmp_path / "c_*.skyh5"),
            precision=precision,
        )
        assert SkyFormat.HEALPIX in sky.formats
        assert sky.healpix is not None
        assert sky.healpix.maps.shape == (3, hp.nside2npix(8))
        np.testing.assert_array_equal(
            sky.healpix.frequencies, np.array([100e6, 150e6, 200e6])
        )
        assert sky.healpix.has_polarization
        assert sky.healpix.coordinate_frame == "icrs"

    def test_rejects_mismatched_nside(
        self, tmp_path: Path, precision: PrecisionConfig
    ) -> None:
        _write_healpix_skyh5(tmp_path / "a.skyh5", 100e6, nside=8)
        _write_healpix_skyh5(tmp_path / "b.skyh5", 200e6, nside=16)
        loader = loader_registry.loader("skyh5_multifile")
        with pytest.raises(ValueError, match="mismatched nside"):
            loader(
                filenames=[str(tmp_path / "a.skyh5"), str(tmp_path / "b.skyh5")],
                precision=precision,
            )

    def test_rejects_different_hpx_inds(
        self, tmp_path: Path, precision: PrecisionConfig
    ) -> None:
        # Same nside, different sparse index arrays.
        _write_healpix_skyh5(tmp_path / "a.skyh5", 100e6, hpx_inds=np.arange(50))
        _write_healpix_skyh5(tmp_path / "b.skyh5", 200e6, hpx_inds=np.arange(10, 60))
        loader = loader_registry.loader("skyh5_multifile")
        with pytest.raises(ValueError, match="hpx_inds differ"):
            loader(
                filenames=[str(tmp_path / "a.skyh5"), str(tmp_path / "b.skyh5")],
                precision=precision,
            )

    def test_sparse_identical_indices_supported(
        self, tmp_path: Path, precision: PrecisionConfig
    ) -> None:
        inds = np.array([5, 7, 13, 22, 37])
        _write_healpix_skyh5(tmp_path / "a.skyh5", 100e6, hpx_inds=inds)
        _write_healpix_skyh5(tmp_path / "b.skyh5", 200e6, hpx_inds=inds)
        loader = loader_registry.loader("skyh5_multifile")
        sky = loader(
            filenames=[str(tmp_path / "a.skyh5"), str(tmp_path / "b.skyh5")],
            precision=precision,
        )
        assert sky.healpix is not None
        assert sky.healpix.maps.shape == (2, 5)
        assert sky.healpix.hpx_inds is not None
        np.testing.assert_array_equal(sky.healpix.hpx_inds, inds)

    def test_rejects_multi_channel_files(
        self, tmp_path: Path, precision: PrecisionConfig
    ) -> None:
        # Build a file with Nfreqs > 1 and verify rejection.
        nside = 8
        npix = hp.nside2npix(nside)
        stokes = np.random.rand(4, 2, npix) * (u.Jy / u.sr)
        sky = PyRadioSkyModel(
            component_type="healpix",
            nside=nside,
            hpx_order="ring",
            hpx_inds=np.arange(npix),
            spectral_type="full",
            freq_array=np.array([100e6, 110e6]) * u.Hz,
            stokes=stokes,
            frame="icrs",
        )
        sky.write_skyh5(str(tmp_path / "multi.skyh5"), clobber=True)
        loader = loader_registry.loader("skyh5_multifile")
        with pytest.raises(ValueError, match="exactly one"):
            loader(
                filenames=[str(tmp_path / "multi.skyh5")],
                precision=precision,
            )

    def test_dtype_respects_precision(self, tmp_path: Path) -> None:
        _write_healpix_skyh5(tmp_path / "a.skyh5", 100e6)
        _write_healpix_skyh5(tmp_path / "b.skyh5", 200e6)
        loader = loader_registry.loader("skyh5_multifile")
        sky = loader(
            filenames=[str(tmp_path / "a.skyh5"), str(tmp_path / "b.skyh5")],
            precision=PrecisionConfig.standard(),
        )
        assert sky.healpix is not None
        assert sky.healpix.maps.dtype == np.float32


# --------------------------------------------------------------------------- #
# Point branch
# --------------------------------------------------------------------------- #


class TestPointBranch:
    def test_stacks_into_per_channel_flux(
        self, tmp_path: Path, precision: PrecisionConfig
    ) -> None:
        freqs = [150e6, 100e6, 200e6]  # scrambled
        for f in freqs:
            _write_point_skyh5(tmp_path / f"p_{int(f):09d}.skyh5", f)
        loader = loader_registry.loader("skyh5_multifile")
        sky = loader(
            file_glob=str(tmp_path / "p_*.skyh5"),
            precision=precision,
        )
        assert SkyFormat.POINT_SOURCES in sky.formats
        assert sky.point is not None
        assert sky.point.n_sources == 3
        assert sky.point.spectrum is not None
        assert sky.point.spectrum.flux.shape == (3, 3)
        np.testing.assert_array_equal(
            sky.point.spectrum.frequencies, np.array([100e6, 150e6, 200e6])
        )

    def test_reference_channel_slice_contract(
        self, tmp_path: Path, precision: PrecisionConfig
    ) -> None:
        for f in [100e6, 150e6, 200e6]:
            _write_point_skyh5(tmp_path / f"p_{int(f):09d}.skyh5", f)
        loader = loader_registry.loader("skyh5_multifile")
        sky = loader(
            file_glob=str(tmp_path / "p_*.skyh5"),
            reference_frequency_hz=150e6,
            precision=precision,
        )
        assert sky.point is not None
        assert sky.point.spectrum is not None
        # flux == spectrum.flux[ref_idx, :] where ref channel is 150 MHz (idx 1).
        np.testing.assert_allclose(sky.point.flux, sky.point.spectrum.flux[1, :])
        assert sky.point.ref_freq[0] == pytest.approx(150e6)

    def test_rejects_mismatched_source_list(
        self, tmp_path: Path, precision: PrecisionConfig
    ) -> None:
        _write_point_skyh5(
            tmp_path / "a.skyh5",
            100e6,
            ra_deg=[10.0, 20.0],
            dec_deg=[0.0, 0.0],
            flux_jy=[1.0, 2.0],
        )
        _write_point_skyh5(
            tmp_path / "b.skyh5",
            200e6,
            ra_deg=[30.0, 40.0],
            dec_deg=[0.0, 0.0],
            flux_jy=[1.0, 2.0],
        )
        loader = loader_registry.loader("skyh5_multifile")
        with pytest.raises(ValueError, match="RA/Dec differ"):
            loader(
                filenames=[str(tmp_path / "a.skyh5"), str(tmp_path / "b.skyh5")],
                precision=precision,
            )

    def test_region_filter_on_point_branch(
        self, tmp_path: Path, precision: PrecisionConfig
    ) -> None:
        _write_point_skyh5(
            tmp_path / "a.skyh5",
            100e6,
            ra_deg=[10.0, 120.0, 250.0],
            dec_deg=[0.0, 0.0, 0.0],
            flux_jy=[1.0, 2.0, 3.0],
        )
        _write_point_skyh5(
            tmp_path / "b.skyh5",
            200e6,
            ra_deg=[10.0, 120.0, 250.0],
            dec_deg=[0.0, 0.0, 0.0],
            flux_jy=[1.0, 2.0, 3.0],
        )
        # Cone around RA=120, Dec=0 with generous radius; keep only middle source.
        region = ConeRegion(ra_deg=120.0, dec_deg=0.0, radius_deg=1.0)
        loader = loader_registry.loader("skyh5_multifile")
        sky = loader(
            filenames=[str(tmp_path / "a.skyh5"), str(tmp_path / "b.skyh5")],
            precision=precision,
            region=region,
        )
        assert sky.point is not None
        assert sky.point.n_sources == 1
        assert sky.point.spectrum is not None
        assert sky.point.spectrum.flux.shape == (2, 1)


# --------------------------------------------------------------------------- #
# Brightness conversion default
# --------------------------------------------------------------------------- #


class TestBrightnessConversionDefault:
    def test_unpolarized_uses_rayleigh_jeans_by_default(
        self,
        tmp_path: Path,
        precision: PrecisionConfig,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Unpolarized (Stokes I only) HEALPix input must adopt the package-wide
        # rayleigh-jeans default, matching every sibling loader. pyradiosky writes a
        # 4-row Stokes dataset even when Q/U/V are zero, so patch the header peek
        # to exercise the loader's Stokes-I-only branch without hand-writing the
        # full skyh5 schema.
        from radiosim.core.sky.loaders import skyh5_multifile as mf

        _write_healpix_skyh5(tmp_path / "a.skyh5", 100e6, include_pol=False)
        _write_healpix_skyh5(tmp_path / "b.skyh5", 200e6, include_pol=False)
        original_read_header = mf._read_header

        def _read_unpolarized_header(filename: str):
            header = original_read_header(filename)
            header["stokes_shape"] = (
                1,
                header["stokes_shape"][1],
                header["stokes_shape"][2],
            )
            return header

        monkeypatch.setattr(mf, "_read_header", _read_unpolarized_header)
        loader = loader_registry.loader("skyh5_multifile")
        sky = loader(
            filenames=[str(tmp_path / "a.skyh5"), str(tmp_path / "b.skyh5")],
            precision=precision,
        )
        assert sky.healpix is not None
        assert not sky.healpix.has_polarization
        assert sky.brightness_conversion == BrightnessConversion.RAYLEIGH_JEANS

    def test_polarized_forces_rayleigh_jeans(
        self, tmp_path: Path, precision: PrecisionConfig
    ) -> None:
        # Polarized (>=3 Stokes) HEALPix input must still be forced to
        # rayleigh-jeans even when planck is requested explicitly.
        _write_healpix_skyh5(tmp_path / "a.skyh5", 100e6, include_pol=True)
        _write_healpix_skyh5(tmp_path / "b.skyh5", 200e6, include_pol=True)
        loader = loader_registry.loader("skyh5_multifile")
        sky = loader(
            filenames=[str(tmp_path / "a.skyh5"), str(tmp_path / "b.skyh5")],
            brightness_conversion="planck",
            precision=precision,
        )
        assert sky.healpix is not None
        assert sky.healpix.has_polarization
        assert sky.brightness_conversion == BrightnessConversion.RAYLEIGH_JEANS


# --------------------------------------------------------------------------- #
# Mixed branch rejection
# --------------------------------------------------------------------------- #


class TestMixed:
    def test_mixed_component_types_rejected(
        self, tmp_path: Path, precision: PrecisionConfig
    ) -> None:
        _write_healpix_skyh5(tmp_path / "a.skyh5", 100e6)
        _write_point_skyh5(tmp_path / "b.skyh5", 200e6)
        loader = loader_registry.loader("skyh5_multifile")
        with pytest.raises(ValueError, match="mixed component_type"):
            loader(
                filenames=[str(tmp_path / "a.skyh5"), str(tmp_path / "b.skyh5")],
                precision=precision,
            )


# --------------------------------------------------------------------------- #
# Header/freq_array unit handling
# --------------------------------------------------------------------------- #

# The same two channels (150 and 160 MHz) written as the literal numbers a
# user would type in each unit.  pyradiosky stores ``freq_array`` in the unit
# it was given and records that unit in the dataset's ``unit`` attribute.
_CHANNELS_BY_UNIT: dict[str, tuple[float, float]] = {
    "Hz": (150e6, 160e6),
    "kHz": (150e3, 160e3),
    "MHz": (150.0, 160.0),
    "GHz": (0.15, 0.16),
}
_CHANNELS_HZ = np.array([150e6, 160e6])
_SURFACE_BRIGHTNESS_JY_SR = 1.0e3


def _write_unit_healpix_skyh5(path: Path, freq_value: float, freq_unit: str) -> None:
    """Single-channel polarized HEALPix file with ``freq_array`` in ``freq_unit``."""
    npix = hp.nside2npix(2)
    stokes = np.ones((4, 1, npix)) * _SURFACE_BRIGHTNESS_JY_SR
    stokes[1:] *= np.array([0.1, 0.2, 0.05])[:, None, None]
    PyRadioSkyModel(
        component_type="healpix",
        nside=2,
        hpx_order="ring",
        hpx_inds=np.arange(npix),
        spectral_type="full",
        freq_array=np.array([freq_value]) * u.Unit(freq_unit),
        stokes=stokes * (u.Jy / u.sr),
        frame="icrs",
    ).write_skyh5(str(path), clobber=True)


def _write_unit_point_skyh5(path: Path, freq_value: float, freq_unit: str) -> None:
    """Single-channel polarized point file with ``freq_array`` in ``freq_unit``."""
    flux = np.array([1.0, 2.0, 3.0])
    stokes = np.zeros((4, 1, 3))
    stokes[0, 0] = flux
    stokes[1, 0] = 0.1 * flux
    stokes[2, 0] = 0.2 * flux
    stokes[3, 0] = 0.05 * flux
    PyRadioSkyModel(
        name=np.array(["src0", "src1", "src2"]),
        skycoord=SkyCoord(
            ra=Longitude([10.0, 120.0, 250.0], unit="deg"),
            dec=Latitude([-20.0, 0.0, 30.0], unit="deg"),
            frame="icrs",
        ),
        stokes=stokes * u.Jy,
        spectral_type="full",
        freq_array=np.array([freq_value]) * u.Unit(freq_unit),
    ).write_skyh5(str(path), clobber=True)


def _write_unit_set(directory: Path, freq_unit: str, *, kind: str) -> list[str]:
    writer = _write_unit_healpix_skyh5 if kind == "healpix" else _write_unit_point_skyh5
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for index, value in enumerate(_CHANNELS_BY_UNIT[freq_unit]):
        path = directory / f"chan{index}.skyh5"
        writer(path, value, freq_unit)
        paths.append(str(path))
    return paths


def _rayleigh_jeans_kelvin(intensity_jy_sr: float, freq_hz: float) -> float:
    """Closed-form Rayleigh-Jeans temperature T = I c^2 / (2 k nu^2)."""
    from astropy.constants import c, k_B

    intensity_si = intensity_jy_sr * 1.0e-26
    return float(intensity_si * c.value**2 / (2.0 * k_B.value * freq_hz**2))


@pytest.fixture
def float64_precision() -> PrecisionConfig:
    return PrecisionConfig.precise()


class TestHeaderFrequencyUnit:
    """``Header/freq_array`` is read in its stored unit, not assumed to be Hz."""

    @pytest.mark.parametrize("freq_unit", list(_CHANNELS_BY_UNIT))
    def test_healpix_frequencies_and_maps_independent_of_stored_unit(
        self, tmp_path: Path, float64_precision: PrecisionConfig, freq_unit: str
    ) -> None:
        loader = loader_registry.loader("skyh5_multifile")
        reference = loader(
            filenames=_write_unit_set(tmp_path / "Hz", "Hz", kind="healpix"),
            precision=float64_precision,
        )
        sky = loader(
            filenames=_write_unit_set(tmp_path / freq_unit, freq_unit, kind="healpix"),
            precision=float64_precision,
        )
        assert sky.healpix is not None
        assert reference.healpix is not None
        frequencies = np.asarray(sky.healpix.frequencies)
        np.testing.assert_allclose(frequencies, _CHANNELS_HZ, rtol=4e-16, atol=0.0)
        np.testing.assert_allclose(
            frequencies, np.asarray(reference.healpix.frequencies), rtol=4e-16, atol=0.0
        )
        for component in ("maps", "q_maps", "u_maps", "v_maps"):
            np.testing.assert_allclose(
                np.asarray(getattr(sky.healpix, component)),
                np.asarray(getattr(reference.healpix, component)),
                rtol=1e-15,
                atol=0.0,
            )

    @pytest.mark.parametrize("freq_unit", list(_CHANNELS_BY_UNIT))
    def test_healpix_matches_pyradiosky_file_loader(
        self, tmp_path: Path, float64_precision: PrecisionConfig, freq_unit: str
    ) -> None:
        paths = _write_unit_set(tmp_path, freq_unit, kind="healpix")
        multi = loader_registry.loader("skyh5_multifile")(
            filenames=paths, precision=float64_precision
        )
        assert multi.healpix is not None
        for index, path in enumerate(paths):
            single = loader_registry.loader("pyradiosky_file")(
                filename=path, precision=float64_precision
            )
            assert single.healpix is not None
            np.testing.assert_array_equal(
                np.asarray(multi.healpix.frequencies)[index : index + 1],
                np.asarray(single.healpix.frequencies),
            )
            # The two loaders run the Rayleigh-Jeans conversion through
            # different arithmetic (RadioSim's closed form versus pyradiosky's
            # ``jansky_to_kelvin``), which differ by about one float64 ulp.
            np.testing.assert_allclose(
                np.asarray(multi.healpix.maps)[index : index + 1],
                np.asarray(single.healpix.maps),
                rtol=1e-15,
                atol=0.0,
            )

    @pytest.mark.parametrize("freq_unit", list(_CHANNELS_BY_UNIT))
    def test_healpix_brightness_matches_rayleigh_jeans_closed_form(
        self, tmp_path: Path, float64_precision: PrecisionConfig, freq_unit: str
    ) -> None:
        sky = loader_registry.loader("skyh5_multifile")(
            filenames=_write_unit_set(tmp_path, freq_unit, kind="healpix"),
            precision=float64_precision,
        )
        assert sky.healpix is not None
        maps = np.asarray(sky.healpix.maps)
        for index, freq_hz in enumerate(_CHANNELS_HZ):
            expected = _rayleigh_jeans_kelvin(_SURFACE_BRIGHTNESS_JY_SR, freq_hz)
            np.testing.assert_allclose(maps[index], expected, rtol=1e-12, atol=0.0)
        # 1e3 Jy/sr at 150 MHz is about 1.4466 K; an Hz misread gives ~1.4e12 K.
        assert maps[0, 0] == pytest.approx(1.44659, rel=1e-5)

    @pytest.mark.parametrize("freq_unit", list(_CHANNELS_BY_UNIT))
    def test_point_frequencies_independent_of_stored_unit(
        self, tmp_path: Path, float64_precision: PrecisionConfig, freq_unit: str
    ) -> None:
        loader = loader_registry.loader("skyh5_multifile")
        reference = loader(
            filenames=_write_unit_set(tmp_path / "Hz", "Hz", kind="point"),
            precision=float64_precision,
        )
        sky = loader(
            filenames=_write_unit_set(tmp_path / freq_unit, freq_unit, kind="point"),
            reference_frequency_hz=160e6,
            precision=float64_precision,
        )
        assert sky.point is not None and sky.point.spectrum is not None
        assert reference.point is not None and reference.point.spectrum is not None
        frequencies = np.asarray(sky.point.spectrum.frequencies)
        np.testing.assert_allclose(frequencies, _CHANNELS_HZ, rtol=4e-16, atol=0.0)
        # The reference-channel selection runs on the converted grid.
        assert sky.point.ref_freq[0] == pytest.approx(160e6, rel=4e-16)
        assert sky.reference_frequency == pytest.approx(160e6, rel=4e-16)
        np.testing.assert_array_equal(
            np.asarray(sky.point.spectrum.flux),
            np.asarray(reference.point.spectrum.flux),
        )

    @pytest.mark.parametrize("freq_unit", list(_CHANNELS_BY_UNIT))
    def test_point_matches_pyradiosky_file_loader(
        self, tmp_path: Path, float64_precision: PrecisionConfig, freq_unit: str
    ) -> None:
        paths = _write_unit_set(tmp_path, freq_unit, kind="point")
        multi = loader_registry.loader("skyh5_multifile")(
            filenames=paths, precision=float64_precision
        )
        single = loader_registry.loader("pyradiosky_file")(
            filename=paths[0], precision=float64_precision
        )
        assert multi.point is not None and multi.point.spectrum is not None
        assert single.point is not None
        np.testing.assert_array_equal(
            np.asarray(multi.point.spectrum.frequencies)[0],
            np.asarray(single.point.ref_freq)[0],
        )
        np.testing.assert_array_equal(
            np.asarray(multi.point.ref_freq), np.asarray(single.point.ref_freq)
        )
        np.testing.assert_array_equal(
            np.asarray(multi.point.flux), np.asarray(single.point.flux)
        )

    def test_cross_check_accepts_hz_grid_for_mhz_file(
        self, tmp_path: Path, float64_precision: PrecisionConfig
    ) -> None:
        sky = loader_registry.loader("skyh5_multifile")(
            filenames=_write_unit_set(tmp_path, "MHz", kind="healpix"),
            frequencies=_CHANNELS_HZ,
            precision=float64_precision,
        )
        assert sky.healpix is not None

    @pytest.mark.parametrize(
        ("unit_attr", "match"),
        [
            (None, "has no 'unit' attribute"),
            ("m", "not convertible to Hz"),
            ("Jy", "not convertible to Hz"),
            ("", "not convertible to Hz"),
            ("not_a_unit", "not a recognised astropy unit"),
        ],
    )
    @pytest.mark.parametrize("kind", ["healpix", "point"])
    def test_missing_or_non_frequency_unit_rejected(
        self,
        tmp_path: Path,
        float64_precision: PrecisionConfig,
        unit_attr: str | None,
        match: str,
        kind: str,
    ) -> None:
        import h5py

        paths = _write_unit_set(tmp_path, "MHz", kind=kind)
        with h5py.File(paths[1], "r+") as handle:
            dataset = handle["Header/freq_array"]
            if unit_attr is None:
                del dataset.attrs["unit"]
            else:
                dataset.attrs["unit"] = unit_attr
        with pytest.raises(ValueError, match=match):
            loader_registry.loader("skyh5_multifile")(
                filenames=paths, precision=float64_precision
            )
