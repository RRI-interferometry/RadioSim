"""Tests for the ``skyh5_multifile`` loader.

The loader reads a set of single-frequency skyh5 files and stacks them along
the frequency axis.  These tests exercise both the HEALPix and point-source
branches with minimal fixtures written through pyradiosky.
"""

from __future__ import annotations

import re
import shutil
from collections.abc import Iterable
from fractions import Fraction
from pathlib import Path

import astropy.units as u
import healpy as hp
import numpy as np
import pytest
from astropy.coordinates import Latitude, Longitude, SkyCoord
from pyradiosky import SkyModel as PyRadioSkyModel

from radiosim.api import Simulator
from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky.containers.constants import (
    BrightnessConversion,
    flux_density_to_brightness_temp,
)
from radiosim.core.sky.containers.model import SkyFormat
from radiosim.core.sky.loaders.skyh5_multifile import load_skyh5_multifile
from radiosim.core.sky.operations.region import SkyCircleRegion
from radiosim.core.sky.registry import loader_registry
from radiosim.core.sky.support.brightness import skyh5_stokes_slice_to_kelvin
from tests.fixtures.configs import valid_config_mapping, with_receptor_frame

# Trigger lazy registration of built-in loaders (including skyh5_multifile).
loader_registry.names()

# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #


@pytest.fixture
def precision() -> PrecisionConfig:
    return PrecisionConfig.double()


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
        files = [str(tmp_path / "a.skyh5"), str(tmp_path / "b.skyh5")]
        sky = loader(filenames=files, precision=PrecisionConfig.double())
        assert sky.healpix is not None
        assert sky.healpix.maps.dtype == np.float64
        sky = loader(
            filenames=files,
            precision=PrecisionConfig.double().with_overrides(
                sky_model={"healpix_maps": "float32"}
            ),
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

    @pytest.mark.parametrize(
        ("ra_deg", "dec_deg", "move", "same_list"),
        [
            # rtol=1e-5 of a longitude near 2 pi let 13 arcsec through.
            (359.9, 0.0, ("ra", 2e-9), False),
            (359.9, 0.0, ("ra", 13.0 / 206264.80624709636), False),
            (10.0, 80.0, ("dec", 2e-9), False),
            (10.0, 0.0, ("ra", 0.5e-9), True),
            (10.0, -45.0, ("dec", 0.5e-9), True),
            # Across longitude 0: 0.5e-9 rad apart on the sky.
            (0.0, 0.0, ("ra", -0.5e-9), True),
        ],
        ids=[
            "2e-9-rad-near-ra-360",
            "13-arcsec-near-ra-360",
            "2e-9-rad-near-the-pole",
            "half-1e-9-rad",
            "half-1e-9-rad-in-dec",
            "half-1e-9-rad-across-ra-0",
        ],
    )
    def test_positions_match_within_1e_9_rad_on_the_sky(
        self,
        tmp_path: Path,
        precision: PrecisionConfig,
        ra_deg: float,
        dec_deg: float,
        move: tuple[str, float],
        same_list: bool,
    ) -> None:
        axis, angle_rad = move
        moved_ra = ra_deg + (np.rad2deg(angle_rad) if axis == "ra" else 0.0)
        moved_dec = dec_deg + (np.rad2deg(angle_rad) if axis == "dec" else 0.0)
        _write_point_skyh5(
            tmp_path / "a.skyh5",
            100e6,
            ra_deg=[ra_deg, 200.0],
            dec_deg=[dec_deg, 5.0],
            flux_jy=[1.0, 2.0],
        )
        _write_point_skyh5(
            tmp_path / "b.skyh5",
            200e6,
            ra_deg=[moved_ra % 360.0, 200.0],
            dec_deg=[moved_dec, 5.0],
            flux_jy=[1.0, 2.0],
        )
        filenames = [str(tmp_path / "a.skyh5"), str(tmp_path / "b.skyh5")]
        if same_list:
            sky = load_skyh5_multifile(filenames=filenames, precision=precision)
            assert sky.point is not None
            assert sky.point.ra_rad.size == 2
        else:
            with pytest.raises(ValueError, match="source positions differ"):
                load_skyh5_multifile(filenames=filenames, precision=precision)

    def test_position_mismatch_names_its_size(
        self, tmp_path: Path, precision: PrecisionConfig
    ) -> None:
        _write_point_skyh5(
            tmp_path / "a.skyh5", 100e6, ra_deg=[359.9], dec_deg=[0.0], flux_jy=[1.0]
        )
        _write_point_skyh5(
            tmp_path / "b.skyh5",
            200e6,
            ra_deg=[359.9 + 13.0 / 3600],
            dec_deg=[0.0],
            flux_jy=[1.0],
        )
        with pytest.raises(ValueError, match=r"by up to 13 arcsec \(at most 1e-09 rad"):
            load_skyh5_multifile(
                filenames=[str(tmp_path / "a.skyh5"), str(tmp_path / "b.skyh5")],
                precision=precision,
            )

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
        with pytest.raises(ValueError, match="source positions differ"):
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
        region = SkyCircleRegion(ra_deg=120.0, dec_deg=0.0, radius_deg=1.0)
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
    ) -> None:
        # A skyh5 file always stores four Stokes rows; an unpolarized one has
        # zero Q, U and V. Without an explicit choice the loader adopts the
        # package-wide rayleigh-jeans default, matching every sibling loader.
        _write_healpix_skyh5(tmp_path / "a.skyh5", 100e6, include_pol=False)
        _write_healpix_skyh5(tmp_path / "b.skyh5", 200e6, include_pol=False)
        loader = loader_registry.loader("skyh5_multifile")
        sky = loader(
            filenames=[str(tmp_path / "a.skyh5"), str(tmp_path / "b.skyh5")],
            precision=precision,
        )
        assert sky.healpix is not None
        for cube in (sky.healpix.q_maps, sky.healpix.u_maps, sky.healpix.v_maps):
            assert cube is None or not np.any(cube)
        assert sky.brightness_conversion == BrightnessConversion.RAYLEIGH_JEANS

    def test_polarized_planck_request_is_honoured(
        self, tmp_path: Path, precision: PrecisionConfig
    ) -> None:
        # A planck request on polarized input is no longer overridden: Stokes
        # I is held as Planck temperature, Q/U/V stay as stored.
        _write_healpix_skyh5(tmp_path / "a.skyh5", 100e6, include_pol=True)
        _write_healpix_skyh5(tmp_path / "b.skyh5", 200e6, include_pol=True)
        loader = loader_registry.loader("skyh5_multifile")
        files = [str(tmp_path / "a.skyh5"), str(tmp_path / "b.skyh5")]
        sky = loader(
            filenames=files, brightness_conversion="planck", precision=precision
        )
        rj = loader(filenames=files, precision=precision)
        assert sky.healpix is not None and rj.healpix is not None
        assert sky.healpix.has_polarization
        assert sky.brightness_conversion == BrightnessConversion.PLANCK
        assert np.all(sky.healpix.maps > rj.healpix.maps)
        for name in ("q_maps", "u_maps", "v_maps"):
            np.testing.assert_array_equal(
                getattr(sky.healpix, name), getattr(rj.healpix, name)
            )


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
# 150 and 160 MHz convert exactly in every unit. 187.123456789 MHz does not:
# its kHz and MHz spellings convert to one float64 ulp below the decimal
# literal 187.123456789e6, so that channel checks the loader reproduces
# pyradiosky's own conversion rather than the literal.
_CHANNELS_BY_UNIT: dict[str, tuple[float, float, float]] = {
    "Hz": (150e6, 160e6, 187.123456789e6),
    "kHz": (150e3, 160e3, 187123.456789),
    "MHz": (150.0, 160.0, 187.123456789),
    "GHz": (0.15, 0.16, 0.187123456789),
}
_CHANNELS_HZ = np.array([150e6, 160e6, 187.123456789e6])
_INEXACT_CHANNEL = 2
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
    return PrecisionConfig.extended()


def _pyradiosky_file_frequency(path: str, precision: PrecisionConfig) -> float:
    """The channel frequency (Hz) ``pyradiosky_file`` reads from one file."""
    sky = loader_registry.loader("pyradiosky_file")(filename=path, precision=precision)
    if sky.healpix is not None:
        frequencies = np.asarray(sky.healpix.frequencies)
        assert frequencies.shape == (1,)
        return float(frequencies[0])
    assert sky.point is not None
    return float(np.asarray(sky.point.ref_freq)[0])


def _multifile_frequencies(sky: object) -> np.ndarray:
    healpix = sky.healpix
    if healpix is not None:
        return np.asarray(healpix.frequencies)
    return np.asarray(sky.point.spectrum.frequencies)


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
            for component in ("maps", "q_maps", "u_maps", "v_maps"):
                np.testing.assert_array_equal(
                    np.asarray(getattr(multi.healpix, component))[index : index + 1],
                    np.asarray(getattr(single.healpix, component)),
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
            np.testing.assert_allclose(maps[index], expected, rtol=1e-15, atol=0.0)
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
        for index, path in enumerate(paths):
            channel = loader_registry.loader("pyradiosky_file")(
                filename=path, precision=float64_precision
            )
            assert channel.point is not None
            np.testing.assert_array_equal(
                np.asarray(multi.point.spectrum.frequencies)[index],
                np.asarray(channel.point.ref_freq)[0],
            )
        np.testing.assert_array_equal(
            np.asarray(multi.point.ref_freq), np.asarray(single.point.ref_freq)
        )
        np.testing.assert_array_equal(
            np.asarray(multi.point.flux), np.asarray(single.point.flux)
        )

    @pytest.mark.parametrize("kind", ["healpix", "point"])
    @pytest.mark.parametrize("freq_unit", list(_CHANNELS_BY_UNIT))
    def test_inexact_channel_reproduces_pyradiosky_conversion(
        self,
        tmp_path: Path,
        float64_precision: PrecisionConfig,
        freq_unit: str,
        kind: str,
    ) -> None:
        paths = _write_unit_set(tmp_path, freq_unit, kind=kind)
        expected = _pyradiosky_file_frequency(
            paths[_INEXACT_CHANNEL], float64_precision
        )
        literal = _CHANNELS_HZ[_INEXACT_CHANNEL]
        # The channel really is inexact in kHz and MHz, so the comparison
        # below would catch a loader that rounded to the decimal literal.
        assert bool(expected == literal) == (freq_unit in ("Hz", "GHz"))
        assert abs(expected - literal) <= np.spacing(literal)
        sky = loader_registry.loader("skyh5_multifile")(
            filenames=paths, precision=float64_precision
        )
        assert _multifile_frequencies(sky)[_INEXACT_CHANNEL] == expected

    @pytest.mark.parametrize("kind", ["healpix", "point"])
    def test_mixed_unit_set_given_out_of_order(
        self, tmp_path: Path, float64_precision: PrecisionConfig, kind: str
    ) -> None:
        writer = (
            _write_unit_healpix_skyh5 if kind == "healpix" else _write_unit_point_skyh5
        )
        mhz_path = tmp_path / "high_mhz.skyh5"
        hz_path = tmp_path / "low_hz.skyh5"
        writer(mhz_path, _CHANNELS_BY_UNIT["MHz"][_INEXACT_CHANNEL], "MHz")
        writer(hz_path, _CHANNELS_BY_UNIT["Hz"][0], "Hz")
        # The higher-frequency MHz file is listed first.
        sky = loader_registry.loader("skyh5_multifile")(
            filenames=[str(mhz_path), str(hz_path)], precision=float64_precision
        )
        expected = np.array(
            [
                _pyradiosky_file_frequency(str(hz_path), float64_precision),
                _pyradiosky_file_frequency(str(mhz_path), float64_precision),
            ]
        )
        np.testing.assert_array_equal(_multifile_frequencies(sky), expected)
        assert expected[1] != _CHANNELS_HZ[_INEXACT_CHANNEL]
        if kind == "healpix":
            assert sky.healpix is not None
            for index, path in enumerate((hz_path, mhz_path)):
                single = loader_registry.loader("pyradiosky_file")(
                    filename=str(path), precision=float64_precision
                )
                assert single.healpix is not None
                # Same one-ulp Rayleigh-Jeans route difference as above.
                np.testing.assert_allclose(
                    np.asarray(sky.healpix.maps)[index : index + 1],
                    np.asarray(single.healpix.maps),
                    rtol=1e-15,
                    atol=0.0,
                )
        else:
            assert sky.point is not None and sky.point.spectrum is not None
            for index, path in enumerate((hz_path, mhz_path)):
                single = loader_registry.loader("pyradiosky_file")(
                    filename=str(path), precision=float64_precision
                )
                assert single.point is not None
                np.testing.assert_array_equal(
                    np.asarray(sky.point.spectrum.flux)[index],
                    np.asarray(single.point.flux),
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


# --------------------------------------------------------------------------- #
# Spectral types without a sampled channel, and a missing freq_array
# --------------------------------------------------------------------------- #


def _write_spectral_type_skyh5(
    path: Path,
    *,
    kind: str,
    spectral_type: str,
    freq_hz: float = 100e6,
    with_freq_array: bool | None = None,
) -> str:
    """Write one file of any pyradiosky ``spectral_type`` with pyradiosky itself.

    ``with_freq_array`` defaults to what the spectral type requires: pyradiosky
    stores ``freq_array`` for 'full'/'subband' and none for
    'flat'/'spectral_index' (it accepts an optional one for 'flat').
    """
    n_components = hp.nside2npix(2) if kind == "healpix" else 2
    stokes = np.zeros((4, 1, n_components))
    stokes[0, 0] = 1.0 + np.arange(n_components)
    if with_freq_array is None:
        with_freq_array = spectral_type in ("full", "subband")
    parameters: dict[str, object] = {"spectral_type": spectral_type}
    if with_freq_array:
        parameters["freq_array"] = np.array([freq_hz]) * u.Hz
    if spectral_type == "subband":
        parameters["freq_edge_array"] = (
            np.array([[freq_hz - 1e6], [freq_hz + 1e6]]) * u.Hz
        )
    if spectral_type == "spectral_index":
        parameters["spectral_index"] = np.full(n_components, -0.8)
        parameters["reference_frequency"] = np.full(n_components, freq_hz) * u.Hz
    if kind == "healpix":
        parameters.update(
            component_type="healpix",
            nside=2,
            hpx_order="ring",
            hpx_inds=np.arange(n_components),
            frame="icrs",
            stokes=stokes * u.K,
        )
    else:
        parameters.update(
            name=np.array(["src0", "src1"]),
            skycoord=SkyCoord([10.0, 120.0] * u.deg, [-20.0, 30.0] * u.deg),
            stokes=stokes * u.Jy,
        )
    PyRadioSkyModel(**parameters).write_skyh5(str(path), clobber=True)
    return str(path)


def _header_has_freq_array(path: str) -> bool:
    import h5py

    with h5py.File(path, "r") as handle:
        return "freq_array" in handle["Header"]


@pytest.mark.parametrize("kind", ["healpix", "point"])
class TestSpectralTypeWithoutChannel:
    """A file that stores no sampled channel is refused by name."""

    @pytest.mark.parametrize("position", ["alone", "first", "last"])
    @pytest.mark.parametrize("spectral_type", ["flat", "spectral_index"])
    def test_model_spectral_type_rejected(
        self,
        tmp_path: Path,
        precision: PrecisionConfig,
        kind: str,
        spectral_type: str,
        position: str,
    ) -> None:
        model = _write_spectral_type_skyh5(
            tmp_path / "model.skyh5", kind=kind, spectral_type=spectral_type
        )
        # The condition under test: pyradiosky writes no channel frequency.
        assert not _header_has_freq_array(model)
        channels = [
            _write_spectral_type_skyh5(
                tmp_path / f"channel{index}.skyh5",
                kind=kind,
                spectral_type="full",
                freq_hz=100e6 + 1e6 * index,
            )
            for index in range(2)
        ]
        filenames = {
            "alone": [model],
            "first": [model, *channels],
            "last": [*channels, model],
        }[position]
        with pytest.raises(
            ValueError,
            match=(
                rf"{re.escape(repr(model))} has spectral_type '{spectral_type}'; "
                "spectral_type must be 'full' or 'subband'"
            ),
        ):
            loader_registry.loader("skyh5_multifile")(
                filenames=filenames, precision=precision
            )

    def test_flat_file_with_frequency_rejected_by_name(
        self, tmp_path: Path, precision: PrecisionConfig, kind: str
    ) -> None:
        # pyradiosky lets a 'flat' sky carry a freq_array; it is still a model.
        model = _write_spectral_type_skyh5(
            tmp_path / "model.skyh5",
            kind=kind,
            spectral_type="flat",
            with_freq_array=True,
        )
        assert _header_has_freq_array(model)
        with pytest.raises(
            ValueError, match=rf"{re.escape(repr(model))} has spectral_type 'flat'"
        ):
            loader_registry.loader("skyh5_multifile")(
                filenames=[model], precision=precision
            )

    @pytest.mark.parametrize("position", ["alone", "last"])
    @pytest.mark.parametrize("spectral_type", ["full", "subband"])
    def test_missing_freq_array_rejected(
        self,
        tmp_path: Path,
        precision: PrecisionConfig,
        kind: str,
        spectral_type: str,
        position: str,
    ) -> None:
        import h5py

        intact = _write_spectral_type_skyh5(
            tmp_path / "intact.skyh5", kind=kind, spectral_type=spectral_type
        )
        corrupt = str(tmp_path / "corrupt.skyh5")
        shutil.copy(intact, corrupt)
        with h5py.File(corrupt, "r+") as handle:
            del handle["Header/freq_array"]
        with pytest.raises(
            ValueError,
            match=(
                rf"{re.escape(repr(corrupt))} has no Header/freq_array, which a "
                f"spectral_type '{spectral_type}' file must store"
            ),
        ):
            loader_registry.loader("skyh5_multifile")(
                filenames=[corrupt] if position == "alone" else [intact, corrupt],
                precision=precision,
            )


# --------------------------------------------------------------------------- #
# Stored pixel indices (audit major 26, sky-interchange-F07)
# --------------------------------------------------------------------------- #

_INDEX_NSIDE = 4
_INDEX_NPIX = hp.nside2npix(_INDEX_NSIDE)
_INDEX_CHANNELS_HZ = (100e6, 120e6)
_INDEX_REGION_RA_DEG = 40.0
_INDEX_REGION_DEC_DEG = 20.0
_INDEX_REGION_RADIUS_DEG = 50.0
_INDEX_REGION = SkyCircleRegion(
    ra_deg=_INDEX_REGION_RA_DEG,
    dec_deg=_INDEX_REGION_DEC_DEG,
    radius_deg=_INDEX_REGION_RADIUS_DEG,
)


def _index_permutation(name: str) -> np.ndarray:
    if name == "identity":
        return np.arange(_INDEX_NPIX)
    if name == "reversed":
        return np.arange(_INDEX_NPIX)[::-1].copy()
    return np.random.default_rng(20261119).permutation(_INDEX_NPIX)


def _ring_index_of(hpx_inds: np.ndarray, hpx_order: str) -> np.ndarray:
    """RING index of each stored row, from the file's native ``hpx_inds``."""
    if hpx_order == "nested":
        return hp.nest2ring(_INDEX_NSIDE, hpx_inds)
    return np.asarray(hpx_inds)


def _pixel_tagged_stokes(
    ring_index: np.ndarray, channel: int, *, include_pol: bool
) -> np.ndarray:
    """Stokes rows whose values name their own RING pixel (and the channel).

    Every pixel carries a distinct value in every component, so any row that
    lands on the wrong pixel changes the loaded map.
    """
    pixel = np.asarray(ring_index, dtype=np.float64)
    offset = 1.0e4 * channel
    stokes = np.zeros((4, 1, pixel.size))
    stokes[0, 0] = 1000.0 + pixel + offset
    if include_pol:
        stokes[1, 0] = -(pixel + 1.0) - offset
        stokes[2, 0] = 0.5 * pixel + 3.0 + offset
        stokes[3, 0] = 0.25 * pixel - 7.0 - offset
    return stokes


def _write_pixel_tagged_set(
    directory: Path,
    *,
    hpx_order: str,
    hpx_inds: np.ndarray,
    include_pol: bool,
    channels_hz: Iterable[float] = _INDEX_CHANNELS_HZ,
) -> list[tuple[str, np.ndarray]]:
    """Write one K-valued file per channel; return ``(path, stokes)`` pairs."""
    directory.mkdir(parents=True, exist_ok=True)
    ring_index = _ring_index_of(hpx_inds, hpx_order)
    written = []
    for channel, freq_hz in enumerate(channels_hz):
        # pyradiosky always stores four Stokes rows; an unpolarized file has
        # zero Q/U/V.
        stokes = _pixel_tagged_stokes(ring_index, channel, include_pol=include_pol)
        path = directory / f"chan{channel}.skyh5"
        PyRadioSkyModel(
            component_type="healpix",
            nside=_INDEX_NSIDE,
            hpx_order=hpx_order,
            hpx_inds=hpx_inds,
            spectral_type="full",
            freq_array=np.array([freq_hz]) * u.Hz,
            stokes=stokes * u.K,
            frame="icrs",
        ).write_skyh5(str(path), clobber=True)
        written.append((str(path), stokes))
    return written


def _numpy_scattered_ring_maps(
    stokes: np.ndarray, hpx_inds: np.ndarray, hpx_order: str
) -> list[np.ndarray]:
    """Independent reference: scatter each stored row by its own ``hpx_inds``.

    A Q/U pair, or V, that is exactly zero is not loaded (every file of these
    sets agrees on which rows are zero), so it has no reference map.
    """
    ring_index = _ring_index_of(hpx_inds, hpx_order)
    keep_qu = bool(np.any(stokes[1:3] != 0))
    keep_v = bool(np.any(stokes[3] != 0))
    components = [0] + ([1, 2] if keep_qu else []) + ([3] if keep_v else [])
    maps = []
    for component in components:
        dense = np.full(_INDEX_NPIX, np.nan)
        dense[ring_index] = stokes[component, 0]
        maps.append(dense)
    return maps


def _loaded_ring_maps(healpix: object, channel: int) -> list[np.ndarray]:
    """Dense RING view of one channel of a loaded map (NaN where not stored)."""
    stored = [
        getattr(healpix, name)
        for name in ("maps", "q_maps", "u_maps", "v_maps")
        if getattr(healpix, name) is not None
    ]
    hpx_inds = healpix.hpx_inds
    ordering = healpix.ordering
    dense_maps = []
    for cube in stored:
        row = np.asarray(cube)[channel]
        if hpx_inds is None:
            if ordering == "nest":
                row = row[hp.ring2nest(_INDEX_NSIDE, np.arange(_INDEX_NPIX))]
            dense_maps.append(row.astype(np.float64))
            continue
        index = np.asarray(hpx_inds)
        if ordering == "nest":
            index = hp.nest2ring(_INDEX_NSIDE, index)
        dense = np.full(_INDEX_NPIX, np.nan)
        dense[index] = row
        dense_maps.append(dense)
    return dense_maps


def _region_ring_mask() -> np.ndarray:
    """RING pixels whose centre lies inside ``_INDEX_REGION``, from geometry.

    The loader selects pixels with ``SkyCircleRegion.healpix_mask``; this mask
    compares healpy's pixel-centre vectors with the cone axis directly, so a
    defect in the region code cannot cancel between the two.
    """
    axis = hp.ang2vec(_INDEX_REGION_RA_DEG, _INDEX_REGION_DEC_DEG, lonlat=True)
    centres = np.stack(hp.pix2vec(_INDEX_NSIDE, np.arange(_INDEX_NPIX)), axis=-1)
    separation_deg = np.rad2deg(np.arccos(np.clip(centres @ axis, -1.0, 1.0)))
    # No centre sits on the boundary, so rounding cannot decide membership.
    assert np.abs(separation_deg - _INDEX_REGION_RADIUS_DEG).min() > 1e-3
    inside = separation_deg < _INDEX_REGION_RADIUS_DEG
    assert 0 < inside.sum() < _INDEX_NPIX
    return inside


@pytest.mark.parametrize("use_region", [False, True], ids=["full-sky", "region"])
@pytest.mark.parametrize("permutation", ["identity", "reversed", "random"])
@pytest.mark.parametrize("include_pol", [False, True], ids=["I", "IQUV"])
@pytest.mark.parametrize("hpx_order", ["ring", "nested"])
class TestStoredPixelIndices:
    """Every stored row lands on the pixel its ``hpx_inds`` entry names."""

    def test_matches_numpy_scatter_of_file_rows(
        self,
        tmp_path: Path,
        float64_precision: PrecisionConfig,
        hpx_order: str,
        include_pol: bool,
        permutation: str,
        use_region: bool,
    ) -> None:
        hpx_inds = _index_permutation(permutation)
        written = _write_pixel_tagged_set(
            tmp_path, hpx_order=hpx_order, hpx_inds=hpx_inds, include_pol=include_pol
        )
        sky = loader_registry.loader("skyh5_multifile")(
            filenames=[path for path, _ in written][::-1],
            precision=float64_precision,
            region=_INDEX_REGION if use_region else None,
        )
        healpix = sky.healpix
        assert healpix is not None
        assert healpix.ordering == "ring"
        if not use_region:
            # A full-sky file is handed to the container as an ordered dense
            # map, never as a full-length permuted index array.
            assert healpix.hpx_inds is None
        outside = ~_region_ring_mask() if use_region else np.zeros(_INDEX_NPIX, bool)
        for channel, (_, stokes) in enumerate(written):
            expected = _numpy_scattered_ring_maps(stokes, hpx_inds, hpx_order)
            loaded = _loaded_ring_maps(healpix, channel)
            assert len(loaded) == len(expected)
            for got, want in zip(loaded, expected, strict=True):
                want = want.copy()
                want[outside] = np.nan
                np.testing.assert_array_equal(got, want)

    def test_matches_pyradiosky_file_loader(
        self,
        tmp_path: Path,
        float64_precision: PrecisionConfig,
        hpx_order: str,
        include_pol: bool,
        permutation: str,
        use_region: bool,
    ) -> None:
        hpx_inds = _index_permutation(permutation)
        written = _write_pixel_tagged_set(
            tmp_path, hpx_order=hpx_order, hpx_inds=hpx_inds, include_pol=include_pol
        )
        region = _INDEX_REGION if use_region else None
        multi = loader_registry.loader("skyh5_multifile")(
            filenames=[path for path, _ in written],
            precision=float64_precision,
            region=region,
        )
        assert multi.healpix is not None
        for channel, (path, _) in enumerate(written):
            single = loader_registry.loader("pyradiosky_file")(
                filename=path, precision=float64_precision, region=region
            )
            assert single.healpix is not None
            for got, want in zip(
                _loaded_ring_maps(multi.healpix, channel),
                _loaded_ring_maps(single.healpix, 0),
                strict=True,
            ):
                np.testing.assert_array_equal(got, want)


def _shuffled_partial_sky() -> np.ndarray:
    """60 of the 192 pixels, in an order that is not ascending."""
    inds = np.random.default_rng(20261201).permutation(_INDEX_NPIX)[:60]
    assert np.any(np.diff(inds) < 0) and np.any(np.diff(inds) > 0)
    return inds


@pytest.mark.parametrize("use_region", [False, True], ids=["whole-file", "region"])
@pytest.mark.parametrize("include_pol", [False, True], ids=["I", "IQUV"])
@pytest.mark.parametrize("hpx_order", ["ring", "nested"])
def test_shuffled_partial_sky_rows_land_on_their_pixels(
    tmp_path: Path,
    float64_precision: PrecisionConfig,
    hpx_order: str,
    include_pol: bool,
    use_region: bool,
) -> None:
    """A partial-sky file need not store its pixels in ascending order."""
    hpx_inds = _shuffled_partial_sky()
    written = _write_pixel_tagged_set(
        tmp_path, hpx_order=hpx_order, hpx_inds=hpx_inds, include_pol=include_pol
    )
    sky = loader_registry.loader("skyh5_multifile")(
        filenames=[path for path, _ in written][::-1],
        precision=float64_precision,
        region=_INDEX_REGION if use_region else None,
    )
    healpix = sky.healpix
    assert healpix is not None
    assert healpix.ordering == "ring"
    assert healpix.hpx_inds is not None
    stored_ring = _ring_index_of(hpx_inds, hpx_order)
    inside = _region_ring_mask() if use_region else np.ones(_INDEX_NPIX, bool)
    kept_ring = stored_ring[inside[stored_ring]]
    assert 0 < kept_ring.size
    # Each kept pixel appears exactly once (the scatter below would hide a
    # repeated index).
    np.testing.assert_array_equal(np.sort(healpix.hpx_inds), np.sort(kept_ring))
    for channel, (_, stokes) in enumerate(written):
        expected = _numpy_scattered_ring_maps(stokes, hpx_inds, hpx_order)
        loaded = _loaded_ring_maps(healpix, channel)
        assert len(loaded) == len(expected)
        for got, want in zip(loaded, expected, strict=True):
            want = want.copy()
            want[~inside] = np.nan
            np.testing.assert_array_equal(got, want)


# End-to-end: the stored row order must not reach the visibilities.


def _simulate_pixel_tagged_set(
    directory: Path,
    *,
    hpx_order: str,
    hpx_inds: np.ndarray,
    numpy_placed: bool = False,
) -> np.ndarray:
    """Write a set, run it through ``Simulator`` and return the visibilities.

    With ``numpy_placed`` the maps the loader returned are replaced before the
    run by the ones numpy scatters from the written rows, so no pixel placement
    of the loader reaches the result.
    """
    written = _write_pixel_tagged_set(
        directory, hpx_order=hpx_order, hpx_inds=hpx_inds, include_pol=True
    )
    simulator = Simulator.from_mapping(
        with_receptor_frame(
            valid_config_mapping(
                directory,
                frequency={
                    "mode": "explicit",
                    "channel_frequencies_hz": list(_INDEX_CHANNELS_HZ),
                    "channel_widths_hz": [1e6] * len(_INDEX_CHANNELS_HZ),
                },
                sky_model={
                    "sources": [
                        {
                            "kind": "skyh5_multifile",
                            "filenames": [path for path, _ in written],
                        }
                    ]
                },
                visibility={
                    "sky_representation": "healpix_map",
                    "pixel_sum_accuracy": 0.01,
                },
            )
        ),
        base_dir=directory,
    )
    if numpy_placed:
        simulator.setup()
        healpix = simulator._sky_model.healpix
        cubes: dict[str, list[np.ndarray]] = {
            name: [] for name in ("maps", "q_maps", "u_maps", "v_maps")
        }
        for _, stokes in written:
            rows = _numpy_scattered_ring_maps(stokes, hpx_inds, hpx_order)
            for name, row in zip(cubes, rows, strict=True):
                cubes[name].append(np.where(np.isnan(row), 0.0, row))
        simulator._sky_model = simulator._sky_model.replace(
            healpix=healpix.replace(
                hpx_inds=None,
                **{
                    name: np.stack(rows).astype(healpix.maps.dtype)
                    for name, rows in cubes.items()
                },
            )
        )
    visibilities = np.asarray(simulator.run(progress=False).visibilities)
    # Two times, three baselines, two channels, four correlations: every
    # element must carry signal for the comparison to mean anything.
    assert visibilities.shape == (2, 3, 2, 4)
    assert np.all(np.abs(visibilities) > 0.0)
    return visibilities


@pytest.mark.parametrize("hpx_order", ["ring", "nested"])
class TestVisibilitiesIndependentOfStoredOrder:
    """The visibilities are those of the rows at the pixels ``hpx_inds`` names.

    The reference sky is scattered by numpy from the rows the test wrote, so an
    error the loader makes for every stored order alike is seen too.
    """

    @pytest.mark.parametrize("permutation", ["identity", "reversed", "random"])
    def test_full_sky_permutation_is_bit_identical(
        self, tmp_path: Path, hpx_order: str, permutation: str
    ) -> None:
        hpx_inds = _index_permutation(permutation)
        reference = _simulate_pixel_tagged_set(
            tmp_path / "reference",
            hpx_order=hpx_order,
            hpx_inds=hpx_inds,
            numpy_placed=True,
        )
        loaded = _simulate_pixel_tagged_set(
            tmp_path / "loaded", hpx_order=hpx_order, hpx_inds=hpx_inds
        )
        np.testing.assert_array_equal(loaded, reference)

    def test_partial_sky_shuffle_agrees_to_rounding(
        self, tmp_path: Path, hpx_order: str
    ) -> None:
        # A sparse map keeps the file's pixel order and the reference is a
        # dense map with zeros elsewhere, so the solver adds the same terms in
        # another order and the last bits differ, by a few 1e-15 of the peak
        # amplitude at most.
        hpx_inds = _shuffled_partial_sky()
        reference = _simulate_pixel_tagged_set(
            tmp_path / "reference",
            hpx_order=hpx_order,
            hpx_inds=hpx_inds,
            numpy_placed=True,
        )
        loaded = _simulate_pixel_tagged_set(
            tmp_path / "loaded", hpx_order=hpx_order, hpx_inds=hpx_inds
        )
        np.testing.assert_allclose(
            loaded, reference, rtol=0.0, atol=1e-14 * np.abs(reference).max()
        )


def _write_patched_index_file(
    path: Path,
    stored_inds: np.ndarray,
    *,
    hpx_order: str = "ring",
    freq_hz: float = 100e6,
) -> str:
    """Write a valid file, then overwrite ``Header/hpx_inds`` with h5py.

    pyradiosky refuses to build some of these index arrays, so the invalid
    value is written directly into the file a third-party writer could emit.
    ``Data/stokes`` always holds one row per stored index.
    """
    import h5py

    n_stored = np.size(stored_inds)
    if n_stored == 0:
        # pyradiosky cannot write a file with no components at all, so the
        # last one is dropped with h5py.
        _write_patched_index_file(
            path, np.arange(1), hpx_order=hpx_order, freq_hz=freq_hz
        )
        with h5py.File(path, "r+") as handle:
            del handle["Header/hpx_inds"], handle["Data/stokes"]
            handle["Header/hpx_inds"] = stored_inds
            handle["Header/Ncomponents"][()] = 0
            handle["Data/stokes"] = np.zeros((4, 1, 0))
            handle["Data/stokes"].attrs["unit"] = "K"
        return str(path)
    stokes = np.zeros((4, 1, n_stored))
    stokes[0, 0] = 1000.0 + np.arange(n_stored)
    PyRadioSkyModel(
        component_type="healpix",
        nside=_INDEX_NSIDE,
        hpx_order=hpx_order,
        hpx_inds=np.arange(n_stored),
        spectral_type="full",
        freq_array=np.array([freq_hz]) * u.Hz,
        stokes=stokes * u.K,
        frame="icrs",
    ).write_skyh5(str(path), clobber=True)
    with h5py.File(path, "r+") as handle:
        del handle["Header/hpx_inds"]
        handle["Header/hpx_inds"] = stored_inds
    return str(path)


def _full_with_duplicate() -> np.ndarray:
    inds = np.arange(_INDEX_NPIX)
    inds[5] = 6
    return inds


class TestInvalidPixelIndices:
    """Index arrays that cannot place every row on one pixel are rejected."""

    @pytest.mark.parametrize("hpx_order", ["ring", "nested"])
    @pytest.mark.parametrize("use_region", [False, True], ids=["full-sky", "region"])
    @pytest.mark.parametrize(
        ("stored_inds", "match"),
        [
            pytest.param(
                _full_with_duplicate(),
                "full-length but not a permutation",
                id="full-length-duplicate",
            ),
            pytest.param(
                np.r_[np.arange(_INDEX_NPIX - 1), _INDEX_NPIX],
                r"must lie within \[0, 192\)",
                id="full-length-too-large",
            ),
            pytest.param(
                np.r_[-1, np.arange(1, _INDEX_NPIX)],
                r"must lie within \[0, 192\)",
                id="full-length-negative",
            ),
            pytest.param(
                np.r_[np.arange(_INDEX_NPIX), 0],
                "full-length but not a permutation",
                id="longer-than-grid",
            ),
            pytest.param(
                np.array([3, 9, 9, 40]),
                "has duplicate pixels",
                id="sparse-duplicate",
            ),
            pytest.param(
                np.array([3, 9, 400]),
                r"must lie within \[0, 192\)",
                id="sparse-out-of-range",
            ),
            pytest.param(
                np.arange(_INDEX_NPIX).reshape(16, 12),
                r"must be 1-D; got shape \(16, 12\)",
                id="full-length-2d",
            ),
            pytest.param(
                np.arange(_INDEX_NPIX)[np.newaxis, :],
                r"must be 1-D; got shape \(1, 192\)",
                id="full-length-2d-single-row",
            ),
            pytest.param(
                np.arange(60).reshape(60, 1),
                r"must be 1-D; got shape \(60, 1\)",
                id="sparse-2d",
            ),
            pytest.param(
                np.zeros(0, dtype=np.int64),
                "is empty; the file stores no HEALPix pixels",
                id="empty",
            ),
        ],
    )
    def test_rejected(
        self,
        tmp_path: Path,
        float64_precision: PrecisionConfig,
        stored_inds: np.ndarray,
        match: str,
        use_region: bool,
        hpx_order: str,
    ) -> None:
        path = _write_patched_index_file(
            tmp_path / "bad.skyh5", stored_inds, hpx_order=hpx_order
        )
        with pytest.raises(ValueError, match=match):
            loader_registry.loader("skyh5_multifile")(
                filenames=[path],
                precision=float64_precision,
                region=_INDEX_REGION if use_region else None,
            )

    def test_non_integer_indices_rejected(
        self, tmp_path: Path, float64_precision: PrecisionConfig
    ) -> None:
        path = _write_patched_index_file(
            tmp_path / "bad.skyh5", np.arange(_INDEX_NPIX, dtype=np.float64)
        )
        with pytest.raises(ValueError, match="must be integers"):
            loader_registry.loader("skyh5_multifile")(
                filenames=[path], precision=float64_precision
            )

    def test_row_count_must_match_index_count(
        self, tmp_path: Path, float64_precision: PrecisionConfig
    ) -> None:
        path = _write_patched_index_file(tmp_path / "bad.skyh5", np.arange(10))
        import h5py

        with h5py.File(path, "r+") as handle:
            del handle["Header/hpx_inds"]
            handle["Header/hpx_inds"] = np.arange(9)
        with pytest.raises(ValueError, match="must match one to one"):
            loader_registry.loader("skyh5_multifile")(
                filenames=[path], precision=float64_precision
            )

    def test_differing_permutations_across_files_rejected(
        self, tmp_path: Path, float64_precision: PrecisionConfig
    ) -> None:
        first = _write_pixel_tagged_set(
            tmp_path / "a",
            hpx_order="ring",
            hpx_inds=_index_permutation("reversed"),
            include_pol=False,
            channels_hz=(100e6,),
        )
        second = _write_pixel_tagged_set(
            tmp_path / "b",
            hpx_order="ring",
            hpx_inds=_index_permutation("random"),
            include_pol=False,
            channels_hz=(120e6,),
        )
        with pytest.raises(ValueError, match="hpx_inds differ"):
            loader_registry.loader("skyh5_multifile")(
                filenames=[first[0][0], second[0][0]], precision=float64_precision
            )


# --------------------------------------------------------------------------- #
# Surface brightness to kelvin: one conversion for both skyh5 loaders
# --------------------------------------------------------------------------- #

_JY_SR_NSIDE = 4
_JY_SR_NPIX = 12 * _JY_SR_NSIDE**2
# 187.123456789 MHz and the 21 cm line are not round numbers of any unit.
_JY_SR_CHANNELS_HZ = np.array([50e6, 150e6, 187.123456789e6, 1420.40575e6])
_JY_SR_UNITS = {
    "Jy/sr": u.Jy / u.sr,
    "mJy/sr": u.mJy / u.sr,
    "uJy/sr": u.uJy / u.sr,
    "kJy/sr": u.kJy / u.sr,
    "MJy/sr": u.MJy / u.sr,
    "PJy/sr": u.PJy / u.sr,
    "Jy/deg2": u.Jy / u.deg**2,
    "W/(m2 Hz sr)": u.W / (u.m**2 * u.Hz * u.sr),
}
#: Jy/sr per unit, exact, for the rational oracle. astropy's own scale of
#: ``kJy/sr``, ``PJy/sr`` and ``W/(m2 Hz sr)`` is one ulp off these powers of ten.
_EXACT_JANSKY_PER_STERADIAN = {
    "Jy/sr": Fraction(1),
    "mJy/sr": Fraction(1, 10**3),
    "uJy/sr": Fraction(1, 10**6),
    "kJy/sr": Fraction(10**3),
    "MJy/sr": Fraction(10**6),
    "PJy/sr": Fraction(10**15),
    "W/(m2 Hz sr)": Fraction(10**26),
}

#: One rounding of the channel factor (at most 1 ulp of the product) and one of
#: the product (half an ulp). The worst error over the seven units on this
#: sample is 1.37 ulp for the shared conversion, so the bound leaves 0.13 ulp and
#: cannot be exceeded whatever the sample. RadioSim's closed form reaches at
#: least 2.47 ulp in every unit and pyradiosky's route at least 3.77 ulp (the
#: same under astropy 7.1.0 and 8.0.1).
_MAX_RAYLEIGH_JEANS_ULPS = Fraction(3, 2)


def _exact_rayleigh_jeans_factor(
    freq_hz: float, jansky_per_steradian: Fraction
) -> Fraction:
    """``c^2 / (2 k_B nu^2)`` per unit, exact SI (CODATA 2018) c and k_B."""
    speed_of_light = Fraction(299792458)
    boltzmann = Fraction("1.380649e-23")
    jansky = Fraction(1, 10**26)
    return (
        jansky_per_steradian
        * jansky
        * speed_of_light**2
        / (2 * boltzmann * Fraction(float(freq_hz)) ** 2)
    )


def _jy_sr_stokes(n_stored: int) -> np.ndarray:
    """Signed log-normal values over many decades."""
    rng = np.random.default_rng(22)
    shape = (4, _JY_SR_CHANNELS_HZ.size, n_stored)
    stokes = rng.lognormal(3.0, 4.0, shape)
    stokes[1:] *= rng.choice([-1.0, 1.0], stokes[1:].shape)
    return stokes


def _write_jy_sr_file(
    path: Path,
    unit: u.UnitBase,
    *,
    channels: slice,
    hpx_order: str = "ring",
    hpx_inds: np.ndarray | None = None,
) -> str:
    pixels = np.arange(_JY_SR_NPIX) if hpx_inds is None else hpx_inds
    PyRadioSkyModel(
        component_type="healpix",
        nside=_JY_SR_NSIDE,
        hpx_order=hpx_order,
        hpx_inds=pixels,
        spectral_type="full",
        freq_array=_JY_SR_CHANNELS_HZ[channels] * u.Hz,
        stokes=_jy_sr_stokes(pixels.size)[:, channels] * unit,
        frame="icrs",
    ).write_skyh5(str(path), clobber=True)
    return str(path)


def _write_jy_sr_channel_files(
    directory: Path, unit: u.UnitBase, **layout: object
) -> list[str]:
    return [
        _write_jy_sr_file(
            directory / f"channel{index}.skyh5",
            unit,
            channels=slice(index, index + 1),
            **layout,
        )
        for index in range(_JY_SR_CHANNELS_HZ.size)
    ]


def _kelvin_per_ring_pixel(healpix: object) -> np.ndarray:
    """``(stokes, channel, RING pixel)`` kelvin, NaN where nothing is stored."""
    stored = (
        np.arange(_JY_SR_NPIX)
        if healpix.hpx_inds is None
        else np.asarray(healpix.hpx_inds)
    )
    if healpix.ordering == "nest":
        stored = hp.nest2ring(_JY_SR_NSIDE, stored)
    cubes = (healpix.maps, healpix.q_maps, healpix.u_maps, healpix.v_maps)
    out = np.full((4, len(healpix.frequencies), _JY_SR_NPIX), np.nan)
    for stokes_index, cube in enumerate(cubes):
        out[stokes_index][:, stored] = np.asarray(cube, dtype=np.float64)
    return out


def _assert_bit_identical(actual: np.ndarray, expected: np.ndarray) -> None:
    # Values first for a readable failure, then every bit (the sign of zero).
    np.testing.assert_array_equal(actual, expected)
    assert actual.tobytes() == expected.tobytes()


@pytest.mark.parametrize("n_channels", [1, 4], ids=["one-channel", "multi-channel"])
@pytest.mark.parametrize("sparse", [False, True], ids=["dense", "sparse"])
@pytest.mark.parametrize("hpx_order", ["ring", "nested"])
@pytest.mark.parametrize("unit_name", list(_JY_SR_UNITS))
def test_surface_brightness_is_bit_identical_across_skyh5_loaders(
    tmp_path: Path,
    float64_precision: PrecisionConfig,
    unit_name: str,
    hpx_order: str,
    sparse: bool,
    n_channels: int,
) -> None:
    unit = _JY_SR_UNITS[unit_name]
    pixels = np.array([191, 3, 77, 12, 140, 5, 60, 188]) if sparse else None
    layout = {"hpx_order": hpx_order, "hpx_inds": pixels}
    channel_files = _write_jy_sr_channel_files(tmp_path, unit, **layout)[:n_channels]
    cube_file = (
        channel_files[0]
        if n_channels == 1
        else _write_jy_sr_file(
            tmp_path / "cube.skyh5", unit, channels=slice(0, n_channels), **layout
        )
    )

    single = loader_registry.loader("pyradiosky_file")(
        filename=cube_file, precision=float64_precision
    ).healpix
    multi = loader_registry.loader("skyh5_multifile")(
        filenames=channel_files, precision=float64_precision
    ).healpix

    assert single.ordering == ("nest" if hpx_order == "nested" else "ring")
    assert multi.ordering == "ring"
    single_kelvin = _kelvin_per_ring_pixel(single)
    multi_kelvin = _kelvin_per_ring_pixel(multi)
    n_stored = _JY_SR_NPIX if pixels is None else pixels.size
    assert np.count_nonzero(np.isfinite(multi_kelvin)) == 4 * n_channels * n_stored
    _assert_bit_identical(multi_kelvin, single_kelvin)


def _kelvin_from_loader(
    loader_name: str, directory: Path, unit: u.UnitBase, precision: PrecisionConfig
) -> np.ndarray:
    loader = loader_registry.loader(loader_name)
    if loader_name == "pyradiosky_file":
        path = _write_jy_sr_file(directory / "cube.skyh5", unit, channels=slice(None))
        sky = loader(filename=path, precision=precision)
    else:
        sky = loader(
            filenames=_write_jy_sr_channel_files(directory, unit), precision=precision
        )
    return _kelvin_per_ring_pixel(sky.healpix)


@pytest.mark.parametrize("unit_name", list(_JY_SR_UNITS))
@pytest.mark.parametrize("loader_name", ["pyradiosky_file", "skyh5_multifile"])
def test_surface_brightness_agrees_with_pyradiosky_jansky_to_kelvin(
    tmp_path: Path,
    float64_precision: PrecisionConfig,
    loader_name: str,
    unit_name: str,
) -> None:
    # The expected values come from pyradiosky alone: its own reader and its
    # own ``jansky_to_kelvin``, which rounds several times on the way to its
    # factor. The largest difference on this sample is 6 ulp, in W/(m2 Hz sr)
    # (the same under astropy 7.1.0 and 8.0.1); the bound leaves 2 ulp more.
    unit = _JY_SR_UNITS[unit_name]
    reference = PyRadioSkyModel()
    reference.read(
        _write_jy_sr_file(tmp_path / "reference.skyh5", unit, channels=slice(None))
    )
    reference.jansky_to_kelvin()

    kelvin = _kelvin_from_loader(loader_name, tmp_path, unit, float64_precision)

    np.testing.assert_array_max_ulp(
        kelvin, np.asarray(reference.stokes.to_value(u.K)), maxulp=8
    )


@pytest.mark.parametrize("unit_name", list(_EXACT_JANSKY_PER_STERADIAN))
@pytest.mark.parametrize("loader_name", ["pyradiosky_file", "skyh5_multifile"])
def test_surface_brightness_matches_exact_rayleigh_jeans(
    tmp_path: Path,
    float64_precision: PrecisionConfig,
    loader_name: str,
    unit_name: str,
) -> None:
    # T = I c^2 / (2 k_B nu^2) in exact rational arithmetic, from the float64
    # values written. The channel factor is rounded once, so every bit of the
    # result is fixed.
    scale = _EXACT_JANSKY_PER_STERADIAN[unit_name]

    unit = _JY_SR_UNITS[unit_name]
    kelvin = _kelvin_from_loader(loader_name, tmp_path, unit, float64_precision)

    stokes = _jy_sr_stokes(_JY_SR_NPIX)
    worst_ulps = Fraction(0)
    expected = np.empty_like(kelvin)
    for channel, freq_hz in enumerate(_JY_SR_CHANNELS_HZ):
        factor = _exact_rayleigh_jeans_factor(freq_hz, scale)
        expected[:, channel] = stokes[:, channel] * float(factor)
        for stored, loaded in zip(
            stokes[:, channel].ravel(), kelvin[:, channel].ravel(), strict=True
        ):
            exact = Fraction(float(stored)) * factor
            ulp = Fraction(float(np.spacing(abs(float(exact)))))
            worst_ulps = max(worst_ulps, abs(Fraction(float(loaded)) - exact) / ulp)
    assert worst_ulps <= _MAX_RAYLEIGH_JEANS_ULPS
    _assert_bit_identical(kelvin, expected)


@pytest.mark.parametrize("loader_name", ["pyradiosky_file", "skyh5_multifile"])
def test_float32_surface_brightness_is_converted_in_float64(
    tmp_path: Path, float64_precision: PrecisionConfig, loader_name: str
) -> None:
    import h5py

    stored = _jy_sr_stokes(_JY_SR_NPIX)[:, :1].astype(np.float32)
    path = _write_jy_sr_file(tmp_path / "chan.skyh5", u.Jy / u.sr, channels=slice(0, 1))
    with h5py.File(path, "r+") as handle:
        attributes = dict(handle["Data/stokes"].attrs)
        del handle["Data/stokes"]
        handle["Data/stokes"] = stored
        handle["Data/stokes"].attrs.update(attributes)
    keyword = (
        {"filename": path}
        if loader_name == "pyradiosky_file"
        else {"filenames": [path]}
    )
    sky = loader_registry.loader(loader_name)(precision=float64_precision, **keyword)

    factor = _exact_rayleigh_jeans_factor(_JY_SR_CHANNELS_HZ[0], Fraction(1))
    _assert_bit_identical(
        _kelvin_per_ring_pixel(sky.healpix),
        stored.astype(np.float64) * float(factor),
    )


def test_float32_slice_is_converted_in_float64() -> None:
    # ``skyh5_multifile`` hands this helper float64 rows, so its loader test
    # above does not see the helper's own cast.
    stored = _jy_sr_stokes(_JY_SR_NPIX)[:, 0].astype(np.float32)
    freq_hz = float(_JY_SR_CHANNELS_HZ[0])
    kelvin = skyh5_stokes_slice_to_kelvin(stored, unit="Jy/sr", freq_hz=freq_hz)
    factor = _exact_rayleigh_jeans_factor(freq_hz, Fraction(1))
    _assert_bit_identical(kelvin, stored.astype(np.float64) * float(factor))


@pytest.mark.parametrize("loader_name", ["pyradiosky_file", "skyh5_multifile"])
def test_float32_maps_round_the_float64_conversion_once(
    tmp_path: Path, loader_name: str
) -> None:
    # Stored values whose kelvin lies within a few float64 ulp of a float32
    # rounding midpoint: the float32 map then depends on the last float64 bits,
    # so another route moves it by one float32 ulp.
    freq_hz = float(_JY_SR_CHANNELS_HZ[0])
    factor = float(_exact_rayleigh_jeans_factor(freq_hz, Fraction(1)))
    lower = np.random.default_rng(31).uniform(0.5, 1.0, 2000).astype(np.float32)
    upper = np.nextafter(lower, np.float32(2))
    centres = (lower.astype(np.float64) + upper.astype(np.float64)) / 2 / factor
    offsets = np.arange(-4, 5) * np.spacing(centres)[:, np.newaxis]
    candidates = (centres[:, np.newaxis] + offsets).ravel()
    expected = (candidates * factor).astype(np.float32)
    # The floating-point closed form RadioSim used before, written out here.
    closed_form = candidates * 299792458**2 / (2 * 1.380649e-23 * freq_hz**2) * 1e-26
    sensitive = np.flatnonzero(closed_form.astype(np.float32) != expected)
    chosen = sensitive[:_JY_SR_NPIX]
    assert chosen.size == _JY_SR_NPIX

    path = tmp_path / "chan.skyh5"
    stokes = np.zeros((4, 1, _JY_SR_NPIX))
    stokes[:2, 0] = candidates[chosen]
    PyRadioSkyModel(
        component_type="healpix",
        nside=_JY_SR_NSIDE,
        hpx_order="ring",
        hpx_inds=np.arange(_JY_SR_NPIX),
        spectral_type="full",
        freq_array=_JY_SR_CHANNELS_HZ[:1] * u.Hz,
        stokes=stokes * (u.Jy / u.sr),
        frame="icrs",
    ).write_skyh5(str(path))
    keyword = (
        {"filename": str(path)}
        if loader_name == "pyradiosky_file"
        else {"filenames": [str(path)]}
    )
    healpix = loader_registry.loader(loader_name)(
        precision=PrecisionConfig.double().with_overrides(
            sky_model={"healpix_maps": "float32"}
        ),
        **keyword,
    ).healpix

    for cube in (healpix.maps, healpix.q_maps):
        loaded = np.asarray(cube)[0]
        assert loaded.dtype == np.float32
        np.testing.assert_array_equal(loaded, expected[chosen])


def test_uppercase_surface_brightness_unit_converts_like_its_canonical_spelling(
    tmp_path: Path, float64_precision: PrecisionConfig
) -> None:
    import h5py

    # astropy cannot parse ``JY/SR``; the loader accepts it as unprefixed Jy/sr.
    path = _write_jy_sr_file(tmp_path / "chan.skyh5", u.Jy / u.sr, channels=slice(0, 1))
    loader = loader_registry.loader("skyh5_multifile")
    expected = loader(filenames=[path], precision=float64_precision).healpix
    with h5py.File(path, "r+") as handle:
        handle["Data/stokes"].attrs["unit"] = "JY/SR"
    actual = loader(filenames=[path], precision=float64_precision).healpix
    _assert_bit_identical(
        _kelvin_per_ring_pixel(actual), _kelvin_per_ring_pixel(expected)
    )
