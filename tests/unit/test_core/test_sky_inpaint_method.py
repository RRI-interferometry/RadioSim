"""``inpaint_method`` through ``subtract_bright_sources``: fills, record, errors.

Sources are written pixel by pixel so their pixels sum to a chosen flux; the
kelvin-per-jansky factor is the Rayleigh-Jeans law computed here.
"""

from __future__ import annotations

import healpy as hp
import numpy as np
import pytest
from scipy.constants import c as C_M_S
from scipy.constants import k as K_B

from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky import (
    HealpixData,
    InpaintSettings,
    MonopoleConvention,
    SkyModel,
    SkyProvenance,
    SourceSubtractionReport,
    SourceSubtractionStatus,
    create_from_arrays,
    subtract_bright_sources,
)
from radiosim.core.sky.operations import inpainting, subtraction

NSIDE = 32
NPIX = hp.nside2npix(NSIDE)
RESOL = hp.nside2resol(NSIDE)
VECTORS = np.array(hp.pix2vec(NSIDE, np.arange(NPIX)))
EPS = float(np.finfo(np.float64).eps)
FREQ = 150e6
METHODS = (
    {"inpaint_method": "minimum_curvature"},
    {"inpaint_method": "harmonic", "inpaint_lmax": 32},
    {"inpaint_method": "fitted_background"},
)


def _disc(colat_deg: float, lon_deg: float, radius_pix: float) -> np.ndarray:
    centre = hp.ang2vec(np.radians(colat_deg), np.radians(lon_deg))
    return hp.query_disc(NSIDE, centre, radius_pix * RESOL)


def _mask(pixels: np.ndarray) -> np.ndarray:
    mask = np.zeros(NPIX, dtype=bool)
    mask[pixels] = True
    return mask


def _tangent_plane(hole: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Gnomonic coordinates of every pixel about the hole's mean direction."""
    centre = VECTORS[:, hole].sum(axis=1)
    centre /= np.linalg.norm(centre)
    helper = (
        np.array([0.0, 0.0, 1.0]) if abs(centre[2]) < 0.9 else np.array([1.0, 0, 0])
    )
    east = np.cross(helper, centre)
    east /= np.linalg.norm(east)
    north = np.cross(centre, east)
    depth = centre @ VECTORS
    with np.errstate(divide="ignore", invalid="ignore"):
        return (east @ VECTORS) / depth, (north @ VECTORS) / depth


def _slope(hole: np.ndarray) -> np.ndarray:
    """20 K plus a uniform slope on the hole's tangent plane (front hemisphere)."""
    x, y = _tangent_plane(hole)
    front = VECTORS.T @ VECTORS[:, hole].mean(axis=1) > 0.3
    return np.where(front, 20.0 + 3.0 * x / RESOL - 2.0 * y / RESOL, 20.0)


HOLES = {
    "one pixel": np.array([hp.ang2pix(NSIDE, np.radians(80.0), np.radians(20.0))]),
    "disc of 2 pixels": _disc(80.0, 20.0, 2.0),
    "disc of 5 pixels": _disc(60.0, 130.0, 5.0),
    "near the north pole": _disc(2.0, 40.0, 3.0),
    "across RA 0": _disc(95.0, 0.0, 3.0),
}


def _elongated_hole() -> np.ndarray:
    hole = _disc(70.0, 200.0, 6.0)
    x, y = _tangent_plane(hole)
    return hole[(np.abs(x[hole]) < 6.0 * RESOL) & (np.abs(y[hole]) < 1.2 * RESOL)]


HOLES["elongated 12 x 2.4 pixels"] = _elongated_hole()


# --------------------------------------------------------------------------- #
# Through subtract_bright_sources
# --------------------------------------------------------------------------- #


def _jy_per_kelvin(nside: int = NSIDE) -> float:
    omega = 4.0 * np.pi / hp.nside2npix(nside)
    return 2.0 * K_B * FREQ**2 / C_M_S**2 * omega / 1e-26


def _sky(maps: np.ndarray, precision: PrecisionConfig | None = None) -> SkyModel:
    return SkyModel(
        healpix=HealpixData(
            maps=np.atleast_2d(maps),
            nside=NSIDE,
            frequencies=np.array([FREQ] * np.atleast_2d(maps).shape[0]),
        ),
        model_name="diffuse",
        brightness_conversion="rayleigh-jeans",
        provenance=SkyProvenance(
            angular_resolution_rad=(RESOL, np.pi),
            monopole_convention=MonopoleConvention.ABSOLUTE_NO_CMB,
            source_subtraction=SourceSubtractionStatus.NONE,
        ),
        precision=precision or PrecisionConfig.double(),
    )


def _fit_plane(centre: int) -> tuple[np.ndarray, np.ndarray]:
    """Gnomonic coordinates about a pixel centre, as the Gaussian fit uses them."""
    theta0, phi0 = hp.pix2ang(NSIDE, centre)
    theta, phi = hp.pix2ang(NSIDE, np.arange(NPIX))
    lat0, lat, dlon = np.pi / 2 - theta0, np.pi / 2 - theta, phi - phi0
    cos_c = np.sin(lat0) * np.sin(lat) + np.cos(lat0) * np.cos(lat) * np.cos(dlon)
    with np.errstate(divide="ignore", invalid="ignore"):
        x = np.cos(lat) * np.sin(dlon) / cos_c
        y = (
            np.cos(lat0) * np.sin(lat) - np.sin(lat0) * np.cos(lat) * np.cos(dlon)
        ) / cos_c
    return x, y


@pytest.mark.parametrize(("colat", "lon"), [(80.0, 20.0), (3.0, 40.0), (88.0, 0.5)])
def test_fitted_background_returns_the_fit_plane(colat: float, lon: float) -> None:
    """A source of the fit's own form on a slope: the fill is that slope."""
    centre = int(hp.ang2pix(NSIDE, np.radians(colat), np.radians(lon)))
    x, y = _fit_plane(centre)
    near = hp.query_disc(NSIDE, VECTORS[:, centre], 0.5)
    sigma = 1.5 * RESOL / np.sqrt(8.0 * np.log(2.0))
    jy_k = _jy_per_kelvin()
    truth = np.full(NPIX, 5.0)
    truth[near] += (0.5 + 0.02 * x[near] / RESOL - 0.015 * y[near] / RESOL) / jy_k
    peak_jy = 100.0 * (4.0 * np.pi / NPIX) / (2.0 * np.pi * sigma**2)
    maps = truth.copy()
    maps[near] += (
        peak_jy * np.exp(-0.5 * (x[near] ** 2 + y[near] ** 2) / sigma**2) / jy_k
    )
    cleaned = subtract_bright_sources(
        _sky(maps),
        flux_limit_jy=10.0,
        frequency_hz=FREQ,
        gate_mode="reference",
        flux_left_radius_sigma=5.0,
        inpaint_method="fitted_background",
    )
    assert cleaned.healpix is not None
    out = np.asarray(cleaned.healpix.maps)[0]
    core = hp.query_disc(NSIDE, VECTORS[:, centre], 2.0 * RESOL)
    assert np.max(np.abs(out[core] - truth[core])) <= 1e-12 * 5.0


@pytest.mark.parametrize("inpaint", METHODS, ids=lambda m: m["inpaint_method"])
@pytest.mark.parametrize("healpix_maps", ["float64", "float32"])
def test_each_method_on_a_flat_background(
    inpaint: dict[str, object], healpix_maps: str
) -> None:
    """float64 and float32 maps: the dtype is kept and the hole is the background."""
    precision = PrecisionConfig.double().with_overrides(
        sky_model={"healpix_maps": healpix_maps}
    )
    centre = hp.ang2vec(np.radians(70.0), np.radians(50.0))
    distance = np.arccos(np.clip(centre @ VECTORS, -1.0, 1.0))
    sigma = 1.5 * RESOL / np.sqrt(8.0 * np.log(2.0))
    shape = np.exp(-0.5 * (distance / sigma) ** 2)
    maps = 5.0 + shape / shape.sum() * 100.0 / _jy_per_kelvin()
    sky = _sky(maps, precision)
    cleaned = subtract_bright_sources(
        sky,
        flux_limit_jy=10.0,
        frequency_hz=FREQ,
        gate_mode="reference",
        flux_left_radius_sigma=5.0,
        **inpaint,  # type: ignore[arg-type]
    )
    assert cleaned.healpix is not None
    out = np.asarray(cleaned.healpix.maps)
    assert out.dtype == np.asarray(sky.healpix.maps).dtype  # type: ignore[union-attr]
    # Within 2 pixels of the source, filled or not, the map is back to 5 K to
    # the fit's accuracy (measured: at most 0.005 K, under every method and
    # both map dtypes; 0.0037 K at an unfilled pixel the subtraction leaves).
    core = hp.query_disc(NSIDE, centre, 2.0 * RESOL)
    assert np.max(np.abs(out[0, core] - 5.0)) < 0.01
    report = cleaned.provenance.source_subtraction_report
    assert report is not None and report.inpaint is not None
    assert report.inpaint.method == inpaint["inpaint_method"]


@pytest.mark.parametrize("inpaint", METHODS, ids=lambda m: m["inpaint_method"])
def test_each_method_fills_only_the_channels_it_subtracted(
    inpaint: dict[str, object],
) -> None:
    """per_channel gate: 20, 8.9 and 5 Jy against 10 Jy; only channel 0 changes."""
    freqs = np.array([100e6, 150e6, 200e6])
    centre = hp.ang2vec(np.radians(70.0), np.radians(50.0))
    distance = np.arccos(np.clip(centre @ VECTORS, -1.0, 1.0))
    sigma = 1.5 * RESOL / np.sqrt(8.0 * np.log(2.0))
    shape = np.exp(-0.5 * (distance / sigma) ** 2)
    shape /= shape.sum()
    maps = np.full((3, NPIX), 5.0)
    for k, (freq, flux) in enumerate(zip(freqs, (20.0, 8.9, 5.0), strict=True)):
        omega = 4.0 * np.pi / NPIX
        maps[k] += shape * flux / (2.0 * K_B * freq**2 / C_M_S**2 * omega / 1e-26)
    sky = _sky(maps).replace(
        healpix=HealpixData(maps=maps, nside=NSIDE, frequencies=freqs)
    )
    cleaned = subtract_bright_sources(
        sky,
        flux_limit_jy=10.0,
        frequency_hz=150e6,
        gate_mode="per_channel",
        flux_left_radius_sigma=5.0,
        **inpaint,  # type: ignore[arg-type]
    )
    assert cleaned.healpix is not None
    out = np.asarray(cleaned.healpix.maps)
    assert not np.array_equal(out[0], maps[0])
    assert np.array_equal(out[1:], maps[1:])
    report = cleaned.provenance.source_subtraction_report
    assert report is not None and report.inpaint is not None
    if inpaint["inpaint_method"] == "harmonic":
        assert report.inpaint.iterations is not None
        assert report.inpaint.iterations[0] > 0
        assert report.inpaint.iterations[1:] == (0, 0)


def _fill_with_background(input_maps: np.ndarray, background_jy: float) -> np.ndarray:
    """Fill a 2-pixel disc with a given fitted background through the real path."""
    ledger = subtraction._SubtractionLedger(1, NSIDE)  # pyright: ignore[reportPrivateUsage]
    core = HOLES["disc of 2 pixels"]
    ledger.subtracted.append(
        subtraction._SubtractedCandidate(  # pyright: ignore[reportPrivateUsage]
            center=int(core[0]),
            channels=(0,),
            patch=core,
            core=core,
            subtracted_jy=np.array([1.0]),
            outside_jy=np.array([0.0]),
            catalog_flux_jy=None,
            width_at_bound=False,
            core_background_jy=np.full((1, core.size), background_jy),
            measure_radius_rad=RESOL,
        )
    )
    filled = input_maps.copy()
    _ = subtraction._inpaint_subtracted(  # pyright: ignore[reportPrivateUsage]
        filled,
        input_maps=input_maps,
        inpaint_mask=_mask(core)[None, :],
        settings=InpaintSettings(method="fitted_background", mask_sigma=3.0),
        ledger=ledger,
        nside=NSIDE,
        frequencies=np.array([FREQ]),
        brightness_conversion="rayleigh-jeans",
    )
    return filled


@pytest.mark.parametrize("unobserved", [0, 1, 500])
def test_a_fill_that_takes_a_positive_map_negative_is_an_error(unobserved: int) -> None:
    """Positive means positive at every finite pixel, NaN pixels aside."""
    maps = np.full((1, NPIX), 5.0)
    maps[0, NPIX - unobserved :] = np.nan
    with pytest.raises(inpainting.InpaintError, match="zero or below"):
        _ = _fill_with_background(maps, -0.5)


@pytest.mark.parametrize("value", [0.0, -1.0])
def test_a_map_with_a_pixel_at_or_below_zero_is_not_checked(value: float) -> None:
    maps = np.full((1, NPIX), 5.0)
    maps[0, -1] = value
    filled = _fill_with_background(maps, -0.5)
    assert np.all(filled[0, HOLES["disc of 2 pixels"]] < 0.0)


def test_a_channel_with_no_finite_pixel_has_nothing_to_fill_from() -> None:
    maps = np.full((1, NPIX), np.nan)
    with pytest.raises(inpainting.InpaintError, match="no known pixel"):
        _ = _fill_with_background(maps, 1.0)


@pytest.mark.parametrize("partial", [False, True], ids=["full sky", "one NaN pixel"])
def test_a_negative_fill_is_caught_on_a_partial_map(partial: bool) -> None:
    """A 30 K cliff one pixel from a 100 Jy source on 0.01 K: the fitted plane
    goes below zero in the hole. One unobserved (NaN) pixel far away must not
    switch the check off."""
    _, lat_deg = hp.pix2ang(NSIDE, np.arange(NPIX), lonlat=True)
    ra, dec = np.radians(20.0), np.radians(10.0)
    maps = np.where(np.radians(lat_deg) > dec + RESOL, 30.0, 0.01)
    centre = hp.ang2vec(np.pi / 2.0 - dec, ra)
    distance = np.arccos(np.clip(centre @ VECTORS, -1.0, 1.0))
    sigma = 1.5 * RESOL / np.sqrt(8.0 * np.log(2.0))
    shape = np.exp(-0.5 * (distance / sigma) ** 2)
    maps = maps + shape / shape.sum() * 100.0 / _jy_per_kelvin()
    if partial:
        maps[-1] = np.nan
    catalog = create_from_arrays(
        ra_rad=np.array([ra]),
        dec_rad=np.array([dec]),
        flux=np.array([100.0]),
        spectral_index=np.array([0.0]),
        ref_freq=np.array([FREQ]),
        reference_frequency=FREQ,
        precision=PrecisionConfig.double(),
        model_name="catalog",
    )
    with pytest.raises(inpainting.InpaintError, match="zero or below"):
        _ = subtract_bright_sources(
            _sky(maps),
            flux_limit_jy=10.0,
            frequency_hz=FREQ,
            gate_mode="reference",
            catalog=catalog,
            inpaint_method="fitted_background",
        )


def test_overlapping_cores_take_the_nearest_source_background() -> None:
    """Where two sources' cores overlap, each pixel takes the plane of the source
    whose centre pixel is nearer."""
    first = int(hp.ang2pix(NSIDE, np.radians(80.0), np.radians(20.0)))
    second = int(hp.ang2pix(NSIDE, np.radians(80.0), np.radians(20.0) + 2 * RESOL))
    core = hp.query_disc(NSIDE, VECTORS[:, first], 4.0 * RESOL)
    ledger = subtraction._SubtractionLedger(1, NSIDE)  # pyright: ignore[reportPrivateUsage]
    for center, background in ((first, 1.0), (second, 3.0)):
        ledger.subtracted.append(
            subtraction._SubtractedCandidate(  # pyright: ignore[reportPrivateUsage]
                center=center,
                channels=(0,),
                patch=core,
                core=core,
                subtracted_jy=np.array([1.0]),
                outside_jy=np.array([0.0]),
                catalog_flux_jy=None,
                width_at_bound=False,
                core_background_jy=np.full((1, core.size), background),
                measure_radius_rad=RESOL,
            )
        )
    values_k = subtraction._fitted_background_k(  # pyright: ignore[reportPrivateUsage]
        ledger,
        nside=NSIDE,
        frequencies=np.array([FREQ]),
        brightness_conversion="rayleigh-jeans",
        shape=(1, NPIX),
    )
    near_first = VECTORS[:, core].T @ VECTORS[:, first]
    near_second = VECTORS[:, core].T @ VECTORS[:, second]
    expected_jy = np.where(near_second > near_first, 3.0, 1.0)
    assert np.allclose(values_k[0, core] * _jy_per_kelvin(), expected_jy, rtol=1e-12)
    assert {1.0, 3.0} == set(np.round(values_k[0, core] * _jy_per_kelvin(), 9))


# --------------------------------------------------------------------------- #
# The required field and its record
# --------------------------------------------------------------------------- #


def _one_source_sky() -> SkyModel:
    centre = hp.ang2vec(np.radians(70.0), np.radians(50.0))
    distance = np.arccos(np.clip(centre @ VECTORS, -1.0, 1.0))
    sigma = 1.5 * RESOL / np.sqrt(8.0 * np.log(2.0))
    shape = np.exp(-0.5 * (distance / sigma) ** 2)
    return _sky(5.0 + shape / shape.sum() * 100.0 / _jy_per_kelvin())


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({}, "inpaint_method is required"),
        ({"inpaint_method": "harmonic"}, "needs inpaint_lmax"),
        ({"inpaint_method": "harmonic", "inpaint_lmax": 96}, "3\\*nside-1 = 95"),
        (
            {"inpaint_method": "harmonic", "inpaint_lmax": 8, "inpaint_rtol": 0.0},
            "rtol",
        ),
        (
            {
                "inpaint_method": "harmonic",
                "inpaint_lmax": 8,
                "inpaint_max_iterations": 0,
            },
            "max_iterations",
        ),
        ({"inpaint_method": "minimum_curvature", "inpaint_lmax": 8}, "inpaint_lmax"),
        ({"inpaint_method": "fitted_background", "inpaint_rtol": 1e-3}, "inpaint_rtol"),
        (
            {"inpaint_mask_sigma": 0.0, "inpaint_method": "harmonic"},
            "inpainting is off",
        ),
        ({"inpaint_mask_sigma": 0.0, "inpaint_lmax": 8}, "inpainting is off"),
        ({"inpaint_mask_sigma": -1.0}, "inpaint_mask_sigma"),
        ({"inpaint_method": "spline"}, "spline"),
    ],
)
def test_inpainting_arguments(kwargs: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        subtract_bright_sources(
            _one_source_sky(),
            flux_limit_jy=10.0,
            frequency_hz=FREQ,
            gate_mode="reference",
            flux_left_radius_sigma=5.0,
            **kwargs,  # type: ignore[arg-type]
        )


def test_inpainting_off_needs_no_method_and_records_none() -> None:
    cleaned = subtract_bright_sources(
        _one_source_sky(),
        flux_limit_jy=10.0,
        frequency_hz=FREQ,
        gate_mode="reference",
        flux_left_radius_sigma=5.0,
        inpaint_mask_sigma=0.0,
    )
    report = cleaned.provenance.source_subtraction_report
    assert report is not None
    assert report.inpaint is None
    assert cleaned.provenance.source_subtraction_method == "gaussian_fit"


def test_the_settings_are_recorded_and_saved(tmp_path: object) -> None:
    from pathlib import Path

    from radiosim.core.sky.io import load_skyh5, save_skyh5

    cleaned = subtract_bright_sources(
        _one_source_sky(),
        flux_limit_jy=10.0,
        frequency_hz=FREQ,
        gate_mode="reference",
        flux_left_radius_sigma=5.0,
        inpaint_method="harmonic",
        inpaint_lmax=24,
        inpaint_rtol=1e-7,
    )
    report = cleaned.provenance.source_subtraction_report
    assert report is not None and report.inpaint is not None
    assert report.inpaint.method == "harmonic"
    assert report.inpaint.lmax == 24
    assert report.inpaint.rtol == 1e-7
    assert report.inpaint.max_iterations == inpainting.DEFAULT_HARMONIC_MAX_ITERATIONS
    assert report.inpaint.iterations is not None and report.inpaint.iterations[0] > 0
    assert SourceSubtractionReport.from_dict(report.to_dict()) == report
    path = Path(str(tmp_path)) / "subtracted.skyh5"
    save_skyh5(cleaned, str(path))
    reloaded = load_skyh5(str(path), precision=PrecisionConfig.double())
    assert reloaded.provenance.source_subtraction_report == report


def test_inpaint_settings_are_validated() -> None:
    with pytest.raises(ValueError, match="harmonic fill records"):
        InpaintSettings(method="harmonic", mask_sigma=3.0, lmax=8)
    with pytest.raises(ValueError, match="harmonic fill only"):
        InpaintSettings(method="minimum_curvature", mask_sigma=3.0, lmax=8)
    with pytest.raises(ValueError, match="method"):
        InpaintSettings(method="spline", mask_sigma=3.0)


def test_a_sparse_map_is_refused_before_inpainting() -> None:
    sky = _one_source_sky()
    assert sky.healpix is not None
    pixels = np.arange(NPIX // 2)
    sparse = sky.replace(
        healpix=HealpixData(
            maps=np.asarray(sky.healpix.maps)[:, pixels],
            nside=NSIDE,
            frequencies=np.array([FREQ]),
            hpx_inds=pixels,
        )
    )
    with pytest.raises(ValueError, match="dense"):
        subtract_bright_sources(
            sparse,
            flux_limit_jy=10.0,
            frequency_hz=FREQ,
            gate_mode="reference",
            flux_left_radius_sigma=5.0,
            inpaint_method="minimum_curvature",
        )


def test_catalog_route_states_the_method_too() -> None:
    centre_ra, centre_dec = np.radians(50.0), np.radians(20.0)
    catalog = create_from_arrays(
        ra_rad=np.array([centre_ra]),
        dec_rad=np.array([centre_dec]),
        flux=np.array([100.0]),
        spectral_index=np.array([0.0]),
        ref_freq=np.array([FREQ]),
        reference_frequency=FREQ,
        precision=PrecisionConfig.double(),
        model_name="catalog",
    )
    with pytest.raises(ValueError, match="inpaint_method is required"):
        subtract_bright_sources(
            _one_source_sky(),
            flux_limit_jy=10.0,
            frequency_hz=FREQ,
            gate_mode="reference",
            catalog=catalog,
        )
