"""Gate modes, the subtraction report, and the per-channel catalogue cut.

Every sky is a constant background plus Gaussians written pixel by pixel so that
their pixels sum to a chosen flux density. The kelvin-per-jansky factor is
computed from the Rayleigh-Jeans law here, so the flux left in a map is read
independently of the code under test.
"""

from __future__ import annotations

import dataclasses
import json
import logging

import healpy as hp
import numpy as np
import pytest
from scipy.constants import c as C_M_S
from scipy.constants import k as K_B

from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky import (
    HealpixData,
    MonopoleConvention,
    PointSpectrum,
    SkyModel,
    SkyProvenance,
    SourceSubtractionReport,
    SourceSubtractionStatus,
    SubtractionGateMode,
    UnremovedSource,
    create_from_arrays,
    prepare_sky_model,
    subtract_bright_sources,
)
from radiosim.core.sky.combine.disjointness import check_physical_disjointness
from radiosim.core.sky.combine.merge import merge_provenance
from radiosim.core.sky.combine.threshold_cut import cut_catalogs_per_channel
from radiosim.core.sky.operations import subtraction
from radiosim.core.sky.operations.subtraction import _detect_local_maxima_above
from radiosim.core.sky.support.frequencies import (
    OffGridFrequencyError,
    match_channel_index,
)

PRECISION = PrecisionConfig.extended()
NSIDE = 32
NPIX = hp.nside2npix(NSIDE)
RESOL = hp.nside2resol(NSIDE)
OMEGA = 4.0 * np.pi / NPIX
BACKGROUND_K = 5.0
BAND = (100e6, 150e6, 200e6)
LIMIT_JY = 10.0
PIXEL_VECTORS = np.array(hp.pix2vec(NSIDE, np.arange(NPIX)))
# Well-separated positions away from the poles (plain degree values).
RA = np.radians([20.0, 80.0, 140.0, 200.0])
DEC = np.radians([10.0, -20.0, 30.0, -5.0])


def _jy_per_kelvin(freq_hz: float) -> float:
    """Jy in one pixel per kelvin of Rayleigh-Jeans brightness."""
    return 2.0 * K_B * freq_hz**2 / C_M_S**2 * OMEGA / 1e-26


def _gaussian(ra: float, dec: float, fwhm_pix: float) -> np.ndarray:
    centre = hp.ang2vec(np.pi / 2.0 - dec, ra)
    distance = np.arccos(np.clip(centre @ PIXEL_VECTORS, -1.0, 1.0))
    sigma = fwhm_pix * RESOL / np.sqrt(8.0 * np.log(2.0))
    shape = np.exp(-0.5 * (distance / sigma) ** 2)
    return shape / shape.sum()


def _sky(
    sources: list[tuple[float, float, object]],
    frequencies: tuple[float, ...] = BAND,
    *,
    fwhm_pix: float = 1.5,
) -> SkyModel:
    """Background plus sources ``(ra, dec, flux per channel in Jy)``."""
    maps = np.full((len(frequencies), NPIX), BACKGROUND_K)
    for ra, dec, flux in sources:
        shape = _gaussian(ra, dec, fwhm_pix)
        per_channel = np.broadcast_to(np.asarray(flux, float), (len(frequencies),))
        for k, freq in enumerate(frequencies):
            maps[k] += shape * per_channel[k] / _jy_per_kelvin(freq)
    return SkyModel(
        healpix=HealpixData(
            maps=maps, nside=NSIDE, frequencies=np.array(frequencies, float)
        ),
        model_name="diffuse",
        brightness_conversion="rayleigh-jeans",
        provenance=SkyProvenance(
            angular_resolution_rad=(RESOL, np.pi),
            monopole_convention=MonopoleConvention.ABSOLUTE_NO_CMB,
            source_subtraction=SourceSubtractionStatus.NONE,
        ),
        precision=PRECISION,
    )


def _catalog(
    ra: np.ndarray,
    dec: np.ndarray,
    flux: np.ndarray,
    *,
    alpha: np.ndarray | float = 0.0,
    ref_hz: float = 150e6,
    **columns: object,
) -> SkyModel:
    ra = np.atleast_1d(np.asarray(ra, float))
    n = ra.size
    catalog = create_from_arrays(
        ra_rad=ra,
        dec_rad=np.atleast_1d(np.asarray(dec, float)),
        flux=np.broadcast_to(np.asarray(flux, float), n).copy(),
        spectral_index=np.broadcast_to(np.asarray(alpha, float), n).copy(),
        ref_freq=np.full(n, ref_hz),
        reference_frequency=ref_hz,
        precision=PRECISION,
        model_name="catalog",
        **columns,
    )
    return catalog.replace(
        provenance=catalog.provenance.replace(
            flux_completeness_jy=(1.0, 1.0e6),
            flux_completeness_freq_hz=ref_hz,
            angular_resolution_rad=(0.0, RESOL),
            monopole_convention=MonopoleConvention.ABSOLUTE_NO_CMB,
        )
    )


def _maps(sky: SkyModel) -> np.ndarray:
    assert sky.healpix is not None
    return np.asarray(sky.healpix.maps)


def _flux_jy(sky: SkyModel, channel: int = 0) -> float:
    """Total flux above the background, in Jy."""
    assert sky.healpix is not None
    freq = float(sky.healpix.frequencies[channel])
    return float(np.sum(_maps(sky)[channel] - BACKGROUND_K) * _jy_per_kelvin(freq))


def _subtract(sky: SkyModel, mode: str = "reference", **kwargs: object) -> SkyModel:
    kwargs.setdefault("flux_limit_jy", LIMIT_JY)
    kwargs.setdefault("frequency_hz", 150e6)
    if kwargs.get("inpaint_mask_sigma", 3.0) != 0:
        kwargs.setdefault("inpaint_method", "minimum_curvature")
    if kwargs.get("catalog") is None:
        kwargs.setdefault("flux_left_radius_sigma", 5.0)
    return subtract_bright_sources(sky, gate_mode=mode, **kwargs)  # type: ignore[arg-type]


def _report(sky: SkyModel) -> SourceSubtractionReport:
    report = sky.provenance.source_subtraction_report
    assert report is not None
    return report


MODES = ("reference", "per_channel")


# --------------------------------------------------------------------------- #
# gate_mode is required
# --------------------------------------------------------------------------- #


def test_gate_mode_has_no_default() -> None:
    with pytest.raises(TypeError, match="gate_mode"):
        subtract_bright_sources(  # type: ignore[call-arg]
            _sky([]), flux_limit_jy=LIMIT_JY, frequency_hz=150e6
        )


def test_unknown_gate_mode_is_rejected() -> None:
    with pytest.raises(ValueError, match="nearest"):
        _subtract(_sky([]), "nearest")


@pytest.mark.parametrize("mode", MODES)
def test_gate_mode_is_recorded(mode: str) -> None:
    prov = _subtract(_sky([(RA[0], DEC[0], 30.0)]), mode).provenance
    assert prov.source_subtraction_gate_mode is SubtractionGateMode(mode)
    assert prov.source_subtraction is SourceSubtractionStatus.ABOVE_THRESHOLD
    assert f"gate_mode={mode}" in (prov.notes or "")


# --------------------------------------------------------------------------- #
# A source that fails the gate is never touched
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("mode", MODES)
def test_gate_failed_source_is_bit_identical(mode: str) -> None:
    sky = _sky([(RA[0], DEC[0], 8.0)])
    cleaned = _subtract(sky, mode)
    assert np.array_equal(_maps(cleaned), _maps(sky))
    report = _report(cleaned)
    assert report.n_candidates == 1
    assert report.n_below_threshold == (1, 1, 1)


@pytest.mark.parametrize("mode", MODES)
def test_gate_failed_source_survives_next_to_a_removed_one(mode: str) -> None:
    sky = _sky([(RA[0], DEC[0], 50.0), (RA[1], DEC[1], 8.0)])
    cleaned = _subtract(sky, mode)
    disc = hp.query_disc(NSIDE, hp.ang2vec(np.pi / 2 - DEC[1], RA[1]), 0.5)
    assert np.array_equal(_maps(cleaned)[:, disc], _maps(sky)[:, disc])
    for channel in range(3):
        assert _flux_jy(cleaned, channel) == pytest.approx(8.0, abs=0.05)


# Falling and rising source, 10 Jy limit: which channels hold >= 10 Jy.
CROSSING = {
    "falling": ((20.0, 8.0, 4.0), (True, False, False)),
    "rising": ((4.0, 8.0, 20.0), (False, False, True)),
}


@pytest.mark.parametrize("shape", sorted(CROSSING))
@pytest.mark.parametrize("threshold_channel", [0, 1, 2])
@pytest.mark.parametrize("guided", [False, True], ids=["detection", "catalog"])
@pytest.mark.parametrize("mode", MODES)
def test_source_crossing_the_threshold_inside_the_band(
    mode: str, guided: bool, threshold_channel: int, shape: str
) -> None:
    flux, above = CROSSING[shape]
    sky = _sky([(RA[0], DEC[0], flux)])
    catalog = None
    if guided:
        catalog = _catalog(RA[:1], DEC[:1], np.array([1.0]))
        assert catalog.point is not None
        catalog = catalog.replace(
            point=dataclasses.replace(
                catalog.point,
                spectrum=PointSpectrum(
                    flux=np.array(flux)[:, None], frequencies=np.array(BAND)
                ),
            )
        )
    cleaned = _subtract(
        sky, mode, frequency_hz=BAND[threshold_channel], catalog=catalog
    )
    expected = above if mode == "per_channel" else (above[threshold_channel],) * 3
    for channel, removed in enumerate(expected):
        if removed:
            assert abs(_flux_jy(cleaned, channel)) < 0.01
        else:
            assert np.array_equal(_maps(cleaned)[channel], _maps(sky)[channel])
    assert (
        cleaned.provenance.source_subtraction is SourceSubtractionStatus.ABOVE_THRESHOLD
    )


def test_nested_map_gives_the_reordered_ring_result() -> None:
    ring = _sky([(RA[0], DEC[0], CROSSING["falling"][0])])
    assert ring.healpix is not None
    nest = ring.replace(healpix=ring.healpix.reordered("nest"))
    from_ring = _subtract(ring, "per_channel")
    from_nest = _subtract(nest, "per_channel")
    assert from_nest.healpix is not None and from_nest.healpix.ordering == "nest"
    for channel in range(3):
        assert np.array_equal(
            hp.reorder(_maps(from_nest)[channel], n2r=True), _maps(from_ring)[channel]
        )
    assert _report(from_nest) == _report(from_ring)


def test_per_channel_inpainting_masks_differ_between_channels() -> None:
    sky = _sky([(RA[0], DEC[0], (30.0, 4.0, 4.0)), (RA[1], DEC[1], (4.0, 4.0, 30.0))])
    cleaned = _subtract(sky, "per_channel")
    changed = _maps(cleaned) != _maps(sky)
    near = [
        hp.query_disc(NSIDE, hp.ang2vec(np.pi / 2 - DEC[i], RA[i]), 0.3) for i in (0, 1)
    ]
    assert [bool(changed[k, near[0]].any()) for k in range(3)] == [True, False, False]
    assert [bool(changed[k, near[1]].any()) for k in range(3)] == [False, False, True]


def test_moving_peak_is_one_per_channel_candidate() -> None:
    """One source whose brightest pixel differs between channels is fitted once."""
    pixel = int(hp.ang2pix(NSIDE, np.pi / 2 - DEC[0], RA[0]))
    neighbour = int(hp.get_all_neighbours(NSIDE, pixel)[0])
    vector = np.array(hp.pix2vec(NSIDE, pixel)) + np.array(hp.pix2vec(NSIDE, neighbour))
    theta, phi = hp.vec2ang(vector)
    sky = _sky([(float(phi[0]), float(np.pi / 2 - theta[0]), 50.0)])
    maps = _maps(sky).copy()
    for channel, brightest in enumerate((pixel, neighbour, pixel)):
        maps[channel, brightest] += 1e-3 * maps[channel, brightest]
    assert [int(np.argmax(row)) for row in maps] == [pixel, neighbour, pixel]
    sky = sky.replace(healpix=sky.healpix.replace(maps=maps))
    cleaned = _subtract(sky, "per_channel")
    assert _report(cleaned).n_candidates == 1
    for channel in range(3):
        assert abs(_flux_jy(cleaned, channel)) < 0.1


def test_catalog_gate_follows_the_declared_log_polynomial() -> None:
    """Curvature moves the source across the limit; the power law would not."""
    # log10(S/30) = -0.7 x - 8 x^2 with x = log10(150/300).
    x = np.log10(0.5)
    flux_at_threshold = 30.0 * 10.0 ** (-0.7 * x - 8.0 * x**2)
    assert flux_at_threshold < LIMIT_JY < 30.0 * 10.0 ** (-0.7 * x)
    catalog = _catalog(
        RA[:1],
        DEC[:1],
        np.array([30.0]),
        alpha=-0.7,
        ref_hz=300e6,
        spectral_coeffs=np.array([[-0.7, -8.0]]),
    )
    sky = _sky([(RA[0], DEC[0], flux_at_threshold)], (150e6,))
    cleaned = _subtract(sky, catalog=catalog)
    assert np.array_equal(_maps(cleaned), _maps(sky))


# --------------------------------------------------------------------------- #
# Rejected inputs
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    ("frequency_hz", "tolerance_hz", "matches"),
    [
        (150e6, 1.0, True),
        (150e6 + 1.0, 1.0, True),
        (150e6 - 1.0, 1.0, True),
        (150e6 + 1.5, 1.0, False),
        (150e6 + 1.5, 2.0, True),
        (150e6 + 1.0, 0.0, False),
        (180e6, 1.0, False),
    ],
)
def test_threshold_frequency_must_be_a_channel(
    mode: str, frequency_hz: float, tolerance_hz: float, matches: bool
) -> None:
    sky = _sky([])
    if matches:
        cleaned = _subtract(
            sky, mode, frequency_hz=frequency_hz, frequency_tolerance_hz=tolerance_hz
        )
        assert _report(cleaned).frequency_tolerance_hz == tolerance_hz
    else:
        with pytest.raises(ValueError, match="matches no channel within"):
            _subtract(
                sky,
                mode,
                frequency_hz=frequency_hz,
                frequency_tolerance_hz=tolerance_hz,
            )


def test_match_channel_index_names_the_request_and_the_nearest_channel() -> None:
    axis = np.array([200e6, 100e6, 150e6])
    assert match_channel_index(axis, 100e6 + 0.5, label="x") == 1
    with pytest.raises(
        OffGridFrequencyError,
        match=r"x: .*\[120000000\] Hz \(120000000 Hz: nearest channel 100000000 Hz, "
        r"2e\+07 Hz away\)",
    ):
        match_channel_index(axis, 120e6, label="x")
    with pytest.raises(ValueError, match="no channels"):
        match_channel_index(np.zeros(0), 120e6, label="x")
    for bad in (-1.0, np.inf, np.nan):
        with pytest.raises(ValueError, match="tolerance"):
            match_channel_index(axis, 100e6, tolerance_hz=bad, label="x")


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("kind", ["empty", "healpix_only"])
def test_catalog_without_point_sources_is_rejected(mode: str, kind: str) -> None:
    sky = _sky([(RA[0], DEC[0], 5.0)])
    catalog = (
        _catalog(np.zeros(0), np.zeros(0), np.zeros(0)) if kind == "empty" else _sky([])
    )
    with pytest.raises(ValueError, match="catalog has no point sources"):
        _subtract(sky, mode, catalog=catalog)


@pytest.mark.parametrize("mode", MODES)
def test_sampled_catalog_must_hold_every_channel(mode: str) -> None:
    catalog = _catalog(RA[:1], DEC[:1], np.array([50.0]))
    assert catalog.point is not None
    catalog = catalog.replace(
        point=dataclasses.replace(
            catalog.point,
            spectrum=PointSpectrum(
                flux=np.full((2, 1), 50.0), frequencies=np.array(BAND[:2])
            ),
        )
    )
    with pytest.raises(
        OffGridFrequencyError, match=r"matches no channel within 1 Hz: \[200000000\]"
    ):
        _subtract(_sky([(RA[0], DEC[0], 50.0)]), mode, catalog=catalog)


# --------------------------------------------------------------------------- #
# The report tells the truth about what was and was not removed
# --------------------------------------------------------------------------- #


def test_max_sources_reports_the_dropped_catalog_sources() -> None:
    flux = np.array([100.0, 40.0, 20.0])
    sky = _sky(list(zip(RA[:3], DEC[:3], flux, strict=True)), (150e6,))
    cleaned = _subtract(sky, catalog=_catalog(RA[:3], DEC[:3], flux), max_sources=1)
    assert _flux_jy(cleaned) == pytest.approx(60.0, abs=0.1)
    assert cleaned.provenance.source_subtraction is SourceSubtractionStatus.INCOMPLETE
    report = _report(cleaned)
    assert (report.n_candidates, report.n_removed, report.n_not_removed) == (
        3,
        (1,),
        (2,),
    )
    assert {u.reason for u in report.unremoved} == {"max_sources"}
    assert sorted(u.expected_jy[0] for u in report.unremoved if u.expected_jy) == [
        20.0,
        40.0,
    ]
    for entry in report.unremoved:
        offsets = np.hypot(
            (entry.lon_rad - RA[:3]) * np.cos(DEC[:3]), entry.lat_rad - DEC[:3]
        )
        assert offsets.min() < RESOL
        assert entry.removed_jy == (0.0,)


def test_max_sources_reports_the_dropped_detections() -> None:
    sky = _sky([(RA[0], DEC[0], 100.0), (RA[1], DEC[1], 40.0)])
    cleaned = _subtract(sky, "per_channel", max_sources=1)
    assert cleaned.provenance.source_subtraction is SourceSubtractionStatus.INCOMPLETE
    (entry,) = _report(cleaned).unremoved
    assert (entry.reason, entry.channels, entry.expected_jy) == (
        "max_sources",
        (0, 1, 2),
        None,
    )


@pytest.mark.parametrize("guided", [False, True], ids=["detection", "catalog"])
@pytest.mark.parametrize("reason", ["patch_too_small", "fit_failed"])
def test_source_that_could_not_be_fitted_is_reported(
    reason: str, guided: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    sky = _sky([(RA[0], DEC[0], 100.0)], (150e6,))
    kwargs: dict[str, object] = {}
    if guided:
        kwargs["catalog"] = _catalog(RA[:1], DEC[:1], np.array([100.0]))
    if reason == "patch_too_small":
        kwargs["patch_radius_rad"] = 0.3 * RESOL
    else:
        real_fit = subtraction._fit_multifreq_gaussian
        monkeypatch.setattr(
            subtraction,
            "_fit_multifreq_gaussian",
            lambda *a, **k: (real_fit(*a, **k)[0], False),
        )
    cleaned = _subtract(sky, **kwargs)
    assert np.array_equal(_maps(cleaned), _maps(sky))
    assert cleaned.provenance.source_subtraction is SourceSubtractionStatus.INCOMPLETE
    (entry,) = _report(cleaned).unremoved
    assert entry.reason == reason
    assert entry.expected_jy == ((100.0,) if guided else None)


def test_unfitted_catalog_source_is_below_threshold_where_its_flux_is() -> None:
    sky = _sky([(RA[0], DEC[0], 100.0)])
    catalog = _catalog(RA[:1], DEC[:1], np.array([20.0]), alpha=-2.0, ref_hz=100e6)
    cleaned = _subtract(
        sky, "per_channel", catalog=catalog, patch_radius_rad=0.3 * RESOL
    )
    # 20 Jy at 100 MHz, 8.9 at 150 MHz, 5 at 200 MHz.
    report = _report(cleaned)
    assert report.n_not_removed == (1, 0, 0)
    assert report.n_below_threshold == (0, 1, 1)
    assert report.unremoved[0].channels == (0,)


@pytest.mark.parametrize("offset_pix", [0.0, 1.0, 2.0, 2.5, 3.0, 4.0, 6.0, 10.0])
@pytest.mark.parametrize("limit_jy", [0.1, 8.6, 8.7, 10.0])
def test_misplaced_catalog_position(offset_pix: float, limit_jy: float) -> None:
    """The status, and the flux reported, follow the flux left in the map."""
    sky = _sky([(RA[0], DEC[0], 100.0)], (150e6,))
    catalog = _catalog(RA[:1], DEC[:1] + offset_pix * RESOL, np.array([100.0]))
    cleaned = _subtract(sky, catalog=catalog, flux_limit_jy=limit_jy)
    left = _flux_jy(cleaned)
    if left >= limit_jy:
        assert (
            cleaned.provenance.source_subtraction is SourceSubtractionStatus.INCOMPLETE
        )
        (entry,) = _report(cleaned).unremoved
        assert entry.reason == "flux_left"
        assert entry.expected_jy == (100.0,)
        assert 100.0 - entry.removed_jy[0] == pytest.approx(left, abs=1e-9)
    else:
        assert (
            cleaned.provenance.source_subtraction
            is SourceSubtractionStatus.ABOVE_THRESHOLD
        )
    # The sample covers both outcomes: with the minimum-curvature fill 8.66 Jy
    # stay at 2.5 pixels.
    if offset_pix == 2.5:
        assert 8.6 < left < 8.7
    if offset_pix >= 3.0:
        assert left > 40.0


def test_flux_outside_the_patch_is_reported_without_a_catalog() -> None:
    """A source wider than the fitting patch is only partly subtracted."""
    sky = _sky([(RA[0], DEC[0], 100.0)], (150e6,), fwhm_pix=4.0)
    left = None
    # The fitted background fills the hole without the source's wings; 11.65 Jy
    # stay outside the patch.
    for limit_jy, status in (
        (10.0, SourceSubtractionStatus.INCOMPLETE),
        (12.0, SourceSubtractionStatus.ABOVE_THRESHOLD),
    ):
        cleaned = _subtract(
            sky,
            flux_limit_jy=limit_jy,
            detection_peak_fraction=0.1,
            inpaint_method="fitted_background",
        )
        left = _flux_jy(cleaned)
        assert cleaned.provenance.source_subtraction is status
        assert (left >= limit_jy) is (status is SourceSubtractionStatus.INCOMPLETE)


@pytest.mark.parametrize(
    ("fwhm_pix", "min_left_jy"), [(6.0, 40.0), (7.0, 50.0), (8.0, 59.0)]
)
def test_source_wider_than_the_width_bound_is_not_reported_removed(
    fwhm_pix: float, min_left_jy: float
) -> None:
    """Detection: a fit whose width ends on its bound cannot vouch for the flux.

    The fit's width is capped at FWHM 5 pixels. Inpainting lowers the core of a
    wider source and cancels the fitted Gaussian's flux outside the patch, so the
    old accounting saw nothing left while 40 to 59 Jy stayed in the map.
    """
    sky = _sky([(RA[0], DEC[0], 100.0)], (150e6,), fwhm_pix=fwhm_pix)
    cleaned = _subtract(sky)
    left = _flux_jy(cleaned)
    assert left > min_left_jy
    assert cleaned.provenance.source_subtraction is SourceSubtractionStatus.INCOMPLETE
    report = _report(cleaned)
    assert report.n_removed == (0,)
    (entry,) = report.unremoved
    assert entry.reason == "width_at_bound"
    assert entry.expected_jy is None
    assert abs(entry.removed_jy[0] - (100.0 - left)) <= 1e-9


def test_source_at_the_width_bound_is_refused_beside_its_catalog() -> None:
    sky = _sky([(RA[0], DEC[0], 100.0)], (150e6,), fwhm_pix=7.0)
    cleaned = _subtract(sky)
    catalog = _catalog(RA[:1], DEC[:1], np.array([100.0]))
    catalog = catalog.replace(
        provenance=catalog.provenance.replace(flux_completeness_jy=(10.0, 1e6))
    )
    with pytest.raises(ValueError, match="source_subtraction=INCOMPLETE"):
        _ = prepare_sky_model([cleaned, catalog])
    # Control: let through, the source is counted once and a half.
    combined = prepare_sky_model(
        [cleaned, catalog], representation="healpix_map", mixed_model_policy="allow"
    )
    assert _flux_jy(combined) > 100.0 + 4.0 * LIMIT_JY


def test_width_bound_does_not_judge_a_catalog_source() -> None:
    """With a catalogue its flux is the reference, so the shortfall is reported."""
    sky = _sky([(RA[0], DEC[0], 100.0)], (150e6,), fwhm_pix=7.0)
    cleaned = _subtract(sky, catalog=_catalog(RA[:1], DEC[:1], np.array([100.0])))
    (entry,) = _report(cleaned).unremoved
    assert entry.reason == "flux_left"
    assert abs(100.0 - entry.removed_jy[0] - _flux_jy(cleaned)) <= 1e-9


def _elliptical_gaussian(
    ra: float, dec: float, fwhm_east_pix: float, fwhm_north_pix: float
) -> np.ndarray:
    """Unit-sum Gaussian with separate widths along local east and north."""
    east = np.array([-np.sin(ra), np.cos(ra), 0.0])
    north = np.array(
        [-np.sin(dec) * np.cos(ra), -np.sin(dec) * np.sin(ra), np.cos(dec)]
    )
    to_sigma = RESOL / np.sqrt(8.0 * np.log(2.0))
    x = (east @ PIXEL_VECTORS) / (fwhm_east_pix * to_sigma)
    y = (north @ PIXEL_VECTORS) / (fwhm_north_pix * to_sigma)
    centre = np.array([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])
    front = centre @ PIXEL_VECTORS > 0.0
    shape = np.where(front, np.exp(-0.5 * (x**2 + y**2)), 0.0)
    return shape / shape.sum()


def test_width_bound_reads_the_major_width() -> None:
    """An elongated source is on the bound along its long axis only."""
    shape = _elliptical_gaussian(RA[0], DEC[0], 8.0, 2.0)
    maps = np.full((1, NPIX), BACKGROUND_K) + shape * 100.0 / _jy_per_kelvin(150e6)
    sky = _sky([], (150e6,)).replace(
        healpix=HealpixData(maps=maps, nside=NSIDE, frequencies=np.array([150e6]))
    )
    cleaned = _subtract(sky)
    assert _flux_jy(cleaned) >= LIMIT_JY
    assert [e.reason for e in _report(cleaned).unremoved] == ["width_at_bound"]


def test_width_at_bound_takes_precedence_over_blended() -> None:
    """Two detected candidates share pixels; the one on the bound says so."""
    ledger = subtraction._SubtractionLedger(1, NSIDE)  # pyright: ignore[reportPrivateUsage]
    flux = np.zeros((1, NPIX))
    # Twice the limit left in the pixels both patches hold, on a zero background.
    flux[0, 12:16] = 2.0 * LIMIT_JY / 4.0
    for center, at_bound in ((0, True), (10, False)):
        ledger.subtracted.append(
            subtraction._SubtractedCandidate(  # pyright: ignore[reportPrivateUsage]
                center=center,
                channels=(0,),
                patch=np.arange(center, center + 20),
                core=np.arange(center, center + 4),
                subtracted_jy=np.array([100.0]),
                outside_jy=np.array([2.0 * LIMIT_JY]),
                catalog_flux_jy=None,
                width_at_bound=at_bound,
                core_background_jy=np.full((1, 4), np.nan),
                measure_radius_rad=RESOL,
            )
        )
    subtraction._account_for_subtracted(  # pyright: ignore[reportPrivateUsage]
        ledger, subtracted_flux_jy=flux, final_flux_jy=flux, flux_limit_jy=LIMIT_JY
    )
    assert ledger.removed.tolist() == [0]
    x, y, z = PIXEL_VECTORS[:, [0, 10]]
    expected = np.column_stack([np.mod(np.arctan2(y, x), 2.0 * np.pi), np.arcsin(z)])
    got = np.array([(e.lon_rad, e.lat_rad) for e in ledger.unremoved])
    assert np.allclose(got, expected)
    assert [e.reason for e in ledger.unremoved] == ["width_at_bound", "blended"]


@pytest.mark.parametrize(
    ("put_back_jy", "reason"),
    [
        (15.0, "flux_left"),
        (-15.0, "over_subtracted"),
        (LIMIT_JY, "flux_left"),
        (-LIMIT_JY, "over_subtracted"),
        (9.0, None),
        (-9.0, None),
    ],
)
def test_detection_balance_counts_what_inpainting_put_back(
    put_back_jy: float, reason: str | None
) -> None:
    """Flux unaccounted for in either direction, from inpainting alone."""
    ledger = subtraction._SubtractionLedger(1, NSIDE)  # pyright: ignore[reportPrivateUsage]
    core = np.arange(4)
    after_subtraction = np.zeros((1, NPIX))
    after_inpainting = after_subtraction.copy()
    after_inpainting[0, core] += put_back_jy / core.size
    ledger.subtracted.append(
        subtraction._SubtractedCandidate(  # pyright: ignore[reportPrivateUsage]
            center=0,
            channels=(0,),
            patch=np.arange(20),
            core=core,
            subtracted_jy=np.array([100.0]),
            outside_jy=np.array([0.0]),
            catalog_flux_jy=None,
            width_at_bound=False,
            core_background_jy=np.full((1, core.size), np.nan),
            measure_radius_rad=RESOL,
        )
    )
    subtraction._account_for_subtracted(  # pyright: ignore[reportPrivateUsage]
        ledger,
        subtracted_flux_jy=after_subtraction,
        final_flux_jy=after_inpainting,
        flux_limit_jy=LIMIT_JY,
    )
    if reason is None:
        assert ledger.removed.tolist() == [1]
        assert ledger.unremoved == []
    else:
        assert ledger.removed.tolist() == [0]
        (entry,) = ledger.unremoved
        assert entry.reason == reason
        assert abs(entry.removed_jy[0] - (100.0 - put_back_jy)) <= 1e-12


def test_catalog_source_exactly_at_the_threshold_is_removed() -> None:
    sky = _sky([(RA[0], DEC[0], LIMIT_JY)], (150e6,))
    at = _subtract(sky, catalog=_catalog(RA[:1], DEC[:1], np.array([LIMIT_JY])))
    assert _report(at).n_removed == (1,)
    assert _flux_jy(at) < 0.01 * LIMIT_JY
    below = np.nextafter(LIMIT_JY, 0.0)
    kept = _subtract(sky, catalog=_catalog(RA[:1], DEC[:1], np.array([below])))
    # Below the threshold in every channel, so not a candidate at all.
    assert _report(kept).n_candidates == 0
    assert np.array_equal(_maps(kept), _maps(sky))


def test_removing_more_than_the_catalog_flux_is_reported() -> None:
    sky = _sky([(RA[0], DEC[0], 100.0)], (150e6,))
    cleaned = _subtract(sky, catalog=_catalog(RA[:1], DEC[:1], np.array([80.0])))
    assert cleaned.provenance.source_subtraction is SourceSubtractionStatus.INCOMPLETE
    (entry,) = _report(cleaned).unremoved
    assert entry.reason == "over_subtracted"
    assert entry.expected_jy == (80.0,)
    assert entry.removed_jy[0] == pytest.approx(100.0 - _flux_jy(cleaned), abs=1e-9)


def test_pair_with_overlapping_patches_is_fitted_together() -> None:
    """Fitted apart, each fit held part of the other and 40 Jy or more stayed."""
    dec = np.array([DEC[0], DEC[0] + 3.0 * RESOL])
    ra = np.array([RA[0], RA[0]])
    flux = np.array([100.0, 60.0])
    sky = _sky(list(zip(ra, dec, flux, strict=True)), (150e6,))
    cleaned = _subtract(sky, catalog=_catalog(ra, dec, flux))
    assert abs(_flux_jy(cleaned)) < 0.1
    assert _report(cleaned).n_removed == (2,)
    assert _report(cleaned).unremoved == ()


def test_sources_sharing_a_pixel_are_one_candidate() -> None:
    sky = _sky([(RA[0], DEC[0], 50.0)], (150e6,))
    catalog = _catalog(
        np.repeat(RA[0], 3), np.repeat(DEC[0], 3), np.array([30.0, 20.0, 1.0])
    )
    cleaned = _subtract(sky, catalog=catalog)
    assert _report(cleaned).n_candidates == 1
    assert (
        cleaned.provenance.source_subtraction is SourceSubtractionStatus.ABOVE_THRESHOLD
    )


def test_incomplete_subtraction_is_logged_and_refused_by_the_combination(
    caplog: pytest.LogCaptureFixture,
) -> None:
    flux = np.array([100.0, 40.0])
    sky = _sky(list(zip(RA[:2], DEC[:2], flux, strict=True)), (150e6,))
    catalog = _catalog(RA[:2], DEC[:2], flux)
    with caplog.at_level(logging.WARNING):
        cleaned = _subtract(sky, catalog=catalog, max_sources=1)
    assert "source_subtraction=INCOMPLETE" in caplog.text
    complete = catalog.replace(
        provenance=catalog.provenance.replace(flux_completeness_jy=(10.0, 1e6))
    )
    with pytest.raises(ValueError, match="source_subtraction=INCOMPLETE"):
        prepare_sky_model([cleaned, complete])
    prepare_sky_model([_subtract(sky, catalog=catalog), complete])


def test_report_round_trips_through_json() -> None:
    flux = np.array([100.0, 40.0])
    sky = _sky(list(zip(RA[:2], DEC[:2], flux, strict=True)))
    prov = _subtract(
        sky, "per_channel", catalog=_catalog(RA[:2], DEC[:2], flux), max_sources=1
    ).provenance
    restored = SkyProvenance.from_dict(json.loads(json.dumps(prov.to_dict())))
    assert restored.source_subtraction_report == prov.source_subtraction_report
    assert restored.source_subtraction_gate_mode is SubtractionGateMode.PER_CHANNEL
    assert restored.source_subtraction is SourceSubtractionStatus.INCOMPLETE


def test_status_cannot_contradict_the_report() -> None:
    sky = _sky([(RA[0], DEC[0], 100.0), (RA[1], DEC[1], 40.0)], (150e6,))
    prov = _subtract(sky, max_sources=1).provenance
    with pytest.raises(ValueError, match="contradicts the attached"):
        prov.replace(source_subtraction=SourceSubtractionStatus.ABOVE_THRESHOLD)
    asserted = prov.replace(
        source_subtraction=SourceSubtractionStatus.ABOVE_THRESHOLD,
        source_subtraction_report=None,
    )
    assert asserted.is_source_subtracted
    assert not prov.is_source_subtracted


def test_report_counts_must_add_up() -> None:
    base = {
        "candidate_origin": "catalog",
        "coordinate_frame": "icrs",
        "channel_frequencies_hz": (1e8,),
        "frequency_tolerance_hz": 1.0,
        "n_candidates": 1,
        "n_removed": (1,),
        "n_below_threshold": (0,),
        "n_not_removed": (0,),
        "inpaint": None,
        "flux_left_radius_sigma": None,
    }
    assert SourceSubtractionReport(**base).is_complete  # type: ignore[arg-type]
    entry = UnremovedSource(0.0, 0.0, "fit_failed", (0,), None, (0.0,))
    for change in (
        {"n_removed": (2,)},
        {"unremoved": (entry,)},
        {"n_not_removed": (1,)},
        {"candidate_origin": "guess"},
        {"n_removed": (1, 1)},
    ):
        with pytest.raises(ValueError):
            SourceSubtractionReport(**{**base, **change})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="reason"):
        UnremovedSource(0.0, 0.0, "because", (0,), None, (0.0,))


# --------------------------------------------------------------------------- #
# Local-maximum detection
# --------------------------------------------------------------------------- #


def _blob(pixels: list[int], values: list[float]) -> np.ndarray:
    flux = np.full(NPIX, 0.5)
    flux[pixels] = values
    return flux


@pytest.mark.parametrize("nest", [False, True])
def test_equal_peak_pixels_are_one_maximum(nest: bool) -> None:
    start = 5000
    neighbours = hp.get_all_neighbours(NSIDE, start, nest=nest)
    for other in neighbours[neighbours >= 0].tolist():
        flux = _blob([start, other], [20.0, 20.0])
        found = _detect_local_maxima_above(flux, NSIDE, 1.0, nest=nest)
        assert found.tolist() == [min(start, other)]


def test_plateau_beside_a_brighter_pixel_is_not_a_maximum() -> None:
    start = 5000
    ring = [int(p) for p in hp.get_all_neighbours(NSIDE, start) if p >= 0]
    flux = _blob([start, *ring], [30.0] + [20.0] * len(ring))
    assert _detect_local_maxima_above(flux, NSIDE, 1.0).tolist() == [start]


def test_constant_map_has_no_maximum() -> None:
    assert _detect_local_maxima_above(np.full(NPIX, 9.0), NSIDE, 1.0).size == 0


def test_single_pixel_maxima_match_a_brute_force_search() -> None:
    flux = np.random.default_rng(3).normal(size=NPIX)
    expected = [
        pixel
        for pixel in range(NPIX)
        if flux[pixel] > 0.5
        and all(
            flux[pixel] > flux[n] for n in hp.get_all_neighbours(NSIDE, pixel) if n >= 0
        )
    ]
    assert len(expected) > 500
    assert _detect_local_maxima_above(flux, NSIDE, 0.5).tolist() == expected


def test_source_split_equally_over_two_pixels_is_removed() -> None:
    pixel = 5000
    neighbour = int(hp.get_all_neighbours(NSIDE, pixel)[0])
    vector = np.array(hp.pix2vec(NSIDE, pixel)) + np.array(hp.pix2vec(NSIDE, neighbour))
    theta, phi = hp.vec2ang(vector)
    sky = _sky([(float(phi[0]), float(np.pi / 2 - theta[0]), 100.0)], (150e6,))
    maps = _maps(sky).copy()
    maps[0, neighbour] = maps[0, pixel]  # exactly equal peaks
    assert np.sum(maps[0] == maps[0].max()) == 2
    sky = sky.replace(healpix=sky.healpix.replace(maps=maps))
    cleaned = _subtract(sky)
    assert abs(_flux_jy(cleaned)) < 0.05
    assert _report(cleaned).n_removed == (1,)


def test_fwhm_to_sigma_is_exact() -> None:
    sigma = 1.0 / subtraction._GAUSSIAN_FWHM_TO_SIGMA
    assert np.exp(-0.5 * (0.5 / sigma) ** 2) == pytest.approx(0.5, rel=4e-16)


# --------------------------------------------------------------------------- #
# The catalogue side of per_channel
# --------------------------------------------------------------------------- #

# S(nu) = S_100 (nu / 100 MHz)^alpha: falling, rising, always bright, always
# faint. At 100, 150, 200 MHz: 20, 8.89, 5; 4, 9, 16; 30, 30, 30; 3, 3, 3.
POP_FLUX = np.array([20.0, 4.0, 30.0, 3.0])
POP_ALPHA = np.array([-2.0, 2.0, 0.0, 0.0])


def _population_flux(channel: int) -> np.ndarray:
    return POP_FLUX * (BAND[channel] / 100e6) ** POP_ALPHA


def _population() -> tuple[SkyModel, SkyModel]:
    per_channel = np.array([_population_flux(k) for k in range(3)])
    sky = _sky([(RA[i], DEC[i], per_channel[:, i]) for i in range(4)])
    return sky, _catalog(RA, DEC, POP_FLUX, alpha=POP_ALPHA, ref_hz=100e6)


def test_catalog_enters_a_channel_only_above_the_threshold_there() -> None:
    sky, catalog = _population()
    cleaned = _subtract(sky, "per_channel", catalog=catalog)
    combined = prepare_sky_model([cleaned, catalog], representation="healpix_map")
    for channel in range(3):
        flux = _population_flux(channel)
        entered = float(np.sum(flux[flux >= LIMIT_JY]))
        change = _maps(combined)[channel] - _maps(cleaned)[channel]
        assert float(change.sum() * _jy_per_kelvin(BAND[channel])) == pytest.approx(
            entered, rel=1e-11
        )
        # Every source is counted once, to the accuracy of the Gaussian fit.
        assert _flux_jy(combined, channel) == pytest.approx(flux.sum(), abs=0.1)


def test_uncut_catalog_would_count_the_faint_channels_twice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Control: without the cut, what the map kept is added again."""
    from radiosim.core.sky.combine import engine

    sky, catalog = _population()
    cleaned = _subtract(sky, "per_channel", catalog=catalog)
    monkeypatch.setattr(engine, "cut_catalogs_per_channel", lambda models: models)
    combined = prepare_sky_model([cleaned, catalog], representation="healpix_map")
    for channel in range(3):
        flux = _population_flux(channel)
        twice = flux.sum() + flux[flux < LIMIT_JY].sum()
        assert _flux_jy(combined, channel) == pytest.approx(twice, abs=0.1)


def test_hybrid_catalog_table_is_the_cut_closed_form() -> None:
    sky, catalog = _population()
    cleaned = _subtract(sky, "per_channel", catalog=catalog)
    combined = prepare_sky_model([cleaned, catalog])
    assert combined.point is not None and combined.point.spectrum is not None
    assert combined.healpix is not None
    assert np.array_equal(_maps(combined), _maps(cleaned))
    spectrum = combined.point.spectrum
    assert spectrum.frequencies.tolist() == list(BAND)
    # The always-faint source is in no channel.
    np.testing.assert_allclose(combined.point.ra_rad, RA[:3], rtol=1e-15)
    for channel in range(3):
        flux = _population_flux(channel)[:3]
        np.testing.assert_allclose(
            spectrum.flux[channel], np.where(flux >= LIMIT_JY, flux, 0.0), rtol=1e-14
        )
    assert spectrum.stokes_q is None
    assert "cut per channel at >= 10 Jy" in (combined.provenance.notes or "")


def test_cut_keeps_polarization_with_faraday_rotation() -> None:
    sky, _ = _population()
    cleaned = _subtract(sky, "per_channel")
    rotation_measure = 0.3
    catalog = _catalog(
        RA[:1],
        DEC[:1],
        POP_FLUX[:1],
        alpha=POP_ALPHA[:1],
        ref_hz=100e6,
        stokes_q=np.array([2.0]),
        stokes_u=np.array([-1.0]),
        stokes_v=np.array([0.5]),
        rotation_measure=np.array([rotation_measure]),
    )
    # The threshold is 8 Jy here so that two channels keep the source.
    cleaned = cleaned.replace(
        provenance=cleaned.provenance.replace(
            source_subtraction_threshold_jy=8.0, source_subtraction_report=None
        )
    )
    combined = prepare_sky_model([cleaned, catalog])
    assert combined.point is not None and combined.point.spectrum is not None
    spectrum = combined.point.spectrum
    assert spectrum.stokes_q is not None and spectrum.stokes_u is not None
    assert spectrum.stokes_v is not None
    for channel, kept in enumerate((True, True, False)):
        freq = BAND[channel]
        scale = (freq / 100e6) ** -2.0
        chi = rotation_measure * (C_M_S**2) * (1.0 / freq**2 - 1.0 / 100e6**2)
        linear = (2.0 - 1.0j) * scale * np.exp(2.0j * chi) * kept
        assert spectrum.flux[channel, 0] == pytest.approx(
            20.0 * scale * kept, rel=1e-14
        )
        assert spectrum.stokes_q[channel, 0] == pytest.approx(linear.real, abs=1e-13)
        assert spectrum.stokes_u[channel, 0] == pytest.approx(linear.imag, abs=1e-13)
        assert spectrum.stokes_v[channel, 0] == pytest.approx(
            0.5 * scale * kept, rel=1e-14
        )


def test_cut_is_exact_at_the_threshold_and_idempotent() -> None:
    cleaned = _subtract(_sky([]), "per_channel")
    below = np.nextafter(LIMIT_JY, 0.0)
    catalog = _catalog(RA[:2], DEC[:2], np.array([LIMIT_JY, below]))
    once = cut_catalogs_per_channel([cleaned, catalog])[1]
    assert once.point is not None and once.point.spectrum is not None
    assert once.point.spectrum.flux.tolist() == [[LIMIT_JY]] * 3
    twice = cut_catalogs_per_channel([cleaned, once])[1]
    assert twice.point is not None and once.point.spectrum == twice.point.spectrum


def test_incomplete_per_channel_map_still_cuts_the_catalog() -> None:
    """The map kept what it did not subtract, so the catalogue is cut all the same."""
    sky, catalog = _population()
    complete = _subtract(sky, "per_channel", catalog=catalog)
    capped = _subtract(sky, "per_channel", catalog=catalog, max_sources=1)
    assert capped.provenance.source_subtraction is SourceSubtractionStatus.INCOMPLETE
    expected = cut_catalogs_per_channel([complete, catalog])[1]
    cut = cut_catalogs_per_channel([capped, catalog])[1]
    assert cut.point is not None and expected.point is not None
    assert cut.point.spectrum is not None
    assert cut.point.spectrum == expected.point.spectrum


def test_reference_maps_leave_the_catalog_alone() -> None:
    sky, catalog = _population()
    models = [_subtract(sky, "reference", catalog=catalog), catalog]
    assert cut_catalogs_per_channel(models) is models


def test_cut_applies_whatever_the_mixed_model_policy() -> None:
    sky, catalog = _population()
    cleaned = _subtract(sky, "per_channel", catalog=catalog)
    default = prepare_sky_model([cleaned, catalog], representation="healpix_map")
    allowed = prepare_sky_model(
        [cleaned, catalog], representation="healpix_map", mixed_model_policy="allow"
    )
    assert np.array_equal(_maps(default), _maps(allowed))


def test_cut_refuses_two_different_thresholds_or_grids() -> None:
    catalog = _catalog(RA[:1], DEC[:1], np.array([50.0]))
    first = _subtract(_sky([]), "per_channel")
    with pytest.raises(ValueError, match="different thresholds"):
        cut_catalogs_per_channel(
            [first, _subtract(_sky([]), "per_channel", flux_limit_jy=5.0), catalog]
        )
    with pytest.raises(ValueError, match="different channel grids"):
        cut_catalogs_per_channel(
            [first, _subtract(_sky([], BAND[:2]), "per_channel"), catalog]
        )


def test_cut_refuses_a_reference_map_beside_a_per_channel_map() -> None:
    """No single catalogue cut matches both maps, so nothing is cut silently."""
    sky, catalog = _population()
    per_channel = _subtract(sky, "per_channel", catalog=catalog)
    reference = _subtract(sky, "reference", catalog=catalog)
    with pytest.raises(ValueError, match="reference-subtracted map"):
        cut_catalogs_per_channel([per_channel, reference, catalog])
    with pytest.raises(ValueError, match="reference-subtracted map"):
        prepare_sky_model(
            [per_channel, reference, catalog],
            representation="healpix_map",
            mixed_model_policy="allow",
        )


def test_per_channel_disjointness_needs_the_catalog_to_reach_the_threshold() -> None:
    sky, catalog = _population()
    cleaned = _subtract(sky, "per_channel", catalog=catalog)
    # A faint catalogue floor is no double count: the engine cuts it.
    check_physical_disjointness([cleaned, catalog], "error")
    short = catalog.replace(
        provenance=catalog.provenance.replace(flux_completeness_jy=(1.0, 9.0))
    )
    with pytest.raises(ValueError, match="coverage gap"):
        check_physical_disjointness([cleaned, short], "error")
    unknown = catalog.replace(
        provenance=catalog.provenance.replace(flux_completeness_jy=None)
    )
    with pytest.raises(ValueError, match="cannot verify"):
        check_physical_disjointness([cleaned, unknown], "error")


def test_per_channel_disjointness_checks_the_highest_scaled_threshold() -> None:
    """The 10 Jy cut at 200 MHz is 16.2 Jy at the catalogue's 100 MHz (alpha -0.7)."""
    sky, catalog = _population()
    cleaned = _subtract(sky, "per_channel", catalog=catalog)
    highest = LIMIT_JY * (100e6 / 200e6) ** -0.7
    lowest = LIMIT_JY
    for maximum in (lowest + 1.0, np.nextafter(highest, 0.0)):
        short = catalog.replace(
            provenance=catalog.provenance.replace(flux_completeness_jy=(1.0, maximum))
        )
        with pytest.raises(ValueError, match="coverage gap"):
            check_physical_disjointness([cleaned, short], "error", alpha=-0.7)
    enough = catalog.replace(
        provenance=catalog.provenance.replace(
            flux_completeness_jy=(1.0, highest * (1.0 + 1e-12))
        )
    )
    check_physical_disjointness([cleaned, enough], "error", alpha=-0.7)


@pytest.mark.parametrize("field", ["threshold", "gate"])
def test_merging_two_different_cuts_is_unknown(field: str) -> None:
    first = _subtract(_sky([]), "reference")
    second = (
        _subtract(_sky([]), "reference", flux_limit_jy=5.0)
        if field == "threshold"
        else _subtract(_sky([]), "per_channel")
    )
    same = merge_provenance([first, first])
    assert same.source_subtraction is SourceSubtractionStatus.ABOVE_THRESHOLD
    assert same.source_subtraction_gate_mode is SubtractionGateMode.REFERENCE
    mixed = merge_provenance([first, second])
    assert mixed.source_subtraction is SourceSubtractionStatus.UNKNOWN
    assert mixed.source_subtraction_threshold_jy is None
    assert mixed.source_subtraction_gate_mode is None


# --------------------------------------------------------------------------- #
# Declared provenance
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("status", ["above_threshold", "incomplete"])
def test_declared_cut_must_state_its_gate_mode(status: str) -> None:
    with pytest.raises(ValueError, match="source_subtraction_gate_mode"):
        SkyProvenance(
            source_subtraction=status,  # type: ignore[arg-type]
            source_subtraction_threshold_jy=2.0,
            source_subtraction_freq_hz=408e6,
        )


@pytest.mark.parametrize("status", ["none", "all", "unknown"])
def test_gate_mode_without_a_threshold_cut_is_rejected(status: str) -> None:
    with pytest.raises(ValueError, match="source_subtraction_gate_mode was set"):
        SkyProvenance(
            source_subtraction=status,  # type: ignore[arg-type]
            source_subtraction_gate_mode="reference",  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    ("extra", "code"),
    [
        ({}, "missing_subtraction_gate_mode"),
        ({"source_subtraction_gate_mode": "reference"}, None),
        ({"source_subtraction_gate_mode": "per_channel"}, None),
        (
            {
                "source_subtraction": "all",
                "source_subtraction_gate_mode": "per_channel",
            },
            "subtraction_gate_mode_contradiction",
        ),
    ],
)
def test_yaml_provenance_override_states_the_gate_mode(
    extra: dict[str, str], code: str | None
) -> None:
    from radiosim.io.config import SkyProvenanceInput, _provenance_semantic_issues

    document = SkyProvenanceInput.model_validate(
        {
            "source_subtraction": "above_threshold",
            "source_subtraction_threshold_jy": 2.0,
            "source_subtraction_freq_hz": 408e6,
            **extra,
        }
    )
    issues = _provenance_semantic_issues(document, "provenance_override")
    assert [issue.code for issue in issues] == ([] if code is None else [code])
