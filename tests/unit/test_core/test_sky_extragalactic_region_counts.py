"""Region-limited extragalactic draws keep ``density x region area`` (H44).

Every oracle here is independent of the loader under test:

* the expected count is the validated ``dN/dS`` integral times the
  closed-form solid angle of the region (``2 pi (1 - cos r)`` for a cone,
  ``w (sin d_max - sin d_min)`` for a box, the sum for disjoint cones);
* the clustered conditional expectation ``E[N | delta]`` weights each pixel
  rate by its in-region fraction, counted with healpy's own
  ``query_disc`` on the 1/256 child grid;
* HEALPix flux is converted back to Jy with Astropy's physical constants, and
  the pixels allowed to carry flux are the pixels a dense sampling of the
  region touches.

Before this fix the clustered point path kept the Poisson rate only on
pixels whose *centre* lies inside the region and the streamed HEALPix path
zeroed every other pixel, so a 0.3 deg cone at the default ``nside=64`` drew
nothing at all and a 2x2 deg box lost about a fifth of its sources.
"""

from __future__ import annotations

import numpy as np
import pytest
from astropy import constants as const
from astropy import units as u
from astropy.coordinates import SkyCoord

from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky import SkyRegion
from radiosim.core.sky.loaders.extragalactic import (
    DEFAULT_CLUSTERING_AMP,
    DEFAULT_CLUSTERING_GAMMA,
    load_extragalactic_point_sources,
)
from radiosim.core.sky.loaders.synthetic import _sample_points_on_region
from radiosim.core.sky.support.clustering import (
    dither_positions_in_pixels,
    gaussian_overdensity_map,
    power_law_acf_to_cl,
)
from radiosim.core.sky.support.dnds import DNDS_MODELS
from radiosim.core.sky.support.healpy import lazy_healpy as hp
from tests.support.population_streams import population_stream

DNDS = DNDS_MODELS["gervasi2008_150mhz"]
REFERENCE_HZ = 150e6

#: Point bands: ~3.5e8 and ~7.5e7 sources per steradian.
DEEP = (1e-6, 1e-1)
MID = (1e-5, 1e-1)

#: Allowance for the dither's 1/256-pixel child granularity. Sources sit at
#: the centres of equal-area child pixels, so the in-region fraction of a
#: boundary pixel is the fraction of child centres inside the region. The
#: relative bias this leaves in ``E[N]`` was measured at <= 1.5e-3 for every
#: region below (largest: the 2x2 deg box at nside 32) and is bounded by
#: ``perimeter x child_diameter / area``.
GRANULARITY_REL = 2e-3

#: Number of standard deviations allowed for a single Poisson draw.
N_SIGMA = 5.0


def _cone_area(radius_deg: float) -> float:
    return float(2.0 * np.pi * (1.0 - np.cos(np.radians(radius_deg))))


def _box_area(dec_deg: float, width_deg: float, height_deg: float) -> float:
    top = np.radians(min(dec_deg + height_deg / 2.0, 90.0))
    bottom = np.radians(max(dec_deg - height_deg / 2.0, -90.0))
    return float(np.radians(width_deg) * (np.sin(top) - np.sin(bottom)))


# (region, closed-form area, nside, point band)
CASES = [
    pytest.param(
        SkyRegion.sky_circle(150.0, -25.0, 0.3),
        _cone_area(0.3),
        64,
        DEEP,
        id="cone_0p3deg_subpixel",
    ),
    pytest.param(
        SkyRegion.sky_circle(150.0, -25.0, 0.6),
        _cone_area(0.6),
        64,
        DEEP,
        id="cone_0p6deg",
    ),
    pytest.param(
        SkyRegion.sky_circle(150.0, -25.0, 2.0),
        _cone_area(2.0),
        64,
        MID,
        id="cone_2deg",
    ),
    pytest.param(
        SkyRegion.coordinate_range(9.0, 11.0, 29.0, 31.0),
        _box_area(30.0, 2.0, 2.0),
        64,
        MID,
        id="box_2x2_icrs",
    ),
    pytest.param(
        SkyRegion.coordinate_range(358.0, 1.0, 61.25, 62.75),
        _box_area(62.0, 3.0, 1.5),
        64,
        MID,
        id="box_ra_wrap_high_dec",
    ),
    pytest.param(
        SkyRegion.union(
            [
                SkyRegion.sky_circle(40.0, 10.0, 1.5),
                SkyRegion.sky_circle(55.0, -20.0, 1.5),
            ]
        ),
        2.0 * _cone_area(1.5),
        64,
        MID,
        id="union_two_disjoint_cones",
    ),
    pytest.param(
        SkyRegion.sky_circle(150.0, -25.0, 0.6),
        _cone_area(0.6),
        32,
        DEEP,
        id="cone_0p6deg_nside32",
    ),
    pytest.param(
        SkyRegion.coordinate_range(9.0, 11.0, 29.0, 31.0),
        _box_area(30.0, 2.0, 2.0),
        128,
        MID,
        id="box_2x2_nside128",
    ),
]

#: ``clustering_amp=0`` is the isotropic branch; ``1e-12`` runs the clustered
#: code path with an overdensity field far below shot noise (``delta ~ 1e-7``),
#: so the count variance is Poisson and the expected count is exact.
MODES = [
    pytest.param(0.0, id="isotropic"),
    pytest.param(1e-12, id="clustered_delta0"),
]


@pytest.fixture
def precision() -> PrecisionConfig:
    return PrecisionConfig.double()


# ---------------------------------------------------------------------------
# Independent geometry helpers
# ---------------------------------------------------------------------------


def _circle_points(
    ra_deg: float, dec_deg: float, radius_deg: float, spacing_deg: float
) -> SkyCoord:
    """Points on a small circle, spaced along the circle by ``spacing_deg``."""
    n = max(int(np.ceil(2.0 * np.pi * radius_deg / spacing_deg)), 8)
    angles = np.linspace(0.0, 360.0, n, endpoint=False) * u.deg
    centre = SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg, frame="icrs")
    return centre.directional_offset_by(angles, radius_deg * u.deg)


def _dense_region_samples(region, spacing_deg: float) -> SkyCoord:
    """Interior and boundary samples of a cone, box, or union of them.

    A pixel that intersects the region either contains part of its boundary
    or lies inside it, so boundary samples far finer than a pixel plus an
    interior grid finer than a pixel touch every intersecting pixel (up to
    boundary slivers shorter than ``spacing_deg``).
    """
    parts = region._iter_atomic()
    ras: list[np.ndarray] = []
    decs: list[np.ndarray] = []
    for part in parts:
        if hasattr(part, "radius"):
            ra0, dec0 = part.center.ra.deg, part.center.dec.deg
            radius = part.radius.deg
            rings = [radius * (1.0 - 1e-9)]
            rings += list(np.arange(spacing_deg * 20, radius, spacing_deg * 20))
            for rho in rings:
                pts = _circle_points(
                    ra0, dec0, rho, spacing_deg if rho == rings[0] else 20 * spacing_deg
                )
                ras.append(pts.ra.deg)
                decs.append(pts.dec.deg)
            ras.append(np.array([ra0]))
            decs.append(np.array([dec0]))
        else:
            span = (part.ra_max_deg - part.ra_min_deg) % 360.0 or 360.0
            eps = 1e-9
            d_lo = part.dec_min_deg + eps
            d_hi = part.dec_max_deg - eps
            r_lo, r_hi = part.ra_min_deg + eps, part.ra_min_deg + span - eps
            # Boundary at fine spacing: two parallels and two meridians.
            n_ra = int(np.ceil((r_hi - r_lo) / spacing_deg)) + 1
            n_dec = int(np.ceil((d_hi - d_lo) / spacing_deg)) + 1
            edge_ra = np.linspace(r_lo, r_hi, n_ra)
            edge_dec = np.linspace(d_lo, d_hi, n_dec)
            ras += [edge_ra, edge_ra, np.full(n_dec, r_lo), np.full(n_dec, r_hi)]
            decs += [np.full(n_ra, d_lo), np.full(n_ra, d_hi), edge_dec, edge_dec]
            # Interior grid at 20x the boundary spacing.
            grid_ra, grid_dec = np.meshgrid(
                np.linspace(r_lo, r_hi, max(n_ra // 20, 2)),
                np.linspace(d_lo, d_hi, max(n_dec // 20, 2)),
            )
            ras.append(grid_ra.ravel())
            decs.append(grid_dec.ravel())
    ra = np.mod(np.concatenate(ras), 360.0)
    dec = np.clip(np.concatenate(decs), -90.0, 90.0)
    return SkyCoord(ra=ra * u.deg, dec=dec * u.deg, frame="icrs")


def _touched_pixels(samples: SkyCoord, nside: int) -> np.ndarray:
    theta = np.pi / 2.0 - samples.dec.rad
    return np.unique(hp.ang2pix(nside, theta, samples.ra.rad))


def _cone_child_fraction(region, nside: int, levels: int = 8) -> np.ndarray:
    """RING-indexed in-region fraction of each pixel on the 1/2**levels grid."""
    child_nside = nside * 2**levels
    vec = hp.ang2vec(np.pi / 2.0 - region.center.dec.rad, region.center.ra.rad)
    child = np.asarray(
        hp.query_disc(child_nside, vec, region.radius.rad, nest=True), dtype=np.int64
    )
    parent_ring = hp.nest2ring(nside, child >> (2 * levels))
    counts = np.bincount(parent_ring, minlength=hp.nside2npix(nside))
    return counts / float(4**levels)


def _rj_flux_jy(maps_k: np.ndarray, frequency_hz: float, nside: int) -> np.ndarray:
    """Rayleigh-Jeans K -> Jy per pixel, from Astropy constants."""
    omega = 4.0 * np.pi / hp.nside2npix(nside)
    factor = (
        2.0 * const.k_B.si.value * frequency_hz**2 * omega / const.c.si.value**2 / 1e-26
    )
    return np.asarray(maps_k, dtype=np.float64) * factor


def _flux_moments(s_min: float, s_max: float) -> tuple[float, float]:
    grid = np.logspace(np.log10(s_min), np.log10(s_max), 40001)
    pdf = DNDS.dn_ds(grid)
    norm = np.trapezoid(pdf, grid)
    m1 = np.trapezoid(grid * pdf, grid) / norm
    m2 = np.trapezoid(grid**2 * pdf, grid) / norm
    return float(m1), float(m2)


# ---------------------------------------------------------------------------
# (a) + (b): point output
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("region", "area", "nside", "band"), CASES)
def test_point_count_is_density_times_region_area(precision, region, area, nside, band):
    """Clustered point path with ``delta ~ 0``: ``N ~ Poisson(density x area)``.

    The isotropic point path draws ``N ~ Poisson(λ)`` directly (pinned to the
    seeded stream by ``test_count_matches_seeded_poisson_draw``) and samples
    positions by whole-sphere rejection, which is far too slow at these
    densities in sub-degree regions, so it is not repeated here.
    """
    lam = DNDS.integrated_counts(*band) * area
    sky = load_extragalactic_point_sources(
        flux_range_jy=band,
        clustering_amp=1e-12,
        region=region,
        nside=nside,
        seed=20261105,
        max_sources=10_000_000,
        precision=precision,
    )
    n = sky.n_point_sources
    tolerance = N_SIGMA * np.sqrt(lam) + GRANULARITY_REL * lam
    assert abs(n - lam) <= tolerance, (
        f"drew N={n}, expected density x area = {lam:.1f} (+/- {tolerance:.1f}); "
        f"ratio {n / lam:.4f}"
    )

    # (b) every returned position lies inside the region.
    ra = np.asarray(sky.point.ra_rad, dtype=np.float64)
    dec = np.asarray(sky.point.dec_rad, dtype=np.float64)
    assert np.all(region.contains(ra, dec))


def test_clustered_point_count_matches_conditional_expectation(precision):
    """At the paper's clustering amplitude, ``E[N | delta] = sum rate_p f_p``.

    The overdensity field is regenerated from the documented draw order (alms
    first), and each pixel's in-region fraction ``f_p`` is counted with
    healpy's ``query_disc`` on the 1/256 child grid. The old centre-inside
    mask gives ``sum_{centre inside} rate_p * f_p``, about 0.43 of this for a
    0.6 deg cone.
    """
    nside, seed = 64, 77
    region = SkyRegion.sky_circle(150.0, -25.0, 0.6)
    density = DNDS.integrated_counts(*DEEP)

    rng = population_stream(seed, "extragalactic_point_sources", DNDS.name, DEEP)
    cl = power_law_acf_to_cl(
        DEFAULT_CLUSTERING_AMP, DEFAULT_CLUSTERING_GAMMA, 3 * nside - 1
    )
    delta = gaussian_overdensity_map(cl, nside, rng)
    rates = np.maximum(density * hp.nside2pixarea(nside) * (1.0 + delta), 0.0)
    expected = float(np.sum(rates * _cone_child_fraction(region, nside)))

    sky = load_extragalactic_point_sources(
        flux_range_jy=DEEP,
        region=region,
        nside=nside,
        seed=seed,
        precision=precision,
    )
    n = sky.n_point_sources
    assert abs(n - expected) <= N_SIGMA * np.sqrt(expected), (n, expected)
    assert np.all(
        region.contains(
            np.asarray(sky.point.ra_rad, dtype=np.float64),
            np.asarray(sky.point.dec_rad, dtype=np.float64),
        )
    )


def test_logged_lambda_matches_drawn_expectation(precision):
    region = SkyRegion.sky_circle(150.0, -25.0, 0.6)
    sky = load_extragalactic_point_sources(
        flux_range_jy=DEEP,
        clustering_amp=1e-12,
        region=region,
        seed=3,
        precision=precision,
    )
    lam = DNDS.integrated_counts(*DEEP) * _cone_area(0.6)
    assert f"λ={lam:.1f}" in sky.provenance.notes
    assert f"N={sky.n_point_sources})" in sky.provenance.notes


# ---------------------------------------------------------------------------
# (c): streamed HEALPix output
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("clustering_amp", MODES)
@pytest.mark.parametrize(("region", "area", "nside", "band"), CASES)
def test_healpix_total_is_density_times_region_area(
    precision, region, area, nside, band, clustering_amp
):
    # A one-decade band keeps the total-flux count estimator tight.
    hpx_band = (band[0], 10.0 * band[0])
    m1, m2 = _flux_moments(*hpx_band)
    lam = DNDS.integrated_counts(*hpx_band) * area

    sky = load_extragalactic_point_sources(
        flux_range_jy=hpx_band,
        clustering_amp=clustering_amp,
        region=region,
        representation="healpix_map",
        nside=nside,
        frequencies=np.asarray([REFERENCE_HZ]),
        seed=20261105,
        precision=precision,
    )
    healpix = sky.healpix
    assert healpix is not None
    pixel_flux = _rj_flux_jy(healpix.maps[0], REFERENCE_HZ, nside)
    pixels = (
        np.arange(hp.nside2npix(nside))
        if healpix.hpx_inds is None
        else np.asarray(healpix.hpx_inds, dtype=np.int64)
    )

    # Total flux at the reference frequency / mean source flux = count.
    n_est = float(pixel_flux.sum()) / m1
    sigma = np.sqrt(lam * m2) / m1
    tolerance = N_SIGMA * sigma + GRANULARITY_REL * lam
    assert abs(n_est - lam) <= tolerance, (
        f"map holds {n_est:.1f} sources' flux, expected {lam:.1f} "
        f"(+/- {tolerance:.1f}); ratio {n_est / lam:.4f}"
    )

    # No flux in a pixel that does not intersect the region.
    nonzero = pixels[pixel_flux > 0.0]
    allowed = _touched_pixels(_dense_region_samples(region, 1e-3), nside)
    assert np.all(np.isin(nonzero, allowed)), np.setdiff1d(nonzero, allowed)


def test_healpix_subpixel_cone_keeps_its_flux(precision):
    """A cone far smaller than a pixel still carries its expected flux."""
    nside = 32  # 1.83 deg pixels
    region = SkyRegion.sky_circle(150.0, -25.0, 0.2)
    band = (1e-6, 1e-5)
    m1, m2 = _flux_moments(*band)
    lam = DNDS.integrated_counts(*band) * _cone_area(0.2)

    sky = load_extragalactic_point_sources(
        flux_range_jy=band,
        clustering_amp=0.0,
        region=region,
        representation="healpix_map",
        nside=nside,
        frequencies=np.asarray([REFERENCE_HZ]),
        seed=5,
        precision=precision,
    )
    flux = _rj_flux_jy(sky.healpix.maps[0], REFERENCE_HZ, nside)
    n_est = float(flux.sum()) / m1
    assert abs(n_est - lam) <= N_SIGMA * np.sqrt(lam * m2) / m1 + GRANULARITY_REL * lam
    # Every flux-carrying pixel overlaps the cone (healpy's inclusive query).
    vec = hp.ang2vec(np.pi / 2.0 - region.center.dec.rad, region.center.ra.rad)
    overlapping = hp.query_disc(nside, vec, region.radius.rad, inclusive=True)
    carrying = np.asarray(sky.healpix.hpx_inds, dtype=np.int64)[flux > 0.0]
    assert carrying.size > 0
    assert np.all(np.isin(carrying, overlapping))


# ---------------------------------------------------------------------------
# (d): full-sky draws (replay of the documented draw order)
# ---------------------------------------------------------------------------


def test_full_sky_isotropic_point_draw_replays_documented_order(precision):
    """``region=None``: count, fluxes, positions, spectral indices."""
    band, seed = (5e-2, 1e-1), 12345
    sky = load_extragalactic_point_sources(
        flux_range_jy=band, clustering_amp=0.0, seed=seed, precision=precision
    )
    rng = population_stream(seed, "extragalactic_point_sources", DNDS.name, band)
    n = int(rng.poisson(DNDS.integrated_counts(*band) * 4.0 * np.pi))
    flux = DNDS.sample_flux(n, rng, *band)
    ra, dec = _sample_points_on_region(n, None, rng)
    alpha = rng.normal(-0.681, 0.5, size=n)

    point = sky.point
    assert sky.n_point_sources == n
    for got, want in (
        (point.ra_rad, ra),
        (point.dec_rad, dec),
        (point.flux, flux),
        (point.spectral_index, alpha),
    ):
        got = np.asarray(got)
        assert np.array_equal(got, np.asarray(want, dtype=got.dtype))


def test_full_sky_clustered_point_draw_replays_documented_order(precision):
    """``region=None``: alms, counts, dithers, fluxes, indices."""
    band, seed, nside = (5e-2, 1e-1), 12345, 16
    sky = load_extragalactic_point_sources(
        flux_range_jy=band, nside=nside, seed=seed, precision=precision
    )
    rng = population_stream(seed, "extragalactic_point_sources", DNDS.name, band)
    cl = power_law_acf_to_cl(
        DEFAULT_CLUSTERING_AMP, DEFAULT_CLUSTERING_GAMMA, 3 * nside - 1
    )
    delta = gaussian_overdensity_map(cl, nside, rng)
    nbar = DNDS.integrated_counts(*band) * float(hp.nside2pixarea(nside))
    rates = np.maximum(nbar * (1.0 + delta), 0.0)
    counts = rng.poisson(rates)
    pixels = np.repeat(np.arange(counts.size, dtype=np.int64), counts)
    ra, dec = dither_positions_in_pixels(pixels, nside, rng)
    flux = DNDS.sample_flux(ra.size, rng, *band)
    alpha = rng.normal(-0.681, 0.5, size=ra.size)

    point = sky.point
    assert sky.n_point_sources == ra.size
    for got, want in (
        (point.ra_rad, ra),
        (point.dec_rad, dec),
        (point.flux, flux),
        (point.spectral_index, alpha),
    ):
        got = np.asarray(got)
        assert np.array_equal(got, np.asarray(want, dtype=got.dtype))


# ---------------------------------------------------------------------------
# (f): the sub-pixel dither is uniform in solid angle
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "ring_pixel", [3, 20000, 49100], ids=["cap", "equator", "south"]
)
def test_dither_is_uniform_in_solid_angle_within_a_pixel(ring_pixel):
    """Child-cell occupancy is flat, and a sub-cone gets its area share.

    The 64 children of a pixel at ``nside * 8`` have equal area, so uniform
    sampling in solid angle puts the same expected count in each (chi-square
    with 63 degrees of freedom); a cone fully inside the pixel receives a
    share equal to its closed-form area over the pixel area.
    """
    from scipy import stats

    nside, n = 64, 128_000
    rng = np.random.default_rng(ring_pixel)
    ra, dec = dither_positions_in_pixels(
        np.full(n, ring_pixel, dtype=np.int64), nside, rng
    )
    theta = np.pi / 2.0 - dec
    parent_nest = int(hp.ring2nest(nside, ring_pixel))
    child = hp.ang2pix(nside * 8, theta, ra, nest=True) - parent_nest * 64
    occupancy = np.bincount(child, minlength=64)
    assert occupancy.size == 64
    expected = n / 64.0
    chi2 = float(np.sum((occupancy - expected) ** 2 / expected))
    assert chi2 < stats.chi2.ppf(1.0 - 1e-6, df=63), chi2

    # A cone of 0.15 pixel-scales around the pixel centre.
    c_theta, c_phi = hp.pix2ang(nside, ring_pixel)
    centre = SkyCoord(ra=c_phi * u.rad, dec=(np.pi / 2.0 - c_theta) * u.rad)
    radius_deg = 0.15 * np.degrees(np.sqrt(hp.nside2pixarea(nside)))
    inside = (
        SkyCoord(ra=ra * u.rad, dec=dec * u.rad).separation(centre).deg <= radius_deg
    )
    share = _cone_area(radius_deg) / hp.nside2pixarea(nside)
    sigma = np.sqrt(n * share * (1.0 - share))
    assert abs(int(inside.sum()) - n * share) <= N_SIGMA * sigma + 0.01 * n * share
