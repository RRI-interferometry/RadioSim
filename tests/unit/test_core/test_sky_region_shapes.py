"""The three region shapes of D30 (queue row 81), checked independently.

* ``sky_rectangle`` against the gnomonic (TAN) projection of wcslib through
  ``astropy.wcs``: a point is inside when it is on the near hemisphere and its
  intermediate world coordinates satisfy ``|x| <= tan(width / 2)`` and
  ``|y| <= tan(height / 2)`` (in degrees, ``180 / pi`` times those). Its area
  against Gauss-Bonnet on the four corners wcslib places (40-digit mpmath)
  and against an mpmath quadrature of the gnomonic area element.
* ``coordinate_range`` against plain bound comparisons written here.
* ``sky_circle`` against a haversine separation written here.

Boundary inclusion is checked in the only form floating point allows: a point
whose computed distance (or edge dot product) equals the bound exactly is
included, a point 1e-9 inside is included and a point 1e-9 outside is not.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator

import astropy.units as u
import mpmath as mp
import numpy as np
import pytest
from astropy.coordinates import SkyCoord
from astropy.wcs import WCS
from pydantic import ValidationError
from scipy.spatial import cKDTree

from radiosim.core.sky import SkyRegion
from radiosim.core.sky.support.healpy import lazy_healpy as hp

DEG = math.pi / 180.0


def _tan_wcs(ra0: float, dec0: float) -> WCS:
    """A gnomonic projection about ``(ra0, dec0)``: pixel = intermediate
    world coordinate in degrees."""
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [ra0, dec0]
    w.wcs.crpix = [1.0, 1.0]
    w.wcs.cdelt = [1.0, 1.0]
    return w


def _plane_half_sides(width: float, height: float) -> tuple[float, float]:
    return (
        math.degrees(math.tan(math.radians(width / 2))),
        math.degrees(math.tan(math.radians(height / 2))),
    )


def _wcs_inside(ra, dec, ra0, dec0, width, height) -> np.ndarray:
    """The oracle: near hemisphere and inside the plane rectangle."""
    x, y = _tan_wcs(ra0, dec0).wcs_world2pix(ra, dec, 0)
    near = (
        SkyCoord(ra, dec, unit="deg").separation(SkyCoord(ra0, dec0, unit="deg")).deg
        < 90.0
    )
    half_x, half_y = _plane_half_sides(width, height)
    with np.errstate(invalid="ignore"):
        return near & np.isfinite(x) & (np.abs(x) <= half_x) & (np.abs(y) <= half_y)


RECTANGLES = [
    pytest.param((10.0, 20.0, 30.0, 10.0), id="mid_dec"),
    pytest.param((0.5, -60.0, 50.0, 20.0), id="across_ra_0_south"),
    pytest.param((100.0, 89.0, 10.0, 6.0), id="holds_north_pole"),
    pytest.param((37.0, 90.0, 10.0, 4.0), id="centred_on_north_pole"),
    pytest.param((200.0, -90.0, 20.0, 8.0), id="centred_on_south_pole"),
    pytest.param((300.0, 10.0, 170.0, 100.0), id="large"),
    pytest.param((150.0, -25.0, 0.2, 0.1), id="small"),
]


def _random_sphere(rng, n):
    ra = rng.uniform(0.0, 360.0, n)
    dec = np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, n)))
    return ra, dec


def _near(rng, ra0, dec0, radius_deg, n):
    """Points uniform within ``radius_deg`` of a centre."""
    centre = SkyCoord(ra0 * u.deg, dec0 * u.deg)
    cos_r = math.cos(math.radians(min(radius_deg, 180.0)))
    sep = np.degrees(np.arccos(rng.uniform(cos_r, 1.0, n)))
    pts = centre.directional_offset_by(rng.uniform(0, 360, n) * u.deg, sep * u.deg)
    return pts.ra.deg, pts.dec.deg


# ---------------------------------------------------------------------------
# sky_rectangle
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rect", RECTANGLES)
def test_rectangle_membership_matches_the_gnomonic_projection(rect):
    """100,000 points over the sphere and 100,000 within 1.5 circumradii: no
    disagreement with wcslib (in each of the seven rectangles measured)."""
    ra0, dec0, width, height = rect
    region = SkyRegion.sky_rectangle(*rect)
    rng = np.random.default_rng(81)
    ra1, dec1 = _random_sphere(rng, 100_000)
    ra2, dec2 = _near(
        rng, ra0, dec0, 1.5 * math.degrees(region.circumradius_rad), 100_000
    )
    ra, dec = np.concatenate([ra1, ra2]), np.concatenate([dec1, dec2])
    expected = _wcs_inside(ra, dec, *rect)
    got = region.contains(np.radians(ra), np.radians(dec))
    assert expected.sum() > 1000
    assert int((expected != got).sum()) == 0


@pytest.mark.parametrize("rect", RECTANGLES)
def test_rectangle_edges_are_where_the_projection_puts_them(rect):
    """Points on the four edges of the plane rectangle, scaled by 1 - 1e-9 are
    inside and by 1 + 1e-9 outside: 8,004 of 8,004 each way."""
    ra0, dec0, width, height = rect
    region = SkyRegion.sky_rectangle(*rect)
    half_x, half_y = _plane_half_sides(width, height)
    t = np.linspace(-1.0, 1.0, 2001)
    xs = np.concatenate(
        [np.full_like(t, half_x), np.full_like(t, -half_x), t * half_x, t * half_x]
    )
    ys = np.concatenate(
        [t * half_y, t * half_y, np.full_like(t, half_y), np.full_like(t, -half_y)]
    )
    w = _tan_wcs(ra0, dec0)
    for scale, inside in ((1.0 - 1e-9, True), (1.0 + 1e-9, False)):
        ra, dec = w.wcs_pix2world(xs * scale, ys * scale, 0)
        got = region.contains(np.radians(ra), np.radians(dec))
        assert np.all(got) if inside else not np.any(got)


def test_a_point_exactly_on_an_edge_is_included():
    """At a centre on the equator at RA 0 the east edge's inward normal is
    ``(sin a, -cos a, 0)``; the point at RA ``a``, Dec 0 has the dot product 0
    exactly, and is inside (with its mirror on the west edge)."""
    for width in (2.0, 10.0, 33.3, 120.0, 179.0):
        a = math.radians(width) / 2.0
        region = SkyRegion.sky_rectangle(0.0, 0.0, width, 5.0)
        assert region.contains(np.array([a, -a]), np.zeros(2)).all()


def _mp_unit(ra_deg, dec_deg):
    ra, dec = mp.radians(mp.mpf(ra_deg)), mp.radians(mp.mpf(dec_deg))
    return mp.matrix([mp.cos(dec) * mp.cos(ra), mp.cos(dec) * mp.sin(ra), mp.sin(dec)])


def _mp_cross(a, b):
    return mp.matrix(
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    )


def _mp_dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _gauss_bonnet_area(rect) -> mp.mpf:
    """Area of the spherical quadrilateral whose corners wcslib places at
    ``(+/-x, +/-y)``: the sum of its interior angles minus 2 pi."""
    ra0, dec0, width, height = rect
    half_x, half_y = _plane_half_sides(width, height)
    ra, dec = _tan_wcs(ra0, dec0).wcs_pix2world(
        np.array([half_x, -half_x, -half_x, half_x]),
        np.array([half_y, half_y, -half_y, -half_y]),
        0,
    )
    with mp.workdps(40):
        v = [_mp_unit(a, d) for a, d in zip(ra, dec, strict=True)]
        total = mp.mpf(0)
        for i in range(4):
            prev, here, nxt = v[i - 1], v[i], v[(i + 1) % 4]
            # Tangent directions at ``here`` towards the two neighbours.
            t1 = _mp_cross(_mp_cross(here, prev), here)
            t2 = _mp_cross(_mp_cross(here, nxt), here)
            cos_angle = _mp_dot(t1, t2) / mp.sqrt(_mp_dot(t1, t1) * _mp_dot(t2, t2))
            total += mp.acos(max(min(cos_angle, 1), -1))
        return total - 2 * mp.pi


@pytest.mark.parametrize("rect", RECTANGLES)
def test_rectangle_area_matches_gauss_bonnet_on_the_wcs_corners(rect):
    region = SkyRegion.sky_rectangle(*rect)
    assert region.area_sr() == pytest.approx(float(_gauss_bonnet_area(rect)), rel=1e-9)


@pytest.mark.parametrize(
    "rect", [(0.0, 0.0, 4.0, 2.0), (0.0, 45.0, 60.0, 30.0), (0.0, 0.0, 170.0, 100.0)]
)
def test_rectangle_area_matches_a_quadrature_of_the_area_element(rect):
    """30-digit quadrature of ``(1 + xi**2 + eta**2)**-1.5`` over the plane
    rectangle."""
    _ra0, _dec0, width, height = rect
    with mp.workdps(30):
        half_x = mp.tan(mp.radians(mp.mpf(width)) / 2)
        half_y = mp.tan(mp.radians(mp.mpf(height)) / 2)
        area = mp.quad(
            lambda x, y: (1 + x * x + y * y) ** mp.mpf(-1.5),
            [-half_x, half_x],
            [-half_y, half_y],
        )
    assert SkyRegion.sky_rectangle(*rect).area_sr() == pytest.approx(
        float(area), rel=1e-12
    )


@pytest.mark.parametrize("nest", [False, True], ids=["ring", "nest"])
@pytest.mark.parametrize("frame", ["icrs", "galactic"])
@pytest.mark.parametrize("rect", RECTANGLES[:6])
def test_rectangle_healpix_mask_is_its_centre_inside_pixels(rect, frame, nest):
    nside = 32
    region = SkyRegion.sky_rectangle(*rect)
    theta, phi = hp.pix2ang(nside, np.arange(hp.nside2npix(nside)), nest=nest)
    if frame == "galactic":
        icrs = SkyCoord(l=phi, b=np.pi / 2 - theta, unit="rad", frame="galactic").icrs
        ra, dec = icrs.ra.deg, icrs.dec.deg
    else:
        ra, dec = np.degrees(phi), 90.0 - np.degrees(theta)
    expected = _wcs_inside(ra, dec, *rect)
    np.testing.assert_array_equal(
        region.healpix_mask(nside, coordinate_frame=frame, nest=nest), expected
    )


def _rectangle_samples(rect, n_side: int = 2001) -> tuple[np.ndarray, np.ndarray]:
    """The edges (``n_side`` points each, 1e-9 inside) and a 201 x 201 grid of
    the plane rectangle, through wcslib."""
    ra0, dec0, width, height = rect
    half_x, half_y = _plane_half_sides(width, height)
    t = np.linspace(-1.0, 1.0, n_side) * (1 - 1e-9)
    s = 1 - 1e-9
    gx, gy = np.meshgrid(np.linspace(-1, 1, 201) * s, np.linspace(-1, 1, 201) * s)
    xs = (
        np.concatenate([np.full_like(t, s), np.full_like(t, -s), t, t, gx.ravel()])
        * half_x
    )
    ys = (
        np.concatenate([t, t, np.full_like(t, s), np.full_like(t, -s), gy.ravel()])
        * half_y
    )
    return _tan_wcs(ra0, dec0).wcs_pix2world(xs, ys, 0)


@pytest.mark.parametrize(
    "rect", [RECTANGLES[0], RECTANGLES[2], RECTANGLES[3], RECTANGLES[6]]
)
def test_rectangle_cover_holds_every_pixel_it_touches_and_stays_near(rect):
    nside = 64
    region = SkyRegion.sky_rectangle(*rect)
    cover = region.healpix_cover(nside)
    ra, dec = _rectangle_samples(rect)
    assert region.contains(np.radians(ra), np.radians(dec)).all()
    touched = np.unique(hp.ang2pix(nside, np.radians(90.0 - dec), np.radians(ra)))
    assert cover[touched].all()
    assert not np.any(region.healpix_mask(nside) & ~cover)
    # Every cover pixel's centre lies within three pixel radii of a sample.
    theta, phi = hp.pix2ang(nside, np.flatnonzero(cover))
    tree = cKDTree(hp.ang2vec(np.radians(90.0 - dec), np.radians(ra)))
    dist, _ = tree.query(hp.ang2vec(theta, phi))
    assert dist.max() <= 3.0 * hp.max_pixrad(nside)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"width_deg": 180.0, "height_deg": 1.0}, r"width_deg must be in \(0, 180\)"),
        ({"width_deg": 1.0, "height_deg": 0.0}, r"height_deg must be in \(0, 180\)"),
        ({"width_deg": -1.0, "height_deg": 1.0}, r"width_deg must be in \(0, 180\)"),
    ],
)
def test_rectangle_sizes_at_or_beyond_a_hemisphere_are_refused(kwargs, match):
    with pytest.raises(ValueError, match=match):
        SkyRegion.sky_rectangle(ra_deg=0.0, dec_deg=0.0, **kwargs)


# ---------------------------------------------------------------------------
# coordinate_range
# ---------------------------------------------------------------------------


def _range_inside(ra, dec, lo, hi, dec_lo, dec_hi):
    ra = np.mod(ra, 360.0)
    if hi - lo >= 360.0 or (lo == 0.0 and hi == 360.0):
        in_ra = np.ones(ra.shape, dtype=bool)
    elif lo < hi:
        in_ra = (ra >= lo) & (ra <= hi) | ((hi == 360.0) & (ra == 0.0))
    else:
        in_ra = (ra >= lo) | (ra <= hi)
    pole = ((dec_hi == 90.0) & (dec == 90.0)) | ((dec_lo == -90.0) & (dec == -90.0))
    return (dec >= dec_lo) & (dec <= dec_hi) & (in_ra | pole)


RANGES = [
    pytest.param((10.0, 50.0, -20.0, 30.0), id="plain"),
    pytest.param((350.0, 10.0, -5.0, 5.0), id="across_ra_0"),
    pytest.param((300.0, 360.0, 0.0, 10.0), id="ends_at_360"),
    pytest.param((0.0, 360.0, 80.0, 90.0), id="polar_cap"),
    pytest.param((100.0, 140.0, -90.0, -70.0), id="touches_south_pole"),
]


@pytest.mark.parametrize("bounds", RANGES)
def test_coordinate_range_membership_and_area(bounds):
    region = SkyRegion.coordinate_range(*bounds)
    rng = np.random.default_rng(82)
    ra, dec = _random_sphere(rng, 200_000)
    # The bounds themselves, both poles, RA 0 and 360.
    edges_ra = np.array([bounds[0], bounds[1], 0.0, 360.0, 123.0, 123.0])
    edges_dec = np.array([bounds[2], bounds[3], bounds[2], bounds[3], 90.0, -90.0])
    ra, dec = np.concatenate([ra, edges_ra]), np.concatenate([dec, edges_dec])
    expected = _range_inside(ra, dec, *bounds)
    got = region.contains(np.radians(ra), np.radians(dec))
    assert int((expected != got).sum()) == 0
    lo, hi, d_lo, d_hi = (mp.mpf(b) for b in bounds)
    with mp.workdps(40):
        span = hi - lo if lo < hi else hi - lo + 360
        area = mp.radians(span) * (mp.sin(mp.radians(d_hi)) - mp.sin(mp.radians(d_lo)))
    assert region.area_sr() == pytest.approx(float(area), rel=1e-14)


def test_a_range_touching_a_pole_holds_it_at_every_right_ascension():
    cap = SkyRegion.coordinate_range(100.0, 110.0, 85.0, 90.0)
    ra = np.radians(np.array([0.0, 105.0, 200.0, 200.0]))
    dec = np.radians(np.array([90.0, 90.0, 90.0, 89.0]))
    np.testing.assert_array_equal(cap.contains(ra, dec), [True, True, True, False])
    short = SkyRegion.coordinate_range(100.0, 110.0, 85.0, 89.0)
    assert not short.contains(np.radians([105.0]), np.radians([90.0])).any()


@pytest.mark.parametrize("bounds", RANGES)
def test_coordinate_range_healpix_mask_is_its_centre_inside_pixels(bounds):
    nside = 32
    region = SkyRegion.coordinate_range(*bounds)
    theta, phi = hp.pix2ang(nside, np.arange(hp.nside2npix(nside)))
    expected = _range_inside(np.degrees(phi), 90.0 - np.degrees(theta), *bounds)
    np.testing.assert_array_equal(region.healpix_mask(nside), expected)


def _integer_bound_cases(
    bound: str,
) -> Iterator[tuple[tuple[float, float, float, float], float, float]]:
    """(range, ra_deg, dec_deg) for every integer value of one bound, the
    point placed on that bound."""
    if bound == "dec_min":
        for b in range(-90, 90):
            yield (0.0, 360.0, float(b), float(b + 1)), 123.0, float(b)
    elif bound == "dec_max":
        for b in range(-89, 91):
            yield (0.0, 360.0, float(b - 1), float(b)), 123.0, float(b)
    elif bound == "ra_min":
        for a in range(0, 360):
            yield (float(a), float(a + 1), -1.0, 1.0), float(a), 0.0
        for a in range(1, 360):  # wrapping through 0
            yield (float(a), float(a - 1), -1.0, 1.0), float(a), 0.0
    else:
        for a in range(1, 361):
            yield (float(a - 1), float(a), -1.0, 1.0), float(a), 0.0
        for a in range(0, 359):  # wrapping through 0
            yield (float(a + 1), float(a), -1.0, 1.0), float(a), 0.0


@pytest.mark.parametrize("bound", ["dec_min", "dec_max", "ra_min", "ra_max"])
def test_a_source_placed_on_an_integer_bound_is_inside(bound: str) -> None:
    """A source built with ``np.radians(bound)`` ties the bound and is inside,
    for every integer bound. Comparing in degrees lost some: at 9af6658,
    ``np.degrees(np.radians(60.0))`` is 59.99999999999999, and 12, 12, 14 and
    62 of these cases were lost (dec_min, dec_max, ra_min, ra_max)."""
    lost: list[tuple[float, float, float, float]] = []
    for bounds, ra, dec in _integer_bound_cases(bound):
        region = SkyRegion.coordinate_range(*bounds)
        inside = region.contains(
            np.array([np.radians(ra)]), np.array([np.radians(dec)])
        )
        if not inside.all():
            lost.append(bounds)
    assert lost == []


def test_a_range_of_width_zero_is_refused():
    """``360`` to ``0`` names one right ascension twice (span 0)."""
    with pytest.raises(ValueError, match="same right ascension"):
        _ = SkyRegion.coordinate_range(360.0, 0.0, -1.0, 1.0)
    with pytest.raises(ValidationError, match="same right ascension"):
        _ = _validate(
            {
                "shape": "coordinate_range",
                "ra_min_deg": 360.0,
                "ra_max_deg": 0.0,
                "dec_min_deg": -1.0,
                "dec_max_deg": 1.0,
            }
        )


# ---------------------------------------------------------------------------
# sky_circle
# ---------------------------------------------------------------------------


def _haversine_deg(ra1, dec1, ra2, dec2):
    ra1, dec1, ra2, dec2 = (
        np.asarray(v, dtype=np.float64) * DEG for v in (ra1, dec1, ra2, dec2)
    )
    h = (
        np.sin((dec2 - dec1) / 2) ** 2
        + np.cos(dec1) * np.cos(dec2) * np.sin((ra2 - ra1) / 2) ** 2
    )
    return 2 * np.arcsin(np.sqrt(np.clip(h, 0, 1))) / DEG


CIRCLES = [
    pytest.param((150.0, -25.0, 3.0), id="ordinary"),
    pytest.param((359.5, 10.0, 2.0), id="across_ra_0"),
    pytest.param((45.0, 88.0, 5.0), id="holds_north_pole"),
    pytest.param((0.0, -90.0, 10.0), id="centred_on_south_pole"),
]


@pytest.mark.parametrize("circle", CIRCLES)
def test_circle_membership_matches_a_haversine_separation(circle):
    """Away from a 1e-9 deg band around the boundary, no disagreement."""
    region = SkyRegion.sky_circle(*circle)
    rng = np.random.default_rng(83)
    ra, dec = _near(rng, circle[0], circle[1], 2.0 * circle[2], 200_000)
    sep = _haversine_deg(circle[0], circle[1], ra, dec)
    clear = np.abs(sep - circle[2]) > 1e-9
    got = region.contains(np.radians(ra), np.radians(dec))
    assert clear.sum() > 199_000
    np.testing.assert_array_equal(got[clear], (sep <= circle[2])[clear])


def test_a_point_whose_separation_equals_the_radius_is_included():
    """Of points 1 deg north of a centre on the meridian (radius = that 1 deg
    as the separation computes it), every one is inside; a hair beyond is
    not."""
    rng = np.random.default_rng(84)
    included = 0
    for ra0, dec0 in zip(
        rng.uniform(0, 360, 200), rng.uniform(-80, 80, 200), strict=True
    ):
        centre = SkyCoord(ra0 * u.deg, dec0 * u.deg)
        point = SkyCoord(ra0 * u.deg, (dec0 + 1.0) * u.deg)
        radius = float(point.separation(centre).deg)
        region = SkyRegion.sky_circle(ra0, dec0, radius)
        assert region.contains(
            np.array([point.ra.rad]), np.array([point.dec.rad])
        ).all()
        assert (
            not SkyRegion.sky_circle(ra0, dec0, radius * (1 - 1e-9))
            .contains(np.array([point.ra.rad]), np.array([point.dec.rad]))
            .any()
        )
        included += 1
    assert included == 200


def test_a_circle_boundary_from_an_independent_radius():
    """A circle centred on the north pole with radius ``90 - d`` (integer
    ``d``): a point at declination ``d`` lies on the boundary exactly, without
    any computed separation. Points 1e-9 deg inside are all in and 1e-9 deg
    outside all out. Points on the boundary itself are decided by the float64
    separation and fall on either side (measured: 11,940 of 17,184 included),
    so no inclusion is asserted for them."""
    ra = np.radians(np.arange(0.0, 360.0, 15.0))
    for ra0 in (0.0, 37.0, 180.0, 300.0):
        for d in range(-89, 90):
            region = SkyRegion.sky_circle(ra0, 90.0, 90.0 - d)
            inside = np.full(ra.size, np.radians(d + 1e-9))
            outside = np.full(ra.size, np.radians(d - 1e-9))
            assert region.contains(ra, inside).all()
            assert not region.contains(ra, outside).any()


# ---------------------------------------------------------------------------
# The server queries of fix 50 hold every new shape
# ---------------------------------------------------------------------------

PAD_DEG = 1.0 / 60.0


@pytest.mark.parametrize("rect", RECTANGLES)
def test_server_queries_hold_every_point_of_a_rectangle(rect):
    from radiosim.core.sky.support.server_region import (
        coordinate_bounds,
        enclosing_cone,
    )

    region = SkyRegion.sky_rectangle(*rect)
    ra, dec = _rectangle_samples(rect, n_side=501)
    cone = enclosing_cone(region)
    sep = _haversine_deg(cone.ra_deg, cone.dec_deg, ra, dec)
    assert sep.max() <= cone.radius_deg - PAD_DEG + 1e-9
    bounds = coordinate_bounds(region)
    ok = (dec >= bounds.dec_min_deg) & (dec <= bounds.dec_max_deg)
    if bounds.ra_ranges is not None:
        r = np.mod(ra, 360.0)
        ok &= np.any([(r >= lo) & (r <= hi) for lo, hi in bounds.ra_ranges], axis=0)
    assert ok.all()


def test_server_bounds_of_a_range_touching_a_pole_take_every_right_ascension():
    from radiosim.core.sky.support.server_region import (
        coordinate_bounds,
        enclosing_cone,
    )

    bounds = coordinate_bounds(SkyRegion.coordinate_range(100.0, 110.0, -90.0, -80.0))
    assert bounds.ra_ranges is None
    cap = enclosing_cone(SkyRegion.coordinate_range(0.0, 360.0, 80.0, 90.0))
    assert (cap.dec_deg, cap.radius_deg) == (90.0, pytest.approx(10.0 + PAD_DEG))


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


def _region(entry):
    from radiosim.io.config import build_sky_region

    return build_sky_region(entry)


def _validate(entry):
    from radiosim.io.config import parse_sky_source_config

    return parse_sky_source_config({"kind": "test_sources", "region": entry})


def test_each_shape_builds_from_its_config():
    circle = _region(
        {
            "shape": "sky_circle",
            "center_ra_deg": 1.0,
            "center_dec_deg": 2.0,
            "radius_deg": 3.0,
        }
    )
    rng = _region(
        {
            "shape": "coordinate_range",
            "ra_min_deg": 350.0,
            "ra_max_deg": 10.0,
            "dec_min_deg": -5.0,
            "dec_max_deg": 90.0,
        }
    )
    rect = _region(
        {
            "shape": "sky_rectangle",
            "center_ra_deg": 1.0,
            "center_dec_deg": 2.0,
            "width_deg": 3.0,
            "height_deg": 4.0,
        }
    )
    assert repr(circle).startswith("SkyRegion.sky_circle(")
    assert (rng.ra_min_deg, rng.ra_max_deg, rng.dec_max_deg) == (350.0, 10.0, 90.0)
    assert repr(rect).startswith("SkyRegion.sky_rectangle(")


@pytest.mark.parametrize(
    ("entry", "match"),
    [
        (
            {
                "shape": "box",
                "center_ra_deg": 1.0,
                "center_dec_deg": 2.0,
                "width_deg": 3.0,
                "height_deg": 4.0,
            },
            r"'box' is retired.*'coordinate_range'.*'sky_rectangle'",
        ),
        (
            {
                "shape": "cone",
                "center_ra_deg": 1.0,
                "center_dec_deg": 2.0,
                "radius_deg": 3.0,
            },
            r"'cone' is retired.*'sky_circle'",
        ),
        (
            {"center_ra_deg": 1.0, "center_dec_deg": 2.0, "radius_deg": 3.0},
            r"needs a shape.*no default",
        ),
        (
            {
                "shape": "coordinate_range",
                "ra_min_deg": 0.0,
                "ra_max_deg": 10.0,
                "dec_min_deg": 80.0,
                "dec_max_deg": 95.0,
            },
            r"cannot extend across a pole; use shape 'sky_rectangle'",
        ),
        (
            {
                "shape": "coordinate_range",
                "ra_min_deg": 10.0,
                "ra_max_deg": 10.0,
                "dec_min_deg": 0.0,
                "dec_max_deg": 5.0,
            },
            r"are equal",
        ),
        (
            {
                "shape": "sky_rectangle",
                "center_ra_deg": 1.0,
                "center_dec_deg": 2.0,
                "width_deg": 180.0,
                "height_deg": 4.0,
            },
            r"width_deg",
        ),
    ],
    ids=["box", "cone", "no_shape", "dec_past_pole", "equal_ra", "rectangle_180"],
)
def test_a_region_config_is_refused_by_name(entry, match):
    with pytest.raises(ValidationError, match=match):
        _validate(entry)


@pytest.mark.parametrize(
    ("call", "match"),
    [
        (
            lambda: SkyRegion.sky_circle(1.0, 95.0, 1.0),
            r"dec_deg must be in \[-90, 90\]",
        ),
        (lambda: SkyRegion.sky_circle(1.0, 0.0, 180.5), r"radius_deg must be in"),
        (lambda: SkyRegion.sky_rectangle(-1.0, 0.0, 2.0, 2.0), r"ra_deg must be in"),
        (lambda: SkyRegion.sky_rectangle(400.0, 0.0, 2.0, 2.0), r"ra_deg must be in"),
    ],
    ids=["circle_dec", "circle_radius", "rect_ra_low", "rect_ra_high"],
)
def test_the_python_api_refuses_what_the_config_refuses(
    call: Callable[[], object], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        _ = call()


def test_a_refused_region_entry_reports_its_own_error_only():
    """A single entry is not also tried as a list of entries, so the error has
    one line and no 'valid tuple' complaint."""
    entry = {
        "shape": "sky_circle",
        "center_ra_deg": 1.0,
        "center_dec_deg": 0.0,
        "radius_deg": 200.0,
    }
    with pytest.raises(ValidationError) as info:
        _ = _validate(entry)
    assert "valid tuple" not in str(info.value)
    assert info.value.error_count() == 1


def test_each_shape_builds_from_the_runtime_config_s_frozen_form():
    """The runtime configuration hands regions on as read-only mappings
    (``freeze_runtime_value``), a list as a tuple of them."""
    from radiosim.core.runtime_config import freeze_runtime_value

    entries = [
        {
            "shape": "sky_circle",
            "center_ra_deg": 1.0,
            "center_dec_deg": 2.0,
            "radius_deg": 3.0,
        },
        {
            "shape": "coordinate_range",
            "ra_min_deg": 350.0,
            "ra_max_deg": 10.0,
            "dec_min_deg": -5.0,
            "dec_max_deg": 5.0,
        },
        {
            "shape": "sky_rectangle",
            "center_ra_deg": 1.0,
            "center_dec_deg": 2.0,
            "width_deg": 3.0,
            "height_deg": 4.0,
        },
    ]
    for entry in entries:
        assert repr(_region(freeze_runtime_value(entry))).startswith(
            f"SkyRegion.{entry['shape']}("
        )
    union = _region(freeze_runtime_value(entries))
    assert len(union._iter_atomic()) == 3
