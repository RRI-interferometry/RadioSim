"""``UnionRegion.area_sr()`` is the exact solid angle of the union.

It used to count centre-inside HEALPix pixels at ``nside=512``, which is off
by a few percent for sub-degree members (-2.6% for two disjoint 0.3 deg
cones) and fed that error into the Poisson mean of region-limited synthetic
and extragalactic draws.

Every oracle here is independent of the implementation under test:

* closed forms: ``2 pi (1 - cos r)`` for a cap and ``w (sin d_hi - sin d_lo)``
  for a box, evaluated in 40-digit ``mpmath``;
* the two-cap intersection of Tovchigrechko & Vakser (2001, Protein Science
  10, 1572; the arccos form ``2 [pi - acos(.) - cos r1 acos(.) - cos r2
  acos(.)]``), in 40-digit ``mpmath``; the implementation uses a different
  (Gauss-Bonnet / L'Huilier) form;
* two boxes: their RA-arc overlap times the shared ``sin(dec)`` span;
* general unions: 30-digit ``mpmath`` tanh-sinh quadrature of the union's
  RA cross-section length over ``sin(dec)``, split at every member extreme
  and every boundary crossing (crossings from the vector formula in high
  precision), so the integrand is smooth on each piece and the quadrature
  error is far below the tolerances asserted.
"""

from __future__ import annotations

import inspect
import itertools
import re
import time

import mpmath as mp
import numpy as np
import pytest

from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky import SkyRegion
from radiosim.core.sky.loaders.extragalactic import load_extragalactic_point_sources
from radiosim.core.sky.loaders.synthetic import load_poisson_confusion
from radiosim.core.sky.operations.region import UnionRegion
from radiosim.core.sky.support.dnds import DNDS_MODELS

#: Relative tolerance against the 30/40-digit oracles. Overlapping members
#: are exact up to rounding (measured <= 1e-13); a cone of radius r alone
#: carries the rounding of its own ``2 pi (1 - cos r)`` (<= 2.3e-16 / r**2).
EXACT_RTOL = 1e-12


# ---------------------------------------------------------------------------
# Independent oracles
# ---------------------------------------------------------------------------


def _mp_cap(region) -> mp.mpf:
    with mp.workdps(40):
        return 2 * mp.pi * (1 - mp.cos(mp.mpf(region.radius.rad)))


def _mp_range(region) -> tuple[mp.mpf, mp.mpf, mp.mpf, mp.mpf]:
    """A coordinate range's RA start, RA width, Dec bottom and top (radians)."""
    lo = mp.mpf(region.ra_min_deg)
    span = mp.mpf(region.ra_max_deg) - lo
    if region.ra_min_deg > region.ra_max_deg:
        span += 360
    return (
        mp.radians(lo),
        mp.radians(span),
        mp.radians(mp.mpf(region.dec_min_deg)),
        mp.radians(mp.mpf(region.dec_max_deg)),
    )


def _mp_rectangle_edges(region):
    """A sky rectangle's inward edge normals and corner declinations, from
    the corners wcslib's gnomonic projection places at ``(+/-x, +/-y)``: each
    normal is the cross product of two neighbouring corners, turned towards
    the centre."""
    from astropy.wcs import WCS

    ra0, dec0 = float(region.center.ra.deg), float(region.center.dec.deg)
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [ra0, dec0]
    w.wcs.crpix = [1.0, 1.0]
    w.wcs.cdelt = [1.0, 1.0]
    half_x = np.degrees(np.tan(np.radians(float(region.width.deg)) / 2))
    half_y = np.degrees(np.tan(np.radians(float(region.height.deg)) / 2))
    ra, dec = w.wcs_pix2world(
        np.array([half_x, -half_x, -half_x, half_x]),
        np.array([half_y, half_y, -half_y, -half_y]),
        0,
    )

    def unit(a, d):
        a, d = mp.radians(mp.mpf(a)), mp.radians(mp.mpf(d))
        return [mp.cos(d) * mp.cos(a), mp.cos(d) * mp.sin(a), mp.sin(d)]

    corners = [unit(a, d) for a, d in zip(ra, dec, strict=True)]
    centre = unit(ra0, dec0)
    normals = []
    for i in range(4):
        p, q = corners[i], corners[(i + 1) % 4]
        n = [
            p[1] * q[2] - p[2] * q[1],
            p[2] * q[0] - p[0] * q[2],
            p[0] * q[1] - p[1] * q[0],
        ]
        norm = mp.sqrt(sum(x * x for x in n))
        n = [x / norm for x in n]
        if sum(x * y for x, y in zip(n, centre, strict=True)) < 0:
            n = [-x for x in n]
        normals.append(n)
    return normals, [mp.asin(c[2]) for c in corners]


def _mp_box(region) -> mp.mpf:
    with mp.workdps(40):
        _lo, width, bottom, top = _mp_range(region)
        return width * (mp.sin(top) - mp.sin(bottom))


def _mp_separation(a, b) -> mp.mpf:
    with mp.workdps(40):
        ra1, dec1 = mp.mpf(a.center.ra.rad), mp.mpf(a.center.dec.rad)
        ra2, dec2 = mp.mpf(b.center.ra.rad), mp.mpf(b.center.dec.rad)
        x = mp.cos(dec1) * mp.cos(ra1) - mp.cos(dec2) * mp.cos(ra2)
        y = mp.cos(dec1) * mp.sin(ra1) - mp.cos(dec2) * mp.sin(ra2)
        z = mp.sin(dec1) - mp.sin(dec2)
        chord = mp.sqrt(x * x + y * y + z * z)
        return 2 * mp.asin(min(chord / 2, mp.mpf(1)))


def _tovchigrechko_vakser_intersection(r1, r2, d) -> mp.mpf:
    """Solid angle shared by two caps (Tovchigrechko & Vakser 2001)."""
    with mp.workdps(40):
        r1, r2, d = mp.mpf(r1), mp.mpf(r2), mp.mpf(d)
        if d >= r1 + r2:
            return mp.mpf(0)
        if d <= abs(r1 - r2):
            return 2 * mp.pi * (1 - mp.cos(min(r1, r2)))
        if r1 + r2 + d >= 2 * mp.pi:  # complements disjoint: union is the sphere
            return (
                2 * mp.pi * (1 - mp.cos(r1)) + 2 * mp.pi * (1 - mp.cos(r2)) - 4 * mp.pi
            )
        t1 = mp.acos((mp.cos(d) - mp.cos(r1) * mp.cos(r2)) / (mp.sin(r1) * mp.sin(r2)))
        t2 = mp.acos((mp.cos(r2) - mp.cos(d) * mp.cos(r1)) / (mp.sin(d) * mp.sin(r1)))
        t3 = mp.acos((mp.cos(r1) - mp.cos(d) * mp.cos(r2)) / (mp.sin(d) * mp.sin(r2)))
        return 2 * (mp.pi - t1 - mp.cos(r1) * t2 - mp.cos(r2) * t3)


def _two_cone_union(a, b) -> float:
    lens = _tovchigrechko_vakser_intersection(
        a.radius.rad, b.radius.rad, _mp_separation(a, b)
    )
    return float(_mp_cap(a) + _mp_cap(b) - lens)


def _ra_overlap(lo_1, w_1, lo_2, w_2) -> mp.mpf:
    """Length shared by two RA arcs on the circle (shifted copies of arc 2)."""
    two_pi = 2 * mp.pi
    if w_1 >= two_pi:
        return w_2
    if w_2 >= two_pi:
        return w_1
    lo_1, lo_2 = lo_1 % two_pi, lo_2 % two_pi
    total = mp.mpf(0)
    for shift in (-two_pi, 0, two_pi):
        total += max(
            mp.mpf(0), min(lo_1 + w_1, lo_2 + shift + w_2) - max(lo_1, lo_2 + shift)
        )
    return total


def _two_box_union(a, b) -> float:
    with mp.workdps(40):

        def bounds(box):
            return _mp_range(box)

        lo_a, w_a, bot_a, top_a = bounds(a)
        lo_b, w_b, bot_b, top_b = bounds(b)
        bottom, top = max(bot_a, bot_b), min(top_a, top_b)
        overlap = mp.mpf(0)
        if top > bottom:
            overlap = _ra_overlap(lo_a, w_a, lo_b, w_b) * (mp.sin(top) - mp.sin(bottom))
        return float(_mp_box(a) + _mp_box(b) - overlap)


def _quadrature_union(regions) -> float:
    """30-digit tanh-sinh quadrature of the union cross-section in sin(dec)."""
    with mp.workdps(30):
        half_pi = mp.pi / 2
        members = []
        for r in regions:
            if hasattr(r, "radius"):
                ra, dec = mp.mpf(r.center.ra.rad), mp.mpf(r.center.dec.rad)
                members.append(("cone", ra, dec, mp.mpf(r.radius.rad)))
            elif hasattr(r, "width"):
                members.append(("rect", *_mp_rectangle_edges(r)))
            else:
                members.append(("box", *_mp_range(r)))

        def unit(ra, dec):
            return [mp.cos(dec) * mp.cos(ra), mp.cos(dec) * mp.sin(ra), mp.sin(dec)]

        def circles(m):
            # (plane normal, cos r) of each boundary circle that can bound an arc
            if m[0] == "cone":
                return [(unit(m[1], m[2]), mp.cos(m[3]))]
            if m[0] == "rect":
                return [(list(n), mp.mpf(0)) for n in m[1]]
            return [
                ([-mp.sin(e), mp.cos(e), mp.mpf(0)], mp.mpf(0))
                for e in (m[1], m[1] + m[2])
            ]

        def crossings(c1, k1, c2, k2):
            dot = sum(x * y for x, y in zip(c1, c2, strict=True))
            cross = [
                c1[1] * c2[2] - c1[2] * c2[1],
                c1[2] * c2[0] - c1[0] * c2[2],
                c1[0] * c2[1] - c1[1] * c2[0],
            ]
            s2 = sum(x * x for x in cross)
            if s2 < mp.mpf(10) ** -40:
                return []
            a = (k1 - k2 * dot) / s2
            b = (k2 - k1 * dot) / s2
            base = [a * x + b * y for x, y in zip(c1, c2, strict=True)]
            t2 = (1 - sum(x * x for x in base)) / s2
            if t2 < 0:
                return []
            t = mp.sqrt(t2)
            return [
                mp.asin(max(min(base[2] + sg * t * cross[2], 1), -1)) for sg in (-1, 1)
            ]

        kinks = {-half_pi, half_pi}
        for m in members:
            if m[0] == "cone":
                for v in (m[2] - m[3], m[2] + m[3]):
                    v = (
                        mp.pi - v
                        if v > half_pi
                        else (-mp.pi - v if v < -half_pi else v)
                    )
                    kinks.add(v)
            elif m[0] == "rect":
                normals, corner_decs = m[1], m[2]
                kinks |= set(corner_decs)
                for n in normals:
                    top = mp.asin(mp.sqrt(max(1 - n[2] ** 2, 0)))
                    kinks |= {top, -top}
                for (c1, k1), (c2, k2) in itertools.combinations(circles(m), 2):
                    kinks |= set(crossings(c1, k1, c2, k2))
            else:
                kinks |= {m[3], m[4]}
        for a, b in itertools.combinations(members, 2):
            for (c1, k1), (c2, k2) in itertools.product(circles(a), circles(b)):
                kinks |= set(crossings(c1, k1, c2, k2))
        kinks = sorted(k for k in kinks if -half_pi <= k <= half_pi)

        def hemisphere_arc(n, dec):
            """The RA arc of the parallel at ``dec`` where ``x . n >= 0``."""
            rad = mp.sqrt(n[0] ** 2 + n[1] ** 2)
            if rad == 0:
                return "full" if n[2] * mp.sin(dec) >= 0 else None
            k = -n[2] * mp.sin(dec) / (rad * mp.cos(dec))
            if k <= -1:
                return "full"
            if k >= 1:
                return None
            half = mp.acos(k)
            return (mp.atan2(n[1], n[0]) - half, 2 * half)

        def rect_arcs(m, dec):
            pieces = None
            for n in m[1]:
                a = hemisphere_arc(n, dec)
                if a is None:
                    return []
                if a == "full":
                    continue
                lo, w = a
                if pieces is None:
                    pieces = [(lo, lo + w)]
                    continue
                cut = []
                for p_lo, p_hi in pieces:
                    for shift in (-2 * mp.pi, 0, 2 * mp.pi):
                        x_lo, x_hi = max(p_lo, lo + shift), min(p_hi, lo + w + shift)
                        if x_hi > x_lo:
                            cut.append((x_lo, x_hi))
                pieces = cut
            if pieces is None:
                return [(mp.mpf(0), 2 * mp.pi)]
            return [(lo, hi - lo) for lo, hi in pieces]

        def arcs_of(m, dec):
            if m[0] == "rect":
                return rect_arcs(m, dec)
            a = arc(m, dec)
            return [] if a is None else [a]

        def arc(m, dec):
            if m[0] == "box":
                return (m[1], m[2]) if m[3] < dec < m[4] else None
            _, ra, d0, r = m
            if abs(dec - d0) >= r:
                return None
            if mp.pi - abs(dec + d0) <= r:
                return (mp.mpf(0), 2 * mp.pi)
            x = (mp.cos(r) - mp.sin(dec) * mp.sin(d0)) / (mp.cos(dec) * mp.cos(d0))
            h = mp.acos(max(min(x, 1), -1))
            return (ra - h, 2 * h)

        def length(z):
            dec = mp.asin(z)
            arcs = [a for m in members for a in arcs_of(m, dec)]
            if not arcs:
                return mp.mpf(0)
            two_pi = 2 * mp.pi
            if any(w >= two_pi for _, w in arcs):
                return two_pi
            pieces = []
            for lo, w in arcs:
                s = lo % two_pi
                if s + w > two_pi:
                    pieces += [(s, two_pi), (mp.mpf(0), s + w - two_pi)]
                else:
                    pieces.append((s, s + w))
            pieces.sort()
            total, (cs, ce) = mp.mpf(0), pieces[0]
            for s, e in pieces[1:]:
                if s <= ce:
                    ce = max(ce, e)
                else:
                    total += ce - cs
                    cs, ce = s, e
            return min(total + ce - cs, two_pi)

        total = mp.mpf(0)
        for lo, hi in itertools.pairwise(kinks):
            if hi > lo:
                total += mp.quad(length, [mp.sin(lo), mp.sin(hi)])
        return float(total)


# ---------------------------------------------------------------------------
# Signature
# ---------------------------------------------------------------------------


def test_area_sr_has_the_abstract_signature():
    """No ``nside``: the union area does not depend on a pixelization."""
    assert list(inspect.signature(UnionRegion.area_sr).parameters) == ["self"]


# ---------------------------------------------------------------------------
# (a) disjoint members: exact sum of closed forms
# ---------------------------------------------------------------------------

DISJOINT = [
    pytest.param(
        [SkyRegion.sky_circle(10.0, 0.0, 0.3), SkyRegion.sky_circle(20.0, 0.0, 0.3)],
        id="two_0p3deg_cones",
    ),
    pytest.param(
        [
            SkyRegion.sky_circle(150.0, -25.0, 0.3),
            SkyRegion.sky_circle(150.7, -25.0, 0.3),
        ],
        id="two_0p3deg_cones_nearly_touching",
    ),
    pytest.param(
        [
            SkyRegion.sky_circle(40.0, 10.0, 0.4),
            SkyRegion.coordinate_range(40.75, 41.25, 9.75, 10.25),
        ],
        id="cone_and_box",
    ),
    pytest.param(
        [
            SkyRegion.coordinate_range(358.5, 359.5, 9.5, 10.5),
            SkyRegion.coordinate_range(0.30000000000000004, 1.3, 9.5, 10.5),
        ],
        id="two_boxes_across_ra_0",
    ),
    pytest.param(
        [
            SkyRegion.coordinate_range(359.5, 0.10000000000002274, -30.15, -29.85),
            SkyRegion.coordinate_range(0.125, 0.275, -30.15, -29.85),
            SkyRegion.sky_circle(0.0, -29.0, 0.2),
        ],
        id="ra_wrapping_box_plus_two",
    ),
]


@pytest.mark.parametrize("regions", DISJOINT)
def test_disjoint_union_is_the_sum_of_member_areas(regions):
    union = SkyRegion.union(regions)
    oracle = sum(_mp_cap(r) if hasattr(r, "radius") else _mp_box(r) for r in regions)
    # The members' own closed forms, summed: equal to rounding.
    member_sum = sum(r.area_sr() for r in regions)
    assert union.area_sr() == pytest.approx(member_sum, rel=1e-12, abs=0.0)
    # Against the 40-digit closed forms: within the cone formula's rounding.
    assert union.area_sr() == pytest.approx(float(oracle), rel=1e-9, abs=0.0)


# ---------------------------------------------------------------------------
# (b) two overlapping cones: 2 caps - lens
# ---------------------------------------------------------------------------

CONE_PAIRS = [
    pytest.param(
        SkyRegion.sky_circle(150.0, -25.0, 0.5),
        SkyRegion.sky_circle(150.6, -25.0, 0.5),
        id="0p5deg_overlap",
    ),
    pytest.param(
        SkyRegion.sky_circle(30.0, 0.0, 0.5),
        SkyRegion.sky_circle(30.2, 0.0, 0.5),
        id="0p5deg_deep_overlap",
    ),
    pytest.param(
        SkyRegion.sky_circle(30.0, 0.0, 0.05),
        SkyRegion.sky_circle(30.06, 0.0, 0.05),
        id="0p05deg_overlap",
    ),
    pytest.param(
        SkyRegion.sky_circle(0.0, 0.0, 1.0),
        SkyRegion.sky_circle(1.999999, 0.0, 1.0),
        id="almost_tangent",
    ),
    pytest.param(
        SkyRegion.sky_circle(0.0, 0.0, 1.0),
        SkyRegion.sky_circle(2.0, 0.0, 1.0),
        id="tangent",
    ),
    pytest.param(
        SkyRegion.sky_circle(80.0, 40.0, 2.0),
        SkyRegion.sky_circle(80.5, 40.2, 0.4),
        id="nested",
    ),
    pytest.param(
        SkyRegion.sky_circle(80.0, 40.0, 2.0),
        SkyRegion.sky_circle(80.0, 40.0, 2.0),
        id="identical",
    ),
    pytest.param(
        SkyRegion.sky_circle(10.0, 88.5, 3.0),
        SkyRegion.sky_circle(190.0, 88.0, 2.0),
        id="across_the_pole",
    ),
    pytest.param(
        SkyRegion.sky_circle(0.0, 0.0, 90.0),
        SkyRegion.sky_circle(178.0, 0.0, 90.5),
        id="antipodal_large_lens",
    ),
    pytest.param(
        SkyRegion.sky_circle(0.0, 10.0, 120.0),
        SkyRegion.sky_circle(179.0, -10.0, 59.5),
        id="antipodal_large_unequal",
    ),
    pytest.param(
        SkyRegion.sky_circle(0.0, 0.0, 95.0),
        SkyRegion.sky_circle(175.0, 0.0, 95.0),
        id="antipodal_covers_sphere",
    ),
]


@pytest.mark.parametrize(("a", "b"), CONE_PAIRS)
def test_two_cone_union_matches_the_published_lens_formula(a, b):
    assert SkyRegion.union([a, b]).area_sr() == pytest.approx(
        _two_cone_union(a, b), rel=EXACT_RTOL, abs=0.0
    )


def test_identical_and_nested_cones_reduce_to_the_larger_cap():
    big = SkyRegion.sky_circle(80.0, 40.0, 2.0)
    small = SkyRegion.sky_circle(80.5, 40.2, 0.4)
    cap = float(_mp_cap(big))
    assert SkyRegion.union([big, big]).area_sr() == pytest.approx(cap, rel=EXACT_RTOL)
    assert SkyRegion.union([big, small]).area_sr() == pytest.approx(cap, rel=EXACT_RTOL)


# ---------------------------------------------------------------------------
# (c) two overlapping boxes: RA/Dec interval intersection
# ---------------------------------------------------------------------------

BOX_PAIRS = [
    pytest.param(
        SkyRegion.coordinate_range(9.0, 11.0, 29.0, 31.0),
        SkyRegion.coordinate_range(10.0, 12.0, 29.5, 31.5),
        id="plain",
    ),
    pytest.param(
        SkyRegion.coordinate_range(357.0, 1.0, 8.5, 11.5),
        SkyRegion.coordinate_range(359.5, 2.5, 9.5, 12.5),
        id="ra_wrap",
    ),
    pytest.param(
        SkyRegion.coordinate_range(0.09999999999999998, 0.5, -40.1, -39.9),
        SkyRegion.coordinate_range(
            359.65, 0.14999999999997726, -40.15, -39.949999999999996
        ),
        id="ra_wrap_subdegree",
    ),
    pytest.param(
        SkyRegion.coordinate_range(10.0, 50.0, 75.0, 90.0),
        SkyRegion.coordinate_range(10.0, 90.0, 85.0, 90.0),
        id="pole_clipped",
    ),
    pytest.param(
        SkyRegion.coordinate_range(185.0, 215.0, -90.0, -80.0),
        SkyRegion.coordinate_range(145.0, 195.0, -90.0, -84.0),
        id="south_pole_clipped",
    ),
    pytest.param(
        SkyRegion.coordinate_range(0.0, 360.0, -5.0, 5.0),
        SkyRegion.coordinate_range(80.0, 100.0, 1.0, 7.0),
        id="full_ra_band",
    ),
    pytest.param(
        SkyRegion.coordinate_range(97.0, 103.0, 9.0, 11.0),
        SkyRegion.coordinate_range(99.0, 101.0, 9.0, 11.0),
        id="nested",
    ),
    pytest.param(
        SkyRegion.coordinate_range(99.0, 101.0, 9.0, 11.0),
        SkyRegion.coordinate_range(99.0, 101.0, 9.0, 11.0),
        id="identical",
    ),
    pytest.param(
        SkyRegion.coordinate_range(99.0, 101.0, 9.0, 11.0),
        SkyRegion.coordinate_range(101.0, 103.0, 9.0, 11.0),
        id="shared_edge",
    ),
    pytest.param(
        SkyRegion.coordinate_range(220.0, 160.0, -2.0, 2.0),
        SkyRegion.coordinate_range(140.0, 240.0, -1.0, 3.0),
        id="overlap_on_both_ends",
    ),
]


@pytest.mark.parametrize(("a", "b"), BOX_PAIRS)
def test_two_box_union_matches_interval_intersection(a, b):
    assert SkyRegion.union([a, b]).area_sr() == pytest.approx(
        _two_box_union(a, b), rel=EXACT_RTOL, abs=0.0
    )


# ---------------------------------------------------------------------------
# (d) general overlaps: high-precision quadrature oracle
# ---------------------------------------------------------------------------

GENERAL = [
    pytest.param(
        [
            SkyRegion.sky_circle(10.0, 20.0, 2.0),
            SkyRegion.coordinate_range(10.5, 13.5, 19.0, 21.0),
        ],
        id="cone_box",
    ),
    pytest.param(
        [
            SkyRegion.sky_circle(0.3, -5.0, 0.4),
            SkyRegion.coordinate_range(359.75, 0.25, -5.15, -4.85),
        ],
        id="cone_box_ra_wrap",
    ),
    pytest.param(
        [
            SkyRegion.sky_circle(150.0, -25.0, 0.5),
            SkyRegion.sky_circle(150.6, -25.0, 0.5),
            SkyRegion.sky_circle(150.3, -24.6, 0.4),
        ],
        id="three_mutually_overlapping_cones",
    ),
    pytest.param(
        [
            SkyRegion.sky_circle(200.0, 45.0, 0.05),
            SkyRegion.coordinate_range(200.01, 200.07, 44.975, 45.025),
            SkyRegion.sky_circle(200.0, 45.05, 0.05),
        ],
        id="0p05deg_cones_and_box",
    ),
    pytest.param(
        [
            SkyRegion.sky_circle(0.0, 88.0, 5.0),
            SkyRegion.coordinate_range(10.0, 50.0, 83.0, 87.0),
        ],
        id="cone_over_pole_and_box",
    ),
    pytest.param(
        [SkyRegion.sky_circle(0.0, 90.0, 3.0), SkyRegion.sky_circle(10.0, 87.0, 2.0)],
        id="cone_centred_on_pole",
    ),
    pytest.param(
        [
            SkyRegion.sky_circle(0.0, 0.0, 100.0),
            SkyRegion.coordinate_range(130.0, 230.0, -30.0, 30.0),
        ],
        id="large_cone_and_box",
    ),
    pytest.param(
        [
            SkyRegion.coordinate_range(9.0, 11.0, 29.0, 31.0),
            SkyRegion.coordinate_range(10.0, 12.0, 29.5, 31.5),
            SkyRegion.coordinate_range(10.0, 11.0, 28.0, 31.0),
        ],
        id="three_boxes",
    ),
]


RECTANGLE_UNIONS = [
    pytest.param(
        [
            SkyRegion.sky_rectangle(10.0, 20.0, 4.0, 2.0),
            SkyRegion.sky_circle(11.0, 20.5, 1.0),
        ],
        id="rectangle_and_circle",
    ),
    pytest.param(
        [
            SkyRegion.sky_rectangle(0.5, -30.0, 6.0, 3.0),
            SkyRegion.coordinate_range(358.0, 4.0, -31.0, -29.5),
        ],
        id="rectangle_and_range_across_ra_0",
    ),
    pytest.param(
        [
            SkyRegion.sky_rectangle(100.0, 40.0, 8.0, 5.0),
            SkyRegion.sky_rectangle(103.0, 41.0, 6.0, 6.0),
        ],
        id="two_rectangles",
    ),
    pytest.param(
        [
            SkyRegion.sky_rectangle(100.0, 89.0, 10.0, 6.0),
            SkyRegion.sky_circle(280.0, 88.0, 2.5),
        ],
        id="rectangle_holding_the_pole_and_circle",
    ),
    pytest.param(
        [
            SkyRegion.sky_rectangle(300.0, 10.0, 120.0, 80.0),
            SkyRegion.coordinate_range(330.0, 30.0, -10.0, 20.0),
            SkyRegion.sky_circle(250.0, 40.0, 15.0),
        ],
        id="large_rectangle_range_and_circle",
    ),
]


@pytest.mark.parametrize("regions", RECTANGLE_UNIONS)
def test_union_with_rectangles_matches_quadrature(regions):
    """The sweep with rectangle members against the 30-digit quadrature whose
    rectangle edges come from wcslib's corners."""
    assert SkyRegion.union(regions).area_sr() == pytest.approx(
        _quadrature_union(regions), rel=EXACT_RTOL, abs=0.0
    )


def test_a_rectangle_disjoint_from_the_rest_adds_its_closed_form():
    regions = [
        SkyRegion.sky_rectangle(10.0, 20.0, 4.0, 2.0),
        SkyRegion.sky_circle(60.0, 20.0, 1.0),
    ]
    union = SkyRegion.union(regions)
    assert union.area_sr() == pytest.approx(
        sum(r.area_sr() for r in regions), rel=1e-15
    )
    assert union.area_sr() == pytest.approx(_quadrature_union(regions), rel=EXACT_RTOL)


@pytest.mark.parametrize("regions", GENERAL)
def test_general_union_matches_quadrature(regions):
    assert SkyRegion.union(regions).area_sr() == pytest.approx(
        _quadrature_union(regions), rel=EXACT_RTOL, abs=0.0
    )


def test_nested_union_via_create_matches_the_flat_union():
    c1 = SkyRegion.sky_circle(150.0, -25.0, 0.5)
    c2 = SkyRegion.sky_circle(150.6, -25.0, 0.5)
    box = SkyRegion.coordinate_range(150.6, 151.20000000000002, -25.4, -25.0)
    nested = SkyRegion.union([SkyRegion.union([c1, c2]), box])
    # Also a union object built directly around another union.
    direct = UnionRegion([UnionRegion([c1, c2]), box])
    oracle = _quadrature_union([c1, c2, box])
    assert nested.area_sr() == pytest.approx(oracle, rel=EXACT_RTOL, abs=0.0)
    assert direct.area_sr() == pytest.approx(oracle, rel=EXACT_RTOL, abs=0.0)


def test_union_with_a_whole_sphere_cone_is_the_sphere():
    union = SkyRegion.union(
        [
            SkyRegion.sky_circle(0.0, 0.0, 200.0),
            SkyRegion.coordinate_range(355.0, 5.0, -5.0, 5.0),
        ]
    )
    assert union.area_sr() == pytest.approx(4.0 * np.pi, rel=1e-14)


def test_unsupported_member_is_rejected():
    class Strip(SkyRegion):
        def contains(self, ra_rad, dec_rad):
            return np.zeros(len(ra_rad), dtype=bool)

        def healpix_mask(self, nside, coordinate_frame="icrs", *, nest=False):
            raise NotImplementedError

        def healpix_cover(self, nside, coordinate_frame="icrs", *, nest=False):
            raise NotImplementedError

        def area_sr(self):
            return 1.0

    with pytest.raises(
        TypeError, match="sky_circle, coordinate_range, sky_rectangle and union"
    ):
        UnionRegion([Strip(), SkyRegion.sky_circle(0.0, 0.0, 1.0)]).area_sr()


# ---------------------------------------------------------------------------
# Single-shape closed forms (checked alongside the union)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "box",
    [
        pytest.param(
            SkyRegion.coordinate_range(0.0, 360.0, -5.0, 5.0),
            id="width_over_360_clamped",
        ),
        pytest.param(
            SkyRegion.coordinate_range(355.0, 5.0, 75.0, 90.0), id="north_pole_clipped"
        ),
        pytest.param(
            SkyRegion.coordinate_range(355.0, 5.0, -90.0, -87.0),
            id="south_pole_clipped",
        ),
        pytest.param(
            SkyRegion.coordinate_range(0.0, 360.0, -90.0, 90.0), id="whole_sphere"
        ),
        pytest.param(
            SkyRegion.coordinate_range(345.0, 15.0, 85.0, 90.0), id="centred_on_pole"
        ),
        pytest.param(
            SkyRegion.coordinate_range(359.79999999999995, 360.0, -0.1, 0.1),
            id="tiny_across_ra_0",
        ),
    ],
)
def test_box_area_matches_its_clipped_closed_form(box):
    assert box.area_sr() == pytest.approx(float(_mp_box(box)), rel=1e-12, abs=0.0)


def test_whole_sphere_box_and_cone():
    assert SkyRegion.coordinate_range(
        0.0, 360.0, -90.0, 90.0
    ).area_sr() == pytest.approx(4.0 * np.pi)
    assert SkyRegion.sky_circle(0.0, 0.0, 180.0).area_sr() == pytest.approx(4.0 * np.pi)
    # A radius beyond 180 deg still contains every direction.
    assert SkyRegion.sky_circle(0.0, 0.0, 270.0).area_sr() == pytest.approx(4.0 * np.pi)


# ---------------------------------------------------------------------------
# (f) determinism and cost
# ---------------------------------------------------------------------------


def _ten_member_union() -> list[SkyRegion]:
    regions: list[SkyRegion] = []
    for i in range(10):
        ra, dec = 100.0 + 0.3 * i, -30.0 + 0.1 * i
        if i % 2:
            regions.append(SkyRegion.sky_circle(ra, dec, 0.4))
        else:
            regions.append(
                SkyRegion.coordinate_range(ra - 0.25, ra + 0.25, dec - 0.2, dec + 0.2)
            )
    return regions


def test_ten_member_union_is_fast_deterministic_and_exact():
    regions = _ten_member_union()
    union = SkyRegion.union(regions)
    union.area_sr()  # warm up imports
    start = time.perf_counter()
    values = [union.area_sr() for _ in range(5)]
    per_call = (time.perf_counter() - start) / 5
    # Measured about 2-3 ms on an Apple M-series laptop; the budget leaves
    # room for a loaded machine and is far below a loader's setup cost.
    assert per_call < 0.25, per_call
    assert len(set(values)) == 1
    # Member order does not matter beyond rounding.
    reversed_union = SkyRegion.union(regions[::-1])
    assert reversed_union.area_sr() == pytest.approx(values[0], rel=1e-13, abs=0.0)
    assert values[0] == pytest.approx(
        _quadrature_union(regions), rel=EXACT_RTOL, abs=0.0
    )


# ---------------------------------------------------------------------------
# (e) loaders use the exact union area
# ---------------------------------------------------------------------------

_OVERLAPPING_HALF_DEG = [
    SkyRegion.sky_circle(150.0, -25.0, 0.5),
    SkyRegion.sky_circle(150.6, -25.0, 0.5),
]


def _logged_lambda(notes: str) -> float:
    match = re.search(r"λ=([0-9.]+)", notes)
    assert match is not None, notes
    return float(match.group(1))


@pytest.fixture
def precision() -> PrecisionConfig:
    return PrecisionConfig.standard()


def test_poisson_confusion_lambda_uses_the_true_union_area(precision):
    region = SkyRegion.union(_OVERLAPPING_HALF_DEG)
    band = (1e-3, 1e-1)
    sky = load_poisson_confusion(
        flux_range_jy=band,
        reference_frequency=154e6,
        region=region,
        seed=7,
        precision=precision,
    )
    model = DNDS_MODELS["franzen2019_gleam_154mhz"]
    lam = model.integrated_counts(*band) * _two_cone_union(*_OVERLAPPING_HALF_DEG)
    assert _logged_lambda(str(sky.provenance.notes)) == pytest.approx(lam, abs=0.051)
    assert np.all(
        region.contains(
            np.asarray(sky.point.ra_rad, dtype=np.float64),
            np.asarray(sky.point.dec_rad, dtype=np.float64),
        )
    )


def test_extragalactic_lambda_and_clustered_count_use_the_true_union_area(precision):
    """Isotropic λ = density x exact area; the clustered draw realizes it.

    ``clustering_amp=1e-12`` runs the clustered code path (per-pixel counts on
    the region's cover, rejection by ``contains``) with an overdensity far
    below shot noise, so its count is ``Poisson(density x true area)`` up to
    the dither's 1/256-pixel granularity (<= 2e-3 relative, see
    ``test_sky_extragalactic_region_counts.py``).
    """
    region = SkyRegion.union(_OVERLAPPING_HALF_DEG)
    model = DNDS_MODELS["gervasi2008_150mhz"]
    area = _two_cone_union(*_OVERLAPPING_HALF_DEG)

    iso_band = (1e-3, 1e-1)
    iso = load_extragalactic_point_sources(
        flux_range_jy=iso_band,
        clustering_amp=0.0,
        region=region,
        seed=11,
        precision=precision,
    )
    iso_lam = model.integrated_counts(*iso_band) * area
    assert _logged_lambda(str(iso.provenance.notes)) == pytest.approx(
        iso_lam, abs=0.051
    )

    deep = (1e-6, 1e-1)
    lam = model.integrated_counts(*deep) * area
    clustered = load_extragalactic_point_sources(
        flux_range_jy=deep,
        clustering_amp=1e-12,
        region=region,
        seed=20261106,
        max_sources=10_000_000,
        precision=precision,
    )
    assert _logged_lambda(str(clustered.provenance.notes)) == pytest.approx(
        lam, abs=0.051
    )
    n = clustered.n_point_sources
    assert abs(n - lam) <= 5.0 * np.sqrt(lam) + 2e-3 * lam, (n, lam, n / lam)
