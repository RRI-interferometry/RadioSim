"""Tests for radiosim.core.sky.operations.region — SkyRegion spatial filtering."""

import healpy as hp
import numpy as np
import pytest
from astropy.coordinates import SkyCoord

from radiosim.core.sky import SkyRegion

# ---------------------------------------------------------------------------
# Cone
# ---------------------------------------------------------------------------


class TestCone:
    def test_cone_basic(self):
        """Cone at (180, 0) with radius 10 deg: center included, antipode excluded."""
        region = SkyRegion.sky_circle(ra_deg=180.0, dec_deg=0.0, radius_deg=10.0)

        ra_rad = np.deg2rad(np.array([180.0, 0.0, 185.0]))
        dec_rad = np.deg2rad(np.array([0.0, 0.0, 3.0]))
        mask = region.contains(ra_rad, dec_rad)

        assert mask[0] is np.True_  # center point
        assert mask[1] is np.False_  # antipode
        assert mask[2] is np.True_  # near center

    def test_cone_validation(self):
        """Cone with non-positive radius raises ValueError."""
        with pytest.raises(ValueError, match="radius_deg must be positive"):
            SkyRegion.sky_circle(ra_deg=0.0, dec_deg=0.0, radius_deg=0.0)
        with pytest.raises(ValueError, match="radius_deg must be positive"):
            SkyRegion.sky_circle(ra_deg=0.0, dec_deg=0.0, radius_deg=-5.0)


# ---------------------------------------------------------------------------
# Box
# ---------------------------------------------------------------------------


class TestBox:
    def test_box_basic(self):
        """Box at (180, 0) with 20x10 deg: interior included, exterior excluded."""
        region = SkyRegion.coordinate_range(170.0, 190.0, -5.0, 5.0)

        ra_rad = np.deg2rad(np.array([180.0, 180.0, 200.0]))
        dec_rad = np.deg2rad(np.array([3.0, 20.0, 0.0]))
        mask = region.contains(ra_rad, dec_rad)

        assert mask[0] is np.True_  # inside
        assert mask[1] is np.False_  # above box (dec=20 > half_h=5)
        assert mask[2] is np.False_  # outside RA range

    def test_box_ra_wrap(self):
        """Box near RA=0 wraps around: point at RA=1 deg is inside."""
        region = SkyRegion.coordinate_range(354.0, 4.0, -5.0, 5.0)
        # RA=1 should be inside (359-5=354 to 359+5=364 -> wraps to 4 deg)
        ra_rad = np.deg2rad(np.array([1.0, 180.0]))
        dec_rad = np.deg2rad(np.array([0.0, 0.0]))
        mask = region.contains(ra_rad, dec_rad)

        assert mask[0] is np.True_  # crosses RA=0
        assert mask[1] is np.False_  # far away

    def test_the_retired_box_and_cone_are_refused_by_name(self):
        """``SkyRegion.box`` names both replacements; ``cone`` names sky_circle."""
        with pytest.raises(
            ValueError, match=r"SkyRegion\.coordinate_range.*SkyRegion\.sky_rectangle"
        ):
            SkyRegion.box(ra_deg=0.0, dec_deg=0.0, width_deg=10.0, height_deg=10.0)
        with pytest.raises(ValueError, match=r"SkyRegion\.sky_circle"):
            SkyRegion.cone(0.0, 0.0, 1.0)

    def test_coordinate_range_validation(self):
        with pytest.raises(ValueError, match="are equal"):
            SkyRegion.coordinate_range(10.0, 10.0, -5.0, 5.0)
        with pytest.raises(ValueError, match="less than dec_max_deg"):
            SkyRegion.coordinate_range(0.0, 10.0, 5.0, 5.0)
        with pytest.raises(ValueError, match="sky_rectangle"):
            SkyRegion.coordinate_range(0.0, 10.0, 80.0, 95.0)
        with pytest.raises(ValueError, match=r"ra_max_deg must be in \[0, 360\]"):
            SkyRegion.coordinate_range(0.0, 361.0, 0.0, 5.0)


# ---------------------------------------------------------------------------
# Union
# ---------------------------------------------------------------------------


class TestUnion:
    def test_union_basic(self):
        """Union of two non-overlapping cones contains points in either cone."""
        c1 = SkyRegion.sky_circle(ra_deg=0.0, dec_deg=0.0, radius_deg=5.0)
        c2 = SkyRegion.sky_circle(ra_deg=180.0, dec_deg=0.0, radius_deg=5.0)
        union = SkyRegion.union([c1, c2])

        ra_rad = np.deg2rad(np.array([0.0, 180.0, 90.0]))
        dec_rad = np.deg2rad(np.array([0.0, 0.0, 0.0]))
        mask = union.contains(ra_rad, dec_rad)

        assert mask[0] is np.True_  # in first cone
        assert mask[1] is np.True_  # in second cone
        assert mask[2] is np.False_  # in neither

    def test_union_flattening(self):
        """Union of unions is flattened — no nested union objects."""
        c1 = SkyRegion.sky_circle(ra_deg=0.0, dec_deg=0.0, radius_deg=5.0)
        c2 = SkyRegion.sky_circle(ra_deg=90.0, dec_deg=0.0, radius_deg=5.0)
        c3 = SkyRegion.sky_circle(ra_deg=180.0, dec_deg=0.0, radius_deg=5.0)

        inner_union = SkyRegion.union([c1, c2])
        outer_union = SkyRegion.union([inner_union, c3])

        # All sub-regions should be atomic (cone), not union
        from radiosim.core.sky.operations.region import UnionRegion

        assert isinstance(outer_union, UnionRegion)
        for sub in outer_union._sub_regions:
            assert not isinstance(sub, UnionRegion)
        assert len(outer_union._sub_regions) == 3

    def test_union_single(self):
        """Union of a single region returns that region directly."""
        from radiosim.core.sky.operations.region import SkyCircleRegion

        c1 = SkyRegion.sky_circle(ra_deg=0.0, dec_deg=0.0, radius_deg=5.0)
        result = SkyRegion.union([c1])
        assert isinstance(result, SkyCircleRegion)
        assert result is c1

    def test_union_area_sr_is_exact_and_takes_no_resolution(self):
        """Two disjoint 2 deg cones: the union area is the sum of the caps.

        ``area_sr`` has the abstract signature (no ``nside``): the union area
        does not depend on any pixelization. The exact oracles live in
        ``test_sky_union_area.py``.
        """
        import inspect

        c1 = SkyRegion.sky_circle(ra_deg=0.0, dec_deg=0.0, radius_deg=2.0)
        c2 = SkyRegion.sky_circle(ra_deg=180.0, dec_deg=0.0, radius_deg=2.0)
        union = SkyRegion.union([c1, c2])

        assert list(inspect.signature(union.area_sr).parameters) == []
        cap = 2.0 * np.pi * (1.0 - np.cos(np.radians(2.0)))
        assert union.area_sr() == pytest.approx(2.0 * cap, rel=1e-12)


# ---------------------------------------------------------------------------
# HEALPix mask
# ---------------------------------------------------------------------------


class TestHealpixMask:
    def test_healpix_mask_cone(self):
        """Cone healpix_mask returns a valid boolean mask with partial coverage."""
        nside = 32
        npix = hp.nside2npix(nside)
        region = SkyRegion.sky_circle(ra_deg=180.0, dec_deg=0.0, radius_deg=20.0)
        mask = region.healpix_mask(nside)

        assert mask.dtype == bool
        assert mask.shape == (npix,)
        assert 0 < np.sum(mask) < npix

    def test_healpix_mask_box(self):
        """Box healpix_mask returns a valid boolean mask with partial coverage."""
        nside = 32
        npix = hp.nside2npix(nside)
        region = SkyRegion.coordinate_range(160.0, 200.0, -10.0, 10.0)
        mask = region.healpix_mask(nside)

        assert mask.dtype == bool
        assert mask.shape == (npix,)
        assert 0 < np.sum(mask) < npix

    def test_healpix_mask_box_matches_contains_on_icrs_pixel_centers(self):
        """Box HEALPix masking uses the same geometry as contains()."""
        nside = 16
        region = SkyRegion.coordinate_range(330.0, 10.0, 0.0, 20.0)
        mask = region.healpix_mask(nside)

        theta, phi = hp.pix2ang(nside, np.arange(hp.nside2npix(nside)))
        expected = region.contains(phi, np.pi / 2 - theta)

        np.testing.assert_array_equal(mask, expected)

    def test_healpix_mask_box_matches_contains_on_galactic_pixel_centers(self):
        """Galactic HEALPix masks still apply the ICRS box contract."""
        nside = 8
        region = SkyRegion.coordinate_range(97.5, 142.5, 10.0, 40.0)
        mask = region.healpix_mask(nside, coordinate_frame="galactic")

        theta, phi = hp.pix2ang(nside, np.arange(hp.nside2npix(nside)))
        icrs = SkyCoord(l=phi, b=np.pi / 2 - theta, unit="rad", frame="galactic").icrs
        expected = region.contains(icrs.ra.rad, icrs.dec.rad)

        np.testing.assert_array_equal(mask, expected)

    def test_healpix_mask_box_near_pole_does_not_raise(self):
        """Polar boxes avoid healpy.query_polygon degeneracy."""
        mask = SkyRegion.coordinate_range(330.0, 30.0, 70.0, 90.0).healpix_mask(64)

        assert mask.dtype == bool
        assert mask.any()


# ---------------------------------------------------------------------------
# __repr__
# ---------------------------------------------------------------------------


class TestRepr:
    def test_repr_cone(self):
        """Sky-circle repr contains expected substrings."""
        r = SkyRegion.sky_circle(ra_deg=83.6, dec_deg=22.0, radius_deg=5.0)
        s = repr(r)
        assert "SkyRegion.sky_circle" in s
        assert "ra=" in s
        assert "dec=" in s
        assert "radius=" in s

    def test_repr_box(self):
        """Coordinate-range repr names its four bounds."""
        r = SkyRegion.coordinate_range(170.0, 190.0, -35.0, -25.0)
        s = repr(r)
        assert "SkyRegion.coordinate_range" in s
        for bound in ("ra_min=", "ra_max=", "dec_min=", "dec_max="):
            assert bound in s

    def test_repr_union(self):
        """Union repr contains expected substrings."""
        c1 = SkyRegion.sky_circle(ra_deg=0.0, dec_deg=0.0, radius_deg=5.0)
        c2 = SkyRegion.sky_circle(ra_deg=90.0, dec_deg=0.0, radius_deg=5.0)
        u = SkyRegion.union([c1, c2])
        s = repr(u)
        assert "SkyRegion.union" in s
        assert "2 sub-regions" in s


# ---------------------------------------------------------------------------
# Additional edge-case tests
# ---------------------------------------------------------------------------


class TestConeEdgeCases:
    def test_cone_at_pole(self):
        """Cone near the north pole (Dec=+89 deg, radius=5 deg) works correctly."""
        region = SkyRegion.sky_circle(ra_deg=45.0, dec_deg=89.0, radius_deg=5.0)

        # Point at the pole (Dec=90) should be inside (1 deg away < 5 deg radius)
        ra_rad = np.deg2rad(np.array([45.0, 45.0, 180.0]))
        dec_rad = np.deg2rad(np.array([90.0, 80.0, 0.0]))
        mask = region.contains(ra_rad, dec_rad)

        assert mask[0] is np.True_  # pole is 1 deg away
        assert mask[1] is np.False_  # 9 deg away > 5 deg radius
        assert mask[2] is np.False_  # far away

    def test_cone_large_radius(self):
        """Cone with radius=90 deg covers roughly half the sky."""
        region = SkyRegion.sky_circle(ra_deg=0.0, dec_deg=0.0, radius_deg=90.0)

        nside = 16
        npix = hp.nside2npix(nside)
        mask = region.healpix_mask(nside)

        # 90-degree radius = exact hemisphere, should be ~50% of pixels
        frac = np.sum(mask) / npix
        assert 0.4 < frac < 0.6


class TestBoxEdgeCases:
    def test_box_at_south_pole(self):
        """Box at Dec=-85 deg with height=20 deg: dec is clamped to [-90, 90]."""
        region = SkyRegion.coordinate_range(150.0, 210.0, -90.0, -75.0)

        # Point at Dec=-80 should be inside (within -85+10=-75 to -85-10=-95 -> -90)
        ra_rad = np.deg2rad(np.array([180.0, 180.0]))
        dec_rad = np.deg2rad(np.array([-80.0, -60.0]))
        mask = region.contains(ra_rad, dec_rad)

        assert mask[0] is np.True_  # Dec=-80 is within [-95, -75] clamped to [-90, -75]
        assert mask[1] is np.False_  # Dec=-60 is outside


class TestUnionEdgeCases:
    def test_union_healpix_mask(self):
        """Union healpix mask equals the OR of individual sub-region masks."""
        c1 = SkyRegion.sky_circle(ra_deg=0.0, dec_deg=0.0, radius_deg=10.0)
        c2 = SkyRegion.sky_circle(ra_deg=180.0, dec_deg=0.0, radius_deg=10.0)
        union = SkyRegion.union([c1, c2])

        nside = 32
        mask_union = union.healpix_mask(nside)
        mask_c1 = c1.healpix_mask(nside)
        mask_c2 = c2.healpix_mask(nside)

        expected = mask_c1 | mask_c2
        np.testing.assert_array_equal(mask_union, expected)

    def test_empty_union_raises(self):
        """SkyRegion.union([]) raises ValueError."""
        with pytest.raises(ValueError, match="at least one region"):
            SkyRegion.union([])


# ---------------------------------------------------------------------------
# _iter_atomic coverage
# ---------------------------------------------------------------------------


class TestIterAtomic:
    def test_iter_atomic_cone(self):
        """SkyCircleRegion._iter_atomic() returns a list containing itself (line 130)."""
        cone = SkyRegion.sky_circle(ra_deg=45.0, dec_deg=10.0, radius_deg=3.0)
        result = cone._iter_atomic()
        assert result == [cone]
        assert result[0] is cone

    def test_union_iter_atomic(self):
        """UnionRegion._iter_atomic() returns all sub-regions (line 275)."""
        c1 = SkyRegion.sky_circle(ra_deg=0.0, dec_deg=0.0, radius_deg=5.0)
        c2 = SkyRegion.sky_circle(ra_deg=90.0, dec_deg=0.0, radius_deg=5.0)
        c3 = SkyRegion.sky_circle(ra_deg=180.0, dec_deg=0.0, radius_deg=5.0)
        union = SkyRegion.union([c1, c2, c3])

        atomic = union._iter_atomic()
        assert len(atomic) == 3
        assert c1 in atomic
        assert c2 in atomic
        assert c3 in atomic


# ---------------------------------------------------------------------------
# CoordinateRangeRegion edge cases: width clamping, height validation, RA negative wrap
# ---------------------------------------------------------------------------


class TestCoordinateRangeExtent:
    def test_zero_to_360_is_every_right_ascension(self):
        region = SkyRegion.coordinate_range(0.0, 360.0, -5.0, 5.0)
        assert region.ra_span_deg == 360.0
        ra = np.radians(np.array([0.0, 90.0, 359.999]))
        assert region.contains(ra, np.zeros(3)).all()

    def test_pole_to_pole_is_a_lune(self):
        region = SkyRegion.coordinate_range(175.0, 185.0, -90.0, 90.0)
        assert region.area_sr() == pytest.approx(np.radians(10.0) * 2.0, rel=1e-15)


class TestBoxRaNegativeWrap:
    def test_box_ra_negative_wrap(self):
        """Box near RA=5 with width=20 wraps into negative RA (line 199).

        ra_min = 5 - 10 = -5, ra_max = 5 + 10 = 15.
        The negative-wrap branch maps ra_min to 355. Points at RA=358
        (>355) or RA=10 (<15) should be inside; RA=20 should be outside.
        """
        region = SkyRegion.coordinate_range(355.0, 15.0, -5.0, 5.0)

        ra_rad = np.deg2rad(np.array([358.0, 10.0, 20.0]))
        dec_rad = np.deg2rad(np.array([0.0, 0.0, 0.0]))
        mask = region.contains(ra_rad, dec_rad)

        assert mask[0] is np.True_, "RA=358 should be inside (wrapped negative RA)"
        assert mask[1] is np.True_, "RA=10 should be inside"
        assert mask[2] is np.False_, "RA=20 should be outside"


# ---------------------------------------------------------------------------
# HEALPix cover (every pixel that intersects the region)
# ---------------------------------------------------------------------------


def _cover_samples(region, spacing_deg: float, rng) -> SkyCoord:
    """Dense samples of a sky circle, coordinate range, or union: its boundary
    plus its interior.

    A pixel meets the region only if it contains a boundary point or lies
    inside the region, so boundary samples far finer than a pixel plus a
    dense interior touch every intersecting pixel (up to slivers of boundary
    shorter than ``spacing_deg``). Generated with Astropy offsets and plain
    trigonometry, independently of the cover implementation.
    """
    import astropy.units as u

    ras: list[np.ndarray] = []
    decs: list[np.ndarray] = []
    for part in region._iter_atomic():
        if hasattr(part, "radius"):
            ra0, dec0 = part.center.ra.deg, part.center.dec.deg
            radius = part.radius.deg
            centre = SkyCoord(ra=ra0 * u.deg, dec=dec0 * u.deg)
            n_edge = max(int(np.ceil(2 * np.pi * radius / spacing_deg)), 16)
            pa = np.linspace(0.0, 360.0, n_edge, endpoint=False) * u.deg
            edge = centre.directional_offset_by(pa, radius * (1 - 1e-9) * u.deg)
            n_in = 20_000
            sep = radius * np.sqrt(rng.uniform(0.0, 1.0, n_in)) * (1 - 1e-9)
            inner = centre.directional_offset_by(
                rng.uniform(0.0, 360.0, n_in) * u.deg, sep * u.deg
            )
            for pts in (edge, inner, centre):
                ras.append(np.atleast_1d(pts.ra.deg))
                decs.append(np.atleast_1d(pts.dec.deg))
        else:
            span = (part.ra_max_deg - part.ra_min_deg) % 360.0 or 360.0
            eps = 1e-9
            d_lo = part.dec_min_deg + eps
            d_hi = part.dec_max_deg - eps
            r_lo, r_hi = part.ra_min_deg + eps, part.ra_min_deg + span - eps
            n_ra = int(np.ceil((r_hi - r_lo) / spacing_deg)) + 1
            n_dec = int(np.ceil((d_hi - d_lo) / spacing_deg)) + 1
            edge_ra = np.linspace(r_lo, r_hi, n_ra)
            edge_dec = np.linspace(d_lo, d_hi, n_dec)
            ras += [edge_ra, edge_ra, np.full(n_dec, r_lo), np.full(n_dec, r_hi)]
            decs += [np.full(n_ra, d_lo), np.full(n_ra, d_hi), edge_dec, edge_dec]
            n_in = 20_000
            sin_lo, sin_hi = np.sin(np.radians(d_lo)), np.sin(np.radians(d_hi))
            ras.append(rng.uniform(r_lo, r_hi, n_in))
            decs.append(np.degrees(np.arcsin(rng.uniform(sin_lo, sin_hi, n_in))))
    ra = np.mod(np.concatenate(ras), 360.0)
    dec = np.clip(np.concatenate(decs), -90.0, 90.0)
    return SkyCoord(ra=ra, dec=dec, unit="deg", frame="icrs")


def _sample_pixels(samples: SkyCoord, nside: int, frame: str, nest: bool) -> np.ndarray:
    if frame == "galactic":
        gal = samples.galactic
        lon, lat = gal.l.rad, gal.b.rad
    else:
        lon, lat = samples.ra.rad, samples.dec.rad
    return np.unique(hp.ang2pix(nside, np.pi / 2 - lat, lon, nest=nest))


_COVER_REGIONS = [
    pytest.param(SkyRegion.sky_circle(150.0, -25.0, 0.3), 64, id="cone_subpixel"),
    pytest.param(SkyRegion.sky_circle(150.0, -25.0, 2.0), 64, id="cone_2deg"),
    pytest.param(SkyRegion.sky_circle(45.0, 89.6, 1.0), 64, id="cone_over_pole"),
    pytest.param(SkyRegion.coordinate_range(9.0, 11.0, 29.0, 31.0), 64, id="box_2x2"),
    pytest.param(
        SkyRegion.coordinate_range(358.2, 2.2, -6.0, -4.0), 32, id="box_ra_wrap_0"
    ),
    pytest.param(
        SkyRegion.coordinate_range(358.0, 1.0, 61.25, 62.75),
        64,
        id="box_ra_wrap_high_dec",
    ),
    pytest.param(
        SkyRegion.coordinate_range(25.0, 35.0, 86.5, 89.5), 64, id="box_near_pole"
    ),
    pytest.param(
        SkyRegion.coordinate_range(199.95, 200.05, 9.95, 10.05), 32, id="box_subpixel"
    ),
    pytest.param(
        SkyRegion.union(
            [
                SkyRegion.sky_circle(40.0, 10.0, 1.5),
                SkyRegion.coordinate_range(53.5, 56.5, -21.0, -19.0),
            ]
        ),
        64,
        id="union_cone_box",
    ),
]


class TestHealpixCover:
    @pytest.mark.parametrize("nest", [False, True], ids=["ring", "nest"])
    @pytest.mark.parametrize("frame", ["icrs", "galactic"])
    @pytest.mark.parametrize(("region", "nside"), _COVER_REGIONS)
    def test_cover_contains_every_pixel_the_region_touches(
        self, region, nside, frame, nest
    ):
        cover = region.healpix_cover(nside, coordinate_frame=frame, nest=nest)
        assert cover.dtype == bool
        assert cover.shape == (hp.nside2npix(nside),)

        samples = _cover_samples(region, spacing_deg=2e-3, rng=np.random.default_rng(1))
        assert np.all(region.contains(samples.ra.rad, samples.dec.rad))
        touched = _sample_pixels(samples, nside, frame, nest)
        missing = touched[~cover[touched]]
        assert missing.size == 0, f"cover misses touched pixels {missing}"

        # The centre-inside mask is always a subset of the cover.
        mask = region.healpix_mask(nside, coordinate_frame=frame, nest=nest)
        assert not np.any(mask & ~cover)

    @pytest.mark.parametrize(
        "radius_deg", [0.3, 2.0, 15.0], ids=["subpixel", "small", "large"]
    )
    def test_cone_cover_is_tight(self, radius_deg):
        """No cone-cover pixel centre is farther than max_pixrad from the cone."""
        nside = 64
        region = SkyRegion.sky_circle(150.0, -25.0, radius_deg)
        cover = region.healpix_cover(nside)
        theta, phi = hp.pix2ang(nside, np.flatnonzero(cover))
        centres = SkyCoord(ra=phi, dec=np.pi / 2 - theta, unit="rad")
        sep = centres.separation(region.center).rad
        assert sep.max() <= region.radius.rad + hp.max_pixrad(nside) * (1 + 1e-5)

    def test_box_cover_is_near_the_box(self):
        """Box-cover pixel centres stay within a few pixel radii of the box."""
        nside = 64
        region = SkyRegion.coordinate_range(8.0, 12.0, 28.5, 31.5)
        cover = region.healpix_cover(nside)
        theta, phi = hp.pix2ang(nside, np.flatnonzero(cover))
        samples = _cover_samples(region, 2e-2, np.random.default_rng(2))
        from scipy.spatial import cKDTree

        tree = cKDTree(
            np.column_stack(hp.ang2vec(np.pi / 2 - samples.dec.rad, samples.ra.rad).T)
        )
        dist, _ = tree.query(hp.ang2vec(theta, phi))
        assert np.max(dist) <= 3.0 * hp.max_pixrad(nside)

    def test_healpix_mask_semantics_unchanged(self):
        """``healpix_mask`` stays the centre-inside selection."""
        nside = 64
        cone = SkyRegion.sky_circle(150.0, -25.0, 2.0)
        vec = hp.ang2vec(np.radians(90.0 + 25.0), np.radians(150.0))
        expected = np.zeros(hp.nside2npix(nside), dtype=bool)
        expected[hp.query_disc(nside, vec, np.radians(2.0))] = True
        np.testing.assert_array_equal(cone.healpix_mask(nside), expected)

        box = SkyRegion.coordinate_range(358.0, 1.0, 61.25, 62.75)
        theta, phi = hp.pix2ang(nside, np.arange(hp.nside2npix(nside)))
        np.testing.assert_array_equal(
            box.healpix_mask(nside), box.contains(phi, np.pi / 2 - theta)
        )
        # The sub-pixel cone has no pixel centre inside, but a nonempty cover.
        small = SkyRegion.sky_circle(150.0, -25.0, 0.3)
        assert not small.healpix_mask(nside).any()
        assert small.healpix_cover(nside).any()
