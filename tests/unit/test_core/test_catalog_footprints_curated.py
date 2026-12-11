"""The curated survey footprints of ``catalog_footprints_v2``.

Oracles are independent of ``scripts/generate_catalog_footprints.py``: the
regions the survey papers state, evaluated with astropy's Galactic frame;
catalogued source positions read from VizieR (vizier.cfa.harvard.edu,
2026-12-11), chosen as the sources nearest each stated boundary; and the
published survey areas.
"""

from __future__ import annotations

import hashlib

import healpy as hp
import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import SkyCoord

from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky.combine.merge import merge_provenance
from radiosim.core.sky.containers import SkyCoverage
from radiosim.core.sky.loaders.vizier.provenance import (
    _build_point_catalog_provenance,
)
from radiosim.core.sky.operations.factories import create_from_arrays
from radiosim.core.sky.registry.catalogs import (
    VIZIER_POINT_CATALOGS,
    load_catalog_footprint_asset,
)
from radiosim.core.sky.registry.footprint_assets import _FOOTPRINT_RESOURCE_PATH

NSIDE = 256
PIXEL_AREA_DEG2 = hp.nside2pixarea(NSIDE, degrees=True)
#: Largest distance (deg) from a NSIDE 256 pixel centre to its edge.
PIXEL_REACH_DEG = float(np.degrees(hp.max_pixrad(NSIDE)))

#: Key -> (published area in deg2, where it is stated).
PUBLISHED_AREA_DEG2 = {
    "vlssr": 9.38 * (180.0 / np.pi) ** 2,  # Lane et al. 2014, Table 6
    "lotss_dr2": 5634.0,  # Shimwell et al. 2022, Sect. 1
    "gleam_egc": 24831.0,  # Hurley-Walker et al. 2017, Table 3
    "gleam_gal": 2670.0,  # Hurley-Walker et al. 2019, Sect. 3.5
    "gleam_x_dr1": 1447.0,  # Hurley-Walker et al. 2022, abstract
    "gleam_x_dr2": 12892.0,  # Ross et al. 2024, abstract
}
CURATED = tuple(PUBLISHED_AREA_DEG2)

#: Catalogued positions (RA, Dec in deg, VizieR _RAJ2000/_DEJ2000) nearest
#: each stated boundary; a footprint that drops a pixel the region only
#: partly covers loses them.
EDGE_SOURCES = {
    "gleam_egc": [
        (282.6755, 22.0339),  # b = +10.004 deg
        (127.482, -21.9321),  # |b| - 10 = 0.0003 deg
        (134.5788, -30.3263),
        (47.7472, 29.999),  # Dec 0.001 deg below +30
    ],
    "gleam_gal": [
        (272.9821, -39.6779),  # |b| 0.001 deg inside 10
        (288.979, 13.9014),  # |b| 0.0001 deg above 1 (inner Galaxy)
        (307.1415, 25.7274),  # l 0.002 deg below 67
        (115.9549, -23.8989),  # l 0.002 deg below 240
    ],
    "gleam_x_dr1": [
        (139.1422, -32.6997),
        (156.2845, -20.7003),
        (60.0002, -28.7646),
        (194.9953, -22.1911),
    ],
    "gleam_x_dr2": [
        (339.1212, 29.9999),
        (99.9998, 4.5736),
        (310.0001, -71.594),
        (99.582, -67.5378),
    ],
    "lotss_dr2": [
        (177.6344, 69.0538),
        (268.0545, 46.7834),
        (264.9436, 46.775),
        (358.6071, 41.8237),
    ],
    "vlssr": [
        (30.1369, -35.3194),  # the three southernmost VLSSr sources
        (120.0608, -35.2272),
        (88.5522, -35.2175),
    ],
}


def _asset_payload(name: str) -> dict[str, np.ndarray]:
    import importlib.resources as resources

    resource = resources.files("radiosim")
    for part in _FOOTPRINT_RESOURCE_PATH:
        resource = resource.joinpath(part)
    with resource.joinpath(name).open("rb") as handle:
        with np.load(handle, allow_pickle=False) as payload:
            return {key: payload[key] for key in payload.files}


def _mask(key: str) -> np.ndarray:
    entry = VIZIER_POINT_CATALOGS[key]
    assert entry.footprint_asset is not None
    return load_catalog_footprint_asset(entry.footprint_asset).to_mask()


def _pixel_centres() -> tuple[np.ndarray, np.ndarray]:
    ra, dec = hp.pix2ang(NSIDE, np.arange(hp.nside2npix(NSIDE)), lonlat=True)
    return ra, dec


def _galactic(ra: np.ndarray, dec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    coords = SkyCoord(ra=ra * u.deg, dec=dec * u.deg, frame="icrs").galactic
    return coords.l.deg, coords.b.deg


class TestRegistryWiring:
    @pytest.mark.parametrize("key", CURATED)
    def test_entry_names_its_asset_and_pixel_hash(self, key):
        entry = VIZIER_POINT_CATALOGS[key]
        assert entry.footprint_asset == f"{key}.npz"
        payload = _asset_payload(entry.footprint_asset)
        digest = hashlib.sha256(
            np.asarray(payload["hpx_inds"], dtype="<i8").tobytes()
        ).hexdigest()
        assert entry.footprint_hpx_sha256 == digest
        assert str(payload["hpx_inds_sha256"]) == digest

    @pytest.mark.parametrize("key", CURATED)
    def test_asset_records_its_source(self, key):
        payload = _asset_payload(f"{key}.npz")
        assert int(payload["nside"]) == NSIDE
        assert str(payload["coordinate_frame"]) == "icrs"
        assert str(payload["ordering"]) == "ring"
        assert int(payload["footprint_order"]) == 8
        assert str(payload["retrieval_date"]) == "2026-12-11"
        assert str(payload["generator_version"]) == "catalog_footprints_v2"
        assert str(payload["source_url"]).startswith("https://")
        assert str(payload["citation"])
        kind = str(payload["source_kind"])
        if kind == "moc":
            assert len(str(payload["source_sha256"])) == 64
            assert int(payload["source_order"]) in (10, 14)
        else:
            assert kind == "paper_region"
            assert int(payload["source_order"]) == 11
        assert float(payload["published_area_deg2"]) == pytest.approx(
            PUBLISHED_AREA_DEG2[key], abs=1e-3
        )

    def test_earlier_assets_carry_no_pixel_hash(self):
        for key in ("nvss", "sumss", "tgss", "wenss", "vlass", "lotss_dr1"):
            assert VIZIER_POINT_CATALOGS[key].footprint_hpx_sha256 is None

    @pytest.mark.parametrize("key", CURATED)
    def test_loader_attaches_the_footprint(self, key):
        provenance = _build_point_catalog_provenance(
            info=VIZIER_POINT_CATALOGS[key],
            flux_limit_jy=1.0,
            flux_jy=None,
            catalog_key=key,
        )
        assert provenance.sky_coverage == SkyCoverage.PARTIAL_SKY
        assert provenance.coverage_footprint is not None
        assert provenance.coverage_fraction == pytest.approx(
            _mask(key).mean(), rel=0, abs=0
        )


class TestAgainstSources:
    @pytest.mark.parametrize("key", CURATED)
    def test_edge_sources_lie_inside(self, key):
        mask = _mask(key)
        ra, dec = np.array(EDGE_SOURCES[key]).T
        assert mask[hp.ang2pix(NSIDE, ra, dec, lonlat=True)].all()


class TestAreas:
    @pytest.mark.parametrize("key", CURATED)
    def test_exact_area_matches_published(self, key):
        exact = float(_asset_payload(f"{key}.npz")["exact_area_deg2"])
        # GLEAM EGC: the paper's Table 3 subtracts 4,776 deg2 for |b| < 10
        # deg within Dec < +30 deg, where the band holds 4,954 deg2; the
        # stated region is 0.7% below the stated total. GLEAM Gal: 2.0%.
        tolerance = {"gleam_egc": 0.008, "gleam_gal": 0.021}.get(key, 0.002)
        assert exact == pytest.approx(PUBLISHED_AREA_DEG2[key], rel=tolerance)

    @pytest.mark.parametrize("key", CURATED)
    def test_pixel_area_exceeds_exact_only_by_edge_pixels(self, key):
        mask = _mask(key)
        exact = float(_asset_payload(f"{key}.npz")["exact_area_deg2"])
        neighbours = hp.get_all_neighbours(NSIDE, np.flatnonzero(mask))
        edge = np.any(~mask[np.where(neighbours < 0, 0, neighbours)], axis=0)
        pixel_area = mask.sum() * PIXEL_AREA_DEG2
        assert exact <= pixel_area <= exact + edge.sum() * PIXEL_AREA_DEG2


def _meridian_distance_deg(lon: np.ndarray, lat: np.ndarray, lon0: float) -> np.ndarray:
    """Angular distance from (lon, lat) to the great circle through the poles
    at longitude ``lon0`` (a lower bound on the distance to its semicircle)."""
    dlon = np.radians((lon - lon0 + 180.0) % 360.0 - 180.0)
    return np.degrees(np.arcsin(np.abs(np.sin(dlon)) * np.cos(np.radians(lat))))


def _range_margin(lon: np.ndarray, lat: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Signed margin of a longitude range [lo, hi] (wrapping): positive inside."""
    inside = (lon - lo) % 360.0 <= (hi - lo) % 360.0
    distance = np.minimum(
        _meridian_distance_deg(lon, lat, lo), _meridian_distance_deg(lon, lat, hi)
    )
    return np.where(inside, distance, -distance)


def _box_margin(constraints: list[np.ndarray]) -> np.ndarray:
    """Signed margin of a box: positive inside.

    Inside, the box edge is at least ``min(s)`` away; outside, the box is at
    least ``max(-s)`` away, which is ``-min(s)`` again.
    """
    return np.minimum.reduce(constraints)


def _region_margins(key: str, ra: np.ndarray, dec: np.ndarray) -> np.ndarray:
    """Signed lower bound (deg) on the distance into the stated region.

    Positive: at least that far inside; negative: at least that far outside.
    """
    lon, lat = _galactic(ra, dec)
    if key == "gleam_x_dr1":
        return _box_margin(
            [_range_margin(ra, dec, 60.0, 195.0), dec + 32.7, -20.7 - dec]
        )
    if key == "gleam_x_dr2":
        return _box_margin([_range_margin(ra, dec, 310.0, 100.0), 30.0 - dec])
    if key == "gleam_gal":
        abs_lat = np.abs(lat)
        inner = _box_margin(
            [_range_margin(lon, lat, 345.0, 67.0), abs_lat - 1.0, 10.0 - abs_lat]
        )
        outer = _box_margin([_range_margin(lon, lat, 180.0, 240.0), 10.0 - abs_lat])
        return np.minimum(np.maximum(inner, outer), 30.0 - dec)
    if key == "gleam_egc":
        margin = np.minimum(30.0 - dec, np.abs(lat) - 10.0)
        for ra0, dec0, radius in (
            (201.3667, -43.0192, 9.0),  # Cen A, 13h25m28s -43d01m09s
            (80.8958, -69.7561, 5.5),  # LMC, 05h23m35s -69d45m22s
            (13.1583, -72.8003, 2.5),  # SMC, 00h52m38s -72d48m01s
        ):
            separation = SkyCoord(ra * u.deg, dec * u.deg).separation(
                SkyCoord(ra0 * u.deg, dec0 * u.deg)
            )
            margin = np.minimum(margin, separation.deg - radius)
        # Excluded boxes: 22h < RA < 0h and 13h07m < RA < 13h53m (20 < Dec < 30).
        for ra_lo, ra_hi, dec_lo in ((330.0, 0.0, 0.0), (196.75, 208.25, 20.0)):
            box = _box_margin(
                [_range_margin(ra, dec, ra_lo, ra_hi), dec - dec_lo, 30.0 - dec]
            )
            margin = np.minimum(margin, -box)
        return margin
    raise KeyError(key)


class TestAgainstStatedRegion:
    """Pixels well inside the stated region are kept; pixels well outside not.

    A pixel whose centre lies more than ``PIXEL_REACH_DEG`` inside lies
    wholly inside, so it must be kept. A pixel whose centre lies more than
    ``PIXEL_REACH_DEG`` plus 0.05 deg outside cannot touch the region (the
    0.05 deg covers the boxes' boundary approximations above), so it must not.
    """

    @pytest.mark.parametrize(
        "key", ["gleam_egc", "gleam_gal", "gleam_x_dr1", "gleam_x_dr2"]
    )
    def test_region(self, key):
        mask = _mask(key)
        ra, dec = _pixel_centres()
        margin = _region_margins(key, ra, dec)
        deep_inside = margin > PIXEL_REACH_DEG
        far_outside = margin < -(PIXEL_REACH_DEG + 0.05)
        assert mask[deep_inside].all()
        assert not mask[far_outside].any()

    def test_vlssr_follows_the_papers_coverage(self):
        # Lane et al. 2014, Sect. 6: complete above Dec -10 deg everywhere,
        # above -20 deg for 15h-18h, above -30 deg outside 15h-21h, and
        # nothing below the scalloped edge at about -36 deg. The released
        # images end on scalloped pointing edges, so the -20 deg limit holds
        # to -18 deg and the strip edges reach about 6 deg (at 15h and 21h)
        # and 3 deg (at 18h) into the neighbouring RA; no VLSSr source lies in
        # or next to a pixel the images leave out above those limits.
        mask = _mask("vlssr")
        ra, dec = _pixel_centres()
        reach = PIXEL_REACH_DEG
        assert mask[dec > -10.0 + reach].all()
        assert mask[(ra > 228.0) & (ra < 264.0) & (dec > -18.0 + reach)].all()
        assert mask[((ra < 219.0) | (ra > 322.0)) & (dec > -30.0 + reach)].all()
        assert not mask[dec < -36.0 - reach].any()

    def test_lotss_dr2_holds_the_dr1_field(self):
        # Shimwell et al. 2022: DR2's RA-13 region contains the DR1 HETDEX field.
        dr2 = _mask("lotss_dr2")
        dr1 = load_catalog_footprint_asset("lotss_dr1.npz")
        assert dr2[dr1.hpx_inds].all()


def _point_model(key: str):
    provenance = _build_point_catalog_provenance(
        info=VIZIER_POINT_CATALOGS[key],
        flux_limit_jy=1.0,
        flux_jy=None,
        catalog_key=key,
    )
    return create_from_arrays(
        ra_rad=np.array([0.1]),
        dec_rad=np.array([-0.5]),
        flux=np.array([1.0]),
        spectral_index=np.array([-0.7]),
        ref_freq=np.array([1.5e8]),
        model_name=key,
        precision=PrecisionConfig.double(),
        provenance=provenance,
    )


class TestCombination:
    def test_gleam_egc_and_galactic_plane_tile_the_sky(self):
        """EGC and the Galactic-plane catalogue meet at |b| = 10 deg.

        The combine step reports the union as partial coverage with its
        footprint (it was ``UNKNOWN`` while either lacked one); the two share
        only the pixels the |b| = 10 deg line crosses.
        """
        egc, gal = _mask("gleam_egc"), _mask("gleam_gal")
        merged = merge_provenance(
            [_point_model("gleam_egc"), _point_model("gleam_gal")]
        )
        assert merged.sky_coverage == SkyCoverage.PARTIAL_SKY
        assert merged.coverage_footprint is not None
        np.testing.assert_array_equal(merged.coverage_footprint.to_mask(), egc | gal)
        assert merged.coverage_fraction == pytest.approx((egc | gal).mean(), abs=0)

        shared = np.flatnonzero(egc & gal)
        ra, dec = hp.pix2ang(NSIDE, shared, lonlat=True)
        _, lat = _galactic(ra, dec)
        assert shared.size > 0
        assert np.all(np.abs(np.abs(lat) - 10.0) <= PIXEL_REACH_DEG)

    def test_gleam_x_dr2_overlaps_the_egc(self):
        egc, dr2 = _mask("gleam_egc"), _mask("gleam_x_dr2")
        merged = merge_provenance(
            [_point_model("gleam_egc"), _point_model("gleam_x_dr2")]
        )
        assert merged.sky_coverage == SkyCoverage.PARTIAL_SKY
        shared_area = (egc & dr2).sum() * PIXEL_AREA_DEG2
        # GLEAM-X DR2 lies inside GLEAM's Dec < +30 deg; what it does not
        # share with the EGC is the plane and the EGC's excluded patches.
        assert shared_area > 0.6 * (dr2.sum() * PIXEL_AREA_DEG2)

    def test_lotss_dr2_and_gleam_x_dr1_are_disjoint(self):
        merged = merge_provenance(
            [_point_model("lotss_dr2"), _point_model("gleam_x_dr1")]
        )
        lotss, gleam_x = _mask("lotss_dr2"), _mask("gleam_x_dr1")
        assert not (lotss & gleam_x).any()
        assert merged.coverage_footprint is not None
        assert merged.coverage_footprint.hpx_inds.size == lotss.sum() + gleam_x.sum()


class TestSelectionFootprint:
    """A row selection that names its own footprint replaces the catalog's."""

    @staticmethod
    def _entry_with_selection_assets(catalog_asset):
        entry = VIZIER_POINT_CATALOGS["mals_dr1"]
        selections = {
            "spw2": entry.row_selections["spw2"].model_copy(
                update={"footprint_asset": "wenss.npz"}
            ),
            "spw9": entry.row_selections["spw9"].model_copy(
                update={"footprint_asset": None}
            ),
        }
        return entry.model_copy(
            update={"row_selections": selections, "footprint_asset": catalog_asset}
        )

    def _footprint(self, entry, selection):
        provenance = _build_point_catalog_provenance(
            info=entry,
            flux_limit_jy=1.0,
            flux_jy=None,
            catalog_key="mals_dr1",
            row_selection=selection,
        )
        return provenance.coverage_footprint

    def test_selection_asset_is_used(self):
        entry = self._entry_with_selection_assets(catalog_asset="sumss.npz")
        assert entry.resolve_footprint_asset("spw2") == "wenss.npz"
        assert self._footprint(entry, "spw2") == load_catalog_footprint_asset(
            "wenss.npz"
        )

    def test_selection_without_asset_uses_the_catalogs(self):
        entry = self._entry_with_selection_assets(catalog_asset="sumss.npz")
        assert entry.resolve_footprint_asset("spw9") == "sumss.npz"
        assert self._footprint(entry, "spw9") == load_catalog_footprint_asset(
            "sumss.npz"
        )

    def test_no_asset_anywhere_gives_no_footprint(self):
        entry = self._entry_with_selection_assets(catalog_asset=None)
        assert self._footprint(entry, "spw9") is None

    def test_selection_is_still_required(self):
        entry = self._entry_with_selection_assets(catalog_asset=None)
        with pytest.raises(ValueError, match="row_selection is required"):
            entry.resolve_footprint_asset(None)
