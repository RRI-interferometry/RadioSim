"""The curated survey footprints of ``catalog_footprints_v2``.

Oracles are independent of ``scripts/generate_catalog_footprints.py``: the
regions the survey papers state, evaluated with astropy's Galactic frame;
catalogued source positions read from VizieR (vizier.cfa.harvard.edu,
2026-12-11), chosen as the sources nearest each stated boundary; and the
published survey areas.
"""

from __future__ import annotations

import hashlib
from types import SimpleNamespace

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
    RACS_CATALOGS,
    VIZIER_POINT_CATALOGS,
    load_catalog_footprint_asset,
)
from radiosim.core.sky.registry.footprint_assets import (
    _FOOTPRINT_RESOURCE_PATH,
    FootprintAssetIntegrityError,
    footprint_hpx_sha256,
)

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

    @pytest.mark.parametrize(
        "entry",
        [
            *(
                VIZIER_POINT_CATALOGS[key]
                for key in ("lotss_dr1", "nvss", "sumss", "tgss", "vlass", "wenss")
            ),
            *RACS_CATALOGS.values(),
        ],
        ids=lambda entry: entry.footprint_asset,
    )
    def test_earlier_assets_are_hashed_in_the_registry_alone(self, entry):
        payload = _asset_payload(entry.footprint_asset)
        assert "hpx_inds_sha256" not in payload
        digest = hashlib.sha256(payload["hpx_inds"].astype("<i8").tobytes())
        assert entry.footprint_hpx_sha256 == digest.hexdigest()

    @pytest.mark.parametrize("band", sorted(RACS_CATALOGS))
    def test_a_racs_load_checks_its_hash(self, band):
        entry = RACS_CATALOGS[band]
        tampered = entry.model_copy(update={"footprint_hpx_sha256": "0" * 64})
        with pytest.raises(FootprintAssetIntegrityError, match="registry"):
            _build_point_catalog_provenance(
                info=tampered,
                flux_limit_jy=1.0,
                flux_jy=np.array([2.0]),
                catalog_key=f"racs_{band}",
            )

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
    """Row selections that cover different sky each name their own footprint."""

    @staticmethod
    def _entry(spw2_asset, spw9_asset, catalog_asset, *, validate):
        entry = VIZIER_POINT_CATALOGS["mals_dr1"]
        selections = {}
        for name, asset in (("spw2", spw2_asset), ("spw9", spw9_asset)):
            selections[name] = entry.row_selections[name].model_copy(
                update={
                    "footprint_asset": asset,
                    "footprint_hpx_sha256": (
                        None
                        if asset is None
                        else footprint_hpx_sha256(
                            load_catalog_footprint_asset(asset).hpx_inds
                        )
                    ),
                }
            )
        update = {"row_selections": selections, "footprint_asset": catalog_asset}
        if not validate:
            return entry.model_copy(update=update)
        payload = {**entry.model_dump(), **update}
        payload["row_selections"] = {
            name: selection.model_dump() for name, selection in selections.items()
        }
        return type(entry).model_validate(payload)

    def _footprint(self, entry, selection):
        provenance = _build_point_catalog_provenance(
            info=entry,
            flux_limit_jy=1.0,
            flux_jy=None,
            catalog_key="mals_dr1",
            row_selection=selection,
        )
        return provenance.coverage_footprint

    def test_each_selection_gets_its_own(self):
        entry = self._entry("wenss.npz", "sumss.npz", None, validate=True)
        assert entry.resolve_footprint_asset("spw2") == "wenss.npz"
        assert entry.resolve_footprint_asset("spw9") == "sumss.npz"
        assert self._footprint(entry, "spw2") == load_catalog_footprint_asset(
            "wenss.npz"
        )
        assert self._footprint(entry, "spw9") == load_catalog_footprint_asset(
            "sumss.npz"
        )

    def test_selections_without_their_own_use_the_catalogs(self):
        entry = self._entry(None, None, "sumss.npz", validate=True)
        for selection in ("spw2", "spw9"):
            assert entry.resolve_footprint_asset(selection) == "sumss.npz"
            assert self._footprint(entry, selection) == load_catalog_footprint_asset(
                "sumss.npz"
            )

    def test_no_asset_anywhere_gives_no_footprint(self):
        entry = self._entry(None, None, None, validate=True)
        assert self._footprint(entry, "spw9") is None

    def test_one_selection_alone_is_refused(self):
        with pytest.raises(ValueError, match="every selection must"):
            self._entry("wenss.npz", None, None, validate=True)

    def test_selection_and_catalog_footprints_together_are_refused(self):
        with pytest.raises(ValueError, match="not both"):
            self._entry("wenss.npz", "sumss.npz", "nvss.npz", validate=True)

    def test_an_asset_without_its_pixel_hash_is_refused(self):
        entry = VIZIER_POINT_CATALOGS["mals_dr1"]
        payload = entry.model_dump()
        payload["row_selections"]["spw9"]["footprint_hpx_sha256"] = None
        with pytest.raises(ValueError, match="without the other"):
            type(entry).model_validate(payload)

    def test_selection_is_still_required(self):
        entry = self._entry(None, None, None, validate=True)
        with pytest.raises(ValueError, match="row_selection is required"):
            entry.resolve_footprint_asset(None)


#: (catalog, row selection, asset). Neither MALS release has a catalog-level
#: footprint: the selections of each cover different sky (DR1's two spectral
#: windows; DR2's 1.1 deg selection), so every selection names its own.
MALS_SELECTIONS = (
    ("mals_dr1", "spw2", "mals_dr1_spw2.npz"),
    ("mals_dr1", "spw9", "mals_dr1_spw9.npz"),
    ("mals_dr2", "real", "mals_dr2.npz"),
    ("mals_dr2", "all", "mals_dr2.npz"),
    ("mals_dr2", "real_within_1.1deg", "mals_dr2_within_1p1deg.npz"),
)

#: Asset -> (published area in deg2 counting each of the 391 images whole,
#: smallest and largest angular distance (deg) of an image edge from its
#: pointing centre).
MALS_GEOMETRY = {
    # Deka et al. 2024, Sect. 2; registry SIN ellipses (east x north, arcsec).
    "mals_dr1_spw2.npz": (2289.0, 4920.0 / 3600.0, 5146.0 / 3600.0),
    "mals_dr1_spw9.npz": (1132.0, 3465.0 / 3600.0, 3618.0 / 3600.0),
    # Wagenveld et al. 2024: 6000 x 6000 pixels of 2 arcsec; Sect. 4.1: 1.1 deg.
    "mals_dr2.npz": (4344.0, 6000.0 / 3600.0, np.sqrt(2.0) * 6000.0 / 3600.0),
    "mals_dr2_within_1p1deg.npz": (
        391 * 2.0 * np.pi * (1.0 - np.cos(np.radians(1.1))) * (180.0 / np.pi) ** 2,
        1.1,
        1.1,
    ),
}

#: Catalogued MALS rows (VizieR _RAJ2000/_DEJ2000) in pixels the image shape
#: only partly covers: a footprint that tests sub-pixel centres alone drops them.
MALS_EDGE_ROWS = {
    "mals_dr1_spw2.npz": [
        (351.9008, 14.1663),
        (243.4587, 15.2599),
        (106.3376, -37.3573),
        (165.8532, -12.4084),
    ],
    "mals_dr1_spw9.npz": [
        (182.6111, 12.5049),
        (160.6841, 5.6928),
        (121.6112, 5.1055),
        (39.5331, 9.1509),
    ],
    "mals_dr2.npz": [
        (222.5341, -24.2831),
        (260.7683, -61.1799),
        (121.1107, -25.7741),
        (90.8593, -22.4948),
    ],
    "mals_dr2_within_1p1deg.npz": [
        (16.6133, 4.5525),
        (156.2039, -2.0046),
        (356.5654, -3.8082),
        (60.4733, -15.4116),
    ],
}


def _pointing_centres(key: str) -> np.ndarray:
    from radiosim.core.sky.registry.catalogs import j2000_name_position_deg

    entry = VIZIER_POINT_CATALOGS[key]
    repeats = (
        entry.repeat_detections
        or next(iter(entry.row_selections.values())).repeat_detections
    )
    assert repeats is not None
    return np.array([j2000_name_position_deg(n) for n in repeats.image_centres])


class TestMals:
    @pytest.mark.parametrize(("key", "selection", "asset"), MALS_SELECTIONS)
    def test_selection_resolves_to_its_asset(self, key, selection, asset):
        entry = VIZIER_POINT_CATALOGS[key]
        assert entry.resolve_footprint_asset(selection) == asset
        pinned = entry.row_selections[selection].footprint_hpx_sha256
        payload = _asset_payload(asset)
        digest = hashlib.sha256(
            np.asarray(payload["hpx_inds"], dtype="<i8").tobytes()
        ).hexdigest()
        assert pinned == digest == str(payload["hpx_inds_sha256"])
        provenance = _build_point_catalog_provenance(
            info=entry,
            flux_limit_jy=1.0,
            flux_jy=None,
            catalog_key=key,
            row_selection=selection,
        )
        assert provenance.coverage_footprint == load_catalog_footprint_asset(asset)

    @pytest.mark.parametrize("key", ["mals_dr1", "mals_dr2"])
    def test_no_catalog_level_footprint(self, key):
        entry = VIZIER_POINT_CATALOGS[key]
        assert entry.footprint_asset is None
        assert entry.footprint_hpx_sha256 is None
        assert all(
            selection.footprint_asset is not None
            for selection in entry.row_selections.values()
        )

    @pytest.mark.parametrize("asset", sorted(MALS_GEOMETRY))
    def test_asset_records_its_source(self, asset):
        payload = _asset_payload(asset)
        assert str(payload["source_kind"]) == "image_union"
        assert int(payload["source_order"]) == 11
        assert int(payload["footprint_order"]) == 8
        assert str(payload["retrieval_date"]) == "2026-12-11"
        assert str(payload["generator_version"]) == "catalog_footprints_v2"
        assert float(payload["published_area_deg2"]) == pytest.approx(
            MALS_GEOMETRY[asset][0], abs=1e-3
        )

    @pytest.mark.parametrize("asset", sorted(MALS_GEOMETRY))
    def test_edge_rows_lie_inside(self, asset):
        mask = load_catalog_footprint_asset(asset).to_mask()
        ra, dec = np.array(MALS_EDGE_ROWS[asset]).T
        assert mask[hp.ang2pix(NSIDE, ra, dec, lonlat=True)].all()

    @pytest.mark.parametrize("asset", sorted(MALS_GEOMETRY))
    def test_images_about_the_pointings(self, asset):
        """Kept: every pixel wholly within the inscribed circle of an image.
        Not kept: every pixel wholly beyond the circumscribed circle of all."""
        key = "mals_dr1" if asset.startswith("mals_dr1") else "mals_dr2"
        _, inner, outer = MALS_GEOMETRY[asset]
        mask = load_catalog_footprint_asset(asset).to_mask()
        near = np.zeros_like(mask)
        reachable = np.zeros_like(mask)
        for ra0, dec0 in _pointing_centres(key):
            vec = hp.ang2vec(ra0, dec0, lonlat=True)
            radius = np.radians(inner) - hp.max_pixrad(NSIDE)
            near[hp.query_disc(NSIDE, vec, radius)] = True
            reachable[
                hp.query_disc(
                    NSIDE, vec, np.radians(outer) + 1.01 * hp.max_pixrad(NSIDE)
                )
            ] = True
        assert mask[near].all()
        assert not mask[~reachable].any()

    @pytest.mark.parametrize("asset", sorted(MALS_GEOMETRY))
    def test_area(self, asset):
        payload = _asset_payload(asset)
        exact = float(payload["exact_area_deg2"])
        published = MALS_GEOMETRY[asset][0]
        mask = load_catalog_footprint_asset(asset).to_mask()
        neighbours = hp.get_all_neighbours(NSIDE, np.flatnonzero(mask))
        edge = np.any(~mask[np.where(neighbours < 0, 0, neighbours)], axis=0)
        assert (
            exact
            <= mask.sum() * PIXEL_AREA_DEG2
            <= exact + edge.sum() * PIXEL_AREA_DEG2
        )
        # The published areas count every image whole, overlaps included; the
        # union is smaller, except that the DR1 SPW9 ellipse the rows fill is
        # 1.4% larger than the paper's rounded 1.92-deg circle.
        assert 0.90 * published <= exact <= 1.015 * published

    def test_dr2_inner_selection_lies_within_the_images(self):
        images = load_catalog_footprint_asset("mals_dr2.npz").to_mask()
        inner = load_catalog_footprint_asset("mals_dr2_within_1p1deg.npz").to_mask()
        assert images[inner].all()


def _registry_footprints() -> list[tuple[str, str | None, str, str]]:
    """(catalog key, row selection, asset, pixel hash) for every footprint
    the VizieR registry records a hash for."""
    found = []
    for key, entry in VIZIER_POINT_CATALOGS.items():
        if entry.footprint_hpx_sha256 is not None:
            assert entry.footprint_asset is not None
            # Every selection of WENSS and VLASS shares the catalogue's own.
            found.extend(
                (key, name, entry.footprint_asset, entry.footprint_hpx_sha256)
                for name in (entry.row_selections or (None,))
            )
        for name, selection in entry.row_selections.items():
            if selection.footprint_hpx_sha256 is not None:
                assert selection.footprint_asset is not None
                found.append(
                    (
                        key,
                        name,
                        selection.footprint_asset,
                        selection.footprint_hpx_sha256,
                    )
                )
    return found


class TestLoadIntegrity:
    """A load checks the pixels against the hashes the asset and registry
    record, and refuses a mismatch naming the asset."""

    @pytest.fixture
    def asset_dir(self, tmp_path, monkeypatch):
        """Point the loader's package root at ``tmp_path``."""
        from radiosim.core.sky.registry import footprint_assets

        folder = tmp_path.joinpath(*_FOOTPRINT_RESOURCE_PATH)
        folder.mkdir(parents=True)
        # Replace the module's ``resources`` binding only, not the shared
        # ``importlib.resources`` module the other helpers read through.
        monkeypatch.setattr(
            footprint_assets,
            "resources",
            SimpleNamespace(files=lambda _package: tmp_path),
        )
        load_catalog_footprint_asset.cache_clear()
        yield folder
        load_catalog_footprint_asset.cache_clear()

    def test_every_recorded_hash_matches_its_asset_at_load(self):
        cases = _registry_footprints()
        # Twelve entry-level assets, two of them for the three WENSS and four
        # VLASS selections, and the five MALS selections.
        assert len(cases) == 10 + 3 + 4 + 5
        for key, selection, asset, sha in cases:
            entry = VIZIER_POINT_CATALOGS[key]
            assert entry.resolve_footprint_asset(selection) == asset
            assert entry.resolve_footprint_hpx_sha256(selection) == sha
            footprint = load_catalog_footprint_asset(asset, expected_hpx_sha256=sha)
            assert footprint_hpx_sha256(footprint.hpx_inds) == sha

    def test_registry_mismatch_names_the_asset(self):
        with pytest.raises(FootprintAssetIntegrityError) as info:
            load_catalog_footprint_asset("gleam_egc.npz", expected_hpx_sha256="0" * 64)
        assert info.value.asset_name == "gleam_egc.npz"
        assert info.value.recorded_by == "registry"
        assert "'gleam_egc.npz'" in str(info.value)

    def test_tampered_asset_disagrees_with_its_own_hash(self, asset_dir):
        original = _asset_payload("vlssr.npz")
        payload = dict(original)
        payload["hpx_inds"] = payload["hpx_inds"][:-1]
        np.savez(asset_dir / "tampered.npz", **payload)
        with pytest.raises(FootprintAssetIntegrityError) as info:
            load_catalog_footprint_asset("tampered.npz")
        assert info.value.asset_name == "tampered.npz"
        assert info.value.recorded_by == "asset"
        assert info.value.expected == str(original["hpx_inds_sha256"])

    def test_asset_without_a_hash_is_checked_against_the_registry(self, asset_dir):
        np.savez(
            asset_dir / "bare.npz",
            nside=np.int64(NSIDE),
            coordinate_frame=np.array("icrs"),
            hpx_inds=np.arange(10, dtype=np.int64),
        )
        good = footprint_hpx_sha256(np.arange(10, dtype=np.int64))
        assert load_catalog_footprint_asset("bare.npz").hpx_inds.size == 10
        assert (
            load_catalog_footprint_asset(
                "bare.npz", expected_hpx_sha256=good
            ).hpx_inds.size
            == 10
        )
        with pytest.raises(FootprintAssetIntegrityError, match="'bare.npz'"):
            load_catalog_footprint_asset("bare.npz", expected_hpx_sha256="f" * 64)

    def test_catalog_load_passes_the_registry_hash(self):
        entry = VIZIER_POINT_CATALOGS["gleam_egc"].model_copy(
            update={"footprint_hpx_sha256": "0" * 64}
        )
        with pytest.raises(FootprintAssetIntegrityError, match="registry"):
            _build_point_catalog_provenance(
                info=entry,
                flux_limit_jy=1.0,
                flux_jy=np.array([2.0, 5.0]),
                catalog_key="gleam_egc",
            )

    def test_selection_load_passes_the_selection_hash(self):
        entry = VIZIER_POINT_CATALOGS["mals_dr1"]
        spw9 = entry.row_selections["spw9"].model_copy(
            update={"footprint_hpx_sha256": "0" * 64}
        )
        tampered = entry.model_copy(
            update={"row_selections": {**entry.row_selections, "spw9": spw9}}
        )
        with pytest.raises(FootprintAssetIntegrityError, match="mals_dr1_spw9"):
            _build_point_catalog_provenance(
                info=tampered,
                flux_limit_jy=1.0,
                flux_jy=np.array([2.0, 5.0]),
                catalog_key="mals_dr1",
                row_selection="spw9",
            )
