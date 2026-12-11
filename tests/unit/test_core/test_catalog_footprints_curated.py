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

from radiosim.core.sky.containers import SkyCoverage
from radiosim.core.sky.loaders.vizier.provenance import (
    _build_point_catalog_provenance,
)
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
}
CURATED = tuple(PUBLISHED_AREA_DEG2)

#: Catalogued positions (RA, Dec in deg, VizieR _RAJ2000/_DEJ2000) nearest
#: each stated boundary; a footprint that drops a pixel the region only
#: partly covers loses them.
EDGE_SOURCES = {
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


class TestAgainstStatedRegion:
    """Pixels well inside the stated region are kept; pixels well outside not.

    A pixel whose centre lies more than ``PIXEL_REACH_DEG`` inside lies
    wholly inside, so it must be kept. A pixel whose centre lies more than
    ``PIXEL_REACH_DEG`` plus 0.05 deg outside cannot touch the region (the
    0.05 deg covers the boxes' boundary approximations above), so it must not.
    """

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
