"""MALS DR1 flagged and noisy pointings (row 79, owner D27).

The parent kept, of a source seen by several pointings, the detection nearest
its pointing centre, even when that pointing's image is many times noisier
than another's, and loaded the rows of the pointings Deka et al. 2024 flag
(Table 5: the star for unusually high SPW2 rms, the dagger for ~30% flux
offsets) without a word. Now the repeat winner is noise-aware (ratio 3,
settable, in provenance), ``flagged_pointings: include | exclude`` is
required, a noise threshold can be stated, and a load reports which flagged
or noisy pointings its rows come from.

The two sources are the owner's: J223634.03-143321.7 and
J223821.87-135228.1, both nearest the centre of the flagged pointing
J223826.48-134422.6 (SPW2 sigma20 2529.75 uJy/beam), whose SPW2 rows read
44.127 and 41.890 mJy against 606.585 and 620.215 mJy from the next pointings
(sigma20 52.96 and 79.58) and 541.9 and 476.8 mJy in NVSS at 1.4 GHz (CfA,
2026-12-03).
"""

from __future__ import annotations

import math
from typing import Any

import astropy.units as u
import numpy as np
import pytest
from astropy.table import Table

from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky.registry import (
    VIZIER_POINT_CATALOGS,
    j2000_name_position_deg,
    loader_registry,
)
from radiosim.core.sky.registry.mals_dr1_pointings import (
    MALS_DR1_POINTINGS,
    MALS_DR1_SIGMA20_SPW2,
)
from tests.support.catalogue_conventions import stated
from tests.unit.test_core.test_sky_mals_dr1_rows import (  # noqa: F401
    MALS_DR1_TABLE,
    SPW_COLUMN,
    fake_vizier,
)

VIZIER_HOST = "vizier.example.invalid"
PRECISION = PrecisionConfig.standard()
SOURCE = "J223634.03-143321.7"
FLAGGED = "J223826.48-134422.6"
QUIET = "J223240.99-144226.7"


def _sep_arcmin(a: str, b: str) -> float:
    (ra1, d1), (ra2, d2) = (np.radians(j2000_name_position_deg(n)) for n in (a, b))
    h = (
        math.sin((d2 - d1) / 2) ** 2
        + math.cos(d1) * math.cos(d2) * math.sin((ra2 - ra1) / 2) ** 2
    )
    return math.degrees(2 * math.asin(math.sqrt(h))) * 60


def _two_detections(window: str = "spw2") -> Table:
    """The source once in the flagged pointing (44.127 mJy, nearer its centre)
    and once in the quiet one (606.585 mJy), in ``window``."""
    ra, dec = j2000_name_position_deg(SOURCE)
    table = Table(
        {
            "RAJ2000": [ra, ra],
            "DEJ2000": [dec, dec + 1.0 / 3600.0],
            "Flux": [44.127, 606.585],
            "SpMALS": np.ma.masked_array(np.zeros(2, np.float32), mask=True),
            "Freq": np.full(2, 1006.0 if window == "spw2" else 1380.9, np.float32),
            "Pointing": [FLAGGED, QUIET],
            "SepPtg": np.array(
                [_sep_arcmin(SOURCE, FLAGGED), _sep_arcmin(SOURCE, QUIET)], np.float32
            ),
            "Scode": ["S", "S"],
            "MajFWHM": [10.0, 10.0],
            SPW_COLUMN: [f"LSPW_{window[-1]}"] * 2,
        }
    )
    table["Freq"].unit = u.MHz
    table["Freq"].meta["precision"] = "2"
    table.meta["name"] = MALS_DR1_TABLE
    return table


def _load(fake_vizier, **options: Any):  # noqa: F811
    fake_vizier(_two_detections())
    conventions = stated("mals_dr1") | options
    return loader_registry.loader("mals")(
        flux_limit=0.0,
        release="dr1",
        allow_full_catalog=True,
        precision=PRECISION,
        vizier_host=VIZIER_HOST,
        row_selection="spw2",
        **conventions,
    )


def _mjy(sky) -> list[float]:
    return sorted(np.round(np.asarray(sky.point.flux) * 1e3, 3).tolist())


def test_the_fixture_is_the_owner_s_case():
    sigma = dict(zip(MALS_DR1_POINTINGS, MALS_DR1_SIGMA20_SPW2, strict=True))
    assert (sigma[FLAGGED], sigma[QUIET]) == (2529.75, 52.96)
    assert _sep_arcmin(SOURCE, FLAGGED) < _sep_arcmin(SOURCE, QUIET)


def test_the_noise_aware_winner_keeps_the_quieter_pointing(fake_vizier):  # noqa: F811
    """The flagged pointing's noise is 47.8 times the quiet one's, above 3."""
    sky = _load(fake_vizier)
    assert _mjy(sky) == [606.585]
    notes = sky.provenance.notes
    assert "winner_noise_ratio=3" in notes
    assert (
        "the noise rule (winner_noise_ratio 3) chose another pointing than the "
        "nearest-centre one in 1 repeat groups"
    ) in notes


def test_a_ratio_above_the_noise_ratio_keeps_the_nearest_centre(fake_vizier):  # noqa: F811
    sky = _load(fake_vizier, winner_noise_ratio=48.0)
    assert _mjy(sky) == [44.127]
    assert (
        f"loaded rows from flagged pointings: {FLAGGED} 1 rows 0.044127 Jy"
        in sky.provenance.notes
    )


def test_exclude_drops_the_flagged_pointing_and_reports_it(fake_vizier):  # noqa: F811
    sky = _load(fake_vizier, flagged_pointings="exclude", winner_noise_ratio=48.0)
    assert _mjy(sky) == [606.585]
    notes = sky.provenance.notes
    assert "flagged_pointings=exclude" in notes
    assert (
        "dropped 1 rows (0.044127 Jy) of the flagged and too noisy pointings" in notes
    )


def test_a_stated_noise_threshold_drops_noisier_pointings(fake_vizier):  # noqa: F811
    sky = _load(fake_vizier, max_pointing_noise_ujy=1000.0, winner_noise_ratio=48.0)
    assert _mjy(sky) == [606.585]
    assert "max_pointing_noise_ujy=1000" in sky.provenance.notes


@pytest.mark.parametrize(
    ("release", "options", "message"),
    [
        ("dr1", {"flagged_pointings": None}, "flagged_pointings is required"),
        ("dr1", {"flagged_pointings": "drop"}, "'include' or 'exclude'"),
        ("dr1", {"winner_noise_ratio": 0.0}, "winner_noise_ratio must be"),
        ("dr2", {"flagged_pointings": "include"}, "flags no pointings"),
        ("dr2", {"max_pointing_noise_ujy": 100.0}, "flags no pointings"),
    ],
)
def test_the_pointing_choices_are_required_or_refused(release, options, message):
    conventions = stated(f"mals_{release}") | options
    if conventions.get("flagged_pointings") is None:
        conventions.pop("flagged_pointings", None)
    with pytest.raises(ValueError, match=message):
        loader_registry.loader("mals")(
            flux_limit=0.0,
            release=release,
            allow_full_catalog=True,
            precision=PRECISION,
            vizier_host=VIZIER_HOST,
            row_selection="spw2" if release == "dr1" else "all",
            **conventions,
        )


def test_winner_noise_ratio_is_refused_without_image_noise():
    """The factory loaders do not offer it; the shared loader refuses it."""
    import inspect

    from radiosim.core.sky.loaders.vizier import core as vizier_core

    assert (
        "winner_noise_ratio"
        not in inspect.signature(loader_registry.loader("nvss")).parameters
    )
    with pytest.raises(ValueError, match="no image noise, so winner_noise_ratio"):
        vizier_core._load_from_vizier_catalog(
            "nvss",
            0.0,
            precision=PRECISION,
            vizier_host=VIZIER_HOST,
            allow_full_catalog=True,
            winner_noise_ratio=3.0,
            **stated("nvss"),
        )


def test_the_registry_packages_the_paper_s_flags():
    dr1 = VIZIER_POINT_CATALOGS["mals_dr1"]
    flags = {image.name: (image.flag, image.selections) for image in dr1.flagged_images}
    assert len(flags) == 14
    assert sum(flag == "*" for flag, _ in flags.values()) == 12
    assert all(sel == ("spw2",) for flag, sel in flags.values() if flag == "*")
    assert flags["J021148.77+170723.2"] == ("d", ("spw2", "spw9"))
    assert flags["J183339.98-210339.9"] == ("d", ("spw2", "spw9"))
    assert set(flags) <= set(MALS_DR1_POINTINGS)
    for window in ("spw2", "spw9"):
        assert dr1.resolve_repeat_detections(window).winner_noise_ratio == 3.0
    dr2 = VIZIER_POINT_CATALOGS["mals_dr2"]
    assert dr2.flagged_images == ()
    assert dr2.resolve_repeat_detections("all").winner_noise_ratio is None


def test_a_star_flag_does_not_drop_rows_in_spw9(fake_vizier):  # noqa: F811
    """The star is for unusually high SPW2 rms (Sect. 5.2.1): in SPW9 the
    flagged pointing's row stays under ``exclude``."""
    fake_vizier(_two_detections("spw9"))
    sky = loader_registry.loader("mals")(
        flux_limit=0.0,
        release="dr1",
        allow_full_catalog=True,
        precision=PRECISION,
        vizier_host=VIZIER_HOST,
        row_selection="spw9",
        **(
            stated("mals_dr1")
            | {"flagged_pointings": "exclude", "winner_noise_ratio": 1e9}
        ),
    )
    assert _mjy(sky) == [44.127]
    assert "flagged_pointings=exclude: dropped no row" in sky.provenance.notes
