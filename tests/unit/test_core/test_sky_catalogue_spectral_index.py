"""Every catalogue load states its spectral-index policy (row 78, owner D29).

The parent gave a row without a published index a built-in value (GLEAM
-0.8, MALS 0.0, every other VizieR catalogue -0.7 for every row, RACS 0) and
used MALS DR2's ``SpIndex`` whatever its error, signal-to-noise or distance
from the pointing centre. Now ``spectral_index: catalogue | fixed | screened``
is required, with the index of a row without one a stated number, and a load
reports how many rows each rule set, how many indices lie outside -2.5 to
+1.5 and, given the simulated frequencies, the total at the lowest of them
with its uncertainty from the index errors.

The screening oracle follows Wagenveld et al. 2024 (S/N is Peak_flux /
Isl_rms; the spectral-window fit is the fallback, -999 in its error marking a
failed fit), written out here rather than read from the registry.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
from astropy.table import MaskedColumn, Table

from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky.loaders.vizier import core as vizier_core
from radiosim.core.sky.registry import (
    RACS_CATALOGS,
    VIZIER_POINT_CATALOGS,
    VizierCatalogEntry,
    loader_registry,
)
from radiosim.io.config import parse_sky_source_config
from tests.support.catalogue_conventions import former_selection, stated
from tests.unit.test_core.test_sky_mals_dr2_rows import (  # noqa: F401
    LONE,
    _dr2_rows,
    fake_vizier,
)

VIZIER_HOST = "vizier.example.invalid"
PRECISION = PrecisionConfig.double()


@pytest.fixture
def no_request(monkeypatch):
    def refuse(**_kwargs: Any) -> None:
        raise AssertionError("a request was made")

    monkeypatch.setattr(vizier_core, "_fetch_vizier_catalog", refuse)


@pytest.fixture
def served(monkeypatch):
    asked: list[tuple[str, ...]] = []

    def install(table: Table) -> list[tuple[str, ...]]:
        def fetch(**kwargs: Any) -> Table:
            asked.append(tuple(kwargs.get("index_columns", ())))
            return table

        monkeypatch.setattr(vizier_core, "_fetch_vizier_catalog", fetch)
        return asked

    return install


def _conventions(key: str) -> dict[str, Any]:
    """The key's stated conventions, without its spectral-index policy."""
    out = stated(key)
    for name in ("spectral_index", "fixed_spectral_index", "missing_spectral_index"):
        out.pop(name, None)
    return out


def _load(key: str, **options: Any):
    return vizier_core._load_from_vizier_catalog(
        key,
        0.0,
        precision=PRECISION,
        vizier_host=VIZIER_HOST,
        allow_full_catalog=True,
        row_selection=former_selection(key),
        **(_conventions(key) | options),
    )


# ---------------------------------------------------------------------------
# Required, refused where it does not apply
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("key", sorted(VIZIER_POINT_CATALOGS))
def test_a_load_without_a_spectral_index_policy_is_refused_before_any_request(
    key, no_request
):
    with pytest.raises(ValueError, match="spectral_index is required, with no default"):
        _load(key)


def test_a_racs_load_without_a_policy_is_refused():
    with pytest.raises(ValueError, match="spectral_index is required"):
        loader_registry.loader("racs")(
            "low", 0.1, precision=PRECISION, table="sources", flux_quantity="peak"
        )


@pytest.mark.parametrize(
    ("key", "options", "message"),
    [
        ("nvss", {"spectral_index": "catalogue"}, "publishes no spectral index"),
        ("nvss", {"spectral_index": "fixed"}, "fixed_spectral_index is required"),
        (
            "nvss",
            {"spectral_index": "fixed", "fixed_spectral_index": float("nan")},
            "fixed_spectral_index must be finite",
        ),
        (
            "gleam_egc",
            {"spectral_index": "catalogue"},
            "missing_spectral_index is required",
        ),
        (
            "gleam_egc",
            {"spectral_index": "screened", "missing_spectral_index": -0.8},
            "no columns to screen its index by",
        ),
        (
            "gleam_egc",
            {
                "spectral_index": "fixed",
                "fixed_spectral_index": -0.8,
                "missing_spectral_index": -0.8,
            },
            "missing_spectral_index applies only",
        ),
        (
            "mals_dr2",
            {"spectral_index": "screened", "missing_spectral_index": -0.75},
            "needs at least one criterion",
        ),
        (
            "mals_dr2",
            {
                "spectral_index": "catalogue",
                "missing_spectral_index": -0.75,
                "min_signal_to_noise": 50.0,
            },
            "min_signal_to_noise applies only to spectral_index 'screened'",
        ),
    ],
)
def test_each_index_choice_is_required_where_it_applies_and_refused_elsewhere(
    key, options, message, no_request
):
    with pytest.raises(ValueError, match=message):
        _load(key, **options)


def test_no_catalogue_has_a_built_in_index():
    assert "default_spindex" not in VizierCatalogEntry.model_fields
    assert "spindex_col" not in VizierCatalogEntry.model_fields


# ---------------------------------------------------------------------------
# fixed and catalogue
# ---------------------------------------------------------------------------


def test_fixed_sets_every_row_and_reads_no_index_column(served):
    asked = served(
        Table(
            {
                "RAJ2000": [10.0, 11.0],
                "DEJ2000": [-40.0, -41.0],
                "St": [100.0, 50.0],
            }
        )
    )
    sky = _load("sumss", spectral_index="fixed", fixed_spectral_index=-0.83)
    np.testing.assert_array_equal(sky.point.spectral_index, [-0.83, -0.83])
    assert asked == [()]
    notes = sky.provenance.notes
    assert "spectral_index=fixed, fixed_spectral_index=-0.83" in notes
    assert "spectral index: all 2 rows at the fixed -0.83, 0 indices outside" in notes


def _gleam(alpha: list[float | None], errors: list[float | None]) -> Table:
    n = len(alpha)
    return Table(
        {
            "RAJ2000": [10.0 + i for i in range(n)],
            "DEJ2000": [-30.0] * n,
            "Fpwide": [1.0] * n,
            "alpha": MaskedColumn(
                [0.0 if a is None else a for a in alpha],
                mask=[a is None for a in alpha],
            ),
            "e_alpha": MaskedColumn(
                [0.0 if e is None else e for e in errors],
                mask=[e is None for e in errors],
            ),
        }
    )


def test_catalogue_uses_the_published_index_and_the_stated_missing_one(served):
    asked = served(_gleam([-0.7, None, -3.1], [0.05, None, 0.4]))
    sky = _load("gleam_egc", spectral_index="catalogue", missing_spectral_index=-0.75)
    np.testing.assert_allclose(sky.point.spectral_index, [-0.7, -0.75, -3.1])
    # No simulated frequency: the index errors are not needed, nor asked for.
    assert asked == [("alpha",)]
    notes = sky.provenance.notes
    assert (
        "spectral index of 3 rows: 2 from alpha, 1 at the stated missing index "
        "-0.75, 1 indices outside -2.5 to +1.5, no simulated frequency given"
    ) in notes


def test_the_report_extrapolates_to_the_lowest_simulated_frequency(served):
    """1 Jy rows at 200 MHz with indices -0.7 +/- 0.05, (missing) and -3.1 +/-
    0.4, reported at 100 MHz (the lower of 100 and 150 MHz)."""
    asked = served(_gleam([-0.7, None, -3.1], [0.05, None, 0.4]))
    sky = _load(
        "gleam_egc",
        spectral_index="catalogue",
        missing_spectral_index=-0.75,
        report_frequencies_hz=np.array([150e6, 100e6]),
    )
    assert asked == [("alpha", "e_alpha")]
    r = 0.5
    terms = [(-0.7, 0.05), (-0.75, None), (-3.1, 0.4)]
    total = sum(r**a for a, _ in terms)
    spread = math.sqrt(sum((r**a * math.log(r) * e) ** 2 for a, e in terms if e))
    notes = sky.provenance.notes
    assert "at the lowest simulated frequency 100 MHz (a factor 0.5" in notes
    assert f"the loaded total is {total:.6g} Jy against 3 Jy" in notes
    assert f"+/- {spread:.3g} Jy (1 sigma) from the index errors of 2 rows" in notes
    assert "(1 without an index error not included)" in notes


# ---------------------------------------------------------------------------
# screened (MALS DR2)
# ---------------------------------------------------------------------------


def _screened_table() -> Table:
    """Six rows 300 arcsec apart at one pointing's centre, each failing or
    passing a different criterion."""
    table = _dr2_rows(
        [LONE] * 6, [10.0] * 6, [0.0, 300.0, 600.0, 900.0, 1200.0, 1500.0]
    )
    # SpIndex, e_SpIndex, FluxP / Islrms (S/N), DistPtg, SpIndexfit, e_SpIndexfit
    rows = [
        (-0.8, 0.05, 100.0, 10.0, -0.6, 0.1),  # passes: SpIndex
        (-0.9, 0.50, 100.0, 10.0, -0.6, 0.1),  # error 0.5 > 0.2: fit -0.6
        (-4.0, 0.05, 20.0, 10.0, -0.7, 0.1),  # S/N 20 < 50: fit -0.7
        (-4.1, 0.05, 100.0, 90.0, 19.0, -999),  # 90' > 60': fit failed: missing
        (-0.5, 0.05, 20.0, 10.0, -12.0, 3.0),  # S/N low, fit error 3 > 0.2: missing
        (None, None, 100.0, 10.0, -0.65, 0.15),  # no SpIndex: fit -0.65
    ]
    table["SpIndex"] = MaskedColumn(
        [0.0 if r[0] is None else r[0] for r in rows], mask=[r[0] is None for r in rows]
    )
    table["e_SpIndex"] = MaskedColumn(
        [0.0 if r[1] is None else r[1] for r in rows], mask=[r[1] is None for r in rows]
    )
    table["FluxP"] = [r[2] for r in rows]
    table["Islrms"] = [1.0] * 6
    table["DistPtg"] = [r[3] for r in rows]
    table["SpIndexfit"] = [r[4] for r in rows]
    table["e_SpIndexfit"] = [float(r[5]) for r in rows]
    return table


def test_screened_keeps_an_index_only_where_every_stated_criterion_holds(fake_vizier):  # noqa: F811
    fake_vizier(_screened_table())
    sky = loader_registry.loader("mals")(
        flux_limit=0.0,
        release="dr2",
        allow_full_catalog=True,
        precision=PRECISION,
        vizier_host=VIZIER_HOST,
        row_selection=former_selection("mals_dr2"),
        position_frame="icrs",
        flux_quantity="integrated",
        spectral_index="screened",
        missing_spectral_index=-0.75,
        max_spectral_index_error=0.2,
        min_signal_to_noise=50.0,
        max_pointing_distance_arcmin=60.0,
    )
    order = np.argsort(np.asarray(sky.point.dec_rad))
    np.testing.assert_allclose(
        np.asarray(sky.point.spectral_index)[order],
        [-0.8, -0.6, -0.7, -0.75, -0.75, -0.65],
    )
    notes = sky.provenance.notes
    assert (
        "spectral_index=screened, missing_spectral_index=-0.75, "
        "max_spectral_index_error=0.2, min_signal_to_noise=50, "
        "max_pointing_distance_arcmin=60"
    ) in notes
    assert (
        "spectral index of 6 rows: 1 from SpIndex, 3 from SpIndexfit, 2 at the "
        "stated missing index -0.75"
    ) in notes


def test_catalogue_takes_mals_dr2_spindex_as_published(fake_vizier):  # noqa: F811
    fake_vizier(_screened_table())
    sky = loader_registry.loader("mals")(
        flux_limit=0.0,
        release="dr2",
        allow_full_catalog=True,
        precision=PRECISION,
        vizier_host=VIZIER_HOST,
        row_selection=former_selection("mals_dr2"),
        position_frame="icrs",
        flux_quantity="integrated",
        spectral_index="catalogue",
        missing_spectral_index=-0.75,
    )
    order = np.argsort(np.asarray(sky.point.dec_rad))
    np.testing.assert_allclose(
        np.asarray(sky.point.spectral_index)[order],
        [-0.8, -0.9, -4.0, -4.1, -0.5, -0.75],
    )
    assert "2 indices outside -2.5 to +1.5" in sky.provenance.notes


# ---------------------------------------------------------------------------
# RACS and YAML
# ---------------------------------------------------------------------------


def test_racs_takes_only_a_fixed_index():
    assert RACS_CATALOGS["low"].config_fields["spectral_index"] == "spectral_index"
    with pytest.raises(ValueError, match="publishes no spectral index"):
        loader_registry.loader("racs")(
            "low",
            0.1,
            precision=PRECISION,
            table="sources",
            flux_quantity="peak",
            spectral_index="catalogue",
        )


def test_yaml_states_the_policy_and_passes_the_simulated_frequencies():
    base = {
        "kind": "mals",
        "release": "dr2",
        "vizier_host": VIZIER_HOST,
        "flux_limit": 0.001,
        "flux_quantity": "integrated",
        "position_frame": "icrs",
        "row_selection": "all",
    }
    with pytest.raises(ValueError, match="spectral_index"):
        parse_sky_source_config(base)
    with pytest.raises(ValueError, match="needs at least one criterion"):
        parse_sky_source_config(
            base | {"spectral_index": "screened", "missing_spectral_index": -0.75}
        )
    config = parse_sky_source_config(
        base
        | {
            "spectral_index": "screened",
            "missing_spectral_index": -0.75,
            "min_signal_to_noise": 50,
        }
    )
    freqs = np.array([150e6, 200e6])
    _name, kwargs = config.to_loader_request(frequencies=freqs)
    assert kwargs["spectral_index"] == "screened"
    assert kwargs["min_signal_to_noise"] == 50
    np.testing.assert_array_equal(kwargs["report_frequencies_hz"], freqs)
    custom = parse_sky_source_config(
        {
            "kind": "nvss",
            "options": {
                "vizier_host": VIZIER_HOST,
                "linear_polarization": "none",
                "flux_limit": 0.01,
                "flux_quantity": "integrated",
                "position_frame": "icrs",
                "source_sizes": "none",
                "spectral_index": "fixed",
                "fixed_spectral_index": -0.7,
            },
        }
    )
    _name, kwargs = custom.to_loader_request(frequencies=freqs)
    np.testing.assert_array_equal(kwargs["report_frequencies_hz"], freqs)
