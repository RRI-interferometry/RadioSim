"""The generated reference material stays what the code emits.

``tools/generate_reference.py`` emits the config schema, the sky-loader
registry and the solver support matrix as one JSON document, and renders the
docs tables under ``docs/generated/`` from it. These tests fail when a checked-in
generated file differs from what the code emits now, and check the emitter's
readings of the code against independent sources: the behaviour of config
validation, the registry's own lookup, and the docs pages that include the
tables.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
TOOL = REPOSITORY_ROOT / "tools" / "generate_reference.py"
GENERATED = REPOSITORY_ROOT / "docs" / "generated"


@pytest.fixture(scope="module")
def tool() -> ModuleType:
    spec = importlib.util.spec_from_file_location("_generate_reference", TOOL)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def emitted(tool: ModuleType) -> dict[str, str]:
    return tool.generated_files(tool.dump_json(tool.build_reference()))


@pytest.fixture(scope="module")
def reference(emitted: dict[str, str]) -> dict[str, Any]:
    return json.loads(emitted["reference.json"])


def test_checked_in_generated_files_match_what_the_code_emits(
    tool: ModuleType, emitted: dict[str, str]
) -> None:
    stale = tool.stale_files(GENERATED, emitted)
    assert not stale, (
        f"docs/generated is stale ({', '.join(stale)}); run "
        "python tools/generate_reference.py --write"
    )


def test_the_staleness_check_sees_a_changed_a_missing_and_an_extra_file(
    tool: ModuleType, emitted: dict[str, str], tmp_path: Path
) -> None:
    for name, text in emitted.items():
        _ = (tmp_path / name).write_text(text, encoding="utf-8")
    assert tool.stale_files(tmp_path, emitted) == []

    changed, missing = "loaders.rst.inc", "mmode_run_rules.rst.inc"
    _ = (tmp_path / changed).write_text(emitted[changed] + "\n", encoding="utf-8")
    (tmp_path / missing).unlink()
    _ = (tmp_path / "hand_written.rst.inc").write_text("x\n", encoding="utf-8")
    assert sorted(tool.stale_files(tmp_path, emitted)) == sorted(
        [changed, missing, "hand_written.rst.inc"]
    )


def test_the_emitted_schema_is_the_pydantic_input_schema(
    reference: dict[str, Any],
) -> None:
    from radiosim.io.config import RadioSimConfig

    expected = json.loads(json.dumps(RadioSimConfig.model_json_schema()))
    assert reference["config_schema"] == expected


def test_every_loader_name_and_alias_resolves_as_emitted(
    reference: dict[str, Any],
) -> None:
    from radiosim.core.sky.registry import loader_registry

    names = [loader["name"] for loader in reference["loaders"]]
    assert names == sorted(loader_registry.names())
    for loader in reference["loaders"]:
        for alias in loader["aliases"]:
            canonical, bound = loader_registry.resolve_request(alias["name"], {})
            assert canonical == loader["name"]
            assert bound == alias["binds"]


def _config_codes(tmp_path: Path, **overrides: Any) -> set[str]:
    """Issue codes config validation raises for the fixture plus ``overrides``."""
    from radiosim.io.config import RadioSimConfig, collect_semantic_issues
    from tests.fixtures.configs import valid_config_mapping

    mapping = valid_config_mapping(tmp_path)
    for section, value in overrides.items():
        mapping[section] = {**mapping.get(section, {}), **value}
    config = RadioSimConfig.model_validate(mapping)
    return {issue.code for issue in collect_semantic_issues(config)}


_MMODE_BLOCK = {
    "convention": "radiosim.mmode-forward.v1",
    "frame_model": "radiosim.frozen-cirs-rigid-era.v1",
    "harmonic_convention": "radiosim.shaw-polarized-harmonics.v2",
    "lmax": 8,
    "mmax": 8,
    "quadrature_nside": 8,
    "working_memory_bytes": 1 << 26,
}


def test_the_solver_named_for_each_config_rule_is_the_one_it_fires_under(
    reference: dict[str, Any], tmp_path: Path
) -> None:
    """The emitter reads the solver from the code's branches; validation decides."""
    solver_of = {
        rule["code"]: solver
        for solver, entry in reference["solvers"].items()
        for rule in entry["config_rules"]
    }
    under_rime = _config_codes(
        tmp_path, execution={"simulator": "rime", "mmode": _MMODE_BLOCK}
    )
    under_mmode = _config_codes(tmp_path, execution={"simulator": "mmode"})

    assert "mmode_block_forbidden" in under_rime
    assert {"mmode_block_required", "mmode_time_grid_required"} <= under_mmode
    for code in under_rime:
        if code in solver_of:
            assert solver_of[code] == "rime", code
    for code in under_mmode:
        if code in solver_of:
            assert solver_of[code] == "mmode", code


def test_execution_simulator_values_are_the_schema_enum(
    reference: dict[str, Any],
) -> None:
    schema = reference["config_schema"]
    simulator = schema["$defs"]["ExecutionConfig"]["properties"]["simulator"]
    allowed = simulator.get("enum") or [
        option["const"] for option in simulator.get("anyOf", [])
    ]
    assert sorted(allowed) == reference["execution_simulator_values"]


@pytest.mark.parametrize(
    ("page", "fragments"),
    [
        (
            "configuration.rst",
            (
                "config_sections.rst.inc",
                "solver_config_rules.rst.inc",
                "mmode_run_rules.rst.inc",
            ),
        ),
        (
            "sky_models.rst",
            (
                "loaders.rst.inc",
                "loader_aliases.rst.inc",
                "vizier_row_selections.rst.inc",
            ),
        ),
    ],
)
def test_docs_pages_include_the_generated_tables(
    page: str, fragments: tuple[str, ...]
) -> None:
    text = (REPOSITORY_ROOT / "docs" / "user_guide" / page).read_text(encoding="utf-8")
    for fragment in fragments:
        assert f".. include:: ../generated/{fragment}" in text
