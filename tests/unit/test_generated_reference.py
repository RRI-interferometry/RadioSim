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


def _options(reference: dict[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    return {
        (loader["name"], option["config_key"]): option
        for loader in reference["loaders"]
        for option in loader["options"]
    }


def test_no_loader_option_is_called_optional_on_a_none_default(
    reference: dict[str, Any],
) -> None:
    """A ``None`` default can mean "must be stated", so it never makes ``false``."""
    for key, option in _options(reference).items():
        assert option["required"] in (True, False, "depends on kind", "unknown"), key
        for name in ("loader_default", "config_default"):
            assert option.get(name, "absent") is not None, key
        if option["required"] is False:
            assert "loader_default" in option, key


def test_options_a_typed_source_model_requires_are_emitted_required(
    reference: dict[str, Any],
) -> None:
    """The Pydantic source models are an oracle independent of the emitter."""
    import inspect

    from radiosim.io import config as config_module

    options = _options(reference)
    checked = 0
    for model in vars(config_module).values():
        if not (
            inspect.isclass(model)
            and issubclass(model, config_module.SkySourceConfig)
            and "kind" in model.model_fields
            and isinstance(model.model_fields["kind"].default, str)
        ):
            continue
        kind = model.model_fields["kind"].default
        for field_name, field in model.model_fields.items():
            option = options.get((kind, field_name))
            if option is None:
                continue
            if field.is_required():
                assert option["required"] is True, (kind, field_name)
                checked += 1
            elif field.default is not None:
                assert option["config_default"] == json.loads(
                    json.dumps(field.default)
                ), (kind, field_name)
    # flux_limit, flux_quantity, spectral_index and vizier_host of the
    # catalogue models, row_selection, table, and the file and frame fields.
    assert checked >= 20


def test_catalogue_conventions_the_loaders_refuse_without_are_required(
    reference: dict[str, Any],
) -> None:
    """The options the catalogue loaders' own text calls required, with no default."""
    options = _options(reference)
    for loader in (
        "3c",
        "gleam",
        "lotss",
        "mals",
        "nvss",
        "racs",
        "sumss",
        "tgss",
        "vlass",
        "vlssr",
        "wenss",
    ):
        for key in ("flux_limit", "flux_quantity", "spectral_index"):
            assert options[(loader, key)]["required"] is True, (loader, key)
        if loader not in ("3c", "racs"):
            assert options[(loader, "position_frame")]["required"] is True, loader
    assert ("3c", "position_frame") not in options
    for loader in ("mals", "vlass", "wenss"):
        assert options[(loader, "row_selection")]["required"] is True
        catalogue = loader if loader != "mals" else "mals_dr2"
        assert reference["vizier_row_selections"][catalogue]["default"] is None
    assert options[("racs", "table")]["required"] is True
    for loader in ("lotss", "nvss", "sumss", "tgss", "vlass"):
        assert options[(loader, "source_sizes")]["required"] is True
    assert options[("nvss", "linear_polarization")]["required"] is True
    assert options[("mals", "flagged_pointings")]["required"] == "depends on kind"
    assert options[("diffuse_sky", "nside")]["loader_default"] == 32
    assert options[("diffuse_sky", "nside")]["config_default"] == 64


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
    "frame_model": "radiosim.frozen-cirs-rigid-era.v2",
    "harmonic_convention": "radiosim.shaw-polarized-harmonics.v2",
    "lmax": 8,
    "mmax": 8,
    "quadrature_nside": 8,
    "working_memory_bytes": 1 << 26,
    "deficit_tolerance": "recorded_only",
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
