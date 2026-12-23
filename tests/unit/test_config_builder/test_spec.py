"""The builder's form spec is compiled from the config models and knows every
field they have."""

from __future__ import annotations

import re
from typing import Any, Literal

import pytest
from pydantic import ValidationError, create_model

from radiosim.io.config import ObsTimeConfig, RadioSimConfig
from radiosim.visualization.config_builder.page import asset_text
from radiosim.visualization.config_builder.spec import (
    OPTIONS_OWNER_PREFIX,
    BuilderSchemaError,
    _Compiler,  # pyright: ignore[reportPrivateUsage]
    reachable_models,
    uncovered_fields,
    widget_kinds,
)

SECTIONS = (
    "instrument",
    "beams",
    "receptors",
    "baseline_selection",
    "sky_model",
    "obs_time",
    "obs_frequency",
    "visibility",
    "jones",
    "noise",
    "execution",
    "workflow",
)


def _props(spec: dict[str, Any], name: str) -> dict[str, dict[str, Any]]:
    return {prop["name"]: prop for prop in spec["defs"][name]["props"]}


def _walk(node: Any):
    if isinstance(node, dict):
        yield node
        for value in node.values():
            yield from _walk(value)
    elif isinstance(node, list):
        for item in node:
            yield from _walk(item)


def test_every_model_field_is_rendered(spec: dict[str, Any]) -> None:
    assert uncovered_fields(spec) == []


def test_a_field_added_to_a_model_is_reported(spec: dict[str, Any]) -> None:
    """A model that gains a field the spec was not built with fails the check.

    The table of model classes is walked from the Python classes, not from
    the JSON schema, so a field hidden from the schema is caught too.
    """
    grown = create_model(
        "ObsTimeConfig",
        __base__=ObsTimeConfig,
        new_choice=(Literal["first", "second"], ...),
    )
    models = {**reachable_models(), "ObsTimeConfig": grown}
    assert uncovered_fields(spec, models=models) == [("ObsTimeConfig", "new_choice")]


def test_a_field_missing_from_the_spec_is_reported(spec: dict[str, Any]) -> None:
    trimmed = {**spec, "defs": dict(spec["defs"])}
    obs = dict(trimmed["defs"]["ObsTimeConfig"])
    obs["props"] = [p for p in obs["props"] if p["name"] != "exposure_rule"]
    trimmed["defs"]["ObsTimeConfig"] = obs
    assert uncovered_fields(trimmed) == [("ObsTimeConfig", "exposure_rule")]


def test_a_schema_shape_without_a_widget_stops_generation() -> None:
    with pytest.raises(BuilderSchemaError, match="no widget|string keys"):
        _Compiler({}).node({"type": "string", "contentEncoding": "base64"}, path="x")
    with pytest.raises(BuilderSchemaError, match="no widget"):
        _Compiler({}).node({"type": "set-of-things"}, path="x")


def test_every_section_is_in_the_form(spec: dict[str, Any]) -> None:
    root = [prop["name"] for prop in spec["defs"]["RadioSimConfig"]["props"]]
    assert root == list(RadioSimConfig.model_fields)
    assert set(root) == set(SECTIONS)
    required = {
        p["name"] for p in spec["defs"]["RadioSimConfig"]["props"] if p["required"]
    }
    assert required == {
        name for name, info in RadioSimConfig.model_fields.items() if info.is_required()
    }


def test_the_page_scripts_handle_every_widget_kind(spec: dict[str, Any]) -> None:
    core = asset_text("core.js")
    ui = asset_text("ui.js")
    bound = set(re.findall(r'case "([a-z]+)"', core))
    kinds = widget_kinds(spec) - {"ref"}
    assert kinds <= bound
    rendered = set(re.findall(r'case "([a-z]+)"', ui)) | {"text", "number", "integer"}
    assert kinds <= rendered


def test_a_required_choice_has_no_default_and_names_its_readings(
    spec: dict[str, Any],
) -> None:
    prop = _props(spec, "ObsTimeConfig")["exposure_rule"]
    assert prop["required"] is True
    assert "default" not in prop
    assert prop["node"] == {"w": "choice", "values": ["full_cadence", "clip_last"]}
    with pytest.raises(ValidationError) as caught:
        ObsTimeConfig.model_validate({})
    message = next(
        e["msg"] for e in caught.value.errors() if e["loc"] == ("exposure_rule",)
    )
    assert prop["refusal"] == message
    assert set(prop["readings"]) == {"full_cadence", "clip_last"}
    for line in prop["readings"].values():
        assert line in " ".join(message.split())


def test_readings_come_from_the_model_docstring(spec: dict[str, Any]) -> None:
    prop = _props(spec, "ReceptorsConfig")["frame"]
    assert set(prop["readings"]) == {"celestial", "az_za", "ludwig3"}
    assert prop["readings"]["az_za"].startswith(
        "the receptors follow each direction's own vertical circle"
    )


def test_no_required_choice_is_given_a_default(spec: dict[str, Any]) -> None:
    for name, node in spec["defs"].items():
        for prop in node.get("props", []):
            if prop["required"]:
                assert "default" not in prop, (name, prop["name"])


def test_jones_terms_are_blocks_to_add(spec: dict[str, Any]) -> None:
    jones = _props(spec, "JonesConfig")
    for term in ("G", "B", "Rc", "Kd", "X", "D", "Z", "T", "M", "Q"):
        assert jones[term]["node"]["w"] == "optional"
        assert jones[term]["required"] is False
    for node in _walk(spec["defs"]):
        if node.get("w") == "object":
            assert "enabled" not in {prop["name"] for prop in node["props"]}


def test_every_registered_sky_source_kind_is_offered(spec: dict[str, Any]) -> None:
    from radiosim.core.sky.registry import loader_registry

    sky = _props(spec, "SkyModelConfig")
    union = sky["sources"]["node"]["item"]
    assert union["w"] == "union" and union["discriminator"] == "kind"
    tags = {variant["tag"] for variant in union["variants"]}
    assert tags == set(loader_registry.names()) | set(loader_registry.aliases())


def test_catalogue_conventions_are_required_with_the_loader_refusal(
    spec: dict[str, Any],
) -> None:
    from radiosim.core.sky.loaders.vizier.conventions import (
        catalogue_entry_for_kind,
        missing_catalogue_options,
    )

    union = _props(spec, "SkyModelConfig")["sources"]["node"]["item"]
    nvss = next(v for v in union["variants"] if v["tag"] == "nvss")["node"]
    options = next(p for p in nvss["props"] if p["name"] == "options")["node"]
    assert options["owner"] == OPTIONS_OWNER_PREFIX + "nvss"
    props = {p["name"]: p for p in options["props"]}
    messages = missing_catalogue_options(catalogue_entry_for_kind("nvss", {}), {})
    for message in messages:
        assert any(message in p.get("refusal", "") for p in props.values()), message
    assert props["vizier_host"]["required"] is True
    assert props["flux_limit"]["required"] is True
    assert props["max_rows"]["required"] is False


def test_loader_options_are_typed_from_the_loader_parameters(
    spec: dict[str, Any],
) -> None:
    union = _props(spec, "SkyModelConfig")["sources"]["node"]["item"]
    for variant in union["variants"]:
        if variant["node"]["w"] == "ref":  # a built-in kind's own model
            continue
        props = {p["name"]: p for p in variant["node"]["props"]}
        if "options" not in props or "owner" not in props["options"]["node"]:
            continue
        for option in props["options"]["node"]["props"]:
            assert option["node"]["w"] != "raw", (variant["tag"], option["name"])
    nvss = next(v for v in union["variants"] if v["tag"] == "nvss")["node"]
    options = next(p for p in nvss["props"] if p["name"] == "options")["node"]
    by_name = {p["name"]: p["node"] for p in options["props"]}
    assert by_name["vizier_host"] == {"w": "text"}
    assert by_name["allow_full_catalog"] == {"w": "boolean"}
