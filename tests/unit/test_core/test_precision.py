"""Strict/frozen precision input and runtime tests."""

from __future__ import annotations

import builtins

import numpy as np
import pytest
from pydantic import ValidationError

from radiosim.core.precision import (
    PrecisionConfig,
    SkyModelPrecision,
    resolve_precision,
)
from radiosim.io.config import (
    ExecutionConfig,
    PrecisionInput,
    RadioSimConfig,
    collect_semantic_issues,
)
from tests.fixtures.configs import backend_execution, valid_config_mapping


@pytest.mark.parametrize(
    "model",
    [
        SkyModelPrecision(),
        PrecisionConfig(),
    ],
)
def test_runtime_precision_models_are_strict_and_frozen(model):
    model_type = type(model)
    assert model_type.model_config["extra"] == "forbid"
    assert model_type.model_config["frozen"] is True
    with pytest.raises(ValidationError, match="extra"):
        model_type.model_validate({"unknown": "float64"})


def test_runtime_precision_tree_rejects_top_and_nested_assignment():
    precision = PrecisionConfig.double()

    with pytest.raises(ValidationError, match="frozen"):
        precision.default = "float32"
    with pytest.raises(ValidationError, match="frozen"):
        precision.sky_model.flux = "float32"


#: Each preset's complete content, written out independently of the factories.
_PRESET_CONTENT = {
    "single": {
        "default": "float32",
        "accumulation": "float32",
        "output": "float32",
        "sky_model": {
            "flux": "float32",
            "spectral_index": "float32",
            "healpix_maps": "float32",
        },
    },
    "mixed": {
        "default": "float32",
        "accumulation": "float64",
        "output": "float32",
        "sky_model": {
            "flux": "float32",
            "spectral_index": "float32",
            "healpix_maps": "float32",
        },
    },
    "double": {
        "default": "float64",
        "accumulation": "float64",
        "output": "float64",
        "sky_model": {
            "flux": "float64",
            "spectral_index": "float64",
            "healpix_maps": "float64",
        },
    },
    "extended": {
        "default": "float128",
        "accumulation": "float128",
        "output": "float128",
        "sky_model": {
            "flux": "float128",
            "spectral_index": "float128",
            "healpix_maps": "float64",
        },
    },
}


@pytest.mark.parametrize("name", sorted(_PRESET_CONTENT))
def test_each_preset_is_named_by_its_content(name):
    assert getattr(PrecisionConfig, name)().model_dump() == _PRESET_CONTENT[name]
    assert resolve_precision(name).model_dump() == _PRESET_CONTENT[name]
    assert (
        PrecisionInput(preset=name).to_precision_config().model_dump()
        == _PRESET_CONTENT[name]
    )


def test_the_phase_path_has_no_precision_key():
    """Every remaining key is dispatched; the phase path is fixed float64."""
    assert set(PrecisionConfig.model_fields) == {
        "default",
        "accumulation",
        "output",
        "sky_model",
    }
    assert set(SkyModelPrecision.model_fields) == {
        "flux",
        "spectral_index",
        "healpix_maps",
    }
    for name in _PRESET_CONTENT:
        precision = getattr(PrecisionConfig, name)()
        assert precision.sky_model.get_dtype("source_positions") is np.float64
        assert precision.get_real_dtype("phase") is np.float64
        assert precision.get_complex_dtype("phase") is np.complex128


@pytest.mark.parametrize(
    ("removed", "replacement"),
    [
        ("fast", "mixed"),
        ("standard", "double"),
        ("precise", "extended"),
        ("ultra", "extended"),
    ],
)
def test_a_removed_preset_name_is_rejected_naming_its_replacement(
    tmp_path, removed, replacement
):
    from radiosim import Simulator
    from radiosim.io.config_resolution import ConfigSchemaError, SimulationOverrides

    with pytest.raises(ValueError, match=f"use '{replacement}'"):
        resolve_precision(removed)
    with pytest.raises(ValidationError, match=f"use '{replacement}'"):
        SimulationOverrides(precision=removed)
    assert not hasattr(PrecisionConfig, removed)

    data = valid_config_mapping(tmp_path, execution={"precision": {"preset": removed}})
    with pytest.raises(ConfigSchemaError) as raised:
        Simulator.from_mapping(data, base_dir=tmp_path)
    (issue,) = [
        i for i in raised.value.issues if i.path == "execution.precision.preset"
    ]
    assert issue.code == "removed_value"
    assert f"use {replacement!r}" in issue.message


@pytest.mark.parametrize(
    ("block", "path"),
    [
        ({"coordinates": {"uvw": "float64"}}, "execution.precision.coordinates"),
        ({"jones": {"beam": "float64"}}, "execution.precision.jones"),
        (
            {"sky_model": {"source_positions": "float64"}},
            "execution.precision.sky_model.source_positions",
        ),
    ],
)
def test_a_removed_precision_field_is_rejected_with_guidance(tmp_path, block, path):
    from radiosim import Simulator
    from radiosim.io.config_resolution import ConfigSchemaError

    data = valid_config_mapping(tmp_path, execution={"precision": block})
    with pytest.raises(ConfigSchemaError) as raised:
        Simulator.from_mapping(data, base_dir=tmp_path)
    (issue,) = [i for i in raised.value.issues if i.path == path]
    assert issue.code == "removed_field"
    assert "removed before v1.0" in issue.message
    assert issue.hint


def test_frozen_runtime_with_overrides_returns_new_tree():
    original = PrecisionConfig.mixed()

    changed = original.with_overrides(output="float64", sky_model={"flux": "float64"})

    assert changed is not original
    assert changed.output == "float64"
    assert changed.sky_model.flux == "float64"
    assert original.output == "float32"
    assert original.sky_model.flux == "float32"


def test_input_precision_tree_is_strict_and_frozen():
    precision = PrecisionInput(sky_model={"flux": "float32"})

    with pytest.raises(ValidationError, match="extra"):
        PrecisionInput(sky_model={"flux": "float32", "typo": "float64"})
    with pytest.raises(ValidationError, match="frozen"):
        precision.accumulation = "float32"
    with pytest.raises(ValidationError, match="frozen"):
        precision.sky_model.flux = "float64"


def test_standard_input_default_resolves_to_frozen_runtime_precision():
    execution = ExecutionConfig()

    runtime = execution.precision.to_precision_config()

    assert execution.precision.preset == "double"
    assert runtime == PrecisionConfig.double()
    with pytest.raises(ValidationError, match="frozen"):
        runtime.output = "float32"


def test_preset_and_custom_leaves_are_semantic_contradiction(tmp_path):
    data = valid_config_mapping(
        tmp_path,
        execution={
            "precision": {"preset": "mixed", "output": "float32"},
        },
    )
    config = RadioSimConfig.model_validate(data)

    issues = collect_semantic_issues(config)

    assert any(issue.code == "preset_custom_contradiction" for issue in issues)
    with pytest.raises(ValueError, match="mutually exclusive"):
        config.execution.precision.to_precision_config()


@pytest.mark.parametrize("backend", ["jax", "dask"])
def test_explicit_jax_or_numba_float128_is_semantic_issue(tmp_path, backend):
    data = valid_config_mapping(
        tmp_path,
        execution={
            **backend_execution(backend),
            "precision": {"sky_model": {"flux": "float128"}},
        },
    )
    config = RadioSimConfig.model_validate(data)

    issues = collect_semantic_issues(config)

    assert any(
        issue.path == "execution.precision.sky_model.flux"
        and issue.code == "backend_precision_incompatible"
        for issue in issues
    )


def test_precision_validation_does_not_import_optional_backends(tmp_path, monkeypatch):
    real_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if (
            name == "jax"
            or name.startswith("jax.")
            or name == "dask"
            or name.startswith("numba.")
        ):
            pytest.fail(f"precision validation imported optional backend {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    config = RadioSimConfig.model_validate(
        valid_config_mapping(
            tmp_path,
            execution={
                "backend": "jax",
                "jax": {"device": "cpu"},
                "precision": {"preset": "extended"},
            },
        )
    )

    assert any(
        issue.code == "backend_precision_incompatible"
        for issue in collect_semantic_issues(config)
    )


@pytest.mark.parametrize("removed", ["fast", "standard", "precise", "ultra"])
def test_every_route_names_the_replacement_of_a_removed_preset(removed):
    """D08 item 4: the typed input and the factory lookup use the same wording
    as ``resolve_precision`` and the override, not a generic error."""
    from radiosim.core.precision import removed_preset_message

    expected = removed_preset_message(removed)
    with pytest.raises(ValidationError) as typed:
        PrecisionInput(preset=removed)
    assert expected in str(typed.value)
    with pytest.raises(AttributeError) as factory:
        getattr(PrecisionConfig, removed)
    assert str(factory.value) == expected
    with pytest.raises(ValueError) as resolved:
        resolve_precision(removed)
    assert str(resolved.value) == expected


_REMOVED_FIELD_CASES = [
    ({"coordinates": {"uvw": "float64"}}, "nothing read it"),
    ({"jones": {"beam": "float64"}}, "evaluated at the 'default' precision"),
    ({"sky_model": {"source_positions": "float64"}}, "always stored in float64"),
]


@pytest.mark.parametrize(("block", "guidance"), _REMOVED_FIELD_CASES)
def test_a_removed_precision_field_is_rejected_with_guidance_on_every_route(
    block, guidance
):
    from radiosim.io.config_resolution import SimulationOverrides

    routes = (
        lambda: PrecisionConfig.model_validate(block),
        lambda: PrecisionInput.model_validate(block),
        lambda: SimulationOverrides(precision=block),
    )
    for route in routes:
        with pytest.raises(ValidationError) as raised:
            route()
        assert "removed before v1.0" in str(raised.value)
        assert guidance in str(raised.value)


def test_an_omitted_healpix_maps_key_means_float64():
    """A custom precision that omits ``sky_model.healpix_maps`` stores maps in
    float64, as ``double`` does, through the typed input and the runtime tree."""
    custom = PrecisionInput(sky_model={"flux": "float32"}).to_precision_config()
    assert custom.sky_model.healpix_maps == "float64"
    assert PrecisionInput().to_precision_config() == PrecisionConfig.double()
    assert SkyModelPrecision().healpix_maps == "float64"


@pytest.mark.parametrize(
    ("default", "accumulation", "expected"),
    [
        ("float32", "float64", np.complex64),
        ("float64", "float32", np.complex128),
    ],
)
def test_the_analytic_beam_is_evaluated_at_the_default_precision(
    default, accumulation, expected
):
    from radiosim.core.beam.analytic import _result_dtype

    precision = PrecisionConfig(default=default, accumulation=accumulation)
    assert _result_dtype(precision) == np.dtype(expected)


_P = "execution.precision"


@pytest.mark.parametrize(
    ("block", "expected"),
    [
        (
            {"coordinates": {"uvw": "float64"}, "jones": {"beam": "float64"}},
            {(f"{_P}.coordinates", "removed_field"), (f"{_P}.jones", "removed_field")},
        ),
        (
            {
                "coordinates": {"uvw": "float64"},
                "sky_model": {"source_positions": "float64"},
            },
            {
                (f"{_P}.coordinates", "removed_field"),
                (f"{_P}.sky_model.source_positions", "removed_field"),
            },
        ),
        (
            {"jones": {"beam": "float64"}, "default": "float16"},
            {(f"{_P}.jones", "removed_field"), (f"{_P}.default", "literal_error")},
        ),
        (
            {"jones": {"beam": "float64"}, "acumulation": "float64"},
            {
                (f"{_P}.jones", "removed_field"),
                (f"{_P}.acumulation", "extra_forbidden"),
            },
        ),
        (
            {"sky_model": {"source_positions": "float64", "flux": "float16"}},
            {
                (f"{_P}.sky_model.source_positions", "removed_field"),
                (f"{_P}.sky_model.flux", "literal_error"),
            },
        ),
        (
            {"sky_model": {"source_positions": "float64", "fluxx": "float64"}},
            {
                (f"{_P}.sky_model.source_positions", "removed_field"),
                (f"{_P}.sky_model.fluxx", "extra_forbidden"),
            },
        ),
        (
            {"preset": "fast", "jones": {"beam": "float64"}},
            {(f"{_P}.preset", "removed_value"), (f"{_P}.jones", "removed_field")},
        ),
    ],
)
def test_a_removed_precision_field_does_not_hide_other_errors_of_the_block(
    tmp_path, block, expected
):
    """The validator reports every error at once: a removed field is one issue
    among the others of the precision block, not the only one."""
    from radiosim import Simulator
    from radiosim.io.config_resolution import ConfigSchemaError

    data = valid_config_mapping(tmp_path, execution={"precision": block})
    with pytest.raises(ConfigSchemaError) as raised:
        Simulator.from_mapping(data, base_dir=tmp_path)
    reported = {
        (issue.path, issue.code)
        for issue in raised.value.issues
        if issue.path.startswith(_P)
    }
    assert reported == expected


def test_every_removed_field_and_other_error_is_reported_by_the_models():
    with pytest.raises(ValidationError) as raised:
        PrecisionConfig.model_validate(
            {
                "coordinates": {},
                "jones": {},
                "output": "float16",
                "sky_model": {"source_positions": "float64", "flux": "float16"},
            }
        )
    locations = {error["loc"] for error in raised.value.errors()}
    assert locations == {
        ("coordinates",),
        ("jones",),
        ("output",),
        ("sky_model", "source_positions"),
        ("sky_model", "flux"),
    }
