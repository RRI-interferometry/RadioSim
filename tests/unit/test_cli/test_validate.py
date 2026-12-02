"""Target-contract tests for ``radiosim validate``."""

from __future__ import annotations

import importlib
import webbrowser
from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner

from radiosim.cli.main import cli
from tests.fixtures.configs import valid_config_mapping, write_config_yaml


def test_validate_uses_resolver_and_never_crosses_runtime_side_effects(
    tmp_path, monkeypatch, recording_simulator
):
    output_dir = tmp_path / "must-not-be-created"
    data = valid_config_mapping(
        tmp_path,
        workflow={
            "output_dir": str(output_dir),
            "save_results": True,
            "plot_results": True,
            "open_plots_in_browser": True,
            "save_log": True,
        },
    )
    config_path = write_config_yaml(tmp_path, data)

    def forbidden_boundary(*args, **kwargs):
        pytest.fail("validate reached a runtime side-effect boundary")

    # Instrument, receptor, Jones and beam-assignment resolution are the
    # data-free setup checks validate now shares with setup(); the boundaries
    # below are the ones that load data, allocate, or touch the network.
    device_module = importlib.import_module("radiosim.utils.device")
    network_module = importlib.import_module("radiosim.utils.network")
    backends_module = importlib.import_module("radiosim.backends")
    beam_module = importlib.import_module("radiosim.core.beam")
    parallel_module = importlib.import_module("radiosim.core.sky.operations.parallel")
    monkeypatch.setattr(device_module, "get_device_resources", forbidden_boundary)
    monkeypatch.setattr(network_module, "get_network_status", forbidden_boundary)
    monkeypatch.setattr(network_module, "is_online", forbidden_boundary)
    monkeypatch.setattr(backends_module, "get_backend", forbidden_boundary)
    monkeypatch.setattr(beam_module, "load_beam_system", forbidden_boundary)
    monkeypatch.setattr(parallel_module, "load_models_parallel", forbidden_boundary)
    monkeypatch.setattr(webbrowser, "open", forbidden_boundary)

    result = CliRunner().invoke(cli, ["validate", str(config_path)])

    assert result.exit_code == 0, result.output
    assert "Configuration is valid as a document" in result.output
    assert all(not simulator.ran for simulator in recording_simulator.instances)
    assert all(not simulator._is_setup for simulator in recording_simulator.instances)
    assert not output_dir.exists()


def test_validate_prints_useful_resolved_summary(tmp_path, recording_simulator):
    config_path = write_config_yaml(tmp_path, valid_config_mapping(tmp_path))

    result = CliRunner().invoke(cli, ["validate", str(config_path)])

    assert result.exit_code == 0, result.output
    assert f"Resolved config path: {config_path}" in result.output
    assert f"Document base: {tmp_path}" in result.output
    assert "Backend strategy: numpy" in result.output
    assert "Precision: standard" in result.output
    assert "Frequency channels: 3" in result.output
    assert "Frequency minimum (Hz): 100000000" in result.output
    assert "Frequency maximum (Hz): 102000000" in result.output
    assert "Scientific input paths: 1" in result.output
    assert "Checked: Jones terms" in result.output
    assert "Not checked (needs data or the run environment):" in result.output
    assert "sky_model.sources[0] (test_sources): loaded at setup" in result.output
    assert all(not simulator.ran for simulator in recording_simulator.instances)


def test_validate_source_error_uses_common_renderer_not_click_path_rejection(
    tmp_path, recording_simulator
):
    missing = tmp_path / "missing.yaml"

    result = CliRunner().invoke(cli, ["validate", str(missing)])

    assert result.exit_code == 1
    assert "Configuration invalid" in result.output
    assert "source.config_path" in result.output
    assert "Invalid value for 'CONFIG'" not in result.output
    assert recording_simulator.instances == []


def test_validate_preserves_parse_error_classification(tmp_path, recording_simulator):
    config_path = tmp_path / "broken.yaml"
    config_path.write_text("antenna_layout: [\n")

    result = CliRunner().invoke(cli, ["validate", str(config_path)])

    assert result.exit_code == 1
    assert "Configuration invalid" in result.output
    assert "could not parse YAML" in result.output
    assert "Traceback" not in result.output
    assert recording_simulator.instances == []


def test_repository_sample_validates_without_runtime_construction(recording_simulator):
    repository_root = Path(__file__).resolve().parents[3]
    config_path = repository_root / "configs" / "config.yaml"

    result = CliRunner().invoke(cli, ["validate", str(config_path)])

    assert result.exit_code == 0, result.output
    assert "Frequency channels: 101" in result.output
    assert "Scientific input paths: 1" in result.output
    assert all(not simulator.ran for simulator in recording_simulator.instances)


@pytest.mark.parametrize("field", ["channel_frequencies_hz", "channel_widths_hz"])
@pytest.mark.parametrize(
    ("text", "advice"),
    [
        ("1.0e8", "100000000.0"),
        ("1e8", "100000000.0"),
        ("1e+8", "100000000.0"),
        ("1.0E8", "100000000.0"),
        ("1e-8", "1.0e-08"),
        # Prints with a decimal point already, so none is added.
        ("1.5e300", "1.5e+300"),
        ("'100000000'", "100000000.0"),
        ("abc", None),
        ("nan", None),
        ("inf", None),
    ],
)
def test_validate_names_a_channel_value_that_yaml_read_as_text(
    tmp_path, field, text, advice
):
    frequency = {
        "mode": "explicit",
        "channel_frequencies_hz": [90e6],
        "channel_widths_hz": [1e6],
    }
    mapping = valid_config_mapping(tmp_path, frequency=frequency)
    mapping["obs_frequency"][field] = ["PLACEHOLDER"]
    config_path = write_config_yaml(tmp_path, mapping)
    config_path.write_text(config_path.read_text().replace("PLACEHOLDER", text))

    result = CliRunner().invoke(cli, ["validate", str(config_path)])

    spelled = text.strip("'")
    assert result.exit_code == 1
    assert f"{field}[0] is the text {spelled!r}, not a number" in result.output
    assert "must be one-dimensional" not in result.output
    if advice is None:
        assert "YAML" not in result.output
    else:
        flat = " ".join(result.output.split())
        assert f"write it as a YAML number, for example {advice} (" in flat
        assert "a decimal point and a signed exponent" in flat
        # The advice must be a spelling PyYAML itself reads as that number.
        assert yaml.safe_load(f"x: {advice}") == {"x": float(spelled)}

    # An entry that is a list is still a shape error, not a text one.
    config_path.write_text(config_path.read_text().replace(f"- {text}", "- [1.0]"))
    nested = CliRunner().invoke(cli, ["validate", str(config_path)])
    assert f"{field} must be one-dimensional" in nested.output
