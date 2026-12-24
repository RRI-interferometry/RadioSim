"""``--jax-device``: the CLI spelling of the required ``execution.jax.device``.

These tests resolve real documents through the real CLI and stop at the
recorded Simulator, so they say what reaches the backend factory, not where the
work ran; ``tests/unit/test_backends/test_jax_device_config.py`` observes that.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from click.testing import CliRunner

from radiosim.cli.main import cli
from tests.fixtures.configs import (
    valid_config_mapping,
    write_config_yaml,
    write_minimal_antenna_file,
)


def _numpy_document(tmp_path: Path) -> Path:
    return write_config_yaml(
        tmp_path, valid_config_mapping(tmp_path, execution={"backend": "numpy"})
    )


@pytest.mark.parametrize(
    ("flags", "expected"),
    [
        (["cpu"], {"device": "cpu"}),
        (["gpu", "0"], {"device": "gpu", "device_index": 0}),
        (["gpu", "2"], {"device": "gpu", "device_index": 2}),
        (["tpu", "1"], {"device": "tpu", "device_index": 1}),
        (["runtime_default"], {"device": "runtime_default"}),
    ],
)
def test_cli_jax_device_reaches_the_backend_factory(
    tmp_path: Path, recording_simulator, flags: list[str], expected: dict
) -> None:
    arguments = [
        "--config",
        str(_numpy_document(tmp_path)),
        "--backend",
        "jax",
        "--jax-device",
        flags[0],
    ]
    if len(flags) == 2:
        arguments += ["--jax-device-index", flags[1]]
    result = CliRunner().invoke(cli, arguments)

    assert result.exit_code == 0, result.output
    simulator = recording_simulator.instances[0]
    execution = simulator.config.execution
    assert execution.backend_strategy == "jax"
    assert execution.jax.device == flags[0]
    assert execution.backend_options() == expected
    assert simulator.provenance.override_origins["execution.jax"] == "override"


@pytest.mark.parametrize("device", ["gpu", "tpu"])
def test_cli_gpu_and_tpu_without_an_index_are_refused(
    tmp_path: Path, recording_simulator, device: str
) -> None:
    result = CliRunner().invoke(
        cli,
        [
            "--config",
            str(_numpy_document(tmp_path)),
            "--backend",
            "jax",
            "--jax-device",
            device,
        ],
    )

    assert result.exit_code == 1
    assert "execution.jax.device_index" in result.output
    assert "--jax-device-index" in result.output
    assert recording_simulator.instances == []


@pytest.mark.parametrize("device", ["cpu", "runtime_default"])
def test_cli_index_with_cpu_or_runtime_default_is_refused(
    tmp_path: Path, recording_simulator, device: str
) -> None:
    result = CliRunner().invoke(
        cli,
        [
            "--config",
            str(_numpy_document(tmp_path)),
            "--backend",
            "jax",
            "--jax-device",
            device,
            "--jax-device-index",
            "0",
        ],
    )

    assert result.exit_code == 1
    assert "only valid with" in result.output
    assert recording_simulator.instances == []


def test_cli_index_alone_replaces_the_documents_index(
    tmp_path: Path, recording_simulator
) -> None:
    config_path = write_config_yaml(
        tmp_path,
        valid_config_mapping(
            tmp_path,
            execution={"backend": "jax", "jax": {"device": "gpu", "device_index": 0}},
        ),
    )

    result = CliRunner().invoke(
        cli, ["--config", str(config_path), "--jax-device-index", "3"]
    )

    assert result.exit_code == 0, result.output
    assert recording_simulator.instances[0].config.execution.backend_options() == {
        "device": "gpu",
        "device_index": 3,
    }


def test_cli_jax_without_a_device_is_refused_naming_both_readings(
    tmp_path: Path, recording_simulator
) -> None:
    result = CliRunner().invoke(
        cli, ["--config", str(_numpy_document(tmp_path)), "--backend", "jax"]
    )

    assert result.exit_code == 1
    assert "execution.jax" in result.output
    assert "requires an explicit execution.jax block" in result.output
    # Both readings are named: a strict device, or the runtime's own default.
    assert "'gpu'" in result.output
    assert "'runtime_default'" in result.output
    assert recording_simulator.instances == []


@pytest.mark.parametrize("backend", [None, "numpy", "auto"])
def test_cli_jax_device_on_another_backend_is_refused_not_ignored(
    tmp_path: Path, recording_simulator, backend: str | None
) -> None:
    arguments = ["--config", str(_numpy_document(tmp_path)), "--jax-device", "gpu"]
    if backend is not None:
        arguments += ["--backend", backend]

    result = CliRunner().invoke(cli, arguments)

    assert result.exit_code == 1
    assert "only valid when execution.backend='jax'" in result.output
    assert recording_simulator.instances == []


def test_cli_refuses_an_unknown_jax_device(tmp_path: Path) -> None:
    result = CliRunner().invoke(
        cli,
        [
            "--config",
            str(_numpy_document(tmp_path)),
            "--backend",
            "jax",
            "--jax-device",
            "cuda:0",
        ],
    )

    assert result.exit_code == 2
    assert "cuda:0" in result.output


def test_a_backend_override_drops_the_documents_jax_block(
    tmp_path: Path, recording_simulator
) -> None:
    config_path = write_config_yaml(
        tmp_path,
        valid_config_mapping(
            tmp_path,
            execution={"backend": "jax", "jax": {"device": "gpu", "device_index": 1}},
        ),
    )

    result = CliRunner().invoke(
        cli, ["--config", str(config_path), "--backend", "numpy"]
    )

    assert result.exit_code == 0, result.output
    execution = recording_simulator.instances[0].config.execution
    assert execution.backend_strategy == "numpy"
    assert execution.jax is None
    assert execution.backend_options() == {}


def test_a_document_device_is_replaced_by_the_flag(
    tmp_path: Path, recording_simulator
) -> None:
    config_path = write_config_yaml(
        tmp_path,
        valid_config_mapping(
            tmp_path,
            execution={"backend": "jax", "jax": {"device": "gpu", "device_index": 1}},
        ),
    )

    result = CliRunner().invoke(
        cli, ["--config", str(config_path), "--jax-device", "cpu"]
    )

    assert result.exit_code == 0, result.output
    assert recording_simulator.instances[0].config.execution.backend_options() == {
        "device": "cpu"
    }


def _simulate_args(tmp_path: Path, *extra: str) -> list[str]:
    antenna_path = write_minimal_antenna_file(tmp_path)
    return [
        "simulate",
        "--antenna-layout",
        str(antenna_path),
        "--telescope-name",
        "CLI Array",
        "--default-diameter-m",
        "14",
        "--frequencies",
        "100",
        "--channel-widths-mhz",
        "1",
        "--latitude",
        "-30.72152",
        "--longitude",
        "21.4283",
        "--height",
        "1073",
        "--start-time",
        "2025-01-01T00:00:00",
        "--exposure-rule",
        "full_cadence",
        "--sky-model",
        "test",
        "--output",
        str(tmp_path / "direct-result"),
        *extra,
    ]


def test_simulate_takes_the_jax_device(tmp_path: Path, recording_simulator) -> None:
    result = CliRunner().invoke(
        cli,
        _simulate_args(
            tmp_path,
            "--backend",
            "jax",
            "--jax-device",
            "gpu",
            "--jax-device-index",
            "1",
        ),
    )

    assert result.exit_code == 0, result.output
    assert recording_simulator.instances[0].config.execution.backend_options() == {
        "device": "gpu",
        "device_index": 1,
    }


def test_simulate_refuses_gpu_without_an_index(
    tmp_path: Path, recording_simulator
) -> None:
    result = CliRunner().invoke(
        cli, _simulate_args(tmp_path, "--backend", "jax", "--jax-device", "gpu")
    )

    assert result.exit_code != 0
    assert "execution.jax.device_index" in result.output
    assert recording_simulator.instances == []


def test_simulate_refuses_an_index_without_a_device(
    tmp_path: Path, recording_simulator
) -> None:
    result = CliRunner().invoke(
        cli, _simulate_args(tmp_path, "--backend", "jax", "--jax-device-index", "0")
    )

    assert result.exit_code != 0
    assert "--jax-device-index needs --jax-device" in result.output
    assert recording_simulator.instances == []


def test_simulate_refuses_jax_without_a_device(
    tmp_path: Path, recording_simulator
) -> None:
    result = CliRunner().invoke(cli, _simulate_args(tmp_path, "--backend", "jax"))

    assert result.exit_code != 0
    assert "requires an explicit execution.jax block" in result.output
    assert recording_simulator.instances == []


@pytest.mark.parametrize("mode", ["config", "simulate"])
def test_a_jax_device_without_a_backend_suggests_adding_backend_jax(
    tmp_path: Path, recording_simulator, mode: str
) -> None:
    """The refusal tells a user who typed no backend which flag is missing."""
    arguments = (
        ["--config", str(_numpy_document(tmp_path)), "--jax-device", "cpu"]
        if mode == "config"
        else _simulate_args(tmp_path, "--jax-device", "cpu")
    )

    result = CliRunner().invoke(cli, arguments)

    assert result.exit_code != 0
    assert "only valid when execution.backend='jax'" in result.output
    assert "add --backend jax beside --jax-device" in result.output
    assert recording_simulator.instances == []


def test_validate_names_the_device_it_leaves_to_setup(tmp_path: Path) -> None:
    """``validate`` reads the device name and says the device itself is checked later."""
    config_path = write_config_yaml(
        tmp_path,
        valid_config_mapping(
            tmp_path,
            execution={"backend": "jax", "jax": {"device": "tpu", "device_index": 0}},
        ),
    )

    result = CliRunner().invoke(cli, ["validate", str(config_path)])

    assert result.exit_code == 0, result.output
    assert "backend 'jax' on device 'tpu' (device_index 0)" in result.output
    assert "refuses the run if that device is absent" in result.output
