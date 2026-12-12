"""``--dask-chunks``: the CLI spelling of the required ``execution.dask.chunks``."""

from __future__ import annotations

from pathlib import Path

import pytest
from click.testing import CliRunner

from radiosim.cli.main import cli
from tests.fixtures.configs import valid_config_mapping, write_config_yaml


@pytest.mark.parametrize(
    ("flag", "expected"), [("whole_array", "whole_array"), ("65536", 65536)]
)
def test_cli_dask_chunks_reaches_the_resolved_runtime(
    tmp_path: Path, recording_simulator, flag: str, expected: object
) -> None:
    config_path = write_config_yaml(
        tmp_path, valid_config_mapping(tmp_path, execution={"backend": "numpy"})
    )

    result = CliRunner().invoke(
        cli,
        ["--config", str(config_path), "--backend", "dask", "--dask-chunks", flag],
    )

    assert result.exit_code == 0, result.output
    execution = recording_simulator.instances[0].config.execution
    assert execution.backend_options() == {"chunks": expected}


@pytest.mark.parametrize("flag", ["0", "-3", "auto", "1.5"])
def test_cli_refuses_an_invalid_dask_chunks(tmp_path: Path, flag: str) -> None:
    config_path = write_config_yaml(tmp_path, valid_config_mapping(tmp_path))

    result = CliRunner().invoke(
        cli, ["--config", str(config_path), "--dask-chunks", flag]
    )

    assert result.exit_code == 2
    assert "neither 'whole_array' nor a positive number of bytes" in result.output
