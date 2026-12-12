"""A ``complex256`` result is refused before the run for formats that cannot store it.

``execution.precision.output: float128`` (the ``extended`` preset) produces
``complex256`` visibilities where the platform has that dtype.  HDF5,
Measurement Set and UVFITS store only ``complex64`` and ``complex128`` and
refuse ``complex256`` at write, so a run that names one of them is refused
from the configuration, before ``Simulator.run``.  Summary JSON stores no
visibilities and is allowed.  None of these tests needs a platform with
``complex256``: the refusal depends only on the configured precision.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner

from radiosim import Simulator
from radiosim.cli.main import cli
from radiosim.core.precision import PrecisionConfig
from radiosim.io.result_errors import (
    FormatRepresentationError,
    UnrepresentableResultDtypeError,
)
from radiosim.io.result_format import (
    ResultFormat,
    planned_result_dtype,
    require_result_representation,
)
from tests.fixtures.configs import valid_config_mapping, write_config_yaml

_REFUSED = (ResultFormat.HDF5, ResultFormat.MS, ResultFormat.UVFITS)


@pytest.mark.parametrize(
    ("precision", "dtype"),
    [
        (PrecisionConfig.single(), "complex64"),
        (PrecisionConfig.double(), "complex128"),
        (PrecisionConfig.extended(), "complex256"),
    ],
)
def test_planned_result_dtype_names_the_dtype_of_every_output_precision(
    precision: PrecisionConfig,
    dtype: str,
) -> None:
    assert planned_result_dtype(precision) == dtype


@pytest.mark.parametrize("result_format", _REFUSED, ids=lambda item: item.value)
def test_each_format_that_cannot_store_complex256_is_refused_naming_summary_json(
    result_format: ResultFormat,
) -> None:
    with pytest.raises(UnrepresentableResultDtypeError) as caught:
        require_result_representation(
            result_format,
            frequencies_hz=[100e6, 101e6],
            channel_widths_hz=[1e6, 1e6],
            result_dtype="complex256",
        )

    error = caught.value
    assert isinstance(error, FormatRepresentationError)
    assert error.format_name == result_format.value
    assert error.result_dtype == "complex256"
    assert error.formats == ("summary_json",)
    message = str(error)
    assert f"result format {result_format.value} cannot store complex256" in message
    assert "Formats that can store complex256: summary_json" in message
    assert "execution.precision.output to float64" in message


def test_summary_json_accepts_a_complex256_result() -> None:
    require_result_representation(
        ResultFormat.SUMMARY_JSON,
        frequencies_hz=[100e6, 101e6],
        channel_widths_hz=[1e6, 1e6],
        result_dtype="complex256",
    )


def _extended_mapping(tmp_path: Path, **workflow: Any) -> dict[str, Any]:
    mapping = valid_config_mapping(tmp_path)
    mapping["execution"]["precision"] = {"preset": "extended"}
    mapping["workflow"].update(workflow)
    return mapping


def _record_solver_entry(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record every entry into setup, the run, and the solver strategies."""
    from radiosim.simulator.mmode import MModeSimulator
    from radiosim.simulator.rime import RIMESimulator

    entered: list[str] = []

    def recorder(name: str) -> Any:
        def record(*args: Any, **kwargs: Any) -> Any:
            entered.append(name)
            raise AssertionError(f"{name} was entered")

        return record

    monkeypatch.setattr(Simulator, "setup", recorder("Simulator.setup"))
    monkeypatch.setattr(Simulator, "run", recorder("Simulator.run"))
    monkeypatch.setattr(RIMESimulator, "solve", recorder("RIMESimulator.solve"))
    monkeypatch.setattr(MModeSimulator, "solve", recorder("MModeSimulator.solve"))
    return entered


@pytest.mark.parametrize("result_format", _REFUSED, ids=lambda item: item.value)
def test_check_result_format_refuses_extended_precision_before_setup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    result_format: ResultFormat,
) -> None:
    simulator = Simulator.from_mapping(_extended_mapping(tmp_path), base_dir=tmp_path)
    entered = _record_solver_entry(monkeypatch)

    with pytest.raises(UnrepresentableResultDtypeError, match="summary_json"):
        simulator.check_result_format(result_format)

    assert entered == []


def test_check_result_format_accepts_summary_json_under_extended_precision(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    simulator = Simulator.from_mapping(_extended_mapping(tmp_path), base_dir=tmp_path)
    entered = _record_solver_entry(monkeypatch)

    simulator.check_result_format(ResultFormat.SUMMARY_JSON)

    assert entered == []


def test_config_mode_refuses_an_extended_hdf5_run_without_entering_the_solver(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mapping = _extended_mapping(tmp_path, save_results=True, result_format="hdf5")
    config_path = write_config_yaml(tmp_path, mapping, name="extended.yaml")
    entered = _record_solver_entry(monkeypatch)

    result = CliRunner().invoke(cli, ["--config", str(config_path)])

    assert result.exit_code == 1
    assert "result format hdf5 cannot store complex256 visibilities" in result.output
    assert entered == []
    assert not (tmp_path / "output").exists()


def test_validate_reports_an_extended_hdf5_run_as_a_workflow_rejection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mapping = _extended_mapping(tmp_path, save_results=True, result_format="hdf5")
    config_path = write_config_yaml(tmp_path, mapping, name="extended.yaml")
    entered = _record_solver_entry(monkeypatch)

    result = CliRunner().invoke(cli, ["validate", str(config_path)])

    assert result.exit_code == 1
    assert "result format hdf5 cannot store complex256 visibilities" in result.output
    assert "Formats that can store complex256: summary_json" in result.output
    assert entered == []
