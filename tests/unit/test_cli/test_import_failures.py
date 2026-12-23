"""A failure or interrupt during the CLI's deferred imports reports the real error.

Both commands import their exception classes inside the same ``try`` as the rest
of their deferred imports. When an earlier import in that block failed, the
``except ConfigResolutionError`` clause raised ``UnboundLocalError`` instead of
reporting the import error, and Ctrl-C there produced that traceback instead of
Click's abort.
"""

from __future__ import annotations

import builtins

import pytest
from click.testing import CliRunner

# Config mode imports ``radiosim.cli.workflow`` (and with it ``radiosim.io.config``)
# before its ``try``; once loaded, as in any process that has run a command, the
# names imported inside that ``try`` are the only ones a hook or interrupt reaches.
import radiosim.cli.workflow  # noqa: F401  # pyright: ignore[reportUnusedImport]
from radiosim.cli.main import cli
from tests.fixtures.configs import write_config_yaml, write_minimal_antenna_file

_REAL_IMPORT = builtins.__import__


def _block_import(monkeypatch, blocked: str, error: BaseException) -> None:
    def guarded(name, globals=None, locals=None, fromlist=(), level=0):
        if name == blocked:
            raise error
        return _REAL_IMPORT(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", guarded)


def _simulate_args(antenna_path) -> list[str]:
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
        "1051.69",
        "--start-time",
        "2025-01-01T00:00:00",
        "--exposure-rule",
        "full_cadence",
        "--output",
        str(antenna_path.parent / "direct-result"),
    ]


def test_simulate_reports_a_failed_deferred_import(tmp_path, monkeypatch):
    antenna_path = write_minimal_antenna_file(tmp_path)
    _block_import(
        monkeypatch, "radiosim.api.simulator", ImportError("blocked for the test")
    )

    result = CliRunner().invoke(cli, _simulate_args(antenna_path))

    assert not isinstance(result.exception, UnboundLocalError), result.exception
    assert result.exit_code == 1
    assert "Simulation failed: blocked for the test" in result.output


def test_config_mode_reports_a_failed_deferred_import(tmp_path, monkeypatch):
    config_path = write_config_yaml(tmp_path)
    _block_import(
        monkeypatch, "radiosim.io.config", ImportError("blocked for the test")
    )

    result = CliRunner().invoke(cli, ["--config", str(config_path)])

    assert not isinstance(result.exception, UnboundLocalError), result.exception
    assert result.exit_code == 1
    assert "Configuration setup failed: blocked for the test" in result.output


@pytest.mark.parametrize("command", ["config", "simulate"])
def test_interrupt_during_imports_is_an_abort(tmp_path, monkeypatch, command):
    if command == "config":
        arguments = ["--config", str(write_config_yaml(tmp_path))]
        blocked = "radiosim.io.config"
    else:
        arguments = _simulate_args(write_minimal_antenna_file(tmp_path))
        blocked = "radiosim.api.simulator"
    _block_import(monkeypatch, blocked, KeyboardInterrupt())

    result = CliRunner().invoke(cli, arguments)

    assert not isinstance(result.exception, UnboundLocalError), result.exception
    assert "Aborted!" in result.output
