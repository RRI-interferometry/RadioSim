"""Session-wide setup for the RadioSim test suite.

Pins the OpenBLAS kernel and NumPy's SIMD dispatch level before NumPy is
imported, then checks the running process and refuses to start a session that
does not have them.  The characterization digests are measured under this pin;
see :mod:`tests.support.cpu_pin` for the setting and the reasons.

This file is imported before any test module, in the controller and in every
pytest-xdist worker, so it runs for ``pixi run test``, ``python -m pytest``
and CI alike.  It must not import NumPy (or anything that imports NumPy) at
module level: the variables only take effect if they are in the environment
when NumPy first loads OpenBLAS.  pytest plugins load before this file, which
is why ``pyproject.toml`` disables the one installed plugin that imports NumPy
(``zarr``'s); the check below catches any other.
"""

from __future__ import annotations

import pytest

from tests.support.cpu_pin import (
    CpuPinError,
    apply_before_numpy,
    verify_running_process,
)

try:
    apply_before_numpy()
    _CPU_PIN_ERROR: str | None = None
except CpuPinError as error:
    _CPU_PIN_ERROR = str(error)

_CPU_PIN_SUMMARY = ""


def pytest_configure(config: pytest.Config) -> None:
    """Refuse the session unless the pinned kernel and dispatch level are live."""
    global _CPU_PIN_SUMMARY
    if _CPU_PIN_ERROR is not None:
        raise pytest.UsageError(f"CPU pin: {_CPU_PIN_ERROR}")
    try:
        _CPU_PIN_SUMMARY = verify_running_process()
    except CpuPinError as error:
        raise pytest.UsageError(f"CPU pin: {error}") from None


def pytest_report_header(config: pytest.Config) -> str:
    return f"CPU pin: {_CPU_PIN_SUMMARY}"


@pytest.fixture(autouse=True, scope="session")
def _isolated_runs_directory(
    tmp_path_factory: pytest.TempPathFactory,
) -> object:
    """Keep the job layer's run records out of the user's state directory.

    Every CLI run writes a status record (``radiosim.jobs``); without this the
    CLI tests would leave records under ``~/.local/state/radiosim/runs``.
    Subprocess CLI runs inherit the variable.  A test of the default location
    rule clears it with ``monkeypatch``.
    """
    import os

    previous = os.environ.get("RADIOSIM_RUNS_DIR")
    os.environ["RADIOSIM_RUNS_DIR"] = str(tmp_path_factory.mktemp("radiosim-runs"))
    yield None
    if previous is None:
        os.environ.pop("RADIOSIM_RUNS_DIR", None)
    else:
        os.environ["RADIOSIM_RUNS_DIR"] = previous
