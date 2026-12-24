"""Process-pool sky loading from user scripts with and without a main guard.

Under the ``spawn`` start method (the macOS and Windows default) every worker
re-executes the parent's ``__main__`` script, so a script without an
``if __name__ == "__main__":`` guard starts the load again inside the worker
and breaks the pool. The scripts below pin ``spawn`` explicitly so the
behaviour is the same on Linux, whose default is ``fork``.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import time
import types

import pytest
from astropy import units as u
from astropy.time import Time

from radiosim.api.simulator import Simulator
from radiosim.core.sky.operations import parallel as parallel_module
from radiosim.core.sky.operations.parallel import LoaderExecutionRecord
from tests.fixtures.configs import valid_config_mapping

_LOAD = """
from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky.operations.parallel import load_models_parallel

models, record = load_models_parallel(
    [("test_sources", {"num_sources": 2, "distribution": "uniform", "seed": 3})],
    1,
    precision=PrecisionConfig.double(),
    strict=True,
    executor=EXECUTOR,
)
print("RECORD", record.actual_executor, record.degraded_reason, len(models))
"""


def _run_script(tmp_path, source: str) -> subprocess.CompletedProcess[str]:
    script = tmp_path / "user_script.py"
    script.write_text(source)
    env = dict(os.environ, PYTHONNOUSERSITE="1")
    return subprocess.run(
        [sys.executable, str(script)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )


def _record_line(result: subprocess.CompletedProcess[str]) -> str:
    assert result.returncode == 0, result.stderr[-4000:]
    [line] = [ln for ln in result.stdout.splitlines() if ln.startswith("RECORD")]
    return line


def test_auto_works_from_a_guardless_script_under_spawn(tmp_path):
    source = (
        "import multiprocessing\n"
        'multiprocessing.set_start_method("spawn", force=True)\n'
        'EXECUTOR = "auto"\n' + textwrap.dedent(_LOAD)
    )

    line = _record_line(_run_script(tmp_path, source))

    assert line.startswith("RECORD thread ")
    assert "would re-execute the main script or module" in line
    # The record enters ``provenance_sha256``; the script's name is no input.
    assert "user_script" not in line
    assert line.endswith(" 1")


def test_explicit_process_works_from_a_guarded_script(tmp_path):
    body = textwrap.indent(textwrap.dedent(_LOAD), "    ")
    source = 'EXECUTOR = "process"\n\nif __name__ == "__main__":\n' + body

    line = _record_line(_run_script(tmp_path, source))

    assert line == "RECORD process None 1"


def test_process_pools_use_an_explicit_spawn_context():
    assert parallel_module._process_pool_context().get_start_method() == "spawn"


@pytest.mark.parametrize(
    ("spec_name", "file", "reexecuted"),
    [
        (None, "/home/user/analysis.py", "/home/user/analysis.py"),
        ("mypkg.run", "/site/mypkg/run.py", "mypkg.run"),
        ("pytest.__main__", "/site/pytest/__main__.py", None),
        (None, "/usr/bin/ipython", None),
        (None, None, None),
    ],
    ids=["script", "dash-m-module", "dash-m-package", "ipython", "interactive"],
)
def test_spawn_main_reexecution_mirrors_multiprocessing(
    monkeypatch, spec_name, file, reexecuted
):
    main = types.ModuleType("__main__")
    main.__spec__ = None if spec_name is None else types.SimpleNamespace(name=spec_name)
    if file is not None:
        main.__file__ = file
    monkeypatch.setitem(sys.modules, "__main__", main)

    assert parallel_module._spawn_main_reexecution() == reexecuted


def _run_from_main(tmp_path, monkeypatch, *, spec_name=None, file=None):
    """Run one fixed document as if ``file`` or ``-m spec_name`` started it."""
    main = types.ModuleType("__main__")
    main.__spec__ = None if spec_name is None else types.SimpleNamespace(name=spec_name)
    if file is not None:
        main.__file__ = file
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, "__main__", main)
        return Simulator.from_mapping(
            valid_config_mapping(tmp_path), base_dir=tmp_path
        ).run(progress=False)


def test_the_name_of_the_starting_script_does_not_enter_the_provenance_digest(
    tmp_path, monkeypatch, caplog
):
    """One document gives one ``provenance_sha256`` whatever script starts it."""
    with caplog.at_level("INFO", logger=parallel_module.__name__):
        first = _run_from_main(tmp_path, monkeypatch, file="/home/user/monday.py")
    renamed = _run_from_main(tmp_path, monkeypatch, file="/home/user/tuesday.py")
    module = _run_from_main(tmp_path, monkeypatch, spec_name="mypkg.run")

    # The degradation itself is what ran, so it stays in the hashed history.
    record = LoaderExecutionRecord.from_history(first.history)
    assert record is not None
    assert record.actual_executor == "thread"
    assert record.degraded_reason is not None
    assert "'monday.py'" in caplog.text

    assert renamed.history == first.history == module.history
    assert renamed.scientific_sha256 == first.scientific_sha256
    assert renamed.provenance_sha256 == first.provenance_sha256
    assert module.provenance_sha256 == first.provenance_sha256


def test_the_date_of_the_run_does_not_enter_the_provenance_digest(
    tmp_path, monkeypatch
):
    """A run a year later, by the clocks astropy and Python read, is the same."""
    today = _run_from_main(tmp_path, monkeypatch, file="/home/user/run.py")
    real_time = time.time
    later = Time.now() + 365.0 * 86400.0 * u.s
    with monkeypatch.context() as patch:
        patch.setattr(time, "time", lambda: real_time() + 365.0 * 86400.0)
        patch.setattr(Time, "now", classmethod(lambda cls: later))
        next_year = _run_from_main(tmp_path, monkeypatch, file="/home/user/run.py")

    assert next_year.scientific_sha256 == today.scientific_sha256
    assert next_year.provenance_sha256 == today.provenance_sha256
