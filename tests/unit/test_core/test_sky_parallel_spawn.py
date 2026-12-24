"""Process-pool sky loading from user scripts with and without a main guard.

Under the ``spawn`` start method (the macOS and Windows default) every worker
re-executes the parent's ``__main__`` script, so a script without an
``if __name__ == "__main__":`` guard starts the load again inside the worker
and breaks the pool. The scripts below pin ``spawn`` explicitly so the
behaviour is the same on Linux, whose default is ``fork``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import types

import pytest
import yaml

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
        # ``multiprocessing`` goes by the base name alone, so a user script of
        # this name is not re-executed either and keeps the process pool.
        (None, "/home/user/ipython.py", None),
        (None, None, None),
    ],
    ids=[
        "script",
        "dash-m-module",
        "dash-m-package",
        "ipython",
        "script-named-ipython",
        "interactive",
    ],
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


#: Moves every wall clock Python offers before anything else is imported, so a
#: later ``from datetime import datetime`` or ``from time import strftime``
#: binds the moved one, then runs one document and prints what the clocks said.
_RUN_AT_A_MOVED_DATE = """
import datetime as _dt
import json
import sys
import time as _t

SHIFT = float(sys.argv[1])
_time, _time_ns, _strftime = _t.time, _t.time_ns, _t.strftime
_gmtime, _localtime = _t.gmtime, _t.localtime
_asctime, _clock_gettime = _t.asctime, getattr(_t, "clock_gettime", None)
_clock_gettime_ns = getattr(_t, "clock_gettime_ns", None)
_date, _datetime = _dt.date, _dt.datetime


class _Real(type):
    # Values built in C (and by the real classes) stay instances.
    def __instancecheck__(cls, value):
        return isinstance(value, cls.__mro__[1])

    def __subclasscheck__(cls, other):
        return issubclass(other, cls.__mro__[1])


class date(_date, metaclass=_Real):
    @classmethod
    def today(cls):
        return _date.fromtimestamp(_t.time())


class datetime(_datetime, metaclass=_Real):
    @classmethod
    def now(cls, tz=None):
        return _datetime.fromtimestamp(_t.time(), tz)

    @classmethod
    def utcnow(cls):
        return _datetime.fromtimestamp(_t.time(), _dt.timezone.utc).replace(tzinfo=None)

    @classmethod
    def today(cls):
        return _datetime.fromtimestamp(_t.time())


def _at(seconds):
    return _t.time() if seconds is None else seconds


_t.time = lambda: _time() + SHIFT
_t.time_ns = lambda: _time_ns() + int(SHIFT) * 10**9
_t.gmtime = lambda seconds=None: _gmtime(_at(seconds))
_t.localtime = lambda seconds=None: _localtime(_at(seconds))
_t.ctime = lambda seconds=None: _asctime(_localtime(_at(seconds)))
_t.asctime = lambda t=None: _asctime(_t.localtime() if t is None else t)
_t.strftime = lambda fmt, t=None: _strftime(fmt, _t.localtime() if t is None else t)
if _clock_gettime is not None:
    _t.clock_gettime = lambda clock: _clock_gettime(clock) + (
        SHIFT if clock == _t.CLOCK_REALTIME else 0.0
    )
    _t.clock_gettime_ns = lambda clock: _clock_gettime_ns(clock) + (
        int(SHIFT) * 10**9 if clock == _t.CLOCK_REALTIME else 0
    )
_dt.date, _dt.datetime = date, datetime

from astropy.time import Time

from radiosim.api.simulator import Simulator

day = "%Y-%m-%d"
seen = {
    "datetime.now": _dt.datetime.now().strftime(day),
    "datetime.now(utc)": _dt.datetime.now(_dt.timezone.utc).strftime(day),
    "datetime.utcnow": _dt.datetime.utcnow().strftime(day),
    "datetime.today": _dt.datetime.today().strftime(day),
    "date.today": _dt.date.today().isoformat(),
    "time.time": _strftime(day, _gmtime(_t.time())),
    "time.time_ns": _strftime(day, _gmtime(_t.time_ns() / 1e9)),
    "time.gmtime": _strftime(day, _t.gmtime()),
    "time.localtime": _strftime(day, _t.localtime()),
    "time.strftime": _t.strftime(day),
    "time.ctime": _t.ctime(),
    "time.asctime": _t.asctime(),
    "Time.now": Time.now().isot[:10],
}
if _clock_gettime is not None:
    realtime = _t.clock_gettime(_t.CLOCK_REALTIME)
    seen["time.clock_gettime"] = _strftime(day, _gmtime(realtime))
    realtime_ns = _t.clock_gettime_ns(_t.CLOCK_REALTIME)
    seen["time.clock_gettime_ns"] = _strftime(day, _gmtime(realtime_ns / 1e9))
result = Simulator.from_yaml(sys.argv[2]).run(progress=False)
print(
    "RESULT "
    + json.dumps(
        {
            "clocks": seen,
            "history": list(result.history),
            "scientific": result.scientific_sha256,
            "provenance": result.provenance_sha256,
        }
    )
)
"""

#: 400 days, 5 hours and 7 minutes: another year, month, weekday and hour.
_LATER_SECONDS = 400 * 86400 + 5 * 3600 + 7 * 60


def _run_at_a_moved_date(tmp_path, shift_seconds: int) -> dict[str, object]:
    script = tmp_path / "moved_clock.py"
    script.write_text(_RUN_AT_A_MOVED_DATE)
    result = subprocess.run(
        [sys.executable, str(script), str(shift_seconds), str(tmp_path / "run.yaml")],
        cwd=tmp_path,
        env=dict(os.environ, PYTHONNOUSERSITE="1"),
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr[-4000:]
    [line] = [ln for ln in result.stdout.splitlines() if ln.startswith("RESULT ")]
    return json.loads(line.removeprefix("RESULT "))


def test_the_date_of_the_run_does_not_enter_the_provenance_digest(tmp_path):
    """The same run at a later date, by the clocks moved here, is the same.

    ``datetime``, ``date``, ``time`` and astropy's ``Time.now`` are all moved,
    and each is checked to have moved, so a stamp taken from any of them and
    hashed changes the digest and fails here. Not covered: a clock read in C
    (``numpy.datetime64("now")``), a clock read by a subprocess, and file
    modification times.
    """
    (tmp_path / "run.yaml").write_text(
        yaml.safe_dump(valid_config_mapping(tmp_path)), encoding="utf-8"
    )

    today = _run_at_a_moved_date(tmp_path, 0)
    later = _run_at_a_moved_date(tmp_path, _LATER_SECONDS)

    clocks_today, clocks_later = today["clocks"], later["clocks"]
    assert clocks_today.keys() == clocks_later.keys()
    unmoved = [
        name for name in clocks_today if clocks_today[name] == clocks_later[name]
    ]
    assert unmoved == []

    assert later["history"] == today["history"]
    assert later["scientific"] == today["scientific"]
    assert later["provenance"] == today["provenance"]
