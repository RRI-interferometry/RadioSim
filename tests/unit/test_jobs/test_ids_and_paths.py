"""Run ids and the runs-directory rule."""

from __future__ import annotations

import os
from datetime import UTC, datetime
from pathlib import Path

import pytest

from radiosim.jobs.ids import InvalidRunIdError, new_run_id, validate_run_id
from radiosim.jobs.paths import (
    RUNS_DIR_ENV,
    RunsDirectoryAmbiguousError,
    resolve_runs_directory,
)


def test_a_run_id_has_the_documented_form_and_validates():
    run_id = new_run_id(now=datetime(2026, 12, 23, 10, 15, 30, 123456, tzinfo=UTC))
    assert run_id.startswith("20261223T101530123Z-")
    assert len(run_id) == 20 + 16
    assert validate_run_id(run_id) == run_id
    random_part = run_id.split("-")[1]
    assert random_part == random_part.lower()
    assert not set(random_part) & set("ilou")


def test_run_ids_sort_by_time_and_do_not_repeat():
    early = new_run_id(now=datetime(2026, 1, 1, tzinfo=UTC))
    late = new_run_id(now=datetime(2026, 1, 1, 0, 0, 0, 1000, tzinfo=UTC))
    assert early < late
    same_instant = datetime(2026, 1, 1, tzinfo=UTC)
    ids = {new_run_id(now=same_instant) for _ in range(5000)}
    assert len(ids) == 5000


def test_a_run_id_is_one_safe_file_name():
    run_id = new_run_id()
    assert os.sep not in run_id
    assert run_id == Path(run_id).name
    assert set(run_id) <= set("0123456789TZ-abcdefghjkmnpqrstvwxyz")


@pytest.mark.parametrize(
    "value",
    [
        "",
        "../etc/passwd",
        "20261223T101530123Z-ABCDEFGHJKMNPQRS",  # upper-case random part
        "20261223T101530123Z-abcdefghjkmnpqrsi",  # too long
        "20261223T101530123Z-abcdefghjkmnpqri",  # 'i' is not Crockford
        "20261223T101530Z-abcdefghjkmnpqrs",  # no milliseconds
        42,
        None,
    ],
)
def test_anything_else_is_not_a_run_id(value):
    with pytest.raises(InvalidRunIdError):
        validate_run_id(value)


def test_the_explicit_directory_wins(tmp_path):
    resolved = resolve_runs_directory(
        tmp_path / "x", environ={RUNS_DIR_ENV: "/elsewhere"}
    )
    assert resolved.path == tmp_path / "x"
    assert resolved.origin == "option"
    assert "from --runs-dir" in resolved.describe()


def test_the_environment_variable_comes_next(tmp_path):
    resolved = resolve_runs_directory(environ={RUNS_DIR_ENV: str(tmp_path)})
    assert resolved.path == tmp_path
    assert resolved.origin == "environment"


def test_the_xdg_state_home_default_and_the_home_default(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    state = tmp_path / "state"
    resolved = resolve_runs_directory(
        environ={"HOME": str(home), "XDG_STATE_HOME": str(state)}
    )
    assert resolved.path == state / "radiosim" / "runs"
    assert resolved.origin == "xdg_state_home"
    resolved = resolve_runs_directory(environ={"HOME": str(home)})
    assert resolved.path == home / ".local" / "state" / "radiosim" / "runs"
    assert resolved.origin == "home"


@pytest.mark.parametrize("home", [None, "", "relative/home"])
def test_a_missing_or_relative_home_is_refused(home):
    environ = {} if home is None else {"HOME": home}
    with pytest.raises(RunsDirectoryAmbiguousError, match="--runs-dir"):
        resolve_runs_directory(environ=environ)


@pytest.mark.skipif(not hasattr(os, "geteuid"), reason="POSIX ownership")
def test_a_home_owned_by_another_user_is_refused(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(os, "geteuid", lambda: home.stat().st_uid + 1)
    with pytest.raises(RunsDirectoryAmbiguousError, match="belongs to uid"):
        resolve_runs_directory(environ={"HOME": str(home)})


def test_an_empty_explicit_directory_is_refused():
    with pytest.raises(RunsDirectoryAmbiguousError, match="empty"):
        resolve_runs_directory("  ")
