"""The job context: states, progress, cancel delivery and the notification."""

from __future__ import annotations

import os
import signal
import sys
import threading
import time
from pathlib import Path

import pytest

from radiosim.jobs import hooks
from radiosim.jobs.hooks import RunCancelled, active_job, report_time_steps
from radiosim.jobs.lifecycle import CANCELLED_EXIT_STATUS, job, run_cli_job
from radiosim.jobs.record import read_record


def _read(handle):
    return read_record(handle.record_path)


def test_a_job_is_queued_then_finished_and_names_its_config(tmp_path):
    config = tmp_path / "c.yaml"
    config.write_text("a: 1\n")
    lines: list[str] = []
    with job(
        runs_dir=tmp_path / "runs", config_path=config, announce=lines.append
    ) as handle:
        record = _read(handle)
        assert record.state == "queued"
        assert record.config_path == str(config)
        assert len(record.config_sha256) == 64
        assert record.pid == os.getpid()
        assert active_job() is handle
        assert handle.run_id in lines[0] and str(handle.record_path) in lines[0]
    assert active_job() is None
    final = _read(handle)
    assert final.state == "finished"
    assert final.ended_utc is not None
    assert final.error is None


def test_an_exception_ends_the_job_failed_with_its_message(tmp_path):
    with pytest.raises(ValueError), job(runs_dir=tmp_path) as handle:
        raise ValueError("the beam file is missing")
    record = _read(handle)
    assert record.state == "failed"
    assert record.error == {"type": "ValueError", "message": "the beam file is missing"}


def test_run_cancelled_ends_the_job_cancelled(tmp_path):
    with pytest.raises(RunCancelled), job(runs_dir=tmp_path) as handle:
        handle.cancel()
        handle.check_cancel()
    record = _read(handle)
    assert record.state == "cancelled"
    assert record.cancel_requested_utc is not None


def test_one_job_records_one_run(tmp_path):
    with job(runs_dir=tmp_path) as handle:
        assert handle.claim_run() == handle.run_id
        assert _read(handle).state == "running"
        with pytest.raises(RuntimeError, match="one job records one run"):
            handle.claim_run()


def test_progress_counts_time_steps_from_any_thread(tmp_path):
    with job(runs_dir=tmp_path) as handle:
        handle.claim_run()
        handle.begin_progress(unit="time_step", planned=40)

        def share() -> None:
            for _ in range(10):
                report_time_steps(1)

        import contextvars

        threads = [
            threading.Thread(target=contextvars.copy_context().run, args=(share,))
            for _ in range(4)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert handle.record.progress == {
            "unit": "time_step",
            "done": 40,
            "planned": 40,
        }
        handle.extend_planned(40)
        assert handle.record.progress["planned"] == 80
    # The final write carries the in-memory count even if a timed write did not.
    assert _read(handle).progress["done"] == 40


def test_progress_writes_are_throttled(tmp_path, monkeypatch):
    writes: list[int] = []
    job_module = sys.modules["radiosim.jobs.lifecycle"]

    real = job_module.write_record

    def counting(directory, record, *, sync_directory):
        writes.append(1)
        return real(directory, record, sync_directory=sync_directory)

    monkeypatch.setattr(job_module, "write_record", counting)
    with job(runs_dir=tmp_path) as handle:
        handle.begin_progress(unit="time_step", planned=10_000)
        before = len(writes)
        for _ in range(10_000):
            handle.time_steps_done(1)
        during = len(writes) - before
    assert during <= 3  # at most one write per second


def test_without_a_job_the_hooks_do_nothing():
    assert active_job() is None
    report_time_steps(5)
    hooks.check_cancel()


def test_a_cancel_from_another_thread_stops_at_the_next_time_step(tmp_path):
    with pytest.raises(RunCancelled), job(runs_dir=tmp_path) as handle:
        handle.claim_run()
        handle.begin_progress(unit="time_step", planned=10**6)
        handle.set_phase("solving (rime)", cooperative=True)
        threading.Timer(0.2, handle.cancel).start()
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            report_time_steps(1)
            time.sleep(0.001)
    assert _read(handle).state == "cancelled"


def _in_main_thread() -> bool:
    return threading.current_thread() is threading.main_thread()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
def test_sigterm_in_an_interruptible_phase_raises_at_once(tmp_path):
    if not _in_main_thread():
        pytest.skip("signal handlers need the main thread")
    with pytest.raises(RunCancelled), job(runs_dir=tmp_path) as handle:
        handle.set_phase("loading the sky", cooperative=False)
        os.kill(os.getpid(), signal.SIGTERM)
        time.sleep(5)  # never reached in full: the handler raises here
        pytest.fail("SIGTERM did not interrupt the phase")
    assert _read(handle).state == "cancelled"


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
def test_sigterm_in_a_cooperative_phase_only_sets_the_token(tmp_path):
    if not _in_main_thread():
        pytest.skip("signal handlers need the main thread")
    with pytest.raises(RunCancelled), job(runs_dir=tmp_path) as handle:
        handle.set_phase("publishing", cooperative=True)
        os.kill(os.getpid(), signal.SIGTERM)
        time.sleep(0.05)
        assert handle.cancel_requested and not handle.cancel_observed
        handle.check_cancel()
    assert _read(handle).state == "cancelled"


def test_signal_handlers_are_restored(tmp_path):
    if not _in_main_thread():
        pytest.skip("signal handlers need the main thread")
    before = signal.getsignal(signal.SIGTERM)
    with job(runs_dir=tmp_path):
        assert signal.getsignal(signal.SIGTERM) is not before
    assert signal.getsignal(signal.SIGTERM) is before


def _script(tmp_path: Path, body: str) -> str:
    path = tmp_path / "notify.py"
    path.write_text(body)
    return f"{sys.executable} {path}"


def test_the_notification_gets_the_run_id_state_and_record(tmp_path):
    out = tmp_path / "args.txt"
    command = _script(
        tmp_path,
        f"import sys; open({str(out)!r}, 'w').write(' '.join(sys.argv[1:]))",
    )
    with job(runs_dir=tmp_path / "runs", notify_command=command) as handle:
        pass
    run_id, state, record_path = out.read_text().split(" ")
    assert (run_id, state, record_path) == (
        handle.run_id,
        "finished",
        str(handle.record_path),
    )
    notification = _read(handle).notification
    assert notification["outcome"] == "succeeded"
    assert notification["exit_status"] == 0


@pytest.mark.parametrize("final", ["finished", "failed", "cancelled"])
def test_the_notification_runs_for_every_final_state(tmp_path, final):
    out = tmp_path / "state.txt"
    command = _script(
        tmp_path, f"import sys; open({str(out)!r}, 'w').write(sys.argv[2])"
    )
    try:
        with job(runs_dir=tmp_path / "runs", notify_command=command) as handle:
            if final == "failed":
                raise ValueError("boom")
            if final == "cancelled":
                handle.cancel()
                handle.check_cancel()
    except (ValueError, RunCancelled):
        pass
    assert out.read_text() == final


def test_a_failing_notification_never_changes_the_outcome(tmp_path):
    command = _script(
        tmp_path, "import sys; print('no route', file=sys.stderr); sys.exit(3)"
    )
    with job(runs_dir=tmp_path / "runs", notify_command=command) as handle:
        pass
    record = _read(handle)
    assert record.state == "finished"
    assert record.notification["exit_status"] == 3
    assert record.notification["outcome"] == "failed: no route"


def test_a_notification_that_cannot_start_never_changes_the_outcome(tmp_path):
    with job(runs_dir=tmp_path, notify_command="/nonexistent/notify-me") as handle:
        pass
    record = _read(handle)
    assert record.state == "finished"
    assert record.notification["outcome"].startswith("could not start")


def test_a_hanging_notification_is_killed_after_its_timeout(tmp_path, monkeypatch):
    import radiosim.jobs.notify as notify

    monkeypatch.setattr(notify, "NOTIFY_TIMEOUT_SECONDS", 0.5)
    command = _script(tmp_path, "import time; time.sleep(60)")
    started = time.monotonic()
    with job(runs_dir=tmp_path / "runs", notify_command=command) as handle:
        pass
    assert time.monotonic() - started < 30
    record = _read(handle)
    assert record.state == "finished"
    assert "timed out" in record.notification["outcome"]


def test_nothing_is_run_without_a_notification_command(tmp_path):
    with job(runs_dir=tmp_path) as handle:
        pass
    assert _read(handle).notification is None


def test_run_cli_job_maps_exit_statuses_to_states(tmp_path):
    assert (
        run_cli_job(
            lambda _j: 0, runs_dir=tmp_path, notify_command=None, config_path=None
        )
        == 0
    )

    def failing(handle):
        handle.note_error("Configuration invalid: 2 issues")
        return 1

    assert (
        run_cli_job(failing, runs_dir=tmp_path, notify_command=None, config_path=None)
        == 1
    )

    def cancelled(handle):
        handle.cancel()
        try:
            handle.check_cancel()
        except RunCancelled:
            return 1  # what the CLI entry points do with any exception
        return 0

    assert (
        run_cli_job(cancelled, runs_dir=tmp_path, notify_command=None, config_path=None)
        == CANCELLED_EXIT_STATUS
    )
    states = sorted(
        (read_record(p).started_utc, read_record(p).state, read_record(p).error)
        for p in tmp_path.glob("*.json")
    )
    assert [s for _, s, _ in states] == ["finished", "failed", "cancelled"]
    assert states[1][2] == {
        "type": "message",
        "message": "Configuration invalid: 2 issues",
    }


def test_run_cli_job_refuses_an_ambiguous_runs_directory(monkeypatch, capsys):
    monkeypatch.delenv("RADIOSIM_RUNS_DIR", raising=False)
    monkeypatch.delenv("HOME", raising=False)
    assert (
        run_cli_job(lambda _j: 0, runs_dir=None, notify_command=None, config_path=None)
        == 1
    )
    assert "Run record refused" in capsys.readouterr().err
