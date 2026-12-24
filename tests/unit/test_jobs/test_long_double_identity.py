"""The checkpoint identity of an ``extended`` run does not depend on padding (row X1).

On x86-64 a ``np.longdouble`` is the x87 80-bit format in a 16-byte slot, and
the six padding bytes hold whatever the allocation held before.  The identity
hashed the raw bytes of the solver's input arrays, so a sky built after other
work in one process (where the heap holds leftovers) and the same sky built in
a fresh process gave different identities, and the resume was refused.

The two end-to-end tests run where ``np.longdouble`` has padding (a measured
property); the digest tests run everywhere.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

from radiosim.core.long_double import LONG_DOUBLE_PADDING_BYTES, has_long_double_padding
from radiosim.jobs.identity import deep_digest

_REPOSITORY = Path(__file__).resolve().parents[3]

padded = pytest.mark.skipif(
    not has_long_double_padding(),
    reason="this platform's np.longdouble has no padding bytes",
)


def _with_padding(array: np.ndarray, fill: int) -> np.ndarray:
    """A copy of ``array`` whose long-double padding bytes all hold ``fill``."""
    copy = np.array(array, order="C", copy=True)
    itemsize = np.dtype(np.longdouble).itemsize
    copy.view(np.uint8).reshape(-1, itemsize)[:, list(LONG_DOUBLE_PADDING_BYTES)] = fill
    return copy


@padded
@pytest.mark.parametrize("dtype", [np.longdouble, np.clongdouble])
def test_padding_bytes_do_not_enter_the_digest(dtype):
    values = np.array([0.1, -2.5, 1.0 / 3.0, 0.0], dtype=dtype)
    zeroed, dirty = _with_padding(values, 0x00), _with_padding(values, 0xA5)
    assert zeroed.tobytes() != dirty.tobytes()
    assert deep_digest(zeroed) == deep_digest(dirty)
    assert deep_digest({"sky": (dirty,)}) == deep_digest({"sky": (zeroed,)})


@pytest.mark.parametrize("dtype", [np.longdouble, np.clongdouble])
def test_a_changed_value_still_changes_the_digest(dtype):
    values = np.array([0.1, -2.5, 1.0 / 3.0], dtype=dtype)
    changed = values.copy()
    changed[1] = np.nextafter(changed[1].real, np.longdouble(0))
    assert deep_digest(values) != deep_digest(changed)


def test_a_long_double_scalar_keeps_its_last_bit():
    one = np.longdouble(1)
    above = np.nextafter(one, np.longdouble(2))
    assert deep_digest(one) != deep_digest(above)
    assert deep_digest(np.clongdouble(above)) != deep_digest(np.clongdouble(one))


def test_other_dtypes_hash_as_before():
    """Only long-double values take the new path: the stored bytes are unchanged."""
    for array in (
        np.arange(5, dtype=np.float64) / 3.0,
        np.arange(5, dtype=np.float32) / 3.0,
        (np.arange(4) + 1j).astype(np.complex128),
        np.arange(3, dtype=np.int64),
    ):
        expected = hashlib.sha256()
        for kind, payload in (
            (b"A", f"{array.dtype.str}{array.shape}".encode()),
            (b"D", array.tobytes()),
        ):
            expected.update(kind + len(payload).to_bytes(8, "big") + payload)
        assert deep_digest(array) == expected.hexdigest()
    assert deep_digest(0.1) == deep_digest(np.float64(0.1))


_SCRIPT = textwrap.dedent(
    """
    import contextlib, io, json, shutil, sys
    from pathlib import Path
    from radiosim import Simulator
    from radiosim.jobs import RunCancelled, job
    from radiosim.jobs.identity import checkpoint_identity
    from tests.unit.test_simulator.test_extended_reproducibility import _mapping

    mode, root = sys.argv[1], Path(sys.argv[2])

    def simulator(sky):
        work = root / sky
        work.mkdir(parents=True, exist_ok=True)
        with contextlib.redirect_stdout(io.StringIO()):
            return Simulator.from_mapping(_mapping(work, sky=sky, workers=1), base_dir=work)

    def warm():
        # Other work first, so that later allocations reuse a dirty heap.
        for sky in ("point_sources", "healpix_map"):
            simulator(sky).setup()

    if mode == "identity":
        out = {}
        for sky in ("point_sources", "healpix_map", "hybrid"):
            sim = simulator(sky)
            sim.setup()
            out[sky] = checkpoint_identity(sim)
        print(json.dumps(out))
    elif mode == "interrupt":
        warm()
        with contextlib.suppress(RunCancelled), job(
            runs_dir=root / "runs", checkpoint_every=0.0
        ) as handle:
            original = handle.time_steps_done

            def cancel_after_some(count):
                original(count)
                if handle.record.progress["done"] >= 2:
                    handle.cancel()

            handle.time_steps_done = cancel_after_some
            simulator("hybrid").run(progress=False)
        print(json.dumps({"run_id": handle.run_id}))
    else:
        run_id = None if mode == "whole" else mode
        if run_id is None:
            sim = simulator("hybrid")
            result = sim.run(progress=False)
            restored = 0
        else:
            with job(runs_dir=root / "runs", resume=run_id) as handle:
                result = simulator("hybrid").run(progress=False)
            restored = handle.checkpoints.restored_steps
        print(json.dumps({
            "restored": restored,
            "scientific": result.scientific_sha256,
            "cube": result.visibilities.tobytes().hex(),
        }))
    """
)


def _run(mode: str, root: Path) -> dict[str, object]:
    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.pathsep.join(
        [
            str(_REPOSITORY),
            *filter(None, environment.get("PYTHONPATH", "").split(os.pathsep)),
        ]
    )
    completed = subprocess.run(
        [sys.executable, "-c", _SCRIPT, mode, str(root)],
        capture_output=True,
        text=True,
        cwd=_REPOSITORY,
        env=environment,
        check=False,
        timeout=900,
    )
    assert completed.returncode == 0, completed.stderr[-4000:]
    return json.loads(completed.stdout.strip().splitlines()[-1])


@padded
def test_identity_is_the_same_in_fresh_processes(tmp_path):
    first = _run("identity", tmp_path / "work")
    second = _run("identity", tmp_path / "work")
    third = _run("identity", tmp_path / "work")
    for sky in ("point_sources", "healpix_map", "hybrid"):
        assert first[sky] == second[sky] == third[sky], sky


@padded
def test_an_extended_hybrid_run_resumes_in_a_new_process(tmp_path):
    root = tmp_path / "work"
    run_id = _run("interrupt", root)["run_id"]
    assert isinstance(run_id, str)
    resumed = _run(run_id, root)
    whole = _run("whole", root)
    assert isinstance(resumed["restored"], int) and resumed["restored"] > 0
    assert resumed["scientific"] == whole["scientific"]
    assert resumed["cube"] == whole["cube"]
