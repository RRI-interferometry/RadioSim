"""Checkpoint identity and damage refusals (row J2).

Every input that enters a result is one identity component; a resume whose
component differs is refused with :class:`CheckpointMismatchError` naming it,
and nothing is reused or recomputed.  A named checkpoint file that does not
verify is refused with :class:`CheckpointDamagedError`; a ``.tmp`` sibling (a
write that never completed) is ignored.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

import radiosim.jobs.identity as identity_module
from radiosim.api.simulator import Simulator
from radiosim.io.config import RadioSimConfig
from radiosim.io.config_resolution import SimulationOverrides
from radiosim.jobs import RunCancelled, job
from radiosim.jobs.checkpoint import (
    CheckpointDamagedError,
    CheckpointMismatchError,
    CheckpointUnsupportedError,
)
from radiosim.jobs.identity import deep_digest
from radiosim.jobs.resume import ResumeRefusedError
from tests.fixtures.configs import valid_config_mapping

N_TIMES = 12


def _mapping(tmp_path: Path, **execution: Any) -> dict[str, Any]:
    return valid_config_mapping(
        tmp_path,
        obs_time={"duration_seconds": float(N_TIMES), "time_step_seconds": 1.0},
        sky_sources=[
            {
                "kind": "test_sources",
                "representation": "point_sources",
                "num_sources": 150,
                "distribution": "uniform",
                "seed": 2,
            }
        ],
        execution=execution,
    )


def _simulator(
    tmp_path: Path,
    mapping: dict[str, Any],
    overrides: SimulationOverrides | None = None,
) -> Simulator:
    return Simulator.from_config(
        RadioSimConfig.model_validate(mapping), base_dir=tmp_path, overrides=overrides
    )


def _interrupted(tmp_path: Path, mapping: dict[str, Any]) -> tuple[Path, str]:
    runs = tmp_path / "runs"
    with (
        pytest.raises(RunCancelled),
        job(runs_dir=runs, checkpoint_every=0.0) as handle,
    ):
        original = handle.time_steps_done

        def cancel_after_some(count: int) -> None:
            original(count)
            if handle.record.progress["done"] >= 4:
                handle.cancel()

        handle.time_steps_done = cancel_after_some
        _simulator(tmp_path, mapping).run(progress=False)
    assert sorted((runs / f"{handle.run_id}.partial").glob("*.rsck"))
    return runs, handle.run_id


def _resume(
    tmp_path: Path,
    runs: Path,
    run_id: str,
    mapping: dict[str, Any],
    overrides: SimulationOverrides | None = None,
) -> Any:
    with job(runs_dir=runs, resume=run_id) as handle:
        result = _simulator(tmp_path, mapping, overrides).run(progress=False)
    return result, handle


@pytest.fixture
def interrupted(tmp_path):
    mapping = _mapping(tmp_path)
    runs, run_id = _interrupted(tmp_path, mapping)
    return tmp_path, mapping, runs, run_id


def _refused_components(tmp_path, runs, run_id, mapping, overrides=None) -> tuple:
    with pytest.raises(CheckpointMismatchError) as caught:
        _resume(tmp_path, runs, run_id, mapping, overrides)
    # The checkpoint survives a refused resume.
    assert sorted((runs / f"{run_id}.partial").glob("*.rsck"))
    return caught.value.components


def test_a_matching_resume_restores_and_cleans_up(interrupted):
    tmp_path, mapping, runs, run_id = interrupted
    result, handle = _resume(tmp_path, runs, run_id, mapping)
    assert 0 < handle.checkpoints.restored_steps < N_TIMES
    assert result.run_id == run_id
    assert not (runs / f"{run_id}.partial").exists()


def test_a_changed_document_field_is_refused(interrupted):
    tmp_path, mapping, runs, run_id = interrupted
    changed = _mapping(tmp_path)
    changed["sky_model"]["sources"][0]["num_sources"] = 151
    components = _refused_components(tmp_path, runs, run_id, changed)
    assert "resolved_config" in components
    assert "sky_inputs" in components


def test_an_override_is_refused(interrupted):
    tmp_path, mapping, runs, run_id = interrupted
    components = _refused_components(
        tmp_path,
        runs,
        run_id,
        mapping,
        SimulationOverrides(backend="dask", dask_chunks="whole_array"),
    )
    assert {"backend", "resolved_config"} <= set(components)


def test_a_changed_precision_is_refused(interrupted):
    tmp_path, mapping, runs, run_id = interrupted
    components = _refused_components(
        tmp_path, runs, run_id, mapping, SimulationOverrides(precision="single")
    )
    assert {"backend", "resolved_config"} <= set(components)


def test_another_backend_device_is_refused(interrupted):
    pytest.importorskip("jax")
    tmp_path, _, runs, run_id = interrupted
    components = _refused_components(
        tmp_path, runs, run_id, _mapping(tmp_path, backend="jax", jax={"device": "cpu"})
    )
    assert "backend" in components


def test_another_worker_count_is_refused(interrupted):
    tmp_path, _, runs, run_id = interrupted
    components = _refused_components(
        tmp_path, runs, run_id, _mapping(tmp_path, solver={"workers": 2})
    )
    assert "solver" in components


@pytest.mark.parametrize(
    ("component", "patch"),
    [
        (
            "radiosim_version",
            lambda mp: mp.setattr(
                "radiosim.core.result.installed_radiosim_version", lambda: "9.9.9"
            ),
        ),
        (
            "radiosim_source",
            lambda mp: mp.setattr(
                identity_module, "package_source_sha256", lambda: "0" * 64
            ),
        ),
    ],
)
def test_another_package_is_refused(interrupted, monkeypatch, component, patch):
    tmp_path, mapping, runs, run_id = interrupted
    patch(monkeypatch)
    components = _refused_components(tmp_path, runs, run_id, mapping)
    assert component in components


def test_another_earth_orientation_table_is_refused(interrupted, monkeypatch):
    import dataclasses

    import radiosim.core.mmode.time as mmode_time

    tmp_path, mapping, runs, run_id = interrupted
    real = mmode_time.installed_iers()
    monkeypatch.setattr(
        mmode_time,
        "installed_iers",
        lambda: dataclasses.replace(real, table_sha256="f" * 64),
    )
    components = _refused_components(tmp_path, runs, run_id, mapping)
    assert components == ("earth_orientation_table",)


def test_a_drawn_sky_seed_is_refused_with_guidance(tmp_path):
    mapping = _mapping(tmp_path)
    del mapping["sky_model"]["sources"][0]["seed"]
    mapping["sky_model"]["sources"][0]["distribution"] = "random"
    mapping["sky_model"]["unseeded_random_sources"] = "draw_and_record"
    runs, run_id = _interrupted(tmp_path, mapping)
    with pytest.raises(CheckpointMismatchError, match="draw_and_record") as caught:
        _resume(tmp_path, runs, run_id, mapping)
    assert "drawn_sky_seeds" in caught.value.components


def test_an_mmode_resume_is_refused(interrupted):
    tmp_path, _, runs, run_id = interrupted
    mapping = valid_config_mapping(
        tmp_path,
        execution={
            "simulator": "mmode",
            "sky_loading": {"executor": "thread", "max_workers": 1},
            "mmode": {
                "convention": "radiosim.mmode-forward.v1",
                "frame_model": "radiosim.frozen-cirs-rigid-era.v2",
                "harmonic_convention": "radiosim.shaw-polarized-harmonics.v2",
                "lmax": 4,
                "mmax": 4,
                "quadrature_nside": 8,
                "working_memory_bytes": 1073741824,
                "deficit_tolerance": "recorded_only",
            },
        },
    )
    mapping["obs_time"] = {
        "mode": "full_sidereal",
        "start_time": "2025-01-01T00:00:00",
        "sidereal_samples": 97,
        "integration_fraction": 1.0,
    }
    mapping["receptors"] = {**(mapping.get("receptors") or {}), "frame": "celestial"}
    with pytest.raises(CheckpointUnsupportedError, match="rime only"):
        _resume(tmp_path, runs, run_id, mapping)


def test_a_second_process_on_the_same_run_is_refused(interrupted):
    tmp_path, mapping, runs, run_id = interrupted
    from radiosim.jobs.checkpoint import CheckpointStore

    holder = CheckpointStore(
        runs / f"{run_id}.partial",
        every_seconds=0.0,
        resuming=True,
        cancel_requested=lambda: False,
    )
    holder.acquire()
    try:
        with pytest.raises(ResumeRefusedError, match="another process") as caught:
            _resume(tmp_path, runs, run_id, mapping)
        assert caught.value.exit_status == 5
    finally:
        holder.release()


def _blocks(runs: Path, run_id: str) -> list[Path]:
    return sorted((runs / f"{run_id}.partial").glob("*.rsck"))


def _flip_last_payload_byte(path: Path) -> None:
    data = bytearray(path.read_bytes())
    data[-33] ^= 0x01
    path.write_bytes(bytes(data))


def _flip_trailer_byte(path: Path) -> None:
    data = bytearray(path.read_bytes())
    data[-1] ^= 0x01
    path.write_bytes(bytes(data))


def _break_magic(path: Path) -> None:
    data = bytearray(path.read_bytes())
    data[0:8] = b"NOTMAGIC"
    path.write_bytes(bytes(data))


def _truncate(path: Path) -> None:
    path.write_bytes(path.read_bytes()[:40])


def _rename_range(path: Path) -> None:
    path.rename(path.with_name(path.name.replace("-t0000", "-t0001", 1)))


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        (_flip_last_payload_byte, "file SHA-256"),
        (_flip_trailer_byte, "file SHA-256"),
        (_break_magic, "magic"),
        (_truncate, "truncated"),
        (_rename_range, "disagrees with the file name"),
    ],
)
def test_a_damaged_block_is_refused(interrupted, damage, message):
    tmp_path, mapping, runs, run_id = interrupted
    target = _blocks(runs, run_id)[0]
    damage(target)
    with pytest.raises(CheckpointDamagedError, match=message):
        _resume(tmp_path, runs, run_id, mapping)


def test_a_gap_in_a_chain_is_refused(tmp_path):
    mapping = _mapping(tmp_path)
    runs, run_id = _interrupted(tmp_path, mapping)
    blocks = _blocks(runs, run_id)
    if len(blocks) < 2:
        pytest.skip("the interruption left one block")
    blocks[0].unlink()
    with pytest.raises(CheckpointDamagedError, match="does not start"):
        _resume(tmp_path, runs, run_id, mapping)


def test_a_leftover_temporary_file_is_ignored(interrupted):
    tmp_path, mapping, runs, run_id = interrupted
    torn = runs / f"{run_id}.partial" / ".p00-s000-t00000004-00000006.rsck.abc.tmp"
    torn.write_bytes(b"half a write")
    result, handle = _resume(tmp_path, runs, run_id, mapping)
    assert handle.checkpoints.restored_steps > 0
    assert not (runs / f"{run_id}.partial").exists()


def test_deep_digest_tells_kinds_apart():
    import numpy as np

    assert deep_digest(1) != deep_digest(1.0) != deep_digest("1")
    assert deep_digest(np.zeros(2)) != deep_digest(np.zeros(2, dtype=np.float32))
    assert deep_digest({"a": [1, 2]}) == deep_digest({"a": (1, 2)})
    assert deep_digest(0.1) != deep_digest(0.1 + 1e-17 * 10)
    with pytest.raises(TypeError):
        deep_digest(object())


# ---------------------------------------------------------------------------
# Repair 2: the whole file, header included, is integrity-checked.
# ---------------------------------------------------------------------------


def _parts(path: Path) -> tuple[dict[str, Any], bytes, bytes]:
    """Split a block file into its header, its payload and its trailer."""
    import json
    import struct

    from radiosim.jobs.checkpoint import _MAGIC

    data = path.read_bytes()
    assert data.startswith(_MAGIC)
    offset = len(_MAGIC)
    (length,) = struct.unpack(">Q", data[offset : offset + 8])
    offset += 8
    header = json.loads(data[offset : offset + length])
    return header, data[offset + length : -32], data[-32:]


def _rewrite(
    path: Path, header: dict[str, Any], payload: bytes, *, reseal: bool
) -> None:
    """Write a block file again; ``reseal`` recomputes the trailing SHA-256.

    Without ``reseal`` the old trailer is kept: the file is damaged.  With it
    the file is what RadioSim would have written for that header, which is how
    a test reaches the checks behind the file digest.
    """
    import hashlib
    import json
    import struct

    from radiosim.jobs.checkpoint import _MAGIC

    _, _, trailer = _parts(path)
    encoded = json.dumps(header, sort_keys=True, separators=(",", ":")).encode()
    body = _MAGIC + struct.pack(">Q", len(encoded)) + encoded + payload
    path.write_bytes(body + (hashlib.sha256(body).digest() if reseal else trailer))


def _perturbed(key: str, value: Any) -> Any:
    if isinstance(value, bool):
        return not value
    if isinstance(value, int):
        return value + 1
    if isinstance(value, str):
        return value[:-1] + ("0" if value[-1:] != "0" else "1")
    if key == "shape":
        return [value[0], *value[1:-1], value[-1] + 1]
    if key == "earth_orientation_rows":
        rows = {name: list(values) for name, values in value.items()}
        rows["ut1_utc"] = [*rows["ut1_utc"], 99999]
        return rows
    raise AssertionError(f"no perturbation for {key}")


def test_every_header_field_is_covered_by_the_file_digest(interrupted):
    """Changing any header field, the file still valid JSON, is refused."""
    from radiosim.jobs.checkpoint import _HEADER_KEYS

    tmp_path, mapping, runs, run_id = interrupted
    target = _blocks(runs, run_id)[0]
    original = target.read_bytes()
    header, payload, _ = _parts(target)
    assert set(header) == _HEADER_KEYS
    for key in sorted(_HEADER_KEYS):
        changed = dict(header)
        changed[key] = _perturbed(key, header[key])
        _rewrite(target, changed, payload, reseal=False)
        with pytest.raises(CheckpointDamagedError, match="file SHA-256") as caught:
            _resume(tmp_path, runs, run_id, mapping)
        assert str(target) in str(caught.value), key
        target.write_bytes(original)


def _refused_after(interrupted: Any, edit: Callable[[bytes], bytes]) -> None:
    tmp_path, mapping, runs, run_id = interrupted
    target = _blocks(runs, run_id)[0]
    data = target.read_bytes()
    changed = edit(data)
    assert len(changed) == len(data) and changed != data
    target.write_bytes(changed)
    with pytest.raises(CheckpointDamagedError, match="file SHA-256") as caught:
        _resume(tmp_path, runs, run_id, mapping)
    assert str(target) in str(caught.value)


def test_a_flipped_compiled_kernel_flag_is_refused(interrupted):
    """The flag enters provenance_sha256: one word changed, length kept."""
    old = b'"compiled_kernel_called":false'
    new = b'"compiled_kernel_called":true '
    _refused_after(interrupted, lambda data: data.replace(old, new, 1))


def test_one_changed_digit_of_an_earth_orientation_row_is_refused(interrupted):
    """The rows enter provenance_sha256: one digit of one row index changed."""

    def edit(data: bytes) -> bytes:
        position = data.index(b'"ut1_utc":[') + len(b'"ut1_utc":[')
        digit = data[position : position + 1]
        assert digit.isdigit(), "no UT1-UTC row was recorded"
        other = b"8" if digit != b"8" else b"9"
        return data[:position] + other + data[position + 1 :]

    _refused_after(interrupted, edit)


def test_any_single_byte_change_anywhere_in_a_block_is_refused(interrupted):
    """Every byte of a named file: magic, length, header, payload, trailer."""
    from radiosim.jobs.checkpoint import _read_block

    tmp_path, mapping, runs, run_id = interrupted
    target = _blocks(runs, run_id)[0]
    original = target.read_bytes()
    identity = _stored_identity_sha256(runs, run_id)
    assert _read_block(target, identity).path == target
    for position in range(len(original)):
        for mask in (0x01, 0x80):
            data = bytearray(original)
            data[position] ^= mask
            target.write_bytes(bytes(data))
            with pytest.raises(CheckpointDamagedError) as caught:
                _read_block(target, identity)
            assert str(target) in str(caught.value), position
    target.write_bytes(original)
    # And through a real resume, for one header byte and one payload byte.
    _, payload, _ = _parts(target)
    for position in (len(original) - len(payload) - 40, len(original) - 40):
        data = bytearray(original)
        data[position] ^= 0x01
        target.write_bytes(bytes(data))
        with pytest.raises(CheckpointDamagedError):
            _resume(tmp_path, runs, run_id, mapping)
    target.write_bytes(original)


def _stored_identity_sha256(runs: Path, run_id: str) -> str:
    import json

    stored = json.loads((runs / f"{run_id}.partial" / "identity.json").read_text())
    return stored["identity_sha256"]


@pytest.mark.parametrize(
    "field", ["label", "n_times", "workers", "share_start", "share_stop"]
)
def test_every_file_of_a_chain_names_the_same_pass_and_share(interrupted, field):
    """Compared on each file, not only the first (forged, resealed file)."""
    tmp_path, mapping, runs, run_id = interrupted
    blocks = _blocks(runs, run_id)
    assert len(blocks) >= 2, "the interruption must leave a chain of files"
    later = blocks[-1]
    header, payload, _ = _parts(later)
    header[field] = _perturbed(field, header[field])
    _rewrite(later, header, payload, reseal=True)
    with pytest.raises(CheckpointDamagedError, match="disagrees with") as caught:
        _resume(tmp_path, runs, run_id, mapping)
    assert str(later) in str(caught.value)


def test_a_resealed_file_with_another_payload_is_refused(interrupted):
    """Behind the file digest, the payload digest still binds the payload."""
    tmp_path, mapping, runs, run_id = interrupted
    target = _blocks(runs, run_id)[0]
    header, payload, _ = _parts(target)
    changed = bytearray(payload)
    changed[0] ^= 0x01
    _rewrite(target, header, bytes(changed), reseal=True)
    with pytest.raises(CheckpointDamagedError, match="payload SHA-256"):
        _resume(tmp_path, runs, run_id, mapping)


def test_a_block_file_without_its_trailer_is_refused(interrupted):
    tmp_path, mapping, runs, run_id = interrupted
    target = _blocks(runs, run_id)[0]
    target.write_bytes(target.read_bytes()[:-32])
    with pytest.raises(CheckpointDamagedError, match="file SHA-256"):
        _resume(tmp_path, runs, run_id, mapping)


class _RecordedReads:
    """The two methods of the Earth-orientation use record a store touches."""

    def __init__(self) -> None:
        self.added: dict[str, set[int]] = {}

    def add(self, quantity: str, rows: Any) -> None:
        self.added.setdefault(quantity, set()).update(int(row) for row in rows)

    def rows(self, quantity: str) -> list[int]:
        return sorted(self.added.get(quantity, ()))


def _store_for(runs: Path, run_id: str) -> Any:
    import json

    from radiosim.jobs.checkpoint import CheckpointStore

    directory = runs / f"{run_id}.partial"
    components = json.loads((directory / "identity.json").read_text())["components"]
    store = CheckpointStore(
        directory, every_seconds=0.0, resuming=True, cancel_requested=lambda: False
    )
    return store, components


def test_a_resume_restores_the_earth_orientation_rows_its_blocks_record(interrupted):
    """The rows each block recorded are merged into the resume's use record."""
    _, _, runs, run_id = interrupted
    expected: dict[str, set[int]] = {}
    for path in _blocks(runs, run_id):
        header, _, _ = _parts(path)
        for quantity, rows in header["earth_orientation_rows"].items():
            expected.setdefault(quantity, set()).update(rows)
    assert expected["ut1_utc"], "the interrupted run recorded no UT1-UTC row"
    store, components = _store_for(runs, run_id)
    reads = _RecordedReads()
    store.begin_run(components, earth_orientation_reads=reads, compiled_calls=lambda: 0)
    assert {name: rows for name, rows in reads.added.items() if rows} == {
        name: rows for name, rows in expected.items() if rows
    }


def test_a_row_only_a_block_recorded_reaches_the_use_record(interrupted):
    """A row the resume never reads itself still enters its use record."""
    _, _, runs, run_id = interrupted
    target = _blocks(runs, run_id)[0]
    header, payload, _ = _parts(target)
    header["earth_orientation_rows"]["polar_motion"] = [
        *header["earth_orientation_rows"]["polar_motion"],
        424242,
    ]
    _rewrite(target, header, payload, reseal=True)
    store, components = _store_for(runs, run_id)
    reads = _RecordedReads()
    store.begin_run(components, earth_orientation_reads=reads, compiled_calls=lambda: 0)
    assert 424242 in reads.added["polar_motion"]


@pytest.mark.parametrize("called", [False, True])
def test_the_compiled_kernel_flag_of_a_block_is_restored(interrupted, called):
    _, _, runs, run_id = interrupted
    blocks = _blocks(runs, run_id)
    for path in blocks:
        header, payload, _ = _parts(path)
        header["compiled_kernel_called"] = False
        _rewrite(path, header, payload, reseal=True)
    if called:
        header, payload, _ = _parts(blocks[-1])
        header["compiled_kernel_called"] = True
        _rewrite(blocks[-1], header, payload, reseal=True)
    store, components = _store_for(runs, run_id)
    store.begin_run(
        components, earth_orientation_reads=_RecordedReads(), compiled_calls=lambda: 0
    )
    assert store.restored_kernel_called is called


def test_a_checkpoint_of_the_earlier_layout_is_refused(interrupted):
    """No backward compatibility: a v1 identity names ``checkpoint_format``."""
    import json

    tmp_path, mapping, runs, run_id = interrupted
    path = runs / f"{run_id}.partial" / "identity.json"
    stored = json.loads(path.read_text())
    stored["components"]["checkpoint_format"] = "radiosim.run-checkpoint.v1"
    path.write_text(json.dumps(stored))
    assert _refused_components(tmp_path, runs, run_id, mapping) == (
        "checkpoint_format",
    )
