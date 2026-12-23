"""Checkpoint identity and damage refusals (row J2).

Every input that enters a result is one identity component; a resume whose
component differs is refused with :class:`CheckpointMismatchError` naming it,
and nothing is reused or recomputed.  A named checkpoint file that does not
verify is refused with :class:`CheckpointDamagedError`; a ``.tmp`` sibling (a
write that never completed) is ignored.
"""

from __future__ import annotations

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
        (_flip_last_payload_byte, "payload SHA-256"),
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
