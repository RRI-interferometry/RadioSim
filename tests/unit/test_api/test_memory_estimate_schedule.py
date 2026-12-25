"""``Simulator.get_memory_estimate`` reports what the solver schedules (row P2).

The estimate takes the source count and the leaf size from the solvers' own
rules (``production_kernel_source_count``, and the backend's blocks and leaf
pair target) rather than restating them: JAX on a CPU pads 100 sources to 112
and aims at 65536 triples a leaf, NumPy keeps 100 sources and cuts a leaf at
4096. The count is the whole sky padded; where the horizon cuts sources the
solver's blocks can differ from the estimate's.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from radiosim import Simulator
from tests.fixtures.configs import valid_config_mapping


def _simulator(tmp_path: Path, backend: str) -> Simulator:
    mapping = valid_config_mapping(
        tmp_path,
        sky_sources=[
            {
                "kind": "test_sources",
                "representation": "point_sources",
                "num_sources": 100,
                "distribution": "uniform",
                "seed": 1,
            }
        ],
    )
    mapping["execution"]["backend"] = backend
    if backend == "jax":
        mapping["execution"]["jax"] = {"device": "cpu"}
    simulator = Simulator.from_mapping(mapping, base_dir=tmp_path)
    simulator.setup()
    return simulator


@pytest.mark.parametrize(
    ("backend", "kernel_n_sources", "target_kernel_pairs"),
    [("numpy", 100, 4_096), ("jax", 112, 65_536)],
)
def test_estimate_reports_the_solvers_source_count_and_call_size(
    tmp_path: Path, backend: str, kernel_n_sources: int, target_kernel_pairs: int
) -> None:
    if backend == "jax":
        pytest.importorskip("jax")
    details = _simulator(tmp_path, backend).get_memory_estimate()["details"]

    assert details["logical_n_sources"] == 100
    assert details["kernel_n_sources"] == kernel_n_sources
    assert details["target_kernel_pairs"] == target_kernel_pairs
    assert details["max_kernel_pair_count"] <= target_kernel_pairs
