"""Provenance labels record what the run did, not what it could have done.

* ``compilation_used`` is true only when the compiled contraction kernel was
  called during the solve; a JAX run whose sources never rise calls none.
* The RIME memory estimate sizes each array at the dtype the run's precision
  gives its role, with the phase path at ``complex128`` under every preset.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from radiosim.api import Simulator
from radiosim.backends import get_backend
from radiosim.core.precision import PrecisionConfig
from radiosim.simulator.rime import RIMESimulator
from tests.fixtures.configs import valid_config_mapping

#: Site latitude of ``valid_config_mapping`` (degrees).
_SITE_LATITUDE_DEG = -30.72152


def _mapping(tmp_path: Path, *, dec_deg: float) -> dict[str, object]:
    mapping = valid_config_mapping(
        tmp_path,
        obs_time={
            "start_time": "2025-01-01T00:00:00",
            "duration_seconds": 2.5,
            "time_step_seconds": 1.0,
            "exposure_rule": "full_cadence",
        },
        frequency={
            "mode": "explicit",
            "channel_frequencies_hz": [100e6, 101.5e6],
            "channel_widths_hz": [1e6, 0.5e6],
        },
        sky_model={
            "sources": [
                {
                    "kind": "test_sources",
                    "num_sources": 3,
                    "seed": 17,
                    "dec_deg": dec_deg,
                    "dec_range_deg": 1.0,
                }
            ]
        },
        visibility={"sky_representation": "point_sources"},
    )
    execution = mapping["execution"]
    assert isinstance(execution, dict)
    execution["backend"] = "jax"
    execution["jax"] = {"device": "cpu"}
    return mapping


@pytest.mark.parametrize(
    ("dec_deg", "expected"),
    [(-30.0, True), (85.0, False)],
    ids=["sources-overhead", "sources-never-rise"],
)
def test_compilation_used_records_a_kernel_call_not_the_capability(
    tmp_path: Path, dec_deg: float, expected: bool
) -> None:
    pytest.importorskip("jax")
    # Highest altitude a declination reaches at this latitude; a source within
    # half a degree of dec_deg never rises when the bound is below zero.
    max_altitude_deg = 90.0 - (abs(dec_deg - _SITE_LATITUDE_DEG) - 0.5)
    assert (max_altitude_deg > 0.0) is expected

    simulator = Simulator.from_mapping(
        _mapping(tmp_path, dec_deg=dec_deg), base_dir=tmp_path
    )
    result = simulator.run(progress=False)

    assert result.backend.requested_backend == "jax"
    assert result.backend.compilation_used is expected


def test_jax_compile_counts_calls_not_compilations() -> None:
    pytest.importorskip("jax")
    backend = get_backend("jax", device="cpu")
    before = backend.compiled_calls  # type: ignore[attr-defined]

    compiled = backend.compile(lambda x: x + 1.0)
    assert backend.compiled_calls == before  # type: ignore[attr-defined]

    for _ in range(3):
        compiled(backend.asarray([1.0]))
    assert backend.compiled_calls == before + 3  # type: ignore[attr-defined]


@pytest.mark.parametrize("preset", ["single", "mixed", "double"])
def test_rime_memory_estimate_sizes_each_role_at_its_dtype(preset: str) -> None:
    precision = getattr(PrecisionConfig, preset)()
    n_antennas, n_baselines, n_sources, n_frequencies, n_times = 5, 10, 100, 4, 3
    estimate = RIMESimulator().get_memory_estimate(
        n_antennas,
        n_baselines,
        n_sources,
        n_frequencies,
        n_times,
        kernel_n_sources=128,
        precision=precision,
    )

    # Item sizes written out from the preset table, not read back from code.
    output_complex = {"single": 8, "mixed": 8, "double": 16}[preset]
    accumulation_complex = {"single": 8, "mixed": 16, "double": 16}[preset]
    phase_complex = 16  # complex128 under every preset
    breakdown = estimate["breakdown_bytes"]

    assert estimate["output_bytes"] == (
        n_baselines * n_frequencies * n_times * 4 * output_complex
    )
    # All three time steps of this small run are one block.
    n_cells = n_frequencies * n_times
    assert breakdown["caller_jones_inputs"] == (
        2 * n_baselines * n_cells * 128 * 4 * accumulation_complex
    )
    assert breakdown["caller_phase_input"] == (
        n_baselines * n_cells * 128 * phase_complex
    )
    # One batch per antenna and cell, and their stack.
    assert breakdown["beam_patterns"] == (
        2 * n_cells * n_antennas * 128 * 4 * accumulation_complex
    )
    assert estimate["total_bytes"] == (
        estimate["output_bytes"] + sum(breakdown.values())
    )


def test_rime_memory_estimate_without_precision_is_the_double_estimate() -> None:
    args = (5, 10, 100, 4, 3)
    implicit = RIMESimulator().get_memory_estimate(*args)
    explicit = RIMESimulator().get_memory_estimate(
        *args, precision=PrecisionConfig.double()
    )
    assert implicit == explicit
    assert np.int64(implicit["output_bytes"]) == 10 * 4 * 3 * 4 * 16
