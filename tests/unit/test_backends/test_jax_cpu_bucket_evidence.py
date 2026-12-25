"""PERF-001 source-bucket evidence on JAX-CPU, through the real solvers (row P2).

JAX on a CPU pads the source axis to quarter octaves, which differ from powers
of two only above 8 sources. ``pixi run bench`` uses no count above 8, so these
tests run both harness functions over counts that tell the two rules apart:
the harness must predict what the solvers really schedule, from the same code.
"""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import pytest

import radiosim.core.visibility as point_visibility
from radiosim.backends import get_backend
from radiosim.benchmarks import (
    BenchmarkRecordError,
    measure_perf001_solver_memory_pair,
    measure_perf001_solver_retracing_pair,
)
from radiosim.core.visibility import _calculate_visibility
from radiosim.core.visibility_healpix import _calculate_visibility_healpix
from tests.fixtures.configs import backend_execution
from tests.performance.test_backend_benchmarks import (
    _perf001_logical_arrays,
    _perf001_measurement_test_provenance,
    _Perf001AllVisibleSkyCoord,
    _Perf001HealpixPayload,
)
from tests.unit.test_backends import test_backend_parity as parity

LOGICAL_COUNTS = (0, 3, 9, 100, 8, 0, 3, 9, 100, 8)
QUARTER_OCTAVE_COUNTS = (0, 4, 10, 112, 8, 0, 4, 10, 112, 8)


@pytest.mark.parametrize("solver", ["point", "healpix"])
def test_jax_cpu_bucket_evidence_follows_the_quarter_octave_solvers(
    tmp_path, monkeypatch, solver: str
) -> None:
    monkeypatch.setattr(point_visibility, "SkyCoord", _Perf001AllVisibleSkyCoord)
    instrument, beam_system, receptors = parity._solver_components(tmp_path)
    backend = get_backend("jax", device="cpu")
    frequencies = parity.FREQUENCIES[:1].copy()
    if solver == "point":
        fixtures = {
            count: parity._point_sources(
                polarized=count > 0,
                gaussian=True,
                n_sources=count,
                per_channel=False,
            )
            for count in sorted(set(LOGICAL_COUNTS))
        }
    else:
        fixtures = {
            count: _Perf001HealpixPayload(count)
            for count in sorted(set(LOGICAL_COUNTS))
        }
    common = {
        "instrument": instrument,
        "beam_system": beam_system,
        "location": parity.LOCATION,
        "time_grid": parity.SINGLE_TIME_GRID,
        "frequencies": frequencies,
        **backend_execution(backend),
        "receptors": receptors,
    }

    def run_count(policy: str, count: int) -> object:
        if solver == "point":
            return _calculate_visibility(
                source_arrays=fixtures[count],
                gaussian_source_model="flat_envelope",
                **common,
                _source_bucket_policy=policy,
            )
        return _calculate_visibility_healpix(
            sky_model=SimpleNamespace(
                healpix=fixtures[count],
                has_polarized_healpix_maps=True,
                brightness_conversion="rayleigh-jeans",
                polarization_brightness_conversion="rayleigh-jeans",
                coherent_brightness_conversion=False,
                model_name=f"p2-{count}-pixel",
            ),
            include_polarization=True,
            **common,
            _source_bucket_policy=policy,
            pixel_measure="catalogue_flux",
        )

    manifest = {
        "schema_version": "radiosim.perf001.fixture.p2_quarter_octave.v1",
        "solver": solver,
        "logical_source_counts": list(LOGICAL_COUNTS),
    }
    logical_inputs = (
        ("baseline_vectors_enu_m", instrument.baseline_vectors_enu_m),
        ("frequencies_hz", frequencies),
        *_perf001_logical_arrays(fixtures),
    )
    provenance = _perf001_measurement_test_provenance()
    retrace_reference, retrace_production = measure_perf001_solver_retracing_pair(
        backend,
        provenance=provenance,
        solver=solver,
        logical_source_counts=LOGICAL_COUNTS,
        fixture_manifest=manifest,
        logical_inputs=logical_inputs,
        run_solver_step=lambda policy, index: run_count(policy, LOGICAL_COUNTS[index]),
        comparison_id=f"p2-{solver}-retrace",
    )
    memory_reference, memory_production = measure_perf001_solver_memory_pair(
        backend,
        provenance=provenance,
        solver=solver,
        logical_n_baselines=len(instrument.selected_pairs),
        logical_source_counts=(100,),
        n_times=1,
        n_frequencies=1,
        fixture_manifest={**manifest, "logical_source_counts": [100]},
        logical_inputs=(
            ("baseline_vectors_enu_m", instrument.baseline_vectors_enu_m),
            ("frequencies_hz", frequencies),
            *_perf001_logical_arrays({100: fixtures[100]}),
        ),
        run_solver=lambda policy: run_count(policy, 100),
        comparison_id=f"p2-{solver}-memory",
    )

    assert retrace_reference.kernel_source_counts == LOGICAL_COUNTS
    assert retrace_production.kernel_source_counts == QUARTER_OCTAVE_COUNTS
    assert retrace_production.bucket_policy == "quarter_octave_compiled_v1"
    assert retrace_reference.bucket_policy == "identity_reference_v1"
    assert memory_reference.kernel_source_counts == (100,)
    assert memory_production.kernel_source_counts == (112,)
    assert memory_production.bucket_policy == "quarter_octave_compiled_v1"
    assert memory_production.target_kernel_pairs == 65_536
    assert memory_reference.target_kernel_pairs == 65_536
    # The records hold the pairing themselves: quarter octaves with 65536,
    # powers of two with 131072, and counts that follow the named rule.
    with pytest.raises(BenchmarkRecordError, match="paired with 65536"):
        dataclasses.replace(memory_production, target_kernel_pairs=131_072)
    with pytest.raises(BenchmarkRecordError, match="bucket policy"):
        dataclasses.replace(
            retrace_production,
            bucket_policy="pow2_compiled_v1",
            context=dataclasses.replace(
                retrace_production.context, policy_id="pow2_compiled_v1"
            ),
        )


@pytest.mark.parametrize("solver", ["point", "healpix"])
def test_public_solvers_schedule_quarter_octaves_on_jax_cpu(
    tmp_path, monkeypatch, solver: str
) -> None:
    """The public wrappers, not only the harness, pad 100 sources to 112.

    A solver that resolved ``production`` to powers of two on JAX-CPU would
    schedule 128 and still pass every harness test, which names its policies.
    """
    import radiosim.core.source_bucketing as source_bucketing
    import radiosim.core.visibility_healpix as healpix_visibility
    from radiosim.core.visibility import calculate_visibility
    from radiosim.core.visibility_healpix import calculate_visibility_healpix

    monkeypatch.setattr(point_visibility, "SkyCoord", _Perf001AllVisibleSkyCoord)
    module = point_visibility if solver == "point" else healpix_visibility
    scheduled: list[tuple[str, int, int]] = []

    def recording_resolve(logical_count: int, **kwargs: object):
        plan = source_bucketing._resolve_source_bucket(logical_count, **kwargs)
        scheduled.append((str(kwargs["policy"]), logical_count, plan.kernel_count))
        return plan

    monkeypatch.setattr(module, "_resolve_source_bucket", recording_resolve)
    instrument, beam_system, receptors = parity._solver_components(tmp_path)
    backend = get_backend("jax", device="cpu")
    common = {
        "instrument": instrument,
        "beam_system": beam_system,
        "location": parity.LOCATION,
        "time_grid": parity.SINGLE_TIME_GRID,
        "frequencies": parity.FREQUENCIES[:1].copy(),
        **backend_execution(backend),
        "receptors": receptors,
    }
    if solver == "point":
        calculate_visibility(
            source_arrays=parity._point_sources(
                polarized=True, gaussian=True, n_sources=100, per_channel=False
            ),
            gaussian_source_model="flat_envelope",
            **common,
        )
    else:
        calculate_visibility_healpix(
            sky_model=SimpleNamespace(
                healpix=_Perf001HealpixPayload(100),
                has_polarized_healpix_maps=True,
                brightness_conversion="rayleigh-jeans",
                polarization_brightness_conversion="rayleigh-jeans",
                coherent_brightness_conversion=False,
                model_name="p2-public-100-pixel",
            ),
            include_polarization=True,
            **common,
            pixel_measure="catalogue_flux",
        )

    assert scheduled == [("quarter_octave_compiled_v1", 100, 112)]
