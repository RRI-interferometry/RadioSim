"""Tests for the whole-``SkyModel`` strategy boundary.

Adding ``MModeSimulator.calculate_visibilities(SourceArrays, ...)`` to the
existing registry would be *false architecture*:
``VisibilitySimulator.calculate_visibilities`` accepts ``SourceArrays``,
``Simulator.run()`` always calls ``core.hybrid.solve_sky`` itself, and
``solve_sky`` dispatches point sources through the registered object while
calling ``calculate_visibility_healpix`` directly -- so HEALPix and hybrid runs
would bypass the registered strategy entirely.

The boundary is therefore one immutable ``SkySolveRequest`` and one
``SkySolveOutcome`` at the **whole ``SkyModel``** level.
``RIMESimulator.solve(request)`` is a thin wrapper around the maintained
point/HEALPix/hybrid path whose arithmetic, component order, source reduction,
result bytes and fingerprints are unchanged; ``MModeSimulator.solve(request)``
consumes the same whole request and never calls the direct kernels. The standing
invariant stays exact::

    accepted values of execution.simulator == simulator registry keys

and that set is ``{"rime", "mmode"}``.

Capability truth is a property of the solver: ``MModeSimulator``
``supports_gpu`` is ``False`` without an independently accepted exact-solver
accelerator record, and its request validator rejects any sky with non-zero
Q, U or V using ``mmode_m1_scalar_only``.

The three Stokes rejection cases are
``test_mmode_m1_rejects_nonzero_stokes[Q]``, ``[U]`` and ``[V]``; each sets one
named Stokes value to binary64 one and requires
``radiosim.io.config_resolution.UnsupportedConfigError``, issue
``mmode_m1_scalar_only``, and the exact message. Imports are function-local so
each node reports its own outcome.
"""

from __future__ import annotations

import pytest

#: The registry, which is also the accepted config value set.
EXPECTED_REGISTRY_KEYS: frozenset[str] = frozenset({"mmode", "rime"})

#: Exact ``mmode_m1_scalar_only`` message.
MMODE_M1_SCALAR_ONLY_MESSAGE = (
    "The m-mode scalar solver accepts Stokes I only; non-zero Q, U, or V "
    "requires full-Stokes support."
)
MMODE_M1_SCALAR_ONLY_CODE = "mmode_m1_scalar_only"

#: Exact ``mmode_point_morphology_malformed`` message.
MMODE_POINT_MORPHOLOGY_MALFORMED_MESSAGE = (
    "execution.simulator='mmode' refuses a malformed point-source shape: a "
    "positive minor axis with a zero major axis, a negative axis, or a "
    "non-finite axis is neither a point nor a Gaussian; correct the shape."
)
MMODE_POINT_MORPHOLOGY_MALFORMED_CODE = "mmode_point_morphology_malformed"


# --- registry control ------------------------------------------------------------


def test_the_registry_resolves_the_maintained_rime_strategy_today() -> None:
    """Direct RIME stays a maintained strategy, and is resolvable.

    The tests below assert something about a *second* registry entry. This
    control proves the registry surface itself works, so a failure there is
    about ``mmode`` and nothing else.
    """
    from typing import get_args

    from radiosim.io.config import ExecutionConfig
    from radiosim.simulator import _SIMULATORS, get_simulator, get_simulator_names

    accepted = set(get_args(ExecutionConfig.model_fields["simulator"].annotation))
    assert accepted == set(_SIMULATORS) == set(get_simulator_names())
    assert "rime" in accepted

    simulator = get_simulator("rime")
    assert simulator.name == "rime"
    assert simulator.supports_polarization is True
    # Measured end to end on one NVIDIA GPU (docs/user_guide/backends.rst).
    assert simulator.supports_gpu is True

    with pytest.raises(ValueError):
        get_simulator("definitely-not-registered")


# --- strategy boundary tests ------------------------------------------------


def test_the_whole_skymodel_request_and_outcome_types_exist() -> None:
    """One immutable request and one outcome at the whole-sky boundary."""
    import dataclasses

    from radiosim.simulator.base import SkySolveOutcome, SkySolveRequest

    for candidate in (SkySolveRequest, SkySolveOutcome):
        assert dataclasses.is_dataclass(candidate)
        assert candidate.__dataclass_params__.frozen is True

    fields = {field.name for field in dataclasses.fields(SkySolveRequest)}
    assert {
        "sky_model",
        "source_arrays",
        "instrument",
        "beam_system",
        "location",
        "time_grid",
        "frequencies",
        "receptors",
        "jones",
        "backend",
        "worker_policy",
    } <= fields


def test_the_registry_keys_equal_the_accepted_execution_simulator_values() -> None:
    """Standing invariant: the registry holds exactly the accepted values."""
    from typing import get_args

    from radiosim.io.config import ExecutionConfig
    from radiosim.simulator import _SIMULATORS, get_simulator_names

    accepted = set(get_args(ExecutionConfig.model_fields["simulator"].annotation))

    assert accepted == set(_SIMULATORS)
    assert accepted == set(get_simulator_names())
    assert accepted == set(EXPECTED_REGISTRY_KEYS)


def test_rime_simulator_exposes_the_whole_skymodel_solve_wrapper() -> None:
    """``RIMESimulator.solve(request)`` wraps the maintained path."""
    import inspect

    from radiosim.simulator.rime import RIMESimulator

    solve = getattr(RIMESimulator, "solve", None)
    assert callable(solve), "RIMESimulator.solve(request) is absent"
    signature = inspect.signature(solve)
    assert list(signature.parameters) == ["self", "request"]


def test_mmode_simulator_resolves_from_the_registry() -> None:
    """The high-level API calls only the selected registered strategy."""
    from radiosim.simulator import get_simulator

    simulator = get_simulator("mmode")

    assert simulator.name == "mmode"
    assert callable(getattr(simulator, "solve", None))


def test_mmode_simulator_does_not_claim_gpu_support() -> None:
    """No end-to-end accelerator record exists, so the flag is False."""
    from radiosim.simulator import MModeSimulator

    assert MModeSimulator.supports_gpu is False
    assert MModeSimulator().transform_execution_policy == (
        "host_harmonics_backend_native_dense_v1"
    )


@pytest.mark.parametrize("stokes_field", ["Q", "U", "V"])
def test_mmode_m1_rejects_nonzero_stokes(stokes_field: str) -> None:
    """One binary64 one in Q, U or V is ``mmode_m1_scalar_only``.

    The exception class, the issue code, and the exact message are fixed, so an
    inherited-base answer here fails rather than quietly widening the accepted
    payload.
    """
    from radiosim.io.config_resolution import UnsupportedConfigError
    from radiosim.simulator import MModeSimulator

    simulator = MModeSimulator()
    stokes = {"I": 1.0, "Q": 0.0, "U": 0.0, "V": 0.0}
    stokes[stokes_field] = 1.0

    with pytest.raises(UnsupportedConfigError) as excinfo:
        simulator.validate_scalar_sky_payload(stokes)

    issues = [
        issue
        for issue in excinfo.value.issues
        if issue.code == MMODE_M1_SCALAR_ONLY_CODE
    ]
    assert issues
    assert issues[0].message == MMODE_M1_SCALAR_ONLY_MESSAGE


def test_mmode_accepts_gaussian_and_rejects_malformed_point_morphology() -> None:
    """A Gaussian is integrated as a cloud; a malformed shape is refused."""
    from radiosim.io.config_resolution import UnsupportedConfigError
    from radiosim.simulator import MModeSimulator

    simulator = MModeSimulator()
    simulator.validate_point_morphology(
        major_arcsec=120.0, minor_arcsec=60.0, pa_deg=30.0
    )

    with pytest.raises(UnsupportedConfigError) as excinfo:
        simulator.validate_point_morphology(
            major_arcsec=0.0, minor_arcsec=60.0, pa_deg=30.0
        )

    issues = [
        issue
        for issue in excinfo.value.issues
        if issue.code == MMODE_POINT_MORPHOLOGY_MALFORMED_CODE
    ]
    assert issues
    assert issues[0].message == MMODE_POINT_MORPHOLOGY_MALFORMED_MESSAGE
