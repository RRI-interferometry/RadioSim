r"""Tests for the m-mode backend contract.

The backend split is deliberately narrow:

    NumPy is the scientific reference.  Astropy frame work, IERS mapping, beam
    sampling, HEALPix geometry, and scalar/spin harmonic transforms are host-side
    NumPy work for every backend.  JAX and Dask may execute **only** the dense
    per-``m`` contractions and time synthesis.

That split is recorded as ``host_harmonics_backend_native_dense_v1`` and is
explicitly *not* an end-to-end accelerator claim: ``MModeSimulator.supports_gpu``
stays ``False`` without an independently accepted exact-solver accelerator
record. This module therefore checks *behavioural parity*, never speed.

The predicates are fixed and may not be widened to admit a backend:

* complex128 -- ``rtol = 1e-12``, ``atol = 1e-12 * max(1, max(abs(reference)))``;
* complex64 -- a *separately named* row at ``rtol = 5e-5``,
  ``atol = 5e-6 * max(1, max(abs(reference)))``, which is a new low-precision
  contract and cannot replace the complex128 row.

Complex128 on JAX requires x64 and must fail *explicitly* if it is unavailable
rather than silently demoting to complex64 -- a silent demotion would turn the
complex128 row into the low-precision row without saying so.

``execution.solver.workers`` owns independent frequency-block construction and is
clamped to the frequency count; blocks are assembled in canonical frequency
order, so one worker and many workers must meet the same predicate.

The code under test is ``radiosim.core.mmode.solver``; imports are
function-local so each node reports its own outcome.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

#: Fixed complex128 acceptance predicate.
COMPLEX128_RTOL = 1e-12
COMPLEX128_ATOL_FACTOR = 1e-12

#: Separately named complex64 row.  It never replaces the row above.
COMPLEX64_RTOL = 5e-5
COMPLEX64_ATOL_FACTOR = 5e-6

#: Recorded transform-execution policy literal.
MMODE_EXECUTION_POLICY = "host_harmonics_backend_native_dense_v1"

#: The backends admitted for the dense work, NumPy first.
BACKEND_NAMES: tuple[str, ...] = ("numpy", "jax", "dask")
#: Construction options per backend; Dask requires its chunking choice and
#: ``whole_array`` keeps one chunk per array, the NumPy-identical setting.
BACKEND_OPTIONS: dict[str, dict[str, str]] = {
    "dask": {"chunks": "whole_array"},
    "jax": {"device": "cpu"},
}

#: Science field order.
FIELD_ORDER: tuple[str, ...] = ("I", "+2", "-2", "V")

N_BASELINE = 3
N_FREQUENCY = 4
N_PACKED = 11
N_SIGNED_M = 5


# --- helpers ------------------------------------------------------------------


def _blocks(dtype: str = "complex128") -> tuple[np.ndarray, np.ndarray]:
    """A deterministic transfer/sky block pair for the dense per-``m`` product."""
    rng = np.random.default_rng(20260823)
    transfer = (
        rng.normal(size=(N_BASELINE, N_FREQUENCY, 4, len(FIELD_ORDER), N_PACKED))
        + 1j * rng.normal(size=(N_BASELINE, N_FREQUENCY, 4, len(FIELD_ORDER), N_PACKED))
    ).astype(dtype)
    sky = (
        rng.normal(size=(N_FREQUENCY, len(FIELD_ORDER), N_PACKED))
        + 1j * rng.normal(size=(N_FREQUENCY, len(FIELD_ORDER), N_PACKED))
    ).astype(dtype)
    return (transfer, sky)


def _assert_within(
    candidate: np.ndarray,
    reference: np.ndarray,
    *,
    rtol: float,
    atol_factor: float,
    label: str,
) -> None:
    """Assert the scale-aware predicate, recomputed here from its definition."""
    scale = max(1.0, float(np.max(np.abs(reference))))
    atol = atol_factor * scale
    deviation = np.abs(candidate - reference)
    assert bool(np.all(deviation <= atol + rtol * np.abs(reference))), (
        f"{label}: max deviation {float(np.max(deviation))!r} exceeds {atol!r}"
    )


# --- backend control ------------------------------------------------------------


def test_the_three_backends_and_the_section_9_predicate_hold_today() -> None:
    """All three backends resolve and meet the predicate.

    The split is that JAX and Dask may execute only the dense work.  The
    dense work itself -- a complex128 contraction over the packed axis -- already
    agrees across the three backends to well inside ``rtol = 1e-12``, so a
    failure below is in the m-mode entry points that route through them, not a
    broken backend or an unattainable tolerance.

    The two claims that are forbidden are pinned negatively here: the recorded
    policy literal is not an accelerator claim, and ``supports_gpu`` is ``False``.
    """
    from radiosim.backends import get_backend, list_backends
    from radiosim.simulator import MModeSimulator

    available = list_backends()
    for name in BACKEND_NAMES:
        assert available.get(name) is True, name

    transfer, sky = _blocks()
    subscripts = "bfcxp,fxp->bfc"
    reference = np.einsum(subscripts, transfer, sky, optimize=True)
    for name in BACKEND_NAMES:
        backend = get_backend(name, **BACKEND_OPTIONS.get(name, {}))
        candidate = np.asarray(
            backend.to_numpy(
                backend.xp.einsum(
                    subscripts,
                    backend.asarray(transfer),
                    backend.asarray(sky),
                )
            )
        )
        _assert_within(
            candidate,
            reference,
            rtol=COMPLEX128_RTOL,
            atol_factor=COMPLEX128_ATOL_FACTOR,
            label=name,
        )

    assert MModeSimulator.supports_gpu is False
    assert MModeSimulator().transform_execution_policy == MMODE_EXECUTION_POLICY


# --- backend parity tests ----------------------------------------------------


def test_the_per_m_contraction_meets_the_complex128_predicate_on_every_backend() -> (
    None
):
    """The dense per-``m`` contraction, NumPy as the reference."""
    from radiosim.backends import get_backend
    from radiosim.core.mmode.solver import contract_per_m_block

    transfer, sky = _blocks()
    reference = np.asarray(
        contract_per_m_block(
            transfer_block=transfer,
            sky_block=sky,
            field_order=FIELD_ORDER,
            backend=get_backend("numpy"),
        )
    )
    assert reference.dtype == np.complex128
    assert reference.shape == (N_BASELINE, N_FREQUENCY, 4)

    for name in ("jax", "dask"):
        candidate = np.asarray(
            contract_per_m_block(
                transfer_block=transfer,
                sky_block=sky,
                field_order=FIELD_ORDER,
                backend=get_backend(name, **BACKEND_OPTIONS.get(name, {})),
            )
        )
        _assert_within(
            candidate,
            reference,
            rtol=COMPLEX128_RTOL,
            atol_factor=COMPLEX128_ATOL_FACTOR,
            label=name,
        )


def test_the_dense_stages_run_compiled_on_jax_and_retrace_once_per_shape(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Row M1: on a compiling backend both dense stages run as compiled leaves.

    The packed axis is padded to one width, so every signed ``m`` of a solve
    shares one executable: a whole solve traces each leaf once, and a second
    solve of the same shapes traces nothing.  NumPy stays the reference and its
    route is the per-channel one, bit for bit as before.
    """
    from radiosim.backends import get_backend
    from radiosim.core.mmode import solver
    from radiosim.core.mmode.harmonics import polarized_packed_block_table
    from radiosim.core.mmode.time import build_canonical_era_grid

    lmax, baselines, channels = 12, 3, 2
    grid = build_canonical_era_grid(
        sidereal_samples=2 * lmax + 17,
        integration_fraction=1.0,
        start_time="2025-01-01T00:00:00",
    )
    table = polarized_packed_block_table(lmax=lmax, mmax=lmax - 1)
    rng = np.random.default_rng(7)
    packed = table.packed_value_count
    transfer = rng.normal(size=(baselines, channels, 4, packed)) + 1j * rng.normal(
        size=(baselines, channels, 4, packed)
    )
    sky = rng.normal(size=(channels, packed)) + 1j * rng.normal(size=(channels, packed))
    arguments = {"grid": grid, "table": table, "transfer": transfer, "sky": sky}
    reference = solver.contract_and_synthesize(
        **arguments, mmax=lmax - 1, backend=get_backend("numpy")
    )
    jax_backend = get_backend("jax", device="cpu")
    routed = {"block": 0, "synthesis": 0}
    for stage, getter in (
        ("block", solver._dense_block_leaf),  # pyright: ignore[reportPrivateUsage]
        ("synthesis", solver._dense_synthesis_leaf),  # pyright: ignore[reportPrivateUsage]
    ):

        def spy(backend: Any, stage: str = stage, getter: Any = getter) -> Any:
            routed[stage] += 1
            return getter(backend)

        monkeypatch.setattr(solver, f"_dense_{stage}_leaf", spy)
    traces = solver.dense_traces()
    first = solver.contract_and_synthesize(
        **arguments, mmax=lmax - 1, backend=jax_backend
    )
    # One trace per leaf at most (none if an earlier test traced these shapes),
    # and the compiled route for every signed m and for the synthesis.
    assert solver.dense_traces() - traces <= 2
    assert routed == {"block": 2 * (lmax - 1) + 1, "synthesis": 1}
    # Each compiled call is counted by the backend that made it, which is what
    # a result's ``compilation_used`` reads.
    calls = jax_backend.compiled_calls
    _ = solver.contract_and_synthesize(**arguments, mmax=lmax - 1, backend=jax_backend)
    assert jax_backend.compiled_calls - calls == (2 * (lmax - 1) + 1) + 1
    traces = solver.dense_traces()
    second = solver.contract_and_synthesize(
        **arguments, mmax=lmax - 1, backend=jax_backend
    )
    assert solver.dense_traces() == traces
    assert np.array_equal(first, second)
    _assert_within(
        first,
        reference,
        rtol=COMPLEX128_RTOL,
        atol_factor=COMPLEX128_ATOL_FACTOR,
        label="jax compiled",
    )


def test_the_time_synthesis_meets_the_complex128_predicate_on_every_backend() -> None:
    """``V_k = sum_m w_m v_m exp(+i 2 pi m u_k)`` on each backend.

    The exposure ``sinc`` is a diagonal ``w_m`` factor rather than a spectral
    taper, and the turns ``u_k`` come from the retained exact-turn grid; a
    backend may execute this sum but may not regenerate the topology from ``k``,
    ``N``, radians, or ``tau``.
    """
    from radiosim.backends import get_backend
    from radiosim.core.mmode.solver import synthesize_time_series

    rng = np.random.default_rng(20260824)
    modes = (
        rng.normal(size=(N_BASELINE, N_FREQUENCY, 4, N_SIGNED_M))
        + 1j * rng.normal(size=(N_BASELINE, N_FREQUENCY, 4, N_SIGNED_M))
    ).astype(np.complex128)
    samples = 2 * N_SIGNED_M + 1
    turns = [f"{index}/{samples}" for index in range(samples)]

    reference = np.asarray(
        synthesize_time_series(
            mode_cube=modes, era_turns=turns, backend=get_backend("numpy")
        )
    )
    assert reference.shape == (samples, N_BASELINE, N_FREQUENCY, 4)

    for name in ("jax", "dask"):
        candidate = np.asarray(
            synthesize_time_series(
                mode_cube=modes,
                era_turns=turns,
                backend=get_backend(name, **BACKEND_OPTIONS.get(name, {})),
            )
        )
        _assert_within(
            candidate,
            reference,
            rtol=COMPLEX128_RTOL,
            atol_factor=COMPLEX128_ATOL_FACTOR,
            label=name,
        )


def test_the_named_complex64_row_uses_its_own_wider_predicate() -> None:
    """Complex64 is a separate row and never replaces the acceptance row.

    The wider tolerance applies only to the separately named low-precision
    contract, so the same complex64 result is required to *fail* the complex128
    acceptance predicate: if it passed, the two rows would be indistinguishable
    and the wider tolerance would have silently become the acceptance one.
    """
    from radiosim.backends import get_backend
    from radiosim.core.mmode.solver import contract_per_m_block

    transfer, sky = _blocks()
    reference = np.asarray(
        contract_per_m_block(
            transfer_block=transfer,
            sky_block=sky,
            field_order=FIELD_ORDER,
            backend=get_backend("numpy"),
        )
    )
    low = np.asarray(
        contract_per_m_block(
            transfer_block=transfer.astype("complex64"),
            sky_block=sky.astype("complex64"),
            field_order=FIELD_ORDER,
            backend=get_backend("numpy"),
            accumulation_dtype="complex64",
        )
    )
    assert low.dtype == np.complex64

    _assert_within(
        low.astype(np.complex128),
        reference,
        rtol=COMPLEX64_RTOL,
        atol_factor=COMPLEX64_ATOL_FACTOR,
        label="complex64",
    )
    scale = max(1.0, float(np.max(np.abs(reference))))
    deviation = np.abs(low.astype(np.complex128) - reference)
    assert bool(
        np.any(
            deviation
            > COMPLEX128_ATOL_FACTOR * scale + COMPLEX128_RTOL * np.abs(reference)
        )
    ), "a complex64 row that passes the complex128 predicate is not a separate row"


def test_the_worker_count_never_changes_the_contracted_result() -> None:
    """Workers own independent frequency blocks, in canonical order.

    ``workers`` is clamped to the frequency count, and blocks are assembled in
    canonical frequency order, so one worker and many workers meet the same
    predicate -- bit-identically, since the same values are summed in the same
    order rather than merely to within a tolerance.
    """
    from radiosim.backends import get_backend
    from radiosim.core.mmode.solver import contract_per_m_block

    transfer, sky = _blocks()
    backend = get_backend("numpy")
    reference = np.asarray(
        contract_per_m_block(
            transfer_block=transfer,
            sky_block=sky,
            field_order=FIELD_ORDER,
            backend=backend,
            workers=1,
        )
    )
    for workers in (2, 4, 64):
        candidate = np.asarray(
            contract_per_m_block(
                transfer_block=transfer,
                sky_block=sky,
                field_order=FIELD_ORDER,
                backend=backend,
                workers=workers,
            )
        )
        assert np.array_equal(candidate, reference), workers


def test_complex128_on_jax_requires_x64_and_fails_explicitly() -> None:
    """ "Complex128 JAX requires x64 and fails explicitly if unavailable".

    The failure has to be explicit because the silent alternative -- demoting to
    complex64 -- would substitute the separately named low-precision contract for
    the complex128 acceptance row without any record that it happened.
    """
    from radiosim.core.mmode.solver import require_backend_complex128

    resolved = require_backend_complex128("jax")
    assert resolved.dtype_name == "complex128"
    assert resolved.x64_enabled is True

    raised = None
    try:
        require_backend_complex128("jax", x64_enabled=False)
    except RuntimeError as error:  # pragma: no cover - the failure path
        raised = error
    assert raised is not None, (
        "complex128 on JAX without x64 is an explicit failure, never a demotion"
    )
    assert "x64" in str(raised)
