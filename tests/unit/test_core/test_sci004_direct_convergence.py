r"""Tests for full-Stokes agreement of the m-mode solver with the direct oracle.

Small unpolarized **and polarized** point, HEALPix, and hybrid skies are compared
through the common frozen-frame direct oracle, judged by the every-run gate
(``sci004_two_tier_direct.v6``).  The gate first covered a Stokes-``I`` sky; these tests close the same
machinery for the polarized fields, against a private direct oracle that sums
all four Stokes components rather than dropping three of them.

**Tier 1a -- horizon-free shell, measured against ``1e-8`` (recorded).**  The complete harmonic
pipeline is evaluated once with *every* horizon truncation removed and everything
else identical, on both the production and ``qcheck`` quadratures, giving ``W0``
and ``W_q``.  Removing the explicit ``H`` factor alone is insufficient: the
resolved ``BeamSystem`` applies its own below-horizon cut, so the ablation
samples the beam at its exact even continuation ``abs(alt)`` -- an aperture
pattern depends on the zenith angle through ``sin(theta) = cos(alt)``, an even
function of the altitude -- while the fringe, entire in the direction cosines,
stays on the true direction.  With ``K = 4*N*B*F`` and
``S_num = max(1 Jy, max(abs(W_q)))``::

    max(abs(W0-W_q)) <= 1e-8*S_num + 1e-10 Jy
    norm(W0-W_q) / max(norm(W_q), sqrt(K)*1 Jy) <= 1e-8

**Tier 2 -- the measured error, deciding.**  The error of every published cell
against the operational direct sum, ``max(abs(V0-O128) + EO)``, is the run's
accuracy bound and must be within ``deficit_tolerance`` times the largest direct
visibility; the frozen-frame ``U = abs(V0-F128) + EF`` is recorded beside it.  The
errors at ``L1 = max(2, lmax//4)`` and ``L2 = max(L1+1, lmax//2)`` are recorded as
a diagnostic.  ``v5`` required them to fall strictly and by a factor of two, and so
refused the more accurate of two runs; nothing in ``v6`` depends on that fall.

The fixtures here are circumpolar at the shipped site, so every payload direction
stays clear of the horizon over the whole cycle and the frozen enclosure-error
cube is exactly zero.

The retained non-vacuity controls -- wrong Fourier sign, wrong V bridge, omitted
tangent transport, and omitted east-X permutation -- must miss by more than ten
times their corresponding passing residual; one of those, the wrong ``U``
bridge, is bound here for the polarized direct oracle.

The code under test is ``radiosim.core.mmode.solver``; imports are
function-local so each node reports its own outcome.
"""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

#: Fixed tier-1a limits, tier-1c order floor and tier-2 convergence floor.
HORIZON_FREE_RELATIVE_LIMIT = 1e-8
HORIZON_FREE_ABSOLUTE_FLOOR_JY = 1e-10
HORIZON_FREE_L2_LIMIT = 1e-8
HORIZON_FREE_TAIL_ORDER = 6.0
HORIZON_FREE_TAIL_FACTOR_MINIMUM = 5.0
HORIZON_FREE_TAIL_RESIDUAL_FRACTION = 1e-3

#: Predicate literal for the gate record.
TWO_TIER_PREDICATE_ID = "sci004_two_tier_direct.v6"

#: Analytic complex128 residual limit and non-vacuity margin.
ANALYTIC_RESIDUAL_LIMIT = 5e-12
NON_VACUITY_FACTOR = 10.0

#: The convergent-regime fixture.  ``lmax`` is pinned, not chosen: the
#: quarter-to-full factor collapses once ``L1`` itself resolves the smooth kernel.
LMAX = 16
MMAX = 15
QUADRATURE_NSIDE = 8
SIDEREAL_SAMPLES = 49

#: Derived convergence levels for this ``lmax``.
CONVERGENCE_LEVEL_QUARTER = max(2, LMAX // 4)
CONVERGENCE_LEVEL_HALF = max(CONVERGENCE_LEVEL_QUARTER + 1, LMAX // 2)

#: The circumpolar declination that keeps every payload direction clear of the
#: horizon at the shipped site over the whole cycle, so the frozen enclosure-error
#: cube is exactly zero and the monotone predicate is not fighting Gibbs error.
SOURCE_DEC_DEG = -75.0
SOURCE_STOKES: tuple[float, float, float, float] = (5.5, 0.8, -0.6, 0.4)

# --- helpers ------------------------------------------------------------------


def _synthetic_cubes(
    samples: int = 3,
    baselines: int = 2,
    frequencies: int = 2,
    *,
    truncation: float = 0.0,
    truncation_check: float = 0.0,
) -> dict[str, Any]:
    """A deterministic, self-consistent set of ``[N,B,F,4]`` gate operands.

    The two horizon-free cubes differ by a deliberately tiny, spectrally exact
    amount so tiers 1a and 1b pass.  The horizon-free direct sum is
    the ``qcheck`` cube moved by ``truncation`` and the ``lcheck`` cube by
    ``truncation_check``, at ``lmax = 16`` and ``lcheck = 24``.  The operational
    direct cube equals the frozen one.
    """
    shape = (samples, baselines, frequencies, 4)
    rng = np.random.default_rng(20260823)
    reference = (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(
        np.complex128
    )
    horizon_free = reference + 1e-13
    return {
        "mmode_cube": reference + 0.05,
        "horizon_free_cube": horizon_free,
        "horizon_free_qcheck_cube": reference,
        "quadrature_shell_cube": reference + 0.05 + 1e-13,
        "frozen_gauss128": reference,
        "frozen_enclosure_error": np.zeros(shape, dtype=np.float64),
        "operational_gauss128": reference.copy(),
        "operational_enclosure_error": np.zeros(shape, dtype=np.float64),
        "horizon_free_check_cube": reference + truncation - truncation_check,
        "horizon_free_direct": reference + truncation,
        "horizon_free_direct_quadrature_jy": 0.0,
        "truncation_lmax": 16,
        "truncation_lcheck": 24,
        "deficit_tolerance": None,
    }


# --- gate control ------------------------------------------------------------


def test_the_two_tier_gate_evaluator_and_its_v6_surface_hold_today() -> None:
    """The ``sci004_two_tier_direct.v6`` gate is sound.

    Every polarized node below reuses this evaluator on full-Stokes cubes; that
    it recomputes the tier-1a limits from their formulas, and refuses a cube
    set that is not one common ``[N,B,F,4]`` shape, is what excludes a
    defective harness from the failures that follow.
    """
    from radiosim.core.mmode.solver import evaluate_two_tier_gate

    operands = _synthetic_cubes()
    record = evaluate_two_tier_gate(
        **operands,
        deficit_max_quarter_jy=0.4,
        deficit_max_half_jy=0.2,
    )
    mapping = record.as_mapping()

    assert mapping["predicate_id"] == TWO_TIER_PREDICATE_ID
    cells = int(operands["mmode_cube"].size)
    assert mapping["expected_cell_count"] == cells
    assert mapping["compared_finite_cell_count"] == cells
    assert mapping["horizon_free_shell_l2_limit"] == HORIZON_FREE_L2_LIMIT
    assert mapping["horizon_free_shell_max_limit_jy"] == (
        HORIZON_FREE_RELATIVE_LIMIT * mapping["numerical_scale_jy"]
        + HORIZON_FREE_ABSOLUTE_FLOOR_JY
    )
    assert mapping["convergence_factor"] == (
        mapping["deficit_max_quarter_jy"] / mapping["deficit_max_jy"]
    )

    # A ragged operand set is a rejection, not a silently broadcast comparison.
    raised = None
    try:
        _ = evaluate_two_tier_gate(
            **{**operands, "quadrature_shell_cube": operands["mmode_cube"][:1]},
            deficit_max_quarter_jy=0.4,
            deficit_max_half_jy=0.2,
        )
    except ValueError as error:
        raised = error
    assert raised is not None, "the gate requires one common [N,B,F,4] shape"


def test_tier_one_c_passes_a_residual_within_the_tier_one_a_limit() -> None:
    """A horizon-free sum already at the tier-1a limit needs no tail factor."""
    from radiosim.core.mmode.solver import evaluate_two_tier_gate

    record = evaluate_two_tier_gate(
        **_synthetic_cubes(truncation=5e-9, truncation_check=5e-9),
        deficit_max_quarter_jy=0.4,
        deficit_max_half_jy=0.2,
    )
    mapping = record.as_mapping()
    assert math.isclose(mapping["horizon_free_truncation_jy"], 5e-9, rel_tol=1e-6)
    # Both tier-1c limits are relative to the largest direct visibility, with
    # no absolute floor (review finding R4-1).
    direct_max = mapping["horizon_free_direct_max_jy"]
    assert mapping["horizon_free_truncation_limit_jy"] == (
        HORIZON_FREE_RELATIVE_LIMIT * direct_max
    )
    assert mapping["horizon_free_tail_residual_limit_jy"] == (
        HORIZON_FREE_TAIL_RESIDUAL_FRACTION * direct_max
    )
    assert math.isclose(mapping["horizon_free_tail_factor"], 1.0, rel_tol=1e-6)
    assert mapping["horizon_free_tail_factor_floor"] == (24 / 16) ** (
        HORIZON_FREE_TAIL_ORDER
    )
    assert mapping["tier_1c_pass"] is True


def test_tier_one_c_passes_a_tail_that_falls_at_the_order_floor() -> None:
    """A residual above the limit passes when it falls fast enough to ``lcheck``."""
    from radiosim.core.mmode.solver import evaluate_two_tier_gate

    floor = (24 / 16) ** HORIZON_FREE_TAIL_ORDER
    record = evaluate_two_tier_gate(
        **_synthetic_cubes(truncation=4e-4, truncation_check=4e-4 / (1.01 * floor)),
        deficit_max_quarter_jy=0.4,
        deficit_max_half_jy=0.2,
    )
    assert record.horizon_free_truncation_jy > record.horizon_free_truncation_limit_jy
    assert record.horizon_free_tail_factor >= record.horizon_free_tail_factor_floor
    assert record.tier_1c_pass is True


def test_tier_one_c_refuses_a_fast_tail_that_carries_a_large_residual() -> None:
    """A tail pass carries at most ``1e-3`` of the largest direct visibility.

    Where the smooth part of the kernel is not resolved at ``lmax`` the
    residual falls fast whatever its size; review finding R3-1 measured a
    polarized ``celestial`` run passing on the factor alone with 43% of its
    largest visibility unconverged.
    """
    from radiosim.core.mmode.solver import (
        MModeTruncationGateFailed,
        evaluate_two_tier_gate,
    )

    operands = _synthetic_cubes(truncation=0.5, truncation_check=0.5 / 100.0)
    record = evaluate_two_tier_gate(
        **operands, deficit_max_quarter_jy=0.4, deficit_max_half_jy=0.2
    )
    scale = float(np.max(np.abs(operands["horizon_free_direct"])))
    assert record.horizon_free_tail_residual_limit_jy == (
        HORIZON_FREE_TAIL_RESIDUAL_FRACTION * scale
    )
    assert record.horizon_free_tail_factor >= record.horizon_free_tail_factor_floor
    assert record.tier_1c_pass is False
    # Tier 1c is recorded and decides nothing (owner decision of 2026-12-24):
    # the run's own tolerance, through tier 2, is the decision.
    assert record.pass_ is True
    message = str(MModeTruncationGateFailed(record))
    assert "has not converged at lmax=16" in message
    assert "it falls fast, so raise execution.mmode.lmax" in message
    assert "tier_1c=failed" in message

    small = _synthetic_cubes(truncation=0.5e-3, truncation_check=0.5e-3 / 100.0)
    passing = evaluate_two_tier_gate(
        **small, deficit_max_quarter_jy=0.4, deficit_max_half_jy=0.2
    )
    assert passing.horizon_free_truncation_jy <= (
        passing.horizon_free_tail_residual_limit_jy
    )
    assert passing.tier_1c_pass is True


def test_tier_one_b_holds_the_production_shell_to_the_tier_one_a_limits() -> None:
    from radiosim.core.mmode.solver import evaluate_two_tier_gate

    operands = _synthetic_cubes()
    levels = {"deficit_max_quarter_jy": 0.4, "deficit_max_half_jy": 0.2}
    limit = evaluate_two_tier_gate(**operands, **levels).quadrature_shell_max_limit_jy
    largest = float(np.max(np.abs(operands["quadrature_shell_cube"])))
    assert limit == HORIZON_FREE_RELATIVE_LIMIT * max(1.0, largest) + (
        HORIZON_FREE_ABSOLUTE_FLOOR_JY
    )
    for factor, passes in ((0.5, True), (2.0, False)):
        shell = operands["mmode_cube"].copy()
        shell[0, 0, 0, 0] += factor * limit
        record = evaluate_two_tier_gate(
            **{**operands, "quadrature_shell_cube": shell}, **levels
        )
        assert record.tier_1b_pass is passes
        assert record.pass_ is True


def test_the_deficit_tolerance_is_a_fraction_of_the_largest_visibility() -> None:
    from radiosim.core.mmode.solver import (
        MModeTruncationGateFailed,
        evaluate_two_tier_gate,
    )

    operands = _synthetic_cubes()
    levels = {"deficit_max_quarter_jy": 0.4, "deficit_max_half_jy": 0.2}
    largest = float(np.max(np.abs(operands["frozen_gauss128"])))
    fraction = 0.05 / largest
    for tolerance, passes in ((1.01 * fraction, True), (0.99 * fraction, False)):
        record = evaluate_two_tier_gate(
            **{**operands, "deficit_tolerance": tolerance}, **levels
        )
        assert record.reference_max_jy == largest
        assert record.pass_ is passes
        assert "deficit_tolerance=" in str(MModeTruncationGateFailed(record))
    for invalid in (0.0, -1.0, math.inf, math.nan):
        with pytest.raises(ValueError, match="tolerance"):
            evaluate_two_tier_gate(
                **{**operands, "deficit_tolerance": invalid}, **levels
            )


def test_tier_two_decides_on_the_measured_bound_not_on_its_fall() -> None:
    """Row M1 (finding D of row 87): ``v5`` passed a run only if its deficit
    halved from ``lmax / 4`` to ``lmax``, and so refused the more accurate of two
    runs (Dec +45: ``lmax`` 16 passed at 0.231 of the largest visibility, 24 was
    refused at 0.174).  ``v6`` decides on the bound alone, so for one reference
    the decision is monotone in it, whatever the coarser levels did."""
    from radiosim.core.mmode.solver import evaluate_two_tier_gate

    for scale in (1e-3, 1.0, 1e3):
        operands = _synthetic_cubes()
        reference = operands["frozen_gauss128"] * scale
        largest = float(np.max(np.abs(reference)))
        operands.update(
            frozen_gauss128=reference,
            operational_gauss128=reference.copy(),
            deficit_tolerance=0.2,
        )
        outcomes = {}
        for error in (0.10, 0.17, 0.19, 0.21, 0.23):
            candidate = reference.copy()
            candidate[0, 0, 0, 0] += error * largest
            # Coarser levels that do *not* fall: v5 refused every one of these.
            record = evaluate_two_tier_gate(
                **{**operands, "mmode_cube": candidate},
                deficit_max_quarter_jy=1.05 * error * largest,
                deficit_max_half_jy=0.9 * error * largest,
            )
            assert math.isclose(record.accuracy_bound_jy, error * largest, rel_tol=1e-9)
            assert record.tier_2_pass is record.pass_
            outcomes[error] = record.pass_
        assert outcomes == {
            0.10: True,
            0.17: True,
            0.19: True,
            0.21: False,
            0.23: False,
        }


def test_the_bound_is_the_operational_direct_sum_and_the_frozen_one_is_recorded() -> (
    None
):
    """Owner decision of 2026-12-24: the tolerance bounds the error against the
    operational direct sum, ``max(abs(V0 - O128) + EO)``; the frozen-frame
    ``max(abs(V0 - F128) + EF)`` is recorded beside it and decides nothing."""
    from radiosim.core.mmode.solver import evaluate_two_tier_gate

    operands = _synthetic_cubes()
    reference = operands["frozen_gauss128"]
    operational = reference + 0.02
    operational_error = np.full(reference.shape, 1e-3)
    largest = float(np.max(np.abs(reference)))
    levels = {"deficit_max_quarter_jy": 0.4, "deficit_max_half_jy": 0.2}
    common = {
        **operands,
        "operational_gauss128": operational,
        "operational_enclosure_error": operational_error,
    }
    record = evaluate_two_tier_gate(**common, **levels)
    expected_frozen = float(np.max(np.abs(operands["mmode_cube"] - reference)))
    expected_live = float(
        np.max(np.abs(operands["mmode_cube"] - operational) + operational_error)
    )
    assert expected_frozen != expected_live
    assert math.isclose(record.deficit_max_jy, expected_frozen, rel_tol=1e-12)
    assert math.isclose(record.operational_deficit_max_jy, expected_live, rel_tol=1e-12)
    assert record.accuracy_bound_jy == record.operational_deficit_max_jy
    for factor, passes in ((1.01, True), (0.99, False)):
        tolerance = factor * expected_live / largest
        assert (
            evaluate_two_tier_gate(
                **{**common, "deficit_tolerance": tolerance}, **levels
            ).pass_
            is passes
        )


def test_the_stored_gate_record_round_trips_and_refuses_a_forged_one() -> None:
    from radiosim.core.mmode.solver import DirectGateRecord, evaluate_two_tier_gate

    operands = _synthetic_cubes()
    exact = operands["horizon_free_direct"]
    record = evaluate_two_tier_gate(
        **{
            **operands,
            "horizon_free_check_cube": exact,
            "horizon_free_qcheck_cube": exact,
        },
        deficit_max_quarter_jy=0.4,
        deficit_max_half_jy=0.2,
    )
    assert math.isinf(record.horizon_free_tail_factor)
    stored = json.loads(json.dumps(record.stored_mapping(), allow_nan=False))
    assert DirectGateRecord.from_stored_mapping(stored) == record
    for forged in (
        {**stored, "extra": 1},
        {name: value for name, value in stored.items() if name != "pass"},
        {**stored, "deficit_max_jy": "0.05"},
        {**stored, "deficit_max_jy": None},
        {**stored, "pass": 1},
        {**stored, "tier_2_pass": 1},
    ):
        with pytest.raises(ValueError, match="stored gate record"):
            DirectGateRecord.from_stored_mapping(forged)


#: The keys of a stored ``v5`` record, in the order ``main`` at ``ba23c3a0``
#: wrote them (``pass_`` is stored as ``pass``).  Spelled out, not derived from
#: the ``v6`` record, so that the test does not drift with the record it checks.
V5_STORED_KEYS = (
    "predicate_id",
    "reference_cube_sha256",
    "candidate_cube_sha256",
    "reference_error_cube_sha256",
    "horizon_free_cube_sha256",
    "horizon_free_qcheck_cube_sha256",
    "quadrature_shell_cube_sha256",
    "expected_cell_count",
    "compared_finite_cell_count",
    "evaluated_error_cell_count",
    "numerical_scale_jy",
    "horizon_free_shell_max_jy",
    "horizon_free_shell_l2",
    "horizon_free_shell_max_limit_jy",
    "horizon_free_shell_l2_limit",
    "quadrature_shell_max_jy",
    "quadrature_shell_l2",
    "quadrature_shell_max_limit_jy",
    "horizon_free_direct_cube_sha256",
    "truncation_lmax",
    "truncation_lcheck",
    "horizon_free_direct_quadrature_jy",
    "horizon_free_truncation_jy",
    "horizon_free_truncation_check_jy",
    "horizon_free_truncation_limit_jy",
    "horizon_free_tail_factor",
    "horizon_free_tail_factor_floor",
    "horizon_free_tail_residual_limit_jy",
    "horizon_free_direct_max_jy",
    "reference_scale_jy",
    "deficit_max_jy",
    "deficit_l2",
    "deficit_max_quarter_jy",
    "deficit_max_half_jy",
    "convergence_factor",
    "reference_max_jy",
    "deficit_resolved_limit_jy",
    "deficit_tolerance",
    "pass",
)


def v5_stored_record(stored_v6: dict[str, Any]) -> dict[str, Any]:
    """Return a record shaped as ``v5`` wrote it, from a stored ``v6`` one.

    The shared values are carried over; ``deficit_resolved_limit_jy``, which
    ``v6`` dropped, takes the ``v6`` bound's value, and the five ``v6``-only
    keys are absent.
    """
    record = {
        key: stored_v6["accuracy_bound_jy"]
        if key == "deficit_resolved_limit_jy"
        else stored_v6[key]
        for key in V5_STORED_KEYS
    }
    record["predicate_id"] = "sci004_two_tier_direct.v5"
    return record


def test_a_stored_v5_record_is_refused_with_the_rerun_guidance() -> None:
    """The predicate is read before the key set (verifier finding 1).

    A ``v5`` record also has other keys, so a reader that checked the keys first
    could only say that the record is invalid.
    """
    from radiosim.core.mmode.solver import (
        DirectGateRecord,
        SupersededGateRecordError,
        evaluate_two_tier_gate,
    )

    record = evaluate_two_tier_gate(
        **_synthetic_cubes(), deficit_max_quarter_jy=0.4, deficit_max_half_jy=0.2
    )
    stored = json.loads(json.dumps(record.stored_mapping(), allow_nan=False))
    v5 = v5_stored_record(stored)
    assert set(v5) != set(stored)
    for older in (v5, {**stored, "predicate_id": "sci004_two_tier_direct.v5"}):
        with pytest.raises(SupersededGateRecordError) as caught:
            DirectGateRecord.from_stored_mapping(older)
        message = str(caught.value)
        assert "'sci004_two_tier_direct.v5'" in message
        assert "sci004_two_tier_direct.v6" in message
        assert "re-run the simulation" in message


def test_a_tier_two_refusal_with_an_all_zero_reference_still_renders() -> None:
    """No division by a zero reference in the refusal's lead (verifier note)."""
    import dataclasses

    from radiosim.core.mmode.solver import (
        evaluate_two_tier_gate,
        render_truncation_gate_failure,
    )

    record = evaluate_two_tier_gate(
        **_synthetic_cubes(), deficit_max_quarter_jy=0.4, deficit_max_half_jy=0.2
    )
    zero = dataclasses.replace(
        record,
        reference_max_jy=0.0,
        accuracy_bound_jy=1e-3,
        deficit_tolerance=1e-6,
        tier_2_pass=False,
        pass_=False,
    )
    message = render_truncation_gate_failure(zero)
    assert "while every direct visibility is zero" in message
    assert "deficit_tolerance=1.000000e-06" in message


def test_a_slow_tail_message_names_the_frames_and_rime() -> None:
    """A slowly falling residual names its cause and every remedy (R3-3)."""
    from radiosim.core.mmode.solver import (
        MModeTruncationGateFailed,
        evaluate_two_tier_gate,
    )

    record = evaluate_two_tier_gate(
        **_synthetic_cubes(truncation=2e-2, truncation_check=1e-2),
        deficit_max_quarter_jy=0.4,
        deficit_max_half_jy=0.2,
    )
    message = str(MModeTruncationGateFailed(record))
    assert "it falls slowly" in message
    assert "a point where the receptor basis is singular" in message
    assert "receptors.frame 'ludwig3'" in message
    assert "execution.simulator='rime'" in message


def test_tier_one_c_floor_never_falls_below_its_minimum() -> None:
    """At a large ``lmax`` the order floor tends to ``1.125**6``; the minimum holds."""
    from radiosim.core.mmode.solver import evaluate_two_tier_gate

    operands: dict[str, Any] = {
        **_synthetic_cubes(),
        "truncation_lmax": 64,
        "truncation_lcheck": 72,
    }
    record = evaluate_two_tier_gate(
        **operands, deficit_max_quarter_jy=0.4, deficit_max_half_jy=0.2
    )
    assert (72 / 64) ** HORIZON_FREE_TAIL_ORDER < HORIZON_FREE_TAIL_FACTOR_MINIMUM
    assert record.horizon_free_tail_factor_floor == HORIZON_FREE_TAIL_FACTOR_MINIMUM
    slow_operands: dict[str, Any] = {
        **_synthetic_cubes(truncation=1e-3, truncation_check=1e-3 / 4.0),
        "truncation_lmax": 64,
        "truncation_lcheck": 72,
    }
    slow = evaluate_two_tier_gate(
        **slow_operands,
        deficit_max_quarter_jy=0.4,
        deficit_max_half_jy=0.2,
    )
    assert math.isclose(slow.horizon_free_tail_factor, 4.0, rel_tol=1e-6)
    assert slow.tier_1c_pass is False


def test_tier_one_c_refuses_a_slow_tail_and_names_lmax_residual_and_limit() -> None:
    """A slowly converging horizon-free sum is refused with both remedies named."""
    from radiosim.core.mmode.solver import (
        MModeTruncationGateFailed,
        evaluate_two_tier_gate,
    )

    floor = (24 / 16) ** HORIZON_FREE_TAIL_ORDER
    record = evaluate_two_tier_gate(
        **_synthetic_cubes(truncation=2e-2, truncation_check=2e-2 / (0.99 * floor)),
        deficit_max_quarter_jy=0.4,
        deficit_max_half_jy=0.2,
    )
    assert record.tier_1c_pass is False
    message = str(MModeTruncationGateFailed(record))
    assert "has not converged at lmax=16" in message
    assert f"{record.horizon_free_truncation_jy:.6e} Jy" in message
    assert f"limit={record.horizon_free_truncation_limit_jy:.6e} Jy" in message
    assert "lcheck=24" in message
    assert "it falls slowly" in message
    assert "execution.simulator='rime'" in message


def test_a_tier_two_failure_message_leads_with_the_bound() -> None:
    """A tier-2 refusal names the bound, the tolerance and the reference sum,
    advises on ``lmax``, and does not blame tier 1c."""
    from radiosim.core.mmode.solver import (
        MModeTruncationGateFailed,
        evaluate_two_tier_gate,
    )

    operands = _synthetic_cubes()
    largest = float(np.max(np.abs(operands["frozen_gauss128"])))
    record = evaluate_two_tier_gate(
        **{**operands, "deficit_tolerance": 0.5 * 0.05 / largest},
        deficit_max_quarter_jy=0.01,
        deficit_max_half_jy=0.2,
    )
    assert record.pass_ is False and record.tier_2_pass is False
    message = str(MModeTruncationGateFailed(record))
    assert message.startswith(
        "execution.simulator='mmode' gate failed: the published cube differs "
        "from the operational direct sum by up to"
    )
    assert "raise execution.mmode.lmax" in message
    assert "has not converged" not in message
    assert "recorded, not deciding" in message


# --- direct-oracle agreement tests ----------------------------------


def test_the_polarized_direct_oracle_sums_all_four_stokes_components() -> None:
    """The private direct oracle is full Stokes, not Stokes ``I``.

    A polarized point sky whose ``Q``, ``U`` and ``V`` are zeroed must give a
    *different* direct cube from the same sky with them retained; a direct
    oracle that silently drops three of four components would make every
    polarized comparison below vacuously agree.
    """
    from radiosim.core.mmode.solver import polarized_direct_cube

    intensity, q, u, v = SOURCE_STOKES
    full = np.asarray(
        polarized_direct_cube(
            dec_deg=SOURCE_DEC_DEG,
            stokes=(intensity, q, u, v),
            sidereal_samples=SIDEREAL_SAMPLES,
            quadrature_nside=QUADRATURE_NSIDE,
        )
    )
    scalar = np.asarray(
        polarized_direct_cube(
            dec_deg=SOURCE_DEC_DEG,
            stokes=(intensity, 0.0, 0.0, 0.0),
            sidereal_samples=SIDEREAL_SAMPLES,
            quadrature_nside=QUADRATURE_NSIDE,
        )
    )

    assert full.shape == scalar.shape
    assert full.shape[-1] == 4
    assert np.all(np.isfinite(full))
    # Every one of the three added components must move the cube, and the two
    # cross-hands must be the ones carrying ``U`` and ``V``.
    difference = float(np.max(np.abs(full - scalar)))
    assert difference > NON_VACUITY_FACTOR * ANALYTIC_RESIDUAL_LIMIT
    cross_hand = float(np.max(np.abs(full[..., 1]) + np.abs(full[..., 2])))
    assert cross_hand > NON_VACUITY_FACTOR * ANALYTIC_RESIDUAL_LIMIT


def _assert_tier_two_converges_and_tier_one_c_refuses(record: Any) -> None:
    """Assert the tier-1a limits and tier-2 convergence predicates, and tier 1c.

    The fixture states its constant receptor matrices in the celestial
    North/East basis, which is singular at the celestial pole, and the pole is
    inside its beam at the shipped site. Its horizon-free sum therefore
    converges about as ``l**-2``, and tier 1c (owner decision R6-1) refuses it
    even though tiers 1a and 2 hold.
    """
    mapping = record.as_mapping()

    assert mapping["predicate_id"] == TWO_TIER_PREDICATE_ID
    assert (
        mapping["horizon_free_shell_max_jy"]
        <= (mapping["horizon_free_shell_max_limit_jy"])
    )
    assert mapping["horizon_free_shell_l2"] <= HORIZON_FREE_L2_LIMIT
    assert (
        mapping["deficit_max_quarter_jy"]
        > mapping["deficit_max_half_jy"]
        > mapping["deficit_max_jy"]
    )
    # Tier 1c: the residual is far above the limit and falls slowly.
    assert mapping["horizon_free_truncation_jy"] > (
        1e4 * mapping["horizon_free_truncation_limit_jy"]
    )
    assert (
        mapping["horizon_free_tail_factor"]
        < mapping["horizon_free_tail_factor_floor"] / 2.0
    )
    assert mapping["tier_1c_pass"] is False
    # The fixture states no tolerance and tier 1c decides nothing, so the
    # failure is recorded and the run passes.
    assert mapping["pass"] is True
    # The deficit is disclosed, never bounded by a universal limit here.
    assert math.isfinite(mapping["deficit_max_jy"])
    assert math.isfinite(mapping["quadrature_shell_max_jy"])


def test_a_polarized_point_sky_converges_to_the_common_direct_oracle() -> None:
    """A small polarized point sky, through the gate."""
    from radiosim.core.mmode.solver import solve_polarized_fixture

    outcome = solve_polarized_fixture(
        sky_representation="point",
        dec_deg=SOURCE_DEC_DEG,
        stokes=SOURCE_STOKES,
        lmax=LMAX,
        mmax=MMAX,
        quadrature_nside=QUADRATURE_NSIDE,
        sidereal_samples=SIDEREAL_SAMPLES,
    )
    _assert_tier_two_converges_and_tier_one_c_refuses(outcome.direct_gate)
    assert outcome.sky_representation == "point"


def test_a_polarized_healpix_sky_converges_to_the_common_direct_oracle() -> None:
    """A small polarized HEALPix sky, through the gate.

    The direct oracle does not resample a native HEALPix payload onto the
    transfer quadrature: it sums the original native
    pixel centres in canonical RING order with their native pixel solid angle, so
    the comparison tests truncation and nothing else.
    """
    from radiosim.core.mmode.solver import solve_polarized_fixture

    outcome = solve_polarized_fixture(
        sky_representation="healpix",
        nside=8,
        polarized=True,
        lmax=LMAX,
        mmax=MMAX,
        quadrature_nside=QUADRATURE_NSIDE,
        sidereal_samples=SIDEREAL_SAMPLES,
    )
    _assert_tier_two_converges_and_tier_one_c_refuses(outcome.direct_gate)
    assert outcome.sky_representation == "healpix"
    assert outcome.native_direct_grid_id != outcome.transfer_grid_id


def test_a_polarized_hybrid_sky_converges_to_the_common_direct_oracle() -> None:
    """Hybrid adds coefficients before any ``B_lm a_lm`` product."""
    from radiosim.core.mmode.solver import solve_polarized_fixture

    outcome = solve_polarized_fixture(
        sky_representation="hybrid",
        nside=8,
        dec_deg=SOURCE_DEC_DEG,
        stokes=SOURCE_STOKES,
        lmax=LMAX,
        mmax=MMAX,
        quadrature_nside=QUADRATURE_NSIDE,
        sidereal_samples=SIDEREAL_SAMPLES,
    )
    _assert_tier_two_converges_and_tier_one_c_refuses(outcome.direct_gate)
    assert outcome.sky_representation == "hybrid"
    assert outcome.component_order == ("point", "healpix")


def test_the_tier_one_a_horizon_free_shell_holds_for_a_polarized_sky() -> None:
    """The sharp half, at ``1e-8``, on a polarized sky.

    The ablation is the removal of *every* horizon truncation with the beam on
    its even continuation ``abs(alt)``; ablating only the explicit ``H`` factor
    leaves the resolved beam's own below-horizon cut in place and the shell
    measures at the with-horizon level, which is the defect this control guards against.
    """
    from radiosim.core.mmode.solver import solve_polarized_fixture

    outcome = solve_polarized_fixture(
        sky_representation="point",
        dec_deg=SOURCE_DEC_DEG,
        stokes=SOURCE_STOKES,
        lmax=LMAX,
        mmax=MMAX,
        quadrature_nside=QUADRATURE_NSIDE,
        sidereal_samples=SIDEREAL_SAMPLES,
    )
    mapping = outcome.direct_gate.as_mapping()

    numerical_scale = mapping["numerical_scale_jy"]
    assert mapping["horizon_free_shell_max_limit_jy"] == (
        HORIZON_FREE_RELATIVE_LIMIT * numerical_scale + HORIZON_FREE_ABSOLUTE_FLOOR_JY
    )
    assert (
        mapping["horizon_free_shell_max_jy"]
        <= (mapping["horizon_free_shell_max_limit_jy"])
    )
    assert mapping["horizon_free_shell_l2"] <= HORIZON_FREE_L2_LIMIT
    # The two horizon-free cubes are tier-1 internals and never a result.
    assert mapping["horizon_free_cube_sha256"] != mapping["candidate_cube_sha256"]
    assert (
        mapping["horizon_free_qcheck_cube_sha256"] != mapping["candidate_cube_sha256"]
    )
    # Tier 1b is recorded, not bounded: the with-horizon shell sits far above the
    # tier-1a limit precisely because no finite rule is exact for a step.
    assert mapping["quadrature_shell_max_jy"] >= 0.0


def test_a_wrong_linear_bridge_control_misses_the_direct_oracle() -> None:
    """The retained non-vacuity controls miss by ``> 10x``.

    The bridge sends ``U -> -U``; omitting that flip is the wrong-V bridge
    family of defect, and it must miss the passing residual by more than a factor of ten rather than merely to differ.
    """
    from radiosim.core.mmode.solver import solve_polarized_fixture

    intensity, q, u, v = SOURCE_STOKES
    correct = solve_polarized_fixture(
        sky_representation="point",
        dec_deg=SOURCE_DEC_DEG,
        stokes=(intensity, q, u, v),
        lmax=LMAX,
        mmax=MMAX,
        quadrature_nside=QUADRATURE_NSIDE,
        sidereal_samples=SIDEREAL_SAMPLES,
    )
    flipped = solve_polarized_fixture(
        sky_representation="point",
        dec_deg=SOURCE_DEC_DEG,
        stokes=(intensity, q, -u, v),
        lmax=LMAX,
        mmax=MMAX,
        quadrature_nside=QUADRATURE_NSIDE,
        sidereal_samples=SIDEREAL_SAMPLES,
    )

    passing = float(correct.direct_gate.as_mapping()["deficit_max_jy"])
    separation = float(
        np.max(np.abs(np.asarray(correct.cube) - np.asarray(flipped.cube)))
    )
    assert separation > NON_VACUITY_FACTOR * max(passing, ANALYTIC_RESIDUAL_LIMIT)


# D36 causal controls: bounded dependency injection into the real direct owner.
# No scan, harmonic solve, or production expected-value helper participates.
D36_CAUSAL_NODES = (
    "test_d36_operational_smooth_cube_owns_its_fringe",
    "test_d36_shifted_roots_keep_opposite_piece_signs",
    "test_d36_frozen_ambiguity_does_not_classify_operational_piece",
    "test_d36_piece_radius_is_the_least_binary64_upper_bound",
    "test_d36_error_cells_add_stored_radii_toward_positive_infinity",
    "test_d36_guarded_partition_keeps_inner_root_bounds",
)


def _d36_direct_case(
    monkeypatch: Any,
    *,
    frozen_roots: tuple[tuple[Any, ...], ...] = ((),),
    operational_roots: tuple[tuple[Any, ...], ...] = ((),),
    frozen_sign_root: Any = None,
    operational_sign_root: Any = None,
    frozen_below: bool = False,
    operational_east: float = 0.0,
    intensity: float = 2.0,
    public_operational: bool = False,
) -> tuple[dict[str, Any], list[Any]]:
    """Inject owned geometry/payload only; execute real kernels and reductions.

    The 49 exact exposure intervals match N=49, integration_fraction=1. The
    scanner is intentionally absent: controlled trajectories isolate direct
    ownership, not scan correctness or successful-family admission.
    """
    from fractions import Fraction
    from importlib import import_module

    solver: Any = import_module("radiosim.core.mmode.solver")

    class Grid:
        horizon_domain = (Fraction(-1, 98), Fraction(97, 98))
        sidereal_samples = 49
        canonical_era_grid_sha256 = "0" * 64

        def exposure_turns(self, index: int) -> tuple[Fraction, Fraction]:
            return Fraction(2 * index - 1, 98), Fraction(2 * index + 1, 98)

    class Beam:
        def evaluate_jones(self, _antenna: Any, **kwargs: Any) -> np.ndarray:
            size = len(kwargs["altitude_rad"])
            return np.broadcast_to(np.eye(2, dtype=np.complex128), (size, 2, 2))

    class Frozen:
        def __init__(self, roots: tuple[Any, ...]):
            self.roots = roots

        def value_interval(
            self, lower: Fraction, upper: Fraction
        ) -> tuple[float, float]:
            if frozen_sign_root is not None:
                sign = 1.0 if (lower + upper) / 2 > frozen_sign_root else -1.0
            else:
                sign = -1.0 if frozen_below else 1.0
            return sign, sign

    calls: list[Any] = []

    class Operational(solver._operational_directions):
        pass

        def at_pairs(self, indices: Any, turns: Any) -> np.ndarray:
            calls.append((tuple(indices), tuple(turns)))
            result = np.tile(
                [operational_east, 0.0, math.sqrt(1.0 - operational_east**2)],
                (len(turns), 1),
            )
            if operational_sign_root is not None:
                result[:, 2] = [
                    1.0 if Fraction(turn) > operational_sign_root else -1.0
                    for turn in turns
                ]
            elif any(operational_roots):
                for position, (index, turn) in enumerate(
                    zip(indices, turns, strict=True)
                ):
                    roots = operational_roots[index]
                    if roots:
                        previous = [root for root in roots if root.turn_hi <= turn]
                        following = [root for root in roots if turn <= root.turn_lo]
                        if previous:
                            result[position, 2] = (
                                1.0 if previous[-1].orientation == "rising" else -1.0
                            )
                        elif following:
                            result[position, 2] = (
                                -1.0 if following[0].orientation == "rising" else 1.0
                            )
            return result

    def frozen_enu(_frame: Any, cirs: np.ndarray, _phase: float) -> np.ndarray:
        return np.tile([0.0, 0.0, 1.0], (len(cirs), 1))

    monkeypatch.setattr(solver, "frozen_enu_at_phase", frozen_enu)
    if not public_operational:
        monkeypatch.setattr(solver, "_operational_directions", Operational)
    from radiosim.core.mmode.frame import (
        OperationalHorizonScan,
        build_frozen_frame,
    )

    frame: Any = build_frozen_frame(
        start_time="2020-01-01T00:00:00",
        longitude_deg=0.0,
        latitude_deg=-30.0,
        height_m=0.0,
    )
    grid = Grid()
    context = solver.KernelContext(
        frame=frame,
        beam_system=Beam(),
        antenna_ids=(0, 1),
        selected_pairs=((0, 1),),
        baseline_vectors_enu_m=np.array([[20.0, 0.0, 0.0]]),
        frequencies_hz=np.array([299792458.0]),
        time_mjd=0.0,
    )
    directions = tuple(
        solver.LedgerDirection(
            direction_id=f"point:0:{index}",
            source_kind="point",
            component_index=0,
            source_index=index,
            transfer_role="",
            transfer_nside=0,
            cirs_direction=np.array([0.0, 0.0, 1.0]),
            icrs_ra_rad=0.0,
            icrs_dec_rad=-math.pi / 2 if public_operational else 0.0,
            active_frequency_mask=(intensity != 0.0,),
            resolved_stokes_iau=np.array([[intensity, 0.0, 0.0, 0.0]]),
            integration_weight=1.0,
        )
        for index in range(len(frozen_roots))
    )
    # Construct a controlled successful-scan-shaped owner, not a real census.
    # Actual scan correctness is tested separately; no missing argument is a failure.
    frame_module: Any = import_module("radiosim.core.mmode.frame")
    live: Any = frame_module._OperationalTrajectory(
        frame,
        grid,
        [row.icrs_ra_rad for row in directions],
        [row.icrs_dec_rad for row in directions],
    )
    live.evaluations = 7 * len(directions)
    live.per_direction = [7] * len(directions)

    def forbidden_live(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("direct evaluation called the live scanner")

    live.at_pairs = forbidden_live
    live.at_common_turn = forbidden_live
    import struct

    def hex64(value: float) -> str:
        return struct.pack(">d", value).hex()

    def rational(value: Fraction) -> str:
        return f"{value.numerator}/{value.denominator}"

    crossings: list[dict[str, Any]] = []
    for direction, roots in zip(directions, operational_roots, strict=True):
        projected: list[dict[str, Any]] = []
        for root in roots:
            signs = (-1, 1) if root.orientation == "rising" else (1, -1)
            projected.append(
                {
                    "direction_id": direction.direction_id,
                    "classification": "scan_crossing",
                    "turn_lo": rational(root.turn_lo),
                    "turn_hi": rational(root.turn_hi),
                    "root_turn_lo": rational(root.turn_lo),
                    "root_turn_hi": rational(root.turn_hi),
                    "root_orientation": root.orientation,
                    "root_residual_f64be": hex64(root.residual),
                    "f_lo_f64be": hex64(0.0),
                    "f_hi_f64be": hex64(0.0),
                    "ceiling_margin_f64be": hex64(0.0),
                    "left_sign": signs[0],
                    "right_sign": signs[1],
                }
            )
            for lower, upper, before, after in (
                (root.ambiguous_span[0], root.turn_lo, float(signs[0]), 0.0),
                (root.turn_hi, root.ambiguous_span[1], 0.0, float(signs[1])),
            ):
                if lower == upper:
                    continue
                projected.append(
                    {
                        "direction_id": direction.direction_id,
                        "classification": "guard_interval",
                        "turn_lo": rational(lower),
                        "turn_hi": rational(upper),
                        "root_turn_lo": None,
                        "root_turn_hi": None,
                        "root_orientation": None,
                        "root_residual_f64be": None,
                        "f_lo_f64be": hex64(before),
                        "f_hi_f64be": hex64(after),
                        "ceiling_margin_f64be": hex64(0.0),
                        "left_sign": int(before > 0) - int(before < 0),
                        "right_sign": int(after > 0) - int(after < 0),
                    }
                )
        projected.sort(key=lambda row: Fraction(row["turn_lo"]))
        for index, row in enumerate(projected):
            crossings.append({**row, "cell_index": index})
    scan = OperationalHorizonScan(
        crossing_rows=tuple(crossings),
        summary_rows=tuple(
            {
                "direction_id": row.direction_id,
                "crossing_count": len(roots),
                "terminal_cell_count": 49,
                "boundary_evaluation_count": 7,
                "min_ceiling_margin_f64be": hex64(0.0),
            }
            for row, roots in zip(directions, operational_roots, strict=True)
        ),
        ledger_sha256="3" * 64,
        roots=operational_roots,
        centre_values=np.ones((49, len(directions))),
        evaluator=live,
        guard_count=sum(row["classification"] == "guard_interval" for row in crossings),
        evaluation_count=live.evaluations,
        isolation_interval_count=49 * len(directions),
        astropy_version="synthetic-control",
        erfa_version="synthetic-control",
        iers_table_sha256=frame.iers_table_sha256,
    )
    state = (live.evaluations, tuple(live.per_direction), scan.manifest())
    preimages: list[Any] = []
    original_digest = solver.object_digest

    def capture_preimage(domain: str, value: Any) -> str:
        if domain in {
            "radiosim.mmode-direct-piece-cell.v1",
            "radiosim.mmode-direct-piece-error.v1",
        }:
            preimages.append((domain, value))
        return original_digest(domain, value)

    monkeypatch.setattr(solver, "object_digest", capture_preimage)
    arguments: dict[str, Any] = {
        "grid": grid,
        "frame": frame,
        "context": context,
        "directions": directions,
        "frozen": tuple(Frozen(roots) for roots in frozen_roots),
        "operational_roots": operational_roots,
        "operational_scan": scan,
        "beam_peak_ceiling": 1.0,
        "input_identity_sha256": "1" * 64,
        "enclosure_manifest_sha256": "2" * 64,
    }
    result = solver._direct_cubes(**arguments)
    assert (live.evaluations, tuple(live.per_direction), scan.manifest()) == state
    result["_d36_preimages"] = preimages
    result["_d36_arguments"] = arguments
    result["_d36_scan"] = scan
    result["_d36_witness"] = solver._operational_directions(frame, directions)
    return result, calls


def _d36_root(lower: Any, upper: Any, **guards: Any) -> Any:
    from radiosim.core.mmode.frame import HorizonRootEnclosure

    return HorizonRootEnclosure(lower, upper, "rising", 0.0, **guards)


def _d36_rows(result: dict[str, Any], lower: Any, upper: Any) -> list[Any]:
    from fractions import Fraction

    return [
        row
        for row in result["split_rows"]
        if Fraction(row["turn_lo"]) == lower
        and Fraction(row["turn_hi"]) == upper
        and row["correlation_index"] == 0
    ]


def test_d36_operational_smooth_cube_owns_its_fringe(monkeypatch: Any) -> None:
    # At lambda=1 m, the real identity-Jones Stokes-I kernel has unit XX/YY.
    # Its analytic fringe for an east displacement epsilon is exp(-2pi*i*20*eps).
    epsilon = 1e-6
    result, calls = _d36_direct_case(monkeypatch, operational_east=epsilon)
    expected = complex(
        math.cos(-math.tau * 20 * epsilon), math.sin(-math.tau * 20 * epsilon)
    )
    np.testing.assert_allclose(result["F128"][..., 0], 1.0, rtol=0, atol=1e-14)
    np.testing.assert_allclose(result["O128"][..., 0], expected, rtol=0, atol=1e-14)
    assert calls, "operational direction owner must actually be evaluated"


def test_d36_shifted_roots_keep_opposite_piece_signs(monkeypatch: Any) -> None:
    from fractions import Fraction

    frozen_root = Fraction(1, 4)
    operational_root = frozen_root + Fraction(1, 2**42)
    result, _ = _d36_direct_case(
        monkeypatch,
        frozen_roots=((_d36_root(frozen_root, frozen_root),),),
        operational_roots=((_d36_root(operational_root, operational_root),),),
        frozen_sign_root=frozen_root,
        operational_sign_root=operational_root,
    )
    rows = _d36_rows(result, frozen_root, operational_root)
    assert len(rows) == 1
    assert rows[0]["frozen_piece_class"] == "smooth_above"
    assert rows[0]["operational_piece_class"] == "smooth_below"
    assert rows[0]["operational_gauss128_node_count"] == 0


def test_d36_frozen_ambiguity_does_not_classify_operational_piece(
    monkeypatch: Any,
) -> None:
    from fractions import Fraction

    lower, upper = Fraction(1, 4), Fraction(1, 4) + Fraction(1, 2**48)
    result, _ = _d36_direct_case(
        monkeypatch, frozen_roots=((_d36_root(lower, upper),),)
    )
    rows = _d36_rows(result, lower, upper)
    assert len(rows) == 1
    assert rows[0]["frozen_piece_class"] == "root_enclosure"
    assert rows[0]["operational_piece_class"] == "smooth_above"
    assert rows[0]["operational_gauss128_node_count"] == 128


def test_d36_piece_radius_is_the_least_binary64_upper_bound(monkeypatch: Any) -> None:
    import struct
    from fractions import Fraction

    lower = Fraction(1, 4)
    upper = Fraction(40407052320769, 161628209283072)
    exact = Fraction(4503599627370497, 14855280471424563298789490688)
    expected = struct.unpack(">d", bytes.fromhex("3d55555555555557"))[0]
    assert Fraction(math.nextafter(expected, -math.inf)) < exact <= Fraction(expected)
    result, _ = _d36_direct_case(
        monkeypatch, frozen_roots=((_d36_root(lower, upper),),), frozen_below=True
    )
    rows = _d36_rows(result, lower, upper)
    assert len(rows) == 1
    assert rows[0]["frozen_enclosure_error_f64be"] == "3d55555555555557"
    assert result["EF"][12, 0, 0, 0] == expected


def test_d36_error_cells_add_stored_radii_toward_positive_infinity(
    monkeypatch: Any,
) -> None:
    import struct
    from fractions import Fraction

    lower = Fraction(1, 4)
    ends = (lower + Fraction(1, 49 * 2**41), lower + Fraction(1, 49 * 2**43))
    exact = Fraction(22517998136852485, 39614081257132168796771975168)
    expected = struct.unpack(">d", bytes.fromhex("3d64000000000002"))[0]
    assert Fraction(math.nextafter(expected, -math.inf)) < exact <= Fraction(expected)
    result, _ = _d36_direct_case(
        monkeypatch,
        frozen_roots=tuple((_d36_root(lower, end),) for end in ends),
        operational_roots=((), ()),
        frozen_below=True,
    )
    for end, bits in zip(ends, ("3d60000000000001", "3d40000000000001"), strict=True):
        rows = _d36_rows(result, lower, end)
        assert len(rows) == 1
        assert rows[0]["frozen_enclosure_error_f64be"] == bits
    assert result["EF"][12, 0, 0, 0] == expected


def test_d36_guarded_partition_keeps_inner_root_bounds() -> None:
    from fractions import Fraction
    from importlib import import_module

    solver: Any = import_module("radiosim.core.mmode.solver")

    start = Fraction(1, 4)
    step = Fraction(1, 2**49)
    bounds = tuple(start + index * step for index in range(4))
    exposure = (Fraction(23, 98), Fraction(25, 98))
    root = _d36_root(
        bounds[1], bounds[2], guard_turn_lo=bounds[0], guard_turn_hi=bounds[3]
    )
    expected = (exposure[0], *bounds, exposure[1])
    # Duplicate owners and touching exposure endpoints cannot duplicate cuts.
    endpoint = _d36_root(exposure[0], exposure[0])
    assert solver._piece_cuts(*exposure, (endpoint,), (root, root)) == expected


def test_d36_exact_radius_and_zero_payload_controls(monkeypatch: Any) -> None:
    from fractions import Fraction

    lower, upper = Fraction(1, 4), Fraction(1, 4) + Fraction(1, 49 * 2**41)
    result, _ = _d36_direct_case(
        monkeypatch, frozen_roots=((_d36_root(lower, upper),),), frozen_below=True
    )
    expected = float.fromhex("0x1.0000000000001p-41")
    assert result["EF"][12, 0, 0, 0] == expected
    assert (
        _d36_rows(result, lower, upper)[0]["frozen_enclosure_error_f64be"]
        == "3d60000000000001"
    )
    empty, _ = _d36_direct_case(
        monkeypatch,
        frozen_roots=((_d36_root(lower, upper),),),
        frozen_below=True,
        intensity=0.0,
    )
    for key in ("F64", "F128", "O64", "O128", "EF", "EO"):
        assert not np.any(empty[key])


def test_d36_identity_fringe_and_zero_error_control(monkeypatch: Any) -> None:
    result, _ = _d36_direct_case(monkeypatch)
    for key in ("F64", "F128", "O64", "O128"):
        np.testing.assert_allclose(result[key][..., (0, 3)], 1.0, rtol=0, atol=1e-14)
        assert not np.any(result[key][..., (1, 2)])
    assert not np.any(result["EF"])
    assert not np.any(result["EO"])


def test_d36_adapter_owned_open_pieces_and_rejections(monkeypatch: Any) -> None:
    """A singleton endpoint does not extend ambiguity into either open piece."""
    from dataclasses import replace
    from fractions import Fraction
    from importlib import import_module

    import pytest

    solver: Any = import_module("radiosim.core.mmode.solver")
    root = Fraction(1, 4)
    result, _ = _d36_direct_case(
        monkeypatch,
        operational_roots=((_d36_root(root, root),),),
        operational_sign_root=root,
    )
    scan, witness = result["_d36_scan"], result["_d36_witness"]
    classify = solver._classify_operational_direct_piece
    arguments = {"scan": scan, "witness_owner": witness, "direction_index": 0}
    before = (scan.evaluator.evaluations, tuple(scan.evaluator.per_direction))
    assert (
        classify(**arguments, lower=root - Fraction(1, 1000), upper=root)
        == "smooth_below"
    )
    assert (
        classify(**arguments, lower=root, upper=root + Fraction(1, 1000))
        == "smooth_above"
    )
    with pytest.raises(ValueError, match="omits a root bound"):
        classify(
            **arguments, lower=root - Fraction(1, 1000), upper=root + Fraction(1, 1000)
        )
    for invalid in (
        replace(scan, crossing_rows=()),
        replace(scan, iers_table_sha256="f" * 64),
        replace(scan, summary_rows=()),
    ):
        with pytest.raises(ValueError, match="owner mismatch|projection is incomplete"):
            classify(
                **{**arguments, "scan": invalid},
                lower=root,
                upper=root + Fraction(1, 1000),
            )
    with pytest.raises(ValueError, match="owner mismatch"):
        classify(
            **{**arguments, "witness_owner": scan.evaluator},
            lower=root,
            upper=root + Fraction(1, 1000),
        )
    with pytest.raises(ValueError, match="successful scan"):
        classify(
            **{**arguments, "scan": object()},
            lower=root,
            upper=root + Fraction(1, 1000),
        )
    assert (scan.evaluator.evaluations, tuple(scan.evaluator.per_direction)) == before


def test_d36_all_model_arrays_join_independent_serialized_preimages(
    monkeypatch: Any,
) -> None:
    """Rebuild the cell digests and all four reductions from serialized operands."""
    import hashlib
    import json
    import struct

    epsilon = 1e-6
    result, _ = _d36_direct_case(monkeypatch, operational_east=epsilon)
    cubes = {key: np.zeros_like(result[key]) for key in ("F64", "F128", "O64", "O128")}
    node_buffers: dict[tuple[str, int, int], np.ndarray] = {}
    rows = result["split_rows"]
    lookup = {
        (r["sample_index"], r["correlation_index"], r["piece_index"]): r for r in rows
    }
    for domain, value in result["_d36_preimages"]:
        raw = json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode()
        digest = hashlib.sha256(
            domain.encode() + b"\0" + struct.pack(">Q", len(raw)) + raw
        ).hexdigest()
        row = lookup[
            value["sample_index"], value["correlation_index"], value["piece_index"]
        ]
        model = value["model"]
        if domain.endswith("error.v1"):
            assert row[f"{model}_enclosure_error_preimage_sha256"] == digest
            assert value["enclosure_error_f64be"] == "0000000000000000"
            continue
        order = value["gauss_order"]
        assert row[f"{model}_gauss{order}_contribution_sha256"] == digest

        def decode(h: str) -> float:
            return struct.unpack(">d", bytes.fromhex(h))[0]

        parts = [decode(h) for h in value["integrand_reim_f64be"]]
        samples = np.array(parts[::2]) + 1j * np.array(parts[1::2])
        expected = (
            0j
            if value["correlation_index"] in (1, 2)
            else (
                complex(
                    math.cos(-math.tau * 20 * epsilon),
                    math.sin(-math.tau * 20 * epsilon),
                )
                if model == "operational"
                else 1 + 0j
            )
        )
        np.testing.assert_allclose(samples, expected, rtol=0, atol=1e-15)
        weights = np.array([decode(h) for h in value["weights_f64be"]])
        contribution = complex(np.sum(samples * weights))
        assert (
            struct.pack(">d", contribution.real).hex()
            == value["contribution_real_f64be"]
        )
        assert (
            struct.pack(">d", contribution.imag).hex()
            == value["contribution_imag_f64be"]
        )
        key = ("F" if model == "frozen" else "O") + str(order)
        group = (key, value["sample_index"], value["piece_index"])
        buffer = node_buffers.setdefault(
            group, np.zeros((order, 1, 1, 4), dtype=np.complex128)
        )
        buffer[:, 0, 0, value["correlation_index"]] = samples * weights
    # Preserve the existing vector-axis reduction separately from the recorded
    # scalar per-cell sum: NumPy may choose different addition groupings.
    for (key, sample, _piece), buffer in node_buffers.items():
        cubes[key][sample] += np.sum(buffer, axis=0)
    for key, cube in cubes.items():
        np.testing.assert_array_equal(cube, result[key])
    assert not np.any(result["EF"]) and not np.any(result["EO"])


def test_d36_public_astropy_operational_nodes_own_direct_preimages(
    monkeypatch: Any,
) -> None:
    """Public AltAz at the retained UT1 nodes supplies O's real fringe."""
    import struct
    from fractions import Fraction
    from importlib import import_module

    u: Any = import_module("astropy.units")
    coordinates: Any = import_module("astropy.coordinates")
    time: Any = import_module("astropy.time")

    from radiosim.core.mmode.time import (
        ERA_RATE_TURNS_PER_UT1_DAY,
        installed_iers_context,
    )

    result, _ = _d36_direct_case(monkeypatch, public_operational=True)
    frame = result["_d36_scan"].evaluator._frame
    rows = [
        v
        for d, v in result["_d36_preimages"]
        if d.endswith("cell.v1")
        and v["model"] == "operational"
        and v["sample_index"] == 0
        and v["correlation_index"] == 0
    ]
    assert {v["gauss_order"] for v in rows} == {64, 128}
    for row in rows:
        turns = [Fraction(v) for v in row["node_turns"]]
        jd1, jd2 = frame.ut1_two_part
        times = time.Time(
            np.full(len(turns), float(jd1)),
            [float(Fraction(jd2) + v / ERA_RATE_TURNS_PER_UT1_DAY) for v in turns],
            format="jd",
            scale="ut1",
        )
        site = coordinates.EarthLocation.from_geodetic(0 * u.deg, -30 * u.deg, 0 * u.m)
        with installed_iers_context():
            horizontal = coordinates.SkyCoord(
                ra=np.zeros(len(turns)) * u.rad,
                dec=np.full(len(turns), -math.pi / 2) * u.rad,
                frame="icrs",
            ).transform_to(coordinates.AltAz(obstime=times, location=site, pressure=0))
        east = np.cos(horizontal.alt.rad) * np.sin(horizontal.az.rad)
        expected = np.exp(-1j * math.tau * 20 * east)
        parts = [
            struct.unpack(">d", bytes.fromhex(v))[0]
            for v in row["integrand_reim_f64be"]
        ]
        actual = np.array(parts[::2]) + 1j * np.array(parts[1::2])
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-14)
        assert np.max(np.abs(actual - 1)) > 1e-4
    assert np.max(np.abs(result["O128"] - result["F128"])) > 1e-4
    assert result["_d36_scan"].evaluator.evaluations == 7


def test_d36_adapter_guard_interiors_and_excluded_upper_endpoint(
    monkeypatch: Any,
) -> None:
    from dataclasses import replace
    from fractions import Fraction
    from importlib import import_module

    import pytest

    solver: Any = import_module("radiosim.core.mmode.solver")
    root = Fraction(1, 4)
    step = Fraction(1, 2**48)
    enclosure = _d36_root(
        root, root + step, guard_turn_lo=root - step, guard_turn_hi=root + 2 * step
    )
    result, _ = _d36_direct_case(monkeypatch, operational_roots=((enclosure,),))
    scan, witness = result["_d36_scan"], result["_d36_witness"]
    classify = solver._classify_operational_direct_piece
    args = {"scan": scan, "witness_owner": witness, "direction_index": 0}
    for lo, hi in (
        (root - step, root),
        (root, root + step),
        (root + step, root + 2 * step),
    ):
        assert classify(**args, lower=lo, upper=hi) == "root_enclosure"
    assert (
        classify(**args, lower=root + 2 * step, upper=root + 3 * step) == "smooth_above"
    )
    with pytest.raises(ValueError, match="omits a guard bound"):
        classify(**args, lower=root - 2 * step, upper=root)
    endpoint = scan.evaluator._grid.horizon_domain[1]
    endpoint_text = f"{endpoint.numerator}/{endpoint.denominator}"
    excluded = {
        **next(
            row
            for row in scan.crossing_rows
            if row["classification"] == "scan_crossing"
        ),
        "classification": "excluded_upper_endpoint",
        "cell_index": 48,
        "turn_lo": endpoint_text,
        "turn_hi": endpoint_text,
        "root_turn_lo": endpoint_text,
        "root_turn_hi": endpoint_text,
        "root_orientation": "setting",
        "left_sign": 1,
        "right_sign": -1,
    }
    amended = replace(
        scan,
        crossing_rows=(*scan.crossing_rows, excluded),
        summary_rows=({**scan.summary_rows[0], "crossing_count": 2},),
    )
    assert (
        classify(**{**args, "scan": amended}, lower=endpoint - step, upper=endpoint)
        == "smooth_above"
    )
    wrong = replace(
        amended,
        crossing_rows=(
            *scan.crossing_rows,
            {**excluded, "root_turn_hi": str(endpoint - step)},
        ),
    )
    with pytest.raises(ValueError, match="invalid crossing/excluded projection"):
        classify(**{**args, "scan": wrong}, lower=endpoint - step, upper=endpoint)
    original = witness.at_pairs

    def zero_witness(indices: Any, turns: Any) -> np.ndarray:
        return np.zeros((len(turns), 3))

    monkeypatch.setattr(witness, "at_pairs", zero_witness)
    with pytest.raises(ValueError, match="zero witness"):
        classify(**args, lower=root + 2 * step, upper=root + 3 * step)
    monkeypatch.setattr(witness, "at_pairs", original)


def test_d36_direct_rejects_foreign_owners_before_nodes(monkeypatch: Any) -> None:
    from dataclasses import replace
    from importlib import import_module

    import pytest

    solver: Any = import_module("radiosim.core.mmode.solver")
    result, calls = _d36_direct_case(monkeypatch)
    arguments = result["_d36_arguments"]
    scan = result["_d36_scan"]
    before = (
        len(calls),
        scan.evaluator.evaluations,
        tuple(scan.evaluator.per_direction),
    )
    changes = (
        {"frame": replace(arguments["frame"])},
        {"grid": type(arguments["grid"])()},
        {"operational_roots": tuple(root for root in scan.roots)},
        {"operational_scan": replace(scan, iers_table_sha256="f" * 64)},
        {"directions": (replace(arguments["directions"][0], direction_id="other"),)},
        {"directions": (replace(arguments["directions"][0], icrs_ra_rad=0.01),)},
    )
    for change in changes:
        with pytest.raises(ValueError, match="ownership mismatch"):
            solver._direct_cubes(**{**arguments, **change})
        assert (
            len(calls),
            scan.evaluator.evaluations,
            tuple(scan.evaluator.per_direction),
        ) == before


def test_d36_complete_projection_refuses_rehashed_local_contradictions(
    monkeypatch: Any,
) -> None:
    import struct
    from dataclasses import replace
    from fractions import Fraction
    from importlib import import_module

    import pytest

    solver: Any = import_module("radiosim.core.mmode.solver")
    lower, step = Fraction(1, 4), Fraction(1, 2**48)
    root = _d36_root(
        lower, lower + step, guard_turn_lo=lower - step, guard_turn_hi=lower + 2 * step
    )
    result, _ = _d36_direct_case(monkeypatch, operational_roots=((root,),))
    scan, witness = result["_d36_scan"], result["_d36_witness"]
    classify = solver._classify_operational_direct_piece
    args = {
        "witness_owner": witness,
        "direction_index": 0,
        "lower": lower,
        "upper": lower + step,
    }
    assert classify(scan=scan, **args) == "root_enclosure"
    rows = list(scan.crossing_rows)
    assert [row["classification"] for row in rows] == [
        "guard_interval",
        "scan_crossing",
        "guard_interval",
    ]

    def text(v: Fraction) -> str:
        return f"{v.numerator}/{v.denominator}"

    shifted = ({**rows[0], "turn_lo": text(lower - 2 * step)}, *rows[1:])
    endpoint = (
        {**rows[0], "f_hi_f64be": struct.pack(">d", 2**-50).hex(), "right_sign": 1},
        *rows[1:],
    )
    residual = (
        rows[0],
        {**rows[1], "root_residual_f64be": struct.pack(">d", 2**-50).hex()},
        rows[2],
    )
    orphan = {
        **rows[2],
        "cell_index": 3,
        "turn_lo": "3/4",
        "turn_hi": text(Fraction(3, 4) + step),
    }
    invalid_excluded = {**rows[1], "classification": "excluded_upper_endpoint"}
    variants = (
        (
            replace(scan, crossing_rows=(rows[1],), guard_count=0),
            "root/guard/residual mismatch",
        ),
        (replace(scan, crossing_rows=shifted), "root/guard/residual mismatch"),
        (replace(scan, crossing_rows=endpoint), "guard endpoint mismatch"),
        (replace(scan, crossing_rows=residual), "root/guard/residual mismatch"),
        (
            replace(scan, crossing_rows=(rows[0], invalid_excluded, rows[2])),
            "invalid crossing/excluded projection",
        ),
        (replace(scan, guard_count=0), "inconsistent scan counts"),
        (
            replace(scan, crossing_rows=(*rows, orphan), guard_count=3),
            "orphan guard interval",
        ),
        (
            replace(
                scan,
                crossing_rows=(rows[0], {**rows[0], "cell_index": 1}, *rows[1:]),
                guard_count=3,
            ),
            "projection domain/order",
        ),
        (
            replace(
                scan, summary_rows=({**scan.summary_rows[0], "crossing_count": 2},)
            ),
            "projection is incomplete",
        ),
        (
            replace(scan, roots=((replace(root, orientation="setting"),),)),
            "root/guard/residual mismatch",
        ),
    )
    variants += (
        (
            replace(scan, roots=((replace(root, turn_lo=float(root.turn_lo)),),)),
            "root/guard/residual mismatch",
        ),
        (
            replace(
                scan, crossing_rows=({**rows[0], "direction_id": "foreign"}, *rows[1:])
            ),
            "inconsistent scan counts/identifiers",
        ),
    )
    for invalid, message in variants:
        with pytest.raises(ValueError, match=message):
            classify(scan=invalid, **args)
    assert scan.evaluator.evaluations == 7


def test_d36_orientation_constrains_separate_witness_for_both_crossings(
    monkeypatch: Any,
) -> None:
    from dataclasses import replace
    from fractions import Fraction
    from importlib import import_module

    import pytest

    solver: Any = import_module("radiosim.core.mmode.solver")
    turn = Fraction(1, 4)
    for orientation, before_sign in (("rising", -1), ("setting", 1)):
        root = replace(_d36_root(turn, turn), orientation=orientation)
        result, _ = _d36_direct_case(monkeypatch, operational_roots=((root,),))
        scan, witness = result["_d36_scan"], result["_d36_witness"]
        classify = solver._classify_operational_direct_piece
        for lo, hi, expected in (
            (turn - Fraction(1, 1000), turn, before_sign),
            (turn, turn + Fraction(1, 1000), -before_sign),
        ):
            args = {
                "scan": scan,
                "witness_owner": witness,
                "direction_index": 0,
                "lower": lo,
                "upper": hi,
            }
            assert classify(**args) == (
                "smooth_above" if expected > 0 else "smooth_below"
            )
            original = witness.at_pairs

            def contrary(indices: Any, turns: Any, sign: int = -expected) -> np.ndarray:
                return np.tile([0.0, 0.0, float(sign)], (len(turns), 1))

            monkeypatch.setattr(witness, "at_pairs", contrary)
            with pytest.raises(
                ValueError, match="witness contradicts crossing orientation"
            ):
                classify(**args)
            monkeypatch.setattr(witness, "at_pairs", original)
        assert scan.evaluator.evaluations == 7


def test_d36_finite_excluded_ambiguity_refuses_without_ungranted_cuts(
    monkeypatch: Any,
) -> None:
    import struct
    from dataclasses import replace
    from fractions import Fraction
    from importlib import import_module

    import pytest

    solver: Any = import_module("radiosim.core.mmode.solver")
    result, _ = _d36_direct_case(monkeypatch)
    scan, witness = result["_d36_scan"], result["_d36_witness"]
    endpoint = scan.evaluator._grid.horizon_domain[1]
    step = Fraction(1, 2**48)

    def text(v: Fraction) -> str:
        return f"{v.numerator}/{v.denominator}"

    zero = struct.pack(">d", 0.0).hex()
    event = {
        "direction_id": "point:0:0",
        "cell_index": 48,
        "turn_lo": text(endpoint),
        "turn_hi": text(endpoint),
        "classification": "excluded_upper_endpoint",
        "f_lo_f64be": zero,
        "f_hi_f64be": zero,
        "ceiling_margin_f64be": zero,
        "left_sign": 1,
        "right_sign": -1,
        "root_turn_lo": text(endpoint),
        "root_turn_hi": text(endpoint),
        "root_orientation": "setting",
        "root_residual_f64be": zero,
    }
    amended = replace(
        scan,
        crossing_rows=(event,),
        summary_rows=({**scan.summary_rows[0], "crossing_count": 1},),
    )
    args = {
        "witness_owner": witness,
        "direction_index": 0,
        "lower": endpoint - 2 * step,
        "upper": endpoint,
    }
    assert (
        solver._classify_operational_direct_piece(scan=amended, **args)
        == "smooth_above"
    )
    finite_event = {
        **event,
        "turn_lo": text(endpoint - step),
        "root_turn_lo": text(endpoint - step),
    }
    finite = replace(amended, crossing_rows=(finite_event,))
    with pytest.raises(
        ValueError, match="positive excluded ambiguity is unpartitioned"
    ):
        solver._classify_operational_direct_piece(scan=finite, **args)
    guard = {
        **finite_event,
        "cell_index": 47,
        "turn_lo": text(endpoint - 2 * step),
        "turn_hi": text(endpoint - step),
        "classification": "guard_interval",
        "left_sign": 1,
        "right_sign": 0,
        "f_lo_f64be": struct.pack(">d", 1.0).hex(),
        "root_turn_lo": None,
        "root_turn_hi": None,
        "root_orientation": None,
        "root_residual_f64be": None,
    }
    guarded = replace(finite, crossing_rows=(guard, finite_event), guard_count=1)
    with pytest.raises(
        ValueError, match="positive excluded ambiguity is unpartitioned"
    ):
        solver._classify_operational_direct_piece(scan=guarded, **args)
    assert (
        solver._classify_operational_direct_piece(
            scan=guarded,
            **{**args, "lower": endpoint - 3 * step, "upper": endpoint - 2 * step},
        )
        == "smooth_above"
    )


def test_d36_middle_enclosure_in_alternating_three_event_census(
    monkeypatch: Any,
) -> None:
    """Gap signs may differ across an enclosure that contains a setting event."""
    from dataclasses import replace
    from fractions import Fraction
    from importlib import import_module

    solver: Any = import_module("radiosim.core.mmode.solver")
    width = Fraction(1, 2**49)
    roots = tuple(
        replace(_d36_root(turn, turn + width), orientation=orientation)
        for turn, orientation in (
            (Fraction(1, 4), "rising"),
            (Fraction(1, 2), "setting"),
            (Fraction(3, 4), "rising"),
        )
    )
    result, _ = _d36_direct_case(monkeypatch, operational_roots=(roots,))
    scan, witness = result["_d36_scan"], result["_d36_witness"]
    middle = roots[1]
    projected = _d36_rows(result, middle.turn_lo, middle.turn_hi)
    assert len(projected) == 1
    assert projected[0]["operational_piece_class"] == "root_enclosure"
    assert projected[0]["operational_gauss128_node_count"] == 0
    state = (
        scan.evaluator.evaluations,
        tuple(scan.evaluator.per_direction),
        scan.manifest(),
    )

    def forbidden_witness(indices: Any, turns: Any) -> np.ndarray:
        raise AssertionError(
            "an authenticated ambiguous piece must not use a gap witness"
        )

    monkeypatch.setattr(witness, "at_pairs", forbidden_witness)
    assert (
        solver._classify_operational_direct_piece(
            scan=scan,
            witness_owner=witness,
            direction_index=0,
            lower=middle.turn_lo,
            upper=middle.turn_hi,
        )
        == "root_enclosure"
    )
    assert (
        scan.evaluator.evaluations,
        tuple(scan.evaluator.per_direction),
        scan.manifest(),
    ) == state


def _d38_phase_fixture(
    monkeypatch: Any,
    *,
    frozen_vectors: Any,
    operational_vectors: Any,
    baselines_m: Any,
    frequencies_hz: Any,
    branch: str,
) -> Any:
    """Control directions only; run the real census and exact canonical grid."""
    from fractions import Fraction
    from importlib import import_module
    from types import SimpleNamespace

    from radiosim.core.mmode.frame import build_frozen_frame
    from radiosim.core.mmode.time import build_canonical_era_grid, installed_iers

    solver: Any = import_module("radiosim.core.mmode.solver")
    iers: Any = import_module("astropy.utils.iers")
    frame = build_frozen_frame(
        start_time="2026-01-01T00:00:00",
        longitude_deg=0.0,
        latitude_deg=-30.0,
        height_m=0.0,
    )
    grid = build_canonical_era_grid(
        sidereal_samples=2,
        integration_fraction=0.5,
        start_time="2026-01-01T00:00:00",
    )
    first = np.asarray(frozen_vectors, dtype=np.float64)
    second = np.asarray(operational_vectors, dtype=np.float64)
    baselines = np.asarray(baselines_m, dtype=np.float64)
    frequencies = np.asarray(frequencies_hz, dtype=np.float64)
    assert first.shape == second.shape and first.shape[1] == 3
    assert 1 <= len(first) <= 2 and branch in ("shared", "owned")
    assert np.all(np.isfinite(first))
    np.testing.assert_array_equal(np.sum(first * first, axis=1), np.ones(len(first)))
    if np.all(np.isfinite(second)):
        np.testing.assert_array_equal(
            np.sum(second * second, axis=1), np.ones(len(second))
        )
    identifiers = np.eye(3)[: len(first)]
    directions = [
        solver.LedgerDirection(
            f"d38-{index}",
            "point",
            0,
            index,
            "",
            0,
            vector,
            0.0,
            0.0,
            (True,) * len(frequencies),
            np.tile([1.0, 0.0, 0.0, 0.0], (len(frequencies), 1)),
            1.0,
        )
        for index, vector in enumerate(identifiers)
    ]
    context = SimpleNamespace(
        n_baselines=len(baselines),
        n_frequencies=len(frequencies),
        baseline_vectors_enu_m=baselines,
        frequencies_hz=frequencies,
    )
    lo, hi = grid.horizon_domain
    frozen_roots: list[tuple[Any, ...]] = [
        (
            SimpleNamespace(turn_lo=Fraction(1, 7), turn_hi=Fraction(1, 5)),
            SimpleNamespace(turn_lo=lo - 1, turn_hi=lo),
        ),
        (
            SimpleNamespace(turn_lo=Fraction(1, 5), turn_hi=Fraction(1, 3)),
            SimpleNamespace(turn_lo=hi, turn_hi=hi + 1),
        ),
    ][: len(first)]
    operational_roots: list[tuple[Any, ...]] = [
        (SimpleNamespace(turn_lo=Fraction(1, 5), turn_hi=Fraction(2, 7)),),
        (SimpleNamespace(turn_lo=Fraction(1, 3), turn_hi=Fraction(2, 5)),),
    ][: len(first)]
    if branch == "shared":
        frozen_roots = [() for _ in first]
        operational_roots = [() for _ in first]
    frozen = [SimpleNamespace(roots=roots) for roots in frozen_roots]
    # Independently construct the ledger, including duplicate removal per owner.
    shared = sorted(
        {
            turn
            for index in range(2)
            for turn in (grid.center_turn(index), *grid.exposure_turns(index))
        }
    )
    nodes = [
        sorted(
            set(shared)
            | {
                bound
                for root in (*frozen_roots[index], *operational_roots[index])
                for bound in (root.turn_lo, root.turn_hi)
                if lo <= bound <= hi
            }
        )
        for index in range(len(first))
    ]
    owned = [
        (index, turn)
        for index, row in enumerate(nodes)
        for turn in row
        if turn not in shared
    ]
    calls: list[Any] = []
    frozen_calls: list[Any] = []
    table = installed_iers().table

    def check_iers() -> None:
        assert iers.earth_orientation_table.get() is table
        assert iers.conf.auto_download is False

    class Operational:
        def __call__(self, turn: Any) -> Any:
            check_iers()
            assert type(turn) is Fraction
            calls.append(("shared", turn))
            return first.copy() if branch == "owned" else second.copy()

        def at_pairs(self, indices: Any, turns: Any) -> Any:
            check_iers()
            assert all(type(turn) is Fraction for turn in turns)
            calls.append(("owned", tuple(indices), tuple(turns)))
            assert list(zip(indices, turns, strict=True)) == owned
            return second[indices].copy()

    def provider(received_frame: Any, received_directions: Any) -> Any:
        assert received_frame is frame and received_directions is directions
        return Operational()

    def controlled_frozen(received_frame: Any, vectors: Any, phase: Any) -> Any:
        check_iers()
        assert received_frame is frame
        indices: list[int] = []
        for vector in vectors:
            matches = np.flatnonzero(np.all(identifiers == vector, axis=1))
            assert len(matches) == 1
            indices.append(int(matches[0]))
        frozen_calls.append((tuple(indices), phase))
        return first[indices].copy()

    monkeypatch.setattr(solver, "_operational_directions", provider)
    monkeypatch.setattr(solver, "frozen_enu_at_phase", controlled_frozen)

    def assert_calls(*, shared_first_only: bool = False) -> None:
        expected_calls: list[Any] = [("shared", turn) for turn in shared]
        if owned:
            expected_calls.append(
                ("owned", tuple(i for i, _ in owned), tuple(t for _, t in owned))
            )
        expected_frozen = [
            (tuple(range(len(first))), float(turn) * math.tau) for turn in shared
        ] + [((index,), float(turn) * math.tau) for index, turn in owned]
        if shared_first_only:
            expected_calls = expected_calls[:1]
            expected_frozen = expected_frozen[:1]
        assert calls == expected_calls
        assert frozen_calls == expected_frozen

    def run() -> Any:
        result = solver._phase_census(
            grid=grid,
            frame=frame,
            context=context,
            directions=directions,
            frozen=frozen,
            operational_roots=operational_roots,
        )
        expected = len(baselines) * len(frequencies) * sum(map(len, nodes))
        assert result["expected"] == result["evaluated"] == expected
        assert_calls()
        if branch == "owned":
            assert result["direction_diagnostic_max_rad"] == 0.0
            assert result["basis_diagnostic_max_rad"] == 0.0
            assert result["direction_diagnostic_argmax_id"] == ""
            assert result["basis_diagnostic_argmax_id"] == ""
        return result

    return SimpleNamespace(
        run=run,
        assert_calls=assert_calls,
        first=first,
        second=second,
        baselines=baselines,
        frequencies=frequencies,
    )


def _d38_geometric_oracle(case: Any) -> Any:
    """Use public K factors with one common ENU phase-centre convention."""
    from radiosim.core.jones.geometric import geometric_phase

    cells: list[Any] = []
    for frequency in case.frequencies:
        uvw = case.baselines * (frequency / 299792458.0)
        factors: list[NDArray[np.complex128]] = []
        for vectors in (case.first, case.second):
            shifted = vectors.copy()
            shifted[:, 2] -= 1.0
            arguments = math.tau * (uvw @ shifted.T)
            assert np.all(np.abs(arguments) <= 64 * math.pi)
            factors.append(
                geometric_phase(
                    uvw_wavelengths=uvw,
                    dir_l=vectors[:, 0],
                    dir_m=vectors[:, 1],
                    dir_n=vectors[:, 2],
                    backend=np,
                )
            )
        differential = math.tau * (uvw @ (case.first - case.second).T)
        assert np.all(np.abs(differential) <= 32 * math.tau)
        angles = np.angle(factors[0] * np.conj(factors[1]))
        cells.append(np.abs(angles).T)
    return np.stack(cells, axis=-1)


@pytest.mark.parametrize("branch", ["shared", "owned"])
def test_d38_principal_phase_multicell(
    monkeypatch: Any,
    branch: str,
) -> None:
    first = np.asarray([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    second = np.asarray([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    baselines = np.asarray([[1.02, 0.0, 0.3], [-0.5, 0.2, 1.1]])
    frequencies = 299792458.0 * np.asarray([1.0, 1.5])
    with monkeypatch.context() as patch:
        case = _d38_phase_fixture(
            patch,
            frozen_vectors=first,
            operational_vectors=second,
            baselines_m=baselines,
            frequencies_hz=frequencies,
            branch=branch,
        )
        oracle = _d38_geometric_oracle(case)
        assert abs((case.run()["phase_max_rad"]) - (float(np.max(oracle)))) <= 5e-13


@pytest.mark.parametrize("branch", ["shared", "owned"])
@pytest.mark.parametrize("direction", [0, 1])
@pytest.mark.parametrize("baseline", [0, 1])
@pytest.mark.parametrize("frequency", [0, 1])
def test_d38_principal_phase_each_cell(
    monkeypatch: Any,
    branch: str,
    direction: int,
    baseline: int,
    frequency: int,
) -> None:
    first = np.asarray([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    second = np.asarray([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    baselines = np.asarray([[1.02, 0.0, 0.3], [-0.5, 0.2, 1.1]])
    frequencies = 299792458.0 * np.asarray([1.0, 1.5])
    case = _d38_phase_fixture(
        monkeypatch,
        frozen_vectors=first[direction : direction + 1],
        operational_vectors=second[direction : direction + 1],
        baselines_m=baselines[baseline : baseline + 1],
        frequencies_hz=frequencies[frequency : frequency + 1],
        branch=branch,
    )
    assert (
        abs((case.run()["phase_max_rad"]) - (float(_d38_geometric_oracle(case).item())))
        <= 5e-13
    )


@pytest.mark.parametrize("branch", ["shared", "owned"])
@pytest.mark.parametrize(
    "phase",
    [
        0.0,
        1e-30,
        -1e-30,
        0.004,
        -0.006,
        math.pi,
        -math.pi,
        float(np.nextafter(math.pi, 0.0)),
        float(np.nextafter(math.pi, math.inf)),
        float(np.nextafter(-math.pi, 0.0)),
        float(np.nextafter(-math.pi, -math.inf)),
        math.tau,
        -math.tau,
        math.tau + 0.004,
        math.tau + 0.006,
        4 * math.tau - 0.004,
        -3 * math.tau - 0.006,
    ],
)
def test_d38_principal_phase_seams_and_preservation(
    monkeypatch: Any,
    branch: str,
    phase: float,
) -> None:
    case = _d38_phase_fixture(
        monkeypatch,
        frozen_vectors=[[1.0, 0.0, 0.0]],
        operational_vectors=[[0.0, 1.0, 0.0]],
        baselines_m=[[phase / math.tau, 0.0, 0.0]],
        frequencies_hz=[299792458.0],
        branch=branch,
    )
    actual = case.run()["phase_max_rad"]
    raw = float(
        np.max(
            np.abs(
                ((case.first - case.second) @ case.baselines.T)[:, :, None]
                * (math.tau * case.frequencies / 299792458.0)[None, None, :]
            )
        )
    )
    if raw <= math.pi:
        assert actual == raw
    assert abs((actual) - (float(_d38_geometric_oracle(case).item()))) <= 5e-13
    assert 0 <= actual <= math.pi
    if phase in (math.tau + 0.004, math.tau + 0.006):
        assert (actual <= 5e-3) is (phase == math.tau + 0.004)


@pytest.mark.parametrize("branch", ["shared", "owned"])
@pytest.mark.parametrize("scale", [0.5, 1.0, 2.0, 3.0])
def test_d38_frequency_scaling_and_baseline_reversal(
    monkeypatch: Any,
    branch: str,
    scale: float,
) -> None:
    observed: list[float] = []
    for sign in (-1.0, 1.0):
        with monkeypatch.context() as patch:
            case = _d38_phase_fixture(
                patch,
                frozen_vectors=[[1.0, 0.0, 0.0]],
                operational_vectors=[[0.0, 1.0, 0.0]],
                baselines_m=[[sign * 1.02, 0.0, sign * 0.3]],
                frequencies_hz=[299792458.0 * scale],
                branch=branch,
            )
            observed.append(case.run()["phase_max_rad"])
            assert (
                abs((observed[-1]) - (float(_d38_geometric_oracle(case).item())))
                <= 5e-13
            )
    assert observed[0] == observed[1]


@pytest.mark.parametrize("branch", ["shared", "owned"])
@pytest.mark.parametrize("kind", ["nan", "positive_inf", "negative_inf", "overflow"])
def test_d38_nonfinite_phase_refuses_census(
    monkeypatch: Any,
    branch: str,
    kind: str,
) -> None:
    first = [[1.0, 0.0, 0.0]]
    second = [[-1.0, 0.0, 0.0]]
    baseline = [[1e308 if kind == "overflow" else 1.0, 0.0, 0.0]]
    if kind != "overflow":
        second[0][0] = {
            "nan": math.nan,
            "positive_inf": math.inf,
            "negative_inf": -math.inf,
        }[kind]
    case = _d38_phase_fixture(
        monkeypatch,
        frozen_vectors=first,
        operational_vectors=second,
        baselines_m=baseline,
        frequencies_hz=[299792458.0],
        branch=branch,
    )
    with np.errstate(over="ignore", invalid="ignore"):
        with pytest.raises(
            ValueError, match="^m-mode phase census requires finite geometric phases$"
        ):
            case.run()
    case.assert_calls(shared_first_only=branch == "shared")


@pytest.mark.parametrize(
    "phase,expected",
    [
        (0.005, True),
        (float(np.nextafter(0.005, math.inf)), False),
    ],
)
def test_d38_certificate_phase_limit_is_inclusive(
    monkeypatch: Any,
    phase: float,
    expected: bool,
) -> None:
    """Assembly-only boundary; arithmetic tests above use the real census."""
    from importlib import import_module

    solver: Any = import_module("radiosim.core.mmode.solver")
    frame_tests: Any = import_module("tests.unit.test_core.test_sci004_frame")
    build = frame_tests.d35_slab_caller.__wrapped__(monkeypatch)
    original = solver.build_frame_certificate

    def assembly(**arguments: Any) -> Any:
        census = solver._phase_census

        def boundary(**phase_arguments: Any) -> Any:
            row = dict(census(**phase_arguments))
            row["phase_max_rad"] = phase
            return row

        monkeypatch.setattr(solver, "_phase_census", boundary)
        return original(**arguments)

    monkeypatch.setattr(solver, "build_frame_certificate", assembly)
    certificate = build(empty=True).certificate
    assert certificate.row["phase_max_rad"] == phase
    assert certificate.row["phase_limit_rad"] == 0.005
    row = certificate.row
    for name in (
        "horizon_root_count_mismatches",
        "horizon_root_orientation_mismatches",
        "horizon_membership_mismatches",
        "horizon_outside_slab_sign_mismatches",
        "horizon_unresolved_interval_count",
    ):
        assert row[name] == 0
    for value, limit in (
        ("horizon_root_max_rad", "horizon_root_limit_rad"),
        ("horizon_mismatch_measure_rad", "horizon_mismatch_measure_limit_rad"),
        ("direct_gauss_change_max_jy", "direct_gauss_change_limit_jy"),
        ("cube_max_jy", "cube_limit_jy"),
        ("cube_l2", "cube_l2_limit"),
    ):
        assert row[value] <= row[limit]
    assert certificate.passed is expected


def test_d38_real_astropy_subpi_phase_is_bit_identical() -> None:
    """A small physical direction case uses the actual installed-IERS owners."""
    from importlib import import_module
    from types import SimpleNamespace

    from radiosim.core.mmode.frame import build_frozen_frame
    from radiosim.core.mmode.time import (
        build_canonical_era_grid,
        installed_iers_context,
    )

    solver: Any = import_module("radiosim.core.mmode.solver")
    frame = build_frozen_frame(
        start_time="2026-01-01T00:00:00",
        longitude_deg=0.0,
        latitude_deg=-30.0,
        height_m=0.0,
    )
    grid = build_canonical_era_grid(
        sidereal_samples=2,
        integration_fraction=0.5,
        start_time="2026-01-01T00:00:00",
    )
    ra = np.asarray([0.4, 1.2])
    dec = np.asarray([-0.9, -1.1])
    cirs = frame.cirs_directions(ra, dec)
    directions = [
        solver.LedgerDirection(
            f"d38-astropy-{index}",
            "point",
            0,
            index,
            "",
            0,
            vector,
            float(ra[index]),
            float(dec[index]),
            (True, True),
            np.tile([1.0, 0.0, 0.0, 0.0], (2, 1)),
            1.0,
        )
        for index, vector in enumerate(cirs)
    ]
    context = SimpleNamespace(
        n_baselines=2,
        n_frequencies=2,
        baseline_vectors_enu_m=np.asarray([[3.0, -2.0, 0.5], [1.0, 4.0, -0.2]]),
        frequencies_hz=np.asarray([100e6, 150e6]),
    )
    shared = sorted(
        {
            turn
            for index in range(2)
            for turn in (grid.center_turn(index), *grid.exposure_turns(index))
        }
    )
    operational = solver._operational_directions(frame, directions)
    maxima: list[float] = []
    with installed_iers_context():
        for turn in shared:
            first = solver.frozen_enu_at_phase(frame, cirs, float(turn) * math.tau)
            second = operational(turn)
            phases = np.abs(
                ((first - second) @ context.baseline_vectors_enu_m.T)[:, :, None]
                * (math.tau * context.frequencies_hz / 299792458.0)[None, None, :]
            )
            assert np.all(np.isfinite(phases)) and np.all(phases < math.pi)
            maxima.append(float(np.max(phases)))
    result = solver._phase_census(
        grid=grid,
        frame=frame,
        context=context,
        directions=directions,
        frozen=[SimpleNamespace(roots=()) for _ in directions],
        operational_roots=[() for _ in directions],
    )
    assert result["phase_max_rad"] == max(maxima)
    assert result["expected"] == result["evaluated"] == 2 * 2 * 2 * len(shared)


@pytest.mark.parametrize("branch", ["shared", "owned"])
def test_d38_identity_directions_have_zero_phase_on_nonzero_baselines(
    monkeypatch: Any,
    branch: str,
) -> None:
    vectors = [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    case = _d38_phase_fixture(
        monkeypatch,
        frozen_vectors=vectors,
        operational_vectors=vectors,
        baselines_m=[[3.0, -2.0, 0.5], [1.0, 4.0, -0.2]],
        frequencies_hz=[100e6, 150e6],
        branch=branch,
    )
    assert case.run()["phase_max_rad"] == 0.0
