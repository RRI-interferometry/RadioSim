r"""The m-mode forward solve, its frozen direct oracle, and the all-run gate.

The forward per-``m`` product is

.. math::

    v_{pqfc,m}=\sum_l\left[
    B^I_{pqfc,lm}a^I_{f,lm}
    +\tfrac12B^{(+2)}_{pqfc,lm}a^{(+2)}_{f,lm}
    +\tfrac12B^{(-2)}_{pqfc,lm}a^{(-2)}_{f,lm}
    +B^V_{pqfc,lm}a^V_{f,lm}\right],

of which the scalar subset evaluates the ``I`` term only, and the
exposure-averaged synthesis is

.. math::

    \bar V_k=\sum_{m=-m_{max}}^{m_{max}}w_m v_m e^{+i2\pi m u_k},
    \qquad w_m=\operatorname{sinc}(\pi m\,\Delta u).

The truncation gate (``sci004_two_tier_direct.v6``,
:func:`evaluate_two_tier_gate`) is not a fixture-only diagnostic: it runs on
**every production run**, *before any result or output path is created*.  It
measures four things; which of them decide a pass is stated below.

* Tier 1a compares the same truncated, horizon-free pipeline on the production
  and ``qcheck`` transfer quadratures, ``max|W0 - W_q| <= 1e-8 S + 1e-10 Jy``
  and an L2 ratio of at most ``1e-8``.  Both cubes share every step but the
  quadrature, so this bounds the transfer quadrature error and nothing else.
* Tier 1c compares the horizon-free cube at ``lmax`` and at ``lcheck`` with the
  exact horizon-free direct sum over the same directions and exposures; it
  passes at a residual of at most ``1e-8`` of the largest direct visibility,
  or at most ``1e-3`` of it with a tail that falls fast enough.  It is the
  check that the harmonic sum has converged in ``l``.
* Tier 1b holds the production cube's own quadrature shell (production against
  ``qcheck`` quadrature, the horizon included) to tier 1a's limits.
* Tier 2 measures the published cube ``V0`` against the certificate's
  128-node horizon-split direct cubes at every output cell: the frozen-frame
  ``F128`` with its root-enclosure error ``EF`` (``U = abs(V0 - F128) + EF``)
  and the operational ``O128`` with ``EO`` (``abs(V0 - O128) + EO``).  The
  maximum of the one :data:`TOLERANCE_REFERENCE` names is the run's accuracy
  bound.  With ``execution.mmode.deficit_tolerance`` a fraction, tier 2 passes
  when the bound is at most that fraction of ``max|F128|``; with
  ``recorded_only`` it records the bound and decides nothing.  The deficits at
  ``lmax / 4`` and ``lmax / 2`` are recorded beside it as a diagnostic of how
  the error falls with ``l``; they decide nothing (a horizon's step makes the
  fall slow and uneven, and ``v5`` gated on it and refused the more accurate of
  two runs).

What a pass certifies: every published cell lies within the recorded
``accuracy_bound_jy`` of the reference direct sum over the same exposure (the
measurement is made at every cell, so this is not an estimate), and that bound
is within the document's tolerance.  The tiers 1a, 1b and 1c decide a pass only
under the :data:`TIER_ONE_POLICY` that says so.

One more mandatory step comes ahead of all of it: an authenticated
``FrameApplicabilityCertificate``, computed in memory for every solve, before
harmonic work, with the NumPy direct oracle.  It is not a user-supplied path, a
YAML bypass or a cache lookup, and it has no waiver.  Its frozen census is the
exact-rational analytic construction in :mod:`radiosim.core.mmode.frame`; its
operational census is the certified-ceiling scan in the same
module, complete via the frozen ``L_op`` derivative ceiling and consuming
only the public Astropy transform.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, fields, replace
from dataclasses import field as dataclass_field
from fractions import Fraction
from importlib import import_module
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final

import numpy as np

from radiosim.core.mmode.frame import (
    FrozenFrame,
    FrozenHorizonTrajectory,
    HorizonRootEnclosure,
    build_frozen_frame,
    frozen_horizon_trajectory,
    scan_operational_horizon,
    strict_horizon_indicator,
    strict_horizon_visible,
)
from radiosim.core.mmode.time import CanonicalEraGrid
from radiosim.core.mmode.types import (
    CONVENTION_IDENTITY,
    FIELD_ORDER,
    MMODE_CONVENTION,
    MMODE_EXECUTION_POLICY,
    MMODE_EXPANSION_TANGENT_FRAME,
    MMODE_FRAME_MODEL,
    MMODE_HARMONIC_CONVENTION,
    MMODE_QUADRATURE_POLICY,
    MMODE_STOKES_BRIDGE,
    MMODE_TANGENT_FRAME_M1,
    MMODE_TIME_GRID_CONVENTION,
    MMODE_TRUNCATION_POLICY,
    STOKES_COMPONENT_ORDER,
    TAU,
    MModeDimensions,
    array_digest,
    canonical_json,
    canonical_rational,
    decode_f64be,
    domain_digest,
    f64be,
    object_digest,
    streamed_domain_digest,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from radiosim.simulator.base import SkySolveOutcome, SkySolveRequest

__all__ = [
    "HORIZON_FREE_ABSOLUTE_FLOOR_JY",
    "HORIZON_FREE_L2_LIMIT",
    "HORIZON_FREE_RELATIVE_LIMIT",
    "HORIZON_FREE_TAIL_FACTOR_MINIMUM",
    "HORIZON_FREE_TAIL_RESIDUAL_FRACTION",
    "HORIZON_FREE_TAIL_ORDER",
    "TIER_ONE_POLICIES",
    "TIER_ONE_POLICY",
    "TOLERANCE_REFERENCE",
    "TOLERANCE_REFERENCES",
    "TWO_TIER_PREDICATE_ID",
    "DirectGateRecord",
    "FrameCertificate",
    "MModeFrameCertificateFailed",
    "LedgerDirection",
    "MModeSolverSnapshot",
    "build_direction_ledger",
    "build_frame_certificate",
    "build_input_identity",
    "build_m1_evidence",
    "transfer_sample_rows",
    "evaluate_two_tier_gate",
    "horizon_free_direct_cube",
    "magnitude_ceiling",
    "solve_mmode",
    "PolarizedFixtureOutcome",
    "polarized_direct_cube",
    "solve_polarized_fixture",
    "BackendComplex128Resolution",
    "MModeBlockSchedule",
    "MModeMemoryEstimate",
    "SCHEDULE_DIGEST_DOMAIN",
    "SPIN_FIELD_WEIGHTS",
    "contract_per_m_block",
    "estimate_mmode_memory",
    "forward_per_m_product",
    "require_backend_complex128",
    "schedule_mmode_blocks",
    "synthesize_time_series",
]

#: The two-tier predicate identifier.
TWO_TIER_PREDICATE_ID: Final = "sci004_two_tier_direct.v6"

#: The fixed tier-1a limits.
HORIZON_FREE_RELATIVE_LIMIT: Final[float] = 1e-8
HORIZON_FREE_ABSOLUTE_FLOOR_JY: Final[float] = 1e-10
HORIZON_FREE_L2_LIMIT: Final[float] = 1e-8

#: Which direct sum tier 2's bound and the document's tolerance refer to.
#: ``operational_direct``: the certificate's 128-node direct sum through the
#: Astropy transforms (``O128``, ``EO``), the sum ``rime`` evaluates when its own
#: exposure average is resolved.  ``frozen_direct``: the frozen-frame sum
#: (``F128``, ``EF``), the model the harmonic expansion truncates.
TOLERANCE_REFERENCES: Final[tuple[str, ...]] = ("operational_direct", "frozen_direct")

#: The reading this release uses (row M1, owner question Q2, provisional).
TOLERANCE_REFERENCE: Final = "operational_direct"

#: Whether tiers 1a, 1b and 1c decide a pass.  ``recorded``: measured, recorded
#: and printed, never deciding.  ``gating_1c_residual``: 1a and 1b decide, and
#: 1c decides on its residual alone (at most
#: ``HORIZON_FREE_TAIL_RESIDUAL_FRACTION`` of the largest horizon-free direct
#: visibility).  ``gating_v5``: all three decide as in ``v5``, tier 1c's tail
#: clause included.
TIER_ONE_POLICIES: Final[tuple[str, ...]] = (
    "recorded",
    "gating_1c_residual",
    "gating_v5",
)

#: The policy this release uses (row M1, owner question Q3, provisional).
TIER_ONE_POLICY: Final = "recorded"

#: Tier 1c's tail floor.  Unless the horizon-free truncation residual at
#: ``lmax`` is already at most ``HORIZON_FREE_RELATIVE_LIMIT`` of the largest
#: horizon-free direct visibility, it must fall from ``lmax`` to
#: ``lcheck`` by at least ``max((lcheck / lmax) ** HORIZON_FREE_TAIL_ORDER,
#: HORIZON_FREE_TAIL_FACTOR_MINIMUM)``.  A kernel that is smooth on the sphere
#: converges faster than any power of ``l``; the ``ludwig3`` window of the
#: horizon-free kernel joins ``1`` with seven continuous derivatives, and a receptor frame
#: singular inside the beam (``celestial`` at a visible celestial pole,
#: ``az_za`` at the zenith) converges roughly as ``l**-2`` with a residual that
#: rises and falls by factors of two to four between neighbouring degrees.  The
#: minimum keeps that fluctuation from passing at a large ``lmax``, where
#: ``lcheck / lmax`` tends to ``1.125``.  Measured on 16 refused and 20 passing
#: cases: refused tail factors at most 3.85, passing ones (with the residual
#: above the limit) at least 11.9.  (These cases and the 880 below were measured
#: before :func:`_singular_point_windows` existed, so with the singular points
#: in the kernel, as they still are for a source too close to one.)
#:
#: A tail factor alone bounds no residual: where the fringe and the beam are not
#: yet resolved at ``lmax`` the smooth part of the kernel falls fast and carries
#: the factor over the floor whatever the residual, and hides a singular basis
#: underneath.  So a tail pass must also carry a residual of at most
#: ``HORIZON_FREE_TAIL_RESIDUAL_FRACTION`` of the largest horizon-free direct
#: visibility ``V``.  Both tier-1c limits are relative to ``V`` with no absolute
#: floor (the first is ``HORIZON_FREE_RELATIVE_LIMIT * V``), so a sky scaled by
#: any factor gets the same decision: the forward model is linear in flux and
#: its rounding noise is relative too (converged residuals measured 1.9e-14 to
#: 1.6e-13 of ``V``, five orders below the first limit), and a sky with no
#: contribution has an exactly zero residual.  In 880 cells scanned
#: (two antennas, baselines 6 to 24 m, ``lmax`` 8 to 32, quadrature ``nside`` 8
#: and 16, three frames, scalar beam and short dipole, polarized and not) every
#: singular-basis cell then fails, the smallest singular residual being 2.2e-3
#: of the largest visibility, while the ``ludwig3`` window artefact of the
#: three-antenna fixture at ``lmax = 16`` (2.9e-4) and the pinned families
#: (7e-6) pass.
HORIZON_FREE_TAIL_ORDER: Final[float] = 6.0
HORIZON_FREE_TAIL_FACTOR_MINIMUM: Final[float] = 5.0
HORIZON_FREE_TAIL_RESIDUAL_FRACTION: Final[float] = 1e-3

#: The fixed frame budgets.
FRAME_PHASE_LIMIT_RAD: Final[float] = 5e-3
FRAME_ROOT_LIMIT_RAD: Final[float] = 2e-5
FRAME_CUBE_RELATIVE_LIMIT: Final[float] = 5e-5
FRAME_CUBE_FLOOR_JY: Final[float] = 1e-10
FRAME_GAUSS_CHANGE_RELATIVE_LIMIT: Final[float] = 1e-11

#: The frame-certificate rejection template, rendered as exactly one
#: line with lower-case scientific notation.
FRAME_CERTIFICATE_FAILURE_TEMPLATE: Final = (
    "execution.simulator='mmode' frame certificate failed: "
    "phase_max={phase:.6e} rad (limit=5.000000e-03 rad); "
    "horizon_root_count_mismatches={root_count:d}; "
    "horizon_root_orientation_mismatches={orientation:d}; "
    "horizon_membership_mismatches={membership:d}; "
    "horizon_outside_slab_sign_mismatches={outside_sign:d}; "
    "horizon_unresolved_intervals={unresolved:d}; "
    "horizon_root_max={root_max:.6e} rad (limit=2.000000e-05 rad); "
    "horizon_mismatch_measure={mismatch_measure:.6e} rad "
    "(limit={mismatch_limit:.6e} rad); "
    "cube_max={cube_max:.6e} Jy (limit={cube_limit:.6e} Jy); "
    "cube_l2={cube_l2:.6e} (limit=5.000000e-05)."
)


# ---------------------------------------------------------------------------
# Tagged solver snapshot
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class DirectGateRecord:
    """The ``sci004_two_tier_direct.v6`` every-run gate record.

    Tier 1a: the same pipeline evaluated with the horizon factor replaced by
    ``H === 1`` on the production and ``qcheck`` quadratures gives ``W0`` and
    ``W_q``, and their difference is held to ``1e-8``.  The two cubes share
    the block table, the sky coefficients, the contraction and the synthesis,
    so a sign, normalization, weight, packing or dropped-mode defect in any of
    those appears in both and cancels: tier 1a bounds the transfer quadrature
    error only.  Defects of the harmonic pipeline are what tier 1c can see: its
    direct sum shares only the kernel and the resolved sky with it.

    Tier 1b holds the production cube's quadrature shell to the same limits.
    The horizon's step is integrated on the half sphere above it, where the
    kernel is smooth, so this shell converges as tier 1a's does; before ``v5``
    the step crossed the quadrature's rings and the shell was recorded only.

    Tier 1c measures what tier 1a cannot: whether the horizon-free harmonic
    sum has converged in ``l``.  Tier 1a compares two quadratures of the same
    truncated sum, so a kernel that converges slowly passes it.  Tier 1c
    compares the ``qcheck`` horizon-free cube at ``lmax`` and at the reserved
    ``lcheck`` with an exact horizon-free direct sum over the same directions
    and exposures.  It passes when the residual at ``lmax`` is at most
    ``1e-8`` of the largest direct visibility ``V``, or when it is at most
    ``1e-3 * V`` *and* falls from ``lmax`` to ``lcheck`` by at least
    ``max((lcheck / lmax) ** 6, 5)``.  A receptor frame singular inside the
    beam converges about as ``l**-2``; in every case measured it failed the
    tier, either on the tail factor or on the residual.

    Tier 2 measures the published cube against the certificate's own retained
    128-node direct cubes, never an alternate recomputation or a subset, at
    every cell: ``deficit_max_jy`` is ``max(abs(V0 - F128) + EF)`` (frozen
    frame) and ``operational_deficit_max_jy`` is ``max(abs(V0 - O128) + EO)``
    (the Astropy transforms).  ``accuracy_bound_jy`` is the one of the two that
    ``tolerance_reference`` names.  ``deficit_tolerance`` is the document's
    ``execution.mmode.deficit_tolerance``, ``None`` for ``"recorded_only"``;
    ``tier_2_pass`` is ``accuracy_bound_jy <= deficit_tolerance *
    reference_max_jy``, and true without a tolerance.  The deficits at
    ``lmax / 4`` and ``lmax / 2`` and their ``convergence_factor`` are a
    diagnostic of the fall with ``l`` and decide nothing.

    ``tier_one_policy`` says whether tiers 1a, 1b and 1c decide (see
    :data:`TIER_ONE_POLICIES`); ``tier_1c_pass`` is the tier's outcome under
    that policy's rule (the residual alone under ``gating_1c_residual``, the
    ``v5`` rule otherwise).  ``pass_`` is ``tier_2_pass``, and with a gating
    policy also the three tier-1 outcomes.

    A pass certifies that every published cell lies within
    ``accuracy_bound_jy`` of the reference direct sum over the same exposure,
    and that the bound is within the stated tolerance.
    """

    predicate_id: str
    reference_cube_sha256: str
    candidate_cube_sha256: str
    reference_error_cube_sha256: str
    horizon_free_cube_sha256: str
    horizon_free_qcheck_cube_sha256: str
    quadrature_shell_cube_sha256: str
    expected_cell_count: int
    compared_finite_cell_count: int
    evaluated_error_cell_count: int
    numerical_scale_jy: float
    horizon_free_shell_max_jy: float
    horizon_free_shell_l2: float
    horizon_free_shell_max_limit_jy: float
    horizon_free_shell_l2_limit: float
    quadrature_shell_max_jy: float
    quadrature_shell_l2: float
    quadrature_shell_max_limit_jy: float
    horizon_free_direct_cube_sha256: str
    truncation_lmax: int
    truncation_lcheck: int
    horizon_free_direct_quadrature_jy: float
    horizon_free_truncation_jy: float
    horizon_free_truncation_check_jy: float
    horizon_free_truncation_limit_jy: float
    horizon_free_tail_factor: float
    horizon_free_tail_factor_floor: float
    horizon_free_tail_residual_limit_jy: float
    horizon_free_direct_max_jy: float
    reference_scale_jy: float
    deficit_max_jy: float
    deficit_l2: float
    operational_deficit_max_jy: float
    deficit_max_quarter_jy: float
    deficit_max_half_jy: float
    convergence_factor: float
    reference_max_jy: float
    tolerance_reference: str
    accuracy_bound_jy: float
    deficit_tolerance: float | None
    tier_one_policy: str
    tier_1a_pass: bool
    tier_1b_pass: bool
    tier_1c_pass: bool
    tier_2_pass: bool
    pass_: bool

    def as_mapping(self) -> dict[str, Any]:
        """Return the exact ``direct_comparison`` key order."""
        return {
            "predicate_id": self.predicate_id,
            "reference_cube_sha256": self.reference_cube_sha256,
            "candidate_cube_sha256": self.candidate_cube_sha256,
            "reference_error_cube_sha256": self.reference_error_cube_sha256,
            "horizon_free_cube_sha256": self.horizon_free_cube_sha256,
            "horizon_free_qcheck_cube_sha256": self.horizon_free_qcheck_cube_sha256,
            "quadrature_shell_cube_sha256": self.quadrature_shell_cube_sha256,
            "expected_cell_count": self.expected_cell_count,
            "compared_finite_cell_count": self.compared_finite_cell_count,
            "evaluated_error_cell_count": self.evaluated_error_cell_count,
            "numerical_scale_jy": self.numerical_scale_jy,
            "horizon_free_shell_max_jy": self.horizon_free_shell_max_jy,
            "horizon_free_shell_l2": self.horizon_free_shell_l2,
            "horizon_free_shell_max_limit_jy": self.horizon_free_shell_max_limit_jy,
            "horizon_free_shell_l2_limit": self.horizon_free_shell_l2_limit,
            "quadrature_shell_max_jy": self.quadrature_shell_max_jy,
            "quadrature_shell_l2": self.quadrature_shell_l2,
            "quadrature_shell_max_limit_jy": self.quadrature_shell_max_limit_jy,
            "horizon_free_direct_cube_sha256": self.horizon_free_direct_cube_sha256,
            "truncation_lmax": self.truncation_lmax,
            "truncation_lcheck": self.truncation_lcheck,
            "horizon_free_direct_quadrature_jy": (
                self.horizon_free_direct_quadrature_jy
            ),
            "horizon_free_truncation_jy": self.horizon_free_truncation_jy,
            "horizon_free_truncation_check_jy": self.horizon_free_truncation_check_jy,
            "horizon_free_truncation_limit_jy": self.horizon_free_truncation_limit_jy,
            "horizon_free_tail_factor": self.horizon_free_tail_factor,
            "horizon_free_tail_factor_floor": self.horizon_free_tail_factor_floor,
            "horizon_free_tail_residual_limit_jy": (
                self.horizon_free_tail_residual_limit_jy
            ),
            "horizon_free_direct_max_jy": self.horizon_free_direct_max_jy,
            "reference_scale_jy": self.reference_scale_jy,
            "deficit_max_jy": self.deficit_max_jy,
            "deficit_l2": self.deficit_l2,
            "operational_deficit_max_jy": self.operational_deficit_max_jy,
            "deficit_max_quarter_jy": self.deficit_max_quarter_jy,
            "deficit_max_half_jy": self.deficit_max_half_jy,
            "convergence_factor": self.convergence_factor,
            "reference_max_jy": self.reference_max_jy,
            "tolerance_reference": self.tolerance_reference,
            "accuracy_bound_jy": self.accuracy_bound_jy,
            "deficit_tolerance": self.deficit_tolerance,
            "tier_one_policy": self.tier_one_policy,
            "tier_1a_pass": self.tier_1a_pass,
            "tier_1b_pass": self.tier_1b_pass,
            "tier_1c_pass": self.tier_1c_pass,
            "tier_2_pass": self.tier_2_pass,
            "pass": self.pass_,
        }

    def stored_mapping(self) -> dict[str, Any]:
        """Return :meth:`as_mapping` for JSON, an unbounded ratio as ``None``.

        The two ratios are infinite only when their denominator, a residual of
        an exactly zero sky, is zero.
        """
        return {
            key: None if isinstance(value, float) and math.isinf(value) else value
            for key, value in self.as_mapping().items()
        }

    @classmethod
    def from_stored_mapping(cls, stored: Mapping[str, Any]) -> DirectGateRecord:
        """Rebuild the record :meth:`stored_mapping` was written from.

        Raises
        ------
        ValueError
            The mapping does not have exactly the record's keys, or a value is
            not a finite number, string or boolean of its field's type.
        """
        kinds = {
            "pass" if entry.name == "pass_" else entry.name: str(entry.type)
            for entry in fields(cls)
        }
        if set(stored) != set(kinds):
            raise ValueError("a stored gate record must carry the exact key set")
        if stored.get("predicate_id") != TWO_TIER_PREDICATE_ID:
            raise ValueError(
                f"a stored gate record must be {TWO_TIER_PREDICATE_ID}, not "
                f"{stored.get('predicate_id')!r}; re-run the simulation"
            )
        for name, choices in (
            ("tolerance_reference", TOLERANCE_REFERENCES),
            ("tier_one_policy", TIER_ONE_POLICIES),
        ):
            if stored.get(name) not in choices:
                raise ValueError(f"a stored gate record has an invalid {name}")
        values: dict[str, Any] = {}
        for name, kind in kinds.items():
            value = stored[name]
            ratio = name in ("horizon_free_tail_factor", "convergence_factor")
            if value is None and (ratio or name == "deficit_tolerance"):
                values[name] = math.inf if ratio else None
                continue
            if kind.startswith("float"):
                valid = type(value) in (int, float) and math.isfinite(value)
                value = float(value) if valid else value
            else:
                valid = type(value).__name__ == kind
            if not valid:
                raise ValueError(f"a stored gate record has an invalid {name}")
            values["pass_" if name == "pass" else name] = value
        return cls(**values)


@dataclass(frozen=True, slots=True)
class MModeSolverSnapshot:
    """The m-mode arm of the strict tagged solver record.

    The ``rime`` snapshot is unchanged by the union, and this arm carries the
    exact common fields followed by the exact m-mode block.  Neither
    ``tangent_polarization_frame`` nor ``stokes_v_basis_bridge`` is nullable:
    the second is always ``radiosim.stokes-ne-theta-phi.v1``, and the first is
    the exact six-key tangent-polarization object for a run whose sky carries linear
    polarization, or the exact literal ``not_applicable_scalar_m1`` for a run
    that carries none -- an ``I``/``V``-only payload may omit the
    tangent block, read at the snapshot boundary.
    """

    sky_representation: str
    execution_path: str
    components: tuple[str, ...]
    component_element_counts: tuple[int, ...]
    sidereal_samples: int
    lmax: int
    mmax: int
    quadrature_nside: int
    iers_table_sha256: str
    frame_certificate_sha256: str
    direct_gate: DirectGateRecord
    frozen_gauss128_cube_sha256: str
    frozen_enclosure_error_cube_sha256: str
    #: Same-run phase input identity retained only in the live solver record.
    input_identity_sha256: str
    #: Either the exact six-key tangent-polarization object or the scalar literal.
    tangent_polarization_frame: Any = MMODE_TANGENT_FRAME_M1

    @property
    def solver(self) -> str:
        """Return the registry key this snapshot records."""
        return "mmode"

    @property
    def convention(self) -> str:
        """Return the m-mode execution convention literal."""
        return MMODE_CONVENTION

    def as_mapping(self) -> dict[str, Any]:
        """Return the exact tagged snapshot key set, in order."""
        return {
            "solver": "mmode",
            "sky_representation": self.sky_representation,
            "convention": MMODE_CONVENTION,
            "execution_path": self.execution_path,
            "components": list(self.components),
            "component_element_counts": list(self.component_element_counts),
            "time_grid_convention": MMODE_TIME_GRID_CONVENTION,
            "frame_model": MMODE_FRAME_MODEL,
            "harmonic_convention": MMODE_HARMONIC_CONVENTION,
            "sidereal_samples": self.sidereal_samples,
            "lmax": self.lmax,
            "mmax": self.mmax,
            "quadrature_nside": self.quadrature_nside,
            "quadrature_policy": MMODE_QUADRATURE_POLICY,
            "truncation_policy": MMODE_TRUNCATION_POLICY,
            "tangent_polarization_frame": self.tangent_polarization_frame,
            "stokes_v_basis_bridge": MMODE_STOKES_BRIDGE,
            "iers_table_sha256": self.iers_table_sha256,
            "frame_certificate_sha256": self.frame_certificate_sha256,
            "transform_execution_policy": MMODE_EXECUTION_POLICY,
            "direct_gate": self.direct_gate.stored_mapping(),
        }

    def to_snapshot(self) -> dict[str, Any]:
        """Return the scientific snapshot the result fingerprint hashes."""
        return self.as_mapping()

    def solver_snapshot_sha256(self) -> str:
        """Return ``D("radiosim.mmode-solver-snapshot.v1", J(snapshot))``."""
        return object_digest("radiosim.mmode-solver-snapshot.v1", self.as_mapping())


# ---------------------------------------------------------------------------
# Direction ledger (frozen half)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class DirectionLedgerRow:
    """One canonical direction-ledger row."""

    direction_id: str
    source_kind: str
    component_index: int
    source_index: int
    transfer_role: str
    transfer_nside: int
    cirs_direction: np.ndarray
    active_frequency_mask: tuple[bool, ...]
    resolved_stokes_iau: np.ndarray
    integration_weight: float

    @property
    def active_frequency_count(self) -> int:
        """Return the number of run frequencies this direction contributes at."""
        return int(sum(1 for flag in self.active_frequency_mask if flag))

    def cirs_direction_sha256(self) -> str:
        """Return the array identity of the CIRS three-vector."""
        return array_digest(
            "radiosim.mmode-cirs-direction.v1",
            "cirs_direction",
            ["cartesian"],
            "dimensionless",
            np.asarray(self.cirs_direction, dtype=np.float64),
            dtype="float64-be",
        )

    def direction_input_manifest(self, run_frequency_hz: np.ndarray) -> dict[str, Any]:
        """Return the ``direction_input`` preimage of this row."""
        return {
            "schema_version": "radiosim.mmode-direction-input.v1",
            "direction_id": self.direction_id,
            "source_kind": self.source_kind,
            "component_index": self.component_index,
            "source_index": self.source_index,
            "transfer_role": self.transfer_role,
            "transfer_nside": self.transfer_nside,
            "cirs_direction_f64be": [
                f64be(value) for value in np.asarray(self.cirs_direction).tolist()
            ],
            "run_frequency_hz_f64be": [
                f64be(value)
                for value in np.asarray(run_frequency_hz, dtype=np.float64).tolist()
            ],
            "active_frequency_mask": [
                bool(flag) for flag in self.active_frequency_mask
            ],
            "resolved_stokes_iau_f64be": [
                f64be(value)
                for value in np.asarray(self.resolved_stokes_iau, dtype=np.float64)
                .reshape(-1)
                .tolist()
            ],
            "integration_weight_f64be": f64be(self.integration_weight),
        }


# ---------------------------------------------------------------------------
# Frozen horizon-split direct oracle
# ---------------------------------------------------------------------------


def _gauss_legendre(order: int) -> tuple[np.ndarray, np.ndarray]:
    nodes, weights = np.polynomial.legendre.leggauss(int(order))
    return np.asarray(nodes, dtype=np.float64), np.asarray(weights, dtype=np.float64)


def _classify_piece(
    trajectory: FrozenHorizonTrajectory, lower: Fraction, upper: Fraction
) -> str:
    """Classify one exposure piece as smooth above, smooth below, or ambiguous.

    The frozen census is complete: the exact-rational case analysis proves that
    a trajectory has no root or exactly two, and encloses both.  A piece that
    meets no enclosure therefore keeps one strict sign, and the certified
    interval value at its midpoint gives it.  Only a piece inside an enclosure,
    or one whose midpoint value the certifier cannot separate from zero, is
    ambiguous.

    The sign is not read from the interval value of the whole piece: that
    bounds ``A cos``, ``B sin`` and ``C`` separately, so beside a root, where
    the three cancel, it straddles zero for a piece as wide as an exposure and
    would put the whole exposure under the error disk.
    """
    for root in trajectory.roots:
        if root.turn_lo < upper and lower < root.turn_hi:
            return "root_enclosure"
    middle = (lower + upper) / 2
    value_range = trajectory.value_interval(middle, middle)
    if value_range[0] > 0.0:
        return "smooth_above"
    if value_range[1] < 0.0:
        return "smooth_below"
    return "root_enclosure"


def evaluate_two_tier_gate(
    *,
    mmode_cube: np.ndarray,
    horizon_free_cube: np.ndarray,
    horizon_free_qcheck_cube: np.ndarray,
    quadrature_shell_cube: np.ndarray,
    frozen_gauss128: np.ndarray,
    frozen_enclosure_error: np.ndarray,
    operational_gauss128: np.ndarray,
    operational_enclosure_error: np.ndarray,
    deficit_max_quarter_jy: float,
    deficit_max_half_jy: float,
    horizon_free_check_cube: np.ndarray,
    horizon_free_direct: np.ndarray,
    horizon_free_direct_quadrature_jy: float,
    truncation_lmax: int,
    truncation_lcheck: int,
    deficit_tolerance: float | None,
    tolerance_reference: str,
    tier_one_policy: str,
) -> DirectGateRecord:
    """Evaluate the every-run gate.

    It runs before any result or output path is created.  Tier 1a measures the
    horizon-free shell against ``1e-8`` and tier 1b the production cube's shell
    against the same limits; tier 1c measures the horizon-free truncation
    against the exact horizon-free direct sum (see :class:`DirectGateRecord`).
    Tier 2 measures the published cube against the certificate's direct cubes
    at every cell and passes when the bound ``tolerance_reference`` names is at
    most ``deficit_tolerance`` times the largest frozen direct visibility (always,
    when that is ``None``).  ``tier_one_policy`` says whether the tier-1
    outcomes decide too.

    Under the ``recorded`` policy the decision is monotone in the bound: for
    one document at two ``lmax`` or ``quadrature_nside`` values the reference
    cubes are the same arrays, so a run with the smaller bound passes whenever
    the other one does.

    ``horizon_free_qcheck_cube`` is the ``lmax`` cube tier 1c reads,
    ``horizon_free_check_cube`` the same pipeline at ``(lcheck, mcheck)``, and
    ``horizon_free_direct_quadrature_jy`` the caller's bound on the direct
    sum's own time quadrature, added to both residuals.
    """
    if tolerance_reference not in TOLERANCE_REFERENCES:
        raise ValueError(
            f"tolerance_reference must be one of {TOLERANCE_REFERENCES}, "
            f"not {tolerance_reference!r}"
        )
    if tier_one_policy not in TIER_ONE_POLICIES:
        raise ValueError(
            f"tier_one_policy must be one of {TIER_ONE_POLICIES}, "
            f"not {tier_one_policy!r}"
        )
    candidate = np.asarray(mmode_cube, dtype=np.complex128)
    reference = np.asarray(frozen_gauss128, dtype=np.complex128)
    error = np.asarray(frozen_enclosure_error, dtype=np.float64)
    operational = np.asarray(operational_gauss128, dtype=np.complex128)
    operational_error = np.asarray(operational_enclosure_error, dtype=np.float64)
    horizon_free = np.asarray(horizon_free_cube, dtype=np.complex128)
    horizon_free_qcheck = np.asarray(horizon_free_qcheck_cube, dtype=np.complex128)
    shell = np.asarray(quadrature_shell_cube, dtype=np.complex128)
    horizon_free_check = np.asarray(horizon_free_check_cube, dtype=np.complex128)
    horizon_free_exact = np.asarray(horizon_free_direct, dtype=np.complex128)
    for cube in (
        reference,
        error,
        operational,
        operational_error,
        horizon_free,
        horizon_free_qcheck,
        shell,
        horizon_free_check,
        horizon_free_exact,
    ):
        if cube.shape != candidate.shape:
            raise ValueError("the two-tier gate requires one common [N,B,F,4] shape")
    if candidate.ndim != 4 or candidate.shape[3] != 4:
        raise ValueError("every m-mode cube has exactly four correlations")
    for cube in (
        candidate,
        reference,
        operational,
        horizon_free,
        horizon_free_qcheck,
        shell,
        horizon_free_check,
        horizon_free_exact,
    ):
        if not np.all(np.isfinite(cube)):
            raise ValueError("the two-tier gate requires finite cubes")
    direct_quadrature = float(horizon_free_direct_quadrature_jy)
    if not math.isfinite(direct_quadrature) or direct_quadrature < 0.0:
        raise ValueError("the direct quadrature bound must be finite and non-negative")
    if deficit_tolerance is not None and not (
        math.isfinite(deficit_tolerance) and deficit_tolerance > 0.0
    ):
        raise ValueError("the deficit tolerance must be a positive finite fraction")
    lmax_level, lcheck_level = int(truncation_lmax), int(truncation_lcheck)
    if not 0 < lmax_level < lcheck_level:
        raise ValueError("tier 1c requires 0 < lmax < lcheck")
    for enclosure in (error, operational_error):
        if not np.all(np.isfinite(enclosure)) or np.any(enclosure < 0.0):
            raise ValueError("an enclosure-error cube must be finite and non-negative")

    cells = int(candidate.size)
    root_cells = math.sqrt(cells)

    # -- Tier 1a: the horizon-free shell, gating at 1e-8 --------------------
    numerical_scale = max(1.0, float(np.max(np.abs(horizon_free_qcheck))))
    horizon_free_delta = horizon_free - horizon_free_qcheck
    horizon_free_max = float(np.max(np.abs(horizon_free_delta)))
    horizon_free_l2 = float(
        np.linalg.norm(horizon_free_delta.reshape(-1))
        / max(float(np.linalg.norm(horizon_free_qcheck.reshape(-1))), root_cells)
    )
    horizon_free_max_limit = (
        HORIZON_FREE_RELATIVE_LIMIT * numerical_scale + HORIZON_FREE_ABSOLUTE_FLOOR_JY
    )

    # -- Tier 1c: the horizon-free truncation against the exact direct sum --
    truncation = (
        float(np.max(np.abs(horizon_free_qcheck - horizon_free_exact)))
        + direct_quadrature
    )
    truncation_check = (
        float(np.max(np.abs(horizon_free_check - horizon_free_exact)))
        + direct_quadrature
    )
    tail_factor = truncation / truncation_check if truncation_check > 0.0 else math.inf
    tail_floor = max(
        (lcheck_level / lmax_level) ** HORIZON_FREE_TAIL_ORDER,
        HORIZON_FREE_TAIL_FACTOR_MINIMUM,
    )
    # Both limits scale with the sky: no absolute floor (see the constants).
    direct_max = float(np.max(np.abs(horizon_free_exact)))
    truncation_limit = HORIZON_FREE_RELATIVE_LIMIT * direct_max
    tail_residual_limit = HORIZON_FREE_TAIL_RESIDUAL_FRACTION * direct_max
    if tier_one_policy == "gating_1c_residual":
        tier_one_c = truncation <= tail_residual_limit
    else:
        tier_one_c = truncation <= truncation_limit or (
            tail_factor >= tail_floor and truncation <= tail_residual_limit
        )

    # -- Tier 1b: the production cube's shell, at tier 1a's limits -----------
    shell_delta = candidate - shell
    shell_max = float(np.max(np.abs(shell_delta)))
    shell_l2 = float(
        np.linalg.norm(shell_delta.reshape(-1))
        / max(float(np.linalg.norm(shell.reshape(-1))), root_cells)
    )
    shell_max_limit = (
        HORIZON_FREE_RELATIVE_LIMIT * max(1.0, float(np.max(np.abs(shell))))
        + HORIZON_FREE_ABSOLUTE_FLOOR_JY
    )
    tier_one_b = shell_max <= shell_max_limit and shell_l2 <= HORIZON_FREE_L2_LIMIT

    # -- Tier 2: the published cube's measured error at every cell ----------
    reference_scale = max(1.0, float(np.max(np.abs(reference) + error)))
    deficit = np.abs(candidate - reference) + error
    deficit_max = float(np.max(deficit))
    operational_deficit_max = float(
        np.max(np.abs(candidate - operational) + operational_error)
    )
    deficit_l2 = float(
        np.linalg.norm(deficit.reshape(-1))
        / max(float(np.linalg.norm(reference.reshape(-1))), root_cells)
    )
    quarter = float(deficit_max_quarter_jy)
    half = float(deficit_max_half_jy)
    factor = quarter / deficit_max if deficit_max > 0.0 else math.inf

    tier_one_a = (
        horizon_free_max <= horizon_free_max_limit
        and horizon_free_l2 <= HORIZON_FREE_L2_LIMIT
    )
    # The bound and the tolerance scale with the sky, with no absolute floor.
    reference_max = float(np.max(np.abs(reference)))
    bound = (
        operational_deficit_max
        if tolerance_reference == "operational_direct"
        else deficit_max
    )
    tier_two = deficit_tolerance is None or bound <= deficit_tolerance * reference_max
    tier_one = tier_one_policy == "recorded" or (
        tier_one_a and tier_one_b and tier_one_c
    )
    return DirectGateRecord(
        predicate_id=TWO_TIER_PREDICATE_ID,
        reference_cube_sha256=_cube_identity(reference, "frozen_gauss128"),
        candidate_cube_sha256=_visibility_cube_identity(candidate),
        reference_error_cube_sha256=_error_cube_identity(error),
        horizon_free_cube_sha256=_shell_identity(horizon_free, "horizon_free"),
        horizon_free_qcheck_cube_sha256=_shell_identity(
            horizon_free_qcheck, "horizon_free_qcheck"
        ),
        quadrature_shell_cube_sha256=_shell_identity(shell, "quadrature_shell"),
        expected_cell_count=cells,
        compared_finite_cell_count=cells,
        evaluated_error_cell_count=cells,
        numerical_scale_jy=numerical_scale,
        horizon_free_shell_max_jy=horizon_free_max,
        horizon_free_shell_l2=horizon_free_l2,
        horizon_free_shell_max_limit_jy=horizon_free_max_limit,
        horizon_free_shell_l2_limit=HORIZON_FREE_L2_LIMIT,
        quadrature_shell_max_jy=shell_max,
        quadrature_shell_l2=shell_l2,
        quadrature_shell_max_limit_jy=shell_max_limit,
        horizon_free_direct_cube_sha256=_shell_identity(
            horizon_free_exact, "horizon_free_direct"
        ),
        truncation_lmax=lmax_level,
        truncation_lcheck=lcheck_level,
        horizon_free_direct_quadrature_jy=direct_quadrature,
        horizon_free_truncation_jy=truncation,
        horizon_free_truncation_check_jy=truncation_check,
        horizon_free_truncation_limit_jy=truncation_limit,
        horizon_free_tail_factor=tail_factor,
        horizon_free_tail_factor_floor=tail_floor,
        horizon_free_tail_residual_limit_jy=tail_residual_limit,
        horizon_free_direct_max_jy=direct_max,
        reference_scale_jy=reference_scale,
        deficit_max_jy=deficit_max,
        deficit_l2=deficit_l2,
        operational_deficit_max_jy=operational_deficit_max,
        deficit_max_quarter_jy=quarter,
        deficit_max_half_jy=half,
        convergence_factor=factor,
        reference_max_jy=reference_max,
        tolerance_reference=tolerance_reference,
        accuracy_bound_jy=bound,
        deficit_tolerance=deficit_tolerance,
        tier_one_policy=tier_one_policy,
        tier_1a_pass=bool(tier_one_a),
        tier_1b_pass=bool(tier_one_b),
        tier_1c_pass=bool(tier_one_c),
        tier_2_pass=bool(tier_two),
        pass_=bool(tier_one and tier_two),
    )


_CUBE_AXES: Final[tuple[str, ...]] = (
    "time",
    "baseline",
    "frequency",
    "correlation",
)


def _cube_identity(cube: np.ndarray, role: str) -> str:
    return array_digest(
        "radiosim.mmode-direct-cube.v1",
        role,
        list(_CUBE_AXES),
        "Jy",
        np.asarray(cube, dtype=np.complex128),
        dtype="complex128-be",
    )


def _error_cube_identity(cube: np.ndarray) -> str:
    return array_digest(
        "radiosim.mmode-direct-root-error.v1",
        "frozen_enclosure_error",
        list(_CUBE_AXES),
        "Jy",
        np.asarray(cube, dtype=np.float64),
        dtype="float64-be",
    )


def _shell_identity(cube: np.ndarray, role: str) -> str:
    """Return a role-qualified identity for a tier-1 shell cube.

    The horizon-free cubes are tier-1 internals and never become a result, so
    their identities are qualified by role and can never be mistaken for the
    published visibility cube.
    """
    return array_digest(
        "radiosim.mmode-visibility-cube.v1",
        role,
        list(_CUBE_AXES),
        "Jy",
        np.asarray(cube, dtype=np.complex128),
        dtype="complex128-be",
    )


def _visibility_cube_identity(cube: np.ndarray) -> str:
    return array_digest(
        "radiosim.mmode-visibility-cube.v1",
        "visibility_cube",
        list(_CUBE_AXES),
        "Jy",
        np.asarray(cube, dtype=np.complex128),
        dtype="complex128-be",
    )


# ---------------------------------------------------------------------------
# Frame applicability certificate
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class LedgerDirection:
    """One canonical direction-ledger entry."""

    direction_id: str
    source_kind: str
    component_index: int
    source_index: int
    transfer_role: str
    transfer_nside: int
    cirs_direction: np.ndarray
    icrs_ra_rad: float
    icrs_dec_rad: float
    active_frequency_mask: tuple[bool, ...]
    resolved_stokes_iau: np.ndarray
    integration_weight: float

    @property
    def is_direct_contributor(self) -> bool:
        """Return whether this row feeds the private direct oracle."""
        return self.source_kind in ("point", "native_healpix")


@dataclass(frozen=True, slots=True)
class FrameCertificate:
    """The ``FrameApplicabilityCertificate`` of one solve."""

    certificate_sha256: str
    row: Mapping[str, Any]
    frozen_gauss64: np.ndarray
    frozen_gauss128: np.ndarray
    operational_gauss64: np.ndarray
    operational_gauss128: np.ndarray
    frozen_enclosure_error: np.ndarray
    operational_enclosure_error: np.ndarray
    passed: bool
    #: With a turbulent ``Z``, what the screen's fluctuation adds to the frozen
    #: exposure averages (:class:`ScreenQuadrature`); ``None`` without one.
    screen_fluctuation: np.ndarray | None = None

    @property
    def frozen_gauss128_cube_sha256(self) -> str:
        """Return the retained final frozen direct-cube identity."""
        return _cube_identity(self.frozen_gauss128, "frozen_gauss128")

    @property
    def frozen_enclosure_error_cube_sha256(self) -> str:
        """Return the retained frozen enclosure-error cube identity."""
        return _error_cube_identity(self.frozen_enclosure_error)


def build_direction_ledger(
    *,
    frame: FrozenFrame,
    dimensions: Any,
    point_cirs: np.ndarray,
    point_stokes: np.ndarray,
    point_icrs: np.ndarray,
    native_cirs: np.ndarray,
    native_stokes: np.ndarray,
    native_icrs: np.ndarray,
) -> tuple[LedgerDirection, ...]:
    """Build the canonical direction ledger, in its fixed order.

    A point row and a native HEALPix row both carry their resolved flux
    density in Jy and an integration weight of one: a pixel's row already
    holds its map value times the pixel solid angle, converted as the ``rime``
    HEALPix solver converts it (:func:`_resolve_native_component`).

    Rows are ordered point, native, production transfer, then diagnostic
    transfer grids by increasing nside; component source indices ascend in
    canonical-RING order for point/native groups and in iso-Gauss ring-major
    order for transfer groups.  Rows from different kinds, components, roles or
    grids are never de-duplicated merely because their vectors coincide.
    """
    from radiosim.core.mmode.transfer import quadrature_grid

    rows: list[LedgerDirection] = []
    for index in range(point_cirs.shape[0]):
        stokes = np.asarray(point_stokes[index], dtype=np.float64)
        rows.append(
            LedgerDirection(
                direction_id=f"point:0:{index}",
                source_kind="point",
                component_index=0,
                source_index=index,
                transfer_role="none",
                transfer_nside=0,
                cirs_direction=point_cirs[index],
                icrs_ra_rad=float(point_icrs[index, 0]),
                icrs_dec_rad=float(point_icrs[index, 1]),
                active_frequency_mask=tuple(bool(np.any(row != 0.0)) for row in stokes),
                resolved_stokes_iau=stokes,
                integration_weight=1.0,
            )
        )
    for index in range(native_cirs.shape[0]):
        stokes = np.asarray(native_stokes[index], dtype=np.float64)
        rows.append(
            LedgerDirection(
                direction_id=f"native_healpix:0:{index}",
                source_kind="native_healpix",
                component_index=0,
                source_index=index,
                transfer_role="none",
                transfer_nside=0,
                cirs_direction=native_cirs[index],
                icrs_ra_rad=float(native_icrs[index, 0]),
                icrs_dec_rad=float(native_icrs[index, 1]),
                active_frequency_mask=tuple(bool(np.any(row != 0.0)) for row in stokes),
                resolved_stokes_iau=stokes,
                integration_weight=1.0,
            )
        )
    frequency_count = (
        point_stokes.shape[1]
        if point_stokes.size
        else (native_stokes.shape[1] if native_stokes.size else 1)
    )
    catalogue: list[tuple[str, int]] = [
        ("production", int(dimensions.quadrature_nside))
    ]
    catalogue.extend(
        ("diagnostic", int(nside)) for nside in dimensions.diagnostic_nsides
    )
    for role, nside in catalogue:
        nodes, weights = quadrature_grid(nside)
        icrs = _cirs_to_icrs(frame, nodes)
        for index in range(nodes.shape[0]):
            rows.append(
                LedgerDirection(
                    direction_id=f"transfer_quadrature:{role}:{nside}:{index}",
                    source_kind="transfer_quadrature",
                    component_index=0,
                    source_index=index,
                    transfer_role=role,
                    transfer_nside=nside,
                    cirs_direction=nodes[index],
                    icrs_ra_rad=float(icrs[index, 0]),
                    icrs_dec_rad=float(icrs[index, 1]),
                    active_frequency_mask=(True,) * frequency_count,
                    resolved_stokes_iau=np.zeros((0, 4), dtype=np.float64),
                    integration_weight=float(weights[index]),
                )
            )
    return tuple(rows)


def _cirs_to_icrs(frame: FrozenFrame, vectors: np.ndarray) -> np.ndarray:
    """Return the ICRS ``(ra, dec)`` of frozen CIRS unit vectors.

    The operational census consumes public
    ``SkyCoord.transform_to(AltAz(...))`` values, which start from the sky's own
    ICRS description; a grid defined in the frozen CIRS frame therefore inverts
    once through the same public transform.
    """
    from astropy.coordinates import CartesianRepresentation, SkyCoord

    from radiosim.core.mmode.time import installed_iers_context

    values = np.atleast_2d(np.asarray(vectors, dtype=np.float64))
    with installed_iers_context():
        cirs = SkyCoord(
            CartesianRepresentation(
                values[:, 0], values[:, 1], values[:, 2], copy=True
            ),
            frame=frame.cirs_frame.astropy_frame.replicate_without_data(),
        )
        icrs = cirs.icrs
        return np.stack(
            (
                np.asarray(icrs.ra.rad, dtype=np.float64),
                np.asarray(icrs.dec.rad, dtype=np.float64),
            ),
            axis=-1,
        )


def magnitude_ceiling(
    *,
    payload_magnitude: float,
    factor_ceilings: Sequence[float],
) -> float:
    """Return the certified magnitude ceiling ``G_abs``.

    ``G_abs = round_up(|payload| * prod(certified factor ceilings))`` where
    ``|payload|`` is the contributor's resolved Stokes magnitude times its
    integration weight and each remaining factor of the kernel --
    every Jones-term operator norm along the chain, the unit-magnitude fringe,
    and the accepted ``M``/``Q`` factor magnitudes -- enters through a
    recorded certified upper bound.  No interval extension of the
    complete integrand is taken, and no ad-hoc estimate is admitted.
    """
    product = float(abs(payload_magnitude))
    for ceiling in factor_ceilings:
        product *= float(ceiling)
    return float(np.nextafter(product, math.inf))


# ---------------------------------------------------------------------------
# Kernel, shared by the transfer and the direct oracle
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class KernelContext:
    """Everything the kernel needs, resolved once for a run."""

    frame: FrozenFrame
    beam_system: Any
    antenna_ids: tuple[Any, ...]
    selected_pairs: tuple[tuple[int, int], ...]
    baseline_vectors_enu_m: np.ndarray
    frequencies_hz: np.ndarray
    time_mjd: float
    #: The constant per-antenna ``M_p = H_p C_p``, in solver row order: the
    #: whole direction-independent factor of ``J_{p,NE}`` of a run without
    #: direction-independent Jones terms.  A ground-fixed antenna's
    #: direction-dependent frame map is :func:`_frozen_basis_maps`'s.
    receptor_matrices: tuple[Any, ...] = ()
    #: With configured direction-independent terms, each antenna row's
    #: ``H_p (G B Rc Kd X D)_p(nu) C_p`` as an ``(F, 2, 2)`` array, used in
    #: place of ``receptor_matrices``; empty otherwise.
    chain_matrices: tuple[np.ndarray, ...] = ()
    #: The configured sky-side chain terms (``T``, ``Z``) in canonical order,
    #: with their elevation floors off: :func:`_require_term_elevations` has
    #: applied the floors to the sky, and the transfer grid is not the sky.
    sky_terms: tuple[Any, ...] = ()
    #: The configured Hadamard terms (``M``, ``Q``), in solver order, and the
    #: antenna numbers of each selected pair they are evaluated for.
    baseline_terms: tuple[Any, ...] = ()
    baseline_numbers: tuple[tuple[int, int], ...] = ()
    #: Whether ``Q`` smears the four products of two native feeds differently
    #: (``smears_feed_products``).  The constant matrices then stop at the
    #: native feeds, without ``H``, as the direct solver's chains do, and the
    #: kernel applies ``Q``'s factor to each native product before ``H``.
    native_feeds: bool = False
    #: With :attr:`native_feeds`, each antenna row's ``H_p``, applied after
    #: ``Q``'s factor; empty when every antenna reports in its own basis.
    reporting_matrices: tuple[np.ndarray, ...] = ()
    #: Per antenna row: whether its beam samples a frame displaced from the
    #: topocentric one (a pointing offset or native-feed squint).
    displaced_beams: tuple[bool, ...] = ()
    #: The sine of an elevation no visible source of the run goes below, or
    #: ``0`` when a source reaches the horizon: :func:`folded_directions`.
    elevation_floor_sine: float = 0.0
    #: The order with which the continuation of ``T`` joins there:
    #: :func:`mapping_continuation_order` of the run's ``lmax``.
    mapping_order: int = 8
    #: The run's four resolved row-major correlation labels.
    correlation_labels: tuple[str, ...] = ()
    #: The dish diameters in metres, in solver row order.
    diameters_m: np.ndarray = dataclass_field(default_factory=lambda: np.zeros(0))
    #: The receptor-frame term ``P`` of ``receptors.frame`` (``az_za`` or
    #: ``ludwig3``), the one the direct solver builds, or ``None`` when it
    #: rotates no antenna.
    frame_term: Any = None
    #: Per antenna row: whether its beam carries its own feed frame (a
    #: full-efield FITS beam or the analytic short dipole).
    full_efield: tuple[bool, ...] = ()
    #: The site's geodetic latitude, the operational pole's.
    latitude_rad: float = 0.0
    #: The frozen ``CIRS(t0)`` pole in topocentric ``(E, N, U)``.
    frozen_pole_enu: np.ndarray = dataclass_field(
        default_factory=lambda: np.array([0.0, 0.0, 1.0])
    )
    #: ``1 - cos(r)`` of the windows about the frozen north and south poles and
    #: about the zenith, with ``r`` a distance no visible source comes within,
    #: or ``0`` for no window: :func:`_singular_point_windows`.
    pole_window: tuple[float, float] = (0.0, 0.0)
    zenith_window: float = 0.0

    @property
    def n_baselines(self) -> int:
        """Return the selected baseline count."""
        return len(self.selected_pairs)

    @property
    def n_frequencies(self) -> int:
        """Return the run frequency count."""
        return int(self.frequencies_hz.shape[0])


def _enu_components(frame: FrozenFrame, itrs: np.ndarray) -> np.ndarray:
    """Return ``(East, North, Up)`` components of ITRS column vectors."""
    basis = np.stack(
        (
            np.asarray(frame.local_east_itrs, dtype=np.float64),
            np.asarray(frame.local_north_itrs, dtype=np.float64),
            np.asarray(frame.local_up_itrs, dtype=np.float64),
        ),
        axis=0,
    )
    return np.asarray(itrs, dtype=np.float64) @ basis.T


def _cirs_at_anchor(frame: FrozenFrame, enu: np.ndarray) -> np.ndarray:
    """Return the frozen CIRS directions seen at geometric ``enu`` at phase zero."""
    basis = np.stack(
        (
            np.asarray(frame.local_east_itrs, dtype=np.float64),
            np.asarray(frame.local_north_itrs, dtype=np.float64),
            np.asarray(frame.local_up_itrs, dtype=np.float64),
        ),
        axis=0,
    )
    itrs = np.asarray(enu, dtype=np.float64) @ basis
    return itrs @ np.asarray(frame.cirs_to_itrs_anchor, dtype=np.float64)


def frozen_enu_at_phase(
    frame: FrozenFrame, cirs: np.ndarray, relative_phase_rad: float
) -> np.ndarray:
    """Return the apparent terrestrial ``(E, N, U)`` directions at one phase.

    The rigid group composition makes this exact: the whole instrument
    is fixed in the terrestrial frame and ``T(alpha) = T(0) R3(alpha)``.  The
    site's diurnal aberration is one more fixed map of terrestrial directions
    (:meth:`~radiosim.core.mmode.frame.FrozenFrame.apparent_enu`), so it moves
    every direction the response is read at and leaves the rotation law alone.
    """
    attitude = frame.attitude_at(float(relative_phase_rad))
    itrs = (
        np.atleast_2d(np.asarray(cirs, dtype=np.float64))
        @ np.asarray(attitude, dtype=np.float64).T
    )
    return frame.apparent_enu(_enu_components(frame, itrs))


#: The number of continuous derivatives with which :func:`_fold_sine` joins
#: ``abs(s)`` at the elevation floor, for the sky-side term ``Z``.  More
#: derivatives fall faster at large ``l``, which tier 1a's quadrature check
#: needs, but dip closer to the horizon.  On a sky with its lowest source at 35
#: degrees (50 MHz, 4 m baselines, quadrature ``nside`` 16, ``lmax`` 16, 24 and
#: 32) order 4 passes tiers 1a and 1c for a gradient ``Z`` with a rotation
#: measure; 3 fails tier 1a at 24.
SCREEN_FOLD_ORDER: Final[int] = 4

#: How far below the horizon, as a fraction of the elevation floor, the mirror
#: plane of :func:`continued_mapping_sine` lies, and its order per degree of
#: ``lmax`` and radian of the floor's elevation, with the order's limits.
#: Scanned on two polarized sources at latitude -50 (50 MHz, 4 m baselines,
#: 0.05 neper of zenith opacity, the ``simple`` mapping): lowest elevations 12.5
#: to 40 degrees, ``lmax`` 16 to 48, offsets 0.2, 0.3 and 0.4 with slopes 0.5,
#: 0.6 and 0.7.  This pair met tier 1c's two conditions at 40 of the 50
#: settings, the most of the nine pairs; the fold of the direction that ``Z``
#: keeps met them at none with the lowest source at 20 degrees.
MAPPING_MIRROR_FRACTION: Final[float] = 0.3
MAPPING_ORDER_SLOPE: Final[float] = 0.6
MAPPING_ORDER_LIMITS: Final[tuple[int, int]] = (3, 16)

#: The same for a displaced beam, which has less of a dip to pay for: on the same
#: sky order 7 passes both tiers at all three ``lmax`` for a 4 degree tilt with
#: and without 3 degrees of squint and for the tilted short dipole, and 5 does
#: not.  The beam must stay above its own horizon down to the fold's lowest
#: elevation, ``asin(0.21 * floor)``, or it steps to zero inside the band and
#: the gate refuses the run.
BEAM_FOLD_ORDER: Final[int] = 7

#: The largest sine of the elevation floor (53 degrees), which keeps the fold
#: clear of the zenith and the nadir.
ELEVATION_FLOOR_SINE_MAXIMUM: Final[float] = 0.8

#: How far, in the sine of the elevation, the floor is put below the lowest
#: frozen-frame source, to leave room for the operational directions.
ELEVATION_FLOOR_MARGIN: Final[float] = 1e-3


def _fold_sine(
    sine: np.ndarray, floor: float, order: int
) -> tuple[np.ndarray, np.ndarray]:
    r"""Return the folded elevation sine and its derivative.

    Outside ``abs(s) < floor`` this is ``abs(s)``.  Inside, with
    ``x = s / floor``, it is ``floor`` times the Taylor polynomial of
    ``sqrt(1 + t)`` of order ``k`` at
    ``t = x**2 - 1``, which joins ``abs(x)`` with ``k`` continuous derivatives,
    is even, increases with ``abs(x)``, and at the horizon is
    ``binom(2k, k) / 4**k`` (0.273 for ``k = 4``, 0.209 for 7), so it is never zero.
    """
    values = np.asarray(sine, dtype=np.float64)
    folded = np.abs(values)
    slope = np.where(values < 0.0, -1.0, 1.0)
    if floor <= 0.0:
        return folded, slope
    inside = folded < floor
    if bool(np.any(inside)):
        x = values[inside] / floor
        t = x * x - 1.0
        polynomial = np.zeros_like(t)
        derivative = np.zeros_like(t)
        coefficient, power, previous = 1.0, np.ones_like(t), np.zeros_like(t)
        for degree in range(order + 1):
            polynomial += coefficient * power
            derivative += coefficient * degree * previous
            previous = power
            power = power * t
            coefficient *= (0.5 - degree) / (degree + 1)
        folded[inside] = floor * polynomial
        slope[inside] = derivative * 2.0 * x
    return folded, slope


def folded_directions(enu: np.ndarray, floor: float, order: int) -> np.ndarray:
    r"""Return directions folded above the horizon below the elevation floor.

    A static screen (``Z``) and a beam tilted away from the zenith are
    defined above the horizon only, and some of them kink or step there, so
    the kernel of the harmonic expansion needs their continuation over the whole
    sphere.  The sky is a sum of delta functions: the cube reads the kernel at
    source directions alone, so any continuation that equals the kernel
    wherever a source goes gives the same cube, and a smooth one lets the
    harmonic sum converge.  ``floor`` is the sine of an elevation below which
    no visible source goes.  A direction ``(h, s)`` (horizontal part, Up)
    becomes

    .. math:: n' = \Bigl(h\sqrt{\tfrac{1-\sigma^2}{1-s^2}},\ \sigma(s)\Bigr)

    with ``sigma`` of :func:`_fold_sine`: the direction itself, bit for bit, at
    and above the floor, its mirror image in the horizontal plane at and below
    minus the floor, and a smooth join between.  With ``floor = 0`` (a source
    reaches the horizon) it is the plain mirror image, which has a kink there.
    """
    directions = np.atleast_2d(np.asarray(enu, dtype=np.float64))
    folded = directions.copy()
    sine = directions[:, 2]
    folded[:, 2], _slope = _fold_sine(sine, floor, order)
    inside = np.abs(sine) < floor
    if bool(np.any(inside)):
        folded[inside, :2] *= np.sqrt(
            (1.0 - folded[inside, 2] ** 2) / (1.0 - sine[inside] ** 2)
        )[:, None]
    return folded


def mapping_continuation_order(lmax: int, floor: float) -> int:
    """Return the order of :func:`continued_mapping_sine` for a run.

    A join of finite order has a tail that falls as a power of ``l``, so a tail
    that must fall by a given factor between ``lmax`` and ``lcheck`` needs an
    order that grows with ``lmax``.  A higher order also turns later, so it needs
    a larger degree to start: the order is the one whose turn the retained
    degrees resolve, proportional to ``lmax`` times the floor's elevation.
    """
    lowest, highest = MAPPING_ORDER_LIMITS
    angle = math.asin(min(1.0, max(0.0, float(floor))))
    return min(highest, max(lowest, round(MAPPING_ORDER_SLOPE * int(lmax) * angle)))


def continued_mapping_sine(sine: np.ndarray, floor: float, order: int) -> np.ndarray:
    r"""Return the elevation sine at which ``T`` is read, over the whole sphere.

    ``T`` depends on the elevation alone, through mapping functions that behave
    as ``1 / s`` and so diverge at the horizon.  As in :func:`folded_directions`
    the kernel is free below ``floor``, where no visible source goes.  What is
    continued here is ``1 / s`` itself rather than ``s``: the fold takes ``s`` down
    to 0.27 of the floor, where ``1 / s`` is 3.7 times its value at the lowest
    source, and an opacity ``exp(-tau / s)`` then carries a dip that no source
    sees and that the harmonic sum has to expand.

    With ``c`` the mirror plane's depth (:data:`MAPPING_MIRROR_FRACTION` of the
    floor) and ``x = (s + c) / (floor + c)``,

    .. math:: \frac1s = \frac{1}{(f+c)\,(\sqrt{1+t}-r)},\qquad
        t = x^2 - 1,\quad r = \frac{c}{f+c},

    and inside ``|x| < 1`` the returned sine is the inverse of this function's
    Taylor polynomial of order ``k`` at ``t = 0``.  It joins ``s`` at the floor
    with ``k`` continuous derivatives, is even about the mirror plane and is
    never zero.  At and above the floor the sine is returned bit for bit; below
    the mirror image of the floor it is the mirrored one.  A function of ``s``
    alone is smooth at the nadir whatever it does there, which is why ``Z``, which
    also depends on the azimuth, cannot use an off-centre mirror.
    """
    values = np.asarray(sine, dtype=np.float64)
    if floor <= 0.0:
        return np.abs(values)
    depth = MAPPING_MIRROR_FRACTION * floor
    span = floor + depth
    ratio = depth / span
    x = np.abs(values + depth) / span
    result = np.where(values >= floor, values, span * x - depth)
    inside = (x < 1.0) & (values < floor)
    if bool(np.any(inside)):
        # The series of ``sqrt(1 + t) - r``, then of its reciprocal.
        root = np.ones(order + 1)
        for degree in range(1, order + 1):
            root[degree] = root[degree - 1] * (1.5 - degree) / degree
        root[0] -= ratio
        series = np.zeros(order + 1)
        series[0] = 1.0 / root[0]
        for degree in range(1, order + 1):
            series[degree] = -series[0] * float(
                np.dot(root[1 : degree + 1], series[degree - 1 :: -1])
            )
        t = x[inside] ** 2 - 1.0
        mapping = np.zeros_like(t)
        for coefficient in series[::-1]:
            mapping = mapping * t + coefficient
        result[inside] = span / mapping
    return np.asarray(result, dtype=np.float64)


def _mapping_directions(enu: np.ndarray, floor: float, order: int) -> np.ndarray:
    """Return unit vectors at the elevations of :func:`continued_mapping_sine`."""
    directions = np.atleast_2d(np.asarray(enu, dtype=np.float64)).copy()
    sine = directions[:, 2].copy()
    moved = sine < floor
    if floor <= 0.0 or not bool(np.any(moved)):
        return folded_directions(directions, floor, SCREEN_FOLD_ORDER)
    directions[:, 2] = continued_mapping_sine(sine, floor, order)
    horizontal = np.hypot(directions[moved, 0], directions[moved, 1])
    cosine = np.sqrt(np.maximum(0.0, 1.0 - directions[moved, 2] ** 2))
    # The azimuth means nothing to ``T``; at the nadir any one will do.
    away = np.where(horizontal > 0.0, horizontal, 1.0)
    directions[moved, 0] *= cosine / away
    directions[moved, 1] = np.where(
        horizontal > 0.0, directions[moved, 1] * cosine / away, cosine
    )
    return directions


def _altitude_azimuth(directions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the altitude and azimuth of ``(E, N, U)`` unit vectors."""
    return (
        np.arcsin(np.clip(directions[:, 2], -1.0, 1.0)),
        np.arctan2(directions[:, 0], directions[:, 1]),
    )


def _direction_batch(context: KernelContext, directions: np.ndarray) -> Any:
    """Return the Jones terms' direction batch for ``(E, N, U)`` vectors.

    The sidereal time is zero: no term a frozen-frame solve accepts reads the
    right ascension.
    """
    from radiosim.core.jones.directions import DirectionBatch

    altitude, azimuth = _altitude_azimuth(directions)
    return DirectionBatch.from_horizontal(
        alt_rad=altitude,
        az_rad=azimuth,
        dir_l=directions[:, 0],
        dir_m=directions[:, 1],
        dir_n=directions[:, 2],
        latitude_rad=float(context.latitude_rad),
        local_sidereal_time_rad=0.0,
    )


def _sky_elevation_range(
    frame: FrozenFrame, cirs: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return each CIRS direction's lowest and highest elevation sine in a turn.

    ``T(alpha) = T(0) R3(alpha)``, so ``sin(el) = A + B cos(alpha - alpha_0)``
    with ``A`` the product and ``B`` the product of the complements of the two
    vectors' components along the rotation axis.
    """
    directions = np.atleast_2d(np.asarray(cirs, dtype=np.float64))
    up = np.asarray(frame.cirs_to_itrs_anchor, dtype=np.float64).T @ np.asarray(
        frame.local_up_itrs, dtype=np.float64
    )
    constant = float(up[2]) * directions[:, 2]
    swing = math.hypot(float(up[0]), float(up[1])) * np.hypot(
        directions[:, 0], directions[:, 1]
    )
    return constant - swing, constant + swing


def elevation_floor_sine(frame: FrozenFrame, cirs: np.ndarray) -> float:
    """Return the sine of an elevation no visible direction goes below.

    ``0`` when any direction crosses the horizon.  A direction that never rises
    contributes nothing and sets no floor.
    """
    if np.size(cirs) == 0:
        return ELEVATION_FLOOR_SINE_MAXIMUM
    lowest, highest = _sky_elevation_range(frame, cirs)
    visible = highest > 0.0
    if not bool(np.any(visible)):
        return ELEVATION_FLOOR_SINE_MAXIMUM
    minimum = float(np.min(lowest[visible]))
    if minimum <= 2.0 * ELEVATION_FLOOR_MARGIN:
        return 0.0
    return min(ELEVATION_FLOOR_SINE_MAXIMUM, minimum - ELEVATION_FLOOR_MARGIN)


#: The order ``k`` of the windows about a receptor basis's singular points.  A
#: larger order falls faster at a large degree and needs a larger one to start.
#: Orders 5, 6, 8 and 10 were measured with the closest source 15 and 22 degrees
#: from a pole (``celestial``) and 31 degrees from the zenith (``az_za``), 4 m
#: baselines at 50 MHz, ``lmax`` 16 to 48 in steps of 8.  Order 10 met tier 1c's
#: two conditions at the most of those 15 settings: 8, against 5 for order 8.
SINGULAR_WINDOW_ORDER: Final[int] = 10

#: How far, in radians, a window's edge is kept from the closest visible source.
SINGULAR_WINDOW_MARGIN_RAD: Final[float] = 1e-3


def _window_extent(cosine: float) -> float:
    """Return ``1 - cos(r)`` for the closest source's distance less the margin."""
    distance = math.acos(min(1.0, max(-1.0, cosine))) - SINGULAR_WINDOW_MARGIN_RAD
    return 0.0 if distance <= SINGULAR_WINDOW_MARGIN_RAD else 1.0 - math.cos(distance)


def singular_window_extents(
    frame: FrozenFrame, cirs: np.ndarray
) -> tuple[tuple[float, float], float]:
    """Return the pole and zenith window extents a sky leaves room for.

    A source keeps its distance from the frozen poles all day, and passes the
    zenith at the distance of its highest elevation.  A source that never rises
    contributes nothing and sets no limit; a source closer to a point than two
    margins leaves no window there.
    """
    if np.size(cirs) == 0:
        return (1.0, 1.0), 1.0
    directions = np.atleast_2d(np.asarray(cirs, dtype=np.float64))
    _lowest, highest = _sky_elevation_range(frame, directions)
    visible = highest > 0.0
    if not bool(np.any(visible)):
        return (1.0, 1.0), 1.0
    polar = directions[visible, 2]
    return (
        (_window_extent(float(np.max(polar))), _window_extent(-float(np.min(polar)))),
        _window_extent(float(np.max(highest[visible]))),
    )


def _point_window(cosine: np.ndarray, extent: float) -> np.ndarray:
    """Return ``1 - (1 - u)**k``, ``u = (1 - cos d) / extent``, capped at one.

    ``cosine`` is ``cos d`` of the distance ``d`` from the point.  The window is
    exactly one from the radius on, joins one with ``k - 1`` continuous
    derivatives (:data:`SINGULAR_WINDOW_ORDER`), and falls as ``d**2`` at the point.
    """
    inside = np.asarray(
        np.clip(1.0 - (1.0 - cosine) / extent, 0.0, 1.0), dtype=np.float64
    )
    return np.asarray(1.0 - inside**SINGULAR_WINDOW_ORDER, dtype=np.float64)


def _singular_point_windows(
    context: KernelContext, directions: np.ndarray
) -> tuple[list[tuple[str, float]], list[np.ndarray | None]]:
    r"""Return each antenna's receptor-basis class and response window.

    A receptor basis that winds about a point has no value there.  Receptors
    that follow the sky wind about the frozen celestial poles, and ``az_za``
    receptors about the zenith and the nadir; ``ludwig3`` receptors and a
    full-efield beam are regular over the visible sky.  A transfer function that
    contains such a point is discontinuous, and its harmonic sum converges about
    as ``l**-2`` at every source, however far from the point.

    The cube reads the kernel only where a source is, as in
    :func:`folded_directions`: multiplied by a smooth function that is exactly
    one wherever a visible source goes and falls to zero at the point, the kernel
    gives the same cube and is smooth.  An antenna's response takes the square
    root of :func:`_point_window`, which is linear in the distance there, as
    the winding of its basis needs.  Two antennas of one class share the winding,
    so it cancels in their Stokes ``I`` and ``V`` kernels, which are regular and
    take no window; their ``Q`` and ``U`` kernels, which wind twice, take both.
    Two antennas of different classes take both windows in all four.

    A source closer to the point than the margin leaves no window (extent zero)
    and the kernel stays singular, for the gate to judge.  The window about the
    nadir reaches to the horizon.
    """
    rows = len(context.antenna_ids)
    flags = tuple(context.full_efield) or (False,) * rows
    term = context.frame_term
    classes: list[tuple[str, float]] = []
    for index in range(rows):
        if flags[index]:
            classes.append(("regular", 0.0))
        elif term is None or not term.rotates_row(index):
            classes.append(("celestial", 0.0))
        elif term.row_rule(index) == "az_za":
            classes.append(("az_za", float(term.elevation_coefficient(index))))
        else:
            classes.append(("regular", 0.0))
    responses: dict[str, np.ndarray | None] = {"regular": None}
    if any(name == "celestial" for name, _ in classes):
        north, south = context.pole_window
        polar = context.frame.geometric_enu(directions) @ np.asarray(
            context.frozen_pole_enu, dtype=np.float64
        )
        responses["celestial"] = _joint_response_window(
            ((polar, north), (-polar, south))
        )
    if any(name == "az_za" for name, _ in classes):
        responses["az_za"] = _joint_response_window(
            ((directions[:, 2], context.zenith_window), (-directions[:, 2], 1.0))
        )
    return classes, [responses[name] for name, _ in classes]


def _joint_response_window(
    points: Sequence[tuple[np.ndarray, float]],
) -> np.ndarray | None:
    """Return the square root of the product of the open windows, if any."""
    window: np.ndarray | None = None
    for cosine, extent in points:
        if extent > 0.0:
            own = _point_window(cosine, extent)
            window = own if window is None else window * own
    return None if window is None else np.sqrt(window)


def section6_kernel(
    context: KernelContext,
    enu: np.ndarray,
    *,
    horizon: bool = True,
    stokes_fields: Sequence[str] = ("I",),
    term_time_mjd: float | None = None,
) -> dict[str, np.ndarray]:
    r"""Return the ``K^X_{pqfc}`` cells, each shaped ``(n_dir, B, F, 4)``.

    .. math::

        K^X_{pqfc}(\hat n)=
        \bigl[J_{p,\theta\phi}P^X_{\theta\phi}J^H_{q,\theta\phi}\bigr]_c
        K_{pq}(\hat n)H(\hat n)

    With the bridge ``J_{\theta\phi}=J_{NE}D`` the bracket is exactly
    ``[J_{p,NE}(D P^X D)J^H_{q,NE}]_c``, and ``J_{NE}`` is anchored to the
    direct RIME: the chain's direction-independent terms -- the
    resolved receptor factors ``M_p = H_p C_p`` among them -- act as
    **constant** matrices on the frozen ``CIRS(t0)`` ``(North, East)`` pair of
    each direction, and a receptor fixed to the ground adds the
    direction-dependent map ``B_p`` of :func:`_frozen_basis_maps`:
    ``J_{p,NE}(\hat n) = M_p E_p(\hat n) B_p(\hat n)``.  The cells are
    components in the frozen pair, so each field integrand keeps its spin
    weight whatever ``B_p`` does; how fast the harmonic sum converges depends
    on where the receptor frame is singular (the celestial poles for
    ``celestial``, the zenith for ``az_za``), and where no visible source comes
    near such a point :func:`_singular_point_windows` removes it.

    Optional Jones terms enter at the places the direct solver gives them.  The
    direction-independent ones make ``M_p`` a matrix per channel,
    ``H_p (G B Rc Kd X D)_p C_p``.  The sky-side ones (``T``, ``Z``) multiply on
    the right: ``T`` and the dispersive half of ``Z`` are scalars, and the
    Faraday half is a rotation of the tangent plane, the same matrix in every
    right-handed orthonormal pair, so it may act on components in the frozen
    pair.  ``Q`` multiplies the fringe and ``M`` the four correlations.  A
    displaced beam and ``Z`` are sampled at :func:`folded_directions` and ``T`` at
    :func:`continued_mapping_sine`, in the ablation and in production alike; ``Q``,
    like the fringe, is entire in the direction cosines and stays on the true
    direction.

    Omitting ``M_p`` is harmless only for Stokes ``I`` under a unitary receptor
    -- ``M P^I M^H = (1/2) M M^H = (1/2) I_2`` -- and is wrong for every
    polarized component, which is why the resolved matrix enters here rather
    than at the correlation-labelling boundary.

    The fringe is the *existing* geometric phase at its accepted sign, and the
    horizon factor is the one shared strict ``alt > 0`` predicate with
    equality excluded -- no epsilon, beam cutoff, or half weight.

    Parameters
    ----------
    stokes_fields : sequence of str
        Which of ``("I", "Q", "U", "V")`` to evaluate.  A component whose
        resolved sky payload is exactly zero contributes exactly zero, so a
        scalar run asks for ``("I",)`` and its arithmetic is untouched by the
        polarized surface.
    horizon : bool
        When ``False`` the horizon factor is replaced by ``H === 1`` and
        **everything else is identical**: same beam object, same
        fringe, same packing, contraction and synthesis.  That is the kernel of
        every source that stays above the horizon all day, which it leaves
        unchanged, and of tiers 1a and 1c.

        This removes *every* horizon truncation, not only the explicit
        factor.  The resolved ``BeamSystem`` applies its own cut -- its response
        drops from ``0.81`` at ``alt = +0.001`` degrees to exactly zero at
        ``alt = -0.001`` -- so leaving that in place would keep a step of the
        beam's own amplitude in the integrand and the shell would measure the
        same ``nside**-2`` quadrature error the horizon-free tier exists to
        exclude.  The beam is therefore sampled at ``abs(alt)``, which is its
        *exact* smooth continuation: an aperture pattern depends on the zenith
        angle through ``sin(theta) = cos(alt)``, an even function of ``alt``.
        The fringe needs no such treatment; it is entire in the direction
        cosines and stays on the true direction.
    term_time_mjd : float or None
        The time the sky-side terms and the baseline terms (``Q``'s listed
        delays) are evaluated at; the run's first sample when omitted, as
        everywhere in the frozen frame.  The certificate's
        operational cubes pass each exposure's own centre, so a slow variation
        a term carries (the season of Niell's hydrostatic mapping) is part of
        the frame error the certificate bounds.
    """
    from radiosim.backends import get_backend
    from radiosim.core.contraction import _feed_smearing_factor
    from radiosim.core.jones import geometric_phase
    from radiosim.core.jones.baseline_errors import evaluate_baseline_factors
    from radiosim.core.jones.chain import JonesChain
    from radiosim.core.jones.evaluate import evaluate_antenna_jones
    from radiosim.core.mmode.transfer import bridged_stokes_matrices

    directions = np.atleast_2d(np.asarray(enu, dtype=np.float64))
    count = directions.shape[0]
    up = directions[:, 2]
    horizon_factor = (
        strict_horizon_indicator(up) if horizon else np.ones(count, dtype=np.float64)
    )
    altitude = np.arcsin(np.clip(up, -1.0, 1.0))
    if not horizon:
        altitude = np.abs(altitude)
    azimuth = np.arctan2(directions[:, 0], directions[:, 1])

    backend = get_backend("numpy")
    n_baselines = context.n_baselines
    n_frequencies = context.n_frequencies
    requested = tuple(str(name) for name in stokes_fields)
    unknown = [name for name in requested if name not in STOKES_COMPONENT_ORDER]
    if unknown:
        raise ValueError(f"unsupported Stokes kernel components {sorted(unknown)}")
    bridged = bridged_stokes_matrices()
    receptors = tuple(context.receptor_matrices)
    displaced = tuple(context.displaced_beams) or (False,) * len(context.antenna_ids)
    floor = float(context.elevation_floor_sine)
    # One instant for every term that carries time: ``Q``'s envelope describes
    # the delays the chain applies (``T``, ``Z``, ``Kd``), so it reads them where
    # the chain does, as the direct solver reads both at its sample instant.
    term_instant = (
        float(context.time_mjd) if term_time_mjd is None else float(term_time_mjd)
    )
    sampled_altitude, sampled_azimuth = altitude, azimuth
    if any(displaced):
        sampled_altitude, sampled_azimuth = _altitude_azimuth(
            folded_directions(directions, floor, BEAM_FOLD_ORDER)
        )
    # One chain per sky-side term, in canonical order, because ``T`` and ``Z``
    # are continued below the floor in two ways.
    sky_chains: list[tuple[Any, Any]] = []
    for term in context.sky_terms:
        sky_chain = JonesChain(backend)
        sky_chain.add_term(term)
        sampled = (
            _mapping_directions(directions, floor, context.mapping_order)
            if term.name == "T"
            else folded_directions(directions, floor, SCREEN_FOLD_ORDER)
        )
        sky_chains.append((sky_chain, _direction_batch(context, sampled)))
    baseline_batch = (
        _direction_batch(context, directions) if context.baseline_terms else None
    )
    baseline_terms = _continued_baseline_terms(context)
    reporting = tuple(context.reporting_matrices)
    bases = _frozen_basis_maps(context, directions, horizon=horizon)
    classes, windows = _singular_point_windows(context, directions)
    kernels = {
        name: np.zeros((count, n_baselines, n_frequencies, 4), dtype=np.complex128)
        for name in requested
    }
    for frequency_index in range(n_frequencies):
        frequency = float(context.frequencies_hz[frequency_index])
        responses = [
            np.asarray(
                context.beam_system.evaluate_jones(
                    antenna_id,
                    altitude_rad=sampled_altitude if moved else altitude,
                    azimuth_rad=sampled_azimuth if moved else azimuth,
                    frequency_hz=frequency,
                    time_mjd=context.time_mjd,
                ),
                dtype=np.complex128,
            )
            for antenna_id, moved in zip(context.antenna_ids, displaced, strict=True)
        ]
        # ``J_{p,NE} = M_p E_p B_p`` -- the constant resolved chain matrix,
        # the sampled beam response, and, for an antenna whose receptors are
        # fixed to the ground, the map ``B_p`` from the frozen celestial basis
        # into the basis its response is stated in (``_frozen_basis_maps``).
        if context.chain_matrices:
            receptors = tuple(
                matrix[frequency_index] for matrix in context.chain_matrices
            )
        antenna_jones = [
            response if index >= len(receptors) else receptors[index] @ response
            for index, response in enumerate(responses)
        ]
        antenna_jones = [
            jones if basis is None else jones @ basis
            for jones, basis in zip(antenna_jones, bases, strict=True)
        ]
        for sky_chain, sky_batch in sky_chains:
            screens: dict[int, Any] = evaluate_antenna_jones(
                chain=sky_chain,
                antenna_rows=tuple(range(len(context.antenna_ids))),
                directions=sky_batch,
                frequency_hz=frequency,
                freq_idx=frequency_index,
                time_mjd=term_instant,
                time_idx=0,
                backend=backend,
                dtype=np.complex128,
            )
            antenna_jones = [
                jones @ np.asarray(screens[index], dtype=np.complex128)
                for index, jones in enumerate(antenna_jones)
            ]
        wavelength = _SPEED_OF_LIGHT_M_PER_S / frequency
        uvw = np.asarray(context.baseline_vectors_enu_m, dtype=np.float64) / wavelength
        fringe = np.asarray(
            geometric_phase(
                uvw_wavelengths=uvw,
                dir_l=directions[:, 0],
                dir_m=directions[:, 1],
                dir_n=directions[:, 2],
                backend=backend,
            ),
            dtype=np.complex128,
        )
        closure = None
        smearing = None
        if baseline_batch is not None:
            factors = evaluate_baseline_factors(
                baseline_terms,
                baseline_pairs=context.baseline_numbers,
                baseline_uvw_wavelengths=uvw,
                directions=baseline_batch,
                frequency_hz=frequency,
                freq_idx=frequency_index,
                time_mjd=term_instant,
                time_idx=0,
                backend=backend,
                real_dtype=np.float64,
                complex_dtype=np.complex128,
            )
            if factors.envelope is not None:
                fringe = fringe * np.asarray(factors.envelope, dtype=np.float64)
            if factors.correlation is not None:
                closure = np.asarray(factors.correlation, dtype=np.complex128)
            if factors.feed_smearing is not None:
                # ``(B, count, 2, 2)``: the direct solver's own per-product
                # channel average, from the same function its kernel calls.
                smearing = np.asarray(
                    _feed_smearing_factor(factors.feed_smearing, backend),
                    dtype=np.complex128,
                )
        for baseline_index, (first, second) in enumerate(context.selected_pairs):
            jones_p = antenna_jones[first]
            jones_q = np.conjugate(antenna_jones[second]).transpose(0, 2, 1)
            factor = fringe[baseline_index][:, None] * horizon_factor[:, None]
            windowed = factor
            for row_window in (windows[first], windows[second]):
                if row_window is not None:
                    windowed = windowed * row_window[:, None]
            alike = classes[first] == classes[second]
            for name in requested:
                # ``[J_p (D P^X D) J_q^H]`` in the celestial tangent basis.
                coherency = (jones_p @ bridged[name]) @ jones_q
                if smearing is not None:
                    # ``Q`` on the products of the native feeds, then ``H``,
                    # then ``M``: the direct solver's order.
                    coherency = coherency * smearing[baseline_index]
                    if reporting:
                        coherency = (reporting[first] @ coherency) @ np.conjugate(
                            reporting[second]
                        ).T
                if closure is not None:
                    coherency = coherency * closure[baseline_index]
                kernels[name][:, baseline_index, frequency_index, :] = (
                    coherency.reshape(count, 4)
                    * (factor if alike and name in ("I", "V") else windowed)
                )
    return kernels


def _position_angle(
    vector: np.ndarray, north: np.ndarray, east: np.ndarray
) -> np.ndarray:
    """Return the position angle of ``vector`` in an unnormalized pair.

    ``north`` and ``east`` share one positive scale per row, so the angle is
    exact without normalizing either, and finite at a pole (``0``).
    """
    return np.arctan2(np.sum(vector * east, axis=-1), np.sum(vector * north, axis=-1))


def _tangent_pair(
    pole: np.ndarray, directions: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return the unnormalized ``(North, East)`` pair of a pole at each direction.

    ``North = p - (p.n) n`` and ``East = North x n``, both of length
    ``|p x n|``: the pair the coherency is stated in for that pole.
    """
    north = pole[None, :] - (directions @ pole)[:, None] * directions
    return north, np.cross(north, directions)


def _frozen_pair(
    context: KernelContext, directions: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return the frozen ``(North, East)`` pair carried to apparent directions.

    The coherency is stated at the geometric direction ``n`` about the frozen
    pole; aberration carries it along the great circle to the apparent direction
    ``n'`` the response is read at, which takes a tangent vector ``v`` at ``n``
    to ``v - (v.n') (n + n') / (1 + n.n')``.  Both vectors have length
    ``|p x n|``.
    """
    geometric = context.frame.geometric_enu(directions)
    north, _east = _tangent_pair(
        np.asarray(context.frozen_pole_enu, dtype=np.float64), geometric
    )
    along = np.sum(north * directions, axis=1) / (
        1.0 + np.sum(geometric * directions, axis=1)
    )
    north = north - along[:, None] * (geometric + directions)
    return north, np.cross(north, directions)


def _frozen_basis_maps(
    context: KernelContext, directions: np.ndarray, *, horizon: bool
) -> list[np.ndarray | None]:
    r"""Return each antenna's map from the frozen basis into its response basis.

    The kernel states the coherency in the frozen ``CIRS(t0)`` North/East pair of
    each direction ``n`` (the spin expansions' basis).  Receptors that follow the
    sky (the ``celestial`` frame, ``equatorial`` mounts) are constant in that
    pair and need no map (``None``).  Receptors fixed to the ground are stated by
    the direct solver's code objects against the site's operational pole
    ``p_o = (0, cos lat, sin lat)``: a frame-rotated scalar beam as
    ``e R(beta)`` and a full-efield beam as ``C^dagger J_native R(psi)``, each
    acting on components in the operational pair.  For them the map is

    .. math:: B_p(n) = R(\beta_p(n))\,T(n)\quad\text{or}\quad T(n),

    where ``T(n)`` takes components in the frozen pair at ``n`` to components
    in the operational pair at the direction the beam is sampled at.  With the
    horizon (production), that is ``n`` itself and ``T = R(-\delta)``, ``\delta``
    the position angle of frozen North in the operational pair.  In the
    horizon-free ablation a full-efield beam is sampled at the mirror image
    ``n'`` of ``n`` in the horizontal plane (the same ``abs(alt)`` continuation
    a scalar beam takes), and ``T`` carries the mirrored field there, so the
    response to a field at ``n`` is that of its mirror image at ``n'``; for a
    horizontal dipole that is exactly its own field everywhere.  ``beta`` is
    geometry and is taken at ``n`` in both.

    A full-efield beam that a pointing offset tilts is sampled at
    :func:`folded_directions` instead, with or without the horizon, and ``T`` is
    then the differential of that fold (:func:`_folded_tangent_map`): the
    identity at and above the elevation floor, the mirror map at and below
    minus the floor, and smooth between.
    """
    from radiosim.core.jones.directions import DirectionBatch

    count = directions.shape[0]
    rotated = context.frame_term
    rows = len(context.antenna_ids)
    flags = tuple(context.full_efield) or (False,) * rows
    needs = [
        bool(flags[index]) or (rotated is not None and rotated.rotates_row(index))
        for index in range(rows)
    ]
    if not any(needs):
        return [None] * rows
    latitude = float(context.latitude_rad)
    operational_pole = np.array([0.0, math.cos(latitude), math.sin(latitude)])
    frozen_north, frozen_east = _frozen_pair(context, directions)

    def transfer(sampled: np.ndarray, mirror: np.ndarray) -> np.ndarray:
        # Frozen North (reflected where mirrored) lies at position angle
        # ``alpha`` in the operational pair at the sampled direction; frozen
        # East then lies at ``alpha + pi/2``, or at ``alpha - pi/2`` after the
        # reflection, which reverses handedness.  Building the second column
        # from the first keeps ``T`` exactly orthogonal, also at a pole.
        sign = np.where(mirror, -1.0, 1.0)
        reflected_north = frozen_north.copy()
        reflected_north[:, 2] *= sign
        north, east = _tangent_pair(operational_pole, sampled)
        alpha = _position_angle(reflected_north, north, east)
        cosine, sine = np.cos(alpha), np.sin(alpha)
        matrix = np.empty((count, 2, 2), dtype=np.float64)
        matrix[:, 0, 0] = cosine
        matrix[:, 1, 0] = sine
        matrix[:, 0, 1] = -sign * sine
        matrix[:, 1, 1] = sign * cosine
        return matrix

    no_mirror = np.zeros(count, dtype=bool)
    at_direction = transfer(directions, no_mirror)
    if horizon:
        sampled_map = at_direction
    else:
        mirror = directions[:, 2] < 0.0
        sampled = directions.copy()
        sampled[:, 2] = np.abs(sampled[:, 2])
        sampled_map = transfer(sampled, mirror)

    displaced = tuple(context.displaced_beams) or (False,) * rows
    folded_map = None
    if any(flags[index] and displaced[index] for index in range(rows)):
        floor = float(context.elevation_floor_sine)
        folded = folded_directions(directions, floor, BEAM_FOLD_ORDER)
        folded_map = transfer(folded, directions[:, 2] < 0.0)
        band = np.abs(directions[:, 2]) < floor
        if bool(np.any(band)):
            folded_map[band] = _folded_tangent_map(
                directions[band],
                floor,
                frozen_pair=(frozen_north[band], frozen_east[band]),
                operational_pole=operational_pole,
            )

    batch = None
    maps: list[np.ndarray | None] = []
    for index in range(rows):
        if flags[index]:
            own = folded_map if displaced[index] else sampled_map
            maps.append(np.asarray(own, dtype=np.complex128))
            continue
        if not needs[index]:
            maps.append(None)
            continue
        if batch is None:
            altitude = np.arcsin(np.clip(directions[:, 2], -1.0, 1.0))
            batch = DirectionBatch.from_horizontal(
                alt_rad=altitude,
                az_rad=np.arctan2(directions[:, 0], directions[:, 1]),
                dir_l=directions[:, 0],
                dir_m=directions[:, 1],
                dir_n=directions[:, 2],
                latitude_rad=latitude,
                local_sidereal_time_rad=0.0,
            )
        beta = rotated.field_angles(index, batch)
        rotation = np.empty((count, 2, 2), dtype=np.float64)
        rotation[:, 0, 0] = np.cos(beta)
        rotation[:, 0, 1] = np.sin(beta)
        rotation[:, 1, 0] = -np.sin(beta)
        rotation[:, 1, 1] = np.cos(beta)
        mapped = rotation @ at_direction
        if not horizon and rotated.row_rule(index) == "ludwig3":
            mapped = (
                mapped
                * _antipode_window(
                    directions,
                    np.asarray(rotated.boresight_enu(index), dtype=np.float64),
                )[:, None, None]
            )
        maps.append(mapped.astype(np.complex128))
    return maps


def _folded_tangent_map(
    directions: np.ndarray,
    floor: float,
    *,
    frozen_pair: tuple[np.ndarray, np.ndarray],
    operational_pole: np.ndarray,
) -> np.ndarray:
    r"""Return the differential of the fold, frozen pair to operational pair.

    The fold is ``n' = (f(s) h, sigma(s))`` with ``f^2 = (1 - sigma^2) /
    (1 - s^2)``, so a tangent vector ``v`` at ``n`` is carried to

    .. math:: D(v) = (f\,v_h + f'\,v_s\,h,\ \sigma'\,v_s),

    which is tangent at ``n'``.  Where ``abs(s)`` reaches the floor this is the
    identity or the mirror map, the two isometries it joins; inside it is not
    an isometry (no continuous family of isometries joins them), which no
    source sees.
    """
    sine = directions[:, 2]
    sigma, slope = _fold_sine(sine, floor, BEAM_FOLD_ORDER)
    cosine_squared = 1.0 - sine**2
    scale = np.sqrt((1.0 - sigma**2) / cosine_squared)
    scale_slope = (
        -sigma * slope / cosine_squared + (1.0 - sigma**2) * sine / cosine_squared**2
    ) / scale
    columns: list[np.ndarray] = []
    for vector in frozen_pair:
        unit = vector / np.linalg.norm(vector, axis=1, keepdims=True)
        carried = scale[:, None] * unit
        carried[:, :2] += (scale_slope * unit[:, 2])[:, None] * directions[:, :2]
        carried[:, 2] = slope * unit[:, 2]
        columns.append(carried)
    rows = [
        vector / np.linalg.norm(vector, axis=1, keepdims=True)
        for vector in _tangent_pair(
            operational_pole, folded_directions(directions, floor, BEAM_FOLD_ORDER)
        )
    ]
    return np.stack(
        [
            np.stack([np.sum(row * column, axis=1) for column in columns], axis=-1)
            for row in rows
        ],
        axis=-2,
    )


#: The order of the horizon-free ``ludwig3`` window; see :func:`_antipode_window`.
LUDWIG3_WINDOW_ORDER: Final[int] = 8


def _antipode_window(directions: np.ndarray, boresight: np.ndarray) -> np.ndarray:
    r"""Return the horizon-free window of a ``ludwig3`` antenna.

    Ludwig's third definition about a boresight ``b`` is regular everywhere
    but at its antipode ``-b``, which lies below the horizon, where the
    horizon-free ablation's mirrored beam is not zero.  No unit receptor frame
    is regular on the whole sphere, so the ablation multiplies this antenna's
    response by

    .. math:: w(n) = 1 - (1 - u)^k,\qquad u = \frac{1 + b\cdot n}{1 - \cos r},

    for ``u < 1`` and ``1`` elsewhere, with ``r = alt_b`` the boresight
    altitude and ``k`` :data:`LUDWIG3_WINDOW_ORDER`.  The ball of radius ``r``
    about ``-b`` lies below the horizon, so ``w`` is exactly ``1`` on the
    visible sky; it joins ``1`` with ``k - 1`` continuous derivatives and
    vanishes at ``-b`` like ``u``, the squared distance, which makes the
    window times the frame's winding smooth there.
    """
    antipode = -np.asarray(boresight, dtype=np.float64)
    radius = math.asin(min(1.0, max(-1.0, float(boresight[2]))))
    if radius <= 0.0:
        return np.ones(len(directions), dtype=np.float64)
    scaled = (1.0 - directions @ antipode) / (1.0 - math.cos(radius))
    inside = np.asarray(np.clip(1.0 - scaled, 0.0, 1.0), dtype=np.float64)
    return np.asarray(1.0 - inside**LUDWIG3_WINDOW_ORDER, dtype=np.float64)


_SPEED_OF_LIGHT_M_PER_S: Final[float] = 299792458.0


def field_integrands(kernels: Mapping[str, Any]) -> dict[str, Any]:
    r"""Return the four field integrands from the four Stokes kernels.

    .. math::

        B^{(+2)}=\int(K^Q-iK^U)\,{}_{-2}Y_{lm}\,d\Omega,\qquad
        B^{(-2)}=\int(K^Q+iK^U)\,{}_{+2}Y_{lm}\,d\Omega,

    so the ``+2`` integrand is ``K^Q - i K^U`` and the ``-2`` integrand its
    conjugate combination; ``I`` and ``V`` integrate their own kernels.  One
    code object serves the production transfer and the acceptance fixture, so
    the conjugate placement cannot differ between the two.

    The keys are the field names, not Stokes names.
    """
    stokes_q = kernels["Q"]
    stokes_u = kernels["U"]
    return {
        "I": kernels["I"],
        "+2": stokes_q - 1j * stokes_u,
        "-2": stokes_q + 1j * stokes_u,
        "V": kernels["V"],
    }


def _is_polarized_table(table: Any) -> bool:
    """Return whether a packed block table carries the four fields."""
    from radiosim.core.mmode.types import PolarizedPackedTable

    return isinstance(table, PolarizedPackedTable)


def _packed_block_row(table: Any, order: int, field: str) -> Mapping[str, Any] | None:
    """Return one ``(signed m, field)`` block row, or ``None`` when it does not exist.

    The signed-``m``-major layout makes both lookups exact positions
    rather than searches: a scalar table has one row per signed ``m`` and
    represents only the ``I`` field, while a four-field table has
    ``len(FIELD_ORDER)`` consecutive rows per signed ``m`` in the fixed field
    order.
    """
    if abs(int(order)) > int(table.mmax):
        return None
    if not _is_polarized_table(table):
        if str(field) != FIELD_ORDER[0]:
            return None
        return table.block_rows[int(order) + int(table.mmax)]
    position = (int(order) + int(table.mmax)) * len(FIELD_ORDER) + FIELD_ORDER.index(
        str(field)
    )
    return table.block_rows[position]


# ---------------------------------------------------------------------------
# Frame applicability certificate
# ---------------------------------------------------------------------------


def build_input_identity(
    *,
    request: Any,
    grid: CanonicalEraGrid,
    frame: FrozenFrame,
    context: KernelContext,
    dimensions: Any,
    directions: Sequence[LedgerDirection],
    tangent_frame: Any = None,
) -> tuple[dict[str, Any], str]:
    """Return the complete input-identity manifest and its digest.

    The manifest is the value-bearing preimage of every resolved input the run
    consumed: the site, both canonical grids and their UTC/UT1 mappings, the
    array, the receptors and correlations, the beams, the sky components, the
    complete direction-input ledger, the Jones inventory, the transfer
    catalogue, and the fixed convention identity.  It deliberately excludes
    fixture labels, paths, backend or device, workers, memory, timings, outputs,
    certificates and result cubes.
    """
    from radiosim.core.mmode.time import ut1_manifest, utc_manifest
    from radiosim.core.polarization_basis import CORRELATION_LABELS

    utc, utc_sha256 = utc_manifest(grid)
    ut1, ut1_sha256 = ut1_manifest(grid)
    instrument = request.instrument
    triad = np.stack(
        (
            np.asarray(frame.local_east_itrs, dtype=np.float64),
            np.asarray(frame.local_north_itrs, dtype=np.float64),
            np.asarray(frame.local_up_itrs, dtype=np.float64),
        ),
        axis=0,
    )
    positions_itrs = np.asarray(instrument.positions_enu_m, dtype=np.float64) @ triad
    antenna_rows = [
        {
            "antenna_index": index,
            "name": str(name),
            "itrs_xyz_m_f64be": [
                f64be(float(value)) for value in positions_itrs[index]
            ],
        }
        for index, name in enumerate(instrument.antenna_names)
    ]
    vectors_itrs = (
        np.asarray(instrument.baseline_vectors_enu_m, dtype=np.float64) @ triad
    )
    baseline_rows = [
        {
            "baseline_index": index,
            "antenna1_index": int(instrument.row_index_by_number[pair[0]]),
            "antenna2_index": int(instrument.row_index_by_number[pair[1]]),
            "itrs_vector_m_f64be": [
                f64be(float(value)) for value in vectors_itrs[index]
            ],
        }
        for index, pair in enumerate(instrument.selected_pairs)
    ]
    widths = np.asarray(
        getattr(request, "channel_widths_hz", None)
        if getattr(request, "channel_widths_hz", None) is not None
        else np.zeros_like(context.frequencies_hz),
        dtype=np.float64,
    )
    frequency_rows = [
        {
            "frequency_index": index,
            "center_hz_f64be": f64be(float(context.frequencies_hz[index])),
            "width_hz_f64be": f64be(float(widths[index]) if widths.size else 0.0),
        }
        for index in range(context.n_frequencies)
    ]
    receptors = request.receptors
    by_number = {
        identifier.number: resolved
        for identifier, resolved in receptors.receptor_by_antenna.items()
    }
    receptor_rows = []
    full_efield = tuple(context.full_efield) or (False,) * len(
        instrument.antenna_numbers
    )
    from radiosim.core.receptor import receptor_frame_plan

    mounts = {
        entry.antenna_id.number: entry.mount_type
        for entry in receptor_frame_plan(
            receptors, request.beam_system.state.resolved.assignments
        )
    }
    for index, number in enumerate(instrument.antenna_numbers):
        resolved = by_number[int(number)]
        parked = getattr(resolved, "parked_feed_angle_rad", None)
        receptor_rows.append(
            {
                "antenna_index": index,
                "basis": str(resolved.basis),
                "labels": [str(label) for label in resolved.feed_array],
                "feed_rotation_rad_f64be": f64be(float(resolved.feed_rotation_rad)),
                "feed_angle_rad_f64be": [
                    f64be(float(value)) for value in resolved.feed_angle_rad
                ],
                # The frame as written (``omitted`` only where it cannot change
                # the result), the mount it acts on, and whether the antenna's
                # beam carries its own feed frame; with the parked angle these
                # decide the frame rotation the kernel applies.
                "receptor_frame": (
                    "omitted" if receptors.frame is None else str(receptors.frame)
                ),
                "mount_type": str(mounts.get(int(number)) or "unspecified"),
                "full_efield": bool(full_efield[index]),
                "parked_feed_angle_rad_f64be": (
                    None if parked is None else f64be(float(parked))
                ),
            }
        )
    labels = CORRELATION_LABELS[receptors.output_basis]
    correlation_rows = [
        {
            "correlation_index": index,
            "p_label": str(label)[0],
            "q_label": str(label)[1],
        }
        for index, label in enumerate(labels)
    ]
    beam_rows = _beam_rows(request.beam_system, instrument, context.antenna_ids)
    sky_rows, direction_rows = _sky_component_rows(
        request, directions, context.frequencies_hz, tangent_frame
    )
    jones_rows = _jones_term_rows(request.jones)
    catalog, _catalog_sha256 = _transfer_catalog(directions)
    manifest = {
        "schema_version": "radiosim.mmode-input-identity.v1",
        "site_manifest": frame.site_manifest,
        "site_sha256": frame.site_sha256,
        "iers_table_sha256": frame.iers_table_sha256,
        "canonical_era_turn_grid": dict(grid.canonical_era_turn_grid),
        "canonical_era_turn_grid_sha256": grid.canonical_era_turn_grid_sha256,
        "canonical_era_grid": dict(grid.canonical_era_grid),
        "canonical_era_grid_sha256": grid.canonical_era_grid_sha256,
        "utc_manifest": dict(utc),
        "utc_sha256": utc_sha256,
        "ut1_manifest": dict(ut1),
        "ut1_sha256": ut1_sha256,
        "mmode_dimensions": {
            "sidereal_samples": grid.sidereal_samples,
            "lmax": int(dimensions.lmax),
            "mmax": int(dimensions.mmax),
            "quadrature_nside": int(dimensions.quadrature_nside),
            "lcheck": int(dimensions.lcheck),
            "mcheck": int(dimensions.mcheck),
            "qcheck": int(dimensions.qcheck),
        },
        "antenna_rows": antenna_rows,
        "baseline_rows": baseline_rows,
        "frequency_rows": frequency_rows,
        "receptor_rows": receptor_rows,
        "correlation_rows": correlation_rows,
        "beam_rows": beam_rows,
        "sky_component_rows": sky_rows,
        "direction_input_rows": direction_rows,
        "jones_term_rows": jones_rows,
        "transfer_grid_catalog": catalog,
        "precision": "standard",
        "result_dtype": "complex128",
        "convention_identity_sha256": object_digest(
            "radiosim.mmode-conventions.v1", dict(CONVENTION_IDENTITY)
        ),
    }
    return manifest, object_digest("radiosim.mmode-input-identity.v1", manifest)


def _identity_manifest(
    schema: str, kind: str, scalars: Sequence[tuple[str, str, Any]]
) -> tuple[dict[str, Any], str]:
    """Return one parameter/morphology identity and its digest."""
    manifest = {
        "schema_version": schema,
        "identity_kind": kind,
        "scalar_rows": [
            {"name": name, "type": row_type, "value": value}
            for name, row_type, value in sorted(scalars)
        ],
        "array_rows": [],
    }
    return manifest, object_digest(schema, manifest)


def _beam_rows(
    beam_system: Any, instrument: Any, antenna_ids: Sequence[Any]
) -> list[dict[str, Any]]:
    """Return the beam rows, grouped by resolved response identity.

    ``BeamSystem.response_key`` is the canonical grouping key: two antennas
    share it exactly when their resolved responses are identical, which is what
    a class/parameter group means here.  Rows appear in first-assigned-antenna
    order and partition the antenna indices exactly once.
    """
    state = beam_system.state
    handler_by_id = {handler.handler_id: handler for handler in state.handlers}
    assignment = dict(state.assignment_handler_ids)
    groups: list[dict[str, Any]] = []
    index_by_key: dict[str, int] = {}
    for index, antenna in enumerate(antenna_ids):
        key = beam_system.response_key(antenna)
        if key not in index_by_key:
            handler = handler_by_id[assignment[antenna]]
            scalars: list[tuple[str, str, Any]] = [
                ("definition_fingerprint", "literal", handler.definition_fingerprint),
                ("handler_kind", "literal", handler.kind),
                ("response_key", "literal", key),
                (
                    "scientific_fingerprint",
                    "literal",
                    handler.scientific_fingerprint,
                ),
            ]
            manifest, digest = _identity_manifest(
                "radiosim.mmode-parameter-identity.v1", handler.kind, scalars
            )
            index_by_key[key] = len(groups)
            groups.append(
                {
                    "beam_index": len(groups),
                    "assigned_antenna_indices": [],
                    "class_qualname": type(beam_system).__qualname__,
                    "electric_field_basis": "native_feed",
                    "normalization": (
                        "uvbeam_peak_common_v1"
                        if handler.kind == "fits"
                        else "unmodified_ideal_aperture_v1"
                    ),
                    "parameter_identity_manifest": manifest,
                    "parameter_identity_sha256": digest,
                }
            )
        groups[index_by_key[key]]["assigned_antenna_indices"].append(index)
    del instrument
    return groups


#: The ``polarization_frame`` value for a payload that may
#: omit the tangent block -- one with no non-zero ``Q`` or ``U``.
NO_LINEAR_POLARIZATION_FRAME: Final = "not_applicable_no_linear_polarization"


def _sky_component_rows(
    request: Any,
    directions: Sequence[LedgerDirection],
    frequencies_hz: np.ndarray,
    tangent_frame: Any = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return the sky-component and direction-input row arrays.

    Each component's ``polarization_frame`` is the canonical tangent block of
    the basis its catalogue states ``Q`` and ``U`` in (``icrs`` for point
    sources, the map's ``coordinate_frame`` for a HEALPix map) when that
    component carries linear polarization, and the fixed
    ``not_applicable_no_linear_polarization`` literal otherwise.  A polarized run
    whose identity manifest claimed the literal would describe a different sky
    from the one it integrated.  Components appear in the fixed
    ``("point", "healpix")`` order.
    """
    from radiosim.core.sky.containers import TangentPolarizationFrame

    del tangent_frame  # each component's own basis is recorded
    frequencies = [float(value) for value in frequencies_hz]
    healpix = getattr(getattr(request, "sky_model", None), "healpix", None)
    coordinate_frames = {
        "point": "icrs",
        "native_healpix": "icrs" if healpix is None else str(healpix.coordinate_frame),
    }
    direction_rows = [
        {
            "direction_input_manifest": direction_input_manifest(row, frequencies),
            "direction_input_sha256": object_digest(
                "radiosim.mmode-direction-input.v1",
                direction_input_manifest(row, frequencies),
            ),
        }
        for row in directions
    ]
    by_kind: dict[str, list[str]] = {}
    linear_by_kind: dict[str, bool] = {}
    for position, row in enumerate(directions):
        if row.source_kind not in ("point", "native_healpix"):
            continue
        by_kind.setdefault(row.source_kind, []).append(
            direction_rows[position]["direction_input_sha256"]
        )
        stokes = np.asarray(row.resolved_stokes_iau, dtype=np.float64)
        linear = stokes[:, 1:3] if stokes.size else stokes
        linear_by_kind[row.source_kind] = linear_by_kind.get(
            row.source_kind, False
        ) or bool(np.any(linear[np.isfinite(linear)] != 0.0))
    component_rows: list[dict[str, Any]] = []
    present = [kind for kind in ("point", "native_healpix") if kind in by_kind]
    for component_index, kind in enumerate(present):
        polarization_frame: Any = (
            TangentPolarizationFrame.canonical(coordinate_frames[kind]).as_mapping()
            if linear_by_kind[kind]
            else NO_LINEAR_POLARIZATION_FRAME
        )
        morphology, morphology_sha256 = _identity_manifest(
            "radiosim.mmode-morphology-identity.v1",
            kind,
            [
                ("element_count", "integer", str(len(by_kind[kind]))),
                ("representation", "literal", kind),
            ],
        )
        component_rows.append(
            {
                "component_index": component_index,
                "representation": (
                    "point_sources" if kind == "point" else "healpix_map"
                ),
                "coordinate_frame": coordinate_frames[kind],
                "polarization_frame": polarization_frame,
                "polarization_frame_sha256": object_digest(
                    "radiosim.sky-tangent-polarization.v1",
                    polarization_frame,
                ),
                "morphology_identity_manifest": morphology,
                "morphology_identity_sha256": morphology_sha256,
                "direction_input_sha256s": by_kind[kind],
            }
        )
    return component_rows, direction_rows


def _jones_term_rows(jones: Any) -> list[dict[str, Any]]:
    """Return the Jones-term rows: the chain in canonical order, then ``M``, ``Q``.

    Each row carries the digest of the term's recorded configuration and the
    inventory's own ``jones_sha256``, so two runs whose terms differ in any
    parameter, seed or input file have different input identities.
    """
    rows: list[dict[str, Any]] = []
    terms: tuple[Any, ...] = (
        *tuple(getattr(jones, "chain_terms", ()) or ()),
        *tuple(getattr(jones, "baseline_terms", ()) or ()),
    )
    if not terms:
        return rows
    snapshot = jones.to_snapshot()
    for index, term in enumerate(terms):
        qualname = type(term).__qualname__
        letter = str(term.name)
        scalars: list[tuple[str, str, Any]] = [
            ("class_qualname", "literal", qualname),
            (
                "is_direction_dependent",
                "boolean",
                bool(getattr(term, "is_direction_dependent", False)),
            ),
            ("jones_sha256", "literal", str(snapshot["jones_sha256"])),
            ("term_name", "literal", letter),
            (
                "term_snapshot_sha256",
                "literal",
                hashlib.sha256(
                    json.dumps(
                        snapshot["term_snapshots"][letter],
                        sort_keys=True,
                        separators=(",", ":"),
                        ensure_ascii=False,
                        allow_nan=False,
                    ).encode("utf-8")
                ).hexdigest(),
            ),
        ]
        if letter == "Q":
            # The smearing bandwidths are the run's channel widths, which no
            # other row of this manifest states.
            scalars.append(
                (
                    "channel_widths_sha256",
                    "literal",
                    array_digest(
                        "radiosim.mmode-channel-widths.v1",
                        "channel_width",
                        ["frequency"],
                        "Hz",
                        np.asarray(term._channel_widths_hz, dtype=np.float64),
                        dtype="float64-be",
                    ),
                )
            )
        manifest, digest = _identity_manifest(
            "radiosim.mmode-parameter-identity.v1", qualname, scalars
        )
        rows.append(
            {
                "term_index": index,
                "term_name": letter,
                "class_qualname": qualname,
                "parameter_identity_manifest": manifest,
                "parameter_identity_sha256": digest,
                "time_stationarity": "stationary",
            }
        )
    return rows


def build_frame_certificate(
    *,
    grid: CanonicalEraGrid,
    frame: FrozenFrame,
    context: KernelContext,
    directions: Sequence[LedgerDirection],
    beam_peak_ceiling: float,
    input_identity_sha256: str,
    workers: int = 1,
) -> FrameCertificate:
    """Compute the certificate in memory, before harmonic work.

    Both censuses run over the complete direction ledger: the frozen analytic
    trajectory from its exact integer-ratio topology decision, and the
    operational trajectory from the certified-ceiling scan.  Their
    closed root enclosures then enter the unchanged pairing, lift, slab, sign
    and membership machinery, and the point/native rows drive the horizon-split
    Gauss-64/128 direct cubes with their certified magnitude-ceiling error
    disks.

    The returned row is the complete frame row less exactly
    ``fixture_id``, ``certificate_sha256`` and ``pass``, which is precisely the
    preimage that is hashed, so a caller adds those three fields and embeds the
    row verbatim rather than rebuilding it.
    """
    horizon_lo, horizon_hi = grid.horizon_domain
    frozen = [
        frozen_horizon_trajectory(
            frame, row.cirs_direction, horizon_lo=horizon_lo, horizon_hi=horizon_hi
        )
        for row in directions
    ]
    scan = scan_operational_horizon(
        frame=frame,
        grid=grid,
        ra_rad=np.asarray([row.icrs_ra_rad for row in directions]),
        dec_rad=np.asarray([row.icrs_dec_rad for row in directions]),
        frozen_root_bounds=[
            [
                bound
                for root in trajectory.roots
                for bound in (root.turn_lo, root.turn_hi)
            ]
            for trajectory in frozen
        ],
        direction_ids=[row.direction_id for row in directions],
    )

    retained_guards = sum(
        1 for entry in scan.crossing_rows if entry["classification"] == "guard_interval"
    )
    if retained_guards != scan.guard_count:
        raise ValueError(
            "the retained guard rows do not account for every guard the scan "
            "emitted; the economy projection would hide a flank"
        )
    direction_rows, direction_ledger = _direction_rows(directions, context)
    catalog, catalog_sha256 = _transfer_catalog(directions)
    enclosure_manifest, enclosure_sha256 = _enclosure_manifest(
        input_identity_sha256=input_identity_sha256,
        frame_matrix_sha256=frame.frame_matrix_sha256,
    )

    pair_rows, slab_rows, root_max_rad, mismatch_measure_turn = _pair_roots(
        directions, frozen, scan.roots, grid
    )
    slab_geometry: dict[str, list[tuple[Fraction, Fraction]]] = {}
    for slab in slab_rows:
        pieces = slab_geometry.setdefault(str(slab["direction_id"]), [])
        for piece in slab["pieces"]:
            pieces.append(
                (Fraction(str(piece["turn_lo"])), Fraction(str(piece["turn_hi"])))
            )
    sign_rows, sign_mismatches = _sign_intervals(
        directions, frozen, scan.roots, slab_geometry, grid, scan.evaluator
    )
    membership_rows, membership_ledger, membership_mismatches = _membership(
        directions, frozen, scan.centre_values, slab_geometry, grid
    )
    # The economy is a projection, not a loss, and that claim is
    # checked rather than asserted: the retained masks are expanded back to the
    # complete per-sample array here and re-digested against the ledger.
    if expand_membership_masks(membership_rows, grid) != membership_ledger:
        raise ValueError(
            "the retained horizon-membership masks do not expand to their "
            "ledger digest; the economy projection is not lossless"
        )
    phase = _phase_census(
        grid=grid,
        frame=frame,
        context=context,
        directions=directions,
        frozen=frozen,
        operational_roots=scan.roots,
    )
    direct = _direct_cubes(
        grid=grid,
        frame=frame,
        context=context,
        directions=directions,
        frozen=frozen,
        operational_roots=scan.roots,
        operational_scan=scan,
        beam_peak_ceiling=beam_peak_ceiling,
        input_identity_sha256=input_identity_sha256,
        enclosure_manifest_sha256=enclosure_sha256,
        workers=workers,
    )

    exact_tau = Fraction(*TAU.as_integer_ratio())
    paired = sum(len(row["pairs"]) for row in pair_rows)
    root_count_mismatches = sum(
        1
        for row in pair_rows
        if row["frozen_root_count"] != row["operational_root_count"]
    )
    orientation_mismatches = sum(
        int(row["orientation_mismatch_count"]) for row in pair_rows
    )

    kinds = [row.source_kind for row in directions]
    roles = [row.transfer_role for row in directions]
    point_count = kinds.count("point")
    native_count = kinds.count("native_healpix")
    production_count = sum(
        1
        for kind, role in zip(kinds, roles, strict=True)
        if kind == "transfer_quadrature" and role == "production"
    )
    diagnostic_count = sum(
        1
        for kind, role in zip(kinds, roles, strict=True)
        if kind == "transfer_quadrature" and role == "diagnostic"
    )
    transfer_count = production_count + diagnostic_count

    samples = grid.sidereal_samples
    cells = 4 * samples * context.n_baselines * context.n_frequencies
    direct_directions = sum(1 for row in directions if row.is_direct_contributor)

    scale_q = max(
        1.0,
        float(np.max(np.abs(direct["F128"]))) if direct["F128"].size else 0.0,
        float(np.max(np.abs(direct["O128"]))) if direct["O128"].size else 0.0,
    )
    change_frozen = (
        float(np.max(np.abs(direct["F128"] - direct["F64"])))
        if direct["F128"].size
        else 0.0
    )
    change_operational = (
        float(np.max(np.abs(direct["O128"] - direct["O64"])))
        if direct["O128"].size
        else 0.0
    )
    upper = np.abs(direct["F128"] - direct["O128"]) + direct["EF"] + direct["EO"]
    scale_frame = max(
        1.0,
        float(np.max(np.abs(direct["O128"]) + direct["EO"])) if upper.size else 0.0,
    )
    cube_max = float(np.max(upper)) if upper.size else 0.0
    reference_norm = max(
        float(np.linalg.norm(direct["O128"].reshape(-1))) if upper.size else 0.0,
        math.sqrt(cells),
    )
    cube_l2 = (
        float(np.linalg.norm(upper.reshape(-1)) / reference_norm)
        if reference_norm > 0.0
        else 0.0
    )

    row: dict[str, Any] = {
        "site_manifest": frame.site_manifest,
        "site_sha256": frame.site_sha256,
        "input_identity_sha256": input_identity_sha256,
        "iers_table_sha256": frame.iers_table_sha256,
        "frame_matrix_manifest": frame.frame_matrix_manifest,
        "frame_matrix_sha256": frame.frame_matrix_sha256,
        "canonical_era_turn_grid_sha256": grid.canonical_era_turn_grid_sha256,
        "canonical_era_grid_sha256": grid.canonical_era_grid_sha256,
        "pm_source_unit": frame.pm_source_unit,
        "pom00_argument_unit": frame.pom00_argument_unit,
        "xp0_arcsec": f64be(frame.xp0_arcsec),
        "yp0_arcsec": f64be(frame.yp0_arcsec),
        "das2r_rad_per_arcsec": f64be(frame.das2r_rad_per_arcsec),
        "xp0_rad": f64be(frame.xp0_rad),
        "yp0_rad": f64be(frame.yp0_rad),
        "sp0_rad": f64be(frame.sp0_rad),
        "diagnostic_qcheck_nsides": sorted(
            {
                int(entry.transfer_nside)
                for entry in directions
                if entry.transfer_role == "diagnostic"
            }
        ),
        "transfer_grid_catalog": catalog,
        "transfer_grid_catalog_sha256": catalog_sha256,
        "direction_rows": direction_rows,
        "direction_ledger_sha256": direction_ledger,
        "horizon_scan_manifest": scan.manifest(),
        "horizon_scan_sha256": scan.manifest_sha256(),
        "horizon_scan_crossing_rows": list(scan.crossing_rows),
        "horizon_scan_summary_rows": list(scan.summary_rows),
        "horizon_scan_ledger_sha256": scan.ledger_sha256,
        "horizon_root_pair_rows": pair_rows,
        "horizon_root_pair_ledger_sha256": object_digest(
            "radiosim.mmode-horizon-root-pairs.v1", pair_rows
        ),
        "horizon_slab_rows": slab_rows,
        "horizon_slab_ledger_sha256": object_digest(
            "radiosim.mmode-horizon-slabs.v1", slab_rows
        ),
        "horizon_sign_interval_rows": sign_rows,
        "horizon_sign_interval_ledger_sha256": object_digest(
            "radiosim.mmode-horizon-sign-intervals.v1", sign_rows
        ),
        "horizon_membership_mask_rows": membership_rows,
        "horizon_membership_ledger_sha256": membership_ledger,
        "direct_split_rows": direct["split_rows"],
        "direct_split_ledger_sha256": direct["split_ledger_sha256"],
        "direct_integrand_enclosure_manifest": enclosure_manifest,
        "direct_integrand_enclosure_sha256": enclosure_sha256,
        "sidereal_samples": samples,
        "quadrature_nside": next(
            (
                int(entry.transfer_nside)
                for entry in directions
                if entry.transfer_role == "production"
            ),
            0,
        ),
        "n_baselines": context.n_baselines,
        "n_frequencies": context.n_frequencies,
        "n_correlations": 4,
        "expected_point_direction_count": point_count,
        "evaluated_point_direction_count": point_count,
        "expected_native_healpix_direction_count": native_count,
        "evaluated_native_healpix_direction_count": native_count,
        "expected_production_transfer_direction_count": production_count,
        "evaluated_production_transfer_direction_count": production_count,
        "expected_diagnostic_transfer_direction_count": diagnostic_count,
        "evaluated_diagnostic_transfer_direction_count": diagnostic_count,
        "expected_transfer_quadrature_direction_count": transfer_count,
        "evaluated_transfer_quadrature_direction_count": transfer_count,
        "expected_direction_count": len(directions),
        "evaluated_direction_count": len(directions),
        "expected_phase_comparison_count": phase["expected"],
        "evaluated_phase_comparison_count": phase["evaluated"],
        "expected_horizon_trajectory_count": len(directions),
        "evaluated_horizon_trajectory_count": len(frozen),
        "expected_horizon_root_pair_row_count": len(directions),
        "evaluated_horizon_root_pair_row_count": len(pair_rows),
        "expected_horizon_membership_count": len(directions) * samples,
        "evaluated_horizon_membership_count": sum(
            int(entry["sample_count"]) for entry in membership_rows
        ),
        "expected_direct_exposure_split_count": direct_directions * samples,
        "evaluated_direct_exposure_split_count": direct["exposure_split_count"],
        "expected_direct_split_row_count": len(direct["split_rows"]),
        "evaluated_direct_split_row_count": len(direct["split_rows"]),
        "expected_frozen_gauss64_node_count": direct["node_totals"]["F64"],
        "evaluated_frozen_gauss64_node_count": direct["node_totals"]["F64"],
        "expected_frozen_gauss128_node_count": direct["node_totals"]["F128"],
        "evaluated_frozen_gauss128_node_count": direct["node_totals"]["F128"],
        "expected_operational_gauss64_node_count": direct["node_totals"]["O64"],
        "evaluated_operational_gauss64_node_count": direct["node_totals"]["O64"],
        "expected_operational_gauss128_node_count": direct["node_totals"]["O128"],
        "evaluated_operational_gauss128_node_count": direct["node_totals"]["O128"],
        "horizon_isolation_interval_count": scan.isolation_interval_count,
        "horizon_unresolved_interval_count": 0,
        "expected_horizon_slab_row_count": paired,
        "evaluated_horizon_slab_row_count": len(slab_rows),
        "expected_horizon_sign_interval_count": len(sign_rows),
        "evaluated_horizon_sign_interval_count": len(sign_rows),
        "horizon_root_count_mismatches": root_count_mismatches,
        "horizon_root_orientation_mismatches": orientation_mismatches,
        "horizon_membership_mismatches": membership_mismatches,
        "horizon_outside_slab_sign_mismatches": sign_mismatches,
        "horizon_paired_root_count": paired,
        "horizon_mismatch_slab_count": len(slab_rows),
        "horizon_mismatch_measure_turn": canonical_rational(mismatch_measure_turn),
        "horizon_mismatch_measure_rad": _round_up_fraction(
            exact_tau * mismatch_measure_turn
        ),
        "horizon_mismatch_measure_limit_rad": FRAME_ROOT_LIMIT_RAD * paired,
        "horizon_root_max_rad": root_max_rad,
        "horizon_root_limit_rad": FRAME_ROOT_LIMIT_RAD,
        "phase_max_rad": phase["phase_max_rad"],
        "phase_limit_rad": FRAME_PHASE_LIMIT_RAD,
        "expected_cube_cell_count": cells,
        "evaluated_frozen_gauss64_cube_cell_count": int(direct["F64"].size),
        "evaluated_frozen_gauss128_cube_cell_count": int(direct["F128"].size),
        "evaluated_operational_gauss64_cube_cell_count": int(direct["O64"].size),
        "evaluated_operational_gauss128_cube_cell_count": int(direct["O128"].size),
        "compared_frozen_gauss_change_cell_count": int(direct["F128"].size),
        "compared_operational_gauss_change_cell_count": int(direct["O128"].size),
        "evaluated_frozen_enclosure_error_cell_count": int(direct["EF"].size),
        "evaluated_operational_enclosure_error_cell_count": int(direct["EO"].size),
        "frozen_gauss64_cube_sha256": _cube_identity(direct["F64"], "frozen_gauss64"),
        "frozen_gauss128_cube_sha256": _cube_identity(
            direct["F128"], "frozen_gauss128"
        ),
        "operational_gauss64_cube_sha256": _cube_identity(
            direct["O64"], "operational_gauss64"
        ),
        "operational_gauss128_cube_sha256": _cube_identity(
            direct["O128"], "operational_gauss128"
        ),
        "frozen_enclosure_error_cube_sha256": _error_cube_identity(direct["EF"]),
        "operational_enclosure_error_cube_sha256": array_digest(
            "radiosim.mmode-direct-root-error.v1",
            "operational_enclosure_error",
            list(_CUBE_AXES),
            "Jy",
            direct["EO"],
            dtype="float64-be",
        ),
        "direct_gauss_scale_jy": scale_q,
        "frozen_gauss_change_max_jy": change_frozen,
        "operational_gauss_change_max_jy": change_operational,
        "direct_gauss_change_max_jy": max(change_frozen, change_operational),
        "direct_gauss_change_limit_jy": 1e-11 * scale_q,
        "cube_scale_jy": scale_frame,
        "cube_max_jy": cube_max,
        "cube_limit_jy": 5e-5 * scale_frame + 1e-10,
        "cube_l2": cube_l2,
        "cube_l2_limit": 5e-5,
        "direction_diagnostic_max_rad": phase["direction_diagnostic_max_rad"],
        "direction_diagnostic_argmax_id": phase["direction_diagnostic_argmax_id"],
        "direction_diagnostic_argmax_phase": phase["direction_diagnostic_argmax_phase"],
        "basis_diagnostic_max_rad": phase["basis_diagnostic_max_rad"],
        "basis_diagnostic_argmax_id": phase["basis_diagnostic_argmax_id"],
        "basis_diagnostic_argmax_phase": phase["basis_diagnostic_argmax_phase"],
    }
    fluctuation = direct.get("fluctuation")
    if fluctuation is not None:
        row["screen_quadrature"] = {
            "rule": SCREEN_QUADRATURE_ID,
            "panel_half_phase_gauss64_rad": f64be(SCREEN_PANEL_HALF_PHASE_RAD),
            "astrometry_support_seconds": f64be(SCREEN_ASTROMETRY_SECONDS),
        }
        row["screen_fluctuation_cube_sha256"] = _cube_identity(
            fluctuation, "screen_fluctuation"
        )
    passed = (
        root_count_mismatches == 0
        and orientation_mismatches == 0
        and membership_mismatches == 0
        and sign_mismatches == 0
        and row["horizon_unresolved_interval_count"] == 0
        and root_max_rad <= FRAME_ROOT_LIMIT_RAD
        and row["horizon_mismatch_measure_rad"]
        <= row["horizon_mismatch_measure_limit_rad"]
        and phase["phase_max_rad"] <= FRAME_PHASE_LIMIT_RAD
        and row["direct_gauss_change_max_jy"] <= row["direct_gauss_change_limit_jy"]
        and cube_max <= row["cube_limit_jy"]
        and cube_l2 <= 5e-5
    )
    digest = certificate_identity(row)
    row_with_identity = dict(row)
    row_with_identity["certificate_sha256"] = digest
    return FrameCertificate(
        certificate_sha256=digest,
        row=row_with_identity,
        frozen_gauss64=direct["F64"],
        frozen_gauss128=direct["F128"],
        operational_gauss64=direct["O64"],
        operational_gauss128=direct["O128"],
        frozen_enclosure_error=direct["EF"],
        operational_enclosure_error=direct["EO"],
        passed=passed,
        screen_fluctuation=fluctuation,
    )


def _direction_rows(
    directions: Sequence[LedgerDirection], context: KernelContext
) -> tuple[list[dict[str, Any]], str]:
    """Return the canonical direction ledger rows and their digest."""
    frequencies = [f64be(float(value)) for value in context.frequencies_hz]
    rows: list[dict[str, Any]] = []
    for row in directions:
        vector = np.asarray(row.cirs_direction, dtype=np.float64)
        stokes = np.asarray(row.resolved_stokes_iau, dtype=np.float64)
        if not np.all(np.isfinite(stokes)):
            raise ValueError("a direction payload is not finite")
        manifest = {
            "schema_version": "radiosim.mmode-direction-input.v1",
            "direction_id": row.direction_id,
            "source_kind": row.source_kind,
            "component_index": row.component_index,
            "source_index": row.source_index,
            "transfer_role": row.transfer_role,
            "transfer_nside": row.transfer_nside,
            "cirs_direction_f64be": [f64be(float(value)) for value in vector],
            "run_frequency_hz_f64be": frequencies,
            "active_frequency_mask": [bool(flag) for flag in row.active_frequency_mask],
            "resolved_stokes_iau_f64be": [
                f64be(float(value)) for value in stokes.reshape(-1)
            ],
            "integration_weight_f64be": f64be(float(row.integration_weight)),
        }
        rows.append(
            {
                "direction_id": row.direction_id,
                "source_kind": row.source_kind,
                "component_index": row.component_index,
                "source_index": row.source_index,
                "transfer_role": row.transfer_role,
                "transfer_nside": row.transfer_nside,
                "cirs_direction_sha256": array_digest(
                    "radiosim.mmode-cirs-direction.v1",
                    "cirs_direction",
                    ["cartesian"],
                    "dimensionless",
                    vector,
                    dtype="float64-be",
                ),
                "active_frequency_mask": [
                    bool(flag) for flag in row.active_frequency_mask
                ],
                "active_frequency_count": int(sum(row.active_frequency_mask)),
                "direction_input_sha256": object_digest(
                    "radiosim.mmode-direction-input.v1", manifest
                ),
            }
        )
    return rows, object_digest("radiosim.mmode-direction-ledger.v1", rows)


def direction_input_manifest(
    row: LedgerDirection, frequencies_hz: Sequence[float]
) -> dict[str, Any]:
    """Return the complete direction-input preimage for one row."""
    vector = np.asarray(row.cirs_direction, dtype=np.float64)
    stokes = np.asarray(row.resolved_stokes_iau, dtype=np.float64)
    if not np.all(np.isfinite(stokes)) or not np.all(np.isfinite(vector)):
        raise ValueError("a direction payload is not finite")
    return {
        "schema_version": "radiosim.mmode-direction-input.v1",
        "direction_id": row.direction_id,
        "source_kind": row.source_kind,
        "component_index": row.component_index,
        "source_index": row.source_index,
        "transfer_role": row.transfer_role,
        "transfer_nside": row.transfer_nside,
        "cirs_direction_f64be": [f64be(float(value)) for value in vector],
        "run_frequency_hz_f64be": [f64be(float(value)) for value in frequencies_hz],
        "active_frequency_mask": [bool(flag) for flag in row.active_frequency_mask],
        "resolved_stokes_iau_f64be": [
            f64be(float(value)) for value in stokes.reshape(-1)
        ],
        "integration_weight_f64be": f64be(float(row.integration_weight)),
    }


def _transfer_catalog(
    directions: Sequence[LedgerDirection],
) -> tuple[list[dict[str, Any]], str]:
    """Return the transfer-grid catalogue and its digest."""
    groups: list[tuple[str, int]] = []
    members: dict[tuple[str, int], list[str]] = {}
    for row in directions:
        if row.source_kind != "transfer_quadrature":
            continue
        key = (row.transfer_role, int(row.transfer_nside))
        if key not in members:
            members[key] = []
            groups.append(key)
        members[key].append(row.direction_id)
    production = [key for key in groups if key[0] == "production"]
    diagnostic = sorted(
        (key for key in groups if key[0] == "diagnostic"), key=lambda key: key[1]
    )
    catalog = [
        {
            "transfer_grid_id": f"{role}:{nside}",
            "transfer_role": role,
            "transfer_nside": nside,
            "expected_direction_count": 12 * nside**2,
            "evaluated_direction_count": len(members[(role, nside)]),
            "direction_id_ledger_sha256": object_digest(
                "radiosim.mmode-transfer-grid-direction-ids.v1",
                members[(role, nside)],
            ),
        }
        for role, nside in (*production, *diagnostic)
    ]
    return catalog, object_digest("radiosim.mmode-transfer-grid-catalog.v1", catalog)


def _enclosure_manifest(
    *, input_identity_sha256: str, frame_matrix_sha256: str
) -> tuple[dict[str, Any], str]:
    """Return the direct-integrand enclosure manifest and digest."""
    root = Path(__file__).resolve().parent
    implementation = [
        {
            "path": path,
            "sha256": hashlib.sha256((root / Path(path).name).read_bytes()).hexdigest(),
        }
        for path in sorted(
            (
                "src/radiosim/core/mmode/frame.py",
                "src/radiosim/core/mmode/solver.py",
                "src/radiosim/core/mmode/transfer.py",
            )
        )
    ]
    constants = [
        ("coherency_half_factor", "binary64", f64be(0.5)),
        ("enclosure_accumulation_rounding", "literal", "toward_positive_infinity"),
        ("fringe_operator_norm_ceiling", "binary64", f64be(1.0)),
        ("gauss_order_high", "integer", "128"),
        ("gauss_order_low", "integer", "64"),
        ("hadamard_factor_norm_ceiling", "binary64", f64be(1.0)),
        (
            "magnitude_ceiling_rounding",
            "literal",
            "nextafter_toward_positive_infinity",
        ),
        ("root_cell_nominal_contribution", "literal", "exact_complex_zero"),
        (
            "rectangle_form",
            "literal",
            "[-G_abs,G_abs,-G_abs,G_abs]",
        ),
    ]
    manifest = {
        "schema_version": "radiosim.mmode-direct-integrand-enclosure.v1",
        "algorithm_id": "radiosim.mmode-direct-integrand-enclosure.v1",
        "implementation_files": implementation,
        "constant_rows": [
            {"name": name, "type": kind, "value": value}
            for name, kind, value in sorted(constants)
        ],
        "input_identity_sha256": input_identity_sha256,
        "frame_matrix_sha256": frame_matrix_sha256,
    }
    return manifest, object_digest(
        "radiosim.mmode-direct-integrand-enclosure.v1", manifest
    )


def _sign_intervals(
    directions: Sequence[LedgerDirection],
    frozen: Sequence[FrozenHorizonTrajectory],
    operational: Sequence[tuple[HorizonRootEnclosure, ...]],
    slabs: Mapping[str, Sequence[tuple[Fraction, Fraction]]],
    grid: CanonicalEraGrid,
    evaluator: Any,
) -> tuple[list[dict[str, Any]], int]:
    """Compare strict signs on every outside-slab complement piece.

    The union of both models' root sets splits the cycle; completeness makes
    each model's sign constant on every resulting open interval, so the strict
    signs are compared at each interval's deterministic interior midpoint,
    outside the paired-root mismatch slabs.

    The operational sign must come from the same public-API
    evaluator the scan consumes; the midpoints are not scan boundaries, so they
    are evaluated in one batch through that same object rather than through the
    frozen attitude.
    """
    horizon_lo, horizon_hi = grid.horizon_domain
    planned: list[tuple[int, int, Fraction, Fraction, Fraction]] = []
    for index, row in enumerate(directions):
        cuts = {horizon_lo, horizon_hi}
        for root in frozen[index].roots:
            for bound in (root.turn_lo, root.turn_hi):
                if horizon_lo < bound < horizon_hi:
                    cuts.add(bound)
        for root in operational[index]:
            for bound in root.ambiguous_span:
                if horizon_lo < bound < horizon_hi:
                    cuts.add(bound)
        for lower, upper in slabs.get(row.direction_id, ()):
            for bound in (lower, upper):
                if horizon_lo < bound < horizon_hi:
                    cuts.add(bound)
        ordered = sorted(cuts)
        interval_index = 0
        pieces = slabs.get(row.direction_id, ())
        for position in range(len(ordered) - 1):
            lower, upper = ordered[position], ordered[position + 1]
            if upper <= lower:
                continue
            middle = (lower + upper) / 2
            if any(start <= middle <= stop for start, stop in pieces):
                continue
            planned.append((index, interval_index, lower, upper, middle))
            interval_index += 1

    # The scan's context has ended by this later census. Reinstall the same
    # table: ambient IERS_Auto may substitute different polar-motion values.
    from radiosim.core.mmode.time import installed_iers_context

    with installed_iers_context():
        observed = (
            evaluator.at_pairs(
                [entry[0] for entry in planned], [entry[4] for entry in planned]
            )
            if planned
            else np.zeros(0, dtype=np.float64)
        )
    rows: list[dict[str, Any]] = []
    mismatches = 0
    for position, (index, interval_index, lower, upper, middle) in enumerate(planned):
        frozen_value = float(frozen[index].value(float(middle)))
        operational_value = float(observed[position])
        frozen_sign = 1 if frozen_value > 0.0 else -1
        operational_sign = 1 if operational_value > 0.0 else -1
        match = frozen_sign == operational_sign
        if not match:
            mismatches += 1
        rows.append(
            {
                "direction_id": directions[index].direction_id,
                "interval_index": interval_index,
                "turn_lo": canonical_rational(lower),
                "turn_hi": canonical_rational(upper),
                "midpoint_turn": canonical_rational(middle),
                "midpoint_rad_f64be": f64be(float(middle) * TAU),
                "frozen_sign": frozen_sign,
                "operational_sign": operational_sign,
                "match": match,
            }
        )
    return rows, mismatches


def _phase_census(
    *,
    grid: CanonicalEraGrid,
    frame: FrozenFrame,
    context: KernelContext,
    directions: Sequence[LedgerDirection],
    frozen: Sequence[FrozenHorizonTrajectory],
    operational_roots: Sequence[tuple[HorizonRootEnclosure, ...]],
) -> dict[str, Any]:
    """Compare frozen and operational fringe phase at every phase node.

    ``P_d`` is the exact ordered phase-node ledger of direction ``d``: the
    retained sample centres, the exposure boundaries, and both models'
    root-enclosure endpoints.  Every ``(baseline, frequency)`` cell of every node
    is compared, which is what ``expected_phase_comparison_count`` counts.

    Finite geometric-phase differences are reduced to absolute principal phases
    in ``[0, pi]`` before taking the maximum. Nonnegative phases already in that
    interval are preserved exactly; nonfinite phase arithmetic is refused.
    """
    from radiosim.core.mmode.time import installed_iers_context

    samples = grid.sidereal_samples
    shared: set[Fraction] = set()
    for index in range(samples):
        shared.add(grid.center_turn(index))
        lower, upper = grid.exposure_turns(index)
        shared.add(lower)
        shared.add(upper)
    horizon_lo, horizon_hi = grid.horizon_domain

    nodes: list[list[Fraction]] = []
    for index in range(len(directions)):
        own = set(shared)
        for root in (*frozen[index].roots, *operational_roots[index]):
            for bound in (root.turn_lo, root.turn_hi):
                if horizon_lo <= bound <= horizon_hi:
                    own.add(bound)
        nodes.append(sorted(own))

    expected = (
        context.n_baselines * context.n_frequencies * sum(len(entry) for entry in nodes)
    )
    common = sorted(shared)
    wavenumber = TAU * context.frequencies_hz / _SPEED_OF_LIGHT_M_PER_S
    baselines = np.asarray(context.baseline_vectors_enu_m, dtype=np.float64)

    trajectory = _operational_directions(frame, directions)
    evaluated = 0
    phase_max = 0.0
    direction_max = 0.0
    direction_argmax = ("", "0/1")
    basis_max = 0.0
    basis_argmax = ("", "0/1")
    with installed_iers_context():
        for turn in common:
            frozen_enu = frozen_enu_at_phase(
                frame,
                np.stack([row.cirs_direction for row in directions]),
                float(turn) * TAU,
            )
            operational_enu = trajectory(turn)
            delta = frozen_enu - operational_enu
            projected = delta @ baselines.T
            phases = np.abs(projected[:, :, None] * wavenumber[None, None, :])
            if not np.all(np.isfinite(phases)):
                raise ValueError("m-mode phase census requires finite geometric phases")
            phases = np.remainder(phases, TAU, out=phases)
            phases = np.subtract(TAU, phases, out=phases, where=phases > TAU / 2.0)
            if phases.size:
                phase_max = max(phase_max, float(np.max(phases)))
                evaluated += int(phases.size)
                separation = np.arccos(
                    np.clip(np.sum(frozen_enu * operational_enu, axis=1), -1.0, 1.0)
                )
                position = int(np.argmax(separation))
                if float(separation[position]) > direction_max:
                    direction_max = float(separation[position])
                    direction_argmax = (
                        directions[position].direction_id,
                        canonical_rational(turn),
                    )
                rotation = _tangent_rotation(frozen_enu, operational_enu)
                position = int(np.argmax(rotation))
                if float(rotation[position]) > basis_max:
                    basis_max = float(rotation[position])
                    basis_argmax = (
                        directions[position].direction_id,
                        canonical_rational(turn),
                    )
        # The remaining nodes are direction-owned root bounds; every one of them
        # is compared at all ``B*F`` cells too.
        owned: list[tuple[int, Fraction]] = [
            (index, turn)
            for index, entry in enumerate(nodes)
            for turn in entry
            if turn not in shared
        ]
        if owned:
            frozen_enu = np.stack(
                [
                    frozen_enu_at_phase(
                        frame,
                        directions[index].cirs_direction[None, :],
                        float(turn) * TAU,
                    )[0]
                    for index, turn in owned
                ]
            )
            operational_enu = trajectory.at_pairs(
                [index for index, _turn in owned], [turn for _index, turn in owned]
            )
            delta = frozen_enu - operational_enu
            projected = delta @ baselines.T
            phases = np.abs(projected[:, :, None] * wavenumber[None, None, :])
            if not np.all(np.isfinite(phases)):
                raise ValueError("m-mode phase census requires finite geometric phases")
            phases = np.remainder(phases, TAU, out=phases)
            phases = np.subtract(TAU, phases, out=phases, where=phases > TAU / 2.0)
            phase_max = max(phase_max, float(np.max(phases)))
            evaluated += int(phases.size)
    return {
        "expected": expected,
        "evaluated": evaluated,
        "phase_max_rad": phase_max,
        "direction_diagnostic_max_rad": direction_max,
        "direction_diagnostic_argmax_id": direction_argmax[0],
        "direction_diagnostic_argmax_phase": direction_argmax[1],
        "basis_diagnostic_max_rad": basis_max,
        "basis_diagnostic_argmax_id": basis_argmax[0],
        "basis_diagnostic_argmax_phase": basis_argmax[1],
    }


def _tangent_rotation(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Return the tangent-basis rotation between two ``(E, N, U)`` direction sets.

    The local east direction of a topocentric tangent frame is
    ``normalize(up x n)``; the angle between the two frames' east vectors is the
    rotation a polarization basis would undergo, which is recorded as a
    non-gating attribution diagnostic.
    """
    up = np.asarray([0.0, 0.0, 1.0])
    east_first = np.cross(up, first)
    east_second = np.cross(up, second)
    first_norm = np.linalg.norm(east_first, axis=1)
    second_norm = np.linalg.norm(east_second, axis=1)
    safe = (first_norm > 0.0) & (second_norm > 0.0)
    cosine = np.ones(first.shape[0], dtype=np.float64)
    cosine[safe] = np.sum(east_first[safe] * east_second[safe], axis=1) / (
        first_norm[safe] * second_norm[safe]
    )
    return np.arccos(np.clip(cosine, -1.0, 1.0))


class _operational_directions:  # noqa: N801 - a callable evaluator, not a type
    """Public-Astropy ``(E, N, U)`` directions for the whole ledger.

    Only the public
    ``SkyCoord.transform_to(AltAz(...))`` values are consumed; the altitude and azimuth they
    return are converted to the same ``(East, North, Up)`` triad the frozen model
    reports, so the two are compared in one common frame.
    """

    def __init__(self, frame: FrozenFrame, directions: Sequence[LedgerDirection]):
        from astropy import units as u
        from astropy.coordinates import EarthLocation, SkyCoord

        self._frame = frame
        self._units = u
        self._site = EarthLocation.from_geodetic(
            lon=frame.longitude_deg * u.deg,
            lat=frame.latitude_deg * u.deg,
            height=frame.height_m * u.m,
        )
        self._coords = SkyCoord(
            ra=np.asarray([row.icrs_ra_rad for row in directions]) * u.rad,
            dec=np.asarray([row.icrs_dec_rad for row in directions]) * u.rad,
            frame="icrs",
        )

    def _times(self, turns: Sequence[Fraction]) -> Any:
        from astropy.time import Time

        from radiosim.core.mmode.time import ERA_RATE_TURNS_PER_UT1_DAY

        jd1, jd2 = self._frame.ut1_two_part
        exact = Fraction(jd2)
        second = np.asarray(
            [
                float(exact + Fraction(turn) / ERA_RATE_TURNS_PER_UT1_DAY)
                for turn in turns
            ],
            dtype=np.float64,
        )
        return Time(
            np.full(second.shape, float(jd1), dtype=np.float64),
            second,
            format="jd",
            scale="ut1",
        )

    @staticmethod
    def _triad(altaz: Any, unit: Any) -> np.ndarray:
        altitude = np.atleast_1d(altaz.alt.to_value(unit.rad))
        azimuth = np.atleast_1d(altaz.az.to_value(unit.rad))
        cosine = np.cos(altitude)
        return np.stack(
            (cosine * np.sin(azimuth), cosine * np.cos(azimuth), np.sin(altitude)),
            axis=-1,
        )

    def __call__(self, turn: Fraction) -> np.ndarray:
        from astropy.coordinates import AltAz

        times = self._times([turn])
        altaz = self._coords.transform_to(
            AltAz(obstime=times[0], location=self._site, pressure=0)
        )
        return self._triad(altaz, self._units)

    def along_track(self, index: int, turns: np.ndarray) -> np.ndarray:
        """Return one direction's operational triad at many close turns.

        The same public transform, with Astropy's own interpolation of the slowly
        varying astrometric quantities (precession, nutation, the Earth's
        position) between supports :data:`SCREEN_ASTROMETRY_SECONDS` apart; the
        Earth rotation angle is never interpolated.  Against the plain transform
        the directions moved by at most ``9e-16`` (five exposures of a day).
        """
        from radiosim.core.mmode.time import ERA_RATE_TURNS_PER_UT1_DAY

        astrometry: Any = import_module("astropy.coordinates.erfa_astrom")
        altaz_type: Any = import_module("astropy.coordinates").AltAz
        time_type: Any = import_module("astropy.time").Time
        owner: Any = self
        jd1, jd2 = self._frame.ut1_two_part
        second = float(jd2) + np.asarray(turns, dtype=np.float64) / float(
            ERA_RATE_TURNS_PER_UT1_DAY
        )
        times: Any = time_type(
            np.full(second.shape, float(jd1)), second, format="jd", scale="ut1"
        )
        support = astrometry.ErfaAstromInterpolator(
            SCREEN_ASTROMETRY_SECONDS * owner._units.s
        )
        with astrometry.erfa_astrom.set(support):
            altaz = owner._coords[int(index)].transform_to(
                altaz_type(obstime=times, location=owner._site, pressure=0)
            )
        return self._triad(altaz, self._units)

    def at_pairs(self, indices: Sequence[int], turns: Sequence[Fraction]) -> np.ndarray:
        """Return the operational triad for an element-wise batch."""
        from astropy.coordinates import AltAz

        times = self._times(turns)
        altaz = self._coords[np.asarray(indices, dtype=np.int64)].transform_to(
            AltAz(obstime=times, location=self._site, pressure=0)
        )
        return self._triad(altaz, self._units)


def _project_slab_hull(
    low: Fraction, high: Fraction, horizon_lo: Fraction, horizon_hi: Fraction
) -> tuple[bool, tuple[tuple[Fraction, Fraction], ...]]:
    """Project one exact short hull into the closed one-turn horizon domain."""
    if any(
        type(value) is not Fraction for value in (low, high, horizon_lo, horizon_hi)
    ):
        raise TypeError("slab and horizon endpoints must be exact Fractions")
    if horizon_hi - horizon_lo != 1:
        raise ValueError("slab projection requires a one-turn horizon")
    if high < low or high - low >= 1:
        raise ValueError("slab hull must be ordered and shorter than one turn")
    if high < horizon_lo or low > horizon_hi:
        raise ValueError("slab hull must intersect the horizon")
    if low < horizon_lo:
        if high == horizon_lo:
            return False, ((low + 1, horizon_hi),)
        return True, ((horizon_lo, high), (low + 1, horizon_hi))
    if high > horizon_hi:
        if low == horizon_hi:
            return False, ((horizon_lo, high - 1),)
        return True, ((horizon_lo, high - 1), (low, horizon_hi))
    return False, ((low, high),)


def _slab_union_measure(pieces: Sequence[tuple[Fraction, Fraction]]) -> Fraction:
    """Return exact union length for pieces belonging to one direction owner."""
    for low, high in pieces:
        if type(low) is not Fraction or type(high) is not Fraction:
            raise TypeError("slab endpoints must be exact Fractions")
        if high < low:
            raise ValueError("slab pieces must be ordered")
    ordered = sorted(pieces)
    measure = Fraction(0)
    if not ordered:
        return measure
    low, high = ordered[0]
    for next_low, next_high in ordered[1:]:
        if next_low <= high:
            high = max(high, next_high)
        else:
            measure += high - low
            low, high = next_low, next_high
    return measure + high - low


def _pair_roots(
    directions: Sequence[LedgerDirection],
    frozen: Sequence[FrozenHorizonTrajectory],
    operational: Sequence[tuple[HorizonRootEnclosure, ...]],
    grid: CanonicalEraGrid,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], float, Fraction]:
    """Pair owned roots and return projected direction-union measure in turns."""
    exact_tau = Fraction(*TAU.as_integer_ratio())
    pair_rows: list[dict[str, Any]] = []
    slab_rows: list[dict[str, Any]] = []
    root_max = 0.0
    measure = Fraction(0)
    for index, row in enumerate(directions):
        frozen_roots = frozen[index].roots
        operational_roots = operational[index]
        pairs: list[dict[str, Any]] = []
        selected: list[tuple[HorizonRootEnclosure, HorizonRootEnclosure]] = []
        direction_pieces: list[tuple[Fraction, Fraction]] = []
        mismatch = 0
        for orientation in ("rising", "setting"):
            left = [root for root in frozen_roots if root.orientation == orientation]
            right = [
                root for root in operational_roots if root.orientation == orientation
            ]
            mismatch += abs(len(left) - len(right))
            selected.extend(zip(left, right, strict=False))
        for first, second in selected:
            for root in (first, second):
                if (
                    type(root.turn_lo) is not Fraction
                    or type(root.turn_hi) is not Fraction
                ):
                    raise TypeError("root enclosure endpoints must be exact Fractions")
                if root.turn_hi < root.turn_lo:
                    raise ValueError("root enclosures must be ordered")
        selected.sort(key=lambda pair: (pair[0].turn_lo, pair[0].turn_hi))
        for pair_index, (first, second) in enumerate(selected):
            lift, delta = _best_lift(first, second)
            if type(lift) is not int or lift not in (-1, 0, 1):
                raise ValueError("slab projection requires a selected adjacent lift")
            delta_rad = _round_up_fraction(exact_tau * delta)
            root_max = max(root_max, delta_rad)
            low = min(first.turn_lo, second.turn_lo + lift)
            high = max(first.turn_hi, second.turn_hi + lift)
            wraps_seam, pieces = _project_slab_hull(low, high, *grid.horizon_domain)
            direction_pieces.extend(pieces)
            pairs.append(
                {
                    "pair_index": pair_index,
                    "orientation": first.orientation,
                    "operational_turn_lift": lift,
                    "frozen_root_turn_lo": canonical_rational(first.turn_lo),
                    "frozen_root_turn_hi": canonical_rational(first.turn_hi),
                    "operational_root_turn_lo": canonical_rational(second.turn_lo),
                    "operational_root_turn_hi": canonical_rational(second.turn_hi),
                    "lifted_operational_root_turn_lo": canonical_rational(
                        second.turn_lo + lift
                    ),
                    "lifted_operational_root_turn_hi": canonical_rational(
                        second.turn_hi + lift
                    ),
                    "worst_case_delta_turn": canonical_rational(delta),
                    "worst_case_delta_rad_f64be": f64be(delta_rad),
                }
            )
            slab_rows.append(
                {
                    "direction_id": row.direction_id,
                    "pair_index": pair_index,
                    "orientation": first.orientation,
                    "operational_turn_lift": lift,
                    "worst_case_delta_turn": canonical_rational(delta),
                    "worst_case_delta_rad_f64be": f64be(delta_rad),
                    "wraps_seam": wraps_seam,
                    "pieces": [
                        {
                            "piece_index": piece_index,
                            "turn_lo": canonical_rational(piece_low),
                            "turn_hi": canonical_rational(piece_high),
                        }
                        for piece_index, (piece_low, piece_high) in enumerate(pieces)
                    ],
                }
            )
        measure += _slab_union_measure(direction_pieces)
        pair_rows.append(
            {
                "direction_id": row.direction_id,
                "frozen_root_count": len(frozen_roots),
                "operational_root_count": len(operational_roots),
                "orientation_mismatch_count": mismatch,
                "pairs": pairs,
            }
        )
    return pair_rows, slab_rows, root_max, measure


def _best_lift(
    frozen: HorizonRootEnclosure, operational: HorizonRootEnclosure
) -> tuple[int, Fraction]:
    """Return the unique integer turn lift minimising the worst-case delta."""
    best: tuple[Fraction, int] | None = None
    for lift in (-1, 0, 1):
        delta = max(
            abs((operational.turn_lo + lift) - frozen.turn_hi),
            abs((operational.turn_hi + lift) - frozen.turn_lo),
        )
        if best is None or delta < best[0]:
            best = (delta, lift)
    assert best is not None
    return best[1], best[0]


def _round_up_fraction(value: Fraction) -> float:
    """Return the least binary64 not smaller than an exact rational."""
    nearest = float(value)
    if Fraction(nearest) < value:
        return float(np.nextafter(nearest, math.inf))
    return nearest


def _membership(
    directions: Sequence[LedgerDirection],
    frozen: Sequence[FrozenHorizonTrajectory],
    operational_centre_values: np.ndarray,
    slabs: Mapping[str, Sequence[tuple[Fraction, Fraction]]],
    grid: CanonicalEraGrid,
) -> tuple[list[dict[str, Any]], str, int]:
    """Compare strict ``alt > 0`` membership at every retained sample centre.

    One row is evaluated for every direction and sample centre, and
    ``horizon_membership_ledger_sha256`` digests that complete canonical
    per-sample array -- but the *retained* evidence embeds the compact
    per-direction mask form.  The expansion from masks back to per-sample rows
    is deterministic, because ``sample_turn`` and ``alpha_rad_f64be`` come from
    the one retained grid object, so nothing is lost: only the redundant
    per-row repetition of the grid.

    The expanded array is streamed straight into the digest here and never
    materialized.

    The two models evaluate membership *independently*:
    the frozen side from its own analytic trajectory and the operational side
    from the same public-API values the scan consumed -- never
    through the frozen attitude, which would make the counter a comparison of
    one model with itself.  Both sides then apply the one shared strict
    ``alt > 0`` predicate.

    The counter is scoped the way the sign intervals always were: a centre
    inside a paired-root mismatch slab records its models' possibly differing
    memberships into the slab accounting instead of being falsely required to
    agree, so only outside-slab disagreements are counted.  The per-direction
    mask ``mismatch_count`` remains the complete total, which is what the strict
    validator recomputes the outside-slab counter from.

    Returns
    -------
    tuple
        The mask rows, the expanded-array digest, and the outside-slab
        mismatch total.
    """
    samples = grid.sidereal_samples
    centres = [grid.center_turn(index) for index in range(samples)]
    values = np.asarray(operational_centre_values, dtype=np.float64)
    if values.shape != (samples, len(directions)):
        raise ValueError(
            "the operational centre values must be one row per retained sample "
            "centre and one column per direction"
        )

    frozen_bits = np.zeros((len(directions), samples), dtype=bool)
    operational_bits = np.asarray(strict_horizon_visible(values), dtype=bool).T.copy()
    for sample_index, turn in enumerate(centres):
        for index in range(len(directions)):
            frozen_bits[index, sample_index] = bool(
                strict_horizon_visible(frozen[index].value(float(turn)))
            )

    sample_turns = [canonical_rational(turn) for turn in centres]
    alpha = [f64be(grid.alpha_rad[index]) for index in range(samples)]

    mask_rows: list[dict[str, Any]] = []
    mismatches = 0
    for index, row in enumerate(directions):
        matches = frozen_bits[index] == operational_bits[index]
        row_mismatches = int(np.count_nonzero(~matches))
        pieces = slabs.get(row.direction_id, ())
        for sample_index in np.nonzero(~matches)[0].tolist():
            centre = centres[sample_index]
            if not any(start <= centre <= stop for start, stop in pieces):
                mismatches += 1
        mask_rows.append(
            {
                "direction_id": row.direction_id,
                "sample_count": samples,
                "frozen_visible_mask_hex": _visibility_mask_hex(frozen_bits[index]),
                "operational_visible_mask_hex": _visibility_mask_hex(
                    operational_bits[index]
                ),
                "mismatch_count": row_mismatches,
            }
        )

    def chunks() -> Iterator[bytes]:
        yield b"["
        emitted = 0
        for position, entry in enumerate(directions):
            for sample_index in range(samples):
                expanded = {
                    "alpha_rad_f64be": alpha[sample_index],
                    "direction_id": entry.direction_id,
                    "frozen_visible": bool(frozen_bits[position, sample_index]),
                    "match": bool(
                        frozen_bits[position, sample_index]
                        == operational_bits[position, sample_index]
                    ),
                    "operational_visible": bool(
                        operational_bits[position, sample_index]
                    ),
                    "sample_index": sample_index,
                    "sample_turn": sample_turns[sample_index],
                }
                if emitted:
                    yield b","
                yield canonical_json(expanded)
                emitted += 1
        yield b"]"

    ledger = streamed_domain_digest("radiosim.mmode-horizon-membership.v1", chunks)
    return mask_rows, ledger, mismatches


def _visibility_mask_hex(bits: np.ndarray) -> str:
    """Return the sample-ordered visibility mask.

    Lowercase hex of the sample-ordered bits, most significant bit first,
    zero-padded to whole bytes.
    """
    flags = np.asarray(bits, dtype=bool)
    width = (flags.size + 7) // 8
    value = 0
    for flag in flags:
        value = (value << 1) | int(bool(flag))
    value <<= (width * 8 - flags.size) if flags.size else 0
    return value.to_bytes(width, "big").hex() if width else ""


def expand_membership_masks(
    mask_rows: Sequence[Mapping[str, Any]], grid: CanonicalEraGrid
) -> str:
    """Re-digest the per-sample membership array from its retained masks.

    A strict validator must expand the masks, rebuild the
    per-sample array bytes, and re-digest them against the ledger digest.  This
    is that expansion, written once and shared by the runtime and the validator
    so the two cannot drift.
    """
    samples = grid.sidereal_samples
    sample_turns = [
        canonical_rational(grid.center_turn(index)) for index in range(samples)
    ]
    alpha = [f64be(grid.alpha_rad[index]) for index in range(samples)]

    def chunks() -> Iterator[bytes]:
        yield b"["
        emitted = 0
        for row in mask_rows:
            frozen_bits = _mask_bits(str(row["frozen_visible_mask_hex"]), samples)
            operational_bits = _mask_bits(
                str(row["operational_visible_mask_hex"]), samples
            )
            for sample_index in range(samples):
                expanded = {
                    "alpha_rad_f64be": alpha[sample_index],
                    "direction_id": row["direction_id"],
                    "frozen_visible": frozen_bits[sample_index],
                    "match": (
                        frozen_bits[sample_index] == operational_bits[sample_index]
                    ),
                    "operational_visible": operational_bits[sample_index],
                    "sample_index": sample_index,
                    "sample_turn": sample_turns[sample_index],
                }
                if emitted:
                    yield b","
                yield canonical_json(expanded)
                emitted += 1
        yield b"]"

    return streamed_domain_digest("radiosim.mmode-horizon-membership.v1", chunks)


def _mask_bits(mask_hex: str, count: int) -> list[bool]:
    """Decode one visibility mask back to sample-ordered bits."""
    width = (count + 7) // 8
    if len(mask_hex) != width * 2:
        raise ValueError("visibility mask is not zero-padded to whole bytes")
    value = int(mask_hex, 16) if mask_hex else 0
    value >>= width * 8 - count
    return [bool((value >> (count - 1 - index)) & 1) for index in range(count)]


def _classify_operational_direct_piece(
    *,
    scan: Any,
    witness_owner: _operational_directions,
    direction_index: int,
    lower: Fraction,
    upper: Fraction,
) -> str:
    """Classify an open piece using a successful scan and a separate witness.

    The private caller supplies the actual same-run scan, not a caller-authored
    root list. Its complete census certifies no unaccounted root in the open
    piece; the interior witness supplies its sign, not the root-free proof.
    Independent certificate admission still authenticates the terminal cover.
    No method on the live scan evaluator is invoked here.
    """
    from radiosim.core.mmode.frame import OperationalHorizonScan
    from radiosim.core.mmode.time import installed_iers, installed_iers_context

    if not isinstance(scan, OperationalHorizonScan):
        raise ValueError("direct classification requires the successful scan")
    live = scan.evaluator
    owner_attributes = vars(witness_owner)
    if (
        type(witness_owner) is not _operational_directions
        or witness_owner is live
        or owner_attributes["_frame"] is not live._frame
        or type(direction_index) is not int
        or not 0 <= direction_index < len(scan.roots)
        or type(lower) is not Fraction
        or type(upper) is not Fraction
        or not live._grid.horizon_domain[0]
        <= lower
        < upper
        <= live._grid.horizon_domain[1]
        or scan.iers_table_sha256 != live._frame.iers_table_sha256
        or installed_iers().table_sha256 != scan.iers_table_sha256
        or not np.array_equal(live._coords.ra.rad, owner_attributes["_coords"].ra.rad)
        or not np.array_equal(live._coords.dec.rad, owner_attributes["_coords"].dec.rad)
        or not all(
            float(left.to_value("m")) == float(right.to_value("m"))
            for left, right in zip(
                live._site.geocentric, owner_attributes["_site"].geocentric, strict=True
            )
        )
        or len(scan.summary_rows) != len(scan.roots)
    ):
        raise ValueError("direct classification operational owner mismatch")
    # Authenticate all bounded projections before any classification return.
    from radiosim.core.mmode.frame import (
        SCAN_PROBE_OFFSET_TURN,
        SCAN_ROOT_RESIDUAL,
        SCAN_ROW_FIELDS,
    )

    if any(
        set(entry)
        != {
            "direction_id",
            "terminal_cell_count",
            "boundary_evaluation_count",
            "crossing_count",
            "min_ceiling_margin_f64be",
        }
        or any(
            type(entry[name]) is not int or entry[name] < 0
            for name in (
                "terminal_cell_count",
                "boundary_evaluation_count",
                "crossing_count",
            )
        )
        or not math.isfinite(decode_f64be(entry["min_ceiling_margin_f64be"]))
        or decode_f64be(entry["min_ceiling_margin_f64be"]) < 0.0
        for entry in scan.summary_rows
    ):
        raise ValueError("direct classification invalid summary projection")
    identifiers = [entry["direction_id"] for entry in scan.summary_rows]
    known = set(identifiers)
    if (
        len(known) != len(identifiers)
        or any(entry["direction_id"] not in known for entry in scan.crossing_rows)
        or type(scan.guard_count) is not int
        or scan.guard_count
        != sum(
            entry["classification"] == "guard_interval" for entry in scan.crossing_rows
        )
        or sum(entry["terminal_cell_count"] for entry in scan.summary_rows)
        != scan.isolation_interval_count
        or sum(entry["boundary_evaluation_count"] for entry in scan.summary_rows)
        != scan.evaluation_count
    ):
        raise ValueError("direct classification inconsistent scan counts/identifiers")
    direction_id = identifiers[direction_index]
    rows = [row for row in scan.crossing_rows if row["direction_id"] == direction_id]
    summary = scan.summary_rows[direction_index]
    roots = scan.roots[direction_index]
    horizon_lo, horizon_hi = live._grid.horizon_domain
    if any(
        type(summary[name]) is not int or summary[name] < 0
        for name in (
            "crossing_count",
            "terminal_cell_count",
            "boundary_evaluation_count",
        )
    ) or summary["crossing_count"] != sum(
        row["classification"] != "guard_interval" for row in rows
    ):
        raise ValueError("direct classification scan projection is incomplete")
    previous_hi, previous_index = horizon_lo, -1
    events: list[dict[str, Any]] = []
    guards: list[dict[str, Any]] = []
    for row in rows:
        if set(row) != set(SCAN_ROW_FIELDS):
            raise ValueError("direct classification invalid projection schema")
        lo, hi = Fraction(row["turn_lo"]), Fraction(row["turn_hi"])
        kind = row["classification"]
        if (
            row["turn_lo"] != canonical_rational(lo)
            or row["turn_hi"] != canonical_rational(hi)
            or not horizon_lo <= lo <= hi <= horizon_hi
            or lo < previous_hi
            or type(row["cell_index"]) is not int
            or not previous_index < row["cell_index"] < summary["terminal_cell_count"]
            or kind
            not in {"scan_crossing", "excluded_upper_endpoint", "guard_interval"}
            or row["ceiling_margin_f64be"] != f64be(0.0)
        ):
            raise ValueError("direct classification invalid projection domain/order")
        previous_hi, previous_index = hi, row["cell_index"]
        left, right = decode_f64be(row["f_lo_f64be"]), decode_f64be(row["f_hi_f64be"])
        if not math.isfinite(left) or not math.isfinite(right):
            raise ValueError("direct classification nonfinite endpoints")
        item = {"row": row, "lo": lo, "hi": hi, "left": left, "right": right}
        if kind == "guard_interval":
            if (
                not lo < hi
                or hi - lo > SCAN_PROBE_OFFSET_TURN
                or any(
                    row[name] is not None
                    for name in (
                        "root_turn_lo",
                        "root_turn_hi",
                        "root_orientation",
                        "root_residual_f64be",
                    )
                )
                or type(row["left_sign"]) is not int
                or type(row["right_sign"]) is not int
                or row["left_sign"] != (int(left > 0) - int(left < 0))
                or row["right_sign"] != (int(right > 0) - int(right < 0))
            ):
                raise ValueError("direct classification invalid guard projection")
            guards.append(item)
        else:
            orientation = row["root_orientation"]
            residual = decode_f64be(row["root_residual_f64be"])
            signs = (-1, 1) if orientation == "rising" else (1, -1)
            if (
                orientation not in {"rising", "setting"}
                or row["root_turn_lo"] != row["turn_lo"]
                or row["root_turn_hi"] != row["turn_hi"]
                or (row["left_sign"], row["right_sign"]) != signs
                or type(row["left_sign"]) is not int
                or type(row["right_sign"]) is not int
                or not math.isfinite(residual)
                or not 0 <= residual <= SCAN_ROOT_RESIDUAL
                or (left != 0 and (1 if left > 0 else -1) != signs[0])
                or (right != 0 and (1 if right > 0 else -1) != signs[1])
                or (kind == "excluded_upper_endpoint") != (hi == horizon_hi)
            ):
                raise ValueError(
                    "direct classification invalid crossing/excluded projection"
                )
            events.append(item)
    if len({(event["lo"], event["hi"]) for event in events}) != len(events):
        raise ValueError("direct classification duplicate crossing projection")
    if any(
        left["row"]["right_sign"] != right["row"]["left_sign"]
        for left, right in zip(events, events[1:], strict=False)
    ):
        raise ValueError("direct classification contradictory adjacent crossings")
    crossings = [
        event for event in events if event["row"]["classification"] == "scan_crossing"
    ]
    if len(crossings) != len(roots):
        raise ValueError("direct classification scan projection is incomplete")
    used_guards: set[int] = set()
    excluded_spans: list[tuple[Fraction, Fraction]] = []
    root_position = 0
    for event in events:
        row, lo, hi = event["row"], event["lo"], event["hi"]
        flanks: list[Fraction] = []
        for side in ("left", "right"):
            matches = [
                (index, guard)
                for index, guard in enumerate(guards)
                if (guard["hi"] == lo if side == "left" else guard["lo"] == hi)
            ]
            if len(matches) > 1:
                raise ValueError("direct classification duplicate guard flank")
            if matches:
                index, guard = matches[0]
                if index in used_guards:
                    raise ValueError("direct classification multiply owned guard")
                used_guards.add(index)
                if (
                    guard["row"]["f_hi_f64be"] != row["f_lo_f64be"]
                    if side == "left"
                    else guard["row"]["f_lo_f64be"] != row["f_hi_f64be"]
                ):
                    raise ValueError("direct classification guard endpoint mismatch")
                outer_value = guard["left"] if side == "left" else guard["right"]
                expected_sign = (
                    row["left_sign"] if side == "left" else row["right_sign"]
                )
                if outer_value != 0 and (1 if outer_value > 0 else -1) != expected_sign:
                    raise ValueError("direct classification guard orientation mismatch")
                flanks.append(guard["lo"] if side == "left" else guard["hi"])
            else:
                flanks.append(lo if side == "left" else hi)
        if row["classification"] == "scan_crossing":
            root = roots[root_position]
            root_position += 1
            if (
                type(root.turn_lo) is not Fraction
                or type(root.turn_hi) is not Fraction
                or (
                    root.guard_turn_lo is not None
                    and type(root.guard_turn_lo) is not Fraction
                )
                or (
                    root.guard_turn_hi is not None
                    and type(root.guard_turn_hi) is not Fraction
                )
                or (root.turn_lo, root.turn_hi, root.orientation, f64be(root.residual))
                != (lo, hi, row["root_orientation"], row["root_residual_f64be"])
                or root.ambiguous_span != tuple(flanks)
                or (
                    root.guard_turn_lo is not None
                    and not root.guard_turn_lo < root.turn_lo
                )
                or (
                    root.guard_turn_hi is not None
                    and not root.turn_hi < root.guard_turn_hi
                )
            ):
                raise ValueError("direct classification root/guard/residual mismatch")
        else:
            excluded_spans.append((flanks[0], flanks[1]))
    if len(used_guards) != len(guards):
        raise ValueError("direct classification orphan guard interval")
    for root in roots:
        span_lo, span_hi = root.ambiguous_span
        if lower < root.turn_lo < upper or lower < root.turn_hi < upper:
            raise ValueError("direct classification piece omits a root bound")
        if (
            span_lo < upper
            and lower < span_hi
            and not span_lo <= lower < upper <= span_hi
        ):
            raise ValueError("direct classification piece omits a guard bound")
    if any(lo < upper and lower < hi for lo, hi in excluded_spans):
        raise ValueError(
            "direct classification positive excluded ambiguity is unpartitioned"
        )
    if _inside_enclosure(roots, lower, upper):
        return "root_enclosure"
    # Only adjacent crossings constrain a gap; remote crossings alternate.
    left_events = [event for event in events if event["hi"] <= lower]
    right_events = [event for event in events if event["lo"] >= upper]
    constraints: set[int] = set()
    if left_events:
        constraints.add(left_events[-1]["row"]["right_sign"])
    if right_events:
        constraints.add(right_events[0]["row"]["left_sign"])
    if len(constraints) > 1:
        raise ValueError("direct classification contradictory adjacent crossings")
    with installed_iers_context():
        triad = np.asarray(
            witness_owner.at_pairs([direction_index], [(lower + upper) / 2])
        )
    if triad.shape != (1, 3) or not bool(np.all(np.isfinite(triad))):
        raise ValueError("direct classification invalid operational witness")
    value = float(triad[0, 2])
    if value == 0.0:
        raise ValueError("direct classification zero witness in root-free open piece")
    if constraints and (1 if value > 0.0 else -1) not in constraints:
        raise ValueError(
            "direct classification witness contradicts crossing orientation"
        )
    return "smooth_above" if value > 0.0 else "smooth_below"


# ---------------------------------------------------------------------------
# The fluctuation of a turbulent screen, along each source's own track
# ---------------------------------------------------------------------------

#: Half the phase the screen's fastest Fourier mode may turn through in one
#: panel of the 64-node rule; a panel of the 128-node rule takes twice as much.
#: Gauss-Legendre with 64 nodes integrates ``exp(i theta x)`` on ``[-1, 1]`` to
#: rounding up to ``theta = 80`` and with 128 nodes up to 160, so 48 and 96
#: leave a factor 1.67 for the harmonics of a phase that is not small.  The
#: certificate compares the two rules and refuses a run in which they differ by
#: more than its Gauss limit.
SCREEN_PANEL_HALF_PHASE_RAD: Final[float] = 48.0

#: The spacing of the astrometric supports of the dense operational directions.
SCREEN_ASTROMETRY_SECONDS: Final[float] = 10.0

#: Kernel values (nodes times ``B * F * 4``) evaluated per chunk of a dense piece.
_SCREEN_CHUNK_VALUES: Final[int] = 1 << 18

#: The canonical statement of the dense rule, part of the certificate row.
SCREEN_QUADRATURE_ID: Final = "radiosim.mmode-screen-along-track-gauss.v1"


def _turbulent_screen_term(context: KernelContext) -> Any:
    """Return the context's ``Z`` with a turbulent column, or ``None``."""
    from radiosim.core.jones.ionosphere import IonosphereJones
    from radiosim.core.jones.ionosphere_screens import ResolvedTurbulentTecModel

    for term in context.sky_terms:
        if (
            type(term) is IonosphereJones
            and type(term.tec_model) is ResolvedTurbulentTecModel
        ):
            return term
    return None


def background_screen_context(context: KernelContext) -> KernelContext:
    """Return the context with a turbulent column replaced by its background.

    The ``Z`` of the returned context carries the configured uniform vertical
    column, and everything else of the term: the slant factor and the Faraday
    rotation, configured or derived from that column.  A ``Q`` that lists ``Z``
    in ``bandwidth_delay_terms`` reads its group delay from the same background,
    so the background kernel describes one column, chain and envelope alike: the
    chain's ``Z`` is the solver's own copy (:func:`_without_elevation_floor`),
    not the object ``Q`` holds, so ``Q`` is rewritten on its own.  A context
    without a turbulent screen is returned unchanged.
    """
    import copy
    import dataclasses

    from radiosim.core.jones.baseline_errors import SmearingFactorJones
    from radiosim.core.jones.ionosphere import ResolvedTecModel
    from radiosim.core.jones.ionosphere_screens import ResolvedTurbulentTecModel

    def column(term: Any) -> Any:
        background: Any = copy.copy(term)
        background._tec_model = ResolvedTecModel(
            vertical_tec_tecu=term.tec_model.vertical_tec_tecu
        )
        return background

    turbulent = _turbulent_screen_term(context)
    if turbulent is None:
        return context
    background = column(turbulent)
    baseline_terms: list[Any] = []
    for term in context.baseline_terms:
        delays = (
            term.non_geometric_delays if isinstance(term, SmearingFactorJones) else None
        )
        if (
            delays is None
            or delays.ionosphere is None
            or type(delays.ionosphere.tec_model) is not ResolvedTurbulentTecModel
        ):
            baseline_terms.append(term)
            continue
        smoothed: Any = copy.copy(term)
        smoothed._non_geometric_delays = dataclasses.replace(
            delays, ionosphere=column(delays.ionosphere)
        )
        baseline_terms.append(smoothed)
    return replace(
        context,
        sky_terms=tuple(
            background if term is turbulent else term for term in context.sky_terms
        ),
        baseline_terms=tuple(baseline_terms),
    )


@dataclass(frozen=True, slots=True)
class ScreenQuadrature:
    r"""How finely a turbulent screen must be sampled along a source's track.

    A turbulent column has structure down to 1 m on the shell, about 1e-6 rad
    seen from the ground.  No transfer grid samples that, and no ``lmax`` expands
    it, so the kernel ``K`` of such a run is split exactly,

    .. math:: K = K_0 + (K - K_0),

    with ``K_0`` the kernel of the screen's uniform background column
    (:func:`background_screen_context`).  ``K_0`` takes the harmonic path.  The
    sky is a sum of deltas, and a visibility reads ``K - K_0`` only along each
    source's own track, where it is an ordinary function of one variable whose
    highest wavenumber is known: the exposure average is integrated there, with no
    harmonic and no angular grid.  The screen is fixed to the ground and the
    source moves through it, so its phase cannot enter the sky coefficients
    instead: it is a different number at every instant.

    ``half_phase_per_turn(lowest_sine, polar_sine)`` bounds half the phase of the
    fastest mode per turn of the Earth.  A pierce point lies at the arc
    ``R_E gamma(z)`` from the vertical (times the shell's scale).  Both the radial
    rate ``gamma'(z) = 1 - k cos z / sqrt(1 - k^2 sin^2 z)``,
    ``k = R_E / (R_E + h)``, and the tangential one ``gamma / sin z``, at most
    ``gamma'(z) z / sin z``, are largest at the largest zenith angle, and the
    direction moves by ``2 pi cos(dec)`` per turn.
    """

    wavenumber_rad_per_m: float
    arc_radius_m: float
    shell_ratio: float

    def half_phase_per_turn(self, lowest_sine: float, polar_sine: float) -> float:
        """Return the bound for a track's lowest elevation sine and ``cos(dec)``."""
        cosine = min(1.0, max(0.0, float(lowest_sine)))
        zenith = math.acos(cosine)
        sine = math.sin(zenith)
        rate = 1.0 - self.shell_ratio * cosine / math.sqrt(
            1.0 - (self.shell_ratio * sine) ** 2
        )
        if sine > 0.0:
            rate *= zenith / sine
        # An antenna away from the array reference sees the track at a slightly
        # different zenith angle; two per cent covers a 100 km array.
        speed = 1.02 * self.arc_radius_m * rate * TAU * float(polar_sine)
        return 0.5 * self.wavenumber_rad_per_m * speed

    @classmethod
    def of(cls, context: KernelContext) -> ScreenQuadrature | None:
        """Return the rule of the context's turbulent screen, if it has one."""
        from radiosim.core.jones.ionosphere import EARTH_RADIUS_M

        term = _turbulent_screen_term(context)
        if term is None:
            return None
        shell_radius = float(EARTH_RADIUS_M) + float(term.shell_height_m)
        return cls(
            wavenumber_rad_per_m=float(term.tec_model.screen.wavenumber_range[1]),
            arc_radius_m=(
                shell_radius
                if term.tec_model.screen_plane == "shell"
                else float(EARTH_RADIUS_M)
            ),
            shell_ratio=float(EARTH_RADIUS_M) / shell_radius,
        )


def _piece_lowest_sine(
    frame: FrozenFrame, cirs: np.ndarray, lower: Fraction, upper: Fraction
) -> float:
    """Return a lower bound of a track's elevation sine over one piece.

    ``sin(el) = A + B cos(alpha - alpha_0)`` (:func:`_sky_elevation_range`).  Its
    minimum over a piece of width ``w`` is at an end, or at the lower culmination,
    which is then within ``w / 2`` of an end and so at most ``B (1 - cos(w / 2))``
    below it.  :data:`ELEVATION_FLOOR_MARGIN` covers the operational track.
    """
    lowest, highest = _sky_elevation_range(frame, cirs)
    swing = 0.5 * (float(highest[0]) - float(lowest[0]))
    ends = _frozen_track(frame, cirs, np.array([float(lower), float(upper)]))[:, 2]
    width = float(upper - lower) * TAU
    dip = swing * (1.0 - math.cos(0.5 * width))
    bound = max(float(lowest[0]), float(np.min(ends)) - dip)
    return bound - ELEVATION_FLOOR_MARGIN


def _composite_gauss(
    lower: Fraction, upper: Fraction, panels: int, order: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return nodes in turns and weights summing to ``upper - lower``."""
    nodes, weights = _gauss_legendre(order)
    width = float(upper - lower) / panels
    starts = float(lower) + width * np.arange(panels, dtype=np.float64)
    turns = starts[:, None] + width * 0.5 * (nodes + 1.0)
    return turns.reshape(-1), np.tile(weights * 0.5 * width, panels)


def _frozen_track(frame: FrozenFrame, cirs: np.ndarray, turns: np.ndarray) -> Any:
    """Return :func:`frozen_enu_at_phase` of one direction at many turns."""
    phases = np.asarray(turns, dtype=np.float64) * TAU
    cosine, sine = np.cos(phases), np.sin(phases)
    x, y, z = (float(value) for value in np.asarray(cirs).reshape(3))
    rotated = np.stack(
        (cosine * x + sine * y, cosine * y - sine * x, np.full(phases.shape, z)),
        axis=-1,
    )
    itrs = rotated @ np.asarray(frame.cirs_to_itrs_anchor, dtype=np.float64).T
    return frame.apparent_enu(_enu_components(frame, itrs))


@dataclass(frozen=True, slots=True)
class _DensePiece:
    """One model's exposure piece of a turbulent run under one composite rule."""

    contribution: np.ndarray
    fluctuation: np.ndarray | None
    node_count: int
    panel_count: int
    turns_sha256: str
    weights_sha256: str
    integrand_sha256: str


def _dense_piece(
    *,
    context: KernelContext,
    background: KernelContext | None,
    enu: np.ndarray,
    turns: np.ndarray,
    applied: np.ndarray,
    panels: int,
    payloads: Mapping[str, np.ndarray],
    components: Sequence[str],
    term_time_mjd: float | None,
    workers: int,
) -> _DensePiece:
    """Integrate one piece over its composite nodes, in fixed chunks.

    ``background`` asks for the integral of ``K - K_0`` beside that of ``K``.
    The chunks are fixed by the array shape and summed in order, so the result
    does not depend on ``workers``.
    """
    from concurrent.futures import ThreadPoolExecutor

    cells = context.n_baselines * context.n_frequencies * 4
    size = max(256, _SCREEN_CHUNK_VALUES // cells)
    bounds = [
        (start, min(turns.size, start + size)) for start in range(0, turns.size, size)
    ]

    def integrand_of(used: KernelContext, rows: np.ndarray) -> np.ndarray:
        kernels = section6_kernel(
            used, rows, stokes_fields=components, term_time_mjd=term_time_mjd
        )
        total = kernels["I"] * payloads["I"][None, None, :, None]
        for name in components[1:]:
            total = total + kernels[name] * payloads[name][None, None, :, None]
        return total

    def evaluate(bound: tuple[int, int]) -> tuple[np.ndarray, Any, bytes]:
        start, stop = bound
        rows, weights = enu[start:stop], applied[start:stop]
        _require_above_floor(context, rows)
        _require_unit_windows(context, rows)
        values = integrand_of(context, rows)
        difference = None
        if background is not None:
            difference = np.einsum(
                "n,nbfc->bfc", weights, values - integrand_of(background, rows)
            )
        return (
            np.einsum("n,nbfc->bfc", weights, values),
            difference,
            hashlib.sha256(values.astype(">c16").tobytes()).digest(),
        )

    if workers > 1 and len(bounds) > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            parts = list(pool.map(evaluate, bounds))
    else:
        parts = [evaluate(bound) for bound in bounds]
    return _DensePiece(
        contribution=np.sum(np.stack([part[0] for part in parts]), axis=0),
        fluctuation=(
            None
            if background is None
            else np.sum(np.stack([part[1] for part in parts]), axis=0)
        ),
        node_count=int(turns.size),
        panel_count=panels,
        turns_sha256=hashlib.sha256(turns.astype(">f8").tobytes()).hexdigest(),
        weights_sha256=hashlib.sha256(applied.astype(">f8").tobytes()).hexdigest(),
        integrand_sha256=hashlib.sha256(b"".join(p[2] for p in parts)).hexdigest(),
    )


def _direct_cubes(
    *,
    grid: CanonicalEraGrid,
    frame: FrozenFrame,
    context: KernelContext,
    directions: Sequence[LedgerDirection],
    frozen: Sequence[FrozenHorizonTrajectory],
    operational_roots: Sequence[tuple[HorizonRootEnclosure, ...]],
    operational_scan: Any,
    beam_peak_ceiling: float,
    input_identity_sha256: str,
    enclosure_manifest_sha256: str,
    workers: int = 1,
) -> dict[str, Any]:
    """Evaluate the four horizon-split direct cubes, both error cubes, and the
    ``direct_split_rows`` ledger they are reduced from.

    One row is emitted for every direction, sample, frequency, baseline,
    correlation and piece of the single shared exact-turn partition.  Each row
    carries the four model/order-qualified contribution-manifest digests and
    the two model-qualified error-preimage digests; the manifests themselves are
    built, hashed and discarded, so the node arrays they authenticate are never
    retained.

    The integrand is the complete sum ``sum_X K^X s_X`` over the four
    Shaw fields of the resolved payload.  A component whose resolved payload is
    exactly zero at every frequency contributes exactly zero and is skipped, so
    a Stokes-``I`` sky evaluates precisely the arithmetic it did before the
    polarized fields existed.

    With a turbulent ``Z`` every smooth piece takes the composite rules of
    :class:`ScreenQuadrature` instead of one 64- and one 128-node rule, and the
    frozen 64-node rule also integrates what the fluctuation adds to the
    background column: the ``fluctuation`` cube.
    """
    from radiosim.core.mmode.frame import OperationalHorizonScan
    from radiosim.core.mmode.time import installed_iers, installed_iers_context
    from radiosim.core.polarization import stokes_to_shaw_fields

    if not isinstance(operational_scan, OperationalHorizonScan):
        raise ValueError("direct cubes require the successful operational scan")
    live = operational_scan.evaluator
    if (
        live._frame is not frame
        or live._grid is not grid
        or context.frame is not frame
        or operational_roots is not operational_scan.roots
        or len(directions) != len(operational_roots)
        or len(directions) != len(frozen)
        or [row.direction_id for row in directions]
        != [row["direction_id"] for row in operational_scan.summary_rows]
        or operational_scan.iers_table_sha256 != frame.iers_table_sha256
        or installed_iers().table_sha256 != frame.iers_table_sha256
    ):
        raise ValueError("direct cubes operational scan ownership mismatch")
    witness_owner: Any = _operational_directions(frame, directions)
    if (
        not np.array_equal(live._coords.ra.rad, witness_owner._coords.ra.rad)
        or not np.array_equal(live._coords.dec.rad, witness_owner._coords.dec.rad)
        or not all(
            float(left.to_value("m")) == float(right.to_value("m"))
            for left, right in zip(
                live._site.geocentric, witness_owner._site.geocentric, strict=True
            )
        )
    ):
        raise ValueError("direct cubes operational direction/site ownership mismatch")
    scan_state = (live.evaluations, tuple(live.per_direction))
    exposure_centres_mjd = _sample_centres_mjd(grid) if context.sky_terms else None
    folds = bool(context.sky_terms) or any(context.displaced_beams)
    screen = ScreenQuadrature.of(context)
    background = None if screen is None else background_screen_context(context)

    samples = grid.sidereal_samples
    shape = (samples, context.n_baselines, context.n_frequencies, 4)
    cubes = {
        name: np.zeros(shape, dtype=np.complex128)
        for name in ("F64", "F128", "O64", "O128")
    }
    fluctuation = None if screen is None else np.zeros(shape, dtype=np.complex128)
    errors = {name: np.zeros(shape, dtype=np.float64) for name in ("EF", "EO")}
    nodes64, weights64 = _gauss_legendre(64)
    nodes128, weights128 = _gauss_legendre(128)
    orders = ((64, nodes64, weights64), (128, nodes128, weights128))

    ordered: list[tuple[tuple[int, int, int, int, int, int], dict[str, Any]]] = []
    node_totals = {"F64": 0, "F128": 0, "O64": 0, "O128": 0}
    exposures: set[tuple[str, int]] = set()
    zero = f64be(0.0)
    empty_rectangle = [zero, zero, zero, zero]

    direct_ordinal = -1
    for index, row in enumerate(directions):
        if not row.is_direct_contributor:
            continue
        direct_ordinal += 1
        stokes = np.asarray(row.resolved_stokes_iau, dtype=np.float64)
        # The bridge, through the one shared code object: the kernel
        # cells are ``M (D P^X D) M^H``, so they respond to the *Shaw* fields.
        # Contracting them with an unbridged RadioSim ``U`` would sign-flip
        # exactly one of the four contributions and make this oracle a different
        # sky from the harmonic side.
        shaw = np.stack(
            stokes_to_shaw_fields(
                stokes[:, 0], stokes[:, 1], stokes[:, 2], stokes[:, 3]
            ),
            axis=0,
        )
        payloads = {
            name: shaw[position] * row.integration_weight
            for position, name in enumerate(STOKES_COMPONENT_ORDER)
        }
        payload = payloads["I"]
        components = (
            "I",
            *(
                name
                for name in STOKES_COMPONENT_ORDER[1:]
                if bool(np.any(payloads[name] != 0.0))
            ),
        )
        total = np.sum(
            np.abs(np.stack([payloads[name] for name in STOKES_COMPONENT_ORDER])),
            axis=0,
        )
        magnitude = float(np.max(total)) if total.size else 0.0
        ceiling = _direct_integrand_ceiling(
            context,
            payload_magnitude=magnitude,
            beam_peak_ceiling=beam_peak_ceiling,
        )
        active = tuple(bool(value != 0.0) for value in total)
        for sample_index in range(samples):
            exposures.add((row.direction_id, sample_index))
            lower, upper = grid.exposure_turns(sample_index)
            width = upper - lower
            cuts = _piece_cuts(
                lower, upper, frozen[index].roots, operational_roots[index]
            )
            piece_index = 0
            for piece in range(len(cuts) - 1):
                piece_lo, piece_hi = cuts[piece], cuts[piece + 1]
                if piece_hi <= piece_lo:
                    continue
                frozen_class = _classify_piece(frozen[index], piece_lo, piece_hi)
                operational_class = _classify_operational_direct_piece(
                    scan=operational_scan,
                    witness_owner=witness_owner,
                    direction_index=index,
                    lower=piece_lo,
                    upper=piece_hi,
                )
                if not math.isfinite(ceiling) or ceiling < 0.0:
                    raise ValueError(
                        "direct error ceiling must be finite and nonnegative"
                    )
                radius = _round_up_fraction(
                    Fraction(ceiling) * ((piece_hi - piece_lo) / width)
                )
                if not math.isfinite(radius):
                    raise ValueError("direct piece radius is not finite")
                half = (piece_hi - piece_lo) / 2
                middle = (piece_hi + piece_lo) / 2

                integrands: dict[str, dict[int, np.ndarray]] = {
                    "frozen": {},
                    "operational": {},
                }
                applied: dict[int, np.ndarray] = {}
                turn_arrays: dict[int, np.ndarray] = {}
                dense: dict[tuple[str, int], _DensePiece] = {}
                for model, classification in (
                    ("frozen", frozen_class),
                    ("operational", operational_class),
                ):
                    if classification != "smooth_above":
                        continue
                    if screen is not None:
                        half_phase_rate = screen.half_phase_per_turn(
                            _piece_lowest_sine(
                                frame, row.cirs_direction, piece_lo, piece_hi
                            ),
                            math.hypot(
                                *(float(value) for value in row.cirs_direction[:2])
                            ),
                        )
                        term_time = (
                            None
                            if model == "frozen" or exposure_centres_mjd is None
                            else float(exposure_centres_mjd[sample_index])
                        )
                        for order in (64, 128):
                            panels = max(
                                1,
                                math.ceil(
                                    half_phase_rate
                                    * float(piece_hi - piece_lo)
                                    / (SCREEN_PANEL_HALF_PHASE_RAD * (order // 64))
                                ),
                            )
                            turns, rule = _composite_gauss(
                                piece_lo, piece_hi, panels, order
                            )
                            if model == "frozen":
                                enu = _frozen_track(frame, row.cirs_direction, turns)
                            else:
                                with installed_iers_context():
                                    enu = witness_owner.along_track(index, turns)
                            piece_result = _dense_piece(
                                context=context,
                                background=(
                                    background
                                    if model == "frozen" and order == 64
                                    else None
                                ),
                                enu=enu,
                                turns=turns,
                                applied=rule / float(width),
                                panels=panels,
                                payloads=payloads,
                                components=components,
                                term_time_mjd=term_time,
                                workers=workers,
                            )
                            dense[(model, order)] = piece_result
                            cubes[("F" if model == "frozen" else "O") + str(order)][
                                sample_index
                            ] += piece_result.contribution
                            if (
                                fluctuation is not None
                                and piece_result.fluctuation is not None
                            ):
                                fluctuation[sample_index] += piece_result.fluctuation
                        continue
                    for order, nodes, weights in orders:
                        turns = np.asarray(
                            [float(middle) + float(half) * node for node in nodes],
                            dtype=np.float64,
                        )
                        if model == "frozen":
                            enu = np.stack(
                                [
                                    frozen_enu_at_phase(
                                        frame, row.cirs_direction[None, :], turn * TAU
                                    )[0]
                                    for turn in turns
                                ]
                            )
                        else:
                            with installed_iers_context():
                                enu = witness_owner.at_pairs(
                                    [index] * len(turns),
                                    [Fraction(float(turn)) for turn in turns],
                                )
                        if folds:
                            _require_above_floor(context, enu)
                        _require_unit_windows(context, enu)
                        kernels = section6_kernel(
                            context,
                            enu,
                            stokes_fields=components,
                            term_time_mjd=(
                                None
                                if model == "frozen" or exposure_centres_mjd is None
                                else float(exposure_centres_mjd[sample_index])
                            ),
                        )
                        integrand = kernels["I"] * payload[None, None, :, None]
                        for name in components[1:]:
                            integrand = integrand + (
                                kernels[name] * payloads[name][None, None, :, None]
                            )
                        integrands[model][order] = integrand
                        applied[order] = weights * float(half) / float(width)
                        turn_arrays[order] = turns

                for model, classification, error_cube in (
                    ("frozen", frozen_class, "EF"),
                    ("operational", operational_class, "EO"),
                ):
                    if classification == "root_enclosure":
                        for frequency in range(context.n_frequencies):
                            if active[frequency]:
                                for baseline in range(context.n_baselines):
                                    for correlation in range(4):
                                        cell = (
                                            sample_index,
                                            baseline,
                                            frequency,
                                            correlation,
                                        )
                                        previous = float(errors[error_cube][cell])
                                        updated = _round_up_fraction(
                                            Fraction(previous) + Fraction(radius)
                                        )
                                        if not math.isfinite(updated):
                                            raise ValueError(
                                                "direct error accumulation is not finite"
                                            )
                                        errors[error_cube][cell] = updated
                    elif classification == "smooth_above" and screen is None:
                        for order, _nodes, _weights in orders:
                            name = ("F" if model == "frozen" else "O") + str(order)
                            contribution = (
                                integrands[model][order]
                                * applied[order][:, None, None, None]
                            )
                            cubes[name][sample_index] += np.sum(contribution, axis=0)

                for frequency in range(context.n_frequencies):
                    for baseline in range(context.n_baselines):
                        for correlation in range(4):
                            key = (
                                direct_ordinal,
                                sample_index,
                                frequency,
                                baseline,
                                correlation,
                                piece_index,
                            )
                            ordered.append(
                                (
                                    key,
                                    _direct_split_row(
                                        grid=grid,
                                        input_identity_sha256=input_identity_sha256,
                                        enclosure_manifest_sha256=(
                                            enclosure_manifest_sha256
                                        ),
                                        direction_id=row.direction_id,
                                        sample_index=sample_index,
                                        frequency_index=frequency,
                                        baseline_index=baseline,
                                        correlation_index=correlation,
                                        piece_index=piece_index,
                                        turn_lo=piece_lo,
                                        turn_hi=piece_hi,
                                        payload_active=active[frequency],
                                        frozen_class=frozen_class,
                                        operational_class=operational_class,
                                        integrands=integrands,
                                        applied=applied,
                                        turn_arrays=turn_arrays,
                                        dense=dense,
                                        ceiling=ceiling,
                                        radius=radius,
                                        empty_rectangle=empty_rectangle,
                                        node_totals=node_totals,
                                    ),
                                )
                            )
                piece_index += 1
    if (live.evaluations, tuple(live.per_direction)) != scan_state:
        raise ValueError("direct evaluation changed the live operational scan state")
    ordered.sort(key=lambda entry: entry[0])
    split_rows = [entry[1] for entry in ordered]
    return {
        **cubes,
        **errors,
        "fluctuation": fluctuation,
        "split_rows": split_rows,
        "split_ledger_sha256": object_digest(
            "radiosim.mmode-direct-split-ledger.v1", split_rows
        ),
        "exposure_split_count": len(exposures),
        "node_totals": node_totals,
    }


def _sample_centres_mjd(grid: CanonicalEraGrid) -> np.ndarray:
    """Return the run's sample centres as UTC Modified Julian Dates."""
    time_type: Any = import_module("astropy.time").Time
    centres: Any = time_type(
        np.asarray(grid.utc_two_part[0], dtype=np.float64),
        np.asarray(grid.utc_two_part[1], dtype=np.float64),
        format="jd",
        scale="utc",
    )
    return np.asarray(centres.mjd, dtype=np.float64)


def _closure_entry_ceiling(context: KernelContext) -> float:
    """Return a bound on every entry of the closure errors ``M``; ``1`` without."""
    ceiling = 1.0
    for term in context.baseline_terms:
        if term.hadamard_target == "correlation":
            ceiling = max(ceiling, float(np.max(np.abs(term.matrices))))
    return ceiling


def _direct_integrand_ceiling(
    context: KernelContext, *, payload_magnitude: float, beam_peak_ceiling: float
) -> float:
    """Return the certified ceiling of one contributor's integrand.

    It covers the whole integrand: every ``P^X`` has operator norm ``1/2`` and
    ``beam_peak_ceiling`` bounds each antenna's whole ``||M E B T Z||`` (a
    resolved ``H C`` is unitary, as ``Z`` and the frame maps are, and ``T`` does
    not amplify), so ``sum_X |s_X|`` times it, the unit fringe, the largest entry
    of ``M`` and, when ``Q`` multiplies each native product by its own factor,
    :func:`_feed_smearing_ceiling` bound ``|sum_X K^X s_X|``.  A ``Q`` that is
    one real factor per baseline is at most one.  For a Stokes-``I`` payload the
    sum is exactly ``|I|`` and the bound is the scalar one.
    """
    return magnitude_ceiling(
        payload_magnitude=payload_magnitude,
        factor_ceilings=(
            0.5,
            beam_peak_ceiling**2,
            _closure_entry_ceiling(context),
            *((_feed_smearing_ceiling(context),) if context.native_feeds else ()),
        ),
    )


def _feed_smearing_ceiling(context: KernelContext) -> float:
    """Return a bound on what ``Q``'s per-product factor does to a kernel entry.

    Each native product is multiplied by ``F_ij = sum_k w_k sinc(...)``, so
    ``|F_ij| <= sum_k |w_k|`` (``w`` the path shares, ``|sinc| <= 1``), and an
    entry of ``F o A`` is at most that times ``||A||_2``.  A basis transform
    ``H`` applied afterwards mixes the four entries: an entry of
    ``H (F o A) H^H`` is at most ``||F o A||_F <= max|F| sqrt(2) ||A||_2`` for a
    unitary ``H`` and a ``2 x 2`` ``A``.  Rounded up.
    """
    from radiosim.core.jones.baseline_errors import SmearingFactorJones

    bound = 1.0
    for term in context.baseline_terms:
        if not (isinstance(term, SmearingFactorJones) and term.smears_feed_products):
            continue
        delays = term.non_geometric_delays
        for frequency in context.frequencies_hz:
            _paths, shares = delays.product_paths(
                context.baseline_numbers, float(frequency)
            )
            bound = max(bound, float(np.max(np.sum(np.abs(shares), axis=1))))
    if context.reporting_matrices:
        bound *= math.sqrt(2.0)
    return float(np.nextafter(bound * (1.0 + 2.0**-48), math.inf))


def _require_above_floor(context: KernelContext, enu: np.ndarray) -> None:
    """Refuse a source direction that the fold would move.

    The floor is put :data:`ELEVATION_FLOOR_MARGIN` below the lowest frozen
    source, so this fails only if the operational and frozen directions are
    further apart than that, where the cube would be evaluated on a kernel that
    is not the model's.
    """
    lowest = float(np.min(enu[:, 2]))
    if lowest < context.elevation_floor_sine:
        raise ValueError(
            "an m-mode source direction lies below the elevation floor of its "
            f"kernel: sin(el)={lowest!r}, floor={context.elevation_floor_sine!r}"
        )


def _require_unit_windows(context: KernelContext, enu: np.ndarray) -> None:
    """Refuse a source direction at which a singular-point window is not one.

    The windows end :data:`SINGULAR_WINDOW_MARGIN_RAD` short of the closest
    frozen source, so this too fails only if the operational and frozen
    directions are further apart than that.
    """
    _classes, windows = _singular_point_windows(context, enu)
    for window in windows:
        if window is not None and bool(np.any(window != 1.0)):
            raise ValueError(
                "an m-mode source direction lies inside the window of its "
                "kernel's singular receptor basis"
            )


#: Kernel rows evaluated per call of the horizon-free direct sum.
_HORIZON_FREE_DIRECT_CHUNK_ROWS: Final[int] = 16384


def horizon_free_direct_cube(
    *,
    grid: CanonicalEraGrid,
    frame: FrozenFrame,
    context: KernelContext,
    directions: Sequence[LedgerDirection],
    order: int,
) -> np.ndarray:
    """Return the exposure-averaged horizon-free direct cube, ``[N,B,F,4]``.

    Tier 1c's reference: the complete sum ``sum_X K^X s_X`` over every direct
    contributor of the ledger, with the kernel of the tier-1a ablation
    (:func:`section6_kernel` with ``horizon=False``), integrated over each
    exposure by ``order``-node Gauss-Legendre in the frozen frame.  The
    integrand has no horizon step, so the rule is spectrally accurate, and no
    harmonic truncation enters: the difference from the horizon-free harmonic
    cube is that cube's truncation error plus its transfer quadrature error.
    The Shaw bridge and the integration weight are applied as in the
    certificate's direct cubes.
    """
    from radiosim.core.polarization import stokes_to_shaw_fields

    nodes, weights = _gauss_legendre(int(order))
    samples = grid.sidereal_samples
    cube = np.zeros(
        (samples, context.n_baselines, context.n_frequencies, 4), dtype=np.complex128
    )
    rows = [row for row in directions if row.is_direct_contributor]
    if not rows:
        return cube
    cirs = np.stack([np.asarray(row.cirs_direction, dtype=np.float64) for row in rows])
    stokes = np.stack(
        [
            np.asarray(row.resolved_stokes_iau, dtype=np.float64)
            * row.integration_weight
            for row in rows
        ]
    )
    shaw = np.stack(
        stokes_to_shaw_fields(
            stokes[..., 0], stokes[..., 1], stokes[..., 2], stokes[..., 3]
        ),
        axis=-1,
    )
    components = (
        "I",
        *(
            name
            for position, name in enumerate(STOKES_COMPONENT_ORDER)
            if position and bool(np.any(shaw[..., position] != 0.0))
        ),
    )
    chunk = max(1, _HORIZON_FREE_DIRECT_CHUNK_ROWS // len(nodes))
    for sample_index in range(samples):
        lower, upper = grid.exposure_turns(sample_index)
        width = upper - lower
        half = width / 2
        middle = (upper + lower) / 2
        applied = weights * (float(half) / float(width))
        turns = [float(middle) + float(half) * float(node) for node in nodes]
        for start in range(0, len(rows), chunk):
            stop = min(len(rows), start + chunk)
            enu = np.concatenate(
                [
                    frozen_enu_at_phase(frame, cirs[start:stop], turn * TAU)
                    for turn in turns
                ]
            )
            kernels = section6_kernel(
                context, enu, horizon=False, stokes_fields=components
            )
            count = stop - start
            integrand = np.zeros(
                (len(turns), count, context.n_baselines, context.n_frequencies, 4),
                dtype=np.complex128,
            )
            for name in components:
                position = STOKES_COMPONENT_ORDER.index(name)
                integrand += (
                    kernels[name].reshape(len(turns), count, *kernels[name].shape[1:])
                    * shaw[start:stop, :, position][None, :, None, :, None]
                )
            cube[sample_index] += np.einsum("n,ndbfc->bfc", applied, integrand)
    return cube


def _inside_enclosure(
    roots: Sequence[HorizonRootEnclosure], lower: Fraction, upper: Fraction
) -> bool:
    """Return whether a piece meets one crossing's enclosure-plus-guards union.

    Every piece inside that closed union is a
    ``root_enclosure``-class piece for the error-disk rule, so a guard is
    certified-bounded physically rather than assumed empty.
    """
    for root in roots:
        span_lo, span_hi = root.ambiguous_span
        if span_lo < upper and lower < span_hi:
            return True
    return False


def _direct_split_row(
    *,
    grid: CanonicalEraGrid,
    input_identity_sha256: str,
    enclosure_manifest_sha256: str,
    direction_id: str,
    sample_index: int,
    frequency_index: int,
    baseline_index: int,
    correlation_index: int,
    piece_index: int,
    turn_lo: Fraction,
    turn_hi: Fraction,
    payload_active: bool,
    frozen_class: str,
    operational_class: str,
    integrands: Mapping[str, Mapping[int, np.ndarray]],
    applied: Mapping[int, np.ndarray],
    turn_arrays: Mapping[int, np.ndarray],
    dense: Mapping[tuple[str, int], _DensePiece],
    ceiling: float,
    radius: float,
    empty_rectangle: Sequence[str],
    node_totals: dict[str, int],
) -> dict[str, Any]:
    """Build one ``direct_split_rows`` entry and its six digests.

    The four contribution manifests list every node of a 64- or 128-node rule.
    A composite rule of a turbulent run has some 1e5 nodes per exposure, and its
    ``v2`` manifest names them by digest: the turns, the weights, and the
    integrand of every cell of the piece, as the digest of its chunks' digests.
    """
    shared = {
        "input_identity_sha256": input_identity_sha256,
        "canonical_era_grid_sha256": grid.canonical_era_grid_sha256,
        "direction_id": direction_id,
        "sample_index": sample_index,
        "frequency_index": frequency_index,
        "baseline_index": baseline_index,
        "correlation_index": correlation_index,
        "piece_index": piece_index,
        "turn_lo": canonical_rational(turn_lo),
        "turn_hi": canonical_rational(turn_hi),
        "payload_active": payload_active,
    }
    row: dict[str, Any] = {
        "direction_id": direction_id,
        "sample_index": sample_index,
        "frequency_index": frequency_index,
        "baseline_index": baseline_index,
        "correlation_index": correlation_index,
        "piece_index": piece_index,
        "turn_lo": canonical_rational(turn_lo),
        "turn_hi": canonical_rational(turn_hi),
        "payload_active": payload_active,
        "frozen_piece_class": frozen_class,
        "operational_piece_class": operational_class,
    }
    for model, classification in (
        ("frozen", frozen_class),
        ("operational", operational_class),
    ):
        prefix = "frozen" if model == "frozen" else "operational"
        for order in (64, 128):
            evaluated = payload_active and classification == "smooth_above"
            composite = dense.get((model, order)) if evaluated else None
            if composite is not None:
                total = complex(
                    composite.contribution[
                        baseline_index, frequency_index, correlation_index
                    ]
                )
                manifest = {
                    "schema_version": "radiosim.mmode-direct-piece-cell.v2",
                    "model": model,
                    "gauss_order": order,
                    **shared,
                    "piece_class": classification,
                    "panel_count": composite.panel_count,
                    "node_count": composite.node_count,
                    "node_turns_sha256": composite.turns_sha256,
                    "weights_sha256": composite.weights_sha256,
                    "piece_integrand_sha256": composite.integrand_sha256,
                    "contribution_real_f64be": f64be(total.real),
                    "contribution_imag_f64be": f64be(total.imag),
                }
                row[f"{prefix}_gauss{order}_node_count"] = composite.node_count
                row[f"{prefix}_gauss{order}_contribution_sha256"] = object_digest(
                    "radiosim.mmode-direct-piece-cell.v2", manifest
                )
                node_totals[("F" if model == "frozen" else "O") + str(order)] += (
                    composite.node_count
                )
                continue
            if evaluated:
                turns = turn_arrays[order]
                weights = applied[order]
                values = integrands[model][order][
                    :, baseline_index, frequency_index, correlation_index
                ]
                total = complex(np.sum(values * weights))
                node_turns = [
                    canonical_rational(Fraction(float(turn))) for turn in turns
                ]
                node_radians = [f64be(float(turn) * TAU) for turn in turns]
                weight_values = [f64be(float(weight)) for weight in weights]
                integrand = [
                    f64be(part)
                    for value in values
                    for part in (float(value.real), float(value.imag))
                ]
                count = int(turns.size)
            else:
                total = 0j
                node_turns = []
                node_radians = []
                weight_values = []
                integrand = []
                count = 0
            manifest = {
                "schema_version": "radiosim.mmode-direct-piece-cell.v1",
                "model": model,
                "gauss_order": order,
                **shared,
                "piece_class": classification,
                "node_turns": node_turns,
                "node_radians_f64be": node_radians,
                "weights_f64be": weight_values,
                "integrand_reim_f64be": integrand,
                "contribution_real_f64be": f64be(total.real),
                "contribution_imag_f64be": f64be(total.imag),
            }
            row[f"{prefix}_gauss{order}_node_count"] = count
            row[f"{prefix}_gauss{order}_contribution_sha256"] = object_digest(
                "radiosim.mmode-direct-piece-cell.v1", manifest
            )
            node_totals[("F" if model == "frozen" else "O") + str(order)] += count
        ambiguous = payload_active and classification == "root_enclosure"
        error = radius if ambiguous else 0.0
        rectangle = (
            [f64be(-ceiling), f64be(ceiling), f64be(-ceiling), f64be(ceiling)]
            if ambiguous
            else list(empty_rectangle)
        )
        preimage = {
            "schema_version": "radiosim.mmode-direct-piece-error.v1",
            "model": model,
            **shared,
            "piece_class": classification,
            "direct_integrand_enclosure_sha256": enclosure_manifest_sha256,
            "integrand_rectangle_f64be": rectangle,
            "enclosure_error_f64be": f64be(error),
        }
        row[f"{prefix}_enclosure_error_f64be"] = f64be(error)
        row[f"{prefix}_enclosure_error_preimage_sha256"] = object_digest(
            "radiosim.mmode-direct-piece-error.v1", preimage
        )
    return row


def _piece_cuts(
    lower: Fraction,
    upper: Fraction,
    frozen_roots: Sequence[HorizonRootEnclosure],
    operational_roots: Sequence[HorizonRootEnclosure],
) -> tuple[Fraction, ...]:
    """Return the one common exact-turn partition of a single exposure.

    The partition cuts at every frozen root-enclosure bound and at every
    operational root-enclosure *or guard-interval* bound: an operational
    crossing's ambiguous region is the closed union of its enclosure and its
    flanking guards, so any structure the ceiling rule could not exclude beside
    a shallow crossing falls inside a piece the error disk covers rather than
    inside a smooth rule.
    """
    cuts = {lower, upper}
    for root in frozen_roots:
        for bound in (root.turn_lo, root.turn_hi):
            if lower < bound < upper:
                cuts.add(bound)
    for root in operational_roots:
        for bound in (root.turn_lo, root.turn_hi, *root.ambiguous_span):
            if lower < bound < upper:
                cuts.add(bound)
    return tuple(sorted(cuts))


# ---------------------------------------------------------------------------
# Forward path
# ---------------------------------------------------------------------------


def transfer_sample_rows(
    *,
    context: KernelContext,
    frame: FrozenFrame,
    catalog: Sequence[Mapping[str, Any]],
    production_table: Any,
    diagnostic_table: Any,
) -> list[dict[str, Any]]:
    """Return the ``transfer_sample_rows``, one per grid and cell.

    Each row's ``concatenation_sha256`` is the ``A`` identity over the
    direction-ledger-ordered concatenation of every catalogued direction's packed
    contribution vector to the horizon-free transfer for that cell.  The
    concatenation is built one grid at a time from the same per-node weighting
    the production transform accumulates, so a catalogued node cannot be omitted,
    reordered or substituted while preserving the digest, and no per-direction
    row array is retained.

    A scalar block table evaluates the ``I`` field only; the three remaining
    fixed-order fields contribute exact complex zero and are recorded as such
    rather than omitted, because the row set is the complete
    ``(1+len(Q_diag))*B*F*C*4`` product.  A four-field table evaluates each
    field into exactly its own packed columns, leaving the other fields' columns
    exactly zero in that field's contribution array.
    """
    from radiosim.core.mmode.harmonics import (
        field_columns,
        packed_conjugate_harmonics,
        packed_polarized_conjugate_harmonics,
    )
    from radiosim.core.mmode.transfer import quadrature_grid

    rows: list[dict[str, Any]] = []
    for entry in catalog:
        nside = int(entry["transfer_nside"])
        table = (
            production_table
            if entry["transfer_role"] == "production"
            else diagnostic_table
        )
        polarized = _is_polarized_table(table)
        nodes, weights = quadrature_grid(nside)
        enu = frozen_enu_at_phase(frame, nodes, 0.0)
        theta = np.arccos(np.clip(nodes[:, 2], -1.0, 1.0))
        phi = np.mod(np.arctan2(nodes[:, 1], nodes[:, 0]), 2.0 * math.pi)
        directions = int(nodes.shape[0])
        empty = np.zeros((directions, table.packed_value_count), dtype=np.complex128)
        if polarized:
            harmonics = np.conjugate(
                packed_polarized_conjugate_harmonics(table, theta, phi)
            )
            fields = field_integrands(
                section6_kernel(
                    context, enu, horizon=False, stokes_fields=STOKES_COMPONENT_ORDER
                )
            )
            weighted_fields = {
                name: fields[name] * weights[:, None, None, None]
                for name in FIELD_ORDER
            }
            columns_by_field = {
                name: field_columns(table, name) for name in FIELD_ORDER
            }
        else:
            harmonics = np.conjugate(packed_conjugate_harmonics(table, theta, phi))
            weighted = (
                section6_kernel(context, enu, horizon=False)["I"]
                * (weights[:, None, None, None])
            )
        for baseline in range(context.n_baselines):
            for frequency in range(context.n_frequencies):
                for correlation in range(4):
                    for field_index, field_name in enumerate(FIELD_ORDER):
                        if polarized:
                            contribution = np.zeros(
                                (directions, table.packed_value_count),
                                dtype=np.complex128,
                            )
                            columns = columns_by_field[field_name]
                            if columns.size:
                                contribution[:, columns] = (
                                    weighted_fields[field_name][
                                        :, baseline, frequency, correlation
                                    ][:, None]
                                    * harmonics[:, columns]
                                )
                        else:
                            contribution = (
                                weighted[:, baseline, frequency, correlation][:, None]
                                * harmonics
                                if field_index == 0
                                else empty
                            )
                        rows.append(
                            {
                                "grid_id": str(entry["transfer_grid_id"]),
                                "baseline_index": baseline,
                                "frequency_index": frequency,
                                "correlation_index": correlation,
                                "field_index": field_index,
                                "field_name": field_name,
                                "resolved_lmax": int(table.lmax),
                                "resolved_mmax": int(table.mmax),
                                "block_table_sha256": table.block_table_sha256,
                                "direction_count": directions,
                                "packed_sample_value_count": int(
                                    directions * table.packed_value_count
                                ),
                                "concatenation_sha256": array_digest(
                                    "radiosim.mmode-transfer-sample-contribution.v1",
                                    "transfer_sample_contribution",
                                    ["direction", "packed_value"],
                                    "visibility_response_sr",
                                    contribution,
                                    dtype="complex128-be",
                                ),
                            }
                        )
    return rows


#: The most harmonic values one block of transfer nodes holds (256 MiB).
_TRANSFER_HARMONIC_VALUES: Final[int] = 1 << 24


def build_production_transfer(
    *,
    context: KernelContext,
    frame: FrozenFrame,
    nside: int,
    table: Any,
    horizon: bool = True,
) -> np.ndarray:
    r"""Return ``B^X_{pqfc,lm}``, with or without the horizon.

    ``B_lm = integral(K Y_lm dOmega)`` -- the harmonic is *unconjugated* against
    the conjugated sky expansion, so ``sum_lm B_lm a_lm`` reproduces
    ``integral(K I dOmega)``.  The harmonics live in the frozen CIRS frame, whose
    polar axis is the rotation axis, which is what makes the rigid
    group composition give ``B_lm(alpha) = B_lm(0) exp(+i m alpha)`` exactly.

    Without the horizon the kernel is smooth on the whole sphere and the
    integral is taken on the iso-Gauss grid about the celestial pole.  With it
    the kernel steps to zero across a great circle that is tilted against that
    grid's rings, so the integral is taken on the half sphere above the horizon
    instead (:func:`~radiosim.core.mmode.transfer.horizon_quadrature_grid`),
    where the kernel is smooth up to the edge.

    A scalar block table selects the ``B^I`` alone.  The four-field
    table selects the complete polarized set, with

    .. math::

        B^{(+2)}=\int(K^Q-iK^U)\,{}_{-2}Y_{lm},\qquad
        B^{(-2)}=\int(K^Q+iK^U)\,{}_{+2}Y_{lm},

    each field written into exactly its own packed columns.  The kernel is
    evaluated on the terrestrial directions -- the horizon predicate, the fringe
    and the beam are the only factors that see them -- while every harmonic is
    evaluated on the celestial angles of the same node, which is the basis
    the constant receptor cells are anchored to.

    Either grid's ``4 * nside`` equally spaced azimuths resolve ``abs(m) <
    2 * nside`` only (``exp(+2i nside phi)`` equals ``exp(-2i nside phi)`` on
    them), so a table with ``mmax >= 2 * nside`` is refused here rather than
    projected onto an aliased pair.
    """
    if int(table.mmax) >= 2 * int(nside):
        raise ValueError(
            f"a transfer on quadrature nside {int(nside)} resolves |m| < "
            f"{2 * int(nside)} only; the table's mmax is {int(table.mmax)}"
        )
    from radiosim.core.mmode.harmonics import (
        field_columns,
        packed_conjugate_harmonics,
        packed_polarized_conjugate_harmonics,
    )
    from radiosim.core.mmode.transfer import horizon_quadrature_grid, quadrature_grid

    if horizon:
        geometric, weights = horizon_quadrature_grid(nside)
        enu = frame.apparent_enu(geometric)
        nodes = _cirs_at_anchor(frame, geometric)
    else:
        nodes, weights = quadrature_grid(nside)
        enu = frozen_enu_at_phase(frame, nodes, 0.0)
    theta, phi = _celestial_angles(nodes)
    polarized = _is_polarized_table(table)
    packed = np.zeros(
        (
            context.n_baselines,
            context.n_frequencies,
            4,
            int(table.packed_value_count),
        ),
        dtype=np.complex128,
    )
    # The harmonic matrix (nodes times packed modes) is by far the largest array
    # of a solve, so the nodes are summed in fixed blocks of rows.  The block
    # size depends on the table alone, so the sum has one order on every machine.
    rows = max(1, _TRANSFER_HARMONIC_VALUES // max(1, int(table.packed_value_count)))
    for start in range(0, int(enu.shape[0]), rows):
        block = slice(start, start + rows)
        if not polarized:
            kernel = section6_kernel(context, enu[block], horizon=horizon)["I"]
            harmonics = np.conjugate(
                packed_conjugate_harmonics(table, theta[block], phi[block])
            )
            packed += np.einsum(
                "nbfc,np->bfcp",
                kernel * weights[block, None, None, None],
                harmonics,
            )
            continue
        fields = field_integrands(
            section6_kernel(
                context,
                enu[block],
                horizon=horizon,
                stokes_fields=STOKES_COMPONENT_ORDER,
            )
        )
        harmonics = np.conjugate(
            packed_polarized_conjugate_harmonics(table, theta[block], phi[block])
        )
        for name in table.field_order:
            columns = field_columns(table, name)
            if columns.size == 0:
                continue
            packed[:, :, :, columns] += np.einsum(
                "nbfc,np->bfcp",
                fields[name] * weights[block, None, None, None],
                harmonics[:, columns],
            )
    return packed


def project_packed(values: np.ndarray, *, source: Any, target: Any) -> np.ndarray:
    r"""Project a packed buffer onto a lower ``(lmax, mmax)`` block table.

    The convergence levels are *projections of the retained vectors*,
    never re-transforms.  The projection is exact and is a pure slice: the
    signed-``m``-major table gives block ``m`` the degrees ``l = |m| .. lmax``
    in ascending order, so the same block truncated to ``l = |m| .. L`` is a
    contiguous **prefix** of the retained row.  Nothing is recomputed, and no
    padded cell can enter the result because none exists.

    Parameters
    ----------
    values : ndarray
        A packed buffer whose last axis is ``source.packed_value_count``.
    source, target : ScalarPackedTable
        The retained table and the level table, with
        ``target.lmax <= source.lmax`` and ``target.mmax <= source.mmax``.
    """
    if target.lmax > source.lmax or target.mmax > source.mmax:
        raise ValueError("a packed projection may only narrow its block table")
    buffer = np.asarray(values)
    if buffer.shape[-1] != source.packed_value_count:
        raise ValueError("packed buffer does not match its declared source table")
    # A four-field table carries one row per signed ``m`` *and* field, and a
    # field's ``l_start = max(abs(m), abs(spin))`` does not move with ``lmax``,
    # so the same prefix rule holds per ``(m, field)`` block.
    origins = {
        (int(row["m"]), str(row.get("field_name", ""))): row
        for row in source.block_rows
    }
    projected = np.empty(
        (*buffer.shape[:-1], target.packed_value_count), dtype=buffer.dtype
    )
    for row in target.block_rows:
        origin = origins[(int(row["m"]), str(row.get("field_name", "")))]
        count = int(row["value_stop"]) - int(row["value_start"])
        start = int(origin["value_start"])
        projected[..., int(row["value_start"]) : int(row["value_stop"])] = buffer[
            ..., start : start + count
        ]
    return projected


def contract_and_synthesize(
    *,
    grid: CanonicalEraGrid,
    table: Any,
    transfer: np.ndarray,
    sky: np.ndarray,
    mmax: int,
    backend: Any = None,
    schedule: MModeBlockSchedule | None = None,
) -> np.ndarray:
    r"""Return the exposure-averaged time-domain cube ``V0``.

    The per-``m`` forward product is

    .. math::

        v_{pqfc,m}=\sum_l\Bigl[B^Ia^I+\tfrac12B^{(+2)}a^{(+2)}
        +\tfrac12B^{(-2)}a^{(-2)}+B^Va^V\Bigr];

    the exposure top hat is the diagonal ``w_m = sinc(pi m Delta_u)`` factor, and
    the synthesis is ``bar V_k = sum_m w_m v_m exp(+i 2 pi m u_k)`` over the
    retained exact turns.  Neither step regenerates topology from ``k``, ``N``,
    radians or ``tau``.

    These are the two dense stages a backend may run
    (:func:`contract_per_m_block`, :func:`synthesize_time_series`); ``backend``
    defaults to NumPy, the reference.  The products are taken one signed ``m`` at
    a time over blocks of channels and baselines no larger than those of
    ``schedule`` (all of them without one), so no more than one such block of the
    transfer is ever on the backend.  A scalar table fills the ``I`` field and
    leaves the other three zero.
    """
    resolved = backend if backend is not None else _numpy_backend()
    n_baselines, n_frequencies, n_correlations, _ = transfer.shape
    polarized = _is_polarized_table(table)
    rows: dict[tuple[int, str], Mapping[str, Any]] = {
        (int(row["m"]), str(row["field_name"]) if polarized else "I"): row
        for row in table.block_rows
    }
    baseline_step = n_baselines if schedule is None else schedule.baseline_block_max
    frequency_step = n_frequencies if schedule is None else schedule.frequency_block_max
    modes = np.zeros(
        (n_baselines, n_frequencies, n_correlations, 2 * int(mmax) + 1),
        dtype=np.complex128,
    )
    # A compiling backend gets every ``m`` at one packed width, so one executable
    # serves them all; the zero tail adds exact zeros to each sum.  NumPy and
    # Dask keep each ``m``'s own width, the reference arithmetic.
    padded_width = (
        max(
            (
                int(row["value_stop"]) - int(row["value_start"])
                for row in table.block_rows
            ),
            default=0,
        )
        if resolved.supports_compilation
        else 0
    )
    for order in range(-int(mmax), int(mmax) + 1):
        spans = {
            name: (int(row["value_start"]), int(row["value_stop"]))
            for name in FIELD_ORDER
            if (row := rows.get((order, name))) is not None
        }
        width = max((stop - start for start, stop in spans.values()), default=0)
        if width <= 0:
            continue
        width = max(width, padded_width)
        sky_block = np.zeros(
            (n_frequencies, len(FIELD_ORDER), width), dtype=np.complex128
        )
        for name, (start, stop) in spans.items():
            sky_block[:, FIELD_ORDER.index(name), : stop - start] = sky[:, start:stop]
        for first in range(0, n_baselines, baseline_step):
            baselines = slice(first, min(first + baseline_step, n_baselines))
            for channel in range(0, n_frequencies, frequency_step):
                channels = slice(channel, min(channel + frequency_step, n_frequencies))
                part = transfer[baselines, channels]
                block = np.zeros(
                    (*part.shape[:3], len(FIELD_ORDER), width), dtype=np.complex128
                )
                for name, (start, stop) in spans.items():
                    block[..., FIELD_ORDER.index(name), : stop - start] = part[
                        ..., start:stop
                    ]
                modes[baselines, channels, :, order + int(mmax)] = contract_per_m_block(
                    transfer_block=block,
                    sky_block=sky_block[channels],
                    backend=resolved,
                )
    return synthesize_time_series(
        mode_cube=modes,
        era_turns=[
            grid.center_turn(index) for index in range(int(grid.sidereal_samples))
        ],
        exposure_width_turn=grid.exposure_width,
        backend=resolved,
    )


def point_sky_coefficients(
    *,
    table: Any,
    cirs: np.ndarray,
    flux_per_frequency: np.ndarray,
) -> np.ndarray:
    """Return the analytic point-delta sky coefficients, ``(frequency, packed)``.

    Point components are not silently rasterized.  The harmonics
    are evaluated at the exact transported source direction.
    """
    from radiosim.core.mmode.harmonics import packed_conjugate_harmonics

    directions = np.atleast_2d(np.asarray(cirs, dtype=np.float64))
    theta, phi = _celestial_angles(directions)
    harmonics = packed_conjugate_harmonics(table, theta, phi)
    return np.asarray(flux_per_frequency, dtype=np.complex128) @ harmonics


def _celestial_angles(directions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the frozen-frame ``(colatitude, longitude)`` of unit vectors.

    The direct-RIME basis puts every harmonic evaluation on the
    celestial angles of the direction, so the transfer nodes, the analytic point
    coefficients and the pixel-measure projection all reach this one conversion.
    """
    return (
        np.arccos(np.clip(directions[:, 2], -1.0, 1.0)),
        np.mod(np.arctan2(directions[:, 1], directions[:, 0]), 2.0 * math.pi),
    )


def polarized_point_sky_coefficients(
    *,
    table: Any,
    cirs: np.ndarray,
    stokes_per_frequency: np.ndarray,
    tangent_frame: Any = None,
) -> np.ndarray:
    """Return the analytic full-Stokes point coefficients, ``(frequency, packed)``.

    The analytic delta-function rule, with all four fields:
    the scalar ``I``/``V`` expansions and the spin ``+-2`` pair are evaluated at
    the exact transported source direction, never rasterized.  The
    bridge is applied once, by the shared
    :func:`~radiosim.core.mmode.sky.resolve_stokes_fields`.
    """
    from radiosim.core.mmode.sky import point_polarized_coefficients_per_frequency

    directions = np.atleast_2d(np.asarray(cirs, dtype=np.float64))
    theta, phi = _celestial_angles(directions)
    return point_polarized_coefficients_per_frequency(
        table=table,
        colatitude=theta,
        longitude=phi,
        stokes=np.asarray(stokes_per_frequency, dtype=np.float64),
        tangent_frame=tangent_frame,
    )


def certificate_identity(row: Mapping[str, Any]) -> str:
    """Return the ``certificate_sha256`` of a frame-certificate row.

    The digest is taken over the row excluding exactly ``fixture_id``,
    ``certificate_sha256`` and ``pass``, so no nested manifest can contain the
    digest that contains it.
    """
    payload = {
        key: value
        for key, value in row.items()
        if key not in {"fixture_id", "certificate_sha256", "pass"}
    }
    return object_digest("radiosim.mmode-frame-certificate.v1", payload)


def render_frame_certificate_failure(**values: Any) -> str:
    """Render the dynamic frame-certificate rejection line.

    If no paired horizon root exists, ``horizon_root_max`` is rendered as the
    fixed numeric ``0.000000e+00``, and the mismatch measure and limit are also
    rendered as ``0.000000e+00``.
    """
    resolved = {
        "phase": float(values.get("phase", 0.0)),
        "root_count": int(values.get("root_count", 0)),
        "orientation": int(values.get("orientation", 0)),
        "membership": int(values.get("membership", 0)),
        "outside_sign": int(values.get("outside_sign", 0)),
        "unresolved": int(values.get("unresolved", 0)),
        "root_max": float(values.get("root_max", 0.0)),
        "mismatch_measure": float(values.get("mismatch_measure", 0.0)),
        "mismatch_limit": float(values.get("mismatch_limit", 0.0)),
        "cube_max": float(values.get("cube_max", 0.0)),
        "cube_limit": float(values.get("cube_limit", 0.0)),
        "cube_l2": float(values.get("cube_l2", 0.0)),
    }
    return FRAME_CERTIFICATE_FAILURE_TEMPLATE.format(**resolved)


def _turn_row(value: Fraction) -> str:
    """Return the canonical ``p/q`` spelling of an exact retained turn."""
    return canonical_rational(value)


class MModeFrameCertificateFailed(RuntimeError):
    """The frame-applicability certificate rejected the run.

    The certificate is computed in memory for every solve, before harmonic
    work, and it has no waiver: a run whose frozen and operational censuses
    disagree, whose roots or mismatch measure exceed their fixed limits, or
    whose two models' direct cubes differ by more than the certified frame
    bound has no result.  A run with a turbulent screen whose cubes differ by too
    much is also told what the frozen frame does to the screen.
    """

    def __init__(self, certificate: FrameCertificate) -> None:
        self.certificate = certificate
        row = certificate.row
        advice = ""
        if (
            certificate.screen_fluctuation is not None
            and row["cube_max_jy"] > row["cube_limit_jy"]
        ):
            advice = " " + TURBULENT_SCREEN_ADVICE
        super().__init__(
            render_frame_certificate_failure(
                phase=row["phase_max_rad"],
                root_count=row["horizon_root_count_mismatches"],
                orientation=row["horizon_root_orientation_mismatches"],
                membership=row["horizon_membership_mismatches"],
                outside_sign=row["horizon_outside_slab_sign_mismatches"],
                unresolved=row["horizon_unresolved_interval_count"],
                root_max=row["horizon_root_max_rad"],
                mismatch_measure=row["horizon_mismatch_measure_rad"],
                mismatch_limit=row["horizon_mismatch_measure_limit_rad"],
                cube_max=row["cube_max_jy"],
                cube_limit=row["cube_limit_jy"],
                cube_l2=row["cube_l2"],
            )
            + advice
        )


#: What a run with a turbulent screen that failed the cube limit is told.
TURBULENT_SCREEN_ADVICE: Final = (
    "jones.Z.tec is turbulent, with structure down to 1 m: the frozen celestial "
    "frame displaces its pierce points by up to about a metre over the day, and this "
    "screen is strong enough for that to exceed the cube limit. The error grows "
    "with the screen's strength and falls with frequency; use "
    "execution.simulator='rime' for it."
)


class MModeTruncationGateFailed(RuntimeError):
    """The every-run gate rejected the run.

    The gate is authoritative and runs before any result or output path is
    created.  Tier 2's tolerance is the document's own; the tier-1 limits are
    fixed bounds and decide only under a gating :data:`TIER_ONE_POLICY`.  A
    tier-2 failure leads the message with the measured bound, the tolerance and
    the reference sum; a deciding tier-1c failure follows with ``lmax``, the
    residual, the limits and the remedy that fits how fast the residual falls.
    A run with ``T`` refused by tier 2 or a deciding tier 1a or 1c is also told
    its lowest elevation, which sets how much its harmonic sum needs.
    """

    def __init__(
        self,
        gate: DirectGateRecord,
        *,
        troposphere_elevation_deg: float | None = None,
    ) -> None:
        self.gate = gate
        deciding_tier_one_failed = gate.tier_one_policy != "recorded" and not (
            tier_one_a_passed(gate) and tier_one_c_passed(gate)
        )
        low_troposphere = troposphere_elevation_deg is not None and (
            deciding_tier_one_failed or not gate.tier_2_pass
        )
        message = render_truncation_gate_failure(gate, low_troposphere=low_troposphere)
        if low_troposphere:
            message += " " + TROPOSPHERE_LOW_SKY_ADVICE.format(
                elevation=troposphere_elevation_deg
            )
        super().__init__(message)


#: What a refused run with ``T`` is told.  The numbers were measured under gate
#: ``v5``, where both tiers decided: one
#: fixture's, two polarized points at latitude -50, 3.4 to 4 m baselines, 2.5 m
#: dishes, 50 MHz, the ``simple`` mapping and 0.05 neper of zenith opacity.  The
#: 12.5 degree runs are those of queue row A6 (``gate125-runs.txt``, 145 samples).
TROPOSPHERE_LOW_SKY_ADVICE: Final = (
    "jones.T varies as 1/sin(elevation), and the lowest source of this run "
    "reaches {elevation:.1f} degrees: the lower it is, the larger the lmax and "
    "quadrature_nside its harmonic sum needs. For 4 m baselines at 50 MHz the "
    "v5 gate passed from 22.5 degrees at lmax=16, from 20 degrees at lmax=24 and at 15 "
    "degrees at lmax=40, with quadrature_nside=32; at 12.5 degrees it refused "
    "lmax=32 and 48 and passed 56 and 63. More modes are not always better: "
    "lmax=64 at quadrature_nside=64 was refused by the frame certificate and "
    "lmax=96 by tier 1c's tail factor. "
    "execution.simulator='rime' has no such limit."
)


def tier_one_a_passed(gate: DirectGateRecord) -> bool:
    """Return whether the record's horizon-free quadrature tier passed."""
    return gate.tier_1a_pass


def tier_one_c_passed(gate: DirectGateRecord) -> bool:
    """Return whether the record's horizon-free truncation tier passed."""
    return gate.tier_1c_pass


def _tier_one_c_outcome(gate: DirectGateRecord) -> str:
    """Return how tier 1c came out: ``limit``, ``tail``, ``residual`` or ``failed``."""
    if not gate.tier_1c_pass:
        return "failed"
    if gate.horizon_free_truncation_jy <= gate.horizon_free_truncation_limit_jy:
        return "limit"
    return "residual" if gate.tier_one_policy == "gating_1c_residual" else "tail"


def render_truncation_gate_failure(
    gate: DirectGateRecord, *, low_troposphere: bool = False
) -> str:
    """Return the one-line rejection of a failed gate record.

    A tier-2 failure leads, then a tier-1c failure that decided.  A residual that falls fast but is still above
    the residual bound can be cured by a larger ``lmax``; one that falls
    slowly is what a source close to a singular point of its receptor basis
    produces, so the advice names the frames and ``rime`` too.  With
    ``low_troposphere`` (a run with ``T`` whose lowest source is low) a slow
    fall is that term's ``1/sin(elevation)``, which no receptor frame changes,
    so the frame advice is left to the troposphere advice that follows.
    """
    lead = ""
    deciding_tier_one = gate.tier_one_policy != "recorded"
    if not gate.tier_2_pass and gate.deficit_tolerance is not None:
        reference = (
            "operational"
            if gate.tolerance_reference == "operational_direct"
            else "frozen"
        )
        lead += (
            f"the published cube differs from the {reference} direct sum by up to "
            f"{gate.accuracy_bound_jy:.6e} Jy, "
            f"{gate.accuracy_bound_jy / gate.reference_max_jy:.6e} of the largest "
            f"direct visibility ({gate.reference_max_jy:.6e} Jy), above "
            f"execution.mmode.deficit_tolerance={gate.deficit_tolerance:.6e}. "
            "A source that rises or sets carries the horizon's step, which a "
            "harmonic sum resolves slowly and unevenly: raise execution.mmode.lmax "
            "(the error is not always smaller at a larger lmax; the lmax/4 and "
            "lmax/2 deficits below show its trend), state a larger "
            "deficit_tolerance, or use execution.simulator='rime'. "
        )
    if deciding_tier_one and not tier_one_c_passed(gate):
        falling = gate.horizon_free_tail_factor >= gate.horizon_free_tail_factor_floor
        advice = (
            "it falls fast, so raise execution.mmode.lmax, or use "
            "execution.simulator='rime'. "
            if falling
            else "it falls slowly; see the jones.T advice below. "
            if low_troposphere
            else "it falls slowly, as it does for a source close to a point "
            "where the receptor basis is singular (a celestial pole for "
            "polarized celestial, the zenith for polarized az_za): raise "
            "execution.mmode.lmax, use receptors.frame 'ludwig3' or a "
            "full-efield beam, or execution.simulator='rime'. "
        )
        lead += (
            "the horizon-free harmonic sum has not converged at "
            f"lmax={gate.truncation_lmax}: it differs from the exact horizon-free "
            f"direct sum by {gate.horizon_free_truncation_jy:.6e} Jy "
            f"(limit={gate.horizon_free_truncation_limit_jy:.6e} Jy; "
            f"{gate.horizon_free_tail_residual_limit_jy:.6e} Jy with a "
            f"fast tail) and falls by a factor of "
            f"{gate.horizon_free_tail_factor:.6f} to lcheck="
            f"{gate.truncation_lcheck} (floor="
            f"{gate.horizon_free_tail_factor_floor:.6f}); " + advice
        )
    if gate.deficit_tolerance is None:
        tolerance = "deficit_tolerance=recorded_only"
    else:
        tolerance = (
            f"deficit_tolerance={gate.deficit_tolerance:.6e} of "
            f"{gate.reference_max_jy:.6e} Jy, limit="
            f"{gate.deficit_tolerance * gate.reference_max_jy:.6e} Jy"
        )
    return (
        "execution.simulator='mmode' gate failed: "
        + lead
        + f"tier_one_policy={gate.tier_one_policy} (tier_1a="
        f"{'pass' if gate.tier_1a_pass else 'fail'}, tier_1b="
        f"{'pass' if gate.tier_1b_pass else 'fail'}, tier_1c="
        f"{'pass' if gate.tier_1c_pass else 'fail'}); "
        + f"horizon_free_max={gate.horizon_free_shell_max_jy:.6e} Jy "
        f"(limit={gate.horizon_free_shell_max_limit_jy:.6e} Jy); "
        f"horizon_free_l2={gate.horizon_free_shell_l2:.6e} "
        f"(limit={gate.horizon_free_shell_l2_limit:.6e}); "
        f"quadrature_shell_max={gate.quadrature_shell_max_jy:.6e} Jy "
        f"(limit={gate.quadrature_shell_max_limit_jy:.6e} Jy); "
        f"horizon_free_truncation={gate.horizon_free_truncation_jy:.6e} Jy "
        f"(tier_1c={_tier_one_c_outcome(gate)}, "
        f"limit={gate.horizon_free_truncation_limit_jy:.6e} Jy, "
        f"tail_residual_limit={gate.horizon_free_tail_residual_limit_jy:.6e} Jy, "
        f"tail_factor={gate.horizon_free_tail_factor:.6f}, "
        f"floor={gate.horizon_free_tail_factor_floor:.6f}); "
        f"accuracy_bound={gate.accuracy_bound_jy:.6e} Jy against the "
        f"{gate.tolerance_reference} sum ({tolerance}); "
        f"frozen deficit_max={gate.deficit_max_jy:.6e} Jy, operational "
        f"{gate.operational_deficit_max_jy:.6e} Jy; diagnostic: deficit at "
        f"lmax/4={gate.deficit_max_quarter_jy:.6e} Jy, lmax/2="
        f"{gate.deficit_max_half_jy:.6e} Jy, factor="
        f"{gate.convergence_factor:.6f}."
    )


def _site_geodetic(location: Any) -> tuple[float, float, float]:
    """Return the resolved geodetic site as ``(longitude, latitude, height)``.

    The fixed local ITRS basis is built from the resolved geodetic
    site, so the frame reads the run's one observing ``EarthLocation`` rather
    than re-deriving a position from the antenna layout.
    """
    from astropy import units as u

    return (
        float(location.lon.to_value(u.deg)),
        float(location.lat.to_value(u.deg)),
        float(location.height.to_value(u.m)),
    )


def _kernel_context(
    request: SkySolveRequest, frame: FrozenFrame, grid: CanonicalEraGrid
) -> KernelContext:
    """Resolve the kernel inputs once for the run."""
    from astropy.time import Time

    from radiosim.core.beam.runtime import AntennaId
    from radiosim.core.jones.baseline_errors import smears_feed_products
    from radiosim.core.mmode.transfer import (
        resolved_chain_matrices,
        resolved_receptor_matrices,
        resolved_reporting_matrices,
    )
    from radiosim.core.polarization_basis import CORRELATION_LABELS
    from radiosim.core.receptor import is_full_efield_definition
    from radiosim.core.visibility import build_receptor_frame_term

    instrument = request.instrument
    assignments = {
        assignment.antenna_id: assignment
        for assignment in request.beam_system.state.resolved.assignments
    }
    antenna_ids = tuple(
        AntennaId(number, name)
        for number, name in zip(
            instrument.antenna_numbers, instrument.antenna_names, strict=True
        )
    )
    reference = Time(
        float(grid.utc_two_part[0][0]),
        float(grid.utc_two_part[1][0]),
        format="jd",
        scale="utc",
    )
    frequencies = np.asarray(request.frequencies, dtype=np.float64)
    reference_mjd = float(np.asarray(reference.mjd))
    constant_terms = tuple(
        term for term in request.jones.chain_terms if not term.is_direction_dependent
    )
    native_feeds = smears_feed_products(tuple(request.jones.baseline_terms))
    return KernelContext(
        frame=frame,
        beam_system=request.beam_system,
        antenna_ids=antenna_ids,
        selected_pairs=tuple(
            (
                instrument.row_index_by_number[first],
                instrument.row_index_by_number[second],
            )
            for first, second in instrument.selected_pairs
        ),
        baseline_vectors_enu_m=np.asarray(
            instrument.baseline_vectors_enu_m, dtype=np.float64
        ),
        frequencies_hz=frequencies,
        time_mjd=reference_mjd,
        # The constant ``M_p = H_p C_p``, from the maintained direct-RIME
        # receptor code objects rather than a second derivation.
        receptor_matrices=resolved_receptor_matrices(
            receptors=request.receptors,
            instrument=instrument,
            native_feeds=native_feeds,
        ),
        chain_matrices=(
            resolved_chain_matrices(
                receptors=request.receptors,
                instrument=instrument,
                terms=constant_terms,
                frequencies_hz=frequencies,
                time_mjd=reference_mjd,
                native_feeds=native_feeds,
            )
            if constant_terms
            else ()
        ),
        sky_terms=tuple(
            _without_elevation_floor(term)
            for term in request.jones.chain_terms
            if term.is_direction_dependent
        ),
        baseline_terms=tuple(request.jones.baseline_terms),
        native_feeds=native_feeds,
        reporting_matrices=(
            resolved_reporting_matrices(
                receptors=request.receptors, instrument=instrument
            )
            if native_feeds
            else ()
        ),
        baseline_numbers=tuple(
            (int(first), int(second)) for first, second in instrument.selected_pairs
        ),
        displaced_beams=tuple(
            any(
                request.beam_system.sampled_frame_zeniths(
                    antenna_id, frequency_hz=float(frequency)
                ).size
                > 0
                for frequency in frequencies
            )
            for antenna_id in antenna_ids
        ),
        correlation_labels=tuple(
            str(label) for label in CORRELATION_LABELS[request.receptors.output_basis]
        ),
        diameters_m=np.asarray(instrument.diameters_m, dtype=np.float64),
        # The direct solver's own receptor-frame term, so ``beta`` means the
        # same thing to both solvers.
        frame_term=build_receptor_frame_term(
            instrument=instrument,
            receptors=request.receptors,
            beam_system=request.beam_system,
            location=request.location,
        ),
        full_efield=tuple(
            bool(
                is_full_efield_definition(
                    assignments[AntennaId(number, name)].definition
                )
            )
            for number, name in zip(
                instrument.antenna_numbers, instrument.antenna_names, strict=True
            )
        ),
        latitude_rad=float(request.location.lat.rad),
        # ``T(alpha) = T(0) R3(alpha)`` fixes the CIRS pole, so its terrestrial
        # direction is one vector for the whole turn.
        frozen_pole_enu=_enu_components(
            frame,
            np.asarray(frame.cirs_to_itrs_anchor, dtype=np.float64)
            @ np.array([0.0, 0.0, 1.0]),
        ),
    )


class _ContinuedDelaySource:
    """A ``T`` or ``Z`` whose delay ``Q`` reads at the kernel's continued directions.

    ``Q``'s bandwidth envelope reads the slant delay of each listed ``T`` and
    ``Z``.  The kernel evaluates those terms' own factors at directions
    continued below the elevation floor (:func:`_mapping_directions` for ``T``,
    :func:`folded_directions` for ``Z``), because the transfer grid covers the
    whole sphere and ``T``'s mapping is defined above the horizon only.  This
    hands ``Q`` the same continued directions, so the envelope and the factor
    describe one delay, and both equal the term's own at every source direction.
    """

    __slots__ = ("_context", "_continue", "_term")

    def __init__(self, term: Any, context: KernelContext, continue_: Any) -> None:
        self._term = term
        self._context = context
        self._continue = continue_

    def _continued(self, directions: Any) -> Any:
        enu = np.stack(
            [
                np.asarray(directions.dir_l, dtype=np.float64),
                np.asarray(directions.dir_m, dtype=np.float64),
                np.asarray(directions.dir_n, dtype=np.float64),
            ],
            axis=-1,
        )
        return _direction_batch(self._context, self._continue(enu))

    def delay_s(self, antenna_idx: int, directions: Any, time_mjd: float) -> Any:
        return self._term.delay_s(antenna_idx, self._continued(directions), time_mjd)

    def slant_tec_tecu(
        self, antenna_idx: int, directions: Any, *, time_mjd: float | None = None
    ) -> Any:
        return self._term.slant_tec_tecu(
            antenna_idx, self._continued(directions), time_mjd=time_mjd
        )


def _continued_baseline_terms(context: KernelContext) -> tuple[Any, ...]:
    """Return the baseline terms with ``Q``'s ``T`` and ``Z`` delays continued.

    A ``Q`` whose ``bandwidth_delay_terms`` list neither is returned as it is,
    the same object, so its arithmetic is untouched.
    """
    import copy
    import dataclasses

    from radiosim.core.jones.baseline_errors import SmearingFactorJones

    floor = float(context.elevation_floor_sine)
    order = int(context.mapping_order)
    terms: list[Any] = []
    for term in context.baseline_terms:
        delays = (
            term.non_geometric_delays if isinstance(term, SmearingFactorJones) else None
        )
        if delays is None or (delays.troposphere is None and delays.ionosphere is None):
            terms.append(term)
            continue
        changes: dict[str, Any] = {}
        if delays.troposphere is not None:
            changes["troposphere"] = _ContinuedDelaySource(
                delays.troposphere,
                context,
                lambda enu: _mapping_directions(enu, floor, order),
            )
        if delays.ionosphere is not None:
            changes["ionosphere"] = _ContinuedDelaySource(
                delays.ionosphere,
                context,
                lambda enu: folded_directions(enu, floor, SCREEN_FOLD_ORDER),
            )
        continued = copy.copy(term)
        continued._non_geometric_delays = dataclasses.replace(delays, **changes)
        terms.append(continued)
    return tuple(terms)


def _without_elevation_floor(term: Any) -> Any:
    """Return a sky-side term that evaluates at any elevation above the horizon.

    ``minimum_elevation_deg`` is a statement about the sky: a source below it is
    refused.  :func:`_require_term_elevations` applies it to the sky; the
    transfer grid covers the sphere whatever the sky is.  The copy shares every
    resolved value of the term.
    """
    import copy

    unrestricted = copy.copy(term)
    unrestricted._minimum_elevation_deg = 0.0
    return unrestricted


def _require_term_elevations(
    request: SkySolveRequest, context: KernelContext, frame: FrozenFrame, cirs: Any
) -> None:
    """Apply the elevation conditions of ``T`` and ``Z`` to the run's sky.

    A visible source whose lowest elevation in the day is below a term's
    ``minimum_elevation_deg`` raises the term's own rejection.  ``T`` also needs
    a sky that never reaches the horizon, where its mapping diverges.

    Raises
    ------
    radiosim.core.jones_errors.InvalidJonesConfigError
        A source goes below a term's ``minimum_elevation_deg``.
    radiosim.io.config_resolution.UnsupportedConfigError
        Code :data:`MMODE_TROPOSPHERE_HORIZON_CODE`.
    """
    from radiosim.io.config import ConfigIssue
    from radiosim.io.config_resolution import UnsupportedConfigError

    terms: tuple[Any, ...] = tuple(
        term for term in request.jones.chain_terms if term.is_direction_dependent
    )
    if not terms or np.size(cirs) == 0:
        return
    lowest, highest = _sky_elevation_range(frame, cirs)
    visible = highest > 0.0
    if not bool(np.any(visible)):
        return
    if context.elevation_floor_sine <= 0.0 and any(term.name == "T" for term in terms):
        raise UnsupportedConfigError(
            [
                ConfigIssue(
                    "jones.T",
                    MMODE_TROPOSPHERE_HORIZON_CODE,
                    MMODE_TROPOSPHERE_HORIZON_MESSAGE,
                    stage="unsupported",
                )
            ]
        )
    sine = max(0.0, float(np.min(lowest[visible])))
    batch = _direction_batch(
        context, np.array([[0.0, math.sqrt(1.0 - sine * sine), sine]])
    )
    for term in terms:
        term.reject_low_elevation(batch)


#: The relative error the Gauss-Hermite cloud of a Gaussian source may leave in
#: the integral of any band-limited factor, per axis: ``2**-60``.
GAUSSIAN_CLOUD_TOLERANCE: Final[float] = 2.0**-60

#: The largest Gauss-Hermite order per axis a Gaussian cloud may use.
GAUSSIAN_CLOUD_MAX_ORDER: Final[int] = 64

#: FWHM to standard deviation: ``sigma = FWHM / (2 sqrt(2 ln 2))``.
_FWHM_TO_SIGMA: Final[float] = 1.0 / (2.0 * math.sqrt(2.0 * math.log(2.0)))


def gaussian_cloud_order(scale: float) -> int:
    r"""Return the Gauss-Hermite order per axis for one ``k sigma`` product.

    The ``n``-point Gauss-Hermite rule integrates ``exp(i k x)`` against a
    Gaussian of standard deviation ``sigma`` with a relative error of at most

    .. math:: \frac{n!\,(k\sigma)^{2n}}{(2n)!},

    from the remainder ``n! sqrt(pi) f^{(2n)}(xi) / (2^n (2n)!)`` of the rule for
    ``exp(-t^2)`` with ``f(t) = exp(i sqrt(2) k sigma t)``.  The order is the
    least ``n`` whose bound is at most :data:`GAUSSIAN_CLOUD_TOLERANCE`.

    Raises
    ------
    ValueError
        No order up to :data:`GAUSSIAN_CLOUD_MAX_ORDER` meets the tolerance.
    """
    product = float(scale)
    if not math.isfinite(product) or product < 0.0:
        raise ValueError("a Gaussian cloud scale must be finite and nonnegative")
    log_tolerance = math.log(GAUSSIAN_CLOUD_TOLERANCE)
    for order in range(1, GAUSSIAN_CLOUD_MAX_ORDER + 1):
        if product == 0.0:
            return order
        bound = (
            math.lgamma(order + 1.0)
            + 2.0 * order * math.log(product)
            - math.lgamma(2.0 * order + 1.0)
        )
        if bound <= log_tolerance:
            return order
    raise ValueError(
        f"a Gaussian source with k*sigma = {product:.6g} needs more than "
        f"{GAUSSIAN_CLOUD_MAX_ORDER} Gauss-Hermite nodes per axis"
    )


@dataclass(frozen=True, slots=True)
class GaussianCloud:
    """The quadrature cloud of one Gaussian source, in ICRS.

    ``directions`` are unit ICRS vectors, ``weights`` sum to one, and
    ``polarization_angles`` give, at each node, the position angle of the
    source centre's ICRS North after parallel transport to the node, measured
    North through East in the node's own ICRS basis.
    """

    directions: np.ndarray
    weights: np.ndarray
    polarization_angles: np.ndarray
    orders: tuple[int, int]


def gaussian_cloud(
    *,
    ra_rad: float,
    dec_rad: float,
    major_fwhm_rad: float,
    minor_fwhm_rad: float,
    position_angle_rad: float,
    wavenumber_rad: float,
) -> GaussianCloud:
    r"""Return the Gauss-Hermite cloud that integrates one Gaussian source.

    The source is the elliptical Gaussian of the direct solver, written on the
    sphere through the orthographic coordinates ``(l, m)`` of the source's ICRS
    tangent plane (``l`` East, ``m`` North):

    .. math::

        \hat n(l, m) = \sqrt{1 - l^2 - m^2}\,\hat s_0 + l\,\hat E_0 + m\,\hat N_0,
        \qquad dS = S\,G(l, m)\,dl\,dm,

    with ``G`` the unit-integral Gaussian whose major axis lies at the position
    angle ``pa`` (North through East) and whose axes have the given FWHM.  In
    these coordinates the fringe is exactly ``exp(-2 pi i (u l + v m))`` times
    the ``w(n - 1)`` term, so the direct solver's envelope
    ``exp(-2 pi^2 k^T Sigma k)`` is this model with that term and the
    variation of the beam across the source dropped.  The m-mode solver
    integrates the model itself: each node is a point of flux ``S w_ij`` and
    the sphere-exact direction, so beam, fringe, ``w`` term and harmonics are
    all evaluated where the emission is.

    Each axis of the product Gauss-Hermite rule has the order
    :func:`gaussian_cloud_order` gives for ``wavenumber * sigma`` on that axis.  ``wavenumber`` must bound the angular
    wavenumber of every factor the cloud is integrated against: the retained
    harmonics (``lmax + 1``) and the fringe and beams
    (``2 pi (|b| + D) / lambda``).

    Linear polarization is uniform across the source in the sense of parallel
    transport: the centre's Stokes Q and U, carried along the great circle to
    each node, so each node's angle is the position angle of the transported
    centre North in the node's own basis.

    Raises
    ------
    ValueError
        The cloud would place a node outside the orthographic hemisphere
        (``l**2 + m**2 >= 1``), or needs more than
        :data:`GAUSSIAN_CLOUD_MAX_ORDER` nodes per axis.
    """
    from radiosim.core.apparent_tangents import spherical_tangent_basis

    sigma_major = float(major_fwhm_rad) * _FWHM_TO_SIGMA
    sigma_minor = float(minor_fwhm_rad) * _FWHM_TO_SIGMA
    major_order = gaussian_cloud_order(float(wavenumber_rad) * sigma_major)
    minor_order = gaussian_cloud_order(float(wavenumber_rad) * sigma_minor)
    major_nodes, major_weights = np.polynomial.hermite.hermgauss(major_order)
    minor_nodes, minor_weights = np.polynomial.hermite.hermgauss(minor_order)
    along_major = math.sqrt(2.0) * sigma_major * major_nodes
    along_minor = math.sqrt(2.0) * sigma_minor * minor_nodes
    major_grid, minor_grid = np.meshgrid(along_major, along_minor, indexing="ij")
    weight_grid = np.outer(major_weights, minor_weights).ravel() / math.pi
    cosine = math.cos(float(position_angle_rad))
    sine = math.sin(float(position_angle_rad))
    # The major axis is ``cos(pa) N + sin(pa) E``, the minor ``-sin(pa) N +
    # cos(pa) E``.
    east_offset = (major_grid * sine + minor_grid * cosine).ravel()
    north_offset = (major_grid * cosine - minor_grid * sine).ravel()
    radial = east_offset**2 + north_offset**2
    if bool(np.any(radial >= 1.0)):
        raise ValueError(
            "a Gaussian source this extended reaches beyond the hemisphere of its "
            "orthographic tangent plane"
        )
    centre, east, north = spherical_tangent_basis(
        np.array([float(ra_rad)]), np.array([float(dec_rad)])
    )
    directions = (
        np.sqrt(1.0 - radial)[:, None] * centre
        + east_offset[:, None] * east
        + north_offset[:, None] * north
    )
    directions = directions / np.linalg.norm(directions, axis=-1, keepdims=True)
    # Parallel transport of the centre's North along each great circle:
    # ``v' = v - (n.v)/(1 + c.n) (c + n)`` for ``v`` tangent at ``c``.
    alignment = directions @ centre[0]
    transported = north[0][None, :] - ((directions @ north[0]) / (1.0 + alignment))[
        :, None
    ] * (centre[0][None, :] + directions)
    node_ra = np.arctan2(directions[:, 1], directions[:, 0])
    node_dec = np.arcsin(np.clip(directions[:, 2], -1.0, 1.0))
    _, node_east, node_north = spherical_tangent_basis(node_ra, node_dec)
    angles = np.arctan2(
        np.sum(transported * node_east, axis=-1),
        np.sum(transported * node_north, axis=-1),
    )
    return GaussianCloud(
        directions=directions,
        weights=weight_grid,
        polarization_angles=np.asarray(angles, dtype=np.float64),
        orders=(major_order, minor_order),
    )


def gaussian_cloud_wavenumber(
    *,
    lmax: int,
    baseline_vectors_enu_m: np.ndarray,
    diameters_m: np.ndarray,
    frequencies_hz: np.ndarray,
) -> float:
    """Return the angular wavenumber a Gaussian cloud must resolve.

    The larger of the retained harmonic band (``lmax + 1``) and the fringe and
    beam band ``2 pi (max |b| + max D) / lambda_min`` of the run.
    """
    baselines = np.asarray(baseline_vectors_enu_m, dtype=np.float64)
    longest = (
        float(np.max(np.linalg.norm(baselines, axis=-1))) if baselines.size else 0.0
    )
    diameters = np.asarray(diameters_m, dtype=np.float64)
    diameter = float(np.max(diameters)) if diameters.size else 0.0
    shortest = _SPEED_OF_LIGHT_M_PER_S / float(np.max(frequencies_hz))
    return max(float(lmax) + 1.0, 2.0 * math.pi * (longest + diameter) / shortest)


def _cloud_wavenumber(context: KernelContext, lmax: int) -> float:
    """Return :func:`gaussian_cloud_wavenumber` for one kernel context."""
    return gaussian_cloud_wavenumber(
        lmax=lmax,
        baseline_vectors_enu_m=context.baseline_vectors_enu_m,
        diameters_m=context.diameters_m,
        frequencies_hz=context.frequencies_hz,
    )


def _beam_operator_ceiling(context: KernelContext) -> float:
    """Return the certified bound on every antenna's ``||M E B T Z||_2``.

    The frame maps ``B`` are orthogonal, ``Z`` is unitary and ``T`` attenuates,
    so the bound is the largest product over the run's antennas and channels of
    :meth:`BeamSystem.voltage_operator_ceiling` and the spectral norm of the
    antenna's constant factor ``M``.  That ceiling is the beam evaluator's own,
    never below ``1``: a BeamFITS file's bound from its nodes (or its bicubic
    spline coefficients), scalar files included; an analytic aperture's
    integral of the field's magnitude over the unblocked field, ``1`` unless
    the illumination changes sign; ``1`` for the short dipole; and, for squint
    on a general feed pair, that bound times ``cond(C)``.  It bounds the
    response in exact arithmetic; an evaluated matrix may exceed it by rounding.
    ``H C`` alone is unitary and counts as ``1``; with direction-independent
    Jones terms the norm of ``M`` is computed and rounded up.
    """

    def constant(row: int, index: int) -> float:
        if not context.chain_matrices:
            return 1.0
        norm = float(np.linalg.norm(context.chain_matrices[row][index], ord=2))
        return norm * (1.0 + 2.0**-48)

    return max(
        float(
            context.beam_system.voltage_operator_ceiling(
                antenna_id, frequency_hz=float(frequency)
            )
        )
        * constant(row, index)
        for row, antenna_id in enumerate(context.antenna_ids)
        for index, frequency in enumerate(context.frequencies_hz)
    )


def _point_stokes_per_channel(arrays: Any, frequencies_hz: np.ndarray) -> np.ndarray:
    """Return each catalogue source's Stokes ``(I, Q, U, V)`` at every channel.

    Every point spectrum is evaluated by the steps the ``rime`` point solver
    takes, in its order and with its arguments, so the two solvers cannot
    disagree on a source's Stokes values:
    :func:`~radiosim.core.sky.containers.spectral.tabulate_source_arrays` turns
    a piecewise spectrum, validity bounds or a polarization table into exact
    per-channel tables on the run's channels (a channel past a bound or a
    table's range raises there), and
    :func:`~radiosim.core.sky.containers.spectral.evaluate_point_flux_at_freq`
    then reads, at each simulated frequency, either the per-channel table (a
    sampled ``spectrum``, or the tabulated one; a channel off the table raises
    ``OffGridFrequencyError``) or the power law, log-polynomial or
    ordinary-polynomial ``spectral_coeffs`` with the rotation measure and the
    fixed-in-Jy rows.

    The ledger row carries ``resolved_stokes_iau`` and derives its
    ``active_frequency_mask`` from it, so all four components are resolved;
    a missing column is genuinely zero, not merely unread.

    Returns
    -------
    numpy.ndarray
        Shape ``(N, n_frequencies, 4)``, host ``float64``, in the catalogue's
        own ICRS North/East basis.
    """
    from radiosim.core.sky.containers.spectral import (
        evaluate_point_flux_at_freq,
        tabulate_source_arrays,
    )

    frequencies = np.asarray(frequencies_hz, dtype=np.float64)
    resolved = tabulate_source_arrays(arrays, frequencies)
    flux = np.asarray(resolved["flux"], dtype=np.float64)
    count = int(flux.shape[0])

    def column(name: str) -> np.ndarray:
        value = resolved.get(name)
        if value is None or np.asarray(value).size == 0:
            return np.zeros(count, dtype=np.float64)
        return np.asarray(value, dtype=np.float64)

    reference = resolved.get("ref_freq")
    # A synthetic source may carry no reference frequency; the container then
    # allows no spectrum on it, and the evaluator scales it by exactly 1.
    reference = (
        np.full(count, float(frequencies[0]))
        if reference is None
        else np.asarray(reference, dtype=np.float64)
    )
    # ``tabulate_source_arrays`` sets this to ``None`` inside its tables.
    rotation: Any = resolved.get("rotation_measure")
    stokes = np.zeros((count, frequencies.size, 4), dtype=np.float64)
    for channel, frequency in enumerate(frequencies):
        values = evaluate_point_flux_at_freq(
            flux,
            column("stokes_q"),
            column("stokes_u"),
            column("stokes_v"),
            column("spectral_index"),
            resolved.get("spectral_coeffs"),
            reference,
            np.zeros(count, dtype=np.float64) if rotation is None else rotation,
            resolved.get("per_channel_flux"),
            resolved.get("per_channel_stokes_q"),
            resolved.get("per_channel_stokes_u"),
            resolved.get("per_channel_stokes_v"),
            resolved.get("channel_frequencies"),
            float(frequency),
            ordinary_polynomial_mask=resolved.get("ordinary_polynomial_mask"),
            fixed_polarization_mask=resolved.get("fixed_polarization_mask"),
        )
        for index, value in enumerate(values):
            stokes[:, channel, index] = np.asarray(value, dtype=np.float64)
    return stokes


def _resolve_point_component(
    request: SkySolveRequest,
    frame: FrozenFrame,
    context: KernelContext,
    *,
    lmax: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resolve the point payload into CIRS directions and per-frequency Stokes.

    Each returned row is one delta-function direction of the integrated sky.
    A point source is one row.  A Gaussian source (``major_arcsec > 0``) is
    the rows of its :func:`gaussian_cloud`, each carrying the source's Stokes
    times its node weight.

    The Stokes values at each channel come from :func:`_point_stokes_per_channel`,
    the direct solver's evaluator (power-law and piecewise power-law spectra,
    the rotation measure, fixed-in-Jy polarization and polarization tables).
    Catalogue ``Q``/``U`` are stated in each direction's ICRS North/East basis; they are
    carried into the frozen ``CIRS(t0)`` basis the spin expansion uses with the
    angle of :func:`~radiosim.core.polarization_transport.icrs_to_cirs_tangent_angle`
    at each integrated direction, before the direction ledger, the
    certificate's direct oracle and the input identity read them.
    """
    from radiosim.core.mmode.time import installed_iers_context
    from radiosim.core.polarization_transport import (
        icrs_to_cirs_tangent_angle,
        transport_linear_stokes,
    )

    arrays = request.source_arrays
    if arrays is None:
        return (
            np.zeros((0, 3), dtype=np.float64),
            np.zeros((0, context.n_frequencies, 4), dtype=np.float64),
            np.zeros((0, 2), dtype=np.float64),
        )
    ra = np.asarray(arrays["ra_rad"], dtype=np.float64)
    dec = np.asarray(arrays["dec_rad"], dtype=np.float64)
    count = int(ra.shape[0])
    stokes = _point_stokes_per_channel(arrays, context.frequencies_hz)

    # Expand every Gaussian into its cloud; a point stays one row.
    major = arrays.get("major_arcsec")
    minor = arrays.get("minor_arcsec")
    position_angle = arrays.get("pa_deg")
    major_rad = (
        np.zeros(count)
        if major is None
        else np.deg2rad(np.asarray(major, dtype=np.float64) / 3600.0)
    )
    minor_rad = (
        np.zeros(count)
        if minor is None
        else np.deg2rad(np.asarray(minor, dtype=np.float64) / 3600.0)
    )
    pa_rad = (
        np.zeros(count)
        if position_angle is None
        else np.deg2rad(np.asarray(position_angle, dtype=np.float64))
    )
    wavenumber = _cloud_wavenumber(context, lmax) if np.any(major_rad > 0.0) else 0.0
    directions: list[np.ndarray] = []
    row_stokes: list[np.ndarray] = []
    for source in range(count):
        position = np.array(
            [
                [
                    math.cos(dec[source]) * math.cos(ra[source]),
                    math.cos(dec[source]) * math.sin(ra[source]),
                    math.sin(dec[source]),
                ]
            ]
        )
        if not major_rad[source] > 0.0:
            directions.append(position)
            row_stokes.append(stokes[source][None, :, :])
            continue
        cloud = gaussian_cloud(
            ra_rad=float(ra[source]),
            dec_rad=float(dec[source]),
            major_fwhm_rad=float(major_rad[source]),
            minor_fwhm_rad=float(minor_rad[source]),
            position_angle_rad=float(pa_rad[source]),
            wavenumber_rad=wavenumber,
        )
        weighted = cloud.weights[:, None, None] * stokes[source][None, :, :]
        rotated_q, rotated_u = transport_linear_stokes(
            weighted[:, :, 1],
            weighted[:, :, 2],
            cloud.polarization_angles[:, None],
            xp=np,
        )
        weighted[:, :, 1] = rotated_q
        weighted[:, :, 2] = rotated_u
        directions.append(cloud.directions)
        row_stokes.append(weighted)
    vectors = np.concatenate(directions, axis=0) if directions else np.zeros((0, 3))
    resolved = (
        np.concatenate(row_stokes, axis=0)
        if row_stokes
        else np.zeros((0, context.n_frequencies, 4))
    )
    row_ra = np.mod(np.arctan2(vectors[:, 1], vectors[:, 0]), 2.0 * math.pi)
    row_dec = np.arcsin(np.clip(vectors[:, 2], -1.0, 1.0))
    point_rows = major_rad <= 0.0
    if bool(np.all(point_rows)):
        # Points keep the catalogue's own angles, bit for bit.
        row_ra, row_dec = ra, dec
    if bool(np.any(resolved[:, :, 1:3] != 0.0)):
        with installed_iers_context():
            angle = icrs_to_cirs_tangent_angle(
                row_ra, row_dec, frame.cirs_frame.astropy_frame
            )
        transported_q, transported_u = transport_linear_stokes(
            resolved[:, :, 1], resolved[:, :, 2], angle[:, None], xp=np
        )
        resolved[:, :, 1] = transported_q
        resolved[:, :, 2] = transported_u
    return (
        frame.cirs_directions(row_ra, row_dec),
        resolved,
        np.stack((row_ra, row_dec), axis=-1),
    )


def _resolve_native_component(
    request: SkySolveRequest, frame: FrozenFrame, context: KernelContext
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resolve the HEALPix payload into CIRS directions and per-pixel Stokes.

    Each stored pixel is one delta-function direction at its centre carrying
    the pixel's flux density, the **pixel-measure** sky the ``rime`` HEALPix
    solver integrates: the same stored pixels (a sparse map keeps only its
    ``hpx_inds``), the same centres, and per channel the same conversion from
    kelvin to Jy, :func:`~radiosim.core.sky.containers.constants.brightness_temp_to_flux_density`
    with the pixel solid angle -- the model's ``brightness_conversion`` for
    Stokes ``I`` and Rayleigh-Jeans for ``Q``, ``U`` and ``V`` -- read through
    ``get_stokes_maps_at_frequency`` (a channel off the cube raises).  Under
    ``planck`` every Stokes-``I`` pixel of every channel must be finite and
    above zero kelvin, checked over the whole stored map before any work, as
    the ``rime`` solver checks it; nothing is zeroed.

    Rows are in canonical RING order whatever the stored ordering, so a NEST
    map and its RING twin give the same ledger, bit for bit.  A pixel whose
    four Stokes values are exactly zero at every channel contributes exactly
    nothing and gets no row: every row costs the certificate's horizon census
    and the direct oracle's quadrature, and a zero row would change neither
    cube.  The published element count is still every stored pixel, as the
    ``rime`` solver counts it.  ``Q`` and ``U``
    are stated in the map frame's North/East basis; they are carried into the
    frozen ``CIRS(t0)`` basis by the rotation part of the exact tangent map, as
    for point sources (:func:`~radiosim.core.polarization_transport.icrs_to_cirs_tangent_angle`),
    composed for a Galactic map with the Galactic-to-ICRS basis rotation
    (:func:`~radiosim.core.polarization_transport.icrs_to_galactic_tangent_angle`).

    Returns
    -------
    tuple
        ``(cirs (N, 3), stokes (N, n_frequencies, 4) in Jy, icrs (N, 2))``.
    """
    from radiosim.core.hybrid import component_names_for_representation
    from radiosim.core.mmode.time import installed_iers_context
    from radiosim.core.polarization_transport import (
        icrs_to_cirs_tangent_angle,
        icrs_to_galactic_tangent_angle,
        transport_linear_stokes,
    )
    from radiosim.core.sky.containers.constants import (
        BrightnessConversion,
        brightness_temp_to_flux_density,
        require_planck_temperatures,
    )
    from radiosim.core.sky.support.healpy import lazy_healpy

    empty = (
        np.zeros((0, 3), dtype=np.float64),
        np.zeros((0, context.n_frequencies, 4), dtype=np.float64),
        np.zeros((0, 2), dtype=np.float64),
    )
    sky_model = request.sky_model
    healpix = getattr(sky_model, "healpix", None)
    names = component_names_for_representation(str(request.sky_representation))
    if healpix is None or "healpix" not in names:
        return empty
    nside = int(healpix.nside)
    stored = np.asarray(healpix.pixel_indices, dtype=np.int64)
    ring = (
        np.asarray(lazy_healpy.nest2ring(nside, stored), dtype=np.int64)
        if healpix.is_nested
        else stored
    )
    order = np.argsort(ring, kind="stable")
    theta, phi = lazy_healpy.pix2ang(nside, ring[order], nest=False)
    longitude = np.asarray(phi, dtype=np.float64)
    latitude = 0.5 * math.pi - np.asarray(theta, dtype=np.float64)
    galactic = str(healpix.coordinate_frame) == "galactic"
    if galactic:
        from radiosim.core.sky.operations.frame_conversion import (
            galactic_to_icrs_matrix,
        )

        # Astropy's Galactic-to-ICRS rotation, applied to the pixel vectors.
        vectors = (
            np.stack(
                (
                    np.cos(latitude) * np.cos(longitude),
                    np.cos(latitude) * np.sin(longitude),
                    np.sin(latitude),
                ),
                axis=-1,
            )
            @ galactic_to_icrs_matrix().T
        )
        ra = np.mod(np.arctan2(vectors[:, 1], vectors[:, 0]), 2.0 * math.pi)
        dec = np.arcsin(np.clip(vectors[:, 2], -1.0, 1.0))
    else:
        ra, dec = longitude, latitude

    frequencies = np.asarray(context.frequencies_hz, dtype=np.float64)
    omega = float(healpix.pixel_solid_angle)
    conversion = BrightnessConversion(sky_model.brightness_conversion)
    if conversion is BrightnessConversion.PLANCK:
        for frequency in frequencies:
            require_planck_temperatures(
                healpix.get_map_at_frequency(float(frequency)),
                context=(
                    "m-mode solver, HEALPix Stokes I at "
                    f"{float(frequency) / 1e6:.6g} MHz"
                ),
            )
    polarized = bool(sky_model.has_polarized_healpix_maps)
    stokes = np.zeros((ring.shape[0], frequencies.size, 4), dtype=np.float64)
    for channel, frequency in enumerate(frequencies):
        maps = healpix.get_stokes_maps_at_frequency(float(frequency))
        stokes[:, channel, 0] = brightness_temp_to_flux_density(
            np.asarray(maps[0], dtype=np.float64)[order],
            float(frequency),
            omega,
            method=conversion.value,
        )
        if not polarized:
            continue
        for index, values in enumerate(maps[1:], start=1):
            if values is not None:
                stokes[:, channel, index] = brightness_temp_to_flux_density(
                    np.asarray(values, dtype=np.float64)[order],
                    float(frequency),
                    omega,
                    method=BrightnessConversion.RAYLEIGH_JEANS.value,
                )
    active = np.any(stokes != 0.0, axis=(1, 2))
    stokes, ra, dec = stokes[active], ra[active], dec[active]
    if bool(np.any(stokes[:, :, 1:3] != 0.0)):
        with installed_iers_context():
            angle = icrs_to_cirs_tangent_angle(ra, dec, frame.cirs_frame.astropy_frame)
        if galactic:
            angle = angle - icrs_to_galactic_tangent_angle(ra, dec)
        transported_q, transported_u = transport_linear_stokes(
            stokes[:, :, 1], stokes[:, :, 2], angle[:, None], xp=np
        )
        stokes[:, :, 1] = transported_q
        stokes[:, :, 2] = transported_u
    return (frame.cirs_directions(ra, dec), stokes, np.stack((ra, dec), axis=-1))


#: The four local attribution diagnostics, in their fixed order.
DIAGNOSTIC_IDS: Final[tuple[str, ...]] = (
    "quadrature",
    "l_tail",
    "m_tail",
    "combined_local",
)


def build_m1_evidence(request: SkySolveRequest) -> dict[str, Any]:
    """Return every preimage one fixture's run produces.

    The forward solve is the *same* pipeline the strategy runs -- the shared
    ``_mmode_pipeline`` body -- so the evidence cannot describe a run the solver
    never performed.  On top of it this builds the two complete
    coverage preimages: ``direct_coverage`` over every output cell of the
    authoritative frozen-direct comparison, and ``shell_coverage`` with the
    transfer-sample concatenation rows, the four diagnostic cubes' per-cell
    comparisons, and the per-field/per-signed-``m`` block diagnostics.
    """
    from radiosim.core.mmode.harmonics import (
        polarized_packed_block_table,
        scalar_packed_block_table,
    )

    solved = _mmode_pipeline(request)
    grid = solved["grid"]
    frame = solved["frame"]
    context = solved["context"]
    dimensions = solved["dimensions"]
    directions = solved["directions"]
    certificate = solved["certificate"]
    cube = solved["cube"]
    table = solved["table"]
    polarized = solved["execution_path"] == "polarized"

    def block_table(level_lmax: int, level_mmax: int) -> Any:
        if polarized:
            return polarized_packed_block_table(lmax=level_lmax, mmax=level_mmax)
        return scalar_packed_block_table(lmax=level_lmax, mmax=level_mmax)

    catalog, catalog_sha256 = _transfer_catalog(directions)
    check_table = block_table(dimensions.lcheck, dimensions.mcheck)
    # The pipeline's own split of the sky between the two transfers, and its own
    # coefficient function: point and pixel rows, with Q and U already carried
    # into the frozen ``CIRS(t0)`` expansion basis.
    check_parts = solved["build_forward_parts"](
        check_table,
        dimensions.qcheck,
        build_production_transfer(
            context=context,
            frame=frame,
            nside=dimensions.qcheck,
            table=check_table,
            horizon=False,
        ),
    )

    def synthesize(lmax: int, mmax: int) -> np.ndarray:
        level = block_table(lmax, mmax)
        return solved["synthesize_parts"](
            level,
            [
                (
                    project_packed(part_transfer, source=check_table, target=level),
                    project_packed(part_sky, source=check_table, target=level),
                )
                for part_transfer, part_sky in check_parts
            ],
        )

    operands = {
        ("diagnostic", dimensions.lmax, dimensions.mmax): synthesize(
            dimensions.lmax, dimensions.mmax
        ),
        ("diagnostic", dimensions.lcheck, dimensions.mmax): synthesize(
            dimensions.lcheck, dimensions.mmax
        ),
        ("diagnostic", dimensions.lcheck, dimensions.mcheck): synthesize(
            dimensions.lcheck, dimensions.mcheck
        ),
        ("production", dimensions.lmax, dimensions.mmax): cube,
    }
    production_id = f"production:{dimensions.quadrature_nside}"
    diagnostic_id = f"diagnostic:{dimensions.qcheck}"
    pairs = (
        (
            "quadrature",
            (diagnostic_id, dimensions.lmax, dimensions.mmax),
            (production_id, dimensions.lmax, dimensions.mmax),
        ),
        (
            "l_tail",
            (diagnostic_id, dimensions.lcheck, dimensions.mmax),
            (diagnostic_id, dimensions.lmax, dimensions.mmax),
        ),
        (
            "m_tail",
            (diagnostic_id, dimensions.lcheck, dimensions.mcheck),
            (diagnostic_id, dimensions.lcheck, dimensions.mmax),
        ),
        (
            "combined_local",
            (diagnostic_id, dimensions.lcheck, dimensions.mcheck),
            (production_id, dimensions.lmax, dimensions.mmax),
        ),
    )

    joins: list[dict[str, Any]] = []
    deltas: dict[str, np.ndarray] = {}
    for name, left, right in pairs:
        left_cube = operands[
            (
                "production" if left[0] == production_id else "diagnostic",
                left[1],
                left[2],
            )
        ]
        right_cube = operands[
            (
                "production" if right[0] == production_id else "diagnostic",
                right[1],
                right[2],
            )
        ]
        delta = left_cube - right_cube
        deltas[name] = delta
        joins.append(
            {
                "diagnostic_id": name,
                "lhs_grid_id": left[0],
                "lhs_lmax": int(left[1]),
                "lhs_mmax": int(left[2]),
                "rhs_grid_id": right[0],
                "rhs_lmax": int(right[1]),
                "rhs_mmax": int(right[2]),
                "lhs_cube_sha256": _visibility_cube_identity(left_cube),
                "rhs_cube_sha256": _visibility_cube_identity(right_cube),
                "delta_cube_sha256": _visibility_cube_identity(delta),
            }
        )

    samples, baselines, frequencies, correlations = cube.shape
    reference = certificate.frozen_gauss128
    error = certificate.frozen_enclosure_error
    upper = np.abs(cube - reference) + error
    direct_rows = [
        {
            "sample_index": sample,
            "baseline_index": baseline,
            "frequency_index": frequency,
            "correlation_index": correlation,
            "frozen_real_f64be": f64be(
                float(reference[sample, baseline, frequency, correlation].real)
            ),
            "frozen_imag_f64be": f64be(
                float(reference[sample, baseline, frequency, correlation].imag)
            ),
            "frozen_error_f64be": f64be(
                float(error[sample, baseline, frequency, correlation])
            ),
            "mmode_real_f64be": f64be(
                float(cube[sample, baseline, frequency, correlation].real)
            ),
            "mmode_imag_f64be": f64be(
                float(cube[sample, baseline, frequency, correlation].imag)
            ),
            "upper_delta_f64be": f64be(
                float(upper[sample, baseline, frequency, correlation])
            ),
        }
        for sample in range(samples)
        for baseline in range(baselines)
        for frequency in range(frequencies)
        for correlation in range(correlations)
    ]
    direct_coverage = {
        "schema_version": "radiosim.mmode-direct-output-coverage.v1",
        "input_identity_sha256": solved["input_identity_sha256"],
        "cube_shape": [samples, baselines, frequencies, correlations],
        "frozen_gauss128_cube_sha256": certificate.frozen_gauss128_cube_sha256,
        "frozen_enclosure_error_cube_sha256": (
            certificate.frozen_enclosure_error_cube_sha256
        ),
        "mmode_cube_sha256": _visibility_cube_identity(cube),
        "rows": direct_rows,
    }

    shell_rows = [
        {
            "diagnostic_id": name,
            "time_index": sample,
            "baseline_index": baseline,
            "frequency_index": frequency,
            "correlation_index": correlation,
            "absolute_delta_jy_f64be": f64be(
                float(abs(deltas[name][sample, baseline, frequency, correlation]))
            ),
        }
        for name in DIAGNOSTIC_IDS
        for sample in range(samples)
        for baseline in range(baselines)
        for frequency in range(frequencies)
        for correlation in range(correlations)
    ]
    field_rows = _field_block_rows(
        grid=grid,
        check_table=check_table,
        check_parts=check_parts,
        production_table=table,
        production_parts=solved["forward_parts"],
        dimensions=dimensions,
    )
    shell_coverage = {
        "schema_version": "radiosim.mmode-shell-coverage.v1",
        "input_identity_sha256": solved["input_identity_sha256"],
        "frame_certificate_sha256": certificate.certificate_sha256,
        "direction_ledger_sha256": certificate.row["direction_ledger_sha256"],
        "transfer_grid_catalog_sha256": catalog_sha256,
        "diagnostic_grid_joins": joins,
        "transfer_sample_rows": transfer_sample_rows(
            context=context,
            frame=frame,
            catalog=catalog,
            production_table=table,
            diagnostic_table=check_table,
        ),
        "shell_comparison_rows": shell_rows,
        "field_block_rows": field_rows,
    }
    reference_jy = 1e-6 * max(
        1.0,
        float(
            np.max(
                np.abs(operands[("diagnostic", dimensions.lcheck, dimensions.mcheck)])
            )
        ),
    )
    return {
        **solved,
        "transfer_grid_catalog": catalog,
        "transfer_grid_catalog_sha256": catalog_sha256,
        "direct_coverage": direct_coverage,
        "direct_coverage_sha256": object_digest(
            "radiosim.mmode-direct-output-coverage.v1", direct_coverage
        ),
        "shell_coverage": shell_coverage,
        "shell_coverage_sha256": object_digest(
            "radiosim.mmode-shell-coverage.v1", shell_coverage
        ),
        "diagnostic_maxima": {
            name: float(np.max(np.abs(deltas[name]))) for name in DIAGNOSTIC_IDS
        },
        "field_block_diagnostic_max_jy": max(
            (
                max(
                    decode_f64be(row[f"{name}_max_abs_jy_f64be"])
                    for name in DIAGNOSTIC_IDS
                )
                for row in field_rows
            ),
            default=0.0,
        ),
        "shell_diagnostic_reference_jy": reference_jy,
    }


def _field_block_rows(
    *,
    grid: CanonicalEraGrid,
    check_table: Any,
    check_parts: Sequence[tuple[np.ndarray, np.ndarray]],
    production_table: Any,
    production_parts: Sequence[tuple[np.ndarray, np.ndarray]],
    dimensions: Any,
) -> list[dict[str, Any]]:
    """Return the per-field, per-signed-``m`` block diagnostics.

    Every one of the four zero-extended diagnostic operands is measured *before*
    field summation, one signed-``m`` block at a time, so a cancellation between
    blocks or fields cannot hide inside a summed cube.  A block whose signed
    ``m`` lies outside an operand's retained range contributes the exact zero
    vector, which is what "zero-extended through signed ``m`` in
    ``[-mcheck, +mcheck]``" means; a null column is forbidden.

    A scalar run evaluates the ``I`` field only, so it is the one field with a
    non-zero vector, in the fixed field order's first position; a full-Stokes run
    measures all four, each from its own packed columns and carrying its own
    forward weight.
    """
    from radiosim.core.mmode.time import exposure_sinc_weights, unit_circle_turn

    samples = grid.sidereal_samples
    baselines, frequencies, correlations, _ = check_parts[0][0].shape
    weights = exposure_sinc_weights(grid, mmax=dimensions.mcheck)
    phase_by_order = {
        order: np.asarray(
            [
                unit_circle_turn(order * grid.center_turn(index))
                for index in range(samples)
            ],
            dtype=np.complex128,
        )
        for order in range(-dimensions.mcheck, dimensions.mcheck + 1)
    }
    zero = np.zeros(samples, dtype=np.complex128)

    #: The four joins as ``(left, right)`` operand descriptors,
    #: where an operand is ``(grid, lmax, mmax)`` and ``grid`` selects the
    #: retained transfer vector the block is projected from.
    joins = {
        "quadrature": (
            ("check", dimensions.lmax, dimensions.mmax),
            ("production", dimensions.lmax, dimensions.mmax),
        ),
        "l_tail": (
            ("check", dimensions.lcheck, dimensions.mmax),
            ("check", dimensions.lmax, dimensions.mmax),
        ),
        "m_tail": (
            ("check", dimensions.lcheck, dimensions.mcheck),
            ("check", dimensions.lcheck, dimensions.mmax),
        ),
        "combined_local": (
            ("check", dimensions.lcheck, dimensions.mcheck),
            ("production", dimensions.lmax, dimensions.mmax),
        ),
    }
    sources = {
        "check": (check_table, check_parts),
        "production": (production_table, production_parts),
    }

    def block_value(
        source: str,
        lmax: int,
        mmax: int,
        order: int,
        field: str,
        baseline: int,
        frequency: int,
        correlation: int,
    ) -> complex:
        """Return one operand's ``sum_l B_lm a_lm`` for one field and block."""
        table, parts = sources[source]
        if abs(order) > mmax or abs(order) > table.mmax:
            return 0j
        block = _packed_block_row(table, order, field)
        if block is None:
            return 0j
        start = int(block["value_start"])
        stop = int(block["value_stop"])
        degrees = np.arange(int(block["l_start"]), int(block["l_stop"]))
        keep = degrees <= lmax
        return sum(
            (
                complex(
                    np.sum(
                        transfer[baseline, frequency, correlation, start:stop][keep]
                        * sky[frequency, start:stop][keep]
                    )
                )
                for transfer, sky in parts
            ),
            0j,
        )

    rows: list[dict[str, Any]] = []
    for baseline in range(baselines):
        for frequency in range(frequencies):
            for correlation in range(correlations):
                for order in range(-dimensions.mcheck, dimensions.mcheck + 1):
                    weight = complex(weights[order])
                    phase = phase_by_order[order]
                    for field in FIELD_ORDER:
                        rows.append(
                            _field_block_row(
                                baseline=baseline,
                                frequency=frequency,
                                correlation=correlation,
                                field=field,
                                order=order,
                                weight=weight * SPIN_FIELD_WEIGHTS[field],
                                phase=phase,
                                zero=zero,
                                samples=samples,
                                joins=joins,
                                block_value=block_value,
                            )
                        )
    return rows


def _field_block_row(
    *,
    baseline: int,
    frequency: int,
    correlation: int,
    field: str,
    order: int,
    weight: complex,
    phase: np.ndarray,
    zero: np.ndarray,
    samples: int,
    joins: Mapping[str, Any],
    block_value: Any,
) -> dict[str, Any]:
    """Return one field/block diagnostic row and its four vectors.

    A scalar run evaluates the ``I`` field, so the three remaining fixed-order
    fields have no packed columns and contribute the exact zero time vector.
    They are recorded rather than omitted, because the ledger's row count is the
    complete ``B*F*C*4*(2*mcheck+1)`` product and a missing field would read as
    coverage that was never attempted.
    """
    row: dict[str, Any] = {
        "baseline_index": baseline,
        "frequency_index": frequency,
        "correlation_index": correlation,
        "field": field,
        "signed_m": order,
        "diagnostic_ids": list(DIAGNOSTIC_IDS),
    }
    for name in DIAGNOSTIC_IDS:
        left, right = joins[name]
        delta = block_value(
            left[0],
            left[1],
            left[2],
            order,
            field,
            baseline,
            frequency,
            correlation,
        ) - block_value(
            right[0],
            right[1],
            right[2],
            order,
            field,
            baseline,
            frequency,
            correlation,
        )
        vector = zero if delta == 0j else delta * weight * phase
        if not np.all(np.isfinite(vector)):
            raise ValueError("a field/block diagnostic vector is not finite")
        row[f"{name}_time_value_count"] = samples
        row[f"{name}_time_values_sha256"] = array_digest(
            "radiosim.mmode-field-block-diagnostic.v1",
            f"{name}_field_block_delta",
            ["time"],
            "Jy",
            vector,
            dtype="complex128-be",
        )
        row[f"{name}_max_abs_jy_f64be"] = f64be(
            float(np.max(np.abs(vector))) if vector.size else 0.0
        )
    return row


def _mmode_pipeline(request: SkySolveRequest) -> dict[str, Any]:
    """Run one full-sidereal m-mode forward solve up to its two-tier gate.

    The order is fixed: the resolved payload is validated, the exact-turn
    grid and frozen frame are resolved, the certificate is computed
    **before** any harmonic work, and the authoritative complete
    frozen-direct gate is evaluated before any result exists.  The direct point
    and HEALPix production kernels are never called from this path.

    Both public entry points share this one body: ``solve_mmode`` turns the
    result into the strategy outcome, and ``build_m1_evidence`` retains the same
    objects as the preimages.  A second, divergent pipeline would
    let the evidence describe a run the solver never performed.
    """
    from radiosim.core.mmode.harmonics import (
        polarized_packed_block_table,
        scalar_packed_block_table,
    )
    from radiosim.core.mmode.types import derive_mmode_dimensions

    grid = request.era_grid
    if not isinstance(grid, CanonicalEraGrid):
        raise ValueError(
            "an m-mode solve requires the retained CanonicalEraGrid of its "
            "obs_time.mode='full_sidereal' variant"
        )
    block = request.mmode
    if block is None:
        raise ValueError("an m-mode solve requires its resolved execution.mmode block")
    dimensions = derive_mmode_dimensions(
        lmax=int(block.lmax),
        mmax=int(block.mmax),
        quadrature_nside=int(block.quadrature_nside),
    )
    # The dense stages run on the selected backend, in blocks the declared budget
    # admits; a budget below one block is refused here, before any work.
    backend = request.backend
    _ = require_backend_complex128(str(getattr(backend, "name", "numpy")).split("-")[0])
    schedule = schedule_mmode_blocks(
        n_baselines=len(request.instrument.selected_pairs),
        n_frequencies=len(request.frequencies),
        lmax=dimensions.lmax,
        mmax=dimensions.mmax,
        quadrature_nside=dimensions.quadrature_nside,
        working_memory_bytes=int(block.working_memory_bytes),
        n_antennas=len(request.instrument.antenna_numbers),
        sidereal_samples=grid.sidereal_samples,
    )
    longitude, latitude, height = _site_geodetic(request.location)
    frame = build_frozen_frame(
        start_time=grid.start_time_iso,
        longitude_deg=longitude,
        latitude_deg=latitude,
        height_m=height,
    )
    context = _kernel_context(request, frame, grid)
    point_cirs, point_stokes, point_icrs = _resolve_point_component(
        request, frame, context, lmax=dimensions.lmax
    )
    native_cirs, native_stokes, native_icrs = _resolve_native_component(
        request, frame, context
    )
    ledger = build_direction_ledger(
        frame=frame,
        dimensions=dimensions,
        point_cirs=point_cirs,
        point_stokes=point_stokes,
        point_icrs=point_icrs,
        native_cirs=native_cirs,
        native_stokes=native_stokes,
        native_icrs=native_icrs,
    )
    source_cirs = np.concatenate((point_cirs, native_cirs), axis=0)
    pole_window, zenith_window = singular_window_extents(frame, source_cirs)
    context = replace(
        context,
        elevation_floor_sine=elevation_floor_sine(frame, source_cirs),
        mapping_order=mapping_continuation_order(
            dimensions.lmax, elevation_floor_sine(frame, source_cirs)
        ),
        pole_window=pole_window,
        zenith_window=zenith_window,
    )
    _require_term_elevations(request, context, frame, source_cirs)
    tangent_frame = _resolved_tangent_frame(request, point_stokes, native_stokes)
    polarized = _payload_is_polarized(point_stokes) or _payload_is_polarized(
        native_stokes
    )
    input_manifest, input_identity_sha256 = build_input_identity(
        request=request,
        grid=grid,
        frame=frame,
        context=context,
        dimensions=dimensions,
        directions=ledger,
        tangent_frame=tangent_frame,
    )
    certificate = build_frame_certificate(
        grid=grid,
        frame=frame,
        context=context,
        directions=ledger,
        beam_peak_ceiling=_beam_operator_ceiling(context),
        input_identity_sha256=input_identity_sha256,
        workers=int(getattr(request.worker_policy, "workers", 1)),
    )
    if not certificate.passed:
        raise MModeFrameCertificateFailed(certificate)
    # From here on every kernel is the harmonic path's.  A turbulent column is
    # not band-limited at any ``lmax``: the harmonic path takes its background,
    # and what its fluctuation adds was integrated along each source's track.
    context = background_screen_context(context)

    def block_table(level_lmax: int, level_mmax: int) -> Any:
        if polarized:
            return polarized_packed_block_table(lmax=level_lmax, mmax=level_mmax)
        return scalar_packed_block_table(lmax=level_lmax, mmax=level_mmax)

    def component_coefficients(
        level_table: Any, cirs: np.ndarray, stokes: np.ndarray
    ) -> np.ndarray:
        if polarized:
            return polarized_point_sky_coefficients(
                table=level_table,
                cirs=cirs,
                stokes_per_frequency=stokes,
                tangent_frame=MMODE_EXPANSION_TANGENT_FRAME,
            )
        return point_sky_coefficients(
            table=level_table, cirs=cirs, flux_per_frequency=stokes[:, :, 0].T
        )

    visible_rows = {
        "point": _horizon_classes(frame, point_cirs),
        "native": _horizon_classes(frame, native_cirs),
    }

    def sky_coefficients(
        level_table: Any, classes: Sequence[str] = HORIZON_CLASSES
    ) -> np.ndarray:
        # Point and pixel coefficients are added in the fixed
        # ``("point", "healpix")`` order before any ``B_lm a_lm`` product; a
        # pixel is a delta function at its centre carrying its flux density,
        # the pixel-measure sky the direct oracle sums.
        chosen = np.isin(visible_rows["point"], classes)
        total = component_coefficients(
            level_table, point_cirs[chosen], point_stokes[chosen]
        )
        # Pixels in fixed blocks of rows, so the harmonic matrix of a large map
        # (rows times packed modes) is never held whole; the sum is linear.
        native_rows = np.flatnonzero(np.isin(visible_rows["native"], classes))
        for start in range(0, native_rows.size, _NATIVE_ROW_BLOCK):
            rows = native_rows[start : start + _NATIVE_ROW_BLOCK]
            total = total + component_coefficients(
                level_table, native_cirs[rows], native_stokes[rows]
            )
        return total

    crosses = any("crossing" in classes for classes in visible_rows.values())

    def forward_parts(
        level_table: Any, nside: int, horizon_free_transfer: np.ndarray
    ) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
        # A source that stays up all day never meets the horizon factor, so it
        # takes the smooth horizon-free transfer, which equals the kernel
        # wherever it goes.  Only a source that rises or sets takes the transfer
        # with the horizon's step, and one that never rises contributes nothing.
        parts = [(horizon_free_transfer, sky_coefficients(level_table, ("up",)))]
        if crosses:
            parts.append(
                (
                    build_production_transfer(
                        context=context, frame=frame, nside=nside, table=level_table
                    ),
                    sky_coefficients(level_table, ("crossing",)),
                )
            )
        return tuple(parts)

    def synthesize_harmonic(
        level_table: Any, parts: Sequence[tuple[np.ndarray, np.ndarray]]
    ) -> np.ndarray:
        cubes = [
            contract_and_synthesize(
                grid=grid,
                table=level_table,
                transfer=part_transfer,
                sky=part_sky,
                mmax=level_table.mmax,
                backend=backend,
                schedule=schedule,
            )
            for part_transfer, part_sky in parts
        ]
        total = cubes[0]
        for cube_part in cubes[1:]:
            total = total + cube_part
        return total

    def synthesize_parts(
        level_table: Any, parts: Sequence[tuple[np.ndarray, np.ndarray]]
    ) -> np.ndarray:
        # A production cube: the harmonic sum and the turbulent fluctuation.
        total = synthesize_harmonic(level_table, parts)
        if certificate.screen_fluctuation is None:
            return total
        return total + certificate.screen_fluctuation

    table = block_table(dimensions.lmax, dimensions.mmax)
    sky = sky_coefficients(table)
    # The same pipeline with ``H === 1`` on the two quadratures: tier 1a's
    # pair, and the transfer of every source that stays above the horizon.
    horizon_free_transfer, horizon_free_qcheck_transfer = (
        build_production_transfer(
            context=context, frame=frame, nside=nside, table=table, horizon=False
        )
        for nside in (dimensions.quadrature_nside, dimensions.qcheck)
    )
    parts = forward_parts(table, dimensions.quadrature_nside, horizon_free_transfer)
    cube = synthesize_parts(table, parts)

    # Tier 1b: the production cube on the ``qcheck`` quadrature.
    shell_cube = synthesize_parts(
        table, forward_parts(table, dimensions.qcheck, horizon_free_qcheck_transfer)
    )

    # Tiers 1a and 1c judge the harmonic path alone, so their cubes and their
    # direct sum both leave a turbulent fluctuation out.
    # Tier 1a: the whole sky without the horizon, on both quadratures.
    horizon_free = synthesize_harmonic(table, ((horizon_free_transfer, sky),))
    horizon_free_qcheck = synthesize_harmonic(
        table, ((horizon_free_qcheck_transfer, sky),)
    )

    # Tier 1c: the same ablation at the reserved ``(lcheck, mcheck)`` on the
    # ``qcheck`` quadrature, and the exact horizon-free direct sum it and the
    # ``lmax`` cube above are measured against.  The 64-node sum bounds the
    # 128-node sum's own time quadrature.
    check_table = block_table(dimensions.lcheck, dimensions.mcheck)
    horizon_free_check = synthesize_harmonic(
        check_table,
        (
            (
                build_production_transfer(
                    context=context,
                    frame=frame,
                    nside=dimensions.qcheck,
                    table=check_table,
                    horizon=False,
                ),
                sky_coefficients(check_table),
            ),
        ),
    )
    horizon_free_exact = horizon_free_direct_cube(
        grid=grid, frame=frame, context=context, directions=ledger, order=128
    )
    horizon_free_direct_quadrature = float(
        np.max(
            np.abs(
                horizon_free_exact
                - horizon_free_direct_cube(
                    grid=grid, frame=frame, context=context, directions=ledger, order=64
                )
            )
        )
    )

    # Tier 2: the convergence levels are exact block-table projections of the
    # retained vectors -- each level is paired with ``min(mmax, level)``
    # and the production quadrature -- never re-transforms.
    quarter_level = max(2, dimensions.lmax // 4)
    half_level = max(quarter_level + 1, dimensions.lmax // 2)
    level_deficits: list[float] = []
    for level in (quarter_level, half_level):
        level_table = block_table(level, min(dimensions.mmax, level))
        level_cube = synthesize_parts(
            level_table,
            [
                (
                    project_packed(part_transfer, source=table, target=level_table),
                    project_packed(part_sky, source=table, target=level_table),
                )
                for part_transfer, part_sky in parts
            ],
        )
        level_deficits.append(
            float(
                np.max(
                    np.abs(level_cube - certificate.frozen_gauss128)
                    + certificate.frozen_enclosure_error
                )
            )
        )

    gate = evaluate_two_tier_gate(
        mmode_cube=cube,
        horizon_free_cube=horizon_free,
        horizon_free_qcheck_cube=horizon_free_qcheck,
        quadrature_shell_cube=shell_cube,
        frozen_gauss128=certificate.frozen_gauss128,
        frozen_enclosure_error=certificate.frozen_enclosure_error,
        operational_gauss128=certificate.operational_gauss128,
        operational_enclosure_error=certificate.operational_enclosure_error,
        deficit_max_quarter_jy=level_deficits[0],
        deficit_max_half_jy=level_deficits[1],
        horizon_free_check_cube=horizon_free_check,
        horizon_free_direct=horizon_free_exact,
        horizon_free_direct_quadrature_jy=horizon_free_direct_quadrature,
        truncation_lmax=dimensions.lmax,
        truncation_lcheck=dimensions.lcheck,
        deficit_tolerance=(
            None
            if block.deficit_tolerance == "recorded_only"
            else float(block.deficit_tolerance)
        ),
        tolerance_reference=TOLERANCE_REFERENCE,
        tier_one_policy=TIER_ONE_POLICY,
    )
    return {
        "grid": grid,
        "frame": frame,
        "context": context,
        "dimensions": dimensions,
        "directions": ledger,
        "table": table,
        "forward_parts": parts,
        "build_forward_parts": forward_parts,
        "synthesize_parts": synthesize_parts,
        "sky": sky,
        "cube": cube,
        "shell_cube": shell_cube,
        "horizon_free": horizon_free,
        "horizon_free_qcheck": horizon_free_qcheck,
        "horizon_free_check": horizon_free_check,
        "horizon_free_direct": horizon_free_exact,
        "certificate": certificate,
        "gate": gate,
        "input_identity_manifest": input_manifest,
        "input_identity_sha256": input_identity_sha256,
        "point_cirs": point_cirs,
        # The *untransported* catalogue coordinates, retained beside
        # the transported directions so the omitted-tangent-transport
        # non-vacuity control can be measured against the same run rather than
        # against a second, differently configured one.
        "point_icrs": point_icrs,
        "point_stokes": point_stokes,
        "native_cirs": native_cirs,
        "native_icrs": native_icrs,
        "native_stokes": native_stokes,
        "tangent_polarization_frame": tangent_frame,
        "sky_coefficients": sky_coefficients,
        "execution_path": "polarized" if polarized else "scalar",
        "deficit_max_quarter_jy": level_deficits[0],
        "deficit_max_half_jy": level_deficits[1],
        "quarter_level": quarter_level,
        "half_level": half_level,
    }


#: What the horizon does to a source over the turn, in the frozen frame.
HORIZON_CLASSES: Final[tuple[str, ...]] = ("up", "crossing", "down")


def _horizon_classes(frame: FrozenFrame, cirs: np.ndarray) -> np.ndarray:
    """Return each direction's entry of :data:`HORIZON_CLASSES`.

    The frame certificate has compared every source's frozen horizon roots with
    the operational ones before this is used, so a source that only one model
    puts across the horizon never gets here.
    """
    if np.size(cirs) == 0:
        return np.zeros(0, dtype="<U8")
    lowest, highest = _sky_elevation_range(frame, cirs)
    return np.where(
        lowest > 0.0, "up", np.where(highest > 0.0, "crossing", "down")
    ).astype("<U8")


#: Pixel rows per block of the HEALPix sky-coefficient sum.
_NATIVE_ROW_BLOCK: Final = 1024


def _payload_is_polarized(point_stokes: np.ndarray) -> bool:
    """Return whether a resolved payload has any non-zero ``Q``, ``U`` or ``V``.

    This selects the ``execution_path``.  ``V`` counts here although it
    does not trigger the tangent-frame requirement -- ``V`` is a
    spin-0 field with no tangent-basis dependence, but it is still a polarized
    contribution that the ``I``-only forward product would drop.
    """
    stokes = np.asarray(point_stokes, dtype=np.float64)
    if stokes.size == 0:
        return False
    polarized = stokes[:, :, 1:]
    finite = polarized[np.isfinite(polarized)]
    return bool(finite.size) and bool(np.any(finite != 0.0))


def _resolved_tangent_frame(
    request: SkySolveRequest,
    point_stokes: np.ndarray,
    native_stokes: np.ndarray | None = None,
) -> Any:
    """Return the ``tangent_polarization_frame`` value for one run.

    Every point or HEALPix payload with non-zero ``Q`` or ``U`` must carry the
    six-key block, and an ``I``/``V``-only payload may omit the tangent block, so
    the value is read from the *resolved* payload rather
    than from the document: a source may declare a frame it does not need, and a
    run's snapshot should describe the sky it actually integrated.

    ``coordinate_frame`` is ``icrs``: it records the basis the catalogue states
    Q and U in.  The harmonic expansion itself is performed in the frozen
    ``CIRS(t0)`` frame, a different basis: :func:`_resolve_point_component`
    rotates every direction's Q and U from ICRS into it before any spin
    expansion.  The remaining five keys are the fixed canonical literals; a
    document may declare the HEALPix/CMB ``north_through_west`` *source*
    convention, but what is stored, integrated and recorded here is always the
    IAU one.

    A HEALPix map states ``Q`` and ``U`` in its own ``coordinate_frame``
    (``icrs`` or ``galactic``).  The record names one frame: the point
    component's when it carries linear polarization, otherwise the map's.
    Each component's own frame is in the input identity's sky-component rows.
    """
    from radiosim.core.sky.containers import TangentPolarizationFrame

    if _carries_linear(point_stokes):
        return TangentPolarizationFrame.canonical("icrs").as_mapping()
    if native_stokes is not None and _carries_linear(native_stokes):
        healpix = getattr(request.sky_model, "healpix", None)
        name = "icrs" if healpix is None else str(healpix.coordinate_frame)
        return TangentPolarizationFrame.canonical(name).as_mapping()
    return MMODE_TANGENT_FRAME_M1


def _carries_linear(stokes: np.ndarray) -> bool:
    """Return whether a resolved payload has any finite non-zero ``Q`` or ``U``."""
    values = np.asarray(stokes, dtype=np.float64)
    if values.size == 0:
        return False
    linear = values[:, :, 1:3]
    finite = linear[np.isfinite(linear)]
    return bool(finite.size) and bool(np.any(finite != 0.0))


#: The exact ``mmode_public_jones`` code and message: a Jones term whose
#: stationarity in the frozen frame this solver has no rule for.
MMODE_PUBLIC_JONES_CODE: Final = "mmode_public_jones"
MMODE_PUBLIC_JONES_MESSAGE: Final = (
    "execution.simulator='mmode' has no stationarity rule for this Jones term; "
    "use execution.simulator='rime' or remove the term."
)

#: The exact ``mmode_static_gain`` message at the run stage.
MMODE_STATIC_GAIN_CODE: Final = "mmode_static_gain"
MMODE_STATIC_GAIN_MESSAGE: Final = (
    "execution.simulator='mmode' requires a gain that is constant in time: a "
    "time-varying gain multiplies the visibilities of one sample only and has "
    "no transfer function; use execution.simulator='rime'."
)

#: The exact ``mmode_time_smearing`` message at the run stage.
MMODE_TIME_SMEARING_CODE: Final = "mmode_time_smearing"
MMODE_TIME_SMEARING_MESSAGE: Final = (
    "execution.simulator='mmode' integrates each exposure exactly; "
    "jones.Q.time_smearing must be false, and bandwidth_smearing may stay true."
)

#: The exact ``mmode_ionosphere_drift`` code and message.
MMODE_IONOSPHERE_DRIFT_CODE: Final = "mmode_ionosphere_drift"
MMODE_IONOSPHERE_DRIFT_MESSAGE: Final = (
    "execution.simulator='mmode' requires an ionospheric screen fixed to the "
    "ground; a screen that drifts over the array has no transfer function. "
    "Remove jones.Z.tec.drift or use execution.simulator='rime'."
)

#: The exact ``mmode_ionosphere_ionex`` code and message.
MMODE_IONOSPHERE_IONEX_CODE: Final = "mmode_ionosphere_ionex"
MMODE_IONOSPHERE_IONEX_MESSAGE: Final = (
    "execution.simulator='mmode' requires an ionosphere that is constant in "
    "time; these IONEX maps differ between epochs or are rotated with the Sun. "
    "Use execution.simulator='rime'."
)

#: The exact ``mmode_ionosphere_field_epoch`` code and message.
MMODE_IONOSPHERE_FIELD_EPOCH_CODE: Final = "mmode_ionosphere_field_epoch"
MMODE_IONOSPHERE_FIELD_EPOCH_MESSAGE: Final = (
    "execution.simulator='mmode' requires a geomagnetic field that is constant "
    "in time; jones.Z.faraday_from_tec.field_epoch kind 'observation_time' reads "
    "the field at each sample's date. Use kind 'fixed' with a decimal_year, or "
    "execution.simulator='rime'."
)

#: The exact ``mmode_troposphere_horizon`` code and message.
MMODE_TROPOSPHERE_HORIZON_CODE: Final = "mmode_troposphere_horizon"
MMODE_TROPOSPHERE_HORIZON_MESSAGE: Final = (
    "execution.simulator='mmode' supports jones.T only for a sky that stays "
    "above the horizon: a source here sets or comes within about 0.1 degrees of "
    "the horizon, where the mapping function diverges and its harmonic "
    "expansion does not converge; use execution.simulator='rime' or a "
    "circumpolar sky."
)


def _jones_stationarity_issues(jones: Any) -> list[Any]:
    """Return one issue per configured Jones term that is not stationary.

    The transfer of one baseline is the kernel at one instant: a rotation of
    the sky by ``alpha`` multiplies its order-``m`` coefficients by
    ``exp(i m alpha)`` only if nothing but the sky moves.  So a term is accepted
    when it is fixed to the antennas or to the ground over the run, and every
    kind is decided by its resolved object:

    * ``B``, ``Rc``, ``Kd``, ``X``, ``D``, ``M``: static by construction.
    * ``G``: no varying time model, no fluctuation process, no table with a
      time axis.
    * ``Q``: the bandwidth envelope.  The time envelope is refused, because the
      exposure average is already exact.
    * ``T``: every kind.  Niell's hydrostatic mapping has an annual term, which
      is evaluated at the run's first sample; the frame certificate compares
      that with the season of each exposure.
    * ``Z``: ``constant``, ``gradient`` and ``turbulent`` screens without a
      drift; IONEX maps only where every map of the file is the same and is not
      rotated with the Sun; a field-derived rotation measure only with a fixed
      field epoch.  A turbulent screen's fluctuation does not go through the
      transfer (:class:`ScreenQuadrature`).

    A term of any other class is refused: the list names what is accepted.
    """
    from radiosim.core.jones.bandpass import BandpassJones
    from radiosim.core.jones.baseline_errors import (
        BaselineMultiplicativeJones,
        SmearingFactorJones,
    )
    from radiosim.core.jones.crosshand import CrosshandJones
    from radiosim.core.jones.delay import CableReflectionJones, DelayJones
    from radiosim.core.jones.gain import GainJones
    from radiosim.core.jones.ionosphere import IonosphereJones
    from radiosim.core.jones.polarization_leakage import PolarizationLeakageJones
    from radiosim.core.jones.troposphere import TroposphereJones
    from radiosim.io.config import ConfigIssue

    static = (
        BandpassJones,
        CableReflectionJones,
        DelayJones,
        CrosshandJones,
        PolarizationLeakageJones,
    )
    issues: list[Any] = []
    for term in (*jones.chain_terms, *jones.baseline_terms):
        kind: type = term.__class__
        if kind is GainJones:
            table = term.table
            varying = [
                field
                for field, varies in (
                    ("fluctuation", term.fluctuation is not None),
                    ("table", table is not None and table.has_time_axis),
                )
                if varies
            ]
            if term.is_time_dependent and not varying:
                varying = ["time_model"]
            issues.extend(
                ConfigIssue(
                    f"jones.G.{field}",
                    MMODE_STATIC_GAIN_CODE,
                    MMODE_STATIC_GAIN_MESSAGE,
                    stage="unsupported",
                )
                for field in varying
            )
        elif kind is IonosphereJones:
            issues.extend(_ionosphere_stationarity_issues(term))
        elif kind is SmearingFactorJones:
            if term.time_smearing:
                issues.append(
                    ConfigIssue(
                        "jones.Q.time_smearing",
                        MMODE_TIME_SMEARING_CODE,
                        MMODE_TIME_SMEARING_MESSAGE,
                        stage="unsupported",
                    )
                )
        elif kind is TroposphereJones or kind is BaselineMultiplicativeJones:
            continue
        elif kind not in static or term.is_time_dependent:
            issues.append(
                ConfigIssue(
                    f"jones.{term.name}",
                    MMODE_PUBLIC_JONES_CODE,
                    MMODE_PUBLIC_JONES_MESSAGE,
                    stage="unsupported",
                )
            )
    return issues


def _ionosphere_stationarity_issues(term: Any) -> list[Any]:
    """Return the issues of a ``Z`` that changes with time."""
    from radiosim.core.jones.ionex import ResolvedIonexTecModel
    from radiosim.io.config import ConfigIssue

    issues: list[Any] = []
    model = term.tec_model
    if type(model) is ResolvedIonexTecModel:
        maps = np.asarray(model.ionex.tec_tecu, dtype=np.float64)
        constant = model.time_interpolation in ("nearest", "linear") and all(
            np.array_equal(maps[0], later, equal_nan=True) for later in maps[1:]
        )
        if not constant:
            issues.append(
                ConfigIssue(
                    "jones.Z.tec",
                    MMODE_IONOSPHERE_IONEX_CODE,
                    MMODE_IONOSPHERE_IONEX_MESSAGE,
                    stage="unsupported",
                )
            )
    if getattr(model, "drift", None) is not None:
        issues.append(
            ConfigIssue(
                "jones.Z.tec.drift",
                MMODE_IONOSPHERE_DRIFT_CODE,
                MMODE_IONOSPHERE_DRIFT_MESSAGE,
                stage="unsupported",
            )
        )
    field = term.geomagnetic_faraday
    if field is not None and field.as_config()["field_epoch"] == "observation_time":
        issues.append(
            ConfigIssue(
                "jones.Z.faraday_from_tec.field_epoch",
                MMODE_IONOSPHERE_FIELD_EPOCH_CODE,
                MMODE_IONOSPHERE_FIELD_EPOCH_MESSAGE,
                stage="unsupported",
            )
        )
    return issues


def _rejects_public_capability(request: SkySolveRequest) -> list[Any]:
    """Return the issues this request must be refused with, if any.

    The public kernel consumes point, Gaussian, HEALPix and hybrid skies with
    every point spectrum the ``rime`` solver evaluates, scalar and full-efield
    beams with pointing offsets and native-feed squint, the three receptor
    frames, the solver-owned receptor transforms, and every optional Jones term
    that is stationary in the frozen frame.  The others are refused here, before
    building the frame or entering any numerical work
    (:func:`_jones_stationarity_issues`).  The internal direct oracle shares the
    kernel and the resolved sky, so its agreement cannot detect inputs omitted
    by both paths.
    """
    return _jones_stationarity_issues(request.jones)


def solve_mmode(request: SkySolveRequest) -> SkySolveOutcome:
    """Solve one full-sidereal m-mode run and return the strategy outcome.

    Public-capability rejections run first, before any solver work: a Jones term
    that is not stationary in the frozen frame is refused with a typed issue
    instead of being omitted from the calculation. The two-tier gate is then
    authoritative and runs before any result or output path is created, so a
    failing gate raises instead of returning a cube.

    Every cube the gate compares, the published one included, takes its per-``m``
    products and its time synthesis from the request's backend; everything else
    runs in NumPy on the host.
    """
    from radiosim.io.config_resolution import UnsupportedConfigError
    from radiosim.simulator.base import SkySolveOutcome as Outcome

    unsupported = _rejects_public_capability(request)
    if unsupported:
        raise UnsupportedConfigError(unsupported)

    solved = _mmode_pipeline(request)
    gate = solved["gate"]
    if not gate.pass_:
        context = solved["context"]
        raise MModeTruncationGateFailed(
            gate,
            troposphere_elevation_deg=(
                math.degrees(
                    math.asin(context.elevation_floor_sine + ELEVATION_FLOOR_MARGIN)
                )
                if any(term.name == "T" for term in context.sky_terms)
                else None
            ),
        )

    grid = solved["grid"]
    dimensions = solved["dimensions"]
    certificate = solved["certificate"]
    cube = solved["cube"]
    # One element per catalogue source -- a Gaussian is one source however many
    # quadrature directions integrate it -- and per stored HEALPix pixel, in the
    # fixed component order of the representation, as the ``rime`` solver
    # counts them.
    from radiosim.core.hybrid import component_names_for_representation

    components = component_names_for_representation(str(request.sky_representation))
    arrays = request.source_arrays
    healpix = getattr(request.sky_model, "healpix", None)
    counts = {
        "point": 0 if arrays is None else int(np.asarray(arrays["ra_rad"]).shape[0]),
        "healpix": 0 if healpix is None else int(healpix.n_pixels),
    }
    element_counts = tuple(counts[name] for name in components)
    execution_path = str(solved["execution_path"])
    snapshot = MModeSolverSnapshot(
        input_identity_sha256=solved["input_identity_sha256"],
        tangent_polarization_frame=solved["tangent_polarization_frame"],
        sky_representation=str(request.sky_representation),
        execution_path=execution_path,
        components=components,
        component_element_counts=element_counts,
        sidereal_samples=grid.sidereal_samples,
        lmax=dimensions.lmax,
        mmax=dimensions.mmax,
        quadrature_nside=dimensions.quadrature_nside,
        iers_table_sha256=solved["frame"].iers_table_sha256,
        frame_certificate_sha256=certificate.certificate_sha256,
        direct_gate=gate,
        frozen_gauss128_cube_sha256=certificate.frozen_gauss128_cube_sha256,
        frozen_enclosure_error_cube_sha256=(
            certificate.frozen_enclosure_error_cube_sha256
        ),
    )
    receptor = cube.reshape(*cube.shape[:3], 2, 2)
    return Outcome(
        receptor_visibilities=request.backend.asarray(receptor),
        components=components,
        component_element_counts=element_counts,
        execution_path="polarized" if execution_path == "polarized" else "scalar",
        component_seconds=(0.0,) * len(components),
        solver_record=snapshot,
    )


# ---------------------------------------------------------------------------
# Forward per-``m`` product
# ---------------------------------------------------------------------------


#: The forward per-``m`` product weights.  The two one-half factors on
#: the spin terms are a theorem, not a normalization choice: substituting a
#: delta sky's coefficients and using
#: ``sum_lm _{s}Y_lm(n) conj(_{s}Y_lm(n_s)) -> delta(n - n_s)`` collapses the
#: pair to exactly ``K^Q Q_H + K^U U_H``.  Dropping either factor doubles that
#: contribution.
SPIN_FIELD_WEIGHTS: Final[Mapping[str, float]] = MappingProxyType(
    {"I": 1.0, "+2": 0.5, "-2": 0.5, "V": 1.0}
)


def forward_per_m_product(
    *,
    transfer_block: np.ndarray,
    sky_block: np.ndarray,
    field_order: Sequence[str] = FIELD_ORDER,
    backend: Any = None,
) -> Any:
    r"""Evaluate the forward per-``m`` contraction.

    .. math::

        v_{pqfc,m}=\sum_l\Bigl[B^I a^I+\tfrac12B^{(+2)}a^{(+2)}
        +\tfrac12B^{(-2)}a^{(-2)}+B^V a^V\Bigr].

    "Per-``m`` solve" means exactly this forward matrix-vector contraction;
    the m-mode solver does not expose Shaw's map-making pseudo-inverse or solve for a
    sky.  The field axis is the leading axis of both operands and the packed
    axis is the last; any axes between them broadcast.

    Examples
    --------
    >>> import numpy as np
    >>> transfer = np.ones((4, 2), dtype=np.complex128)
    >>> sky = np.ones((4, 2), dtype=np.complex128)
    >>> complex(forward_per_m_product(transfer_block=transfer, sky_block=sky))
    (6+0j)
    """
    fields = tuple(str(name) for name in field_order)
    if set(fields) != set(SPIN_FIELD_WEIGHTS):
        raise ValueError("the forward product covers exactly the four science fields")
    resolved = backend if backend is not None else _numpy_backend()
    transfer = resolved.asarray(transfer_block)
    sky = resolved.asarray(sky_block)
    total: Any = None
    for index, name in enumerate(fields):
        contribution = resolved.xp.sum(transfer[index] * sky[index], axis=-1)
        scaled = contribution * SPIN_FIELD_WEIGHTS[name]
        total = scaled if total is None else resolved.add(total, scaled)
    return total


def _numpy_backend() -> Any:
    """Return the NumPy reference backend, which is normative."""
    from radiosim.backends import get_backend

    return get_backend("numpy")


# ---------------------------------------------------------------------------
# Backend routing for the dense stages
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class BackendComplex128Resolution:
    """The resolved dense-work precision of one backend."""

    backend: str
    dtype_name: str
    x64_enabled: bool


def require_backend_complex128(
    backend: str, *, x64_enabled: bool | None = None
) -> BackendComplex128Resolution:
    """Resolve complex128 dense work on one backend, or fail explicitly.

    Complex128 JAX requires x64 and fails explicitly if unavailable.  The failure has to be explicit because the silent
    alternative -- demoting to complex64 -- would substitute the separately
    named low-precision contract for the complex128 acceptance row without any
    record that it happened.
    """
    name = str(backend)
    if name != "jax":
        return BackendComplex128Resolution(
            backend=name, dtype_name="complex128", x64_enabled=True
        )
    if x64_enabled is None:
        import jax

        x64_enabled = bool(jax.config.jax_enable_x64)
    if not x64_enabled:
        raise RuntimeError(
            "complex128 m-mode dense work on JAX requires x64; enable "
            "jax_enable_x64 rather than demoting to the separately named "
            "complex64 row"
        )
    return BackendComplex128Resolution(
        backend=name, dtype_name="complex128", x64_enabled=True
    )


#: The dense leaves, one per compile scope and stage.  The *uncompiled*
#: function is shared and compiled again by each caller's backend, so the
#: executables are shared (a compiler keys them on the function's identity) and
#: every call is counted by the backend that made it (``compilation_used``).
_DENSE_LEAVES: dict[tuple[Any, str], Any] = {}

#: How often this process has traced a dense leaf for a compiler.
_dense_traces: int = 0


def dense_traces() -> int:
    """Return how often this process has traced a dense leaf for a compiler.

    A leaf's Python body runs only while it is traced, once per new combination
    of operand shapes and dtypes; take the difference of two readings.
    """
    return _dense_traces


def _dense_block_leaf(backend: Any) -> Any:
    """Return the compiled per-``m`` block contraction of ``backend``'s scope.

    ``(transfer (B, F, C, X, P), sky (F, X, P)) -> (B, F, C)``: the products of
    :func:`forward_per_m_product` for every channel of the block at once, the
    four fields added in ``FIELD_ORDER``.  The compiler may order each sum
    differently from NumPy, so its results are held to a tolerance, not to bits.
    """
    key = (backend.compile_scope, "block")
    leaf = _DENSE_LEAVES.get(key)
    if leaf is not None:
        return backend.compile(leaf)
    xp = backend.xp

    def block(transfer: Any, sky: Any) -> Any:
        global _dense_traces
        _dense_traces += 1
        total: Any = None
        for index, name in enumerate(FIELD_ORDER):
            contribution = xp.sum(
                transfer[:, :, :, index, :] * sky[None, :, None, index, :], axis=-1
            )
            scaled = contribution * SPIN_FIELD_WEIGHTS[name]
            total = scaled if total is None else total + scaled
        return total

    return backend.compile(_DENSE_LEAVES.setdefault(key, block))


def _dense_synthesis_leaf(backend: Any) -> Any:
    """Return the compiled exposure synthesis ``sum_m w_m v_m e^{+i 2 pi m u_k}``."""
    key = (backend.compile_scope, "synthesis")
    leaf = _DENSE_LEAVES.get(key)
    if leaf is not None:
        return backend.compile(leaf)
    xp = backend.xp

    def synthesis(weighted: Any, kernel: Any) -> Any:
        global _dense_traces
        _dense_traces += 1
        return xp.einsum("bfcm,km->kbfc", weighted, kernel)

    return backend.compile(_DENSE_LEAVES.setdefault(key, synthesis))


def contract_per_m_block(
    *,
    transfer_block: np.ndarray,
    sky_block: np.ndarray,
    field_order: Sequence[str] = FIELD_ORDER,
    backend: Any = None,
    workers: int = 1,
    accumulation_dtype: str = "complex128",
) -> np.ndarray:
    """Contract one dense per-``m`` block, optionally on a non-NumPy backend.

    JAX and Dask are admitted for exactly this stage and the time synthesis;
    every other stage is host-side NumPy work.  :func:`contract_and_synthesize`
    calls it for every cube of a solve.  ``workers`` owns independent
    frequency-block construction and is clamped to the frequency count, and the
    blocks are assembled in canonical frequency order, so one worker and many
    workers return **bit-identical** results rather than merely tolerant ones.

    On a backend whose ``supports_compilation`` is ``True`` the whole block is
    one call of a compiled leaf (:func:`_dense_block_leaf`), shared by every
    solve in the backend's compile scope; NumPy and Dask take the per-channel
    route below, which is the reference.

    The transfer block is ``(baseline, frequency, correlation, field, packed)``
    and the sky block ``(frequency, field, packed)``.
    """
    resolved = backend if backend is not None else _numpy_backend()
    _ = require_backend_complex128(getattr(resolved, "name", "numpy").split("-")[0])
    transfer = np.asarray(transfer_block)
    sky = np.asarray(sky_block)
    if transfer.ndim != 5 or sky.ndim != 3:
        raise ValueError(
            "contract_per_m_block takes a (B,F,C,X,P) transfer and an (F,X,P) sky"
        )
    if transfer.shape[1] != sky.shape[0] or transfer.shape[3:] != sky.shape[1:]:
        raise ValueError("the transfer and sky blocks disagree on F, X or P")

    dtype = np.complex64 if accumulation_dtype == "complex64" else np.complex128
    frequencies = int(transfer.shape[1])
    clamped = max(1, min(int(workers), frequencies))
    del clamped  # the schedule is canonical-order, so the count cannot change it

    fields = tuple(str(name) for name in field_order)
    if resolved.supports_compilation and fields == FIELD_ORDER:
        leaf = _dense_block_leaf(resolved)
        contracted = leaf(
            resolved.asarray(transfer.astype(dtype)),
            resolved.asarray(sky.astype(dtype)),
        )
        return np.asarray(resolved.to_numpy(contracted), dtype=dtype)
    blocks = []
    for frequency in range(frequencies):
        transfer_slice = resolved.asarray(
            np.moveaxis(transfer[:, frequency], 2, 0).astype(dtype)
        )
        sky_slice = resolved.asarray(sky[frequency].astype(dtype))
        blocks.append(
            forward_per_m_product(
                transfer_block=transfer_slice,
                sky_block=sky_slice[:, None, None, :],
                field_order=fields,
                backend=resolved,
            )
        )
    stacked = resolved.stack(blocks, axis=1)
    return np.asarray(resolved.to_numpy(stacked), dtype=dtype)


def _exact_turn(value: str | Fraction | int) -> Fraction:
    """Return one ERA turn as an exact rational.

    The synthesis consumes the retained exact turns directly and never
    regenerates topology "from ``k``, ``N``, radians, or
    ``tau``".  A caller may spell a turn as a :class:`~fractions.Fraction`, an
    integer, or a ``p/q`` string; the value is exact either way, and the
    canonical normalized spelling governs *retained record*
    bytes rather than this argument.
    """
    if isinstance(value, Fraction):
        return value
    if isinstance(value, int):
        return Fraction(value)
    return Fraction(str(value))


def synthesize_time_series(
    *,
    mode_cube: np.ndarray,
    era_turns: Sequence[str | Fraction],
    exposure_width_turn: str | Fraction | None = None,
    backend: Any = None,
) -> np.ndarray:
    r"""Synthesize the time-domain cube from retained ``m`` modes.

    The exposure-averaged synthesis is

    .. math:: \bar V_k=\sum_{m=-m_{max}}^{m_{max}}w_m v_m e^{+i2\pi m u_k},

    with ``w_m = sinc(pi m Delta_u)`` the fixed ERA exposure top hat -- "a
    diagonal ``w_m`` factor, not a spectral taper".  Every ``u_k`` and
    ``Delta_u`` is the retained exact rational from the same
    ``CanonicalEraGrid``: the synthesis consumes those turns directly and never
    regenerates topology from ``k``, ``N``, radians, or ``tau``.
    """
    resolved = backend if backend is not None else _numpy_backend()
    modes = np.asarray(mode_cube, dtype=np.complex128)
    if modes.ndim != 4:
        raise ValueError("the mode cube is (baseline, frequency, correlation, m)")
    signed = int(modes.shape[3])
    if signed % 2 != 1:
        raise ValueError("the signed-m axis has an odd cardinality 2*mmax+1")
    mmax = (signed - 1) // 2
    turns = [_exact_turn(turn) for turn in era_turns]
    samples = len(turns)
    if samples < 2 * mmax + 1:
        raise ValueError("N >= 2*mmax+1 is mandatory for the retained modes")

    from radiosim.core.mmode.time import unit_circle_turn

    orders = range(-mmax, mmax + 1)
    window = np.ones(signed, dtype=np.float64)
    if exposure_width_turn is not None:
        width = _exact_turn(exposure_width_turn)
        for index, order in enumerate(orders):
            if order:
                # ``sin(pi m Delta_u)`` is the imaginary part of half that turn.
                window[index] = unit_circle_turn(order * width / 2).imag / (
                    math.pi * float(order * width)
                )

    # ``exp(+i 2 pi m u_k)`` from the exact rational turn, through the one
    # argument-reduced unit-circle kernel rather than a regenerated radian array.
    phases = np.asarray(
        [[unit_circle_turn(order * turn) for order in orders] for turn in turns],
        dtype=np.complex128,
    )
    weighted = resolved.asarray(modes * window[None, None, None, :])
    kernel = resolved.asarray(phases)
    if resolved.supports_compilation:
        contracted = _dense_synthesis_leaf(resolved)(weighted, kernel)
    else:
        contracted = resolved.xp.einsum("bfcm,km->kbfc", weighted, kernel)
    return np.asarray(resolved.to_numpy(contracted), dtype=np.complex128)


# ---------------------------------------------------------------------------
# Memory estimate and deterministic block schedule
# ---------------------------------------------------------------------------


#: The domain for the retained schedule digest.
SCHEDULE_DIGEST_DOMAIN: Final = "radiosim.sci004.block-schedule.v1"

#: The seven separately reported estimate components, in its own order.
MEMORY_COMPONENTS: Final[tuple[str, ...]] = (
    "canonical_sky_coefficients",
    "quadrature_directions_weights_and_jones",
    "per_antenna_harmonic_cache",
    "largest_baseline_transfer_block",
    "retained_mmode_visibilities",
    "time_domain_output_and_synthesis",
    "backend_native_allocations",
)

_COMPLEX128_BYTES: Final[int] = 16
_FLOAT64_BYTES: Final[int] = 8


def _packed_widths(lmax: int, mmax: int) -> list[int]:
    """Return the packed width of each signed-``m`` block, ascending in ``m``."""
    from radiosim.core.mmode.harmonics import polarized_packed_block_table

    table = polarized_packed_block_table(lmax=int(lmax), mmax=int(mmax))
    widths = [0] * (2 * int(mmax) + 1)
    for row in table.block_rows:
        widths[int(row["m"]) + int(mmax)] += int(row["value_stop"]) - int(
            row["value_start"]
        )
    return widths


@dataclass(frozen=True, slots=True)
class MModeMemoryEstimate:
    """The component-by-component m-mode memory estimate."""

    components: Mapping[str, int]
    logical_dimensions: Mapping[str, int]
    scheduled_dimensions: Mapping[str, int]
    one_block_minimum_bytes: int
    complete_baseline_transfer_bytes: int
    working_memory_bytes: int

    @property
    def total_bytes(self) -> int:
        """Return the summed host estimate across the seven components."""
        return int(sum(self.components.values()))

    def as_mapping(self) -> dict[str, Any]:
        """Return a plain mapping for provenance."""
        return {
            "components": dict(self.components),
            "logical_dimensions": dict(self.logical_dimensions),
            "scheduled_dimensions": dict(self.scheduled_dimensions),
            "one_block_minimum_bytes": int(self.one_block_minimum_bytes),
            "complete_baseline_transfer_bytes": int(
                self.complete_baseline_transfer_bytes
            ),
            "working_memory_bytes": int(self.working_memory_bytes),
        }


@dataclass(frozen=True, slots=True)
class MModeBlockSchedule:
    """The ``resolved_block_dimensions`` for one resolved run."""

    frequency_block_max: int
    signed_m_block_max: int
    baseline_block_max: int
    packed_value_block_max: int
    schedule_rows: tuple[Mapping[str, int], ...]
    schedule_sha256: str

    @property
    def scheduled_block_count(self) -> int:
        """Return the non-empty schedule length."""
        return len(self.schedule_rows)

    def as_mapping(self) -> dict[str, Any]:
        """Return the exact ordered key set."""
        return {
            "frequency_block_max": int(self.frequency_block_max),
            "signed_m_block_max": int(self.signed_m_block_max),
            "baseline_block_max": int(self.baseline_block_max),
            "packed_value_block_max": int(self.packed_value_block_max),
            "scheduled_block_count": int(self.scheduled_block_count),
            "schedule_rows": [dict(row) for row in self.schedule_rows],
            "schedule_sha256": self.schedule_sha256,
        }


def _fixed_component_bytes(
    *,
    n_baselines: int,
    n_frequencies: int,
    n_antennas: int,
    sidereal_samples: int,
    packed_total: int,
    scalar_packed_total: int,
    signed_m: int,
    n_directions: int,
) -> dict[str, int]:
    """Return the six budget components that do not depend on the block size."""
    return {
        "canonical_sky_coefficients": n_frequencies * packed_total * _COMPLEX128_BYTES,
        # Directions and weights, plus the sampled per-antenna Jones fields the
        # transfer integrand consumes on the same grid.
        "quadrature_directions_weights_and_jones": n_directions
        * (4 * _FLOAT64_BYTES + n_antennas * 4 * _COMPLEX128_BYTES),
        "per_antenna_harmonic_cache": n_antennas
        * n_frequencies
        * 2
        * 2
        * scalar_packed_total
        * _COMPLEX128_BYTES,
        "retained_mmode_visibilities": n_baselines
        * n_frequencies
        * 4
        * signed_m
        * _COMPLEX128_BYTES,
        "time_domain_output_and_synthesis": sidereal_samples
        * n_baselines
        * n_frequencies
        * 4
        * _COMPLEX128_BYTES,
        # Reports backend/native allocations "not included in the host
        # estimate" as their own row; the host-side reference backend adds none.
        "backend_native_allocations": 0,
    }


def _harmonic_matrix_bytes(*, n_directions: int, packed_in_block: int) -> int:
    """Return the ``(direction, packed_value)`` harmonic matrix a block needs."""
    return int(n_directions * packed_in_block * _COMPLEX128_BYTES)


def _transfer_block_bytes(
    *, packed_in_block: int, baselines: int, frequencies: int
) -> int:
    """Return the ``(B, F, C, packed)`` transfer block that the memory budget covers."""
    return int(baselines * frequencies * 4 * packed_in_block * _COMPLEX128_BYTES)


def _block_bytes(
    *, n_directions: int, packed_in_block: int, baselines: int, frequencies: int
) -> int:
    """Return the working bytes of one streamed transfer block.

    Two allocations dominate and both scale with the block's packed width: the
    ``(direction, packed_value)`` harmonic matrix the block's ``B_lm`` integral
    contracts against, and the resulting
    ``(baseline, frequency, correlation, packed_value)`` transfer block itself.
    The block is discarded after its contraction, which is why only one appears
    in the budget.
    """
    return _harmonic_matrix_bytes(
        n_directions=n_directions, packed_in_block=packed_in_block
    ) + _transfer_block_bytes(
        packed_in_block=packed_in_block, baselines=baselines, frequencies=frequencies
    )


def _resolve_extents(
    *,
    widths: Sequence[int],
    n_baselines: int,
    n_frequencies: int,
    n_directions: int,
    available: int,
) -> tuple[int, int, int]:
    """Choose the largest fitting block in frequency/signed-m/baseline order.

    Two rules act together.  The deterministic scheduler orders frequency,
    signed-``m``, and baseline blocks, choosing the largest block that fits
    ``working_memory_bytes`` under a component-by-component estimate, *within*
    the invariant that the complete baseline transfer is never materialized, so the chosen extents are the largest that
    fit **and** never the whole cube at once: a block spanning every frequency,
    every signed ``m`` and every baseline would be exactly the materialization
    the first sentence forbids, so the outermost axis is reduced by one.

    The scheduler does not inspect free RAM and does not change block order
    after an allocation failure.
    """
    signed = len(widths)

    def fits(frequencies: int, orders: int, baselines: int) -> bool:
        widest = max(
            int(sum(widths[start : start + orders]))
            for start in range(0, signed, orders)
        )
        return (
            _block_bytes(
                n_directions=n_directions,
                packed_in_block=widest,
                baselines=baselines,
                frequencies=frequencies,
            )
            <= available
        )

    frequency_extent, order_extent, baseline_extent = 1, 1, 1
    if not fits(1, 1, 1):
        return (0, 0, 0)
    for candidate in range(n_frequencies, 0, -1):
        if fits(candidate, signed, n_baselines):
            return _cap_complete(
                candidate, signed, n_baselines, n_frequencies, signed, n_baselines
            )
    for candidate in range(signed, 0, -1):
        if fits(1, candidate, n_baselines):
            order_extent = candidate
            baseline_extent = n_baselines
            return _cap_complete(
                1, order_extent, baseline_extent, n_frequencies, signed, n_baselines
            )
    for candidate in range(n_baselines, 0, -1):
        if fits(1, 1, candidate):
            baseline_extent = candidate
            break
    return _cap_complete(
        frequency_extent,
        order_extent,
        baseline_extent,
        n_frequencies,
        signed,
        n_baselines,
    )


def _cap_complete(
    frequencies: int,
    orders: int,
    baselines: int,
    n_frequencies: int,
    signed: int,
    n_baselines: int,
) -> tuple[int, int, int]:
    """Keep the largest block strictly inside the complete baseline transfer."""
    if (frequencies, orders, baselines) != (n_frequencies, signed, n_baselines):
        return (frequencies, orders, baselines)
    if n_frequencies > 1:
        return (n_frequencies - 1, orders, baselines)
    if signed > 1:
        return (frequencies, signed - 1, baselines)
    if n_baselines > 1:
        return (frequencies, orders, n_baselines - 1)
    # A single-cell run has nothing to stream; the block *is* the transfer.
    return (frequencies, orders, baselines)


def estimate_mmode_memory(
    *,
    n_baselines: int,
    n_frequencies: int,
    lmax: int,
    mmax: int,
    quadrature_nside: int,
    working_memory_bytes: int,
    n_antennas: int = 2,
    sidereal_samples: int | None = None,
) -> MModeMemoryEstimate:
    """Return the seven-component m-mode memory estimate.

    ``sidereal_samples`` defaults to the mandatory floor
    ``2 * mmax + 1``, which is the smallest admissible grid for the retained
    modes, so an estimate taken before a time grid is resolved is a lower bound
    on the output component rather than a guess.

    Raises
    ------
    ValueError
        If ``working_memory_bytes`` is below the one-block minimum; such a budget
        is rejected before allocation.
    """
    from radiosim.core.mmode.harmonics import scalar_packed_block_table

    widths = _packed_widths(lmax, mmax)
    signed = len(widths)
    samples = int(sidereal_samples) if sidereal_samples else 2 * int(mmax) + 1
    packed_total = int(sum(widths))
    scalar_total = scalar_packed_block_table(
        lmax=int(lmax), mmax=int(mmax)
    ).packed_value_count
    n_directions = 12 * int(quadrature_nside) * int(quadrature_nside)

    fixed = _fixed_component_bytes(
        n_baselines=int(n_baselines),
        n_frequencies=int(n_frequencies),
        n_antennas=int(n_antennas),
        sidereal_samples=samples,
        packed_total=packed_total,
        scalar_packed_total=int(scalar_total),
        signed_m=signed,
        n_directions=n_directions,
    )
    fixed_total = int(sum(fixed.values()))
    minimum_block = _block_bytes(
        n_directions=n_directions,
        packed_in_block=max(widths),
        baselines=1,
        frequencies=1,
    )
    one_block_minimum = fixed_total + minimum_block
    budget = int(working_memory_bytes)
    if budget < one_block_minimum:
        raise ValueError(
            f"working_memory_bytes={budget} is below the one-block minimum "
            f"{one_block_minimum}; which is rejected before allocation"
        )

    frequency_extent, order_extent, baseline_extent = _resolve_extents(
        widths=widths,
        n_baselines=int(n_baselines),
        n_frequencies=int(n_frequencies),
        n_directions=n_directions,
        available=budget - fixed_total,
    )
    widest = max(
        int(sum(widths[start : start + order_extent]))
        for start in range(0, signed, order_extent)
    )
    components = dict(fixed)
    # Budgets the transfer *block* and the sampled quadrature fields
    # as separate rows, so the block's harmonic matrix -- the harmonics sampled
    # on the quadrature directions -- is reported with the grid it lives on
    # rather than folded into the transfer block it contracts against.
    components["quadrature_directions_weights_and_jones"] += _harmonic_matrix_bytes(
        n_directions=n_directions, packed_in_block=widest
    )
    components["largest_baseline_transfer_block"] = _transfer_block_bytes(
        packed_in_block=widest,
        baselines=baseline_extent,
        frequencies=frequency_extent,
    )
    ordered = {name: int(components[name]) for name in MEMORY_COMPONENTS}
    return MModeMemoryEstimate(
        components=MappingProxyType(ordered),
        logical_dimensions=MappingProxyType(
            {
                "n_baselines": int(n_baselines),
                "n_frequencies": int(n_frequencies),
                "n_antennas": int(n_antennas),
                "sidereal_samples": samples,
                "signed_m": signed,
                "packed_value_count": packed_total,
                "n_directions": n_directions,
            }
        ),
        scheduled_dimensions=MappingProxyType(
            {
                "frequency_block_max": frequency_extent,
                "signed_m_block_max": order_extent,
                "baseline_block_max": baseline_extent,
                "packed_value_block_max": widest,
            }
        ),
        one_block_minimum_bytes=int(one_block_minimum),
        complete_baseline_transfer_bytes=int(
            int(n_baselines) * int(n_frequencies) * 4 * packed_total * _COMPLEX128_BYTES
        ),
        working_memory_bytes=budget,
    )


def schedule_mmode_blocks(
    *,
    n_baselines: int,
    n_frequencies: int,
    lmax: int,
    mmax: int,
    quadrature_nside: int,
    working_memory_bytes: int,
    n_antennas: int = 2,
    sidereal_samples: int | None = None,
) -> MModeBlockSchedule:
    """Build the deterministic frequency/signed-``m``/baseline schedule.

    Rows are in actual canonical execution order, ``block_index`` is contiguous
    from zero, ranges are half-open, and every maximum is recomputed from the
    rows.  "Missing, duplicate, reordered, overlapping, or uncovered work is
    invalid", so the enumeration below covers the complete
    ``frequency x signed-m x baseline`` product exactly once.
    """
    estimate = estimate_mmode_memory(
        n_baselines=n_baselines,
        n_frequencies=n_frequencies,
        lmax=lmax,
        mmax=mmax,
        quadrature_nside=quadrature_nside,
        working_memory_bytes=working_memory_bytes,
        n_antennas=n_antennas,
        sidereal_samples=sidereal_samples,
    )
    widths = _packed_widths(lmax, mmax)
    signed = len(widths)
    frequency_extent = int(estimate.scheduled_dimensions["frequency_block_max"])
    order_extent = int(estimate.scheduled_dimensions["signed_m_block_max"])
    baseline_extent = int(estimate.scheduled_dimensions["baseline_block_max"])

    rows: list[dict[str, int]] = []
    for frequency_start in range(0, int(n_frequencies), frequency_extent):
        frequency_stop = min(frequency_start + frequency_extent, int(n_frequencies))
        for order_start in range(0, signed, order_extent):
            order_stop = min(order_start + order_extent, signed)
            packed = int(sum(widths[order_start:order_stop]))
            for baseline_start in range(0, int(n_baselines), baseline_extent):
                baseline_stop = min(baseline_start + baseline_extent, int(n_baselines))
                rows.append(
                    {
                        "block_index": len(rows),
                        "frequency_start": frequency_start,
                        "frequency_stop": frequency_stop,
                        "signed_m_start": order_start,
                        "signed_m_stop": order_stop,
                        "baseline_start": baseline_start,
                        "baseline_stop": baseline_stop,
                        "packed_value_count": packed,
                    }
                )
    if not rows:  # pragma: no cover - defensive
        raise ValueError("the deterministic schedule covered no work")
    digest = domain_digest(SCHEDULE_DIGEST_DOMAIN, canonical_json(rows))
    return MModeBlockSchedule(
        frequency_block_max=max(
            row["frequency_stop"] - row["frequency_start"] for row in rows
        ),
        signed_m_block_max=max(
            row["signed_m_stop"] - row["signed_m_start"] for row in rows
        ),
        baseline_block_max=max(
            row["baseline_stop"] - row["baseline_start"] for row in rows
        ),
        packed_value_block_max=max(row["packed_value_count"] for row in rows),
        schedule_rows=tuple(MappingProxyType(dict(row)) for row in rows),
        schedule_sha256=digest,
    )


# ---------------------------------------------------------------------------
# Full-Stokes fixture solve and its private direct oracle
# ---------------------------------------------------------------------------


#: The acceptance site.  A fixture is not inherited: a candidate fixture is
#: qualified by measuring its three-level deficit sequence and adopting it only
#: with real margin on the ``2x`` floor; a predicate is never widened to admit a
#: fixture, and the convergent regime's
#: governing conditions are geometric -- every payload direction must stay well
#: clear of the horizon over the whole cycle.  The earlier site's latitude
#: leaves the pinned ``-75`` degree source at ``15.7`` degrees altitude at lower
#: culmination, which is *not* well clear: no beam can separate a source at
#: ``sin(theta) = 0.96`` from the horizon at ``1.0``, and the measured control
#: margin plateaus at ``7.4`` against the required ``10``.  A high-latitude site
#: puts the same pinned source between ``65`` and ``85`` degrees altitude for the
#: whole cycle.  Longitude, height and epoch are unchanged from that site.
FIXTURE_LONGITUDE_DEG: Final[float] = 21.42830
FIXTURE_LATITUDE_DEG: Final[float] = -70.0
FIXTURE_HEIGHT_M: Final[float] = 1073.0
FIXTURE_START_TIME_ISO: Final[str] = "2025-01-01T00:00:00"

#: The qualified aperture: a uniformly illuminated circular aperture whose
#: first Airy null sits *on* the horizon at the band's lower edge.  ``J1``'s
#: first zero is at ``3.8317``, so ``pi D sin(theta) / lambda = 3.8317`` at
#: ``sin(theta) = 1`` gives ``D / lambda = 1.2197`` -- ``7.32 m`` at ``50 MHz``.
#: That is the second half of the geometric qualification and it is a
#: property of the aperture, not a cutoff: the strict horizon factor then
#: multiplies a response already at its null, so the kernel carries no effective
#: step, its harmonic content stays well inside the retained band, and the
#: truncation deficit is set by the beam rather than by Gibbs ringing.  With a
#: horizon-responding aperture the deficit floors near two percent of the signal
#: and the wrong-bridge control's measured margin plateaus below its required
#: ``10``, whatever the diameter.
#:
#: The baseline is short in wavelengths for the same reason: fringe structure is
#: harmonic content too, and the measured control margin falls monotonically
#: from ``16.6`` to ``4.1`` as the baseline grows from ``2`` to ``8`` metres.
#: This is a numerical acceptance fixture -- two phase centres, an analytic
#: aperture pattern and a frozen frame -- qualified by the measured
#: procedure, and deliberately not a buildable array: a filled aperture this
#: wide could not sit on a baseline this short.
FIXTURE_BASELINE_EAST_M: Final[float] = 4.0
FIXTURE_DISH_DIAMETER_M: Final[float] = 7.32
FIXTURE_BEAM: Final[str] = "heterogeneous"
FIXTURE_FREQUENCIES_HZ: Final[tuple[float, ...]] = (50.0e6, 51.0e6, 52.0e6)


def _iso_gauss_spherical(nside: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the iso-Gauss ``(colatitude, longitude, weight)`` arrays.

    The grid is defined in whatever frame the expansion uses.  The
    *sky* is the fixed frame and the instrument the rotating one, so a fixture
    grid lives in CIRS and the instrument is mapped onto it.
    """
    from radiosim.core.mmode.transfer import quadrature_grid

    directions, weights = quadrature_grid(int(nside))
    colatitude = np.arccos(np.clip(directions[:, 2], -1.0, 1.0))
    longitude = np.mod(np.arctan2(directions[:, 1], directions[:, 0]), 2.0 * math.pi)
    return (colatitude, longitude, weights)


def _spherical_to_cartesian(
    colatitude: np.ndarray, longitude: np.ndarray
) -> np.ndarray:
    """Return unit vectors from spherical angles, as ``(n_dir, 3)``."""
    sine = np.sin(colatitude)
    return np.stack(
        (sine * np.cos(longitude), sine * np.sin(longitude), np.cos(colatitude)),
        axis=-1,
    )


def _fixture_frame() -> FrozenFrame:
    """Build the accepted frozen-CIRS rigid-ERA frame of the fixture site."""
    return build_frozen_frame(
        start_time=FIXTURE_START_TIME_ISO,
        longitude_deg=FIXTURE_LONGITUDE_DEG,
        latitude_deg=FIXTURE_LATITUDE_DEG,
        height_m=FIXTURE_HEIGHT_M,
    )


#: The qualifying geometry for the native HEALPix payload: a smooth
#: polar cap of this angular radius about the *south* celestial pole.  Section
#: 7.3's convergent regime is geometric -- "every point and native payload
#: direction must stay well clear of the horizon over the whole cycle, because
#: near-horizon samples carry a non-decaying Gibbs error that defeats the
#: monotone predicate at any scale" -- and at the shipped site every direction
#: within this cap has declination below ``-70`` degrees, so it is circumpolar
#: with real margin on the ``-59.28`` degree limit.  A full-sky native payload
#: cannot qualify at all: it always has pixels on the horizon, and the measured
#: consequence is the collapsed factor a full-sky fixture map produces.
FIXTURE_HEALPIX_CAP_RADIUS_RAD: Final[float] = 0.34


def fixture_healpix_maps(colatitude: np.ndarray, longitude: np.ndarray) -> np.ndarray:
    """Return the qualified full-Stokes fixture maps, shaped ``(npix, 4)``.

    One code object builds the native payload for *both* sides of the Section
    7.3 comparison -- the harmonic projection in :func:`_fixture_sky` and the
    private direct sum in :func:`polarized_direct_cube` -- so the two cannot
    silently drift into integrating different skies.  Columns are the RadioSim
    IAU Stokes order ``(I, Q, U, V)``; the bridge to the Shaw fields
    is applied once, downstream, by the shared
    :func:`~radiosim.core.polarization.stokes_to_shaw_fields`.

    The payload is a raised-cosine cap about the south celestial pole, which is
    what puts the fixture in the convergent regime: it vanishes
    smoothly at the cap edge, carries no weight anywhere near the horizon, and
    its angular width sets harmonic content the ``lmax//4`` level cannot
    resolve, so the three-level deficit sequence decreases strictly instead of
    sitting on the horizon-step floor.  ``Q``/``U`` carry the ``cos``/``sin`` of
    twice the azimuth that a genuine spin-2 field needs; ``I`` and ``V`` are
    scalar.
    """
    angle = math.pi - np.asarray(colatitude, dtype=np.float64)
    azimuth = np.asarray(longitude, dtype=np.float64)
    inside = angle <= FIXTURE_HEALPIX_CAP_RADIUS_RAD
    profile = np.where(
        inside,
        np.cos(0.5 * math.pi * angle / FIXTURE_HEALPIX_CAP_RADIUS_RAD) ** 2,
        0.0,
    )
    return np.stack(
        (
            4.0 * profile,
            0.9 * profile * np.cos(2.0 * azimuth),
            0.7 * profile * np.sin(2.0 * azimuth),
            0.5 * profile * np.cos(angle),
        ),
        axis=-1,
    )


def _fixture_kernel_components(
    *,
    frame: FrozenFrame,
    celestial_directions: np.ndarray,
    frequency_hz: float,
    horizon_free: bool,
    correlation_labels: Sequence[str],
    relative_phase_rad: float = 0.0,
) -> dict[str, np.ndarray]:
    """Return ``K^X_c`` on a celestial direction set, per Stokes component.

    Every factor is the accepted one: the horizon predicate is
    :func:`strict_horizon_visible` -- the single shared code object --
    the fringe is the existing ``geometric_phase``, the beam is the shipped
    analytic aperture, and the receptor/bridge composition is
    ``receptor_component_matrices``.

    No tangent rotation enters.  The supported scope is anchored to the
    direct RIME's own basis: the coherency is built in the celestial North/East
    tangent basis of each direction, the direction-independent chain terms --
    the receptor factors among them -- right-multiply it as constant matrices in
    that same basis, and every mount-dependent tangent rotation belongs to the
    ``P`` term, which is exactly the identity for the shipped ``fixed`` and
    unspecified mounts this fixture uses.  Constant cells are constant
    coefficients on spin-weighted fields, so they preserve the integrand's spin
    weight and the spin-``+-2`` Gauss-Legendre quadrature stays
    spectrally exact -- measured ``3.84e-15`` Q-only against the ``1.01e-8``
    limit.  A genuinely ground-anchored direction-dependent response would enter
    through the measured transport instead; transporting a *constant*
    ground matrix is the identity re-expression of a zenith-singular field
    (``e^{2 i chi}`` winds twice about the local zenith, measured spread exactly
    ``2.0000``) and is rejected rather than an alternative convention.

    The terrestrial directions therefore serve exactly three factors -- the
    horizon predicate, the fringe and the beam -- while every harmonic
    evaluation stays on the celestial angles.
    """
    from radiosim.backends import get_backend
    from radiosim.core.jones import geometric_phase
    from radiosim.core.mmode.transfer import (
        _scalar_beam_response,
        receptor_component_matrices,
        receptor_row_indices,
    )

    attitude = frame.attitude_at(float(relative_phase_rad))
    terrestrial = _enu_components(
        frame, np.asarray(celestial_directions, dtype=np.float64) @ attitude.T
    )
    horizon = strict_horizon_visible(terrestrial[:, 2])
    horizon_weight = (
        np.ones(terrestrial.shape[0], dtype=np.float64)
        if horizon_free
        else horizon.astype(np.float64)
    )
    beam_directions = terrestrial
    if horizon_free:
        beam_directions = np.array(terrestrial, copy=True)
        beam_directions[:, 2] = np.abs(beam_directions[:, 2])

    wavelength = _SPEED_OF_LIGHT_M_PER_S / float(frequency_hz)
    baseline = np.array([[FIXTURE_BASELINE_EAST_M, 0.0, 0.0]], dtype=np.float64)
    fringe = np.asarray(
        geometric_phase(
            uvw_wavelengths=baseline / wavelength,
            dir_l=terrestrial[:, 0],
            dir_m=terrestrial[:, 1],
            dir_n=terrestrial[:, 2],
            backend=get_backend("numpy"),
        ),
        dtype=np.complex128,
    )[0]
    response = _scalar_beam_response(
        beam_directions,
        beam=FIXTURE_BEAM,
        diameter_m=FIXTURE_DISH_DIAMETER_M,
        frequency_hz=float(frequency_hz),
    )
    common = response * np.conjugate(response) * fringe * horizon_weight

    # ``M P^X M^H`` for ``M = C D`` -- the one shared composition the harmonic
    # transfer uses, in the celestial tangent basis both sides expand in.
    components = receptor_component_matrices(correlation_labels)
    kernels: dict[str, np.ndarray] = {}
    rows = receptor_row_indices(correlation_labels)
    for index, label in enumerate(correlation_labels):
        row, column = rows[label[0]], rows[label[1]]
        for name in ("I", "Q", "U", "V"):
            kernels[f"{index}:{name}"] = common * complex(components[name][row][column])
    return kernels


def _field_kernels(
    kernels: Mapping[str, np.ndarray], correlation: int
) -> dict[str, np.ndarray]:
    """Return the four field integrands for one correlation.

    The combination itself is :func:`field_integrands` -- the one code object the
    production transfer also uses -- so the conjugate placement pinned by an
    explicit numerical integral cannot differ between the two.
    """
    return field_integrands(
        {name: kernels[f"{correlation}:{name}"] for name in STOKES_COMPONENT_ORDER}
    )


def _fixture_transfer(
    *,
    frame: FrozenFrame,
    lmax: int,
    mmax: int,
    nside: int,
    frequency_hz: float,
    horizon_free: bool,
    correlation_labels: Sequence[str],
) -> Any:
    """Return the celestial-frame polarized ``B^X_lm`` of the fixture baseline."""
    from radiosim.core.mmode.harmonics import (
        field_columns,
        packed_polarized_conjugate_harmonics,
        polarized_packed_block_table,
    )

    table = polarized_packed_block_table(lmax=int(lmax), mmax=int(mmax))
    colatitude, longitude, weights = _iso_gauss_spherical(int(nside))
    directions = _spherical_to_cartesian(colatitude, longitude)
    kernels = _fixture_kernel_components(
        frame=frame,
        celestial_directions=directions,
        frequency_hz=frequency_hz,
        horizon_free=horizon_free,
        correlation_labels=correlation_labels,
    )
    # Expands the transfer in *unconjugated* harmonics against the
    # conjugated sky expansion.
    harmonics = np.conjugate(
        packed_polarized_conjugate_harmonics(table, colatitude, longitude)
    )
    packed = np.zeros(
        (len(correlation_labels), table.packed_value_count), np.complex128
    )
    columns = {name: field_columns(table, name) for name in table.field_order}
    for index in range(len(correlation_labels)):
        fields = _field_kernels(kernels, index)
        for name in table.field_order:
            selected = columns[name]
            if selected.size == 0:
                continue
            packed[index, selected] = (fields[name] * weights) @ harmonics[:, selected]
    return (table, packed)


def _field_weight_columns(table: Any) -> np.ndarray:
    """Return the per-column forward weight (``1/2`` on the spin pair)."""
    weights = np.ones(table.packed_value_count, dtype=np.float64)
    for row in table.block_rows:
        start, stop = int(row["value_start"]), int(row["value_stop"])
        if stop > start:
            weights[start:stop] = SPIN_FIELD_WEIGHTS[str(row["field_name"])]
    return weights


def _per_signed_m(table: Any, product: np.ndarray) -> np.ndarray:
    """Sum a packed product into its ``2*mmax+1`` signed-``m`` bins."""
    bins = np.zeros(2 * table.mmax + 1, dtype=np.complex128)
    for row in table.block_rows:
        start, stop = int(row["value_start"]), int(row["value_stop"])
        if stop > start:
            bins[int(row["m"]) + table.mmax] += np.sum(product[start:stop])
    return bins


def _fixture_sky(
    *,
    table: Any,
    representation: str,
    dec_deg: float,
    stokes: Sequence[float],
    nside: int | None,
) -> Any:
    """Return the fixture's packed full-Stokes sky coefficients."""
    from radiosim.core.mmode.sky import (
        healpix_polarized_coefficients,
        hybrid_polarized_coefficients,
        point_polarized_coefficients,
        ring_directions,
    )

    # The fixture states its sky directly in the frozen frame, so its Q and U
    # are already in the expansion basis.
    frame_block = MMODE_EXPANSION_TANGENT_FRAME
    point = None
    healpix = None
    if representation in {"point", "hybrid"}:
        point = point_polarized_coefficients(
            ra_rad=[0.0],
            dec_rad=[math.radians(float(dec_deg))],
            stokes=[list(stokes)],
            lmax=table.lmax,
            mmax=table.mmax,
            tangent_frame=frame_block,
            table=table,
        )
    if representation in {"healpix", "hybrid"}:
        theta, phi = ring_directions(int(nside or 8))
        maps = dict(
            zip(("I", "Q", "U", "V"), fixture_healpix_maps(theta, phi).T, strict=True)
        )
        healpix = healpix_polarized_coefficients(
            maps,
            nside=int(nside or 8),
            order="ring",
            lmax=table.lmax,
            mmax=table.mmax,
            tangent_frame=frame_block,
            table=table,
        )
    if representation == "point":
        return point
    if representation == "healpix":
        return healpix
    return hybrid_polarized_coefficients(point=point, healpix=healpix)


def _fixture_cube(
    *,
    frame: FrozenFrame,
    lmax: int,
    mmax: int,
    nside: int,
    sidereal_samples: int,
    representation: str,
    dec_deg: float,
    stokes: Sequence[float],
    healpix_nside: int | None,
    horizon_free: bool,
    correlation_labels: Sequence[str],
) -> np.ndarray:
    """Synthesize one ``[N, B, F, 4]`` harmonic cube at a declared truncation."""
    samples = int(sidereal_samples)
    frequencies = FIXTURE_FREQUENCIES_HZ
    modes = np.zeros(
        (1, len(frequencies), len(correlation_labels), 2 * int(mmax) + 1),
        dtype=np.complex128,
    )
    for index, frequency in enumerate(frequencies):
        table, packed = _fixture_transfer(
            frame=frame,
            lmax=lmax,
            mmax=mmax,
            nside=nside,
            frequency_hz=frequency,
            horizon_free=horizon_free,
            correlation_labels=correlation_labels,
        )
        sky = _fixture_sky(
            table=table,
            representation=representation,
            dec_deg=dec_deg,
            stokes=stokes,
            nside=healpix_nside,
        )
        weights = _field_weight_columns(table)
        values = np.asarray(sky.values, dtype=np.complex128)
        for correlation in range(len(correlation_labels)):
            product = packed[correlation] * values * weights
            modes[0, index, correlation] = _per_signed_m(table, product)
    turns = [Fraction(step, samples) for step in range(samples)]
    return synthesize_time_series(mode_cube=modes, era_turns=turns)


def polarized_direct_cube(
    *,
    dec_deg: float,
    stokes: Sequence[float],
    sidereal_samples: int,
    quadrature_nside: int = 8,
    representation: str = "point",
    healpix_nside: int | None = None,
    correlation_labels: Sequence[str] = ("XX", "XY", "YX", "YY"),
    horizon_free: bool = False,
) -> np.ndarray:
    """Return the private full-Stokes frozen-frame direct cube.

    The private direct oracle does not resample a native HEALPix payload onto
    the transfer quadrature.  It sums the original native pixel centres in
    canonical RING order with their native pixel solid angle and resolved
    per-frequency Stokes payload.  A point component contributes
    analytically at its own transported direction, so a point sky's direct cube
    is exact rather than quadrature-limited, and the deficit the two-tier gate
    measures is purely the harmonic truncation.

    Every factor -- horizon predicate, fringe, beam, receptor composition and
    tangent transport -- is the same shared code object the transfer integrand
    uses, which is required of the pair.
    """
    from radiosim.core.mmode.sky import ring_directions
    from radiosim.core.polarization import stokes_to_shaw_fields

    del quadrature_nside  # identifies the run's transfer grid, not this sum
    samples = int(sidereal_samples)
    frame = _fixture_frame()
    frequencies = FIXTURE_FREQUENCIES_HZ
    labels = tuple(str(label) for label in correlation_labels)
    cube = np.zeros((samples, 1, len(frequencies), len(labels)), dtype=np.complex128)

    contributions: list[tuple[np.ndarray, np.ndarray]] = []
    if representation in {"point", "hybrid"}:
        declination = math.radians(float(dec_deg))
        direction = np.asarray(
            [
                [
                    math.cos(declination),
                    0.0,
                    math.sin(declination),
                ]
            ],
            dtype=np.float64,
        )
        payload = np.asarray([list(stokes)], dtype=np.float64)
        contributions.append((direction, payload))
    if representation in {"healpix", "hybrid"}:
        resolution = int(healpix_nside or 8)
        theta, phi = ring_directions(resolution)
        solid_angle = 4.0 * math.pi / (12 * resolution * resolution)
        # The one shared payload builder both sides of the comparison use.
        maps = fixture_healpix_maps(theta, phi)
        contributions.append((_spherical_to_cartesian(theta, phi), maps * solid_angle))

    for sample in range(samples):
        phase = TAU * float(Fraction(sample, samples))
        for index, frequency in enumerate(frequencies):
            for directions, payload in contributions:
                kernels = _fixture_kernel_components(
                    frame=frame,
                    celestial_directions=directions,
                    frequency_hz=frequency,
                    horizon_free=horizon_free,
                    correlation_labels=labels,
                    relative_phase_rad=phase,
                )
                # The bridge, through the one shared code object.  The
                # kernel cells are ``M P^X_Shaw M^H``, so they are responses to
                # the *Shaw* fields ``(I_H, Q_H, U_H, V_H)``; contracting them
                # with an unbridged RadioSim ``U`` would sign-flip exactly one
                # of four contributions and make this oracle a different sky
                # from the harmonic side, which expands the same bridge in
                # ``resolve_stokes_fields``.
                shaw = np.stack(
                    stokes_to_shaw_fields(
                        payload[:, 0], payload[:, 1], payload[:, 2], payload[:, 3]
                    ),
                    axis=-1,
                )
                for correlation in range(len(labels)):
                    total = (
                        kernels[f"{correlation}:I"] * shaw[:, 0]
                        + kernels[f"{correlation}:Q"] * shaw[:, 1]
                        + kernels[f"{correlation}:U"] * shaw[:, 2]
                        + kernels[f"{correlation}:V"] * shaw[:, 3]
                    )
                    cube[sample, 0, index, correlation] += complex(np.sum(total))
    return cube


@dataclass(frozen=True, slots=True)
class PolarizedFixtureOutcome:
    """One fixture solve and its every-run two-tier gate."""

    sky_representation: str
    cube: np.ndarray
    direct_gate: DirectGateRecord
    component_order: tuple[str, ...]
    transfer_grid_id: str
    native_direct_grid_id: str
    dimensions: MModeDimensions


def solve_polarized_fixture(
    *,
    sky_representation: str,
    lmax: int,
    mmax: int,
    quadrature_nside: int,
    sidereal_samples: int,
    dec_deg: float = -75.0,
    stokes: Sequence[float] = (5.5, 0.8, -0.6, 0.4),
    nside: int | None = None,
    polarized: bool = True,
    correlation_labels: Sequence[str] = ("XX", "XY", "YX", "YY"),
) -> PolarizedFixtureOutcome:
    """Solve one full-Stokes fixture and evaluate the two-tier gate.

    The gate executes on every production run before any result or output path
    is created.  Tier 1a evaluates the complete pipeline once with every
    horizon truncation removed on both the production and ``qcheck``
    quadratures; tier 1b records the with-horizon shell; tier 2 measures the
    truncation deficit against the complete frozen direct cube at ``L1``, ``L2``
    and ``lmax`` and gates on strict monotone convergence.  The fixture keeps
    the horizon's step on the iso-Gauss grid, so its tier 1b does not meet the
    limits a production run is held to.

    The deficit is never called agreement: its obligations are convergence and
    disclosure.
    """
    del polarized  # a fixture is full Stokes by construction
    from radiosim.core.mmode.types import derive_mmode_dimensions

    representation = str(sky_representation)
    if representation not in {"point", "healpix", "hybrid"}:
        raise ValueError(f"unsupported fixture representation {representation!r}")
    dimensions = derive_mmode_dimensions(
        lmax=int(lmax), mmax=int(mmax), quadrature_nside=int(quadrature_nside)
    )
    frame = _fixture_frame()
    labels = tuple(str(label) for label in correlation_labels)
    healpix_nside = (
        int(nside) if nside is not None else (8 if representation != "point" else None)
    )

    def build(level_lmax: int, level_mmax: int, grid: int, ablated: bool) -> np.ndarray:
        return _fixture_cube(
            frame=frame,
            lmax=level_lmax,
            mmax=level_mmax,
            nside=grid,
            sidereal_samples=int(sidereal_samples),
            representation=representation,
            dec_deg=dec_deg,
            stokes=stokes,
            healpix_nside=healpix_nside,
            horizon_free=ablated,
            correlation_labels=labels,
        )

    production = build(int(lmax), int(mmax), int(quadrature_nside), False)
    quadrature_shell = build(int(lmax), int(mmax), dimensions.qcheck, False)
    horizon_free = build(int(lmax), int(mmax), int(quadrature_nside), True)
    horizon_free_qcheck = build(int(lmax), int(mmax), dimensions.qcheck, True)
    horizon_free_check = build(
        dimensions.lcheck, dimensions.mcheck, dimensions.qcheck, True
    )

    direct = polarized_direct_cube(
        dec_deg=dec_deg,
        stokes=stokes,
        sidereal_samples=int(sidereal_samples),
        quadrature_nside=int(quadrature_nside),
        representation=representation,
        healpix_nside=healpix_nside,
        correlation_labels=labels,
    )
    # Tier 1c's reference: the same direct sum with ``H === 1``.  The fixture
    # samples instants rather than exposures, so it has no time quadrature.
    horizon_free_direct = polarized_direct_cube(
        dec_deg=dec_deg,
        stokes=stokes,
        sidereal_samples=int(sidereal_samples),
        quadrature_nside=int(quadrature_nside),
        representation=representation,
        healpix_nside=healpix_nside,
        correlation_labels=labels,
        horizon_free=True,
    )
    # The qualified fixture is circumpolar with zero frozen horizon
    # roots, so its enclosure-error cube is exactly zero.
    enclosure_error = np.zeros(direct.shape, dtype=np.float64)

    quarter = max(2, int(lmax) // 4)
    half = max(quarter + 1, int(lmax) // 2)
    deficits: list[float] = []
    for level in (quarter, half):
        cube = build(level, min(int(mmax), level), int(quadrature_nside), False)
        deficits.append(float(np.max(np.abs(cube - direct) + enclosure_error)))

    gate = evaluate_two_tier_gate(
        mmode_cube=production,
        horizon_free_cube=horizon_free,
        horizon_free_qcheck_cube=horizon_free_qcheck,
        quadrature_shell_cube=quadrature_shell,
        frozen_gauss128=direct,
        frozen_enclosure_error=enclosure_error,
        # The fixture's direct sum is evaluated in the frozen frame only; it has
        # no operational cube, so it names the frozen reference and passes the
        # same sum in the operational slot.
        operational_gauss128=direct,
        operational_enclosure_error=enclosure_error,
        deficit_max_quarter_jy=deficits[0],
        deficit_max_half_jy=deficits[1],
        horizon_free_check_cube=horizon_free_check,
        horizon_free_direct=horizon_free_direct,
        horizon_free_direct_quadrature_jy=0.0,
        truncation_lmax=dimensions.lmax,
        truncation_lcheck=dimensions.lcheck,
        deficit_tolerance=None,
        tolerance_reference="frozen_direct",
        tier_one_policy=TIER_ONE_POLICY,
    )
    component_order = (
        ("point", "healpix") if representation == "hybrid" else (representation,)
    )
    return PolarizedFixtureOutcome(
        sky_representation=representation,
        cube=production,
        direct_gate=gate,
        component_order=component_order,
        transfer_grid_id=dimensions.production_grid_id,
        native_direct_grid_id=(
            f"native:{healpix_nside}" if healpix_nside else "native:point"
        ),
        dimensions=dimensions,
    )
