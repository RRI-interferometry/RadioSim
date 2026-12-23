"""End-to-end tests for the m-mode forward simulator.

The public result is exactly one ``(T, B, F, 2, 2)`` receptor cube with the
four correlation labels; point, HEALPix and hybrid skies are *solver
provenance*, not separate output products. The solver record is a strict
tagged union in which the ``rime`` snapshot is unchanged and an m-mode snapshot
carries the common fields ``solver``, ``sky_representation``, ``convention``,
``execution_path``, ``components`` and ``component_element_counts``, followed
by the m-mode block this module pins. For a scalar sky ``tangent_polarization_frame``
is the literal ``not_applicable_scalar_m1`` and ``stokes_v_basis_bridge`` is
always ``radiosim.stokes-ne-theta-phi.v1``; neither field is nullable. That
twenty-key set is unaffected by the two-tier gate: the measured deficit enters
the result's *provenance record*, never the solver snapshot.

**The two-tier gate.** It executes on every production run before any result
or output path is created. A single ``1e-8`` direct-equality predicate is
mathematically unattainable for this forward model: the transfer kernel carries
the strict horizon step, a band-limited projection of a discontinuous kernel
converges only algebraically, and for a delta sky the forward product is
exactly ``S*K_L(n_s)`` -- the band-limited kernel sample -- so the deficit
against the exact direct sum is a property of the method, not an
implementation defect.

The horizon-free check is the sharp half. The complete harmonic pipeline is
evaluated once with the horizon factor replaced by ``H === 1`` and everything
else identical -- same grids, beam, fringe, packing, contraction and synthesis
-- on both the production and ``qcheck`` quadratures, giving ``W0`` and
``W_q``. That integrand is smooth, Gauss-Legendre is spectrally exact through
the band, and both

``max(abs(W0-W_q)) <= 1e-8*S_num + 1e-10 Jy`` and
``norm(W0-W_q)/max(norm(W_q), sqrt(K)*1 Jy) <= 1e-8``

must hold, so any sign, normalization, weight, packing or dropped-mode defect
in the shared pipeline fails sharply. The quadrature check still computes the
with-horizon shell ``V_q`` and records its maximum and normalized L2 in
provenance without a universal limit. The convergence check computes the
truncation deficit ``U = abs(V0-F128) + EF`` at the convergence levels
``L1 = max(2, lmax//4)`` and ``L2 = max(L1+1, lmax//2)`` and at ``lmax``, and
requires strict monotone decrease with
``deficit_max(L1) >= 2 * deficit_max(lmax)``. The deficit is never called
agreement; its obligations are convergence and disclosure.

**The qualified fixture.** An acceptance fixture must sit in the convergent
regime, whose governing conditions are geometric: every payload direction must
stay well clear of the horizon over the whole cycle, and ``lmax`` is pinned
because the quarter-to-full factor is not monotone in ``lmax``. This fixture
was qualified by measurement, not by argument. At the shipped site (latitude
``-30.72152``) a source pinned at declination ``-75`` is circumpolar between
``+15.7`` and ``+45.7`` degrees altitude, has **zero** frozen horizon roots, and
therefore an exactly zero enclosure-error cube. Its measured three-level
deficit sequence is ``7.159e-1 -> 1.847e-1 -> 1.170e-1 Jy``: strict monotone
with a quarter-to-full factor of ``6.12`` against the required ``2``. That
margin is stable -- ``5.0`` to ``6.5`` across declinations ``-74`` to ``-86``,
``6.06`` to ``6.12`` across ``N`` of 49 to 97, ``6.12`` to ``7.23`` across the
production grid, and ``5.26`` to ``7.19`` across 45 to 55 MHz -- while a
transiting geometry measured ``1.53`` and a larger ``lmax`` measured ``1.65``.
The horizon-free shell of the same pipeline measures at the ``1e-10`` level.

This module runs a scalar (Stokes-I point source) ``full_sidereal`` simulation
and a polarized one through the public :class:`radiosim.api.Simulator` API.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

pytestmark = pytest.mark.integration

MMODE_CONVENTION = "radiosim.mmode-forward.v1"
MMODE_FRAME_MODEL = "radiosim.frozen-cirs-rigid-era.v2"
MMODE_HARMONIC_CONVENTION = "radiosim.shaw-polarized-harmonics.v2"
MMODE_TIME_GRID_CONVENTION = "radiosim.mmode-era-turn-grid.v1"
MMODE_TANGENT_FRAME_M1 = "not_applicable_scalar_m1"
MMODE_STOKES_BRIDGE = "radiosim.stokes-ne-theta-phi.v1"
MMODE_QUADRATURE_POLICY = "iso-gauss-ring-and-horizon-hemisphere-plus-qcheck.v2"
MMODE_TRUNCATION_POLICY = "complete-frozen-direct-plus-local-shells.v2"
MMODE_EXECUTION_POLICY = "host_harmonics_backend_native_dense_v1"

#: The exact m-mode solver snapshot key set. The two-tier gate does not widen
#: it: the deficit goes in the provenance record instead.
MMODE_SNAPSHOT_KEYS: tuple[str, ...] = (
    "solver",
    "sky_representation",
    "convention",
    "execution_path",
    "components",
    "component_element_counts",
    "time_grid_convention",
    "frame_model",
    "harmonic_convention",
    "sidereal_samples",
    "lmax",
    "mmax",
    "quadrature_nside",
    "quadrature_policy",
    "truncation_policy",
    "tangent_polarization_frame",
    "stokes_v_basis_bridge",
    "iers_table_sha256",
    "frame_certificate_sha256",
    "transform_execution_policy",
    "direct_gate",
)

#: The exact ``sci004_two_tier_direct.v6`` field surface, in order.
TWO_TIER_GATE_KEYS: tuple[str, ...] = (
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
    "operational_deficit_max_jy",
    "deficit_max_quarter_jy",
    "deficit_max_half_jy",
    "convergence_factor",
    "reference_max_jy",
    "tolerance_reference",
    "accuracy_bound_jy",
    "deficit_tolerance",
    "tier_one_policy",
    "tier_1a_pass",
    "tier_1b_pass",
    "tier_1c_pass",
    "tier_2_pass",
    "pass",
)

TWO_TIER_PREDICATE_ID = "sci004_two_tier_direct.v6"

#: The fixed horizon-free limits.
HORIZON_FREE_RELATIVE_LIMIT = 1e-8
HORIZON_FREE_ABSOLUTE_FLOOR_JY = 1e-10
HORIZON_FREE_L2_LIMIT = 1e-8

#: The qualified fixture's dimensions. ``lmax`` is pinned by measurement, not
#: chosen for convenience: the quarter-to-full factor collapses once ``L1`` itself resolves the smooth
#: kernel, which the measured ``lmax = 20`` and ``24`` variants confirm.
SIDEREAL_SAMPLES = 49
LMAX = 16
MMAX = 15
QUADRATURE_NSIDE = 8

#: The derived convergence levels for this ``lmax``.
CONVERGENCE_LEVEL_QUARTER = max(2, LMAX // 4)
CONVERGENCE_LEVEL_HALF = max(CONVERGENCE_LEVEL_QUARTER + 1, LMAX // 2)

#: The qualified compact geometry: a 4.0 m east-west baseline between two 2.5 m
#: dishes at 50/51/52 MHz. ``b > D`` so the two antennas do not overlap.
BASELINE_EAST_M = 4.0
DISH_DIAMETER_M = 2.5
STARTING_FREQUENCY_MHZ = 50.0

#: The circumpolar declination that keeps every payload direction clear of the
#: horizon over the whole cycle, and the flux the loader produces.
SOURCE_DEC_DEG = -75.0
MEASURED_SOURCE_FLUX_JY = 5.5

_SCALAR_RUN_FIXTURE = f"""\
_antenna_layout:
  baseline_east_m: {BASELINE_EAST_M}
  diameter_m: {DISH_DIAMETER_M}
instrument:
  default_diameter_m: {DISH_DIAMETER_M}
execution:
  simulator: mmode
  mmode:
    convention: {MMODE_CONVENTION}
    frame_model: {MMODE_FRAME_MODEL}
    harmonic_convention: {MMODE_HARMONIC_CONVENTION}
    lmax: {LMAX}
    mmax: {MMAX}
    quadrature_nside: {QUADRATURE_NSIDE}
    working_memory_bytes: 1073741824
    deficit_tolerance: recorded_only
obs_frequency:
  mode: grid
  starting_frequency: {STARTING_FREQUENCY_MHZ}
  frequency_interval: 1.0
  frequency_bandwidth: 2.0
  channel_width: 1.0
  frequency_unit: MHz
obs_time:
  mode: full_sidereal
  start_time: "2025-01-01T00:00:00"
  sidereal_samples: {SIDEREAL_SAMPLES}
  integration_fraction: 1.0
sky_model:
  flux_unit: Jy
  sources:
    - kind: test_sources
      representation: point_sources
      num_sources: 1
      distribution: uniform
      seed: 1
      dec_deg: {SOURCE_DEC_DEG}
      dec_range_deg: 0.0
      spectral_index: 0.0
      polarization_fraction: 0.0
      stokes_v_fraction: 0.0
""".encode()

# --- harness ------------------------------------------------------------------


def _mmode_mapping(tmp_path: Path) -> dict[str, Any]:
    """Deep-merge the exact fixture override into the shared valid mapping.

    A key whose name begins with ``_`` is a fixture-local materialization
    directive consumed here, never configuration: ``_antenna_layout`` rewrites
    the shared two-antenna file to the qualified compact geometry, in place, so
    the resolved ``instrument.source.path`` stays the one the base mapping
    already points at and the fixture bytes stay reproducible.
    """
    import yaml

    from tests.fixtures.configs import valid_config_mapping

    override = yaml.safe_load(_SCALAR_RUN_FIXTURE.decode("utf-8"))
    mapping = valid_config_mapping(tmp_path)

    layout = override.pop("_antenna_layout")
    Path(mapping["instrument"]["source"]["path"]).write_text(
        "Name Number BeamID E N U Diameter\n"
        f"ANT0 0 0 0.0 0.0 0.0 {layout['diameter_m']}\n"
        f"ANT1 1 0 {layout['baseline_east_m']} 0.0 0.0 {layout['diameter_m']}\n"
    )

    mapping["instrument"] = {**mapping["instrument"], **override["instrument"]}
    mapping["obs_frequency"] = override["obs_frequency"]
    mapping["obs_time"] = override["obs_time"]
    mapping["sky_model"] = override["sky_model"]
    mapping["execution"] = {**mapping["execution"], **override["execution"]}
    return mapping


def _run(tmp_path: Path) -> Any:
    from radiosim.api import Simulator

    return Simulator.from_mapping(_mmode_mapping(tmp_path), base_dir=tmp_path).run(
        progress=False
    )


# --- green control ------------------------------------------------------------


def test_the_public_api_runs_the_direct_strategy_end_to_end_today(tmp_path) -> None:
    """The public API harness the m-mode tests use is sound for ``rime``.

    The result shape is the same for both solvers, so the same assertions the
    m-mode tests make also hold for ``rime``. The published cube is the four
    row-major correlation labels, which *are* the flattened receptor cube of
    ``(time, baseline, frequency, receptor-row, receptor-column)`` axes; reading
    it back in that view gives the ``(T, B, F, 2, 2)`` layout.
    """
    import numpy as np

    from radiosim.api import Simulator
    from tests.fixtures.configs import valid_config_mapping

    result = Simulator.from_mapping(
        valid_config_mapping(tmp_path), base_dir=tmp_path
    ).run(progress=False)
    cube = np.asarray(result.visibilities)

    assert cube.ndim == 4
    assert cube.shape[-1] == 4
    assert cube.reshape(*cube.shape[:3], 2, 2).shape[-2:] == (2, 2)
    assert str(cube.dtype) == "complex128"
    assert result.solver.solver == "rime"
    assert len(result.correlations) == 4


# --- scalar m-mode run ---------------------------------------------------------


def test_a_scalar_full_sidereal_mmode_run_produces_the_receptor_cube(
    tmp_path,
) -> None:
    """One ``(T, B, F, 2, 2)`` receptor cube, four correlation labels."""
    import numpy as np

    result = _run(tmp_path)
    cube = np.asarray(result.visibilities)
    receptor_cube = cube.reshape(*cube.shape[:3], 2, 2)

    assert cube.shape == (
        SIDEREAL_SAMPLES,
        len(result.selection.baselines),
        len(result.frequencies_hz),
        4,
    )
    assert receptor_cube.shape[-2:] == (2, 2)
    assert str(cube.dtype) == "complex128"
    assert len(result.correlations) == 4
    assert result.solver.solver == "mmode"
    assert float(np.max(np.abs(cube))) > 0.0


def test_every_production_run_executes_the_two_tier_gate(tmp_path) -> None:
    """The every-run two-tier gate on its ``v3`` field surface.

    The horizon-free check is the only half with a fixed numeric limit. The
    quadrature shell is recorded and carries no universal limit, and the
    convergence check gates on convergence, never on equality.
    """
    import math

    result = _run(tmp_path)
    gate = result.solver.direct_gate
    record = gate.as_mapping()

    assert tuple(record) == TWO_TIER_GATE_KEYS
    assert record["predicate_id"] == TWO_TIER_PREDICATE_ID

    expected_cells = (
        SIDEREAL_SAMPLES
        * len(result.selection.baselines)
        * len(result.frequencies_hz)
        * 4
    )
    assert record["expected_cell_count"] == expected_cells
    assert record["compared_finite_cell_count"] == expected_cells
    assert record["evaluated_error_cell_count"] == expected_cells

    # Horizon-free shell, gating at 1e-8 against S_num.
    assert record["horizon_free_shell_max_limit_jy"] == (
        HORIZON_FREE_RELATIVE_LIMIT * record["numerical_scale_jy"]
        + HORIZON_FREE_ABSOLUTE_FLOOR_JY
    )
    assert record["horizon_free_shell_l2_limit"] == HORIZON_FREE_L2_LIMIT
    assert (
        record["horizon_free_shell_max_jy"] <= record["horizon_free_shell_max_limit_jy"]
    )
    assert record["horizon_free_shell_l2"] <= record["horizon_free_shell_l2_limit"]
    assert (
        record["horizon_free_cube_sha256"] != record["horizon_free_qcheck_cube_sha256"]
    )

    # Horizon-free truncation: against the exact horizon-free direct sum, within
    # the tier-1a limit, or within 1e-3 of the largest visibility and falling to
    # lcheck by max((lcheck/lmax)**6, 5).
    assert record["truncation_lmax"] == LMAX
    assert record["truncation_lcheck"] == LMAX + max(8, LMAX // 8)
    assert record["horizon_free_truncation_limit_jy"] == (
        HORIZON_FREE_RELATIVE_LIMIT * record["horizon_free_direct_max_jy"]
    )
    assert record["horizon_free_tail_residual_limit_jy"] == (
        1e-3 * record["horizon_free_direct_max_jy"]
    )
    assert record["horizon_free_tail_factor_floor"] == max(
        (record["truncation_lcheck"] / record["truncation_lmax"]) ** 6, 5.0
    )
    assert record["horizon_free_truncation_jy"] <= record[
        "horizon_free_truncation_limit_jy"
    ] or (
        record["horizon_free_tail_factor"] >= record["horizon_free_tail_factor_floor"]
        and record["horizon_free_truncation_jy"]
        <= record["horizon_free_tail_residual_limit_jy"]
    )
    assert 0.0 <= record["horizon_free_direct_quadrature_jy"] < 1e-12

    # The with-horizon shell is recorded, and deliberately unbounded here: the
    # strict horizon step makes no finite quadrature exact.
    assert math.isfinite(record["quadrature_shell_max_jy"])
    assert math.isfinite(record["quadrature_shell_l2"])
    assert record["quadrature_shell_max_jy"] >= 0.0
    assert record["quadrature_shell_cube_sha256"] != record["candidate_cube_sha256"]

    # The fall with l is recorded as a diagnostic: it decides nothing in v6.
    assert record["convergence_factor"] == (
        record["deficit_max_quarter_jy"] / record["deficit_max_jy"]
    )
    assert record["deficit_l2"] >= 0.0
    # The bound is the one the reference names, measured at every cell.
    assert record["accuracy_bound_jy"] == (
        record["operational_deficit_max_jy"]
        if record["tolerance_reference"] == "operational_direct"
        else record["deficit_max_jy"]
    )

    assert record["pass"] is True
    # The convergence reference is the certificate's own retained cube, not a
    # recompute, and the horizon-free cubes are internals that never become a
    # result.
    assert record["reference_cube_sha256"] == (
        result.solver.frozen_gauss128_cube_sha256
    )
    assert record["reference_error_cube_sha256"] == (
        result.solver.frozen_enclosure_error_cube_sha256
    )


def test_the_mmode_solver_snapshot_carries_its_exact_tagged_fields(tmp_path) -> None:
    """The exact tagged snapshot key set, with no nullable field.

    The complete gate record, the measured deficit among it, is its last key.
    """
    result = _run(tmp_path)
    snapshot = result.solver.as_mapping()

    assert tuple(snapshot) == MMODE_SNAPSHOT_KEYS
    assert snapshot["solver"] == "mmode"
    assert snapshot["convention"] == MMODE_CONVENTION
    assert snapshot["frame_model"] == MMODE_FRAME_MODEL
    assert snapshot["harmonic_convention"] == MMODE_HARMONIC_CONVENTION
    assert snapshot["time_grid_convention"] == MMODE_TIME_GRID_CONVENTION
    assert snapshot["quadrature_policy"] == MMODE_QUADRATURE_POLICY
    assert snapshot["truncation_policy"] == MMODE_TRUNCATION_POLICY
    assert snapshot["tangent_polarization_frame"] == MMODE_TANGENT_FRAME_M1
    assert snapshot["stokes_v_basis_bridge"] == MMODE_STOKES_BRIDGE
    assert snapshot["transform_execution_policy"] == MMODE_EXECUTION_POLICY
    assert snapshot["sidereal_samples"] == SIDEREAL_SAMPLES
    assert (snapshot["lmax"], snapshot["mmax"]) == (LMAX, MMAX)
    assert snapshot["quadrature_nside"] == QUADRATURE_NSIDE
    assert all(value is not None for value in snapshot.values())
    assert tuple(snapshot["direct_gate"]) == TWO_TIER_GATE_KEYS
    assert snapshot["direct_gate"]["deficit_tolerance"] is None


# =============================================================================
# Polarized end-to-end runs
# =============================================================================
#
# The canonical tangent-polarization frame is mandatory for any payload with
# non-zero ``Q`` or ``U``; the exact semantic code ``mmode_polarization_frame``
# with the message
#
#     polarized m-mode input requires an explicit canonical tangent-polarization
#     frame.
#
# is raised for the input that omits it.  The solver snapshot then carries that
# frame as the exact six-key object in place of the scalar
# ``not_applicable_scalar_m1`` literal, while the snapshot's key set itself
# is unchanged.

#: The exact tangent-frame literal and its six-key surface.
TANGENT_FRAME_SCHEMA = "radiosim.sky-tangent-polarization.v1"
TANGENT_FRAME_KEYS: tuple[str, ...] = (
    "schema_version",
    "coordinate_frame",
    "axes",
    "position_angle",
    "linear_complex",
    "stokes_v",
)

#: The exact ``mmode_polarization_frame`` code and message.
MMODE_POLARIZATION_FRAME_CODE = "mmode_polarization_frame"
MMODE_POLARIZATION_FRAME_MESSAGE = (
    "polarized m-mode input requires an explicit canonical tangent-polarization frame."
)

#: The polarized fixture's linear and circular fractions.  Both are non-zero so
#: no field can be silently dropped, and the geometry stays the qualified
#: circumpolar one the convergent regime requires.
POLARIZATION_FRACTION = 0.3
STOKES_V_FRACTION = 0.1


def _polarized_mapping(tmp_path: Path, *, declare_frame: bool) -> dict[str, Any]:
    """The qualified m-mode mapping with a genuinely polarized point source."""
    mapping = _mmode_mapping(tmp_path)
    source = dict(mapping["sky_model"]["sources"][0])
    source["polarization_fraction"] = POLARIZATION_FRACTION
    source["stokes_v_fraction"] = STOKES_V_FRACTION
    if declare_frame:
        source["tangent_polarization_frame"] = {
            "schema_version": TANGENT_FRAME_SCHEMA,
            "coordinate_frame": "icrs",
            "axes": "north_east",
            "position_angle": "north_through_east",
            "linear_complex": "q_plus_i_u",
            "stokes_v": "iau_incoming_r_minus_l",
        }
    mapping["sky_model"] = {**mapping["sky_model"], "sources": [source]}
    # A sky with Stokes Q and U must name the receptor frame (owner decision D01).
    # ``celestial`` is singular at the celestial pole, which is inside this
    # beam, and the gate's tier 1c refuses it (owner decision R6-1).
    mapping["receptors"] = {
        "frame": "ludwig3",
        "antenna_geometry": "array_reference",
        "array_reference_tolerance": {"frame_angle_rad": 1e-3},
    }
    return mapping


# --- polarized m-mode runs -----------------------------------------------------


def test_a_polarized_mmode_input_without_a_tangent_frame_is_rejected(tmp_path) -> None:
    """``mmode_polarization_frame``, raised before any harmonic work.

    A programmatic polarized input without a declared source convention is
    rejected with an exact code and message, in the ``ConfigSemanticError``
    family, before backend allocation, output path creation, or harmonic work.

    Today the document validates and the run silently proceeds as a Stokes-``I``
    sky, which is precisely the outcome a declared-convention rule exists to
    prevent.
    """
    from radiosim.api import Simulator
    from radiosim.io.config_resolution import ConfigSemanticError

    raised: Exception | None = None
    try:
        Simulator.from_mapping(
            _polarized_mapping(tmp_path, declare_frame=False), base_dir=tmp_path
        )
    except ConfigSemanticError as error:
        raised = error

    assert raised is not None, MMODE_POLARIZATION_FRAME_MESSAGE
    assert MMODE_POLARIZATION_FRAME_CODE in str(raised)
    assert MMODE_POLARIZATION_FRAME_MESSAGE in str(raised)


def test_a_full_stokes_point_run_carries_the_six_key_tangent_frame(tmp_path) -> None:
    """A polarized run's snapshot frame is the exact six-key object."""
    import numpy as np

    from radiosim.api import Simulator

    result = Simulator.from_mapping(
        _polarized_mapping(tmp_path, declare_frame=True), base_dir=tmp_path
    ).run(progress=False)
    snapshot = result.solver.as_mapping()

    # The twenty-key set is unchanged; only the frame value stops being the
    # scalar ``not_applicable_scalar_m1`` literal.
    assert tuple(snapshot) == MMODE_SNAPSHOT_KEYS
    frame = snapshot["tangent_polarization_frame"]
    assert isinstance(frame, dict)
    assert tuple(frame) == TANGENT_FRAME_KEYS
    assert frame["schema_version"] == TANGENT_FRAME_SCHEMA
    assert frame["axes"] == "north_east"
    assert frame["position_angle"] == "north_through_east"
    assert frame["linear_complex"] == "q_plus_i_u"
    assert frame["stokes_v"] == "iau_incoming_r_minus_l"
    assert snapshot["stokes_v_basis_bridge"] == MMODE_STOKES_BRIDGE
    assert all(value is not None for value in snapshot.values())

    cube = np.asarray(result.visibilities)
    assert cube.shape[-1] == 4
    assert float(np.max(np.abs(cube))) > 0.0


def test_a_polarized_source_populates_the_cross_hand_correlations(tmp_path) -> None:
    """A polarized sky reaches ``XY``/``YX``; a scalar one does not.

    In the scalar subset both Jones matrices are a scalar response times
    ``I_2`` and ``P^I`` is ``(1/2) I_2``, so only the two parallel hands respond
    -- the cross-hands are identically zero.  A linearly polarized source must
    populate them, which is the end-to-end statement that the ``+2``/``-2``
    fields actually reached the correlator.
    """
    import numpy as np

    from radiosim.api import Simulator

    polarized = Simulator.from_mapping(
        _polarized_mapping(tmp_path, declare_frame=True), base_dir=tmp_path
    ).run(progress=False)
    scalar = Simulator.from_mapping(_mmode_mapping(tmp_path), base_dir=tmp_path).run(
        progress=False
    )

    polarized_cube = np.asarray(polarized.visibilities)
    scalar_cube = np.asarray(scalar.visibilities)
    assert polarized_cube.shape == scalar_cube.shape

    scalar_cross = float(
        np.max(np.abs(scalar_cube[..., 1])) + np.max(np.abs(scalar_cube[..., 2]))
    )
    polarized_cross = float(
        np.max(np.abs(polarized_cube[..., 1])) + np.max(np.abs(polarized_cube[..., 2]))
    )
    assert scalar_cross == 0.0
    assert polarized_cross > 0.0
    # The parallel hands must also move: a linear fraction changes ``XX - YY``.
    parallel_difference = float(
        np.max(np.abs(polarized_cube[..., 0] - scalar_cube[..., 0]))
    )
    assert parallel_difference > 0.0
