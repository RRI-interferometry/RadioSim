"""Tier 1c of the m-mode truncation gate: horizon-free convergence in ``l``.

Tier 1a compares two quadratures of one truncated harmonic sum, so a kernel
that converges slowly in ``l`` passes it. That is review finding N1: a polarized
``celestial`` run with a scalar beam, whose receptor basis is singular at the
celestial pole inside the beam, converges about as ``l**-2``. Under gate ``v5``
tier 1c refused it (owner answer R6-1); since ``v6`` (owner decision of
2026-12-24) tier 1c is recorded and the run's tolerance decides through tier 2's
measured error, which includes the unconverged part. Tier 1c measures the horizon-free
``qcheck`` cube at ``lmax`` and at ``lcheck`` against the exact horizon-free
direct sum, and passes when the residual at ``lmax`` is at most ``1e-8`` of the
largest direct visibility ``V``, or is at most ``1e-3 * V`` and falls to ``lcheck``
by at least ``max((lcheck / lmax) ** 6, 5)``. Both limits scale with the sky.
These tests read the tier's recorded outcome, ``tier_1c_pass``.

The fixture is the three-antenna one of ``test_mmode_receptor_frames``
(baselines 4.0, 3.4 and 3.9 m, 2.5 m dishes, 50 MHz, latitude -30.7 deg, two
circumpolar polarized sources, 49 samples, quadrature ``nside`` 8).
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from radiosim.core.mmode.types import MMODE_EXPANSION_TANGENT_FRAME
from tests.support import mmode_oracle as oracle
from tests.unit.test_core.test_mmode_receptor_frames import (
    SHORT_DIPOLE,
    oracle_sources,
    solve_request,
)

#: The order and the minimum of the floor the gate applies over ``lmax..lcheck``.
TAIL_ORDER = 6.0
TAIL_FACTOR_MINIMUM = 5.0


def _ledger(request: Any, lmax: int, *, windows: bool = False) -> dict[str, Any]:
    from radiosim.core.mmode import solver
    from radiosim.core.mmode.types import derive_mmode_dimensions

    grid, frame, context = oracle.frozen_setup(request)
    nside = int(request.mmode.quadrature_nside)
    # mmax stays below 2 * nside, off the quadrature's azimuth alias.
    dimensions = derive_mmode_dimensions(
        lmax=lmax, mmax=min(lmax, 2 * nside - 1), quadrature_nside=nside
    )
    cirs, stokes, icrs = solver._resolve_point_component(  # pyright: ignore[reportPrivateUsage]
        request, frame, context, lmax=lmax
    )
    if windows:
        pole_window, zenith_window = solver.singular_window_extents(frame, cirs)
        context = dataclasses.replace(
            context, pole_window=pole_window, zenith_window=zenith_window
        )
    ledger = solver.build_direction_ledger(
        frame=frame,
        dimensions=dimensions,
        point_cirs=cirs,
        point_stokes=stokes,
        point_icrs=icrs,
        native_cirs=np.zeros((0, 3)),
        native_stokes=np.zeros((0, context.n_frequencies, 4)),
        native_icrs=np.zeros((0, 2)),
    )
    return {
        "grid": grid,
        "frame": frame,
        "context": context,
        "dimensions": dimensions,
        "cirs": cirs,
        "stokes": stokes,
        "ledger": ledger,
    }


def _tier_one_c(request: Any, *, lmax: int, windows: bool = False) -> Any:
    """Return the gate record whose tiers 1a and 1c are the run's own.

    Tiers 1b and 2 are given an exact candidate so that only tiers 1a and 1c
    decide what ``tier_1c_pass`` records.  Without ``windows`` the kernel keeps its receptor basis's singular
    points, as a run does whose sources come too close to them.
    """
    from radiosim.core.mmode import solver
    from radiosim.core.mmode.harmonics import (
        polarized_packed_block_table,
        scalar_packed_block_table,
    )

    state = _ledger(request, lmax, windows=windows)
    grid, frame, context = state["grid"], state["frame"], state["context"]
    dimensions, stokes = state["dimensions"], state["stokes"]
    polarized = solver._payload_is_polarized(stokes)  # pyright: ignore[reportPrivateUsage]

    def table(level: int, orders: int) -> Any:
        builder = (
            polarized_packed_block_table if polarized else scalar_packed_block_table
        )
        return builder(lmax=level, mmax=orders)

    def horizon_free(level_table: Any, nside: int) -> np.ndarray:
        if polarized:
            sky = solver.polarized_point_sky_coefficients(
                table=level_table,
                cirs=state["cirs"],
                stokes_per_frequency=stokes,
                tangent_frame=MMODE_EXPANSION_TANGENT_FRAME,
            )
        else:
            sky = solver.point_sky_coefficients(
                table=level_table,
                cirs=state["cirs"],
                flux_per_frequency=stokes[:, :, 0].T,
            )
        return solver.contract_and_synthesize(
            grid=grid,
            table=level_table,
            transfer=solver.build_production_transfer(
                context=context,
                frame=frame,
                nside=nside,
                table=level_table,
                horizon=False,
            ),
            sky=sky,
            mmax=level_table.mmax,
        )

    production = table(lmax, dimensions.mmax)
    check = table(dimensions.lcheck, dimensions.mcheck)
    exact = solver.horizon_free_direct_cube(
        grid=grid, frame=frame, context=context, directions=state["ledger"], order=128
    )
    coarse = solver.horizon_free_direct_cube(
        grid=grid, frame=frame, context=context, directions=state["ledger"], order=64
    )
    return solver.evaluate_two_tier_gate(
        mmode_cube=exact,
        horizon_free_cube=horizon_free(production, dimensions.quadrature_nside),
        horizon_free_qcheck_cube=horizon_free(production, dimensions.qcheck),
        quadrature_shell_cube=exact,
        frozen_gauss128=exact,
        frozen_enclosure_error=np.zeros(exact.shape),
        operational_gauss128=exact,
        operational_enclosure_error=np.zeros(exact.shape),
        deficit_max_quarter_jy=0.4,
        deficit_max_half_jy=0.2,
        horizon_free_check_cube=horizon_free(check, dimensions.qcheck),
        horizon_free_direct=exact,
        horizon_free_direct_quadrature_jy=float(np.max(np.abs(exact - coarse))),
        truncation_lmax=lmax,
        truncation_lcheck=dimensions.lcheck,
        deficit_tolerance=None,
    )


@pytest.mark.parametrize(
    ("frame", "beams"), [("celestial", None), (None, SHORT_DIPOLE)]
)
def test_the_horizon_free_direct_sum_matches_an_independent_one(
    tmp_path: Path, frame: str | None, beams: dict[str, Any] | None
) -> None:
    """Tier 1c's reference against the independent vector-geometry direct sum."""
    from radiosim.core.mmode import solver

    request = solve_request(tmp_path, frame=frame, beams=beams)
    state = _ledger(request, 16)
    cube = solver.horizon_free_direct_cube(
        grid=state["grid"],
        frame=state["frame"],
        context=state["context"],
        directions=state["ledger"],
        order=128,
    )
    expected = oracle.direct_oracle_cube(
        request,
        state["grid"],
        state["frame"],
        sources=oracle_sources(),
        receptor_frame=frame or "celestial",
        beam_kind="scalar" if beams is None else "dipole",
    )
    assert oracle.relative(cube, expected) < 1e-12


@pytest.mark.parametrize(
    ("frame", "polarized", "lmax", "low", "high"),
    [
        # Measured residuals 2.27e-2 Jy at 16 and 5.91e-3 Jy at 24; tail
        # factors 3.85 and 0.80 against floors 11.4 and 5.62.
        ("celestial", True, 16, 1e-2, 5e-2),
        ("celestial", True, 24, 2e-3, 2e-2),
        # The zenith vortex: 8.4e-3 Jy, tail factor 1.7.
        ("az_za", True, 16, 2e-3, 3e-2),
    ],
)
def test_tier_one_c_refuses_a_frame_singular_inside_the_beam(
    tmp_path: Path,
    frame: str,
    polarized: bool,
    lmax: int,
    low: float,
    high: float,
) -> None:
    """The residual is real and the tail falls far slower than the floor."""
    from radiosim.core.mmode.solver import MModeTruncationGateFailed

    record = _tier_one_c(
        solve_request(tmp_path, frame=frame, polarized=polarized), lmax=lmax
    )
    assert low < record.horizon_free_truncation_jy < high
    assert record.horizon_free_truncation_jy > record.horizon_free_truncation_limit_jy
    assert record.horizon_free_tail_factor < record.horizon_free_tail_factor_floor
    assert record.horizon_free_tail_factor_floor == max(
        (record.truncation_lcheck / lmax) ** TAIL_ORDER, TAIL_FACTOR_MINIMUM
    )
    assert record.tier_1c_pass is False
    message = str(MModeTruncationGateFailed(record))
    assert f"has not converged at lmax={lmax}" in message
    assert "execution.simulator='rime'" in message


@pytest.mark.parametrize(
    ("frame", "lmax", "nside"), [("az_za", 24, 16), ("az_za", 32, 16)]
)
def test_the_windowed_singular_basis_converges(
    tmp_path: Path, frame: str, lmax: int, nside: int
) -> None:
    """The gate passes the same sky once the kernel is smooth at the zenith.

    The sources pass the zenith at 31.3 degrees.  Without the window the
    residual is a few 1e-3 of the largest visibility and falls too slowly.
    """
    from radiosim import Simulator
    from tests.unit.test_core.test_mmode_receptor_frames import mmode_mapping

    mapping = mmode_mapping(tmp_path, frame=frame, samples=81)
    mapping["execution"]["mmode"].update(
        lmax=lmax, mmax=min(lmax, 2 * nside - 1), quadrature_nside=nside
    )
    simulator = Simulator.from_mapping(mapping, base_dir=tmp_path)
    _ = simulator.setup()
    request = simulator.build_solve_request()
    assert _tier_one_c(request, lmax=lmax).tier_1c_pass is False
    record = _tier_one_c(request, lmax=lmax, windows=True)
    assert record.horizon_free_truncation_jy < (
        record.horizon_free_tail_residual_limit_jy
    )
    assert record.tier_1c_pass is True


@pytest.mark.parametrize(
    ("frame", "beams", "polarized"),
    [
        # Residual 4.0e-4 Jy from the ablation's ludwig3 window, tail factor
        # about 7e3 against 11.4.
        ("ludwig3", None, True),
        ("ludwig3", None, False),
        # Within the tier-1a limit, or a tail factor above 1e5.
        ("celestial", None, False),
        (None, SHORT_DIPOLE, True),
    ],
)
def test_tier_one_c_passes_the_runs_that_converge(
    tmp_path: Path,
    frame: str | None,
    beams: dict[str, Any] | None,
    polarized: bool,
) -> None:
    """Regular frames, the unpolarized sky and the short dipole keep passing."""
    record = _tier_one_c(
        solve_request(tmp_path, frame=frame, beams=beams, polarized=polarized),
        lmax=16,
    )
    assert (
        record.horizon_free_truncation_jy <= record.horizon_free_truncation_limit_jy
        or record.horizon_free_tail_factor
        >= 10.0 * record.horizon_free_tail_factor_floor
    )
    assert record.horizon_free_direct_quadrature_jy < 1e-13
    assert record.tier_1c_pass is True


#: Review finding R3-1's geometry: two antennas 19.8 m apart along (14, 14, 0),
#: three circumpolar polarized sources.
LONG_BASELINE_LAYOUT = (
    "Name Number BeamID E N U Diameter\n"
    "ANT0 0 0 0.0 0.0 0.0 2.5\n"
    "ANT1 1 0 14.0 14.0 0.0 2.5\n"
)
LONG_BASELINE_POINTS = (
    ("S0", 30.0, -65.0, 2.0, 0.30, -0.20, 0.05),
    ("S1", 150.0, -75.0, 1.0, -0.10, 0.25, -0.03),
    ("S2", 270.0, -82.0, 1.5, 0.2, 0.1, 0.0),
)


@pytest.mark.parametrize(
    ("frame", "polarized"),
    [("celestial", True), ("celestial", False), ("ludwig3", True)],
)
def test_a_fast_tail_does_not_pass_an_unconverged_sum(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    frame: str,
    polarized: bool,
) -> None:
    """R3-1: the smooth part is unresolved at ``lmax = 20`` and falls fast.

    Measured (quadrature ``nside`` 16, 65 samples): see the assertions; on 49
    samples the residuals are 0.35, 0.32 and 0.30 of the largest visibility,
    with tail factors 15.4, 248 and 128 against a floor of 7.53. The round-3
    tier passed all three; the residual bound refuses them.
    """
    from radiosim import Simulator
    from tests.unit.test_core import test_mmode_receptor_frames as frames

    monkeypatch.setattr(frames, "LAYOUT", LONG_BASELINE_LAYOUT)
    monkeypatch.setattr(frames, "POINTS", LONG_BASELINE_POINTS)
    mapping = frames.mmode_mapping(
        tmp_path, frame=frame, polarized=polarized, samples=65
    )
    mapping["execution"]["mmode"].update(lmax=20, mmax=20, quadrature_nside=16)
    simulator = Simulator.from_mapping(mapping, base_dir=tmp_path)
    _ = simulator.setup()
    record = _tier_one_c(simulator.build_solve_request(), lmax=20)
    assert record.horizon_free_tail_factor >= record.horizon_free_tail_factor_floor
    assert record.horizon_free_truncation_jy > (
        100.0 * record.horizon_free_tail_residual_limit_jy
    )
    assert record.tier_1c_pass is False


def _scaled(points: tuple[tuple[Any, ...], ...], factor: float) -> tuple[Any, ...]:
    return tuple(
        (name, ra, dec, *(factor * value for value in stokes))
        for name, ra, dec, *stokes in points
    )


@pytest.mark.parametrize(
    ("case", "outcome"),
    [
        # Refused on the slow tail.
        ("celestial_polarized_fixture", "failed"),
        # Refused on the residual bound with a fast tail: review finding R3-1,
        # which passed with every flux times 1e-3 before (R4-1).
        ("celestial_polarized_long_baseline", "failed"),
        # Passed on the tail, with the ludwig3 window residual.
        ("ludwig3_polarized_fixture", "tail"),
        # Passed within the first limit.
        ("celestial_unpolarized_fixture", "limit"),
    ],
)
def test_tier_one_c_decides_the_same_for_a_sky_scaled_by_any_factor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
    outcome: str,
) -> None:
    """The forward model is linear in flux, and so is every tier-1c limit."""
    from radiosim import Simulator
    from radiosim.core.mmode import solver
    from tests.unit.test_core import test_mmode_receptor_frames as frames

    long_baseline = case.endswith("long_baseline")
    frame = case.split("_")[0]
    polarized = "_polarized_" in case
    base_points = LONG_BASELINE_POINTS if long_baseline else frames.POINTS
    lmax = 20 if long_baseline else 16
    records: list[solver.DirectGateRecord] = []
    for factor in (1e-3, 1.0, 1e3):
        monkeypatch.setattr(frames, "POINTS", _scaled(base_points, factor))
        if long_baseline:
            monkeypatch.setattr(frames, "LAYOUT", LONG_BASELINE_LAYOUT)
        root = tmp_path / f"x{factor:g}"
        mapping = frames.mmode_mapping(
            root,
            frame=frame,
            polarized=polarized,
            samples=65 if long_baseline else 49,
        )
        mapping["execution"]["mmode"].update(
            lmax=lmax,
            mmax=min(lmax, 31 if long_baseline else 15),
            quadrature_nside=16 if long_baseline else 8,
        )
        simulator = Simulator.from_mapping(mapping, base_dir=root)
        _ = simulator.setup()
        records.append(_tier_one_c(simulator.build_solve_request(), lmax=lmax))
    outcomes = [solver._tier_one_c_outcome(record) for record in records]  # pyright: ignore[reportPrivateUsage]
    assert outcomes == [outcome] * 3
    relative = [
        record.horizon_free_truncation_jy / record.horizon_free_direct_max_jy
        for record in records
    ]
    # A residual of 1e-8 of the largest visibility is a difference of order-one
    # numbers, so rounding moves it by about 1e-8 of itself.
    assert max(relative) / min(relative) < 1.0 + 1e-6
    if outcome != "limit":
        # Within the first limit the residual at lcheck is at rounding noise,
        # so the tail factor is not a measured quantity there.
        tails = [record.horizon_free_tail_factor for record in records]
        assert max(tails) / min(tails) < 1.0 + 1e-6


def test_a_polarized_celestial_run_is_refused_before_a_result_exists(
    tmp_path: Path,
) -> None:
    """The public path: review finding N1 is a refusal, not a disclosed deficit.

    The unconverged horizon-free sum shows in tier 2's measured bound, which a
    stated tolerance of ``1e-3`` refuses; the message leads with the bound and
    then gives tier 1c's diagnosis and remedies.
    """
    from radiosim import Simulator
    from radiosim.core.mmode.solver import MModeTruncationGateFailed
    from tests.unit.test_core.test_mmode_receptor_frames import mmode_mapping

    mapping = mmode_mapping(tmp_path, frame="celestial")
    mapping["execution"]["mmode"]["deficit_tolerance"] = 1e-3
    simulator = Simulator.from_mapping(mapping, base_dir=tmp_path)
    with pytest.raises(MModeTruncationGateFailed) as raised:
        _ = simulator.run(progress=False)
    message = str(raised.value)
    gate = raised.value.gate
    assert 1e-2 < gate.horizon_free_truncation_jy < 5e-2
    assert gate.tier_1c_pass is False
    assert gate.tier_2_pass is False
    assert gate.accuracy_bound_jy > 1e-3 * gate.reference_max_jy
    assert message.startswith(
        "execution.simulator='mmode' gate failed: the published cube differs "
        "from the operational direct sum"
    )
    assert "the horizon-free harmonic sum has not converged at lmax=16" in message
    assert "it falls slowly" in message
    assert "receptors.frame 'ludwig3'" in message
    assert simulator.result is None
