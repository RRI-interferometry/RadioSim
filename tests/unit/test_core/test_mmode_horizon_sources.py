"""m-mode sources near and across the horizon, and near a singular receptor basis.

The sky of a solve is a sum of delta functions, so a cube reads the kernel only
where its sources go.  A source that stays above the horizon all day therefore
takes the transfer without the horizon's step, one that rises or sets takes the
transfer with it, and one that never rises contributes nothing.  The frame
certificate bounds the first two kinds alike.

The fixture is the three-antenna one of ``test_mmode_receptor_frames`` (baselines
4.0, 3.4 and 3.9 m, 50 MHz, latitude -30.7 deg, 49 samples) under the short
dipole, whose response at the horizon is as large as at the zenith for one
polarization.  Except in the slow test the certificate is built for the sources
alone: the transfer nodes it also censuses do not enter any cube.
"""

from __future__ import annotations

import math
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from radiosim import Simulator
from radiosim.core.mmode import solver
from tests.support import mmode_oracle as oracle
from tests.unit.test_core import test_mmode_receptor_frames as frames
from tests.unit.test_core.test_mmode_healpix_sky import _rime_exposure_average

#: The frozen-frame error left against ``rime``, as a fraction of the largest
#: visibility; 2.7e-6 measured on this fixture.
FRAME_BOUND = 5e-6


def _mapping(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    declinations: tuple[float, ...],
    *,
    nside: int = 16,
    lmax: int = 16,
    samples: int = 49,
    beams: dict[str, Any] | None = frames.SHORT_DIPOLE,
    frame: str | None = None,
    execution: dict[str, Any] | None = None,
) -> dict[str, Any]:
    points = tuple(
        (f"P{index}", 120.0 + 37.0 * index, dec, 1.1, 0.22, -0.165, 0.033)
        for index, dec in enumerate(declinations)
    )
    monkeypatch.setattr(frames, "POINTS", points)
    mapping = frames.mmode_mapping(root, beams=beams, frame=frame, samples=samples)
    mapping["execution"]["mmode"].update(
        lmax=lmax, mmax=min(lmax, 2 * nside - 1), quadrature_nside=nside
    )
    mapping["execution"].update(execution or {})
    return mapping


def _sources_only_certificate(patch: pytest.MonkeyPatch) -> None:
    build = solver.build_frame_certificate

    def sources_only(**arguments: Any) -> Any:
        arguments["directions"] = tuple(
            row for row in arguments["directions"] if row.is_direct_contributor
        )
        return build(**arguments)

    patch.setattr(solver, "build_frame_certificate", sources_only)


def _solve(
    root: Path, monkeypatch: pytest.MonkeyPatch, *args: Any, **kwargs: Any
) -> tuple[Any, dict[str, Any]]:
    """Run the pipeline with a certificate over the sources alone."""
    simulator = Simulator.from_mapping(
        _mapping(root, monkeypatch, *args, **kwargs), base_dir=root
    )
    _ = simulator.setup()
    request = simulator.build_solve_request()
    with monkeypatch.context() as patch:
        _sources_only_certificate(patch)
        return request, solver._mmode_pipeline(request)  # pyright: ignore[reportPrivateUsage]


def _against_rime(request: Any, cube: np.ndarray) -> tuple[np.ndarray, float]:
    expected = _rime_exposure_average(request)
    expected = expected.reshape(*expected.shape[:3], 4)
    scale = float(np.max(np.abs(expected)))
    return np.max(np.abs(cube - expected), axis=(1, 2, 3)) / scale, scale


# --- the certificate ----------------------------------------------------------------


def test_a_piece_beside_a_root_takes_the_sign_of_its_side(tmp_path: Path) -> None:
    """The bound of a whole piece can straddle zero where its values do not."""
    from radiosim.core.mmode.frame import build_frozen_frame, frozen_horizon_trajectory

    frame = build_frozen_frame(
        start_time="2025-01-01T00:00:00",
        longitude_deg=21.4,
        latitude_deg=-30.7,
        height_m=1000.0,
    )
    half = Fraction(1, 98)
    straddles = 0
    for declination in (-50.0, -30.0, 0.0, 20.0, 50.0):
        cirs = frame.cirs_directions(2.0, math.radians(declination))[0]
        trajectory = frozen_horizon_trajectory(
            frame, cirs, horizon_lo=-half, horizon_hi=1 - half
        )
        assert len(trajectory.roots) == 2
        for root in trajectory.roots:
            before = (root.turn_lo - 2 * half, root.turn_lo)
            after = (root.turn_hi, root.turn_hi + 2 * half)
            rising = root.orientation == "rising"
            classify = solver._classify_piece  # pyright: ignore[reportPrivateUsage]
            assert classify(trajectory, *after) == (
                "smooth_above" if rising else "smooth_below"
            )
            assert classify(trajectory, *before) == (
                "smooth_below" if rising else "smooth_above"
            )
            assert classify(trajectory, root.turn_lo, root.turn_hi) == "root_enclosure"
            for piece in (before, after):
                low, high = trajectory.value_interval(*piece)
                straddles += low <= 0.0 < high
    assert straddles >= 5


@pytest.mark.parametrize("declination", [-30.0, 20.0])
def test_a_source_that_crosses_the_horizon_passes_under_a_full_efield_beam(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, declination: float
) -> None:
    """Both refused before: the certificate put a whole exposure under its disk.

    ``rime`` is averaged with eight nodes per exposure, which does not resolve
    the step inside the two exposures the source crosses in; everywhere else the
    certificate's direct cube is ``rime``.
    """
    request, solved = _solve(tmp_path, monkeypatch, (declination,))
    certificate, gate = solved["certificate"], solved["gate"]
    assert certificate.passed
    row = certificate.row
    assert row["horizon_paired_root_count"] == 2
    assert float(np.max(certificate.frozen_enclosure_error)) < 1e-9
    assert row["cube_max_jy"] < 0.1 * row["cube_limit_jy"]

    difference, _scale = _against_rime(request, certificate.frozen_gauss128)
    crossed = {
        index
        for index in range(49)
        for root in row["horizon_root_pair_rows"][0]["pairs"]
        if solved["grid"].exposure_turns(index)[0]
        <= Fraction(root["frozen_root_turn_lo"])
        <= solved["grid"].exposure_turns(index)[1]
    }
    assert len(crossed) == 2
    whole = np.array([index not in crossed for index in range(49)])
    assert float(np.max(difference[whole])) < FRAME_BOUND
    assert float(np.max(difference[~whole])) > 1e-3

    # The quadrature of the horizon's step is converged, so the deficit is the
    # truncation of the harmonic sum alone.
    assert gate.pass_
    assert gate.quadrature_shell_max_jy < 1e-11
    assert 0.1 < gate.deficit_max_jy / gate.reference_max_jy < 0.2


def _solve_with_tolerance(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    declinations: tuple[float, ...],
    tolerance: float | str,
    **kwargs: Any,
) -> dict[str, Any]:
    """:func:`_solve` with ``execution.mmode.deficit_tolerance`` set."""
    root.mkdir(parents=True, exist_ok=True)
    mapping = _mapping(root, monkeypatch, declinations, **kwargs)
    mapping["execution"]["mmode"]["deficit_tolerance"] = tolerance
    simulator = Simulator.from_mapping(mapping, base_dir=root)
    _ = simulator.setup()
    request = simulator.build_solve_request()
    with monkeypatch.context() as patch:
        _sources_only_certificate(patch)
        return solver._mmode_pipeline(request)  # pyright: ignore[reportPrivateUsage]


def test_a_source_that_grazes_the_horizon_is_refused_by_a_tolerance_below_its_bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Dec -59 sets 0.3 degrees below the horizon for part of an exposure or two.

    The certificate passes it; the harmonic sum along a track that runs beside
    the step leaves almost half the largest visibility unresolved at
    ``lmax = 16``, and the measured bound says so.
    """
    solved = _solve_with_tolerance(tmp_path, monkeypatch, (-59.0,), 0.4)
    assert solved["certificate"].passed
    gate = solved["gate"]
    assert 0.4 < gate.accuracy_bound_jy / gate.reference_max_jy < 0.6
    assert gate.tier_2_pass is False
    assert gate.pass_ is False


def test_the_more_accurate_of_two_runs_is_never_the_one_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Row 87 finding D, reproduced on ``90423956``: one crossing source at
    Dec +45, ``recorded_only``; gate ``v5`` passed ``lmax`` 16 (0.231 of the
    largest visibility) and refused ``lmax`` 24 (0.174) because its deficit had
    not halved since ``lmax / 4``.  Under one tolerance between the two, ``v6``
    passes the more accurate run and refuses the other."""
    outcomes = {}
    for lmax, samples in ((16, 49), (24, 65)):
        gate = _solve_with_tolerance(
            tmp_path / f"l{lmax}",
            monkeypatch,
            (45.0,),
            0.2,
            lmax=lmax,
            samples=samples,
        )["gate"]
        outcomes[lmax] = (gate.accuracy_bound_jy / gate.reference_max_jy, gate.pass_)
    (coarse, coarse_pass), (fine, fine_pass) = outcomes[16], outcomes[24]
    assert fine < 0.2 < coarse
    assert fine_pass is True
    assert coarse_pass is False


# --- the split of the sky -----------------------------------------------------------


def test_a_source_close_to_the_horizon_that_never_sets_matches_rime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Dec -60 comes within 0.7 degrees; its cube missed ``rime`` by 44 per cent."""
    request, solved = _solve(tmp_path, monkeypatch, (-60.0,))
    assert solved["certificate"].passed
    assert solved["gate"].pass_
    assert solved["gate"].deficit_max_jy < 1e-6
    difference, _scale = _against_rime(request, solved["cube"])
    assert float(np.max(difference)) < FRAME_BOUND


def test_each_source_takes_the_transfer_of_its_own_class(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The cube of a mixed sky is the sum of its sources' own cubes."""
    declinations = (-75.0, 10.0, 80.0)
    _request, mixed = _solve(tmp_path / "all", monkeypatch, declinations)
    classes = solver._horizon_classes(  # pyright: ignore[reportPrivateUsage]
        mixed["frame"], mixed["point_cirs"]
    )
    assert classes.tolist() == ["up", "crossing", "down"]
    assert len(mixed["forward_parts"]) == 2
    table, stokes, cirs = mixed["table"], mixed["point_stokes"], mixed["point_cirs"]
    total = np.zeros_like(mixed["cube"])
    for index, horizon in ((0, False), (1, True)):
        total += solver.contract_and_synthesize(
            grid=mixed["grid"],
            table=table,
            transfer=solver.build_production_transfer(
                context=mixed["context"],
                frame=mixed["frame"],
                nside=16,
                table=table,
                horizon=horizon,
            ),
            sky=solver.polarized_point_sky_coefficients(
                table=table,
                cirs=cirs[index : index + 1],
                stokes_per_frequency=stokes[index : index + 1],
                tangent_frame=solver.MMODE_EXPANSION_TANGENT_FRAME,
            ),
            mmax=table.mmax,
        )
    scale = float(np.max(np.abs(total)))
    assert float(np.max(np.abs(mixed["cube"] - total))) < 1e-14 * scale
    # The one that never rises adds nothing, and would add as much as the others.
    assert mixed["certificate"].passed
    assert mixed["gate"].pass_


def test_the_dense_stages_run_on_the_selected_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every contraction gets the run's backend, and the cubes are NumPy's.

    ``rtol = 1e-12`` is the fixed backend predicate; 6e-16 measured for JAX-CPU,
    and Dask with whole-array chunks is bit-identical.
    """
    seen: list[str] = []
    contract = solver.contract_per_m_block

    def recorded(**arguments: Any) -> np.ndarray:
        seen.append(str(arguments["backend"].name))
        return contract(**arguments)

    monkeypatch.setattr(solver, "contract_per_m_block", recorded)
    cubes: dict[str, np.ndarray] = {}
    for name, execution in (
        ("numpy", {"backend": "numpy"}),
        ("jax", {"backend": "jax", "jax": {"device": "cpu"}}),
        ("dask", {"backend": "dask", "dask": {"chunks": "whole_array"}}),
    ):
        seen.clear()
        _request, solved = _solve(
            tmp_path / name,
            monkeypatch,
            (-75.0, 20.0),
            lmax=12,
            nside=8,
            execution=execution,
        )
        assert solved["gate"].pass_
        assert seen and all(entry.startswith(name) for entry in seen)
        cubes[name] = solved["cube"]
    scale = float(np.max(np.abs(cubes["numpy"])))
    assert float(np.max(np.abs(cubes["jax"] - cubes["numpy"]))) < 1e-12 * scale
    assert np.array_equal(cubes["dask"], cubes["numpy"])


def test_the_block_schedule_does_not_change_the_cube(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A budget of barely one block streams single baselines, bit for bit."""
    _request, roomy = _solve(
        tmp_path / "roomy", monkeypatch, (-75.0, 20.0), lmax=12, nside=8
    )
    least = solver.estimate_mmode_memory(
        n_baselines=3,
        n_frequencies=1,
        n_antennas=3,
        lmax=12,
        mmax=12,
        quadrature_nside=8,
        sidereal_samples=49,
        working_memory_bytes=1 << 40,
    ).one_block_minimum_bytes
    tight_block = {
        **frames.mmode_mapping(tmp_path / "m")["execution"]["mmode"],
        "lmax": 12,
        "mmax": 12,
        "quadrature_nside": 8,
    }
    baselines: list[int] = []
    contract = solver.contract_per_m_block

    def recorded(**arguments: Any) -> np.ndarray:
        baselines.append(int(arguments["transfer_block"].shape[0]))
        return contract(**arguments)

    with monkeypatch.context() as patch:
        patch.setattr(solver, "contract_per_m_block", recorded)
        _request, tight = _solve(
            tmp_path / "tight",
            monkeypatch,
            (-75.0, 20.0),
            lmax=12,
            nside=8,
            execution={"mmode": {**tight_block, "working_memory_bytes": least}},
        )
    assert set(baselines) == {1}
    assert np.array_equal(tight["cube"], roomy["cube"])
    with pytest.raises(ValueError, match="below the one-block minimum"):
        _solve(
            tmp_path / "less",
            monkeypatch,
            (-75.0, 20.0),
            lmax=12,
            nside=8,
            execution={"mmode": {**tight_block, "working_memory_bytes": least - 1}},
        )


def test_the_horizon_grid_integrates_the_visible_half_sphere() -> None:
    """Against closed forms of ``E^a N^b U^c`` over the half sphere."""
    from radiosim.core.mmode.transfer import horizon_quadrature_grid, quadrature_grid

    nodes, weights = horizon_quadrature_grid(4)
    assert nodes.shape == quadrature_grid(4)[0].shape
    assert float(np.min(nodes[:, 2])) > 0.0
    assert np.allclose(np.linalg.norm(nodes, axis=1), 1.0, atol=1e-15)

    def closed(a: int, b: int, c: int) -> float:
        if a % 2 or b % 2:
            return 0.0
        g = math.gamma
        return g((a + 1) / 2) * g((b + 1) / 2) * g((c + 1) / 2) / g((a + b + c + 3) / 2)

    for a, b, c in ((0, 0, 0), (0, 0, 1), (0, 0, 5), (2, 0, 1), (2, 4, 3), (1, 0, 1)):
        value = float(np.sum(weights * np.prod(nodes ** [a, b, c], axis=1)))
        assert value == pytest.approx(closed(a, b, c), abs=1e-13)
    with pytest.raises(ValueError, match="power of two"):
        horizon_quadrature_grid(3)


# --- singular receptor bases ---------------------------------------------------------


def test_the_windows_are_one_at_every_source_and_zero_at_the_singular_points(
    tmp_path: Path,
) -> None:
    import dataclasses

    request = frames.solve_request(tmp_path, frame="az_za")
    _grid, frame, context = oracle.frozen_setup(request)
    angles = np.radians([-75.0, -62.0, 85.0])
    cirs = np.stack((np.cos(angles), np.zeros(3), np.sin(angles)), axis=-1)
    pole, zenith = solver.singular_window_extents(frame, cirs)
    margin = solver.SINGULAR_WINDOW_MARGIN_RAD
    # Dec 85 never rises at this latitude and sets no limit; the nearest visible
    # source is 15 degrees from the south pole, 152 from the north one, and
    # passes the zenith at 31.3 degrees.
    for extent, degrees in ((pole[1], 15.0), (pole[0], 152.0), (zenith, 31.3)):
        radius = math.acos(1.0 - extent)
        assert radius == pytest.approx(math.radians(degrees) - margin, abs=2e-4)
    context = dataclasses.replace(context, pole_window=pole, zenith_window=zenith)
    classes, windows = solver._singular_point_windows(  # pyright: ignore[reportPrivateUsage]
        context, np.array([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    )
    assert {name for name, _ in classes} == {"az_za"}
    assert windows[0] is not None
    assert windows[0].tolist() == [0.0, 0.0, 1.0]
    for phase in np.linspace(0.0, 2.0 * math.pi, 181):
        enu = solver.frozen_enu_at_phase(frame, cirs[:2], float(phase))
        solver._require_unit_windows(context, enu)  # pyright: ignore[reportPrivateUsage]
    # A source at the point leaves no window at all.
    polar = np.array([[0.0, 0.0, -1.0]])
    assert solver.singular_window_extents(frame, polar)[0][1] == 0.0


def test_the_window_leaves_stokes_i_of_like_antennas_alone(tmp_path: Path) -> None:
    """Two antennas of one basis share its winding, which cancels in I and V."""
    import dataclasses

    request = frames.solve_request(tmp_path, frame="celestial")
    _grid, _frame, context = oracle.frozen_setup(request)
    rng = np.random.default_rng(5)
    enu = oracle.unit(rng.normal(size=(400, 3)))
    windowed = dataclasses.replace(context, pole_window=(0.5, 0.5))
    plain, shaped = (
        solver.section6_kernel(
            each, enu, horizon=False, stokes_fields=("I", "Q", "U", "V")
        )
        for each in (context, windowed)
    )
    for name in ("I", "V"):
        assert np.array_equal(plain[name], shaped[name])
    for name in ("Q", "U"):
        assert not np.array_equal(plain[name], shaped[name])


@pytest.mark.slow
def test_a_polarized_celestial_run_passes_when_no_source_is_near_the_pole(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sources 22 and 28 degrees from the pole, inside the beam."""
    request, solved = _solve(
        tmp_path,
        monkeypatch,
        (-68.0, -62.0),
        beams=None,
        frame="celestial",
        lmax=32,
        nside=32,
        samples=81,
    )
    gate = solved["gate"]
    assert solved["certificate"].passed
    assert gate.pass_
    difference, _scale = _against_rime(request, solved["cube"])
    assert float(np.max(difference)) < 1e-3


# --- the public path ----------------------------------------------------------------


@pytest.mark.slow
def test_a_public_run_publishes_its_gate_and_honours_its_tolerance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The complete certificate, the stored record, and the stated tolerance."""
    from radiosim.io.hdf5 import load_result_hdf5
    from radiosim.io.result_format import ResultFormat

    mapping = _mapping(tmp_path, monkeypatch, (-75.0, 20.0), lmax=12, nside=8)
    mapping["execution"]["mmode"]["deficit_tolerance"] = 0.2
    simulator = Simulator.from_mapping(mapping, base_dir=tmp_path)
    result = simulator.run(progress=False)
    gate = result.solver.direct_gate
    assert gate.pass_
    assert gate.deficit_tolerance == 0.2
    assert 0.0 < gate.accuracy_bound_jy <= 0.2 * gate.reference_max_jy
    path = tmp_path / "result.h5"
    simulator.save(path, format=ResultFormat.HDF5)
    assert load_result_hdf5(path).solver.direct_gate == gate

    fraction = gate.accuracy_bound_jy / gate.reference_max_jy
    mapping["execution"]["mmode"]["deficit_tolerance"] = 0.99 * fraction
    strict = Simulator.from_mapping(mapping, base_dir=tmp_path)
    _sources_only_certificate(monkeypatch)
    with pytest.raises(solver.MModeTruncationGateFailed, match="deficit_tolerance="):
        _ = strict.run(progress=False)
    assert strict.result is None
