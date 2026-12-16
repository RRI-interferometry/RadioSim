"""m-mode receptor frames and full 2x2 beams (owner decisions D01, D02; row 103).

The m-mode kernel states the coherency in the frozen ``CIRS(t0)`` North/East
pair.  Receptors fixed to the ground -- a scalar beam under ``az_za`` or
``ludwig3``, or a full-efield beam (the analytic short dipole, BeamFITS under
``uvbeam_peak_common_v1``) -- are carried into that pair per direction.  These
tests hold that to independent 3D vector geometry
(:mod:`tests.support.mmode_oracle`) and check the harmonic path against an
independent horizon-free direct sum at machine precision.

The linear-polarization fields are expanded in the spin harmonics that match
them (``Q_H + i U_H`` in spin ``-2``, its conjugate in spin ``+2``); with the
opposite pairing a smooth field converges only as ``1/l``.  The two spin tests
below fail on that pairing.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from radiosim import Simulator
from tests.fixtures.configs import frame_section
from tests.support import mmode_oracle as oracle

#: The machine-precision bound for the horizon-free comparisons; measured
#: residuals are 3e-14 to 3e-13.
MACHINE_LIMIT = 1e-12

LAYOUT = (
    "Name Number BeamID E N U Diameter\n"
    "ANT0 0 0 0.0 0.0 0.0 2.5\n"
    "ANT1 1 0 4.0 0.0 0.0 2.5\n"
    "ANT2 2 0 1.5 3.0 0.2 2.5\n"
)

CANONICAL_TANGENT_FRAME = {
    "schema_version": "radiosim.sky-tangent-polarization.v1",
    "coordinate_frame": "icrs",
    "axes": "north_east",
    "position_angle": "north_through_east",
    "linear_complex": "q_plus_i_u",
    "stokes_v": "iau_incoming_r_minus_l",
}

#: name, RA, Dec (deg), I, Q, U, V: two circumpolar sources at latitude -30.7.
POINTS = (
    ("P0", 60.0, -75.0, 2.0, 0.30, -0.20, 0.05),
    ("P1", 200.0, -62.0, 1.0, -0.10, 0.25, -0.03),
)

SHORT_DIPOLE = {"mode": "analytic", "model": {"kind": "short_dipole"}}


def _bbs(path: Path, rows: tuple[tuple[Any, ...], ...], *, polarized: bool) -> Path:
    lines = [
        "# (Name, Type, Ra, Dec, I, Q, U, V, ReferenceFrequency='50000000.0', "
        "SpectralIndex='[]') = format",
        "",
    ]
    for name, ra, dec, i, q, u, v in rows:
        if not polarized:
            q = u = v = 0.0
        lines.append(f"{name}, POINT, {ra}deg, {dec}deg, {i}, {q}, {u}, {v}, , [0.0]")
    path.write_text("\n".join(lines) + "\n")
    return path


def mmode_mapping(
    root: Path,
    *,
    polarized: bool = True,
    frame: str | None = None,
    beams: dict[str, Any] | None = None,
    samples: int = 49,
) -> dict[str, Any]:
    """Return a compact m-mode document over :data:`POINTS`."""
    root.mkdir(parents=True, exist_ok=True)
    layout = root / "layout.txt"
    layout.write_text(LAYOUT)
    source: dict[str, Any] = {
        "kind": "bbs",
        "filename": str(_bbs(root / "sky.bbs", POINTS, polarized=polarized)),
    }
    if polarized:
        source["tangent_polarization_frame"] = CANONICAL_TANGENT_FRAME
    document: dict[str, Any] = {
        "instrument": {
            "source": {
                "kind": "layout_file",
                "path": str(layout),
                "format": "radiosim",
                "telescope_name": "m-mode frames",
            },
            "location": {
                "longitude_deg": 21.4,
                "latitude_deg": -30.7,
                "height_m": 1000.0,
            },
            "default_diameter_m": 2.5,
        },
        "baseline_selection": {"correlations": "cross"},
        "beams": beams
        or {
            "mode": "analytic",
            "model": {
                "kind": "circular_aperture",
                "taper": {"kind": "gaussian", "edge_taper_db": 10.0},
            },
        },
        "obs_time": {
            "mode": "full_sidereal",
            "start_time": "2025-01-01T00:00:00",
            "sidereal_samples": samples,
            "integration_fraction": 1.0,
        },
        "obs_frequency": {
            "mode": "explicit",
            "channel_frequencies_hz": [50e6],
            "channel_widths_hz": [1e6],
        },
        "sky_model": {"flux_unit": "Jy", "sources": [source]},
        "visibility": {"sky_representation": "point_sources"},
        "execution": {
            "backend": "numpy",
            "offline": True,
            "simulator": "mmode",
            "mmode": {
                "convention": "radiosim.mmode-forward.v1",
                "frame_model": "radiosim.frozen-cirs-rigid-era.v2",
                "harmonic_convention": "radiosim.shaw-polarized-harmonics.v2",
                "lmax": 16,
                "mmax": 15,
                "quadrature_nside": 8,
                "working_memory_bytes": 1 << 30,
                "deficit_tolerance": "recorded_only",
            },
        },
        "workflow": {"save_results": False, "output_dir": str(root / "out")},
    }
    if frame is not None:
        document["receptors"] = frame_section(frame)
    return document


def oracle_sources(*, polarized: bool = True) -> list[dict[str, Any]]:
    """Return :data:`POINTS` in the oracle's source form."""
    return [
        {
            "ra": math.radians(ra),
            "dec": math.radians(dec),
            "stokes": np.array(
                [
                    [
                        i,
                        q if polarized else 0.0,
                        u if polarized else 0.0,
                        v if polarized else 0.0,
                    ]
                ]
            ),
            "gauss": None,
        }
        for _name, ra, dec, i, q, u, v in POINTS
    ]


def solve_request(tmp_path: Path, **kwargs: Any) -> Any:
    simulator = Simulator.from_mapping(
        mmode_mapping(tmp_path, **kwargs), base_dir=tmp_path
    )
    simulator.setup()
    return simulator.build_solve_request()


def kernel_direct(request: Any, info: dict[str, Any]) -> np.ndarray:
    """Horizon-free direct sum through the solver's own kernel (16-node GL)."""
    from radiosim.core.mmode import solver
    from radiosim.core.polarization import stokes_to_shaw_fields

    grid, frame, context = info["grid"], info["frame"], info["context"]
    stokes = info["stokes"]
    shaw = np.stack(
        stokes_to_shaw_fields(
            stokes[..., 0], stokes[..., 1], stokes[..., 2], stokes[..., 3]
        ),
        axis=-1,
    )
    nodes, weights = np.polynomial.legendre.leggauss(16)
    width = float(grid.exposure_width)
    output = np.zeros(
        (len(grid), context.n_baselines, context.n_frequencies, 4), dtype=complex
    )
    fields = ("I", "Q", "U", "V")
    for sample in range(len(grid)):
        for node, weight in zip(nodes, weights, strict=True):
            phase = (float(grid.center_turn(sample)) + 0.5 * node * width) * solver.TAU
            kernel = solver.section6_kernel(
                context,
                solver.frozen_enu_at_phase(frame, info["cirs"], phase),
                horizon=False,
                stokes_fields=fields,
            )
            output[sample] += (
                0.5
                * weight
                * sum(
                    np.einsum("sbfc,sf->bfc", kernel[name], shaw[:, :, index])
                    for index, name in enumerate(fields)
                )
            )
    return output


# --- the per-direction basis maps against vector geometry --------------------------


def _random_directions(count: int, seed: int) -> np.ndarray:
    return oracle.unit(np.random.default_rng(seed).normal(size=(count, 3)))


def _frozen_pair(
    context: Any, location: Any, directions: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The frozen pair at the geometric direction, carried to the apparent one."""
    pole = np.asarray(context.frozen_pole_enu, dtype=float)
    geometric = directions
    for _ in range(3):  # the inverse of the aberration, by fixed point
        geometric = geometric + directions - oracle.aberrated(geometric, location)
    north = oracle.unit(pole - (geometric @ pole)[:, None] * geometric)
    north = oracle.rodrigues(north, geometric, directions)
    return north, np.cross(north, directions)


@pytest.mark.parametrize("frame", ["az_za", "ludwig3"])
def test_frame_maps_carry_the_frozen_pair_onto_the_receptor_frame(
    tmp_path: Path, frame: str
) -> None:
    """``R(beta) T`` equals the projection onto the frame's own vector pair."""
    from radiosim.core.mmode import solver

    request = solve_request(tmp_path, frame=frame)
    _grid, _frame, context = oracle.frozen_setup(request)
    directions = _random_directions(3000, 7)
    directions = directions[directions[:, 2] > 1e-3]
    maps = solver._frozen_basis_maps(context, directions, horizon=True)  # pyright: ignore[reportPrivateUsage]
    north, east = _frozen_pair(context, request.location, directions)
    up = np.array([0.0, 0.0, 1.0])
    if frame == "az_za":
        frame_north = oracle.unit(up - directions[:, 2:3] * directions)
    else:
        theta = np.arccos(directions[:, 2])
        phi = np.arctan2(directions[:, 0], directions[:, 1])
        theta_hat = np.stack(
            (np.cos(theta) * np.sin(phi), np.cos(theta) * np.cos(phi), -np.sin(theta)),
            axis=-1,
        )
        phi_hat = np.stack((np.cos(phi), -np.sin(phi), np.zeros_like(phi)), axis=-1)
        frame_north = np.cos(phi)[:, None] * theta_hat - np.sin(phi)[:, None] * phi_hat
    frame_east = np.cross(frame_north, directions)
    expected = np.stack(
        (
            np.stack(
                (np.sum(frame_north * north, -1), np.sum(frame_north * east, -1)), -1
            ),
            np.stack(
                (np.sum(frame_east * north, -1), np.sum(frame_east * east, -1)), -1
            ),
        ),
        -2,
    )
    for row in maps:
        assert row is not None
        assert np.max(np.abs(row - expected)) < 1e-13


def test_the_celestial_frame_adds_no_map(tmp_path: Path) -> None:
    from radiosim.core.mmode import solver

    request = solve_request(tmp_path, frame="celestial")
    _grid, _frame, context = oracle.frozen_setup(request)
    maps = solver._frozen_basis_maps(  # pyright: ignore[reportPrivateUsage]
        context, _random_directions(10, 1), horizon=True
    )
    assert maps == [None, None, None]


@pytest.mark.parametrize("horizon", [True, False])
def test_the_short_dipole_kernel_is_the_projected_dipole_field(
    tmp_path: Path, horizon: bool
) -> None:
    """``M E B`` is ``d . v`` above the horizon, and in the horizon-free
    ablation everywhere (the mirror continuation of a horizontal dipole is its
    own field)."""
    from radiosim.core.mmode import solver

    request = solve_request(tmp_path, polarized=False, beams=SHORT_DIPOLE)
    _grid, _frame, context = oracle.frozen_setup(request)
    directions = _random_directions(2000, 3)
    if horizon:
        directions = directions[directions[:, 2] > 0.0]
    maps = solver._frozen_basis_maps(context, directions, horizon=horizon)  # pyright: ignore[reportPrivateUsage]
    altitude = np.arcsin(directions[:, 2])
    azimuth = np.arctan2(directions[:, 0], directions[:, 1])
    response = np.asarray(
        context.beam_system.evaluate_jones(
            context.antenna_ids[0],
            altitude_rad=altitude if horizon else np.abs(altitude),
            azimuth_rad=azimuth,
            frequency_hz=50e6,
            time_mjd=context.time_mjd,
        )
    )
    jones = context.receptor_matrices[0] @ response @ maps[0]
    north, east = _frozen_pair(context, request.location, directions)
    dipole = np.stack(
        (
            np.stack((north @ np.array([1.0, 0, 0]), east @ np.array([1.0, 0, 0])), -1),
            np.stack((north @ np.array([0, 1.0, 0]), east @ np.array([0, 1.0, 0])), -1),
        ),
        -2,
    )
    # North is the pole's projection, normalized: its rounding error grows as
    # 1 / sin(distance to the pole axis), so the bound is on the error times that
    # sine.  Over 37 direction sets the largest was 7.2e-15 on osx-arm64 and
    # 6.0e-15 on osx-64 under Rosetta 2, while the unscaled error reached 4.7e-14
    # at a direction 0.28 degree from the axis.
    pole_sine = np.linalg.norm(
        np.cross(directions, np.asarray(context.frozen_pole_enu, dtype=float)), axis=1
    )
    error = np.max(np.abs(jones - dipole), axis=(1, 2))
    assert np.max(error * pole_sine) < 2e-14


# --- the harmonic path against an independent direct sum ---------------------------


@pytest.mark.parametrize("polarized", [False, True])
def test_short_dipole_mmode_matches_the_independent_direct_sum(
    tmp_path: Path, polarized: bool
) -> None:
    request = solve_request(tmp_path, polarized=polarized, beams=SHORT_DIPOLE)
    cube, info = oracle.mmode_horizon_free_cube(request, lmax=24, nside=16)
    expected = oracle.direct_oracle_cube(
        request,
        info["grid"],
        info["frame"],
        sources=oracle_sources(polarized=polarized),
        receptor_frame="celestial",
        beam_kind="dipole",
    )
    assert oracle.relative(cube, expected) < MACHINE_LIMIT


@pytest.mark.parametrize("frame", ["celestial", "az_za", "ludwig3"])
def test_each_frame_kernel_matches_the_independent_direct_sum(
    tmp_path: Path, frame: str
) -> None:
    """The kernel along the sources' trajectories, through every new factor."""
    request = solve_request(tmp_path, frame=frame)
    _cube, info = oracle.mmode_horizon_free_cube(request, lmax=8, nside=4)
    expected = oracle.direct_oracle_cube(
        request,
        info["grid"],
        info["frame"],
        sources=oracle_sources(),
        receptor_frame=frame,
    )
    assert oracle.relative(kernel_direct(request, info), expected) < MACHINE_LIMIT


def test_the_frame_changes_a_polarized_mmode_result(tmp_path: Path) -> None:
    from radiosim.core.mmode import solver

    cubes = {}
    for frame in ("celestial", "az_za", "ludwig3"):
        request = solve_request(tmp_path / frame, frame=frame)
        _cube, info = oracle.mmode_horizon_free_cube(request, lmax=8, nside=4)
        cubes[frame] = kernel_direct(request, info)
    assert oracle.relative(cubes["az_za"], cubes["celestial"]) > 1e-2
    assert oracle.relative(cubes["ludwig3"], cubes["celestial"]) > 1e-3
    assert solver  # the module under test was imported


# --- the spin pairing --------------------------------------------------------------


def _transfer_decay(
    field: np.ndarray, table: Any, name: str, nodes: Any
) -> dict[int, float]:
    from radiosim.core.mmode.harmonics import packed_polarized_conjugate_harmonics

    directions, weights = nodes
    theta = np.arccos(np.clip(directions[:, 2], -1.0, 1.0))
    phi = np.mod(np.arctan2(directions[:, 1], directions[:, 0]), 2 * math.pi)
    conjugate = packed_polarized_conjugate_harmonics(table, theta, phi)
    best: dict[int, float] = {}
    for row in table.block_rows:
        if row["field_name"] != name:
            continue
        for offset in range(int(row["value_stop"]) - int(row["value_start"])):
            degree = int(row["l_start"]) + offset
            column = int(row["value_start"]) + offset
            value = float(
                np.max(
                    np.abs(
                        np.einsum(
                            "n,n...->...",
                            np.conj(conjugate[:, column]) * weights,
                            field,
                        )
                    )
                )
            )
            best[degree] = max(best.get(degree, 0.0), value)
    return best


def test_a_smooth_polarization_field_is_band_limited_in_its_field_harmonics() -> None:
    """``Q_H + i U_H`` of a smooth field expands exactly in the ``+2`` field's
    harmonics: the projection of one fixed vector is degree 2 there."""
    from radiosim.core.mmode.harmonics import (
        field_columns,
        packed_polarized_conjugate_harmonics,
        polarized_packed_block_table,
    )
    from radiosim.core.mmode.transfer import quadrature_grid
    from radiosim.core.polarization import stokes_to_shaw_fields

    table = polarized_packed_block_table(lmax=16, mmax=16)
    nodes, weights = quadrature_grid(16)
    north, east = oracle.north_east(nodes)
    axis = oracle.unit(np.array([0.3, -0.5, 0.81]))
    tangent = axis - (nodes @ axis)[:, None] * nodes
    angle = np.arctan2(np.sum(tangent * east, 1), np.sum(tangent * north, 1))
    amplitude = np.sum(tangent * tangent, 1)
    _, q_h, u_h, _ = stokes_to_shaw_fields(
        np.ones_like(angle),
        amplitude * np.cos(2 * angle),
        amplitude * np.sin(2 * angle),
        np.zeros_like(angle),
    )
    theta = np.arccos(np.clip(nodes[:, 2], -1, 1))
    phi = np.mod(np.arctan2(nodes[:, 1], nodes[:, 0]), 2 * math.pi)
    conjugate = packed_polarized_conjugate_harmonics(table, theta, phi)
    columns = field_columns(table, "+2")
    coefficients = ((q_h + 1j * u_h) * weights) @ conjugate[:, columns]
    degrees = np.concatenate(
        [
            int(row["l_start"])
            + np.arange(int(row["value_stop"]) - int(row["value_start"]))
            for row in table.block_rows
            if row["field_name"] == "+2"
        ]
    )
    assert np.max(np.abs(coefficients[degrees > 2])) < 1e-13
    assert np.max(np.abs(coefficients[degrees == 2])) > 0.1


def test_the_dipole_polarized_transfer_decays_like_the_intensity_one(
    tmp_path: Path,
) -> None:
    """A smooth kernel's spin fields decay as fast as its scalar ones."""
    from radiosim.core.mmode import solver
    from radiosim.core.mmode.harmonics import polarized_packed_block_table
    from radiosim.core.mmode.transfer import quadrature_grid

    request = solve_request(tmp_path, beams=SHORT_DIPOLE)
    _grid, frame, context = oracle.frozen_setup(request)
    table = polarized_packed_block_table(lmax=32, mmax=32)
    nodes = quadrature_grid(32)
    enu = solver.frozen_enu_at_phase(frame, nodes[0], 0.0)
    fields = solver.field_integrands(
        solver.section6_kernel(
            context, enu, horizon=False, stokes_fields=("I", "Q", "U", "V")
        )
    )
    for name in ("+2", "-2"):
        decay = _transfer_decay(fields[name], table, name, nodes)
        assert max(decay[degree] for degree in range(24, 33)) < 1e-13, name
        assert decay[2] > 0.1, name


# --- the public path ---------------------------------------------------------------


class _PipelineReached(Exception):
    pass


def test_a_polarized_mmode_run_without_a_frame_is_refused_before_the_solver(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from radiosim.core.mmode import solver
    from radiosim.core.receptor import ReceptorFrameRequiredError

    def sentinel(request: Any) -> None:
        raise _PipelineReached

    monkeypatch.setattr(solver, "_mmode_pipeline", sentinel)
    simulator = Simulator.from_mapping(mmode_mapping(tmp_path), base_dir=tmp_path)
    with pytest.raises(ReceptorFrameRequiredError, match="receptors.frame is required"):
        simulator.run(progress=False)


@pytest.mark.parametrize(
    ("frame", "beams", "polarized"),
    [
        ("az_za", None, True),
        ("ludwig3", None, True),
        ("celestial", None, True),
        (None, SHORT_DIPOLE, True),
        (None, None, False),
    ],
)
def test_frames_and_the_short_dipole_reach_the_solver(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    frame: str | None,
    beams: dict[str, Any] | None,
    polarized: bool,
) -> None:
    from radiosim.core.mmode import solver

    def sentinel(request: Any) -> None:
        raise _PipelineReached

    monkeypatch.setattr(solver, "_mmode_pipeline", sentinel)
    simulator = Simulator.from_mapping(
        mmode_mapping(tmp_path, frame=frame, beams=beams, polarized=polarized),
        base_dir=tmp_path,
    )
    with pytest.raises(_PipelineReached):
        simulator.run(progress=False)


def test_the_retired_v1_harmonic_convention_is_refused_with_guidance(
    tmp_path: Path,
) -> None:
    from radiosim.io.config_resolution import ConfigResolutionError

    mapping = mmode_mapping(tmp_path, frame="celestial")
    mapping["execution"]["mmode"]["harmonic_convention"] = (
        "radiosim.shaw-polarized-harmonics.v1"
    )
    with pytest.raises(ConfigResolutionError) as raised:
        Simulator.from_mapping(mapping, base_dir=tmp_path)
    text = str(raised.value)
    assert "is retired" in text
    assert "'radiosim.shaw-polarized-harmonics.v2'" in text


@pytest.mark.parametrize("frame", ["az_za", "ludwig3"])
def test_the_shared_geometry_tolerance_is_checked_at_the_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, frame: str
) -> None:
    """The harmonic grid reaches the zenith; the error of the run is the sources'.

    Station ANT1 is 3 km away, a tilt of 4.7e-4 rad.  Nearest the zenith, P1 is
    31.3 degrees from it, where ``az_za`` is off by at most 9.1e-4 rad.  The solver
    itself is replaced: the check runs before it.
    """
    from radiosim.core.mmode import solver
    from radiosim.core.receptor import InvalidReceptorConfigError

    class Reached(Exception):
        """The check accepted the run."""

    def reached(request: Any) -> None:
        raise Reached

    monkeypatch.setattr(solver, "solve_mmode", reached)

    def run(tolerance: float) -> None:
        document = mmode_mapping(tmp_path, frame=frame)
        layout = Path(document["instrument"]["source"]["path"])
        layout.write_text(LAYOUT.replace("ANT1 1 0 4.0", "ANT1 1 0 3000.0"))
        document["receptors"]["array_reference_tolerance"] = {
            "frame_angle_rad": tolerance
        }
        Simulator.from_mapping(document, base_dir=tmp_path).run(progress=False)

    accepted, refused = {"az_za": (9.2e-4, 8.9e-4), "ludwig3": (1e-3, 2e-4)}[frame]
    with pytest.raises(Reached):
        run(accepted)
    with pytest.raises(InvalidReceptorConfigError, match="'ANT1' is 3000 m from it"):
        run(refused)
