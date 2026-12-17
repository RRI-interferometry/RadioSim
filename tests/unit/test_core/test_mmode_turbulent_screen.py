"""A static turbulent ionosphere in the m-mode solver.

A turbulent column has structure down to 1 m on the shell, which no transfer grid
samples and no ``lmax`` expands.  The solver therefore splits the kernel exactly
into that of the screen's uniform background, which takes the harmonic path, and
the rest, which it integrates along each source's own track
(:class:`radiosim.core.mmode.solver.ScreenQuadrature`).

The oracle of the fluctuation is the ``rime`` solver, averaged over an exposure
with enough nodes to follow the screen: the eight-node average that serves every
smooth term does not resolve it.
"""

from __future__ import annotations

import dataclasses
import math
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from radiosim import Simulator
from radiosim.core.jones.ionosphere import EARTH_RADIUS_M, pierce_point_offset_m
from radiosim.core.mmode import solver
from tests.unit.test_core.test_mmode_jones_terms import (
    _harmonic_cube,  # pyright: ignore[reportPrivateUsage]
    _mapping,  # pyright: ignore[reportPrivateUsage]
    _request,  # pyright: ignore[reportPrivateUsage]
    _smearing,  # pyright: ignore[reportPrivateUsage]
)

#: One source 1.5 degrees from the pole: its pierce point moves slowly, so an
#: exposure needs some 1e4 nodes where one 15 degrees from it needs 1e5.
POLAR = (("P0", 60.0, -88.5, 2.0, 0.30, -0.20, 0.05),)
FREQUENCY_HZ = 50e6
SHELL_M = 350e3


def _screen(
    *, rms_tecu: float = 0.1, plane: str = "shell", kind: str = "turbulent"
) -> dict[str, Any]:
    tec: dict[str, Any] = {"kind": "constant", "vertical_tec_tecu": 10.0}
    if kind == "turbulent":
        tec = {
            "kind": "turbulent",
            "vertical_tec_tecu": 10.0,
            "seed": 7,
            "screen_plane": plane,
            "strength": {
                "kind": "differential_tec_rms",
                "rms_tecu": rms_tecu,
                "separation_m": 10000.0,
            },
            "outer_scale": {"kind": "von_karman", "outer_scale_m": 100000.0},
        }
    return {
        "Z": {
            "tec": tec,
            "minimum_elevation_deg": 5.0,
            "antenna_geometry": "array_reference",
            "array_reference_tolerance": {"slant_tec_tecu": 1e-2},
        }
    }


def _solver_inputs(request: Any) -> tuple[Any, Any, np.ndarray, np.ndarray]:
    from radiosim.core.mmode.frame import build_frozen_frame

    longitude, latitude, height = solver._site_geodetic(  # pyright: ignore[reportPrivateUsage]
        request.location
    )
    frame = build_frozen_frame(
        start_time=request.era_grid.start_time_iso,
        longitude_deg=longitude,
        latitude_deg=latitude,
        height_m=height,
    )
    context = solver._kernel_context(  # pyright: ignore[reportPrivateUsage]
        request, frame, request.era_grid
    )
    cirs, stokes, _icrs = solver._resolve_point_component(  # pyright: ignore[reportPrivateUsage]
        request, frame, context, lmax=16
    )
    floor = solver.elevation_floor_sine(frame, cirs)
    return (
        frame,
        dataclasses.replace(context, elevation_floor_sine=floor),
        cirs,
        stokes,
    )


def _rime_exposure(request: Any, sample: int, *, panels: int) -> np.ndarray:
    """``rime`` averaged over one exposure by ``panels`` 48-node Gauss rules."""
    from astropy.time import Time

    from radiosim.core.time_grid import build_mmode_observation_time_grid
    from radiosim.simulator.rime import RIMESimulator

    grid = request.era_grid
    lower1, lower2 = (float(np.asarray(v)[sample]) for v in grid.lower_ut1_two_part)
    upper1, upper2 = (float(np.asarray(v)[sample]) for v in grid.upper_ut1_two_part)
    x, w = np.polynomial.legendre.leggauss(48)
    width = ((upper1 - lower1) + (upper2 - lower2)) / panels
    offsets = width * (np.arange(panels)[:, None] + 0.5 * (x[None, :] + 1.0))
    jd2 = lower2 + offsets.reshape(-1)
    utc = Time(np.full(jd2.size, lower1), jd2, format="jd", scale="ut1").utc
    samples = build_mmode_observation_time_grid(
        start_time_iso=grid.start_time_iso,
        utc_jd1=np.asarray(utc.jd1, dtype=float),
        utc_jd2=np.asarray(utc.jd2, dtype=float),
        integration_time_seconds=np.ones(jd2.size),
        duration_seconds=86164.0905,
        cadence_seconds=86164.0905 / jd2.size,
    )
    outcome = RIMESimulator().solve(
        dataclasses.replace(request, time_grid=samples, mmode=None, era_grid=None)
    )
    cube = np.asarray(outcome.receptor_visibilities)
    weights = np.tile(0.5 * w, panels) / panels
    return np.einsum("t,t...->...", weights, cube).reshape(*cube.shape[1:3], 4)


# --- the rule ------------------------------------------------------------------------


@pytest.mark.parametrize("plane", ["shell", "ground_projected"])
@pytest.mark.parametrize("declination", [-88.5, -75.0, -60.0, -41.0])
def test_the_panel_rule_bounds_the_phase_of_the_fastest_mode(
    tmp_path: Path, plane: str, declination: float
) -> None:
    """Against the pierce point's own speed, by differences along the track.

    An antenna 50 km away is included: the rule is stated for the reference
    position.  Where the source stays well up the bound is within 2.3 times the
    true rate; near the horizon it is further off, on the safe side.
    """
    request = _request(
        tmp_path,
        points=(("P0", 60.0, declination, 1.0, 0.0, 0.0, 0.0),),
        jones=_screen(plane=plane),
        frequencies=(FREQUENCY_HZ,),
    )
    frame, context, cirs, _stokes = _solver_inputs(request)
    rule = solver.ScreenQuadrature.of(context)
    assert rule is not None
    lowest, _highest = solver._sky_elevation_range(frame, cirs)  # pyright: ignore[reportPrivateUsage]
    bound = rule.half_phase_per_turn(
        float(lowest[0]), float(np.hypot(cirs[0, 0], cirs[0, 1]))
    )
    turns = np.linspace(0.0, 1.0, 40001)
    enu = solver._frozen_track(frame, cirs[0], turns)  # pyright: ignore[reportPrivateUsage]
    scale = (EARTH_RADIUS_M + SHELL_M) / EARTH_RADIUS_M if plane == "shell" else 1.0
    fastest = 0.0
    for antenna in ((0.0, 0.0, 0.0), (35e3, 35e3, 0.0)):
        east, north = pierce_point_offset_m(
            np.arcsin(enu[:, 2]),
            np.arctan2(enu[:, 0], enu[:, 1]),
            shell_height_m=SHELL_M,
            antenna_position_enu_m=antenna,
        )
        metres = scale * np.hypot(np.diff(east), np.diff(north))
        fastest = max(fastest, float(np.max(metres)) * 40000.0)
    # The fastest mode has a wavelength of 1 m.
    assert math.pi * fastest <= bound
    if declination < -70.0:
        assert bound <= 2.3 * math.pi * fastest


@pytest.mark.parametrize("declination", [-88.5, -60.0, -41.0, 10.0])
def test_the_piece_bound_is_below_the_track_it_covers(
    tmp_path: Path, declination: float
) -> None:
    """Over every exposure of the day, the two culminations among them."""
    request = _request(
        tmp_path,
        points=(("P0", 60.0, declination, 1.0, 0.0, 0.0, 0.0),),
        jones=_screen(),
        frequencies=(FREQUENCY_HZ,),
    )
    frame, _context, cirs, _stokes = _solver_inputs(request)
    for sample in range(request.era_grid.sidereal_samples):
        lower, upper = request.era_grid.exposure_turns(sample)
        turns = np.linspace(float(lower), float(upper), 501)
        track = solver._frozen_track(frame, cirs[0], turns)  # pyright: ignore[reportPrivateUsage]
        actual = float(np.min(track[:, 2]))
        bound = solver._piece_lowest_sine(frame, cirs[0], lower, upper)  # pyright: ignore[reportPrivateUsage]
        assert actual - 4e-3 < bound < actual


def test_both_rules_integrate_a_wave_at_their_phase_limit() -> None:
    """``exp(i theta x)`` at 1.6 times the half phase a panel is allowed."""
    for order in (64, 128):
        theta = 1.6 * solver.SCREEN_PANEL_HALF_PHASE_RAD * (order // 64)
        turns, weights = solver._composite_gauss(  # pyright: ignore[reportPrivateUsage]
            Fraction(-1), Fraction(1), 1, order
        )
        value = complex(np.sum(weights * np.exp(1j * theta * turns))) / 2.0
        assert abs(value - math.sin(theta) / theta) < 3e-14


def test_the_dense_tracks_are_the_single_direction_models(tmp_path: Path) -> None:
    request = _request(tmp_path, jones=_screen(), frequencies=(FREQUENCY_HZ,))
    frame, _context, cirs, _stokes = _solver_inputs(request)
    lower, upper = request.era_grid.exposure_turns(11)
    turns = np.linspace(float(lower), float(upper), 400)
    single = np.concatenate(
        [
            solver.frozen_enu_at_phase(frame, cirs[:1], float(turn) * math.tau)
            for turn in turns
        ]
    )
    track = solver._frozen_track(frame, cirs[0], turns)  # pyright: ignore[reportPrivateUsage]
    assert np.max(np.abs(track - single)) < 5e-16

    from radiosim.core.mmode.time import installed_iers_context

    sources = request.source_arrays
    rows = [
        type("Row", (), {"icrs_ra_rad": float(ra), "icrs_dec_rad": float(dec)})()
        for ra, dec in zip(sources["ra_rad"], sources["dec_rad"], strict=True)
    ]
    evaluator = solver._operational_directions(frame, rows)  # pyright: ignore[reportPrivateUsage]
    with installed_iers_context():
        plain = evaluator.at_pairs(
            [0] * turns.size, [Fraction(float(turn)) for turn in turns]
        )
        dense = evaluator.along_track(0, turns)
    assert np.max(np.abs(dense - plain)) < 3e-15


# --- the split -----------------------------------------------------------------------


def _pieces(
    request: Any, sample: int, *, operational: bool = False, workers: int = 1
) -> tuple[Any, Any]:
    """One exposure under the 64- and the 128-node composite rule."""
    from radiosim.core.mmode.time import installed_iers_context
    from radiosim.core.polarization import stokes_to_shaw_fields

    frame, context, cirs, stokes = _solver_inputs(request)
    rule = solver.ScreenQuadrature.of(context)
    assert rule is not None
    lowest, _highest = solver._sky_elevation_range(frame, cirs)  # pyright: ignore[reportPrivateUsage]
    rate = rule.half_phase_per_turn(
        float(lowest[0]), float(np.hypot(cirs[0, 0], cirs[0, 1]))
    )
    lower, upper = request.era_grid.exposure_turns(sample)
    sources = request.source_arrays
    row = type(
        "Row",
        (),
        {
            "icrs_ra_rad": float(sources["ra_rad"][0]),
            "icrs_dec_rad": float(sources["dec_rad"][0]),
        },
    )()
    evaluator = solver._operational_directions(frame, [row])  # pyright: ignore[reportPrivateUsage]
    shaw = stokes_to_shaw_fields(*(stokes[0, :, index] for index in range(4)))
    results = []
    for order in (64, 128):
        panels = math.ceil(
            rate
            * float(upper - lower)
            / (solver.SCREEN_PANEL_HALF_PHASE_RAD * (order // 64))
        )
        turns, weights = solver._composite_gauss(  # pyright: ignore[reportPrivateUsage]
            lower, upper, panels, order
        )
        if operational:
            with installed_iers_context():
                enu = evaluator.along_track(0, turns)
        else:
            enu = solver._frozen_track(frame, cirs[0], turns)  # pyright: ignore[reportPrivateUsage]
        results.append(
            solver._dense_piece(  # pyright: ignore[reportPrivateUsage]
                context=context,
                background=solver.background_screen_context(context),
                enu=enu,
                turns=turns,
                applied=weights / float(upper - lower),
                panels=panels,
                payloads=dict(zip("IQUV", shaw, strict=True)),
                components=("I", "Q", "U", "V"),
                term_time_mjd=None,
                workers=workers,
            )
        )
    return results[0], results[1]


def test_the_background_context_is_the_constant_column(tmp_path: Path) -> None:
    turbulent = _request(
        tmp_path / "t", jones=_screen(), frequencies=(FREQUENCY_HZ,), points=POLAR
    )
    constant = _request(
        tmp_path / "c",
        jones=_screen(kind="constant"),
        frequencies=(FREQUENCY_HZ,),
        points=POLAR,
    )
    frame, context, cirs, _stokes = _solver_inputs(turbulent)
    _frame, plain, _cirs, _ = _solver_inputs(constant)
    enu = solver._frozen_track(frame, cirs[0], np.linspace(0.0, 1.0, 37))  # pyright: ignore[reportPrivateUsage]
    background = solver.background_screen_context(context)
    assert solver.ScreenQuadrature.of(background) is None
    assert solver.background_screen_context(plain) is plain
    fields = ("I", "Q", "U", "V")
    actual = solver.section6_kernel(background, enu, stokes_fields=fields)
    expected = solver.section6_kernel(plain, enu, stokes_fields=fields)
    full = solver.section6_kernel(context, enu, stokes_fields=fields)
    for name in fields:
        assert np.array_equal(actual[name], expected[name])
    assert np.max(np.abs(full["I"] - expected["I"])) > 1e-3


#: A wide channel, so that ``Q``'s bandwidth envelope reads the screen's delay
#: strongly enough to matter.
WIDE_CHANNEL_HZ = 2e7


def _listed_request(root: Path, kind: str) -> Any:
    """A run whose ``Q`` lists ``Z`` in its bandwidth delays, 20 MHz channel."""
    mapping = _mapping(
        root,
        jones={**_screen(kind=kind), "Q": _smearing("Z")},
        frequencies=(FREQUENCY_HZ,),
        points=POLAR,
    )
    mapping["obs_frequency"]["channel_widths_hz"] = [WIDE_CHANNEL_HZ]
    simulator = Simulator.from_mapping(mapping, base_dir=root)
    simulator.setup()
    return simulator.build_solve_request()


def test_a_delay_listed_in_q_takes_the_background_column_too(tmp_path: Path) -> None:
    """``Q``'s envelope reads ``Z``'s group delay from the background as well.

    The chain's ``Z`` is the solver's own copy, so swapping it left ``Q`` with
    the turbulent original and the background kernel carried the screen's
    structure into the harmonic path (checkpoint-2 review, N1: a public run with
    ``Q: [Z]`` was refused by the truncation gate).
    """
    from radiosim.core.jones.ionosphere import ResolvedTecModel

    frame, context, cirs, _stokes = _solver_inputs(
        _listed_request(tmp_path / "t", "turbulent")
    )
    _frame, plain, _cirs, _ = _solver_inputs(
        _listed_request(tmp_path / "c", "constant")
    )
    background = solver.background_screen_context(context)
    (smearing,) = background.baseline_terms
    assert type(smearing.non_geometric_delays.ionosphere.tec_model) is (
        ResolvedTecModel
    )
    enu = solver._frozen_track(frame, cirs[0], np.linspace(0.0, 1.0, 37))  # pyright: ignore[reportPrivateUsage]
    fields = ("I", "Q", "U", "V")
    actual = solver.section6_kernel(background, enu, stokes_fields=fields)
    expected = solver.section6_kernel(plain, enu, stokes_fields=fields)
    full = solver.section6_kernel(context, enu, stokes_fields=fields)
    for name in fields:
        assert np.array_equal(actual[name], expected[name])
    assert np.max(np.abs(full["I"] - expected["I"])) > 1e-3


def test_the_fluctuation_is_the_rime_difference(tmp_path: Path) -> None:
    """``rime`` with the screen less ``rime`` with its background column.

    ``rime``'s chain and time loop are separate code.  On the directions ``rime``
    itself uses, what the split integrates is that difference but for the frozen
    tangent basis, which turns the whole kernel by a relative 6e-6 here, screen or
    no screen.  One 48-node average of the exposure is off by far more.
    """
    request = _request(
        tmp_path / "t", jones=_screen(), frequencies=(FREQUENCY_HZ,), points=POLAR
    )
    uniform = _request(
        tmp_path / "c",
        jones=_screen(kind="constant"),
        frequencies=(FREQUENCY_HZ,),
        points=POLAR,
    )
    low, high = _pieces(request, 11, operational=True)
    smooth = _rime_exposure(uniform, 11, panels=4)
    expected = _rime_exposure(request, 11, panels=160) - smooth
    scale = float(np.max(np.abs(smooth)))
    effect = float(np.max(np.abs(expected)))
    assert effect > 1e-3 * scale
    for piece in (low, high):
        actual = piece.fluctuation.reshape(expected.shape)
        assert float(np.max(np.abs(actual - expected))) < 1e-5 * effect
    coarse = _rime_exposure(request, 11, panels=1)[None]
    nodes = float(np.max(np.abs(coarse[0] - smooth - expected)))
    assert nodes > 1e-2 * effect


def test_the_frozen_tracks_error_is_the_screens_own(tmp_path: Path) -> None:
    """The frozen frame displaces the pierce point by tenths of a metre.

    That is the size of the screen's smallest structure, so the frozen and the
    operational average of one exposure differ, in proportion to the screen's
    strength: what the frame certificate bounds, and why it refuses a strong one.
    """
    gaps = []
    for rms in (0.02, 0.1):
        request = _request(
            tmp_path / str(rms),
            jones=_screen(rms_tecu=rms),
            frequencies=(FREQUENCY_HZ,),
            points=POLAR,
        )
        frozen, _high = _pieces(request, 11)
        operational, _high = _pieces(request, 11, operational=True)
        gaps.append(float(np.max(np.abs(frozen.fluctuation - operational.fluctuation))))
    assert gaps[0] > 1e-6
    assert gaps[1] / gaps[0] == pytest.approx(5.0, rel=0.2)


def test_a_piece_does_not_depend_on_the_worker_count(tmp_path: Path) -> None:
    request = _request(
        tmp_path, jones=_screen(), frequencies=(FREQUENCY_HZ,), points=POLAR
    )
    for serial, threaded in zip(
        _pieces(request, 3), _pieces(request, 3, workers=4), strict=True
    ):
        assert np.array_equal(serial.contribution, threaded.contribution)
        assert np.array_equal(serial.fluctuation, threaded.fluctuation)
        assert serial.integrand_sha256 == threaded.integrand_sha256


def test_the_screen_through_the_transfer_would_be_wrong(tmp_path: Path) -> None:
    """Why the fluctuation is integrated along the track.

    The harmonic cube of the whole kernel samples the screen at its grid points,
    about 3 degrees apart, and misses the true average by more than the effect,
    at two degrees alike; the split does not.
    """
    request = _request(
        tmp_path, jones=_screen(), frequencies=(FREQUENCY_HZ,), points=POLAR
    )
    low, high = _pieces(request, 11)
    truth = high.contribution
    effect = float(np.max(np.abs(low.fluctuation)))
    for lmax in (16, 32):
        harmonic = _harmonic_cube(request, lmax=lmax, nside=16)[11]
        assert np.max(np.abs(harmonic - truth)) > 0.5 * effect


@pytest.mark.parametrize("turbulent", [True, False])
def test_a_refused_screen_is_told_why(turbulent: bool) -> None:
    row = {
        "phase_max_rad": 2.5e-6,
        "horizon_root_count_mismatches": 0,
        "horizon_root_orientation_mismatches": 0,
        "horizon_membership_mismatches": 0,
        "horizon_outside_slab_sign_mismatches": 0,
        "horizon_unresolved_interval_count": 0,
        "horizon_root_max_rad": 0.0,
        "horizon_mismatch_measure_rad": 0.0,
        "horizon_mismatch_measure_limit_rad": 0.0,
        "cube_max_jy": 1.7e-4,
        "cube_limit_jy": 5.4e-5,
        "cube_l2": 3.1e-5,
    }
    cube = np.zeros((1, 1, 1, 4), dtype=np.complex128)
    certificate = solver.FrameCertificate(
        certificate_sha256="0" * 64,
        row=row,
        frozen_gauss64=cube,
        frozen_gauss128=cube,
        operational_gauss64=cube,
        operational_gauss128=cube,
        frozen_enclosure_error=cube.real,
        operational_enclosure_error=cube.real,
        passed=False,
        screen_fluctuation=cube if turbulent else None,
    )
    message = str(solver.MModeFrameCertificateFailed(certificate))
    assert ("jones.Z.tec is turbulent" in message) is turbulent


# --- the public path -----------------------------------------------------------------


@pytest.mark.slow
def test_a_turbulent_run_passes_the_certificate_and_the_gate(tmp_path: Path) -> None:
    """One public solve: the recorded deficit bounds the distance from ``rime``."""

    def solve(root: Path, jones: dict[str, Any]) -> tuple[Any, Any]:
        mapping = _mapping(
            root, jones=jones, frequencies=(FREQUENCY_HZ,), points=POLAR, samples=49
        )
        mapping["execution"]["mmode"]["quadrature_nside"] = 16
        mapping["execution"]["solver"] = {"workers": 3}
        simulator = Simulator.from_mapping(mapping, base_dir=root)
        simulator.setup()
        request = simulator.build_solve_request()
        return request, solver.solve_mmode(request)

    request, outcome = solve(tmp_path / "t", _screen(rms_tecu=0.02))
    _uniform, smooth = solve(tmp_path / "c", _screen(kind="constant"))
    gate = outcome.solver_record.direct_gate
    assert gate.pass_
    cube = np.asarray(outcome.receptor_visibilities)
    scale = gate.reference_max_jy
    for sample in (0, 24):
        expected = _rime_exposure(request, sample, panels=160)
        gap = np.abs(cube[sample].reshape(expected.shape) - expected)
        assert float(np.max(gap)) < gate.deficit_max_jy + 2e-5 * scale
    # The harmonic path is the uniform column's, so its deficit is too, and the
    # screen changes the published cube.
    other = smooth.solver_record.direct_gate
    assert abs(gate.deficit_max_jy - other.deficit_max_jy) < 1e-5 * scale
    difference = np.abs(cube - np.asarray(smooth.receptor_visibilities))
    assert float(np.max(difference)) > 3e-4 * scale


@pytest.mark.slow
def test_a_screen_listed_in_q_passes_the_gate_and_matches_rime(
    tmp_path: Path,
) -> None:
    """A public run with ``Q: [Z]``, 0.02 TECU rms, 20 MHz channel.

    Before the fix the gate refused it (tier 1c: 3.9e-4 Jy against a limit of
    1.0e-8 Jy).  Measured after it: deficit 2.6e-4 of the largest visibility,
    and 2.6e-4 and 2.3e-4 from ``rime`` at samples 0 and 24.
    """
    root = tmp_path / "t"
    mapping = _mapping(
        root,
        jones={**_screen(rms_tecu=0.02), "Q": _smearing("Z")},
        frequencies=(FREQUENCY_HZ,),
        points=POLAR,
        samples=49,
    )
    mapping["obs_frequency"]["channel_widths_hz"] = [WIDE_CHANNEL_HZ]
    mapping["execution"]["mmode"]["quadrature_nside"] = 16
    mapping["execution"]["solver"] = {"workers": 3}
    simulator = Simulator.from_mapping(mapping, base_dir=root)
    simulator.setup()
    request = simulator.build_solve_request()
    outcome = solver.solve_mmode(request)
    gate = outcome.solver_record.direct_gate
    assert gate.pass_
    cube = np.asarray(outcome.receptor_visibilities)
    scale = gate.reference_max_jy
    for sample in (0, 24):
        expected = _rime_exposure(request, sample, panels=160)
        gap = np.abs(cube[sample].reshape(expected.shape) - expected)
        assert float(np.max(gap)) < gate.deficit_max_jy + 2e-5 * scale
