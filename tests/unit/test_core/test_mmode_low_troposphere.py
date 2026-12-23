"""The troposphere on a low sky in the m-mode solver.

``T`` diverges at the horizon as ``1 / sin(el)``, and the harmonic path needs it
over the whole sphere.  No visible source goes below the run's elevation floor,
so the solver continues ``1 / sin(el)`` smoothly from there
(:func:`radiosim.core.mmode.solver.continued_mapping_sine`).  The continuation may
change how fast the harmonic sum converges, never what it converges to: ``rime``
is the oracle for that.
"""

from __future__ import annotations

import dataclasses
import math
import re
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from radiosim import Simulator
from radiosim.core.mmode import solver
from tests.unit.test_core.test_mmode_jones_terms import (
    FRAME_BOUND,
    TROPOSPHERE_NIELL,
    TROPOSPHERE_SIMPLE,
    _directions,  # pyright: ignore[reportPrivateUsage]
    _mapping,  # pyright: ignore[reportPrivateUsage]
    _relative,  # pyright: ignore[reportPrivateUsage]
    _request,  # pyright: ignore[reportPrivateUsage]
    _rime,  # pyright: ignore[reportPrivateUsage]
)


def _sky(lowest_deg: float) -> tuple[tuple[Any, ...], ...]:
    """Two polarized sources at latitude -50; the first one's lowest elevation."""
    return (
        ("P0", 60.0, -(40.0 + lowest_deg), 2.0, 0.30, -0.20, 0.05),
        ("P1", 200.0, -(55.0 + lowest_deg), 1.0, -0.10, 0.25, -0.03),
    )


def _term(base: dict[str, Any]) -> dict[str, Any]:
    opacity = {**base["T"]["opacity"], "zenith_opacity": [0.05]}
    return {"T": {**base["T"], "opacity": opacity}}


# --- the continuation ------------------------------------------------------------------


def test_the_sine_is_unchanged_at_and_above_the_floor() -> None:
    floor = 0.3
    above = np.linspace(floor, 1.0, 301)
    for order in (3, 8, 16):
        assert np.array_equal(solver.continued_mapping_sine(above, floor, order), above)


@pytest.mark.parametrize("order", [3, 4, 6])
def test_the_mapping_is_the_taylor_polynomial_of_the_shifted_reciprocal(
    order: int,
) -> None:
    """``1/s`` in powers of ``x^2 - 1``, by exact rational series division."""
    floor = Fraction(2, 5)
    depth = Fraction(solver.MAPPING_MIRROR_FRACTION).limit_denominator(1000) * floor
    root = [Fraction(1)]
    for j in range(1, order + 1):
        root.append(root[-1] * (Fraction(1, 2) - (j - 1)) / j)
    root = [(floor + depth) * value for value in root]
    root[0] -= depth
    inverse = [1 / root[0]]
    for j in range(1, order + 1):
        total = sum(
            (root[i] * inverse[j - i] for i in range(1, j + 1)), start=Fraction(0)
        )
        inverse.append(-total / root[0])
    for sine in (Fraction(39, 100), Fraction(1, 10), Fraction(0), Fraction(-1, 5)):
        t = ((sine + depth) / (floor + depth)) ** 2 - 1
        mapping = sum((c * t**j for j, c in enumerate(inverse)), start=Fraction(0))
        actual = solver.continued_mapping_sine(
            np.array([float(sine)]), float(floor), order
        )
        assert float(actual[0]) == pytest.approx(float(1 / mapping), rel=1e-13)


@pytest.mark.parametrize("order", [3, 4, 6])
def test_the_join_has_the_stated_number_of_derivatives(order: int) -> None:
    floor = 0.4

    def gap(step: float) -> float:
        sine = np.array([floor * (1.0 - step)])
        return abs(
            float(solver.continued_mapping_sine(sine, floor, order)[0] - sine[0])
        )

    slope = math.log(gap(0.04) / gap(0.02)) / math.log(2.0)
    assert slope == pytest.approx(order + 1, abs=0.35)


@pytest.mark.parametrize("floor", [0.05, 0.2, 0.4, 0.8])
@pytest.mark.parametrize("order", [3, 8, 16])
def test_the_continued_mapping_stays_finite_and_mild(floor: float, order: int) -> None:
    """Positive everywhere, and shallower than the fold of the direction.

    The fold reads ``T`` at 0.27 of the floor; this stays above 0.27 of it at the
    orders a run uses with that floor, and is symmetric about the mirror plane.
    """
    sine = np.linspace(-1.0, 1.0, 4001)
    result = solver.continued_mapping_sine(sine, floor, order)
    assert np.all(result > 0.0)
    assert np.all(result <= 1.0)
    depth = solver.MAPPING_MIRROR_FRACTION * floor
    offsets = np.linspace(0.0, floor + depth - 1e-9, 50)
    left = solver.continued_mapping_sine(-depth - offsets, floor, order)
    right = solver.continued_mapping_sine(-depth + offsets, floor, order)
    np.testing.assert_allclose(left, right, rtol=1e-9)


def test_the_order_follows_the_degree_and_the_floor() -> None:
    def order(lmax: int, degrees: float) -> int:
        return solver.mapping_continuation_order(lmax, math.sin(math.radians(degrees)))

    assert [order(lmax, 20.0) for lmax in (16, 24, 32, 48)] == [3, 5, 7, 10]
    assert order(8, 10.0) == 3
    assert order(256, 50.0) == 16


def test_the_order_moves_the_kernel_nowhere_a_source_goes(tmp_path: Path) -> None:
    request = _request(
        tmp_path, jones=_term(TROPOSPHERE_NIELL), frequencies=(50e6,), points=_sky(20.0)
    )
    context = _context(request, 24)[1]
    floor = context.elevation_floor_sine
    above = _directions(np.linspace(floor, 0.999, 40))
    below = _directions(np.linspace(-0.9, 0.9 * floor, 40))

    def kernel(order: int, directions: np.ndarray) -> np.ndarray:
        return solver.section6_kernel(
            dataclasses.replace(context, mapping_order=order), directions, horizon=False
        )["I"]

    assert np.array_equal(kernel(3, above), kernel(12, above))
    assert not np.array_equal(kernel(3, below), kernel(12, below))


# --- the low sky against rime -----------------------------------------------------------


def _context(request: Any, lmax: int) -> tuple[Any, Any, np.ndarray, np.ndarray]:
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
        request, frame, context, lmax=lmax
    )
    floor = solver.elevation_floor_sine(frame, cirs)
    context = dataclasses.replace(
        context,
        elevation_floor_sine=floor,
        mapping_order=solver.mapping_continuation_order(lmax, floor),
    )
    return frame, context, cirs, stokes


@pytest.mark.parametrize("base", [TROPOSPHERE_SIMPLE, TROPOSPHERE_NIELL])
def test_the_harmonic_cube_of_a_20_degree_sky_is_the_rime_sum(
    tmp_path: Path, base: dict[str, Any]
) -> None:
    """Horizon-free at ``lmax = 40``, where the residual is below the frame error."""
    from radiosim.core.mmode.harmonics import polarized_packed_block_table
    from radiosim.core.mmode.types import MMODE_EXPANSION_TANGENT_FRAME

    def cube(request: Any) -> np.ndarray:
        frame, context, cirs, stokes = _context(request, 40)
        table = polarized_packed_block_table(lmax=40, mmax=40)
        return solver.contract_and_synthesize(
            grid=request.era_grid,
            table=table,
            transfer=solver.build_production_transfer(
                context=context, frame=frame, nside=32, table=table, horizon=False
            ),
            sky=solver.polarized_point_sky_coefficients(
                table=table,
                cirs=cirs,
                stokes_per_frequency=stokes,
                tangent_frame=MMODE_EXPANSION_TANGENT_FRAME,
            ),
            mmax=40,
        )

    sky = {"frequencies": (50e6,), "points": _sky(20.0), "samples": 81}
    request = _request(tmp_path / "with", jones=_term(base), **sky)
    expected = _rime(request)
    assert _relative(cube(request), expected) < 2.0 * FRAME_BOUND
    without = _rime(_request(tmp_path / "without", **sky))
    assert _relative(without, expected) > 1000.0 * FRAME_BOUND


def _solve(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    lowest_deg: float,
    lmax: int,
    nside: int,
    samples: int,
    tolerance: float | str | None = None,
) -> tuple[Any, Any]:
    """One public solve whose certificate covers the sources and not the grid.

    The grid directions enter the certificate's horizon census only, which this
    file does not test, and are most of its cost.
    """
    mapping = _mapping(
        root,
        jones=_term(TROPOSPHERE_SIMPLE),
        frequencies=(50e6,),
        samples=samples,
        points=_sky(lowest_deg),
    )
    mapping["execution"]["mmode"].update(lmax=lmax, mmax=lmax, quadrature_nside=nside)
    if tolerance is not None:
        mapping["execution"]["mmode"]["deficit_tolerance"] = tolerance
    simulator = Simulator.from_mapping(mapping, base_dir=root)
    simulator.setup()
    request = simulator.build_solve_request()
    original = solver.build_frame_certificate

    def sources_only(**kwargs: Any) -> Any:
        rows = tuple(row for row in kwargs["directions"] if row.is_direct_contributor)
        return original(**{**kwargs, "directions": rows})

    monkeypatch.setattr(solver, "build_frame_certificate", sources_only)
    return request, solver.solve_mmode(request)


@pytest.mark.slow
def test_a_20_degree_sky_passes_the_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    request, outcome = _solve(
        tmp_path, monkeypatch, lowest_deg=20.0, lmax=24, nside=32, samples=65
    )
    gate = outcome.solver_record.direct_gate
    assert gate.pass_
    cube = np.asarray(outcome.receptor_visibilities)
    expected = _rime(request)
    gap = _relative(cube.reshape(expected.shape), expected)
    deficit = gate.deficit_max_jy / gate.reference_max_jy
    assert abs(gap - deficit) < FRAME_BOUND
    assert gap < 2e-4


@pytest.mark.slow
def test_a_10_degree_sky_is_refused_and_told_why(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Under a gating tier-1 policy tiers 1a and 1c refuse it; under ``recorded``
    # its measured bound does, against a tolerance the 20 degree sky meets.
    tolerance = 2e-4 if solver.TIER_ONE_POLICY == "recorded" else None
    with pytest.raises(solver.MModeTruncationGateFailed) as raised:
        _solve(
            tmp_path,
            monkeypatch,
            lowest_deg=10.0,
            lmax=24,
            nside=32,
            samples=65,
            tolerance=tolerance,
        )
    message = str(raised.value)
    assert "jones.T" in message
    # The catalogue position precesses by some 0.1 degree to the date of the run.
    reached = re.search(r"reaches ([0-9.]+) degrees", message)
    assert reached is not None
    assert float(reached.group(1)) == pytest.approx(10.0, abs=0.3)
    assert "rime" in message
