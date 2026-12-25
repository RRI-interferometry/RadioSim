"""Stationary Jones terms, squint and pointing offsets in the m-mode solver.

Every term fixed to the antennas or to the ground over the run is part of the
m-mode kernel.  For a sky that never reaches the horizon the horizon-free
harmonic cube (the solver's own tier-1a ablation) converges to the direct
``rime`` sum averaged over each exposure, up to the frozen-frame error, which is
2.4e-6 to 2.8e-6 of the largest visibility on these fixtures.  So each case compares
the converged harmonic cube with ``rime``, whose chain, beam adapter and
baseline factors are separate code, and checks that leaving the term out would
be far outside the bound.  The end-to-end tests run the certificate and the
truncation gate as well.

The continuation of a screen or a tilted beam below the lowest source
(:func:`radiosim.core.mmode.solver.folded_directions`) is checked against its
closed form and its own derivative.
"""

from __future__ import annotations

import ast
import dataclasses
import inspect
import math
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from radiosim import Simulator
from radiosim.core.jones_errors import InvalidJonesConfigError
from radiosim.core.mmode import solver
from radiosim.io.config_resolution import UnsupportedConfigError
from tests.unit.test_core import test_mmode_receptor_frames as frames
from tests.unit.test_core.test_mmode_healpix_sky import _rime_exposure_average

#: Agreement of the converged harmonic cube with ``rime``, as a fraction of the
#: largest visibility.  It is the frozen-frame error; 2.4e-6 to 2.8e-6 measured.
FRAME_BOUND = 1e-5

#: Two circumpolar sources at latitude -50: lowest elevations 35 and 42 degrees.
POINTS = (
    ("P0", 60.0, -75.0, 2.0, 0.30, -0.20, 0.05),
    ("P1", 200.0, -82.0, 1.0, -0.10, 0.25, -0.03),
)
LATITUDE_DEG = -50.0
FREQUENCIES = (50e6, 60e6)

ELECTRONICS: dict[str, Any] = {
    "value_convention": "casa_disk",
    "G": {
        "amplitude_error": 0.02,
        "phase_error_rad": 0.1,
        "elevation_curve": [0.9, 0.001],
        "per_antenna": [{"antenna": 1, "feed": 0, "phase_error_rad": 0.4}],
    },
    "B": {"model": {"kind": "polynomial", "coefficients": [[1.0, 0.1], [0.2, 0.0]]}},
    "Rc": {"amplitude": 0.1, "cable_delay_s": 1.5e-7},
    "Kd": {
        "reference_frequency_hz": 0.0,
        "delay_s": 2e-9,
        "per_antenna": [{"antenna": 1, "feed": 0, "delay_s": 5e-9}],
    },
    "X": {"reference_frequency_hz": 0.0, "phase_rad": 0.35},
    "D": {"d_terms": {"kind": "explicit", "d0": [0.05, 0.02], "d1": [0.0, 0.03]}},
}
BASELINE: dict[str, Any] = {
    "value_convention": "casa_disk",
    "M": {"matrix": [[[1.04, 0.0], [0.98, 0.02]], [[0.98, -0.02], [0.96, 0.0]]]},
    "Q": {"bandwidth_smearing": True, "time_smearing": False},
}
TROPOSPHERE_SIMPLE: dict[str, Any] = {
    "T": {
        "antenna_geometry": "array_reference",
        "array_reference_tolerance": {"slant_delay_m": 1e-3, "slant_opacity": 1e-3},
        "zenith_delay": {
            "kind": "explicit",
            "zenith_hydrostatic_delay_m": 2.3,
            "zenith_wet_delay_m": 0.1,
        },
        "opacity": {
            "model": "per_channel",
            "zenith_opacity": [0.05, 0.08],
            "mapping_component": "wet",
        },
        "mapping_function": "simple",
        "minimum_elevation_deg": 5.0,
    }
}
TROPOSPHERE_NIELL: dict[str, Any] = {
    "T": {
        "antenna_geometry": "array_reference",
        "array_reference_tolerance": {"slant_delay_m": 1e-3, "slant_opacity": 1e-3},
        "zenith_delay": {"kind": "saastamoinen", "wet_model": "saastamoinen"},
        "surface_meteorology": {
            "pressure_hpa": 1013.25,
            "temperature_k": 288.15,
            "relative_humidity_percent": 50.0,
            "saturation_vapour_pressure": "itu_r_p453_water",
            "temperature_lapse_rate_k_per_km": 6.5,
        },
        "geoid_undulation_m": 0.0,
        "opacity": {
            "model": "per_channel",
            "zenith_opacity": [0.02, 0.03],
            "mapping_component": "hydrostatic",
        },
        "mapping_function": "niell",
        "minimum_elevation_deg": 5.0,
    }
}
IONOSPHERE_GRADIENT: dict[str, Any] = {
    "Z": {
        "antenna_geometry": "array_reference",
        "array_reference_tolerance": {"slant_tec_tecu": 1e-2},
        "tec": {
            "kind": "gradient",
            "vertical_tec_tecu": 12.0,
            "gradient_east_tecu_per_km": 0.5,
            "gradient_north_tecu_per_km": 0.3,
            "evaluated_at": "pierce_point_shell",
        },
        "faraday": {
            "rotation_measure_rad_m2": 0.02,
            "per_antenna": [{"antenna": 1, "rotation_measure_rad_m2": 0.03}],
        },
        "minimum_elevation_deg": 5.0,
    }
}
IONOSPHERE_FIELD: dict[str, Any] = {
    "Z": {
        "antenna_geometry": "array_reference",
        "array_reference_tolerance": {"slant_tec_tecu": 1e-2},
        "tec": {"kind": "constant", "vertical_tec_tecu": 0.3},
        "faraday_from_tec": {
            "field_model": "igrf14",
            "field_epoch": {"kind": "fixed", "decimal_year": 2025.0},
            "field_height": {"kind": "screen_height"},
            "pierce_point_coordinates": "geocentric",
        },
        "minimum_elevation_deg": 5.0,
    }
}

APERTURE: dict[str, Any] = {
    "mode": "analytic",
    "model": {
        "kind": "circular_aperture",
        "taper": {"kind": "gaussian", "edge_taper_db": 10.0},
    },
}
SQUINT: dict[str, Any] = {
    "default": {
        "convention": "differential_pointing_exact_v1",
        "reference_frequency_hz": 50e6,
        "per_feed_offset_deg_at_reference": 3.0,
        "mechanical_feed_position_angle_deg": 35.0,
        "positive_native_feed": "x",
    }
}
POINTING: dict[str, Any] = {
    "default": {
        "form": "azimuth_tilt",
        "azimuth_offset_deg": 30.0,
        "elevation_offset_deg": 4.0,
    }
}


#: ``Kd`` whose two feeds differ on one antenna, ``Rc`` and ``X``: each makes
#: ``Q``'s channel average differ between the four products of two feeds.
FEED_DELAY: dict[str, Any] = {
    "reference_frequency_hz": 0.0,
    "delay_s": 0.0,
    "per_antenna": [
        {"antenna": 1, "feed": 0, "delay_s": 4e-7},
        {"antenna": 1, "feed": 1, "delay_s": 1e-7},
    ],
}
REFLECTION: dict[str, Any] = {"amplitude": 0.3, "cable_delay_s": 4e-7}
CROSSHAND_DELAY: dict[str, Any] = {"reference_frequency_hz": 0.0, "delay_s": 3e-7}


def _smearing(*terms: str) -> dict[str, Any]:
    return {
        "bandwidth_smearing": True,
        "time_smearing": False,
        "bandwidth_delay_terms": list(terms),
    }


def _mapping(
    root: Path,
    *,
    jones: dict[str, Any] | None = None,
    beams: dict[str, Any] | None = None,
    frame: str | None = "ludwig3",
    points: tuple[tuple[Any, ...], ...] = POINTS,
    latitude_deg: float = LATITUDE_DEG,
    frequencies: tuple[float, ...] = FREQUENCIES,
    samples: int = 65,
    output_basis: str | None = None,
) -> dict[str, Any]:
    mapping = frames.mmode_mapping(
        root, frame=frame, beams=beams or APERTURE, samples=samples
    )
    frames._bbs(  # pyright: ignore[reportPrivateUsage]
        root / "sky.bbs", points, polarized=True
    )
    mapping["instrument"]["location"]["latitude_deg"] = latitude_deg
    mapping["obs_frequency"] = {
        "mode": "explicit",
        "channel_frequencies_hz": list(frequencies),
        "channel_widths_hz": [1e6] * len(frequencies),
    }
    if jones is not None:
        mapping["jones"] = jones
    if output_basis is not None:
        mapping["receptors"]["output_basis"] = output_basis
    return mapping


def _request(root: Path, **kwargs: Any) -> Any:
    simulator = Simulator.from_mapping(_mapping(root, **kwargs), base_dir=root)
    simulator.setup()
    return simulator.build_solve_request()


def _relative(actual: np.ndarray, expected: np.ndarray) -> float:
    return float(np.max(np.abs(actual - expected)) / np.max(np.abs(expected)))


def _harmonic_cube(request: Any, *, lmax: int, nside: int) -> np.ndarray:
    """The horizon-free harmonic cube, from the solver's production objects."""
    from radiosim.core.mmode.frame import build_frozen_frame
    from radiosim.core.mmode.harmonics import polarized_packed_block_table
    from radiosim.core.mmode.types import MMODE_EXPANSION_TANGENT_FRAME

    grid = request.era_grid
    longitude, latitude, height = solver._site_geodetic(  # pyright: ignore[reportPrivateUsage]
        request.location
    )
    frame = build_frozen_frame(
        start_time=grid.start_time_iso,
        longitude_deg=longitude,
        latitude_deg=latitude,
        height_m=height,
    )
    context = solver._kernel_context(request, frame, grid)  # pyright: ignore[reportPrivateUsage]
    cirs, stokes, _icrs = solver._resolve_point_component(  # pyright: ignore[reportPrivateUsage]
        request, frame, context, lmax=lmax
    )
    context = dataclasses.replace(
        context, elevation_floor_sine=solver.elevation_floor_sine(frame, cirs)
    )
    assert context.elevation_floor_sine > 0.5
    mmax = min(lmax, 2 * nside - 1)
    table = polarized_packed_block_table(lmax=lmax, mmax=mmax)
    return solver.contract_and_synthesize(
        grid=grid,
        table=table,
        transfer=solver.build_production_transfer(
            context=context, frame=frame, nside=nside, table=table, horizon=False
        ),
        sky=solver.polarized_point_sky_coefficients(
            table=table,
            cirs=cirs,
            stokes_per_frequency=stokes,
            tangent_frame=MMODE_EXPANSION_TANGENT_FRAME,
        ),
        mmax=mmax,
    )


def _rime(request: Any) -> np.ndarray:
    cube = _rime_exposure_average(request)
    return cube.reshape(*cube.shape[:3], 4)


CASES: dict[str, dict[str, Any]] = {
    "electronics": {"jones": ELECTRONICS},
    "closure-and-bandwidth": {"jones": BASELINE},
    "troposphere-simple": {"jones": TROPOSPHERE_SIMPLE},
    "troposphere-niell": {"jones": TROPOSPHERE_NIELL},
    "ionosphere-gradient": {"jones": IONOSPHERE_GRADIENT},
    "ionosphere-field": {"jones": IONOSPHERE_FIELD},
    "squint": {"beams": {**APERTURE, "squint": SQUINT}},
    "pointing": {"beams": {**APERTURE, "pointing": POINTING}},
    "squint-and-pointing": {
        "beams": {**APERTURE, "squint": SQUINT, "pointing": POINTING}
    },
}


#: ``Q`` with a delay that differs between the feeds: its factor multiplies each
#: native product, before ``H`` and before ``M``.  ``closure`` and ``circular``
#: catch an ``M`` or an ``H`` on the wrong side of it.
FEED_SMEARING_CASES: dict[str, dict[str, Any]] = {
    "unequal-feed-delay": {"jones": {"Kd": FEED_DELAY, "Q": _smearing("Kd")}},
    "cable-reflection": {"jones": {"Rc": REFLECTION, "Q": _smearing("Rc")}},
    "crosshand-delay": {"jones": {"X": CROSSHAND_DELAY, "Q": _smearing("X")}},
    "closure": {
        "jones": {
            "value_convention": "casa_disk",
            "M": BASELINE["M"],
            "Kd": FEED_DELAY,
            "Q": _smearing("Kd"),
        }
    },
    "circular": {
        "jones": {"Kd": FEED_DELAY, "Q": _smearing("Kd")},
        "output_basis": "circular",
    },
    "circular-closure": {
        "jones": {
            "value_convention": "casa_disk",
            "M": BASELINE["M"],
            "Kd": FEED_DELAY,
            "Q": _smearing("Kd"),
        },
        "output_basis": "circular",
    },
}


@pytest.mark.parametrize("case", FEED_SMEARING_CASES)
def test_bandwidth_smearing_of_each_feed_product_converges_to_the_rime_sum(
    tmp_path: Path, case: str
) -> None:
    """At ``1456e56b`` m-mode dropped this factor, geometry included: 2.2e-1 of
    the largest visibility for the unequal ``Kd``, 9.4e-2 for ``Rc``, 2.3e-2 for
    ``X``, 1.4e-1 in the circular basis."""
    kwargs = FEED_SMEARING_CASES[case]
    request = _request(tmp_path / "with", **kwargs)
    expected = _rime(request)
    assert _relative(_harmonic_cube(request, lmax=32, nside=16), expected) < FRAME_BOUND
    # The delays' own share of the smearing is visible: the same run with the
    # geometric smearing alone is far outside the bound.
    geometric = {**kwargs["jones"], "Q": _smearing()}
    without = _rime(_request(tmp_path / "without", **{**kwargs, "jones": geometric}))
    assert _relative(without, expected) > 20.0 * FRAME_BOUND


@pytest.mark.parametrize(
    "jones",
    [
        {**TROPOSPHERE_SIMPLE, "Q": _smearing("T")},
        {**IONOSPHERE_GRADIENT, "Q": _smearing("Z")},
    ],
    ids=["T", "Z"],
)
def test_a_listed_troposphere_or_ionosphere_delay_is_continued_with_its_term(
    tmp_path: Path, jones: dict[str, Any]
) -> None:
    """``Q`` reads ``T``'s and ``Z``'s delays where the kernel reads the terms,
    continued below the floor; at ``1456e56b`` ``[T]`` raised ``ValueError`` at a
    quadrature node below the horizon."""
    request = _request(tmp_path, jones=jones)
    assert _relative(_harmonic_cube(request, lmax=32, nside=16), _rime(request)) < (
        FRAME_BOUND
    )


def _kernel_context(request: Any) -> Any:
    from radiosim.core.mmode.frame import build_frozen_frame

    grid = request.era_grid
    longitude, latitude, height = solver._site_geodetic(  # pyright: ignore[reportPrivateUsage]
        request.location
    )
    frame = build_frozen_frame(
        start_time=grid.start_time_iso,
        longitude_deg=longitude,
        latitude_deg=latitude,
        height_m=height,
    )
    return solver._kernel_context(request, frame, grid)  # pyright: ignore[reportPrivateUsage]


def test_q_reads_the_listed_delays_at_the_chains_instant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The certificate's operational cubes evaluate the chain's ``T`` at each
    exposure's centre; ``Q``'s copy of the same delay must be read there too.
    At ``90423956`` it was read at the run's first sample (``context.time_mjd``),
    so the envelope described a delay the chain did not apply (Niell's mapping
    moves with the day of year)."""
    from radiosim.core.jones import baseline_errors

    request = _request(tmp_path, jones={**TROPOSPHERE_NIELL, "Q": _smearing("T")})
    context = _kernel_context(request)
    later = float(context.time_mjd) + 180.0
    seen: list[float] = []
    original = baseline_errors.evaluate_baseline_factors

    def spy(*args: Any, **kwargs: Any) -> Any:
        seen.append(float(kwargs["time_mjd"]))
        return original(*args, **kwargs)

    monkeypatch.setattr(baseline_errors, "evaluate_baseline_factors", spy)
    enu = _directions(np.array([0.5, 0.7, 0.9]))
    solver.section6_kernel(context, enu, stokes_fields=("I",), term_time_mjd=later)
    assert seen and all(value == later for value in seen)
    seen.clear()
    solver.section6_kernel(context, enu, stokes_fields=("I",))
    assert seen and all(value == float(context.time_mjd) for value in seen)


@pytest.mark.parametrize("output_basis", [None, "circular"], ids=["linear", "circular"])
def test_the_certified_ceiling_carries_the_share_sum_of_a_reflection(
    tmp_path: Path, output_basis: str | None
) -> None:
    """The direct oracle's integrand ceiling bounds ``Q``'s per-product factor.

    ``Rc`` gives each antenna a direct path and one delayed by the cable, ``1``
    and ``a exp(-2 pi i nu tau)``, so a product of two antennas has four paths
    whose shares of the unsmeared product sum in magnitude to
    ``(1 + a)^2 / |1 + a exp(-2 pi i nu tau)|^2``: 361 at ``a = 0.9`` and a half
    turn of phase (``tau = 30 ns`` at 50 MHz).  Each share is smeared by its own
    ``sinc``, so the factor is bounded by that sum and not by one; a basis
    transform after it adds ``sqrt(2)``.  No test failed when the factor was left
    out of the ceiling (checkpoint-2 review, N2).
    """
    amplitude, cable_delay_s = 0.9, 3e-8
    request = _request(
        tmp_path,
        jones={
            "Rc": {"amplitude": amplitude, "cable_delay_s": cable_delay_s},
            "Q": _smearing("Rc"),
        },
        output_basis=output_basis,
    )
    context = _kernel_context(request)
    assert context.native_feeds
    phases = 2.0 * math.pi * np.asarray(FREQUENCIES) * cable_delay_s
    share_sum = float(
        np.max(
            (1.0 + amplitude) ** 2 / np.abs(1.0 + amplitude * np.exp(-1j * phases)) ** 2
        )
    )
    assert share_sum > 360.0
    mixing = math.sqrt(2.0) if output_basis == "circular" else 1.0
    payload, beam = 2.5, 1.7
    expected = (
        payload
        * 0.5
        * beam**2
        * solver._closure_entry_ceiling(context)  # pyright: ignore[reportPrivateUsage]
        * share_sum
        * mixing
    )
    ceiling = solver._direct_integrand_ceiling(  # pyright: ignore[reportPrivateUsage]
        context, payload_magnitude=payload, beam_peak_ceiling=beam
    )
    assert expected * (1.0 - 1e-12) <= ceiling <= expected * (1.0 + 1e-12)


def test_the_direct_cubes_take_their_ceiling_from_the_certified_helper() -> None:
    """The test above pins :func:`_direct_integrand_ceiling`; this pins its use.

    Running the certificate with ``Rc`` and ``Q`` is a slow test, and a ceiling
    built inline without ``Q``'s factor would leave every fast test green
    (verification of N2), so the call site is checked in the source: the one
    ``ceiling`` the direct cubes compute comes from the helper, and they never
    call ``magnitude_ceiling`` themselves.
    """
    tree = ast.parse(inspect.getsource(solver._direct_cubes))  # pyright: ignore[reportPrivateUsage]
    calls = [
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    ]
    assert "magnitude_ceiling" not in calls
    assignments = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "ceiling" for t in node.targets)
    ]
    assert len(assignments) == 1
    value = assignments[0].value
    assert isinstance(value, ast.Call)
    assert isinstance(value.func, ast.Name)
    assert value.func.id == "_direct_integrand_ceiling"
    assert [keyword.arg for keyword in value.keywords] == [
        "payload_magnitude",
        "beam_peak_ceiling",
    ]


def _low_cube(request: Any, *, lmax: int, nside: int) -> np.ndarray:
    """The horizon-free harmonic cube of a sky that comes near the horizon."""
    from radiosim.core.mmode.frame import build_frozen_frame
    from radiosim.core.mmode.harmonics import polarized_packed_block_table
    from radiosim.core.mmode.types import MMODE_EXPANSION_TANGENT_FRAME

    grid = request.era_grid
    longitude, latitude, height = solver._site_geodetic(  # pyright: ignore[reportPrivateUsage]
        request.location
    )
    frame = build_frozen_frame(
        start_time=grid.start_time_iso,
        longitude_deg=longitude,
        latitude_deg=latitude,
        height_m=height,
    )
    context = solver._kernel_context(request, frame, grid)  # pyright: ignore[reportPrivateUsage]
    cirs, stokes, _icrs = solver._resolve_point_component(  # pyright: ignore[reportPrivateUsage]
        request, frame, context, lmax=lmax
    )
    floor = solver.elevation_floor_sine(frame, cirs)
    assert 0.0 < floor < 0.05
    context = dataclasses.replace(
        context,
        elevation_floor_sine=floor,
        mapping_order=solver.mapping_continuation_order(lmax, floor),
    )
    mmax = min(lmax, 2 * nside - 1)
    table = polarized_packed_block_table(lmax=lmax, mmax=mmax)
    return solver.contract_and_synthesize(
        grid=grid,
        table=table,
        transfer=solver.build_production_transfer(
            context=context, frame=frame, nside=nside, table=table, horizon=False
        ),
        sky=solver.polarized_point_sky_coefficients(
            table=table,
            cirs=cirs,
            stokes_per_frequency=stokes,
            tangent_frame=MMODE_EXPANSION_TANGENT_FRAME,
        ),
        mmax=mmax,
    )


@pytest.mark.parametrize(
    ("letter", "term"),
    [
        (
            "T",
            {
                **TROPOSPHERE_SIMPLE["T"],
                "array_reference_tolerance": {
                    "slant_delay_m": 0.05,
                    "slant_opacity": 1e-2,
                },
            },
        ),
        (
            "Z",
            {
                **IONOSPHERE_GRADIENT["Z"],
                "array_reference_tolerance": {"slant_tec_tecu": 0.5},
            },
        ),
    ],
)
def test_a_listed_delay_of_a_low_source_moves_the_cube_as_it_moves_rime(
    tmp_path: Path, letter: str, term: dict[str, Any]
) -> None:
    """A source 2.7 degrees up at its lowest, where the kernel is continued
    just below it.  Neither cube has converged at ``lmax`` 32 (``8e-3`` and
    ``5e-2`` of the largest visibility, the same with and without the delay),
    so the delay's effect is compared: m-mode's change with ``rime``'s.

    ``Z``'s gradient gives each antenna its own slant TEC, a change of 6.1e-5 of
    the largest visibility, matched to 1.2e-6 here and 2.3e-7 at ``lmax`` 64.
    ``T`` under ``array_reference`` gives both antennas one slant delay, so its
    difference cancels exactly in both solvers; at ``1456e56b`` the m-mode run
    raised ``ValueError`` instead."""
    term = {**term, "minimum_elevation_deg": 2.0}
    cubes, sums = [], []
    for name, listed in (("listed", (letter,)), ("geometric", ())):
        request = _request(
            tmp_path / name,
            jones={letter: term, "Q": _smearing(*listed)},
            points=LOW,
            latitude_deg=-30.7,
        )
        cubes.append(_low_cube(request, lmax=32, nside=16))
        sums.append(_rime(request))
    scale = float(np.max(np.abs(sums[0])))
    change = (cubes[0] - cubes[1]) - (sums[0] - sums[1])
    assert float(np.max(np.abs(change))) < 3e-6 * scale
    if letter == "T":
        assert np.array_equal(cubes[0], cubes[1])
    else:
        assert float(np.max(np.abs(sums[0] - sums[1]))) > 3e-5 * scale


@pytest.mark.parametrize("case", CASES)
def test_the_converged_harmonic_cube_is_the_rime_sum(tmp_path: Path, case: str) -> None:
    request = _request(tmp_path / "with", **CASES[case])
    expected = _rime(request)
    assert _relative(_harmonic_cube(request, lmax=32, nside=16), expected) < FRAME_BOUND
    # The term is visible: the same run without it is far outside the bound.
    without = _rime(_request(tmp_path / "without"))
    assert _relative(without, expected) > 20.0 * FRAME_BOUND


def test_a_tilted_full_efield_beam_converges_to_the_rime_sum(tmp_path: Path) -> None:
    """The short dipole carries its own feed frame, which tilts with it."""
    dipole = {"mode": "analytic", "model": {"kind": "short_dipole"}}
    # 97 samples, so that every order up to 48 is on the sampled grid.
    request = _request(
        tmp_path / "with",
        beams={**dipole, "pointing": POINTING},
        frame=None,
        samples=97,
    )
    expected = _rime(request)
    assert _relative(_harmonic_cube(request, lmax=48, nside=32), expected) < FRAME_BOUND
    without = _rime(
        _request(tmp_path / "without", beams=dipole, frame=None, samples=97)
    )
    assert _relative(without, expected) > 20.0 * FRAME_BOUND


@pytest.mark.slow
def test_every_term_with_squint_and_pointing_passes_the_certificate_and_the_gate(
    tmp_path: Path,
) -> None:
    """All ten terms, squint and a tilt in one public solve, against ``rime``.

    Both sources stay up, so the cube differs from ``rime`` by the deficit the gate
    records, the truncation of the folded kernel at ``lmax = 16`` (4.9e-4 of the
    largest visibility, the two within 5.0e-7 of it); that the two agree to
    the frozen-frame floor leaves no room for a missing or misplaced term.
    ``Q`` lists every delay of the chain, so ``Rc``, ``X`` and the unequal ``Kd``
    smear each product of two feeds differently.
    """
    troposphere = {
        **TROPOSPHERE_NIELL["T"],
        "opacity": {**TROPOSPHERE_NIELL["T"]["opacity"], "zenith_opacity": [0.02]},
    }
    polynomial = {
        **ELECTRONICS["B"]["model"],
        "reference_frequency_hz": 50e6,
        "scale_frequency_hz": 10e6,
    }
    jones = {
        **ELECTRONICS,
        **BASELINE,
        **IONOSPHERE_GRADIENT,
        "B": {"model": polynomial},
        "X": {**ELECTRONICS["X"], "delay_s": 5e-8},
        "T": troposphere,
        # Every delay of the chain in the bandwidth envelope: ``Rc``, ``X`` and
        # the unequal ``Kd`` smear each product of two feeds differently.
        "Q": _smearing("Rc", "Kd", "X", "T", "Z"),
    }
    mapping = _mapping(
        tmp_path,
        jones=jones,
        beams={**APERTURE, "squint": SQUINT, "pointing": POINTING},
        frequencies=(50e6,),
        samples=49,
    )
    mapping["execution"]["mmode"]["quadrature_nside"] = 16
    simulator = Simulator.from_mapping(mapping, base_dir=tmp_path)
    simulator.setup()
    request = simulator.build_solve_request()
    assert len(request.jones.chain_terms + request.jones.baseline_terms) == 10
    outcome = solver.solve_mmode(request)
    gate = outcome.solver_record.direct_gate
    assert gate.pass_
    cube = np.asarray(outcome.receptor_visibilities)
    expected = _rime_exposure_average(request)
    scale = float(np.max(np.abs(expected)))
    gap = float(np.max(np.abs(cube - expected)))
    assert abs(gap - gate.deficit_max_jy) < FRAME_BOUND * scale
    assert gap < 1e-3 * scale


# --- the elevation conditions ------------------------------------------------------

LOW = (("P0", 60.0, -62.0, 2.0, 0.0, 0.0, 0.0),)  # lowest elevation 2.7 deg
CROSSING = (("P0", 60.0, -40.0, 2.0, 0.0, 0.0, 0.0),)


def _pipeline_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **kwargs: Any
) -> Any:
    """Run the pipeline up to the certificate, which is replaced by a witness."""

    def witness(**_kwargs: Any) -> None:
        raise AssertionError("the run reached the certificate")

    monkeypatch.setattr(solver, "build_frame_certificate", witness)
    request = _request(tmp_path, latitude_deg=-30.7, **kwargs)
    with pytest.raises(
        (AssertionError, InvalidJonesConfigError, UnsupportedConfigError)
    ) as raised:
        solver.solve_mmode(request)
    return raised.value


def test_a_troposphere_needs_a_sky_that_stays_above_the_horizon(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    error = _pipeline_raises(
        tmp_path, monkeypatch, points=CROSSING, jones=TROPOSPHERE_SIMPLE
    )
    assert isinstance(error, UnsupportedConfigError)
    assert [(i.path, i.code) for i in error.issues] == [
        ("jones.T", "mmode_troposphere_horizon")
    ]


@pytest.mark.parametrize("jones", [TROPOSPHERE_SIMPLE, IONOSPHERE_GRADIENT])
def test_a_source_below_a_terms_own_floor_is_refused_as_rime_refuses_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, jones: dict[str, Any]
) -> None:
    """The floor is judged on the sky, not on the transfer grid, which covers
    every elevation: the same block with a lower floor reaches the certificate."""
    error = _pipeline_raises(tmp_path / "refused", monkeypatch, points=LOW, jones=jones)
    assert isinstance(error, InvalidJonesConfigError)
    assert "minimum_elevation_deg=5.0" in str(error)
    (letter,) = jones
    lowered = {letter: {**jones[letter], "minimum_elevation_deg": 2.0}}
    error = _pipeline_raises(
        tmp_path / "accepted", monkeypatch, points=LOW, jones=lowered
    )
    assert isinstance(error, AssertionError)


# --- the continuation below the floor ------------------------------------------------


def _directions(sines: np.ndarray, azimuth: float = 0.7) -> np.ndarray:
    cosine = np.sqrt(1.0 - sines**2)
    return np.stack(
        (cosine * math.sin(azimuth), cosine * math.cos(azimuth), sines), axis=-1
    )


ORDERS = pytest.mark.parametrize(
    "order", [solver.SCREEN_FOLD_ORDER, solver.BEAM_FOLD_ORDER]
)


@ORDERS
def test_the_fold_leaves_every_direction_at_or_above_the_floor_unchanged(
    order: int,
) -> None:
    floor = 0.4
    above = _directions(np.linspace(floor, 0.999, 50))
    assert np.array_equal(solver.folded_directions(above, floor, order), above)
    below = above * np.array([1.0, 1.0, -1.0])
    assert np.array_equal(solver.folded_directions(below, floor, order), above)


@ORDERS
def test_the_fold_is_the_taylor_polynomial_of_the_square_root(order: int) -> None:
    """``sum_j C(1/2, j) (x^2 - 1)^j`` in exact rationals, and unit vectors."""
    floor = 0.4
    for x in (Fraction(0), Fraction(1, 4), Fraction(-1, 2), Fraction(9, 10)):
        coefficient, expected = Fraction(1), Fraction(0)
        for j in range(order + 1):
            expected += coefficient * (x * x - 1) ** j
            coefficient *= (Fraction(1, 2) - j) / (j + 1)
        folded = solver.folded_directions(
            _directions(np.array([floor * float(x)])), floor, order
        )[0]
        assert folded[2] == pytest.approx(floor * float(expected), rel=1e-14)
        assert np.linalg.norm(folded) == pytest.approx(1.0, abs=1e-15)
        assert folded[2] >= floor * math.comb(2 * order, order) / 4**order * (1 - 1e-14)


@ORDERS
def test_the_fold_joins_with_its_stated_number_of_derivatives(order: int) -> None:
    """``sigma(s) - s`` just inside the floor falls as the (k+1)-th power."""
    floor = 0.4

    def gap(step: float) -> float:
        inside = _directions(np.array([floor * (1.0 - step)]))
        folded = solver.folded_directions(inside, floor, order)
        return abs(float(folded[0, 2] - inside[0, 2]))

    slope = math.log(gap(0.04) / gap(0.02)) / math.log(2.0)
    assert slope == pytest.approx(order + 1, abs=0.25)


def test_the_tilted_full_efield_map_is_the_derivative_of_the_fold() -> None:
    """The tangent map inside the band, against central differences of the fold."""
    floor = 0.5
    frozen_pole = np.array([0.0, math.cos(-0.87), math.sin(-0.87)])
    operational_pole = np.array([1e-3, math.cos(-0.87), math.sin(-0.87)])
    operational_pole /= np.linalg.norm(operational_pole)

    def pair(pole: np.ndarray, n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        north = pole - (n @ pole) * n
        north /= np.linalg.norm(north)
        return north, np.cross(north, n)

    for sine in (-0.45, -0.1, 0.0, 0.2, 0.49):
        n = _directions(np.array([sine]), azimuth=1.9)
        mapped = solver._folded_tangent_map(  # pyright: ignore[reportPrivateUsage]
            n,
            floor,
            frozen_pair=tuple(vector[None, :] for vector in pair(frozen_pole, n[0])),
            operational_pole=operational_pole,
        )[0]
        step = 1e-5
        image = solver.folded_directions(n, floor, solver.BEAM_FOLD_ORDER)[0]
        rows = pair(operational_pole, image)
        for column, vector in enumerate(pair(frozen_pole, n[0])):
            forward, backward = (
                solver.folded_directions(
                    (math.cos(step) * n[0] + sign * math.sin(step) * vector)[None, :],
                    floor,
                    solver.BEAM_FOLD_ORDER,
                )[0]
                for sign in (1.0, -1.0)
            )
            carried = (forward - backward) / (2.0 * math.sin(step))
            for row, axis in enumerate(rows):
                assert mapped[row, column] == pytest.approx(
                    float(axis @ carried), abs=1e-8
                )


def test_the_floor_is_below_every_source_of_the_day(tmp_path: Path) -> None:
    """Against the brute-force minimum of the frozen directions over the turn."""
    from tests.support import mmode_oracle as oracle

    _grid, frame, context = oracle.frozen_setup(_request(tmp_path))
    angles = np.deg2rad([-89.0, -75.0, -60.0])
    cirs = np.stack((np.cos(angles), np.zeros(3), np.sin(angles)), axis=-1)
    phases = np.linspace(0.0, 2.0 * math.pi, 2001)
    ups = np.stack(
        [solver.frozen_enu_at_phase(frame, cirs, phase)[:, 2] for phase in phases]
    )
    floor = solver.elevation_floor_sine(frame, cirs)
    lowest = float(ups.min())
    assert lowest == pytest.approx(math.sin(math.radians(20.0)), abs=1e-3)
    assert lowest - 1.01e-3 < floor < lowest
    # A direction that sets leaves no floor; one that never rises sets none.
    equator = np.array([[1.0, 0.0, 0.0]])
    north = np.array([[0.0, 0.0, 1.0]])
    assert solver.elevation_floor_sine(frame, np.concatenate((cirs, equator))) == 0.0
    assert solver.elevation_floor_sine(frame, np.concatenate((cirs, north))) == floor
    assert context.elevation_floor_sine == 0.0
