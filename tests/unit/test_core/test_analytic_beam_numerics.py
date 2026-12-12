"""Analytic beam numerics (work queue row 62).

Every oracle is written here from a closed form or computed by an integrator
that is not the code under test (``scipy.integrate.quad``, ``mpmath``):

* (a) the numerical-illumination Hankel transform against Sonine's closed
  forms (uniform disk ``2 J1(x)/x``, uniform ring, parabolic pedestals) and
  against adaptive ``quad`` for every feed, pattern and reflector;
* (b) ``sin(theta)`` from ``cos(alt)`` near the zenith, against mpmath;
* (c) the two waveguide and the two dipole forms against their published
  expressions (Balanis section 12.5.2 TE10 planes and section 4.7 dipole
  planes, reduced by the BOR1 relation ``G_co45 = (G_E + G_H)/2``);
* (e) the waveguide H-plane factor next to its removable singularity;
* (f) the float32 support-leg saturation anchor.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import mpmath
import numpy as np
import pytest
from pydantic import TypeAdapter, ValidationError
from scipy import integrate
from scipy.special import j0, jv

from radiosim import Simulator
from radiosim.core.beam import analytic, models
from radiosim.core.beam.aperture import (
    ApertureSpecification,
    _radial_panels,  # pyright: ignore[reportPrivateUsage]
)
from radiosim.core.beam.errors import BeamSamplingDerivationError
from radiosim.core.instrument import AntennaId
from tests.fixtures.configs import valid_config_mapping

_C = 299_792_458.0
_D = 14.0
_F64 = np.dtype(np.float64)
_F32 = np.dtype(np.float32)


# --- (a) the converged Hankel quadrature -------------------------------------


def _sonine_pedestal(x: np.ndarray, pedestal: float, power: int) -> np.ndarray:
    """``int_0^1 [C + (1 - C)(1 - r^2)^n] J0(x r) r dr`` in closed form.

    Sonine: ``int_0^1 (1 - r^2)^n J0(x r) r dr = 2^n n! J_{n+1}(x) / x^{n+1}``.
    """
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)
    small = x == 0.0
    big = ~small
    xb = x[big]
    out[big] = pedestal * jv(1, xb) / xb + (1.0 - pedestal) * (
        2.0**power * math.factorial(power) * jv(power + 1, xb) / xb ** (power + 1)
    )
    out[small] = pedestal / 2.0 + (1.0 - pedestal) / (2.0 * (power + 1))
    return out


_U_GRID = np.concatenate(
    [np.linspace(0.0, 4.0, 81), np.linspace(4.0, 250.0, 157), [999.7, 1600.3]]
)


def test_uniform_disk_is_the_airy_pattern() -> None:
    got = analytic._converged_hankel(  # pyright: ignore[reportPrivateUsage]
        lambda r: np.ones_like(r), _U_GRID, 0.0, real_dtype=_F64
    )
    x = np.pi * _U_GRID
    airy = np.where(x == 0.0, 1.0, 2.0 * jv(1, x) / np.where(x == 0.0, 1.0, x))
    assert float(np.max(np.abs(2.0 * got - airy))) <= 1e-13


def test_uniform_ring_matches_its_closed_form() -> None:
    epsilon = 0.13
    got = analytic._converged_hankel(  # pyright: ignore[reportPrivateUsage]
        lambda r: np.ones_like(r), _U_GRID[1:], epsilon, real_dtype=_F64
    )
    x = np.pi * _U_GRID[1:]
    ring = (jv(1, x) - epsilon * jv(1, epsilon * x)) / x
    assert float(np.max(np.abs(got - ring))) <= 1e-13


@pytest.mark.parametrize("power", [1, 2])
@pytest.mark.parametrize("pedestal", [0.1, 0.316, 0.9])
def test_parabolic_pedestals_match_sonine(power: int, pedestal: float) -> None:
    def field(r: np.ndarray) -> np.ndarray:
        return pedestal + (1.0 - pedestal) * (1.0 - r * r) ** power

    got = analytic._converged_hankel(  # pyright: ignore[reportPrivateUsage]
        field, _U_GRID, 0.0, real_dtype=_F64
    )
    expected = _sonine_pedestal(np.pi * _U_GRID, pedestal, power)
    assert float(np.max(np.abs(got - expected))) <= 1e-13


def _h_factor(x: float) -> float:
    with mpmath.workdps(50):
        xm = mpmath.mpf(x)
        if xm == mpmath.mpf(0.5):
            return float(mpmath.pi / 4)
        return float(mpmath.cos(mpmath.pi * xm) / (1 - 4 * xm * xm))


def _feed(kind: str, par: tuple[float, ...], form: str, psi: np.ndarray) -> Any:
    """The illumination formulas, written from their published expressions."""
    if kind == "corrugated_horn":
        return np.cos(psi) ** par[0]
    if kind == "open_waveguide":
        x = par[0] * np.sin(psi)
        h_no_obliquity = np.array([_h_factor(float(v)) for v in x])
        if form == "geometric_mean_te10_v1":
            return np.sqrt(np.abs(np.cos(psi)) * np.abs(h_no_obliquity))
        y = np.pi * par[1] * np.sin(psi)
        e = np.where(y == 0.0, 1.0, np.sin(y) / np.where(y == 0.0, 1.0, y))
        return (e + np.cos(psi) * h_no_obliquity) / 2.0
    phase = 2.0 * np.pi * par[0]
    factor = np.sin(phase * np.cos(psi)) / np.sin(phase)
    if form == "e_plane_element_v1":
        return np.cos(psi) * factor
    return (np.cos(psi) * factor + factor) / 2.0


def _quad_reference(
    kind: str,
    par: tuple[float, ...],
    form: str,
    pattern: str,
    focal_ratio_eff: float,
    inner: float,
    u: float,
) -> float:
    def dish(r: float) -> float:
        psi = np.array([2.0 * math.atan(r / (4.0 * focal_ratio_eff))])
        value = _feed(kind, par, form, psi)[0]
        if pattern == "feed":
            value *= (1.0 + math.cos(psi[0])) / 2.0
        return float(value)

    norm = integrate.quad(lambda r: dish(r) * r, 0.0, 1.0, epsabs=1e-16, limit=400)[0]
    edges = np.linspace(inner, 1.0, int(math.ceil(u)) + 9)
    total = math.fsum(
        integrate.quad(
            lambda r: dish(r) * float(j0(np.pi * u * r)) * r,
            a,
            b,
            epsabs=1e-17,
            epsrel=1e-13,
            limit=200,
        )[0]
        for a, b in zip(edges[:-1], edges[1:], strict=True)
    )
    return total / norm


_FEEDS = [
    ("corrugated_horn", (1.15,), None),
    ("open_waveguide", (0.7,), "geometric_mean_te10_v1"),
    ("open_waveguide", (0.7, 0.35), "te10_ground_plane_bor1_v1"),
    ("dipole_ground_plane", (0.25,), "e_plane_element_v1"),
    ("dipole_ground_plane", (0.25,), "short_dipole_bor1_v1"),
]


def _illumination(kind: str, par: tuple[float, ...], form: str | None, pattern: str):
    if kind == "corrugated_horn":
        return models.ResolvedCorrugatedHornIllumination(kind, 0.4, par[0], pattern)
    if kind == "open_waveguide":
        narrow = par[1] if form == "te10_ground_plane_bor1_v1" else None
        return models.ResolvedOpenWaveguideIllumination(
            kind, 0.4, par[0], pattern, cast_form(form), narrow
        )
    return models.ResolvedDipoleGroundPlaneIllumination(
        kind, 0.4, par[0], pattern, cast_form(form)
    )


def cast_form(form: str | None) -> Any:
    assert form is not None
    return form


@pytest.mark.parametrize(("kind", "par", "form"), _FEEDS)
@pytest.mark.parametrize("pattern", ["feed", "aperture"])
@pytest.mark.parametrize("cassegrain", [False, True])
def test_numerical_illumination_matches_adaptive_quadrature(
    kind: str, par: tuple[float, ...], form: str | None, pattern: str, cassegrain: bool
) -> None:
    """Main lobe, first sidelobe and far sidelobes up to ``D/lambda = 233``.

    The parent's 256-node trapezoid was off by 1e-6 to 6e-5 here (absolute,
    peak 1), with the wrong sign at ``u = 210`` for every feed.
    """
    if cassegrain:
        reflector: Any = models.ResolvedCassegrainReflector("cassegrain", 3.0, 1.4)
        focal_ratio_eff, inner, blockage = 1.2, 0.1, 0.1
    else:
        reflector = models.ResolvedPrimeFocusReflector("prime_focus")
        focal_ratio_eff, inner, blockage = 0.4, 0.0, None
    model = models.ResolvedNumericalIlluminationBeamModel(
        "numerical_illumination",
        _illumination(kind, par, form, pattern),
        reflector,
    )
    frequency = 233.0 * _C / _D
    u_values = np.array([0.0, 0.5, 1.64, 7.3, 60.2, 209.7])
    got = analytic._numerical_voltage(  # pyright: ignore[reportPrivateUsage]
        model,
        u_values / 233.0,
        _D,
        frequency,
        blockage_ratio=blockage,
        real_dtype=_F64,
    )
    expected = np.array(
        [
            _quad_reference(
                kind, par, form or "", pattern, focal_ratio_eff, inner, float(u)
            )
            for u in u_values
        ]
    )
    assert float(np.max(np.abs(got - expected))) <= 2e-14


def test_float32_quadrature_converges_to_its_own_precision() -> None:
    model = models.ResolvedNumericalIlluminationBeamModel(
        "numerical_illumination",
        _illumination("corrugated_horn", (1.15,), None, "feed"),
        models.ResolvedPrimeFocusReflector("prime_focus"),
    )
    sin_theta = np.linspace(0.0, 1.0, 301)
    frequency = 65.0 * _C / _D
    single = analytic._numerical_voltage(  # pyright: ignore[reportPrivateUsage]
        model, sin_theta.astype(np.float32), _D, frequency, real_dtype=_F32
    )
    double = analytic._numerical_voltage(  # pyright: ignore[reportPrivateUsage]
        model, sin_theta, _D, frequency, real_dtype=_F64
    )
    assert single.dtype == np.float32
    assert float(np.max(np.abs(single.astype(np.float64) - double))) <= 2e-5


def test_unconverged_quadrature_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(analytic, "_HANKEL_MAX_DOUBLINGS", 0)
    with pytest.raises(BeamSamplingDerivationError, match="did not converge"):
        analytic._converged_hankel(  # pyright: ignore[reportPrivateUsage]
            lambda r: np.ones_like(r), np.array([3.0]), 0.0, real_dtype=_F64
        )


# --- configured beams ---------------------------------------------------------


def _setup(tmp_path: Path, model: dict[str, Any], frequency: float, preset: str):
    tmp_path.mkdir(parents=True, exist_ok=True)
    mapping = valid_config_mapping(
        tmp_path,
        beams={"mode": "analytic", "model": model},
        execution={
            "backend": "numpy",
            "precision": {"preset": preset},
            "sky_loading": {"executor": "thread", "max_workers": 1},
        },
        frequency={
            "mode": "explicit",
            "channel_frequencies_hz": [frequency],
            "channel_widths_hz": [1e6],
        },
        obs_time={
            "start_time": "2025-01-01T00:00:00",
            "duration_seconds": 1.0,
            "time_step_seconds": 1.0,
            "exposure_rule": "full_cadence",
        },
        baseline_selection={"correlations": "auto"},
    )
    simulator = Simulator.from_mapping(mapping, base_dir=tmp_path)
    simulator.setup()
    return simulator


def _voltage(simulator: Simulator, altitude: np.ndarray, frequency: float):
    antenna_id = simulator.beam_state.resolved.assignments[0].antenna_id
    assert type(antenna_id) is AntennaId
    jones = simulator.beam_system.evaluate_jones(
        antenna_id,
        altitude_rad=altitude,
        azimuth_rad=np.zeros(altitude.size, dtype=altitude.dtype),
        frequency_hz=frequency,
        time_mjd=60_000.0,
    )
    return np.asarray(jones[:, 0, 0])


@pytest.mark.parametrize(("preset", "tolerance"), [("double", 4e-16), ("single", 4e-7)])
def test_circular_aperture_uses_cos_altitude_near_the_zenith(
    tmp_path: Path, preset: str, tolerance: float
) -> None:
    """The parent formed ``sin(fl(pi/2) - alt)``: at float32 one ulp below the
    zenith its ``sin(theta)`` was 58 % off, and the float64 voltage error at
    ``D/lambda = 233`` reached 1.6e-14 over the sky."""
    frequency = 233.0 * _C / _D
    simulator = _setup(
        tmp_path,
        {"kind": "circular_aperture", "taper": {"kind": "uniform"}},
        frequency,
        preset,
    )
    dtype = np.float64 if preset == "double" else np.float32
    half_pi = dtype(np.pi) / dtype(2.0)
    altitude = np.array(
        [
            np.nextafter(half_pi, dtype(0.0)),
            half_pi - dtype(3e-7),
            half_pi - dtype(1e-3),
            dtype(1.2),
            dtype(0.4),
        ],
        dtype=dtype,
    )
    got = _voltage(simulator, altitude, frequency).real
    for value, alt in zip(got, altitude, strict=True):
        x = (
            mpmath.pi
            * mpmath.mpf(_D)
            * mpmath.cos(mpmath.mpf(float(alt)))
            / (mpmath.mpf(_C) / mpmath.mpf(frequency))
        )
        airy = 2 * mpmath.besselj(1, x) / x
        assert abs(float(value) - float(airy)) <= tolerance


@pytest.mark.parametrize(
    ("illumination", "form"),
    [
        (
            {
                "kind": "open_waveguide",
                "b_over_lambda": 0.7,
                "narrow_wall_over_lambda": 0.35,
            },
            "te10_ground_plane_bor1_v1",
        ),
        ({"kind": "open_waveguide", "b_over_lambda": 0.7}, "geometric_mean_te10_v1"),
        (
            {"kind": "dipole_ground_plane", "height_wavelengths": 0.2},
            "short_dipole_bor1_v1",
        ),
        (
            {"kind": "dipole_ground_plane", "height_wavelengths": 0.2},
            "e_plane_element_v1",
        ),
    ],
)
def test_configured_feed_forms_follow_their_published_expressions(
    tmp_path: Path, illumination: dict[str, Any], form: str
) -> None:
    frequency = 150e6
    model = {
        "kind": "numerical_illumination",
        "illumination": {
            **illumination,
            "form": form,
            "pattern": "aperture",
            "focal_ratio": 0.4,
        },
    }
    simulator = _setup(tmp_path, model, frequency, "double")
    altitude = np.pi / 2.0 - np.radians([0.0, 3.0, 9.0, 20.0, 40.0])
    got = _voltage(simulator, altitude, frequency).real
    kind = illumination["kind"]
    if kind == "open_waveguide":
        par: tuple[float, ...] = (0.7, 0.35)
    else:
        par = (0.2,)
    u_values = _D * np.cos(altitude) * frequency / _C
    expected = np.array(
        [
            _quad_reference(kind, par, form, "aperture", 0.4, 0.0, float(u))
            for u in u_values
        ]
    )
    assert float(np.max(np.abs(got - expected))) <= 2e-14


def test_feed_forms_are_required_and_keep_their_own_fields() -> None:
    from radiosim.io.beam_config import AnalyticBeamModelConfig

    adapter: TypeAdapter[Any] = TypeAdapter(AnalyticBeamModelConfig)
    base = {"kind": "numerical_illumination"}
    for illumination in (
        {"kind": "open_waveguide", "pattern": "feed"},
        {"kind": "dipole_ground_plane", "pattern": "feed"},
    ):
        with pytest.raises(ValidationError, match="form"):
            adapter.validate_python({**base, "illumination": illumination})
    with pytest.raises(ValidationError, match="narrow_wall_over_lambda"):
        adapter.validate_python(
            {
                **base,
                "illumination": {
                    "kind": "open_waveguide",
                    "pattern": "feed",
                    "form": "te10_ground_plane_bor1_v1",
                },
            }
        )
    with pytest.raises(ValidationError, match="narrow_wall_over_lambda"):
        adapter.validate_python(
            {
                **base,
                "illumination": {
                    "kind": "open_waveguide",
                    "pattern": "feed",
                    "form": "geometric_mean_te10_v1",
                    "narrow_wall_over_lambda": 0.3,
                },
            }
        )


# --- (e) the waveguide singularity --------------------------------------------


@pytest.mark.parametrize(
    "offset", [-1e-7, -5e-12, -2e-12, 0.0, 2e-12, 5e-12, 1e-11, 1e-9]
)
def test_waveguide_h_plane_is_exact_next_to_its_removable_singularity(
    offset: float,
) -> None:
    """The parent patched ``|1 - 4x^2| < 1e-12`` with ``pi/4``: 2.1e-5 relative
    error at ``x = 1/2 + 2e-12``."""
    x = np.array([0.5 + offset])
    got = analytic._te10_h_plane_factor(  # pyright: ignore[reportPrivateUsage]
        x, real_dtype=_F64
    )[0]
    with mpmath.workdps(50):
        xm = mpmath.mpf(float(x[0]))
        if xm == mpmath.mpf(0.5):
            reference = mpmath.pi / 4
        else:
            reference = mpmath.cos(mpmath.pi * xm) / (1 - 4 * xm * xm)
    assert abs(got - float(reference)) <= 4.0 * 2.0**-52 * float(abs(reference))


def test_public_waveguide_helper_has_no_singular_band() -> None:
    from radiosim.core.jones.beam.analytic import open_waveguide_illumination

    theta = np.array([math.asin(0.5 + 2e-12)])
    _e, h = open_waveguide_illumination(theta, 1.0)
    with mpmath.workdps(50):
        xm = mpmath.sin(mpmath.mpf(float(theta[0])))
        reference = mpmath.cos(mpmath.pi * xm) / (1 - 4 * xm * xm)
    assert abs(h[0] - float(reference)) <= 1e-15


# --- (f) the float32 support-leg saturation anchor ----------------------------


def test_float32_support_leg_keeps_its_saturation_anchor() -> None:
    """A 1.1 m leg on a 14 m dish: ratio 0.0785714..., not a binary32 value.

    The parent compared the float64 ratio with the float32 breakpoint, so the
    float32 panel set had no sqrt-anchored panel while float64 had one.
    """
    ratio = 1.1 / _D
    assert float(np.float32(ratio)) != ratio
    spec = ApertureSpecification(
        _D, "uniform", 1.0, 0.05, ((0.0, ratio), (np.pi / 2.0, ratio)), ()
    )
    for dtype in (_F64, _F32):
        anchored = [
            panel
            for panel in _radial_panels(spec, dtype)
            if panel.saturation_anchor is not None
        ]
        assert len(anchored) == 1, dtype
        assert anchored[0].saturation_anchor == float(np.asarray(ratio, dtype=dtype))


# --- (d) the diagnostic HPBW finder --------------------------------------------


def test_hpbw_finder_raises_when_there_is_no_half_power_crossing() -> None:
    """The parent returned ``2 * search_range_rad`` (1.0 rad) here."""
    from radiosim.core.jones.beam.analytic import (
        compute_hpbw_numerical,
        uniform_taper,
    )

    with pytest.raises(ValueError, match="never falls to half power"):
        compute_hpbw_numerical(uniform_taper, 10e6, 14.0)


def test_hpbw_finder_refuses_an_off_boresight_peak() -> None:
    from radiosim.core.jones.beam.analytic import compute_hpbw_numerical

    with pytest.raises(ValueError, match="not on boresight"):
        compute_hpbw_numerical(lambda u: np.exp(-((u - 0.3) ** 2)), 150e6, 14.0)


@pytest.mark.parametrize("peak", [1.0, 0.5])
def test_hpbw_finder_measures_the_full_width_at_half_its_own_peak(peak: float) -> None:
    """Airy: ``|2 J1(pi u)/(pi u)|^2 = 1/2`` at ``u = 0.514497...`` (brentq)."""
    from scipy.optimize import brentq

    from radiosim.core.jones.beam.analytic import compute_hpbw_numerical

    def airy(u: np.ndarray) -> np.ndarray:
        x = np.pi * np.asarray(u, dtype=np.float64)
        safe = np.where(x == 0.0, 1.0, x)
        return peak * np.where(x == 0.0, 1.0, 2.0 * jv(1, safe) / safe)

    u_half = brentq(lambda u: float(airy(np.array([u]))[0] / peak) ** 2 - 0.5, 0.3, 0.7)
    frequency = 1.4e9
    expected = 2.0 * math.asin(u_half * _C / frequency / _D)
    got = compute_hpbw_numerical(
        airy, frequency, _D, search_range_rad=0.05, n_samples=200_001
    )[0]
    assert abs(got - expected) <= 1e-9


# --- backend parity on the solver path ------------------------------------------


@pytest.mark.parametrize("backend_name", ["dask", "jax"])
@pytest.mark.parametrize(
    "model",
    [
        {
            "kind": "numerical_illumination",
            "illumination": {
                "kind": "open_waveguide",
                "form": "te10_ground_plane_bor1_v1",
                "pattern": "feed",
                "b_over_lambda": 0.7,
                "narrow_wall_over_lambda": 0.35,
            },
            "reflector": {
                "kind": "cassegrain",
                "magnification": 2.0,
                "secondary_diameter_m": 1.4,
            },
        },
        {
            "kind": "analytical_illumination",
            "illumination": {
                "kind": "dipole_ground_plane",
                "form": "short_dipole_bor1_v1",
                "pattern": "aperture",
                "height_wavelengths": 0.2,
            },
        },
        {"kind": "circular_aperture", "taper": {"kind": "uniform"}},
    ],
)
def test_point_path_backend_parity(
    tmp_path: Path, backend_name: str, model: dict[str, Any]
) -> None:
    from radiosim.core.visibility import calculate_visibility
    from tests.characterization.test_tier6_current_behavior import (
        WORKLOAD_LOCATION,
        WORKLOAD_TIME_GRID,
        _solver_components,
        _workload_point_sources,
    )
    from tests.unit.test_jones.test_backend_parity import assert_backend_parity

    frequencies = np.array([1.0e8, 1.01e8])
    instrument, beam_system, receptors = _solver_components(
        tmp_path,
        frequency={
            "mode": "explicit",
            "channel_frequencies_hz": list(frequencies),
            "channel_widths_hz": [1.0e6, 1.0e6],
        },
        beams={"mode": "analytic", "model": model},
    )
    sources = _workload_point_sources(polarized=True, gaussian=False)

    def build(backend: Any) -> Any:
        return calculate_visibility(
            instrument=instrument,
            beam_system=beam_system,
            source_arrays=sources,
            location=WORKLOAD_LOCATION,
            time_grid=WORKLOAD_TIME_GRID,
            frequencies=frequencies,
            backend=backend,
            receptors=receptors,
        )

    assert_backend_parity(build, backend_name=backend_name)
