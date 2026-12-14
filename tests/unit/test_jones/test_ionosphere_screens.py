"""Frozen-flow drift and the seeded turbulent screen of ``Z``.

Oracles are independent of the code under test: the elapsed time from calendar
arithmetic (a leap second counted by hand), the two azimuth readings from the
definition of a bearing, the Fourier-mode sum written out as a loop, Fried's
``6.8839 (r / r0)^(5/3)`` and the von Karman structure function in closed form
(``scipy.special.kv``), measured over many realisations with their sampling
error.
"""

from __future__ import annotations

import math
from datetime import datetime
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError
from scipy import integrate, special

from radiosim.backends import get_backend
from radiosim.core.jones.directions import DirectionBatch
from radiosim.core.jones.ionosphere import (
    EARTH_RADIUS_M,
    IonosphereJones,
    ResolvedTecModel,
)
from radiosim.core.jones.ionosphere_screens import (
    ResolvedFrozenFlow,
    ResolvedTurbulentTecModel,
    TurbulentScreen,
    screen_velocity_east_north,
    tec_structure_amplitude,
    turbulent_screen_key,
)
from radiosim.core.noise import noise_key
from radiosim.io.jones_config import IonosphereTermConfig, TurbulentTecModel

_BACKEND = get_backend("numpy")
_SHELL_M = 350_000.0
_POSITIONS = np.array(
    [[0.0, 0.0, 0.0], [3000.0, 1000.0, 0.0], [-1500.0, 2500.0, 2.0]],
    dtype=np.float64,
)
_EPOCH = "2025-01-01T00:00:00"
_EPOCH_MJD = 60676.0  # 2025-01-01 00:00 UTC
_NU_REF = 1.5e8
_RAD_PER_TECU = 2.0 * math.pi * 40.30819293981814e16 / 299_792_458.0 / _NU_REF
_FRIED = 2.0 * (4.8 * math.gamma(1.2)) ** (5.0 / 6.0)


def _directions(alt_deg, az_deg) -> DirectionBatch:
    alt = np.radians(np.atleast_1d(np.asarray(alt_deg, dtype=np.float64)))
    az = np.radians(np.atleast_1d(np.asarray(az_deg, dtype=np.float64)))
    return DirectionBatch.from_horizontal(
        alt_rad=alt,
        az_rad=az,
        dir_l=np.cos(alt) * np.sin(az),
        dir_m=np.cos(alt) * np.cos(az),
        dir_n=np.sin(alt),
        latitude_rad=math.radians(-30.72152),
        local_sidereal_time_rad=0.0,
    )


def _screen(seed: int = 7, r0_m: float = 5000.0, **kwargs: Any) -> TurbulentScreen:
    amplitude = tec_structure_amplitude(
        "r0", length_m=r0_m, reference_frequency_hz=_NU_REF
    )
    options = {"outer_scale": "kolmogorov", "length_m": 1.0e8}
    options.update(kwargs)
    return TurbulentScreen(amplitude=amplitude, seed=seed, **options)


_FLOW = ResolvedFrozenFlow(
    velocity_east_m_per_s=120.0,
    velocity_north_m_per_s=-45.0,
    reference_epoch_utc=_EPOCH,
)


def _term(
    drift: ResolvedFrozenFlow | None,
    *,
    positions: np.ndarray = _POSITIONS,
    plane: str = "ground_projected",
    screen: TurbulentScreen | None = None,
) -> IonosphereJones:
    return IonosphereJones(
        tec_model=ResolvedTurbulentTecModel(
            vertical_tec_tecu=15.0,
            screen=_screen() if screen is None else screen,
            screen_plane=plane,  # type: ignore[arg-type]
            drift=drift,
            strength={"kind": "r0", "r0_m": 5000.0, "reference_frequency_hz": _NU_REF},
        ),
        antenna_positions_enu_m=np.asarray(positions, dtype=np.float64),
        shell_height_m=_SHELL_M,
        rotation_measures_rad_m2=np.zeros(len(positions)),
        minimum_elevation_deg=0.0,
    )


# ---------------------------------------------------------------------------
# Frozen flow: time, velocity conventions, exact translation
# ---------------------------------------------------------------------------


def test_the_elapsed_time_counts_a_leap_second() -> None:
    """2016-12-31 had a leap second: that UTC day is 86401 SI seconds."""
    flow = ResolvedFrozenFlow(
        velocity_east_m_per_s=1.0,
        velocity_north_m_per_s=0.0,
        reference_epoch_utc="2016-12-31T00:00:00",
    )
    assert flow.elapsed_seconds(57754.0) == pytest.approx(86401.0, abs=1e-6)
    calendar = (datetime(2025, 1, 2, 6) - datetime(2025, 1, 1)).total_seconds()
    assert _FLOW.elapsed_seconds(_EPOCH_MJD + 1.25) == pytest.approx(calendar, abs=1e-5)


def test_the_two_azimuth_readings_differ_by_half_a_turn() -> None:
    toward = screen_velocity_east_north(
        speed_m_per_s=100.0, azimuth_deg=30.0, azimuth_names="toward"
    )
    came_from = screen_velocity_east_north(
        speed_m_per_s=100.0, azimuth_deg=210.0, azimuth_names="from"
    )
    np.testing.assert_allclose(toward, came_from, atol=1e-12)
    # A bearing of 90 degrees is East; a screen coming *from* the East moves West.
    east = screen_velocity_east_north(
        speed_m_per_s=50.0, azimuth_deg=90.0, azimuth_names="toward"
    )
    west = screen_velocity_east_north(
        speed_m_per_s=50.0, azimuth_deg=90.0, azimuth_names="from"
    )
    np.testing.assert_allclose(east, (50.0, 0.0), atol=1e-12)
    np.testing.assert_allclose(west, (-50.0, 0.0), atol=1e-12)


def _pierce_arc_m(position, alt_rad: float, az_rad: float, radius_m: float):
    """East and North arc, on a sphere of ``radius_m``, to a true pierce point.

    Written from the geometry alone: the ray ``p + t s`` from the antenna meets
    ``|x| = R_E + h``; the arc is the radius times the angle to the vertical.
    """
    ray = np.array(
        [
            math.cos(alt_rad) * math.sin(az_rad),
            math.cos(alt_rad) * math.cos(az_rad),
            math.sin(alt_rad),
        ]
    )
    origin = np.asarray(position) + np.array([0.0, 0.0, EARTH_RADIUS_M])
    shell = EARTH_RADIUS_M + _SHELL_M
    root = np.roots([1.0, 2.0 * (origin @ ray), origin @ origin - shell**2])
    pierce = origin + float(np.max(root.real)) * ray
    gamma = math.acos(min(1.0, pierce[2] / shell))
    bearing = math.atan2(pierce[0], pierce[1])
    return radius_m * gamma * math.sin(bearing), radius_m * gamma * math.cos(bearing)


@pytest.mark.parametrize("plane", ["ground_projected", "shell"])
def test_the_screen_at_t_is_the_screen_at_t_ref_shifted_by_v_dt(plane: str) -> None:
    """The column at ``t`` is the static pattern at ``x - v (t - t_ref)``.

    ``x`` is each antenna's own pierce point from an independent ray-sphere
    intersection, in metres on the ground or on the shell.  Low directions are
    included: their pierce points lie over a thousand kilometres away.
    """
    altitudes = [88.0, 60.0, 35.0, 12.0, 5.0]
    azimuths = [0.0, 75.0, 160.0, 250.0, 330.0]
    directions = _directions(altitudes, azimuths)
    radius = EARTH_RADIUS_M + (_SHELL_M if plane == "shell" else 0.0)
    drifting = _term(_FLOW, plane=plane)
    static = _term(None, plane=plane)
    screen = _screen()
    for hours in (0.0, 0.5, 7.0, -3.0):
        time_mjd = _EPOCH_MJD + hours / 24.0
        dt = (time_mjd - _EPOCH_MJD) * 86400.0  # the float difference is exact
        for row, position in enumerate(_POSITIONS):
            got = drifting.slant_tec_tecu(row, directions, time_mjd=time_mjd)
            for j, (alt, az) in enumerate(zip(altitudes, azimuths, strict=True)):
                x, y = _pierce_arc_m(
                    position, math.radians(alt), math.radians(az), radius
                )
                ratio = EARTH_RADIUS_M / (EARTH_RADIUS_M + _SHELL_M)
                slant = 1.0 / math.cos(math.asin(ratio * math.cos(math.radians(alt))))
                pattern = float(screen.delta_tec_tecu(x - 120.0 * dt, y + 45.0 * dt))
                assert got[j] == pytest.approx(slant * (15.0 + pattern), abs=1e-6)
            if hours == 0.0:
                np.testing.assert_allclose(
                    got, static.slant_tec_tecu(row, directions), rtol=1e-12
                )


def test_the_column_at_zenith_is_the_written_out_mode_sum() -> None:
    """``V0 + sum_m s_m (g cos k.(x - v dt) + h sin k.(x - v dt))``, as a loop."""
    screen = _screen(seed=3)
    modes = screen.modes()
    term = _term(_FLOW, screen=screen)
    zenith = _directions([90.0], [0.0])
    time_mjd = _EPOCH_MJD + 0.3
    dt = (time_mjd - _EPOCH_MJD) * 86400.0
    for row, position in enumerate(_POSITIONS):
        x, y = _pierce_arc_m(position, math.pi / 2, 0.0, EARTH_RADIUS_M)
        sx, sy = x - 120.0 * dt, y + 45.0 * dt
        total = 15.0
        for kx, ky, a, b in zip(
            modes["kappa_east"],
            modes["kappa_north"],
            modes["cos_amplitude"],
            modes["sin_amplitude"],
            strict=True,
        ):
            total += a * math.cos(kx * sx + ky * sy) + b * math.sin(kx * sx + ky * sy)
        got = term.slant_tec_tecu(row, zenith, time_mjd=time_mjd)[0]
        assert got == pytest.approx(total, rel=1e-9)


def test_a_value_depends_on_the_absolute_time_alone() -> None:
    directions = _directions([45.0, 20.0], [30.0, 280.0])
    times = [_EPOCH_MJD + k / 96.0 for k in range(6)]
    first = _term(_FLOW)
    forward = [first.slant_tec_tecu(1, directions, time_mjd=t) for t in times]
    second = _term(
        ResolvedFrozenFlow(
            velocity_east_m_per_s=120.0,
            velocity_north_m_per_s=-45.0,
            reference_epoch_utc=_EPOCH,
        )
    )
    backward = [second.slant_tec_tecu(1, directions, time_mjd=t) for t in times[::-1]]
    for a, b in zip(forward, backward[::-1], strict=True):
        np.testing.assert_array_equal(a, b)


def test_an_antenna_subset_sees_the_same_screen() -> None:
    """The screen is a function of position: dropping antennas changes nothing."""
    directions = _directions([70.0, 30.0], [10.0, 200.0])
    full = _term(_FLOW)
    subset = _term(_FLOW, positions=_POSITIONS[[2, 0]])
    time_mjd = _EPOCH_MJD + 0.2
    np.testing.assert_array_equal(
        full.slant_tec_tecu(2, directions, time_mjd=time_mjd),
        subset.slant_tec_tecu(0, directions, time_mjd=time_mjd),
    )
    np.testing.assert_array_equal(
        full.slant_tec_tecu(0, directions, time_mjd=time_mjd),
        subset.slant_tec_tecu(1, directions, time_mjd=time_mjd),
    )


def test_a_drifting_screen_needs_a_time() -> None:
    with pytest.raises(ValueError, match="needs time_mjd"):
        _term(_FLOW).slant_tec_tecu(0, _directions([45.0], [0.0]))


def test_a_translated_linear_gradient_leaves_every_correlation_unchanged() -> None:
    """Why a gradient's drift needs a derived rotation: it cancels in ``Z_p Z_q^*``.

    Translating ``V_0 + g . x`` by ``v dt`` gives ``(V_0 - g . v dt) + g . x``,
    which changes each ``Z`` but not the product of one antenna's ``Z`` with the
    conjugate of another's.
    """
    directions = _directions([75.0, 40.0, 15.0], [20.0, 140.0, 300.0])
    gradient = np.array([0.05, -0.02])

    def term(vertical: float) -> IonosphereJones:
        return IonosphereJones(
            tec_model=ResolvedTecModel(vertical, 0.05, -0.02, "pierce_point_shell"),
            antenna_positions_enu_m=_POSITIONS,
            shell_height_m=_SHELL_M,
            rotation_measures_rad_m2=np.zeros(len(_POSITIONS)),
            minimum_elevation_deg=0.0,
        )

    moved = 20.0 - float(gradient @ np.array([120.0, -45.0])) * 7200.0 / 1000.0
    phases = {}
    for label, one in (("static", term(20.0)), ("moved", term(moved))):
        p = one.dispersive_phase_rad(0, directions, _NU_REF)
        q = one.dispersive_phase_rad(1, directions, _NU_REF)
        phases[label] = (p, p - q)
    assert np.max(np.abs(phases["static"][0] - phases["moved"][0])) > 1.0
    np.testing.assert_allclose(phases["static"][1], phases["moved"][1], atol=1e-9)


# ---------------------------------------------------------------------------
# The turbulent screen: statistics against closed forms
# ---------------------------------------------------------------------------


def _measured_structure_function(
    make_screen, separations: np.ndarray, *, n_realisations: int, n_pairs: int
) -> tuple[np.ndarray, np.ndarray]:
    """Mean and standard error over realisations of ``(dTEC(x+r) - dTEC(x))^2``."""
    rng = np.random.default_rng(20261211)
    samples = np.empty((n_realisations, separations.size))
    for seed in range(n_realisations):
        screen = make_screen(seed)
        x = rng.uniform(-2.0e5, 2.0e5, n_pairs)
        y = rng.uniform(-2.0e5, 2.0e5, n_pairs)
        angle = rng.uniform(0.0, 2.0 * math.pi, n_pairs)
        base = screen.delta_tec_tecu(x, y)
        for j, r in enumerate(separations):
            moved = screen.delta_tec_tecu(x + r * np.cos(angle), y + r * np.sin(angle))
            samples[seed, j] = np.mean((moved - base) ** 2)
    return samples.mean(axis=0), samples.std(axis=0, ddof=1) / math.sqrt(n_realisations)


def _one_minus_j0_over_x2(x: float) -> float:
    """``(1 - J0(x)) / x^2``, by its power series below 0.5 (no cancellation)."""
    if x >= 0.5:
        return float((1.0 - special.j0(x)) / (x * x))
    term, total, k = 0.25, 0.0, 1
    while abs(term) > 1e-18:
        total += term
        k += 1
        term *= -((x / 2.0) ** 2) / (k * k)
    return total


def _band_limited_fraction(r: float, kappa_low: float, kappa_high: float) -> float:
    """``D_band(r) / D_pure(r)`` for a Kolmogorov band ``[kappa_low, kappa_high]``.

    ``D_pure = 4 pi A r^(5/3) I`` with ``I = Int_0^inf x^(-8/3)(1 - J0(x)) dx =
    -2^(-8/3) Gamma(-5/6) / Gamma(11/6)``; the band removes ``Int_0^a`` (written
    as ``x^(-2/3)`` times the smooth ``(1 - J0) / x^2``, by quadrature) and
    ``Int_b^inf``, which is ``(3/5) b^(-5/3)`` up to the ``J0`` part, bounded
    by ``b^(-8/3)`` and below 1e-7 of ``I`` for ``b > 300``.
    """
    total = -(2.0 ** (-8.0 / 3.0)) * math.gamma(-5.0 / 6.0) / math.gamma(11.0 / 6.0)
    a, b = kappa_low * r, kappa_high * r
    assert b > 300.0
    low, _ = integrate.quad(
        _one_minus_j0_over_x2, 0.0, a, weight="alg", wvar=(-2.0 / 3.0, 0.0)
    )
    high = 0.6 * b ** (-5.0 / 3.0)
    return (total - low - high) / total


def test_the_kolmogorov_structure_function_is_the_band_limited_law() -> None:
    """The mode sum's ensemble ``D_phi`` is Fried's law cut to the modelled band.

    ``r0 = 5 km`` at 150 MHz and ``L_max = 1e6 m``, chosen so the cut is large:
    the band-limited law is 4.6 %, 12.4 % and 17.9 % below ``6.8839 (r/r0)^(5/3)``
    at 50 m, 1 km and 3 km.  800 realisations x 32 random pairs.  The mean must
    sit within 4 standard errors of the band-limited law and at least 6 from the
    pure law at 1 and 3 km, so a wrong shortfall of a few percent is visible.

    The oracle's band edges are the configured ``2 pi / L_max`` and the
    documented ``2 pi / 1 m``, not what the screen reports.  The mode weights are
    then checked without sampling error: their sum is the closed form
    ``2 pi A (3/5) (kappa_low^(-5/3) - kappa_high^(-5/3))`` over those edges.
    """
    r0 = 5000.0
    separations = np.array([50.0, 1000.0, 3000.0])
    mean, error = _measured_structure_function(
        lambda seed: _screen(seed=seed, r0_m=r0, length_m=1.0e6),
        separations,
        n_realisations=800,
        n_pairs=32,
    )
    kappa_low, kappa_high = 2.0 * math.pi / 1.0e6, 2.0 * math.pi / 1.0
    one = _screen(seed=0, r0_m=r0, length_m=1.0e6)
    assert one.wavenumber_range == pytest.approx((kappa_low, kappa_high), rel=1e-12)
    assert one.ensemble_variance_tecu2 == pytest.approx(
        2.0
        * math.pi
        * one.amplitude
        * 0.6
        * (kappa_low ** (-5.0 / 3.0) - kappa_high ** (-5.0 / 3.0)),
        rel=1e-12,
    )
    magnitudes = np.hypot(one.modes()["kappa_east"], one.modes()["kappa_north"])
    assert kappa_low <= magnitudes.min() < kappa_low * 10.0 ** (1.0 / 16.0)
    assert kappa_high * 10.0 ** (-1.0 / 16.0) < magnitudes.max() <= kappa_high
    pure = _FRIED * (separations / r0) ** (5.0 / 3.0)
    band = pure * np.array(
        [_band_limited_fraction(r, kappa_low, kappa_high) for r in separations]
    )
    measured = mean * _RAD_PER_TECU**2
    standard_error = error * _RAD_PER_TECU**2
    assert np.all(np.abs(measured - band) < 4.0 * standard_error), (
        measured / band,
        standard_error / band,
    )
    assert np.all(np.abs(measured - pure)[1:] > 6.0 * standard_error[1:]), (
        measured / pure,
        standard_error / pure,
    )
    # The documented two-term shortfall agrees with the quadrature.
    two_term = (
        1.0
        - 0.6706 * (kappa_low * separations) ** (1.0 / 3.0)
        - 0.5365 * (kappa_high * separations) ** (-5.0 / 3.0)
    )
    np.testing.assert_allclose(two_term, band / pure, atol=2e-4)


def test_the_von_karman_structure_function_is_the_closed_form() -> None:
    """``D(r) = 2 (sigma^2 - B(r))`` with the Bessel-K covariance.

    ``B(r) = 2 pi A (r / (2 kappa_0))^(5/6) K_{5/6}(kappa_0 r) / Gamma(11/6)``,
    ``sigma^2 = 2 pi A (3/5) kappa_0^(-5/3)``; ``L_0 = 10 km``, separations up to
    40 km where the outer scale has flattened the curve.
    """
    amplitude = tec_structure_amplitude(
        "differential_tec_rms", length_m=1000.0, rms_tecu=0.01
    )
    outer = 10_000.0
    kappa_0 = 2.0 * math.pi / outer
    separations = np.array([200.0, 2000.0, 10000.0, 40000.0])
    mean, error = _measured_structure_function(
        lambda seed: TurbulentScreen(
            amplitude=amplitude, outer_scale="von_karman", length_m=outer, seed=seed
        ),
        separations,
        n_realisations=300,
        n_pairs=64,
    )
    variance = 2.0 * math.pi * amplitude * 0.6 * kappa_0 ** (-5.0 / 3.0)
    covariance = (
        2.0
        * math.pi
        * amplitude
        * (separations / (2.0 * kappa_0)) ** (5.0 / 6.0)
        * special.kv(5.0 / 6.0, kappa_0 * separations)
        / math.gamma(11.0 / 6.0)
    )
    expected = 2.0 * (variance - covariance)
    assert np.all(np.abs(mean - expected) < 4.0 * error), (
        mean / expected,
        error / expected,
    )
    # The modelled band holds the closed-form variance to the 1e-4 left above 1 m.
    screen = TurbulentScreen(
        amplitude=amplitude, outer_scale="von_karman", length_m=outer, seed=0
    )
    assert screen.ensemble_variance_tecu2 == pytest.approx(variance, rel=1e-4)


def test_the_three_strengths_are_one_amplitude_written_three_ways() -> None:
    """``r_diff = r0 6.8839^(-3/5)``; ``rms^2 = D_TEC(b)`` on the power law."""
    r0 = 8000.0
    from_r0 = tec_structure_amplitude("r0", length_m=r0, reference_frequency_hz=_NU_REF)
    from_diffractive = tec_structure_amplitude(
        "diffractive_scale",
        length_m=r0 * _FRIED ** (-3.0 / 5.0),
        reference_frequency_hz=_NU_REF,
    )
    separation = 2500.0
    phase_d = _FRIED * (separation / r0) ** (5.0 / 3.0)
    rms = math.sqrt(phase_d) / _RAD_PER_TECU
    from_rms = tec_structure_amplitude(
        "differential_tec_rms", length_m=separation, rms_tecu=rms
    )
    assert from_diffractive == pytest.approx(from_r0, rel=1e-13)
    assert from_rms == pytest.approx(from_r0, rel=1e-13)
    # A lower reference frequency at the same r0 is a weaker TEC screen, as nu^2.
    half = tec_structure_amplitude(
        "r0", length_m=r0, reference_frequency_hz=_NU_REF / 2
    )
    assert half == pytest.approx(from_r0 / 4.0, rel=1e-14)


def test_the_realisation_is_a_function_of_the_seed() -> None:
    a, b, c = _screen(seed=11), _screen(seed=11), _screen(seed=12)
    for name, array in a.modes().items():
        np.testing.assert_array_equal(array, b.modes()[name])
        assert not np.array_equal(array, c.modes()[name])
    assert turbulent_screen_key(11) != noise_key(11)
    with pytest.raises(ValueError, match="seed"):
        turbulent_screen_key(-1)


def test_the_phase_scales_as_one_over_frequency() -> None:
    term = _term(_FLOW)
    directions = _directions([55.0, 25.0], [100.0, 300.0])
    time_mjd = _EPOCH_MJD + 0.1
    low = term.dispersive_phase_rad(1, directions, 1.0e8, time_mjd=time_mjd)
    high = term.dispersive_phase_rad(1, directions, 3.0e8, time_mjd=time_mjd)
    np.testing.assert_allclose(low, 3.0 * high, rtol=1e-14)


def test_the_record_carries_the_screen() -> None:
    config = _term(_FLOW).get_config()
    screen = config["tec_screen"]
    assert screen["kind"] == "turbulent"
    assert screen["seed"] == 7
    assert screen["outer_scale"] == {"kind": "kolmogorov", "length_m": 1.0e8}
    assert screen["drift"]["velocity_east_m_per_s"] == 120.0
    assert screen["n_modes"] == _screen().n_modes
    assert "gradient_east_tecu_per_km" not in config


# ---------------------------------------------------------------------------
# The configuration block
# ---------------------------------------------------------------------------

_TURBULENT: dict[str, Any] = {
    "kind": "turbulent",
    "vertical_tec_tecu": 10.0,
    "strength": {"kind": "r0", "r0_m": 4000.0, "reference_frequency_hz": 1.5e8},
    "outer_scale": {"kind": "von_karman", "outer_scale_m": 30000.0},
    "screen_plane": "shell",
    "seed": 42,
}
_DRIFT: dict[str, Any] = {
    "velocity": {
        "kind": "speed_azimuth",
        "speed_m_per_s": 150.0,
        "azimuth_deg": 60.0,
        "azimuth_names": "toward",
    },
    "reference_epoch_utc": "2024-12-31T22:00:00",
}


def test_a_static_screen_dumps_without_a_drift_key() -> None:
    dumped = TurbulentTecModel.model_validate(_TURBULENT).model_dump(mode="json")
    assert "drift" not in dumped
    with_drift = TurbulentTecModel.model_validate({**_TURBULENT, "drift": _DRIFT})
    assert with_drift.model_dump(mode="json")["drift"] == _DRIFT


@pytest.mark.parametrize(
    "missing", ["strength", "outer_scale", "screen_plane", "seed", "vertical_tec_tecu"]
)
def test_every_choice_of_the_screen_is_required(missing: str) -> None:
    block = {key: value for key, value in _TURBULENT.items() if key != missing}
    with pytest.raises(ValidationError, match=missing):
        TurbulentTecModel.model_validate(block)


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (
            {"strength": {"kind": "r0", "r0_m": 0.0, "reference_frequency_hz": 1e8}},
            "greater than 0",
        ),
        (
            {
                "strength": {
                    "kind": "differential_tec_rms",
                    "rms_tecu": 0.0,
                    "separation_m": 1e3,
                }
            },
            "greater than 0",
        ),
        ({"strength": {"kind": "r0", "r0_m": 4000.0}}, "reference_frequency_hz"),
        ({"seed": -1}, "greater than or equal to 0"),
        ({"seed": 1.5}, "int"),
        ({"screen_plane": "sky"}, "ground_projected"),
        ({"outer_scale": {"kind": "kolmogorov"}}, "largest_scale_m"),
    ],
)
def test_an_inert_or_incomplete_screen_is_refused(change, match) -> None:
    with pytest.raises(ValidationError, match=match):
        TurbulentTecModel.model_validate({**_TURBULENT, **change})


@pytest.mark.parametrize(
    ("drift", "match"),
    [
        (
            {
                "velocity": {
                    "kind": "east_north",
                    "east_m_per_s": 0.0,
                    "north_m_per_s": 0.0,
                },
                "reference_epoch_utc": _EPOCH,
            },
            "does not move the screen",
        ),
        (
            {
                "velocity": {
                    "kind": "speed_azimuth",
                    "speed_m_per_s": 100.0,
                    "azimuth_deg": 45.0,
                },
                "reference_epoch_utc": _EPOCH,
            },
            "azimuth_names",
        ),
        (
            {
                "velocity": {
                    "kind": "east_north",
                    "east_m_per_s": 1.0,
                    "north_m_per_s": 0.0,
                }
            },
            "reference_epoch_utc",
        ),
        ({**_DRIFT, "reference_epoch_utc": "2025-01-01 00:00:00"}, "ISO 8601"),
        (
            {**_DRIFT, "reference_epoch_utc": "2025-02-30T00:00:00"},
            "not a calendar time",
        ),
    ],
)
def test_an_incomplete_or_inert_drift_is_refused(drift, match) -> None:
    with pytest.raises(ValidationError, match=match):
        TurbulentTecModel.model_validate({**_TURBULENT, "drift": drift})


def test_a_uniform_screen_takes_no_drift() -> None:
    """A gradient takes one only with a derived rotation measure, tested there."""
    tec = {"kind": "constant", "vertical_tec_tecu": 5.0, "drift": _DRIFT}
    with pytest.raises(ValidationError, match="Extra inputs"):
        IonosphereTermConfig.model_validate(
            {
                "tec": tec,
                "antenna_geometry": "array_reference",
                "array_reference_tolerance": {"slant_tec_tecu": 1e-2},
                "minimum_elevation_deg": 0.0,
            }
        )


# ---------------------------------------------------------------------------
# Through resolution and the solver
# ---------------------------------------------------------------------------

_SOLVER_TURBULENT = {
    "Z": {
        "tec": {
            **_TURBULENT,
            "strength": {"kind": "r0", "r0_m": 800.0, "reference_frequency_hz": 1.5e8},
            "drift": _DRIFT,
        },
        "antenna_geometry": "array_reference",
        "array_reference_tolerance": {"slant_tec_tecu": 1e-2},
        "minimum_elevation_deg": 0.0,
    }
}
_SOLVER_STATIC = {
    "Z": {
        "tec": {**_SOLVER_TURBULENT["Z"]["tec"]},
        "antenna_geometry": "array_reference",
        "array_reference_tolerance": {"slant_tec_tecu": 1e-2},
        "minimum_elevation_deg": 0.0,
    }
}
_SOLVER_STATIC["Z"]["tec"].pop("drift")


def test_the_screen_enters_the_jones_fingerprint(tmp_path) -> None:
    from tests.unit.test_core.test_jones_resolution import resolve_for

    drifting = resolve_for(tmp_path, _SOLVER_TURBULENT)
    static = resolve_for(tmp_path, _SOLVER_STATIC)
    reseeded_block = {
        "Z": {
            **_SOLVER_STATIC["Z"],
            "tec": {**_SOLVER_STATIC["Z"]["tec"], "seed": 43},
        }
    }
    reseeded = resolve_for(tmp_path, reseeded_block)
    digests = {
        drifting.provenance.jones_sha256,
        static.provenance.jones_sha256,
        reseeded.provenance.jones_sha256,
    }
    assert len(digests) == 3
    assert "drift" not in static.provenance.term_snapshots["Z"]["tec"]
    term = drifting.term("Z")
    assert term is not None
    flow = term.tec_model.drift
    assert (flow.velocity_east_m_per_s, flow.velocity_north_m_per_s) == pytest.approx(
        (150.0 * math.sin(math.radians(60.0)), 150.0 * math.cos(math.radians(60.0)))
    )


def test_a_negative_background_column_is_refused_with_r9(tmp_path) -> None:
    from radiosim.core.jones_errors import InvalidJonesConfigError
    from tests.unit.test_core.test_jones_resolution import resolve_for

    block = {
        "Z": {
            "tec": {**_TURBULENT, "vertical_tec_tecu": -1.0},
            "antenna_geometry": "array_reference",
            "array_reference_tolerance": {"slant_tec_tecu": 1e-2},
            "minimum_elevation_deg": 0.0,
        }
    }
    with pytest.raises(InvalidJonesConfigError, match="non-negative"):
        resolve_for(tmp_path, block)


def test_an_outer_scale_below_the_smallest_modelled_scale_is_refused(tmp_path) -> None:
    from radiosim.core.jones_errors import InvalidJonesConfigError
    from tests.unit.test_core.test_jones_resolution import resolve_for

    block = {
        "Z": {
            "tec": {
                **_TURBULENT,
                "outer_scale": {"kind": "kolmogorov", "largest_scale_m": 0.5},
            },
            "antenna_geometry": "array_reference",
            "array_reference_tolerance": {"slant_tec_tecu": 1e-2},
            "minimum_elevation_deg": 0.0,
        }
    }
    with pytest.raises(InvalidJonesConfigError, match="smallest modelled scale"):
        resolve_for(tmp_path, block)


def _dir(tmp_path, name):
    path = tmp_path / name
    path.mkdir()
    return path


def _cube(tmp_path, jones, time_grid, *, workers: int = 1):
    from radiosim.core.runtime_config import ResolvedSolverExecutionConfig
    from radiosim.core.visibility import calculate_visibility
    from tests.characterization.test_tier6_current_behavior import (
        WORKLOAD_LOCATION,
        _workload_point_sources,
    )
    from tests.unit.test_core.test_jones_resolution import (
        solver_components_with_jones,
    )

    instrument, beam_system, receptors, jones_terms, frequencies = (
        solver_components_with_jones(tmp_path, jones)
    )
    return np.asarray(
        calculate_visibility(
            instrument=instrument,
            beam_system=beam_system,
            source_arrays=_workload_point_sources(polarized=True, gaussian=False),
            location=WORKLOAD_LOCATION,
            time_grid=time_grid,
            frequencies=frequencies,
            backend=_BACKEND,
            receptors=receptors,
            jones_terms=jones_terms,
            solver_execution=ResolvedSolverExecutionConfig(
                workers=workers, executor="thread"
            ),
        )
    )


def test_the_screen_changes_the_visibilities_and_selections_keep_its_values(
    tmp_path,
) -> None:
    """Effect, drift effect, time-subset identity and worker-count identity."""
    from radiosim.core.time_grid import build_observation_time_grid

    full_grid = build_observation_time_grid(
        start_time="2025-01-01T00:00:00",
        duration_seconds=1800.0,
        cadence_seconds=600.0,
        exposure_rule="full_cadence",
    )
    late_grid = build_observation_time_grid(
        start_time="2025-01-01T00:10:00",
        duration_seconds=1200.0,
        cadence_seconds=600.0,
        exposure_rule="full_cadence",
    )
    clean = _cube(_dir(tmp_path, "c"), None, full_grid)
    static = _cube(_dir(tmp_path, "s"), _SOLVER_STATIC, full_grid)
    drifting = _cube(_dir(tmp_path, "d"), _SOLVER_TURBULENT, full_grid)
    threaded = _cube(_dir(tmp_path, "w"), _SOLVER_TURBULENT, full_grid, workers=3)
    late = _cube(_dir(tmp_path, "l"), _SOLVER_TURBULENT, late_grid)

    scale = float(np.max(np.abs(clean)))
    assert float(np.max(np.abs(static - clean))) / scale > 1e-3
    assert float(np.max(np.abs(drifting - static))) / scale > 1e-3
    np.testing.assert_array_equal(threaded, drifting)
    # Time is the first axis; the late run holds samples 1 and 2 of the full one.
    np.testing.assert_allclose(late, drifting[1:], rtol=0.0, atol=1e-12 * scale)
