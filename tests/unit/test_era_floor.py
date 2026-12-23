"""The Earth-rotation-angle floor of ``tests/support/era_floor.py``, checked against ERFA.

The derivation is in that module's docstring.  These tests check its three
claims on the installed pyerfa: the values ``era00`` returns at one epoch lie on
the stated lattice, one evaluation is within the stated rounding bound of the
exact formula, and two instants one float64 unit apart can land one lattice step
apart, which moves a long-baseline visibility by an amount inside the derived
floor and far above float64 noise.
"""

from __future__ import annotations

import math
from fractions import Fraction

import erfa
import numpy as np
import pytest

from tests.support import era_floor

#: 2015-01-01, 2025-01-01 and 2045-01-01 (UT1 Julian day numbers at midnight),
#: one in each of three binades of the unreduced angle.
EPOCHS = {
    2457023.5: 2.0**-46,
    2460676.5: 2.0**-45,
    2467981.5: 2.0**-44,
}


def _wrapped(difference: np.ndarray) -> np.ndarray:
    """Into ``(-pi, pi]``, leaving a small difference untouched (and so exact)."""
    difference = np.asarray(difference)
    return np.where(
        difference > math.pi,
        difference - 2.0 * math.pi,
        np.where(difference <= -math.pi, difference + 2.0 * math.pi, difference),
    )


def _day_fractions(count: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).uniform(-0.5, 0.5, count)


def test_airy_power_slope_constant_matches_scipy():
    from scipy.special import j1

    x = np.linspace(1.3, 1.7, 400001)
    power = (2.0 * j1(x) / x) ** 2
    slope = np.max(np.abs(np.gradient(power, x)))
    assert slope <= era_floor.AIRY_POWER_MAX_SLOPE_PER_X < slope * (1.0 + 2e-5)


@pytest.mark.parametrize(("jd1", "lattice"), EPOCHS.items())
def test_era00_values_lie_on_the_epoch_lattice(jd1: float, lattice: float):
    """Differences of ``era00`` at one epoch are whole multiples of ``L``, which doubles per binade.

    The instants span 8.6 s around an angle of 3 rad, so no two of them reduce
    by a different number of turns and every difference is exact.
    """
    assert np.all(
        era_floor.era00_lattice_rad(np.full(1000, jd1), _day_fractions(1000, 1))
        == lattice
    )
    offset = (3.0 - erfa.era00(jd1, 0.0)) % (2.0 * math.pi) / (2.0 * math.pi)
    centre = offset if offset <= 0.45 else offset - 1.0
    fractions = centre + np.random.default_rng(int(jd1)).uniform(0.0, 1e-4, 20000)
    jd1s = np.full_like(fractions, jd1)
    angles = erfa.era00(jd1s, fractions)
    assert 2.9 < angles.min() and angles.max() < 3.1
    steps = (angles - angles[0]) / lattice
    assert np.all(steps == np.round(steps))
    # The emulation in the helper rounds every operation separately; this
    # platform's build may fuse one multiply-add, but its values sit on the
    # same lattice.
    emulated = era_floor.era00_unfused_rad(jd1s, fractions)
    across = (angles - emulated) / lattice
    assert np.all(across == np.round(across))
    assert np.max(np.abs(across)) <= 2.0


def _exact_era00(jd1: float, jd2: float) -> Fraction:
    """``era00``'s formula on the same doubles, with its double constants, exactly."""
    d1, d2 = (jd1, jd2) if jd1 < jd2 else (jd2, jd1)
    t = Fraction(d1) + (Fraction(d2) - Fraction(era_floor.DJ00))
    f = Fraction(math.fmod(d1, 1.0)) + Fraction(math.fmod(d2, 1.0))
    turns = (
        f
        + Fraction(era_floor.ERA_CONSTANT_TURNS)
        + Fraction(era_floor.ERA_RATE_TURNS_PER_DAY) * t
    )
    angle = Fraction(era_floor.D2PI) * turns
    two_pi = Fraction(era_floor.D2PI)
    return angle - two_pi * math.floor(angle / two_pi)


@pytest.mark.parametrize("jd1", EPOCHS)
def test_era00_is_within_the_rounding_bound_of_the_exact_formula(jd1: float):
    fractions = _day_fractions(400, seed=7 + int(jd1))
    jd1s = np.full_like(fractions, jd1)
    bound = era_floor.era00_rounding_bound_rad(jd1s, fractions)
    native = erfa.era00(jd1s, fractions)
    emulated = era_floor.era00_unfused_rad(jd1s, fractions)
    worst = 0.0
    for index, fraction in enumerate(fractions):
        exact = _exact_era00(jd1, float(fraction))
        for value in (native[index], emulated[index]):
            error = float(Fraction(float(value)) - exact)
            error = (error + math.pi) % (2.0 * math.pi) - math.pi
            assert abs(error) <= bound[index]
            worst = max(worst, abs(error) / bound[index])
    # The bound is a worst case, not a gross overestimate.
    assert worst > 0.25


@pytest.mark.parametrize("jd1", EPOCHS)
def test_one_unit_of_jd2_moves_era00_by_whole_steps_within_the_bound(jd1: float):
    fractions = _day_fractions(200000, seed=11 + int(jd1))
    neighbours = np.nextafter(fractions, 1.0)
    jd1s = np.full_like(fractions, jd1)
    moved = _wrapped(erfa.era00(jd1s, neighbours) - erfa.era00(jd1s, fractions))
    lattice = era_floor.era00_lattice_rad(jd1s, fractions)
    bound = era_floor.era00_disagreement_bound_rad(
        jd1s, fractions, instant_difference_days=neighbours - fractions
    )
    assert np.all(np.abs(moved) <= bound)
    steps = moved / lattice
    assert np.all(steps == np.round(steps))
    # Most perturbations move nothing; some move one whole step.
    assert np.mean(steps == 0.0) > 0.98
    assert np.any(steps == 1.0)


def test_disagreement_bound_at_the_benchmark_epoch():
    """2025-01-01: ``L = 2**-45``, ``E`` about 5.3e-14 rad, three steps in all."""
    jd1, jd2 = 2460677.0, -0.4998842592592593
    assert era_floor.era00_lattice_rad(jd1, jd2) == 2.0**-45
    assert 5.2e-14 < era_floor.era00_rounding_bound_rad(jd1, jd2) < 5.4e-14
    assert era_floor.era00_disagreement_bound_rad(jd1, jd2) == 3 * 2.0**-45


UNIT_ROUNDOFF = 2.0**-53

#: A long baseline, perpendicular to the pole's projection on the ground
#: (east-west), at a frequency where it is 1000 wavelengths.
BASELINE_ENU_M = np.array([1499.0, 0.0, 0.0])
FREQUENCY_HZ = era_floor.C_LIGHT / 1.499


def _flip_instant():
    """A UTC instant at 2025-01-01 whose one-unit neighbour moves ``era00`` one step.

    Searched through astropy's own UTC -> UT1 conversion under RadioSim's pinned
    Earth-orientation table, so the flip is the one an ``AltAz`` transform sees.
    """
    from astropy.time import Time

    jd1 = 2460677.0
    fractions = -0.5 + np.arange(1, 4001) * (10.0 / 86400.0)
    neighbours = np.nextafter(fractions, 1.0)
    first = Time(np.full_like(fractions, jd1), fractions, format="jd", scale="utc")
    second = Time(np.full_like(fractions, jd1), neighbours, format="jd", scale="utc")
    era_first = erfa.era00(first.ut1.jd1, first.ut1.jd2)
    era_second = erfa.era00(second.ut1.jd1, second.ut1.jd2)
    lattice = era_floor.era00_lattice_rad(first.ut1.jd1, first.ut1.jd2)
    steps = _wrapped(era_second - era_first) / lattice
    flips = np.flatnonzero(np.abs(steps) == 1.0)
    assert flips.size, "no one-step flip found in the searched instants"
    index = int(flips[0])
    return jd1, float(fractions[index]), float(neighbours[index]), float(lattice[index])


def test_one_unit_flip_moves_a_long_baseline_visibility_within_the_floor():
    from astropy import units
    from astropy.coordinates import AltAz, EarthLocation, SkyCoord
    from astropy.time import Time

    from radiosim.core.iers import pinned_earth_orientation_for_discarded_values

    location = EarthLocation.from_geodetic(
        21.42830 * units.deg, -30.72152 * units.deg, 1051.69 * units.m
    )
    with pinned_earth_orientation_for_discarded_values():
        jd1, before, after, lattice = _flip_instant()
        assert after == np.nextafter(before, 1.0)
        # Sources near transit on the celestial equator, the directions
        # perpendicular to both the east-west baseline and the pole, where a
        # rotation about the pole moves the fringe phase the most.  The one at
        # the meridian carries nearly all the flux, so the sum stays coherent
        # and the jump comes close to the worst case.
        local_sidereal = (
            Time(jd1, before, format="jd", scale="utc")
            .sidereal_time("apparent", longitude=location.lon)
            .deg
        )
        sources = SkyCoord(
            ra=(local_sidereal + np.array([-4.0, -2.0, 0.0, 2.0, 4.0])) * units.deg,
            dec=np.array([-3.0, 2.0, 0.0, -1.0, 3.0]) * units.deg,
            frame="icrs",
        )
        directions = []
        for fraction in (before, after):
            frame = AltAz(
                obstime=Time(jd1, fraction, format="jd", scale="utc"),
                location=location,
                pressure=0.0 * units.hPa,
            )
            apparent = sources.transform_to(frame)
            alt = apparent.alt.rad
            az = apparent.az.rad
            directions.append(
                np.stack(
                    (np.cos(alt) * np.sin(az), np.cos(alt) * np.cos(az), np.sin(alt)),
                    axis=-1,
                )
            )
    assert np.all(directions[0][:, 2] > 0.5)
    flux = np.array([1e-3, 1e-3, 1.0, 1e-3, 1e-3])

    # The sky turned rigidly by one lattice step: no direction moved further.
    displacement = np.linalg.norm(directions[1] - directions[0], axis=-1)
    assert np.max(displacement) <= lattice * (1.0 + 1e-6) + 1e-15
    assert np.max(displacement) > 0.5 * lattice

    wavelength = era_floor.C_LIGHT / FREQUENCY_HZ
    visibilities = [
        np.sum(flux * np.exp(-2j * np.pi * (s @ BASELINE_ENU_M) / wavelength))
        for s in directions
    ]
    scale = float(np.sum(flux))  # the autocorrelation of this unit-beam sky
    jump = abs(visibilities[1] - visibilities[0]) / scale

    floor_one_step = era_floor.era_visibility_floor(
        lattice, np.linalg.norm(BASELINE_ENU_M), FREQUENCY_HZ, 0.0, 1.0
    )
    floor_bound = era_floor.era_visibility_floor(
        float(era_floor.era00_disagreement_bound_for_utc_rad(jd1, before)),
        np.linalg.norm(BASELINE_ENU_M),
        FREQUENCY_HZ,
        0.0,
        1.0,
    )
    float64_noise = UNIT_ROUNDOFF * (
        2.0 * np.pi * np.linalg.norm(BASELINE_ENU_M) / wavelength + np.log2(flux.size)
    )
    # Within one step's floor (up to the fringe's own round-off on each side) and
    # so within the derived disagreement bound.
    assert jump <= floor_one_step + 2.0 * float64_noise
    assert floor_one_step < floor_bound
    # The jump is the rotation, not round-off: most of one step's worst case,
    # and far above the fringe's float64 floor.
    assert jump > 0.5 * floor_one_step
    assert jump > 100.0 * float64_noise
