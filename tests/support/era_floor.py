"""The Earth-rotation-angle floor of a comparison across machines or codes.

Plain NumPy, no RadioSim and no ERFA import, so a comparison script outside the
test suite (``output/benchmarks-20261208/compare_cubes.py``) can use it too.

Where the floor comes from
==========================

Every ``ICRS -> AltAz`` transform RadioSim makes goes through astropy's
``apco``, which takes the Earth rotation angle from ERFA ``era00``.  For a UT1
date split ``(dj1, dj2)``, ``era00`` evaluates, in IEEE double precision::

    d1, d2 = sorted((dj1, dj2))  # d1 the smaller part
    t = d1 + (d2 - 2451545.0)  # days since J2000
    f = fmod(d1, 1.0) + fmod(d2, 1.0)  # fraction of the day
    x = f + 0.7790572732640 + 0.00273781191135448 * t  # turns
    theta = eraAnp(D2PI * x)  # radians, reduced to [0, 2 pi)

``D2PI * x`` is the *unreduced* angle, about ``2 pi (0.78 + 0.0027378 t)``.
Its float64 neighbours are ``ulp(|D2PI * x|)`` apart, and ``eraAnp``'s
``fmod`` is exact, so every value ``era00`` can return at one epoch lies on a
lattice of that spacing, ``L`` (:func:`era00_lattice_rad`).  ``L`` is not a
universal constant: it is ``2**(e - 52)`` with ``2**e <= |D2PI * x| < 2**(e+1)``,
so it doubles each time the unreduced angle crosses a power of two.  With the
day fraction ``f`` taken near zero:

==========================  ===============  ========================
unreduced angle (rad)       ``L`` (rad)      UT1 dates (about)
==========================  ===============  ========================
``[32, 64)``                ``2**-47``       2004-04 to 2009-05
``[64, 128)``               ``2**-46``       2009-05 to 2019-08
``[128, 256)``              ``2**-45``       2019-08 to 2039-12
``[256, 512)``              ``2**-44``       2039-12 to 2080-09
==========================  ===============  ========================

Each boundary moves by up to half a turn of ``f``, about 183 days either way,
with the split a caller hands to ``era00`` (astropy's ``jd2`` lies in
``[-0.5, 0.5]``).  At 2025-01-01, the date of the benchmark and cross-simulator
cases, ``L = 2**-45 = 2.84e-14`` rad.

Two evaluations of ``era00`` that differ only in rounding decisions -- the
same instant on two builds (the osx-arm64 pyerfa fuses ``0.0027378... * t +
(f + 0.779...)`` into one ``fmadd``; the linux-64 build rounds the product and
the sum separately), or two instants one float64 unit apart -- can land on
different lattice points.  Each operation above rounds once, by at most half a
unit in the last place of its result, so one evaluation is within

    ``E = D2PI (0.0027378 ulp(t) + ulp(f) + ulp(c t) + ulp(f + K) + ulp(x)) / 2
    + ulp(D2PI x) / 2 + ulp(2 pi) / 2``

of the same formula evaluated exactly on the same doubles
(:func:`era00_rounding_bound_rad`; the last term is ``eraAnp``'s ``+ D2PI``
for a negative remainder; a fused build skips the product's rounding, so the
bound covers it too).  The constants' own decimal and binary representation
(``0.00273781191135448``, ``D2PI``) is the same in every ERFA build and
cancels between them.  Two evaluations therefore differ by at most
``2 E + |exact(a) - exact(b)|``, and, both being lattice points, by a whole
number of steps ``L`` (:func:`era00_disagreement_bound_rad`).  At 2025-01-01
``E = 5.3e-14`` rad and the bound is three steps, ``8.5e-14`` rad.  Measured
(``tests/unit/test_era_floor.py``, osx-arm64 pyerfa): a one-unit change of
``jd2`` moved ``era00`` by 0, 1 or 2 steps; the fused osx-arm64 build and an
unfused emulation disagree by 0 or 1 step at this epoch and by up to 2 steps
at others.

From an angle to a visibility
=============================

An Earth-rotation-angle error ``delta`` is a rigid rotation of the sky about
the celestial pole ``p``: each direction moves by ``delta (p x s)``.  The fringe
phase ``2 pi b . s / lambda`` then changes by ``2 pi delta b . (p x s) /
lambda = 2 pi delta s . (b x p) / lambda``, at most ``2 pi delta |b| / lambda``
over all directions (equality for a baseline perpendicular to the pole and a
source perpendicular to both).  A primary beam fixed to the ground is sampled
``delta`` away from where it was, which changes a source's response by at most
``delta`` times the beam's largest slope ``|dA/d theta|``.  So, with ``S`` the
summed source amplitude (each correlation of a source is at most its ``I``,
times a beam of at most 1)::

    |dV| <= delta (2 pi |b|max / lambda_min + beam slope) S

and, relative to the largest visibility, :func:`era_visibility_floor`.  On the
``t60`` benchmark (87.6 m at 165 MHz, 48 wavelengths, Airy 14 m beam, autos
compared so ``S / max|V| = 1``) one lattice step gives 8.6e-12 for the fringe
term alone (the beam term adds 0.3e-12); the measured jumps were 2.4e-12 to 2.7e-12 of ``max|V|``
(``output/queue-20261211/notes/work-t60-regression.md``).

When it applies
===============

Only when the two sides evaluate the Earth rotation angle separately on
inputs or arithmetic that can round differently: the same instants on two
machines whose ERFA builds round differently (arm64 against x86-64), instants
that are not bit-identical, or a code that computes its own rotation.  Two
codes that call the same ERFA build on bit-identical instants get bit-identical
angles, and the floor does not enter (the t60 rerun, job 2453, measured 2.6e-15
against pyuvsim on compute04 once the instants were made identical).  Within
one ``(platform, python)`` cell ``era00`` is pure IEEE arithmetic in one binary,
so a different CPU of the same cell does not move it either.
"""

from __future__ import annotations

import math

import numpy as np

#: ERFA's constants, as ``era00.c`` and ``erfam.h`` spell them.
DJ00 = 2451545.0
D2PI = 6.283185307179586476925287
ERA_CONSTANT_TURNS = 0.7790572732640
ERA_RATE_TURNS_PER_DAY = 0.00273781191135448

#: Speed of light, m/s.
C_LIGHT = 299792458.0

#: One second, in days: the most UT1 and UTC can differ by.
_UT1_MINUS_UTC_BOUND_DAYS = 1.0 / 86400.0


def _era00_steps(jd1, jd2):
    """ERFA's intermediate doubles, unfused: ``t``, ``f``, ``c t``, ``f + K``, ``x``, ``D2PI x``."""
    jd1 = np.asarray(jd1, dtype=np.float64)
    jd2 = np.asarray(jd2, dtype=np.float64)
    d1 = np.minimum(jd1, jd2)
    d2 = np.maximum(jd1, jd2)
    t = d1 + (d2 - DJ00)
    f = np.fmod(d1, 1.0) + np.fmod(d2, 1.0)
    product = ERA_RATE_TURNS_PER_DAY * t
    head = f + ERA_CONSTANT_TURNS
    turns = head + product
    return t, f, product, head, turns, D2PI * turns


def era00_unreduced_rad(jd1, jd2) -> np.ndarray:
    """``D2PI * x`` as an unfused build computes it, before ``eraAnp`` reduces it."""
    return _era00_steps(jd1, jd2)[-1]


def era00_unfused_rad(jd1, jd2) -> np.ndarray:
    """``era00`` with every operation rounded separately (the linux-64 arithmetic)."""
    angle = np.fmod(era00_unreduced_rad(jd1, jd2), D2PI)
    return np.where(angle < 0.0, angle + D2PI, angle)


def era00_lattice_rad(jd1, jd2) -> np.ndarray:
    """The spacing ``L`` of the values ``era00`` can return at this UT1 date (module docstring)."""
    return np.spacing(np.abs(era00_unreduced_rad(jd1, jd2)))


def era00_rounding_bound_rad(jd1, jd2) -> np.ndarray:
    """``E``: the most one ``era00`` evaluation can differ from the same formula evaluated exactly."""
    t, f, product, head, turns, unreduced = _era00_steps(jd1, jd2)
    half_units_turns = (
        ERA_RATE_TURNS_PER_DAY * np.spacing(np.abs(t))
        + np.spacing(np.abs(f))
        + np.spacing(np.abs(product))
        + np.spacing(np.abs(head))
        + np.spacing(np.abs(turns))
    ) / 2.0
    return (
        D2PI * half_units_turns
        + np.spacing(np.abs(unreduced)) / 2.0
        + np.spacing(D2PI) / 2.0
    )


def era00_disagreement_bound_rad(jd1, jd2, instant_difference_days=0.0) -> np.ndarray:
    """The most two ``era00`` evaluations at (nearly) this UT1 date can differ by.

    ``2 E`` plus the true rotation over ``instant_difference_days`` (zero for the
    same instants on two builds), rounded down to whole lattice steps.  The
    step is taken in the lower binade when the two angles could straddle a
    power of two, so the rounding down never overshoots.
    """
    bound = 2.0 * era00_rounding_bound_rad(jd1, jd2) + (
        D2PI
        * (1.0 + ERA_RATE_TURNS_PER_DAY)
        * np.abs(np.asarray(instant_difference_days, dtype=np.float64))
    )
    unreduced = np.abs(era00_unreduced_rad(jd1, jd2))
    step = np.minimum(np.spacing(unreduced), np.spacing(unreduced - bound))
    return np.floor(bound / step) * step


def era00_disagreement_bound_for_utc_rad(utc_jd1, utc_jd2) -> float:
    """The disagreement bound over UTC instants, wherever UT1 lies within one second.

    ``era00`` reads UT1, which differs from UTC by less than a second; the bound
    is taken as the largest over each instant and its UT1 one second either side,
    which covers a lattice boundary that falls between UTC and UT1.
    """
    jd1 = np.asarray(utc_jd1, dtype=np.float64)
    jd2 = np.asarray(utc_jd2, dtype=np.float64)
    return float(
        max(
            np.max(era00_disagreement_bound_rad(jd1, jd2 + shift))
            for shift in (
                -_UT1_MINUS_UTC_BOUND_DAYS,
                0.0,
                _UT1_MINUS_UTC_BOUND_DAYS,
            )
        )
    )


def era_visibility_floor(
    era_error_rad: float,
    bmax_m: float,
    fmax_hz: float,
    beam_slope_per_rad: float,
    s_over_vmax: float,
) -> float:
    """``|dV| / max|V|`` a rigid sky rotation of ``era_error_rad`` can cause, worst case.

    ``era_error_rad * (2 pi bmax / lambda_min + beam_slope_per_rad) * S / max|V|``
    (module docstring).  ``beam_slope_per_rad`` is the largest ``|dA/d theta|``
    of the power pattern normalized to 1 at its peak, over the sky the sources
    occupy: 0 for a unit beam, :func:`airy_power_slope_per_rad` for an Airy
    disc.  ``s_over_vmax`` is the summed source amplitude over the largest
    visibility (1 when autocorrelations of a unit-response sky are compared).
    """
    wavelength = C_LIGHT / fmax_hz
    return (
        era_error_rad
        * (2.0 * math.pi * bmax_m / wavelength + beam_slope_per_rad)
        * s_over_vmax
    )


#: ``max |d/dx (2 J1(x) / x)**2|`` over all ``x``, 0.4604433 at ``x = 1.48779``,
#: rounded up (``tests/unit/test_era_floor.py`` checks it with
#: ``scipy.special.j1``).
AIRY_POWER_MAX_SLOPE_PER_X = 0.46045


def airy_power_slope_per_rad(diameter_m: float, fmax_hz: float) -> float:
    """The largest slope of an Airy power pattern, per radian of zenith angle.

    ``A(theta) = (2 J1(x) / x)**2`` with ``x = pi D sin(theta) / lambda``, so
    ``|dA/d theta| <= (pi D / lambda) max|dA/dx|``; the largest is at the
    highest frequency.
    """
    wavelength = C_LIGHT / fmax_hz
    return math.pi * diameter_m / wavelength * AIRY_POWER_MAX_SLOPE_PER_X
