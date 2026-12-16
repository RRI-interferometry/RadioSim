r"""High-order harmonics against Wigner's explicit sum (queue row 64).

The Legendre and Wigner columns start from a seed proportional to
``sin(theta)**m``. At ``m`` near 1000 that seed leaves the float64 range: the
plain product was exactly zero, or raised ``OverflowError`` from ``m = 1031``,
and zeroed the whole column, including the degrees past the turning point where
the true value is of ordinary size. The seed is now carried as a mantissa and a
binary exponent and the recursion rescales as it grows.

The reference is Wigner's finite sum for ``d^l_{ab}``, every term kept, in
``mpmath`` at 1600 digits. It shares nothing with the code under test: no
recurrence in ``l``, no logarithm, no scaling. The scalar column is its
``b = 0`` case, ``N_lm P_l^m(cos theta) = sqrt((2l+1)/4pi) d^l_{-m,0}(theta)``.
At these angles the terms of the sum cancel over more than 400 digits (400 digits
return 6.7e26 for a value of 0.012), and 800, 1200 and 1600 digits agree.

Two properties are needed together and each has a case that fails without it:

* a seed below the float64 range must not be zero (every spin case, and the
  scalar ones at ``theta = 0.4``);
* at ``theta = 0.4`` the column grows by more than ``2**1024`` from its seed, so
  a recursion that never rescales its mantissa overflows.
"""

from __future__ import annotations

import functools
import math

import mpmath as mp
import numpy as np
import pytest

_DIGITS = 1600
#: Orders around the ones where the plain seed was zero (1000, 1023, 1024) and
#: where it raised ``OverflowError`` (1031, 1100).
ORDERS = (1000, 1023, 1024, 1031, 1100)
#: The largest two lie past the turning point ``l = m / sin(theta)`` of every
#: case (2825 for ``m = 1100`` at ``theta = 0.4``), where the values are not small.
DEGREES = (1800, 2100, 2700, 2850, 3000)
THETAS = (0.4, 0.7)
#: Largest error measured over these cases and ``theta = 1.2``, in units of the
#: column's largest value: 1.6e-13. Relative to a single value it reaches
#: 3.7e-12 where that value sits near a zero of the oscillation (``d^2100_{2,1100}``
#: at 0.7), which is why the limit is stated against the column.
COLUMN_LIMIT = 1e-12


@functools.cache
def _wigner_sum(degree: int, a: int, b: int, theta: float) -> mp.mpf:
    r"""``d^l_{ab}(theta)`` from Wigner's explicit finite sum."""
    with mp.workdps(_DIGITS):
        cos_half = mp.cos(mp.mpf(theta) / 2)
        sin_half = mp.sin(mp.mpf(theta) / 2)
        factorial = math.factorial
        first, last = max(0, b - a), min(degree + b, degree - a)
        term = (
            mp.mpf((-1) ** first)
            * cos_half ** (2 * degree + b - a - 2 * first)
            * sin_half ** (a - b + 2 * first)
            / mp.mpf(
                factorial(degree + b - first)
                * factorial(degree - a - first)
                * factorial(first)
                * factorial(a - b + first)
            )
        )
        tangent = (sin_half / cos_half) ** 2
        total = mp.mpf(0)
        for k in range(first, last + 1):
            total += term
            # The ratio of consecutive terms of the sum, exact in integers.
            term *= -tangent * ((degree + b - k) * (degree - a - k))
            term /= (k + 1) * (a - b + k + 1)
        return total * mp.sqrt(
            mp.mpf(
                factorial(degree + a)
                * factorial(degree - a)
                * factorial(degree + b)
                * factorial(degree - b)
            )
        )


def _scalar_reference(degree: int, order: int, theta: float) -> mp.mpf:
    with mp.workdps(_DIGITS):
        return mp.sqrt(mp.mpf(2 * degree + 1) / (4 * mp.pi)) * _wigner_sum(
            degree, -order, 0, theta
        )


def _assert_column(column: np.ndarray, references: dict[int, mp.mpf]) -> None:
    scale = max(abs(value) for value in references.values())
    assert scale > mp.mpf("1e-3")  # the column is compared where it is not tiny
    for degree, reference in references.items():
        error = float(abs(mp.mpf(float(column[degree])) - reference) / scale)
        assert error < COLUMN_LIMIT, (degree, column[degree], mp.nstr(reference, 17))


def test_the_reference_sum_matches_low_order_closed_forms() -> None:
    """The oracle itself, against ``d^2_{20}``, ``d^1_{00}`` and ``d^2_{22}``."""
    for theta in THETAS:
        angle = mp.mpf(theta)
        for actual, expected in (
            (_wigner_sum(1, 0, 0, theta), mp.cos(angle)),
            (_wigner_sum(2, 2, 0, theta), mp.sqrt(6) / 4 * mp.sin(angle) ** 2),
            (_wigner_sum(2, 2, 2, theta), ((1 + mp.cos(angle)) / 2) ** 2),
        ):
            assert abs(actual - expected) < mp.mpf("1e-14")


@pytest.mark.parametrize("theta", THETAS)
@pytest.mark.parametrize("order", ORDERS)
def test_a_scalar_column_survives_a_seed_below_the_float_range(
    order: int, theta: float
) -> None:
    """``N_lm P_l^m`` past the turning point, from an underflowing seed."""
    from radiosim.core.mmode import harmonics

    column = harmonics._normalized_legendre_column(  # pyright: ignore[reportPrivateUsage]
        order, max(DEGREES), np.array([math.cos(theta)]), np.array([math.sin(theta)])
    )[:, 0]
    _assert_column(
        column, {degree: _scalar_reference(degree, order, theta) for degree in DEGREES}
    )


@pytest.mark.parametrize("theta", THETAS)
@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("spin", [-2, 2])
def test_a_spin_column_survives_a_seed_below_the_float_range(
    order: int, theta: float, spin: int
) -> None:
    """``d^l_{spin,m}``: zero at 1000 to 1024 and ``OverflowError`` from 1031."""
    from radiosim.core.mmode.harmonics import wigner_small_d_column

    column = wigner_small_d_column(spin, order, max(DEGREES), np.array([theta]))[:, 0]
    _assert_column(
        column, {degree: _wigner_sum(degree, spin, order, theta) for degree in DEGREES}
    )


@pytest.mark.parametrize("order", [*ORDERS, 4088])
def test_the_spin_seed_itself_is_the_single_term_of_the_sum(order: int) -> None:
    """``d^m_{2,m}``, about 1e-190 at 0.7; the largest legal ``m`` near the equator."""
    from radiosim.core.mmode.harmonics import wigner_small_d_column

    theta = 1.5 if order == 4088 else 0.7
    seed = wigner_small_d_column(2, order, order, np.array([theta]))[order, 0]
    reference = _wigner_sum(order, 2, order, theta)
    assert reference != 0
    assert float(abs(mp.mpf(float(seed)) / reference - 1)) < COLUMN_LIMIT


@pytest.mark.parametrize("spin", [0, -2, 2])
def test_the_public_harmonics_carry_the_high_order_values(spin: int) -> None:
    """``scalar_ylm`` and ``spin_ylm`` at ``m = 1031``, both signs of ``m``."""
    from radiosim.core.mmode.harmonics import scalar_ylm, spin_ylm

    degree, theta, longitude = 2700, 0.4, 0.3
    for order in (1031, -1031):
        with mp.workdps(_DIGITS):
            magnitude = mp.sqrt(mp.mpf(2 * degree + 1) / (4 * mp.pi)) * _wigner_sum(
                degree, -order, -spin, theta
            )
            expected = complex(magnitude * mp.expj(order * mp.mpf(longitude)))
        assert abs(expected) > 1e-3
        actual = [spin_ylm(spin, degree, order, theta, longitude)]
        if spin == 0:
            actual.append(scalar_ylm(degree, order, theta, longitude))
        for value in actual:
            assert abs(value - expected) < COLUMN_LIMIT
