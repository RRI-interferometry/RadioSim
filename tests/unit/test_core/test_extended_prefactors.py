"""Prefactors formed at the working precision (the ``extended`` preset).

Brightness factors, Planck prefactors, frequency ratios of power laws and the
frequency logarithms of ``loglog`` resampling are formed at the width of the
values they scale when those are wider than ``float64``, and in ``float64``
otherwise. The first group of tests runs everywhere: the exact rounding helper
and the ``float64`` path, which must stay what it was. The second group needs a
``long double`` wider than ``float64`` (x86-64; on arm64 macOS it is float64
and those tests are skipped) and compares against an independent evaluation in
Python ``decimal`` at 60 digits from the exact SI constants.
"""

from __future__ import annotations

import random
from decimal import Decimal, localcontext
from fractions import Fraction

import numpy as np
import pytest

from radiosim.core.precision import exact_fraction, prefactor_dtype, round_fraction
from radiosim.core.sky.containers.constants import (
    brightness_temp_to_flux_density,
    flux_density_to_brightness_temp,
    rayleigh_jeans_factor,
    rayleigh_jeans_kelvin_per_jansky,
)
from radiosim.core.sky.containers.spectral import (
    compute_spectral_scale,
    evaluate_ordinary_polynomial_flux,
    piecewise_power_law_scale,
)
from radiosim.core.sky.operations.frequency_grid import resample_frequency_planes

LD = np.longdouble
WIDE = np.finfo(LD).nmant > np.finfo(np.float64).nmant
needs_wide = pytest.mark.skipif(
    not WIDE, reason="np.longdouble is float64 on this platform"
)
#: Unit roundoff of the platform's long double (2**-64 for the x87 format).
U = Fraction(1, 2 ** (np.finfo(LD).nmant + 1))

K_B = Fraction("1.380649e-23")
C = Fraction(299792458)
H = Fraction("6.62607015e-34")
JY = Fraction(1, 10**26)

FREQUENCIES = (50e6, 100e6, 150e6, 258.068164e6, 408e6, 1.4e9)


def _relative(got: object, want: Fraction) -> Fraction:
    return abs(exact_fraction(got) - want) / abs(want)


def _dec(value: Fraction) -> Decimal:
    return Decimal(value.numerator) / Decimal(value.denominator)


def _frac(value: Decimal) -> Fraction:
    return Fraction(value)


# ---------------------------------------------------------------------------
# Everywhere: the rounding helper and the float64 path
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64, LD])
def test_round_fraction_is_correctly_rounded(dtype):
    rng = random.Random(20261223)
    info = np.finfo(dtype)
    for _ in range(2000):
        # A value in [1, 2) with far more bits than any format, scaled into
        # the normal range of every dtype (float16 included).
        value = Fraction(rng.getrandbits(150) + 2**150, 2**150)
        value *= Fraction(2) ** rng.randint(-8, 8)
        if rng.random() < 0.5:
            value = -value
        got = round_fraction(value, dtype)
        assert got.dtype == np.dtype(dtype)
        exact = exact_fraction(got)
        up = exact_fraction(np.nextafter(got, dtype(np.inf)))
        down = exact_fraction(np.nextafter(got, dtype(-np.inf)))
        error = abs(exact - value)
        # Nearest: no neighbour is closer; a tie goes to the even significand.
        assert error <= abs(up - value) and error <= abs(down - value)
        if error in (abs(up - value), abs(down - value)):
            _, exponent = np.frexp(got)
            significand = int(np.ldexp(abs(got), int(info.nmant) + 1 - int(exponent)))
            assert significand % 2 == 0


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64, LD])
def test_round_fraction_breaks_ties_to_even(dtype):
    one = round_fraction(Fraction(1), dtype)
    eps = Fraction(1, 2 ** (np.finfo(dtype).nmant))
    assert round_fraction(1 + eps / 2, dtype) == one
    assert exact_fraction(round_fraction(1 + 3 * eps / 2, dtype)) == 1 + 2 * eps
    assert exact_fraction(round_fraction(-(1 + 3 * eps / 2), dtype)) == -(1 + 2 * eps)


def test_round_fraction_matches_python_float_at_float64():
    rng = random.Random(7)
    for _ in range(5000):
        value = Fraction(rng.getrandbits(120) + 1, rng.getrandbits(100) + 1)
        value *= Fraction(10) ** rng.randint(-40, 40)
        assert float(round_fraction(value, np.float64)) == float(value)


def test_round_fraction_refuses_values_outside_the_normal_range():
    with pytest.raises(ValueError, match="normal range"):
        round_fraction(Fraction(1, 10**60), np.float32)
    with pytest.raises(ValueError, match="normal range"):
        round_fraction(Fraction(10**60), np.float32)
    with pytest.raises(TypeError):
        round_fraction(Fraction(1), np.int64)


def test_exact_fraction_reads_long_double_at_its_width():
    value = LD(1) + LD(2) ** -60 if WIDE else LD(1) + LD(2) ** -52
    want = 1 + (Fraction(1, 2**60) if WIDE else Fraction(1, 2**52))
    assert exact_fraction(value) == want
    assert exact_fraction(np.asarray(value)) == want
    with pytest.raises(ValueError):
        exact_fraction(np.nan)


def test_prefactor_dtype_widens_only_past_float64():
    assert prefactor_dtype(np.float16) == np.float64
    assert prefactor_dtype(np.float32) == np.float64
    assert prefactor_dtype(np.float64) == np.float64
    assert prefactor_dtype(LD) == np.dtype(LD)
    with pytest.raises(TypeError):
        prefactor_dtype(np.int32)


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_rayleigh_jeans_factors_stay_python_floats_at_float64(dtype):
    """``single``, ``mixed`` and ``double`` keep the float64 factor, as before.

    A Python float (not a NumPy scalar) keeps NumPy's weak promotion, so a
    ``float32`` map times the factor stays ``float32`` exactly as it was.
    """
    for nu in FREQUENCIES:
        k_per_jy = rayleigh_jeans_kelvin_per_jansky(nu, 1e-4, dtype=dtype)
        jy_per_k = rayleigh_jeans_factor(nu, 1e-4, dtype=dtype)
        assert type(k_per_jy) is float and type(jy_per_k) is float
        nu_exact = Fraction(nu)
        omega = Fraction(1e-4)
        assert k_per_jy == float(C**2 * JY / (2 * K_B * nu_exact**2 * omega))
        assert jy_per_k == float(2 * K_B * nu_exact**2 * omega / (C**2 * JY))
    array = rayleigh_jeans_factor(np.array(FREQUENCIES), 1.0, dtype=dtype)
    assert array.dtype == np.float64


# ---------------------------------------------------------------------------
# Wide long double only: agreement with an independent 60-digit evaluation
# ---------------------------------------------------------------------------


@needs_wide
@pytest.mark.parametrize("nu", FREQUENCIES)
def test_rayleigh_jeans_factors_are_correctly_rounded_at_long_double(nu):
    omega = Fraction(1e-4)
    nu_exact = Fraction(nu)
    k_per_jy = rayleigh_jeans_kelvin_per_jansky(nu, 1e-4, dtype=LD)
    jy_per_k = rayleigh_jeans_factor(nu, 1e-4, dtype=LD)
    assert k_per_jy.dtype == jy_per_k.dtype == np.dtype(LD)
    assert _relative(k_per_jy, C**2 * JY / (2 * K_B * nu_exact**2 * omega)) <= U
    assert _relative(jy_per_k, 2 * K_B * nu_exact**2 * omega / (C**2 * JY)) <= U


def _planck_flux_jy(temperature: Fraction, nu: Fraction, omega: Fraction) -> Fraction:
    with localcontext() as ctx:
        ctx.prec = 60
        x = _dec(H * nu / (K_B * temperature))
        amplitude = _dec(2 * H * nu**3 * omega / (C**2 * JY))
        return _frac(amplitude / (x.exp() - 1))


def _planck_temperature(flux: Fraction, nu: Fraction, omega: Fraction) -> Fraction:
    with localcontext() as ctx:
        ctx.prec = 60
        ratio = _dec(2 * H * nu**3 * omega / (C**2 * JY * flux))
        return _frac(_dec(H * nu / K_B) / (ratio + 1).ln())


@needs_wide
@pytest.mark.parametrize(
    ("nu", "temperature"),
    [(50e6, 3000.0), (150e6, 300.0), (408e6, 20.0), (1.4e9, 2.725), (143e9, 2.725)],
)
def test_planck_conversions_agree_with_a_60_digit_evaluation(nu, temperature):
    """Both directions, within a few long-double roundings of the exact law.

    Under float64 prefactors the same conversions were 1.5e-16 (150 MHz, 300 K)
    and 3.0e-16 (143 GHz, 2.725 K) from the exact law.
    """
    omega = 1e-4
    t_values = np.array([temperature, 1.5 * temperature], dtype=LD)
    t_values[1] += t_values[1] * LD(2) ** -60  # a value float64 cannot hold
    flux = brightness_temp_to_flux_density(
        t_values, nu, omega, method="planck", dtype=LD
    )
    assert flux.dtype == np.dtype(LD)
    x = float(H * Fraction(nu) / (K_B * Fraction(temperature)))
    # expm1 propagates the argument's relative error times x e^x / (e^x - 1).
    bound = 8 * U * (1 + Fraction(x))
    for t, s in zip(t_values, flux, strict=True):
        want = _planck_flux_jy(exact_fraction(t), Fraction(nu), Fraction(omega))
        assert _relative(s, want) <= bound

    back = flux_density_to_brightness_temp(flux, nu, omega, method="planck", dtype=LD)
    assert back.dtype == np.dtype(LD)
    for s, t in zip(flux, back, strict=True):
        want = _planck_temperature(exact_fraction(s), Fraction(nu), Fraction(omega))
        assert _relative(t, want) <= 8 * U


@needs_wide
def test_rayleigh_jeans_conversion_of_a_long_double_map_uses_the_wide_factor():
    nu = 258.068164e6  # float64 factor 1.1e-16 from exact here
    t = np.array([LD(1) + LD(2) ** -60], dtype=LD)
    flux = brightness_temp_to_flux_density(t, nu, 1.0, dtype=LD)
    want = exact_fraction(t[0]) * 2 * K_B * Fraction(nu) ** 2 / (C**2 * JY)
    assert _relative(flux[0], want) <= 2 * U
    back = flux_density_to_brightness_temp(flux, nu, 1.0, dtype=LD)
    want_back = exact_fraction(flux[0]) * C**2 * JY / (2 * K_B * Fraction(nu) ** 2)
    assert _relative(back[0], want_back) <= 2 * U


def _power(ratio: Fraction, index: Fraction) -> Fraction:
    with localcontext() as ctx:
        ctx.prec = 60
        return _frac((_dec(index) * _dec(ratio).ln()).exp())


@needs_wide
def test_power_law_and_piecewise_ratios_are_formed_at_long_double():
    """Index -0.8 from 97 MHz: 8.5e-17 worst with a float64 ratio."""
    index = LD(-0.8) + LD(2) ** -62
    ref = 97e6
    for nu in np.linspace(101e6, 199e6, 41):
        want = _power(Fraction(float(nu)) / Fraction(ref), exact_fraction(index))
        scale = compute_spectral_scale(
            np.array([index], dtype=LD), None, float(nu), np.array([ref])
        )
        assert scale.dtype == np.dtype(LD)
        assert _relative(scale[0], want) <= 4 * U
        piecewise = piecewise_power_law_scale(
            np.array([[300e6]]),
            np.array([[index, LD(-2.0)]], dtype=LD),
            float(nu),
            np.array([ref]),
        )
        assert piecewise.dtype == np.dtype(LD)
        assert _relative(piecewise[0], want) <= 4 * U


@needs_wide
def test_ordinary_polynomial_offset_is_formed_at_long_double():
    stokes_i = np.array([LD(1)], dtype=LD)
    coefficient = LD(1) / LD(3)
    ref = 97e6
    for nu in (101e6, 150e6, 199e6):
        offset = Fraction(nu) / Fraction(ref) - 1
        want = 1 + exact_fraction(coefficient) * offset
        got = evaluate_ordinary_polynomial_flux(
            stokes_i, np.array([[coefficient]], dtype=LD), nu, np.array([ref])
        )
        assert got.dtype == np.dtype(LD)
        assert _relative(got[0], want) <= 4 * U


def _loglog_exact(v1, v2, f1, f2, target) -> Fraction:
    with localcontext() as ctx:
        ctx.prec = 60
        gradient = (_dec(v2) / _dec(v1)).ln() / (_dec(f2) / _dec(f1)).ln()
        return _frac(_dec(v1) * (gradient * (_dec(target) / _dec(f1)).ln()).exp())


@needs_wide
@pytest.mark.parametrize(
    ("f1", "f2"), [(100e6, 200e6), (100e6, 110e6), (100e6, 101e6), (100e6, 100.1e6)]
)
def test_loglog_resampling_agrees_with_a_60_digit_evaluation(f1, f2):
    """Index -0.8 samples; the float64 logarithms gave 9.6e-17 to 4.0e-16."""
    v1 = LD(1) + LD(2) ** -60
    v2 = LD(float(Fraction(f2) / Fraction(f1)) ** -0.8)
    values = np.array([[v1], [v2]], dtype=LD)
    targets = np.linspace(f1, f2, 7)[1:-1]
    out = resample_frequency_planes(values, np.array([f1, f2]), targets, rule="loglog")
    assert out.dtype == np.dtype(LD)
    for target, got in zip(targets, out[:, 0], strict=True):
        want = _loglog_exact(
            exact_fraction(v1),
            exact_fraction(v2),
            Fraction(f1),
            Fraction(f2),
            Fraction(float(target)),
        )
        # Each log10 of a frequency (about 8.2) carries a rounding of about 8 U
        # in absolute terms; the gradient's error is multiplied by
        # log10(target / f1), never larger than log10(f2 / f1), so the result
        # stays within a few tens of U whatever the spacing (float64
        # logarithms: about 1800 U to 7000 U).
        assert _relative(got, want) <= 64 * U
