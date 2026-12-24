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
import warnings
from decimal import Decimal, localcontext
from fractions import Fraction

import numpy as np
import pytest

from radiosim.core.beam.analytic import _edge_voltage_ratio
from radiosim.core.beam.aperture import real_unit_rms_zernike
from radiosim.core.polarization import jones_matrix_power
from radiosim.core.precision import (
    _wide_power,
    exact_fraction,
    numpy_power_keeps_width,
    prefactor_dtype,
    real_power,
    round_fraction,
)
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


# ---------------------------------------------------------------------------
# Real powers: NumPy's macOS ``power`` rounds long double operands to float64
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_real_power_is_the_operator_up_to_float64(dtype):
    rng = np.random.default_rng(3)
    base = rng.uniform(0.01, 50, 500).astype(dtype)
    exponent = rng.uniform(-6, 6, 500).astype(dtype)
    for got, want in (
        (real_power(base, exponent), base**exponent),
        (real_power(10.0, exponent), 10.0**exponent),
        (real_power(base, 3), base**3),
        (real_power(base[0], 2), base[0] ** 2),
    ):
        assert got.dtype == want.dtype
        assert np.array_equal(got, want)


@needs_wide
def test_real_power_is_the_operator_where_numpy_keeps_the_width():
    rng = np.random.default_rng(4)
    base = rng.uniform(0.01, 50, 500).astype(LD) * (1 + LD(2) ** -60)
    exponent = rng.uniform(-6, 6, 500).astype(LD)
    same = np.array_equal(real_power(base, exponent), base**exponent)
    assert same == numpy_power_keeps_width()


def _power_cases() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(5)
    base = np.concatenate(
        [
            rng.uniform(0.5, 2.1, 300),
            10.0 ** rng.uniform(-30, 30, 300),
            1 + rng.uniform(-1, 1, 100) * 2.0**-30,
            np.full(100, 10.0),
        ]
    ).astype(LD)
    base[:-100] *= 1 + LD(2) ** -60 * rng.integers(-7, 8, base.size - 100)
    exponent = rng.uniform(-9, 9, base.size).astype(LD)
    exponent += LD(2) ** -61 * rng.integers(-7, 8, base.size)
    exponent[::7] = np.rint(exponent[::7])
    # Next to sqrt(2), where the evaluation changes its reduction: 2.7 U in an
    # earlier form of it.
    base[1] = LD(1630477228166597773) / LD(2) ** 60
    exponent[1] = LD(6381846605411834511) / LD(2) ** 57
    return base, exponent


@needs_wide
@pytest.mark.parametrize("power", [real_power, _wide_power])
def test_wide_powers_agree_with_a_60_digit_evaluation(power):
    """RadioSim's own evaluation on every platform, and the one it selects.

    Under a power rounded to float64 the same cases are up to 2000 U off. The
    largest errors measured are 1.03 U for RadioSim's evaluation and about 1.3 U
    for glibc's ``powl``.
    """
    base, exponent = _power_cases()
    got = power(base, exponent)
    assert got.dtype == np.dtype(LD)
    for b, e, value in zip(base, exponent, got, strict=True):
        assert _relative(value, _power(exact_fraction(b), exact_fraction(e))) <= 2 * U
        # A single exponent may take another path, with the same bound.
        single = power(np.asarray(b), np.asarray(e))
        assert _relative(single, _power(exact_fraction(b), exact_fraction(e))) <= 2 * U


@needs_wide
def test_wide_power_error_far_from_one():
    """Past ``|y ln x| = 20`` the error grows about in proportion to it."""
    base = np.array([1.5, 0.3, 7.0, 1e300, 1e-300], dtype=LD)
    exponent = np.array([5000.25, 8000.5, -4000.125, 15.75, 15.75], dtype=LD)
    for b, e, value in zip(base, exponent, _wide_power(base, exponent), strict=True):
        exponent_size = abs(float(e) * float(np.log(b)))
        bound = (2 + Fraction(exponent_size) / 500) * U
        assert _relative(value, _power(exact_fraction(b), exact_fraction(e))) <= bound


@needs_wide
@pytest.mark.filterwarnings("ignore:.*encountered in:RuntimeWarning")
def test_wide_power_special_values():
    x = LD(1) / LD(3)
    assert _wide_power(np.asarray(x), np.asarray(LD(1))) == x
    assert _wide_power(np.asarray(x), np.asarray(LD(2))) == x * x
    assert _wide_power(np.asarray(-x), np.asarray(LD(3))) == -_wide_power(
        np.asarray(x), np.asarray(LD(3))
    )
    assert _wide_power(np.asarray(-x), np.asarray(LD(2))) == x * x
    inf, nan = np.inf, np.nan
    base = np.array([0, 0, 0, inf, inf, -inf, nan, 1, nan, 2, 0.5, 1, -8], dtype=LD)
    exponent = np.array([2, -1, 0, 2, -2, 3, 1, nan, 0, inf, inf, 1e9, 0.5], dtype=LD)
    want = np.array([0, inf, 1, inf, 0, -inf, nan, 1, 1, inf, 0, 1, nan], dtype=LD)
    np.testing.assert_array_equal(_wide_power(base, exponent), want)
    near = 1 + LD(2) ** -60  # exactly 1 in float64
    tiny = np.ldexp(LD(1), -5000)  # 0 in float64
    got = _wide_power(
        np.array([near, near, -near, 0, inf, -1, -1], dtype=LD),
        np.array([inf, -inf, inf, tiny, tiny, inf, nan], dtype=LD),
    )
    np.testing.assert_array_equal(got, np.array([inf, 0, inf, 0, inf, 1, nan]))
    # Past the range, and a negative base whose exponent is fractional only at
    # the operands' own width.
    big = np.array([2, 2, 1 + np.finfo(LD).eps], dtype=LD)
    assert _wide_power(big, np.array([20000, -20000, 1e40], LD)).tolist() == [
        inf,
        0,
        inf,
    ]
    assert np.isnan(_wide_power(np.asarray(LD(-2)), np.asarray(3 + LD(2) ** -60)))


@needs_wide
def test_log_polynomial_powers_are_formed_at_long_double():
    ref, coefficients = 97e6, (LD(-0.8) + LD(2) ** -62, LD(-0.1), LD(0.05))
    for nu in (101e6, 150e6, 199e6, 970e6):
        with localcontext() as ctx:
            ctx.prec = 60
            log_ratio = (_dec(Fraction(nu) / Fraction(ref))).log10()
            total = sum(
                _dec(exact_fraction(c)) * log_ratio ** (k + 1)
                for k, c in enumerate(coefficients)
            )
            want = _frac((total * Decimal(10).ln()).exp())
        got = compute_spectral_scale(
            np.array([coefficients[0]], dtype=LD),
            np.array([coefficients], dtype=LD),
            nu,
            np.array([ref]),
        )
        assert got.dtype == np.dtype(LD)
        assert _relative(got[0], want) <= 8 * U


@needs_wide
def test_beam_and_jones_powers_are_formed_at_long_double():
    """Integer powers, scalar squares and the edge taper of ``extended`` beams."""
    rho = np.array([1, 2, 5], dtype=LD) / LD(7)
    got = real_unit_rms_zernike(6, 6, rho, np.zeros(3, dtype=LD))
    for r, value in zip(rho, got, strict=True):
        with localcontext() as ctx:
            ctx.prec = 60
            want = _frac(Decimal(14).sqrt() * _dec(exact_fraction(r) ** 6))
        assert _relative(value, want) <= 4 * U

    ratio = _edge_voltage_ratio(12.3, np.dtype(LD))
    with localcontext() as ctx:
        ctx.prec = 60
        want = _frac((-_dec(Fraction(12.3)) / 20 * Decimal(10).ln()).exp())
    assert _relative(ratio, want) <= 4 * U

    third = LD(1) / LD(3)
    jones = np.array([[third, 0], [0, third]], dtype=np.result_type(LD, np.complex64))
    for power in jones_matrix_power(jones):
        assert _relative(power, exact_fraction(third) ** 2) <= 2 * U


def _with_warnings(power, base, exponent):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        value = power(base, exponent)
    kinds = {str(w.message).split(" encountered")[0] for w in caught}
    assert all(w.category is RuntimeWarning for w in caught)
    return value, kinds


def _ieee_power(b: float, e: float) -> tuple[object, set[str]]:
    """IEEE 754 ``pow`` of simple operands, and the exception it raises.

    A finite power is an exact fraction; one with no exact value is ``None``.
    """
    inf, nan, none = float("inf"), float("nan"), set[str]()
    odd = e in (1, -1, 3, -3)
    negative = np.signbit(b) and odd
    if e == 0 or b == 1:
        return 1.0, none
    if np.isnan(b) or np.isnan(e):
        return nan, none
    if np.isinf(e):
        if abs(b) == 1:
            return 1.0, none
        grows = (abs(b) > 1) == (e > 0)
        return (inf if grows else 0.0), none
    if b == 0:
        size, raised = (inf, {"divide by zero"}) if e < 0 else (0.0, none)
        return (-size if negative else size), raised
    if np.isinf(b):
        size = inf if e > 0 else 0.0
        return (-size if negative else size), none
    if e != int(e):
        return (nan, {"invalid value"}) if b < 0 else (None, none)
    return Fraction(b) ** int(e), none


@needs_wide
@pytest.mark.parametrize("power", [real_power, _wide_power])
def test_wide_powers_of_special_values_are_the_ieee_ones(power):
    """Value, sign of zero and warning, one at a time and as one array.

    The reference is IEEE 754's table, not ``np.power``, which narrows on the
    platforms this evaluation is for.
    """
    bases = [0.0, -0.0, 1.0, -1.0, 2.0, -2.0, 0.5, -0.5, np.inf, -np.inf, np.nan]
    exponents = [0.0, -0.0, 1.0, -1.0, 2.0, -2.0, 3.0, -3.0, 0.5, -0.5, 2.5, -2.5]
    exponents += [np.inf, -np.inf, np.nan]
    pairs = [(b, e) for b in bases for e in exponents]
    columns = np.array(pairs, dtype=LD)
    in_one_call, all_kinds = _with_warnings(power, columns[:, 0], columns[:, 1])
    assert all_kinds == {"divide by zero", "invalid value"}
    for (b, e), from_array in zip(pairs, in_one_call, strict=True):
        want, want_kinds = _ieee_power(b, e)
        scalar, kinds = _with_warnings(power, np.asarray(b, LD), np.asarray(e, LD))
        # One exponent for a whole array of bases, as RadioSim's own calls have.
        column, _ = _with_warnings(power, np.array([b, b], LD), np.asarray(e, LD))
        for got in (scalar, from_array, *column):
            assert got.dtype == np.dtype(LD)
            if want is None:
                exact = _power(Fraction(b), Fraction(e))
                assert _relative(got, exact) <= 2 * U, (b, e)
            elif isinstance(want, Fraction):
                assert exact_fraction(got) == want, (b, e)
            else:
                np.testing.assert_array_equal(got, want, err_msg=f"{b} ** {e}")
                assert np.isnan(want) or np.signbit(got) == np.signbit(want), (b, e)
        # IEEE 754 leaves the exception of 0 ** -inf to the implementation.
        if not (b == 0 and e == -np.inf):
            assert kinds == want_kinds, (b, e)


@needs_wide
@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6, 7, 8, 13, 31, 32, 63, 64])
def test_whole_exponents_are_rounded_once(n):
    rng = np.random.default_rng(n)
    base = rng.uniform(0.3, 3, 300).astype(LD) * (1 + LD(2) ** -60)
    base[::3] *= -1
    for exponent in (n, -n):
        got = _wide_power(base, np.asarray(LD(exponent)))
        for b, value in zip(base, got, strict=True):
            error = _relative(value, exact_fraction(b) ** exponent)
            assert error <= U * Fraction(1001, 1000)
    scalar = _wide_power(np.asarray(base[1]), np.asarray(LD(n)))
    assert scalar == _wide_power(base, np.asarray(LD(n)))[1]
    assert type(scalar) is LD


@needs_wide
def test_a_half_power_is_the_square_root_and_keeps_the_ieee_signs():
    base = np.array([2, 0.3, 1e300, 0], dtype=LD)
    half = np.asarray(LD(0.5))
    np.testing.assert_array_equal(_wide_power(base, half), np.sqrt(base))
    got = _wide_power(np.array([-0.0, -np.inf, 4], dtype=LD), half)
    np.testing.assert_array_equal(got, [0, np.inf, 2])
    assert not np.any(np.signbit(got))


@needs_wide
def test_whole_exponents_of_extreme_operands_leave_the_squaring_path():
    """Where the carried rounding errors would over- or underflow."""
    base = np.array([1.5, -0.3, 0.7], dtype=LD) * np.ldexp(LD(1), [5400, -5400, 3])
    got = _wide_power(base, np.asarray(LD(3)))
    for b, value in zip(base, got, strict=True):
        assert _relative(value, exact_fraction(b) ** 3) <= 25 * U
    zero = _wide_power(np.array([0.0, 0.5], dtype=LD), np.asarray(LD(5)))
    np.testing.assert_array_equal(zero, [0, 0.03125])


@needs_wide
def test_wide_power_warns_once_per_kind_in_an_array():
    base = np.array([-2, 0, 3, 1], dtype=LD)
    exponent = np.array([0.5, -1, 2, np.nan], dtype=LD)
    got, kinds = _with_warnings(_wide_power, base, exponent)
    np.testing.assert_array_equal(got, [np.nan, np.inf, 9, 1])
    assert kinds == {"invalid value", "divide by zero"}
    got, kinds = _with_warnings(
        _wide_power, np.array([2, 3], LD), np.array([20000, 2], LD)
    )
    np.testing.assert_array_equal(got, [np.inf, 9])
    assert kinds == {"overflow"}
