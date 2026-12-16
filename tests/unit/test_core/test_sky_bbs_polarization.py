"""BBS ``RotationMeasure`` polarization against DP3's definition.

DP3 (``base/PointSource.cc``, ``PointSource::stokes``) evaluates a source with
a rotation measure as::

    Q(nu) + i U(nu) = I(nu) * p * exp(2i (chi0 + RM * lambda**2)),  lambda = c / nu

with ``chi0`` the angle at ``lambda = 0`` in radians. Its makesourcedb
(``parmdb/SkymodelToSourceDB.cc``) fills ``p`` and ``chi0`` from the row:

* ``PolarizedFraction`` and ``PolarizationAngle`` give them directly;
* ``Q`` and ``U`` given at ``lambda_ref`` (``ReferenceWavelength``, default
  ``c / ReferenceFrequency``) give, in ``calcRMParam``,
  ``p = sqrt(Q**2 + U**2) / I(c / lambda_ref)`` with that ``I`` from the
  logarithmic polynomial, and ``chi0 = atan2(U, Q) / 2 - RM * lambda_ref**2``.

Every expected value below comes from those formulas, transcribed in this
module in plain Python, never from RadioSim's evaluator. Spectral indices are
always given explicitly, so nothing here depends on RadioSim's default index
for an empty ``SpectralIndex``.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import pytest

from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky.containers.spectral import evaluate_point_flux_at_freq
from radiosim.core.sky.loaders.bbs import load_bbs
from tests.support.great_circle import at_pixel_centre

C_LIGHT = 299792458.0  # casacore::C::c, as DP3 uses it
NU0_HZ = 150e6
FREQUENCIES_HZ = (100e6, 120e6, 150e6, 175e6, 200e6, 240e6)
LOG_TERMS = (-0.7, 0.1)
ORDINARY_TERMS = (3.0, -1.5)
EPS = float(np.finfo(np.float64).eps)
BASE_COLUMNS = (
    "Name, Type, Ra, Dec, I, ReferenceFrequency, SpectralIndex, LogarithmicSI"
)


# ---------------------------------------------------------------------------
# DP3's definition, transcribed
# ---------------------------------------------------------------------------


def dp3_stokes_i(stokes_i0, terms, nu, *, logarithmic, nu0=NU0_HZ):
    """``PointSource::stokes`` Stokes I (PointSource.cc:54-87)."""
    if not terms:
        return stokes_i0
    if logarithmic:
        base = math.log10(nu) - math.log10(nu0)
        exponent = 0.0
        for coefficient in reversed(terms):
            exponent = exponent * base + coefficient
        return stokes_i0 * math.pow(10.0, base * exponent)
    offset = nu / nu0 - 1.0
    value = 0.0
    for coefficient in reversed(terms):
        value = value * offset + coefficient
    return stokes_i0 + value * offset


def dp3_qu(stokes_i_at_nu, fraction, angle, rotation_measure, nu):
    """``PointSource::stokes`` rotation-measure branch (PointSource.cc:89-95)."""
    wavelength = C_LIGHT / nu
    chi = 2.0 * (angle + rotation_measure * wavelength * wavelength)
    return (
        stokes_i_at_nu * fraction * math.cos(chi),
        stokes_i_at_nu * fraction * math.sin(chi),
    )


def dp3_fraction_and_angle(stokes_i0, q, u, terms, rotation_measure, lambda_ref):
    """``calcRMParam`` (SkymodelToSourceDB.cc:710-744)."""
    factor = 1.0
    if terms:
        ratio = (C_LIGHT / lambda_ref) / NU0_HZ
        exponent = sum(c * math.log10(ratio) ** k for k, c in enumerate(terms))
        factor = ratio**exponent
    fraction = math.hypot(q, u) / (stokes_i0 * factor)
    angle = 0.5 * math.atan2(u, q) - lambda_ref * lambda_ref * rotation_measure
    return fraction, angle


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _load(
    tmp_path: Path,
    columns: str,
    *rows: str,
    name: str = "pol.skymodel",
    **conventions: str,
):
    path = tmp_path / name
    path.write_text(f"# ({columns}) = format\n" + "\n".join(rows) + "\n")
    return load_bbs(str(path), precision=PrecisionConfig.double(), **conventions)


def _loaded_qu(point, nu):
    rotation_measure = (
        point.polarization.rotation_measure if point.polarization is not None else None
    )
    _i, q, u, _v = evaluate_point_flux_at_freq(
        point.flux,
        point.stokes_q,
        point.stokes_u,
        point.stokes_v,
        point.spectral_index,
        point.spectral_coeffs,
        point.ref_freq,
        rotation_measure,
        None,
        None,
        None,
        None,
        None,
        nu,
        ordinary_polynomial_mask=point.ordinary_polynomial_mask,
    )
    return float(q[0]), float(u[0])


def _max_relative_error(point, expected_qu) -> float:
    """Largest ``|P_loaded - P_expected| / |P_expected|`` over the band."""
    worst = 0.0
    for nu in FREQUENCIES_HZ:
        q, u = _loaded_qu(point, nu)
        q_expected, u_expected = expected_qu(nu)
        worst = max(
            worst,
            math.hypot(q - q_expected, u - u_expected)
            / math.hypot(q_expected, u_expected),
        )
    return worst


def _rounding_bound(rotation_measure, lambda_ref=0.0) -> float:
    """Float64 rounding bound on ``|dP| / |P|``: a few ulp of the largest phase."""
    lambda_max = C_LIGHT / min(FREQUENCIES_HZ)
    lambda0 = C_LIGHT / NU0_HZ
    phase = 2.0 * abs(rotation_measure) * (lambda_max**2 + lambda0**2 + lambda_ref**2)
    return 4.0 * EPS * (8.0 + phase)


def _row(name, stokes_i, terms, logarithmic, *extra, ref_freq=""):
    terms_text = "[" + ",".join(repr(c) for c in terms) + "]"
    values = [
        name,
        "POINT",
        "01:00:00",
        "+10.00.00",
        repr(stokes_i),
        ref_freq,
        terms_text,
        "true" if logarithmic else "false",
    ]
    values.extend(extra)
    return ", ".join(values)


FRACTION_COLUMNS = (
    BASE_COLUMNS.replace("ReferenceFrequency", f"ReferenceFrequency='{NU0_HZ!r}'")
    + ", PolarizedFraction, PolarizationAngle, RotationMeasure"
)
QU_COLUMNS = (
    BASE_COLUMNS.replace("ReferenceFrequency", f"ReferenceFrequency='{NU0_HZ!r}'")
    + ", Q, U, RotationMeasure"
)
QU_WAVELENGTH_COLUMNS = QU_COLUMNS + ", ReferenceWavelength"

# (PolarizationAngle in rad, RM in rad/m^2). 2 * angle lies in each quadrant,
# and the last angle is beyond pi.
FRACTION_CASES = (
    (0.2, 2.5),
    (1.1, -4.0),
    (2.0, 1.3),
    (-0.6, -0.8),
    (3.5, 6.0),
    (0.9, 0.0),
)
# (Q, U, RM) with (Q, U) in each quadrant.
QU_CASES = (
    (1.0, -0.5, -3.0),
    (-0.8, 0.6, 2.2),
    (-0.4, -0.9, 5.5),
    (0.7, 0.3, -1.0),
)
# (Q, U, RM, ReferenceWavelength in m).
QU_WAVELENGTH_CASES = (
    (1.0, -0.5, -3.0, 2.5),
    (-0.8, 0.6, 2.2, 1.2),
    (0.3, 0.9, -6.0, 3.1),
    (-0.5, -0.2, 4.0, 1.99),
    # One of Q and U zero is still polarized.
    (0.0, 0.7, 2.0, 1.4),
    (-0.6, 0.0, -1.5, 2.2),
)


# ---------------------------------------------------------------------------
# 1. PolarizedFraction + PolarizationAngle + RotationMeasure
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("angle", "rotation_measure"), FRACTION_CASES)
@pytest.mark.parametrize("logarithmic", [True, False], ids=["log", "ordinary"])
def test_fraction_and_angle_follow_dp3(tmp_path, angle, rotation_measure, logarithmic):
    stokes_i0, fraction = 10.0, 0.35
    terms = LOG_TERMS if logarithmic else ORDINARY_TERMS
    point = _load(
        tmp_path,
        FRACTION_COLUMNS,
        _row(
            "pf",
            stokes_i0,
            terms,
            logarithmic,
            repr(fraction),
            repr(angle),
            repr(rotation_measure),
        ),
    ).point

    def expected(nu):
        stokes_i = dp3_stokes_i(stokes_i0, terms, nu, logarithmic=logarithmic)
        return dp3_qu(stokes_i, fraction, angle, rotation_measure, nu)

    assert _max_relative_error(point, expected) <= _rounding_bound(rotation_measure)


def test_fraction_and_angle_on_a_negative_ordinary_row_follow_dp3(tmp_path):
    stokes_i0, fraction, angle, rotation_measure = -2.0, 0.4, 0.7, -2.5
    point = _load(
        tmp_path,
        FRACTION_COLUMNS,
        _row("neg", stokes_i0, (0.5,), False, "0.4", "0.7", "-2.5"),
    ).point

    def expected(nu):
        stokes_i = dp3_stokes_i(stokes_i0, (0.5,), nu, logarithmic=False)
        return dp3_qu(stokes_i, fraction, angle, rotation_measure, nu)

    assert _max_relative_error(point, expected) <= _rounding_bound(rotation_measure)


def test_reference_wavelength_zero_is_accepted_with_an_angle(tmp_path):
    stokes_i0, fraction, angle, rotation_measure = 10.0, 0.5, 0.3, 2.0
    point = _load(
        tmp_path,
        FRACTION_COLUMNS + ", ReferenceWavelength",
        _row("rw0", stokes_i0, LOG_TERMS, True, "0.5", "0.3", "2.0", "0"),
    ).point

    def expected(nu):
        stokes_i = dp3_stokes_i(stokes_i0, LOG_TERMS, nu, logarithmic=True)
        return dp3_qu(stokes_i, fraction, angle, rotation_measure, nu)

    assert _max_relative_error(point, expected) <= _rounding_bound(rotation_measure)


# Controls: each wrong reading of the fraction/angle row fails by far more than
# the rounding bound, so the tests above can tell every term from its absence.
FRACTION_CONTROL_ANGLE, FRACTION_CONTROL_RM = 0.5235987755982988, 2.0


@pytest.fixture
def fraction_control_point(tmp_path):
    return _load(
        tmp_path,
        FRACTION_COLUMNS,
        _row(
            "control",
            10.0,
            LOG_TERMS,
            True,
            "0.5",
            repr(FRACTION_CONTROL_ANGLE),
            repr(FRACTION_CONTROL_RM),
        ),
    ).point


def _fraction_control(angle_of_nu):
    def expected(nu):
        stokes_i = dp3_stokes_i(10.0, LOG_TERMS, nu, logarithmic=True)
        chi = angle_of_nu(nu)
        return stokes_i * 0.5 * math.cos(2 * chi), stokes_i * 0.5 * math.sin(2 * chi)

    return expected


def test_control_dp3_reading_matches(fraction_control_point):
    rm = FRACTION_CONTROL_RM
    reading = _fraction_control(
        lambda nu: FRACTION_CONTROL_ANGLE + rm * (C_LIGHT / nu) ** 2
    )
    assert _max_relative_error(fraction_control_point, reading) <= _rounding_bound(rm)


def test_control_angle_read_in_degrees_fails(fraction_control_point):
    rm = FRACTION_CONTROL_RM
    degrees = _fraction_control(
        lambda nu: math.radians(FRACTION_CONTROL_ANGLE) + rm * (C_LIGHT / nu) ** 2
    )
    assert _max_relative_error(fraction_control_point, degrees) > 0.5


def test_control_angle_read_at_reference_frequency_fails(fraction_control_point):
    rm = FRACTION_CONTROL_RM
    lambda0 = C_LIGHT / NU0_HZ
    at_nu0 = _fraction_control(
        lambda nu: FRACTION_CONTROL_ANGLE + rm * ((C_LIGHT / nu) ** 2 - lambda0**2)
    )
    assert _max_relative_error(fraction_control_point, at_nu0) > 0.5


def test_control_rotation_measure_sign_flipped_fails(fraction_control_point):
    rm = FRACTION_CONTROL_RM
    flipped = _fraction_control(
        lambda nu: FRACTION_CONTROL_ANGLE - rm * (C_LIGHT / nu) ** 2
    )
    assert _max_relative_error(fraction_control_point, flipped) > 0.5


# ---------------------------------------------------------------------------
# 2. Q + U + RotationMeasure at the default reference (c / ReferenceFrequency)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("q", "u", "rotation_measure"), QU_CASES)
@pytest.mark.parametrize("logarithmic", [True, False], ids=["log", "ordinary"])
def test_qu_at_default_reference_follow_dp3(
    tmp_path, q, u, rotation_measure, logarithmic
):
    stokes_i0 = 6.0
    terms = LOG_TERMS if logarithmic else ORDINARY_TERMS
    point = _load(
        tmp_path,
        QU_COLUMNS,
        _row(
            "qu",
            stokes_i0,
            terms,
            logarithmic,
            repr(q),
            repr(u),
            repr(rotation_measure),
        ),
    ).point
    lambda_ref = C_LIGHT / NU0_HZ
    fraction, angle = dp3_fraction_and_angle(
        stokes_i0, q, u, terms, rotation_measure, lambda_ref
    )

    def expected(nu):
        stokes_i = dp3_stokes_i(stokes_i0, terms, nu, logarithmic=logarithmic)
        return dp3_qu(stokes_i, fraction, angle, rotation_measure, nu)

    assert _max_relative_error(point, expected) <= _rounding_bound(
        rotation_measure, lambda_ref
    )
    # Q and U at the default reference are stored exactly as written.
    assert point.stokes_q[0] == q and point.stokes_u[0] == u


# ---------------------------------------------------------------------------
# 3. Q + U + RotationMeasure + ReferenceWavelength
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("q", "u", "rotation_measure", "lambda_ref"), QU_WAVELENGTH_CASES
)
def test_qu_at_reference_wavelength_follow_dp3(
    tmp_path, q, u, rotation_measure, lambda_ref
):
    stokes_i0 = 6.0
    point = _load(
        tmp_path,
        QU_WAVELENGTH_COLUMNS,
        _row(
            "qurw",
            stokes_i0,
            LOG_TERMS,
            True,
            repr(q),
            repr(u),
            repr(rotation_measure),
            repr(lambda_ref),
        ),
    ).point
    fraction, angle = dp3_fraction_and_angle(
        stokes_i0, q, u, LOG_TERMS, rotation_measure, lambda_ref
    )

    def expected(nu):
        stokes_i = dp3_stokes_i(stokes_i0, LOG_TERMS, nu, logarithmic=True)
        return dp3_qu(stokes_i, fraction, angle, rotation_measure, nu)

    assert _max_relative_error(point, expected) <= _rounding_bound(
        rotation_measure, lambda_ref
    )


def test_qu_at_reference_wavelength_reproduce_the_given_qu_there(tmp_path):
    """At nu = c / lambda_ref a logarithmic row returns the file's Q and U."""
    q, u, rotation_measure, lambda_ref = 1.0, -0.5, -3.0, 2.5
    point = _load(
        tmp_path,
        QU_WAVELENGTH_COLUMNS,
        _row("at", 6.0, LOG_TERMS, True, "1.0", "-0.5", "-3.0", "2.5"),
    ).point
    loaded = _loaded_qu(point, C_LIGHT / lambda_ref)
    bound = _rounding_bound(rotation_measure, lambda_ref) * math.hypot(q, u)
    assert math.hypot(loaded[0] - q, loaded[1] - u) <= bound


@pytest.mark.parametrize("terms", ["[]", ""], ids=["empty-list", "empty-field"])
def test_qu_at_reference_wavelength_without_spectral_terms_are_reproduced(
    tmp_path, terms
):
    """D23 item 2: a logarithmic row with no SpectralIndex returns its own Q/U.

    The fraction and Stokes I use the same flat spectrum, so at
    ``nu = c / lambda_ref`` the stored row gives back the file's Q and U.
    """
    q, u, rotation_measure, lambda_ref = 0.3, 0.4, 5.0, 1.5
    row = (
        f"flat, POINT, 01:00:00, +10.00.00, 2.0, , {terms}, true, "
        f"{q!r}, {u!r}, {rotation_measure!r}, {lambda_ref!r}"
    )
    point = _load(tmp_path, QU_WAVELENGTH_COLUMNS, row).point
    loaded = _loaded_qu(point, C_LIGHT / lambda_ref)
    bound = _rounding_bound(rotation_measure, lambda_ref) * math.hypot(q, u)
    assert math.hypot(loaded[0] - q, loaded[1] - u) <= bound


def test_reference_wavelength_on_an_ordinary_row_follows_calc_rm_param(tmp_path):
    """DP3 takes I at the reference wavelength from the logarithmic formula even
    for a ``LogarithmicSI=false`` row (calcRMParam); RadioSim follows it."""
    q, u, rotation_measure, lambda_ref = 0.6, 0.8, 1.5, 2.4
    stokes_i0 = 4.0
    point = _load(
        tmp_path,
        QU_WAVELENGTH_COLUMNS,
        _row("ord", stokes_i0, ORDINARY_TERMS, False, "0.6", "0.8", "1.5", "2.4"),
    ).point
    fraction, angle = dp3_fraction_and_angle(
        stokes_i0, q, u, ORDINARY_TERMS, rotation_measure, lambda_ref
    )

    def expected(nu):
        stokes_i = dp3_stokes_i(stokes_i0, ORDINARY_TERMS, nu, logarithmic=False)
        return dp3_qu(stokes_i, fraction, angle, rotation_measure, nu)

    assert _max_relative_error(point, expected) <= _rounding_bound(
        rotation_measure, lambda_ref
    )


def test_reference_wavelength_zero_without_spectral_terms(tmp_path):
    """Q/U at lambda = 0: accepted by DP3 when there are no spectral terms."""
    q, u, rotation_measure = -0.5, -0.2, 4.0
    point = _load(
        tmp_path,
        QU_WAVELENGTH_COLUMNS,
        _row("zero", 3.0, (), False, "-0.5", "-0.2", "4.0", "0"),
    ).point
    fraction, angle = dp3_fraction_and_angle(3.0, q, u, (), rotation_measure, 0.0)

    def expected(nu):
        return dp3_qu(3.0, fraction, angle, rotation_measure, nu)

    assert _max_relative_error(point, expected) <= _rounding_bound(rotation_measure)


QU_CONTROL = (1.0, -0.5, -3.0, 2.5)  # W2-17 source S09


@pytest.fixture
def qu_control_point(tmp_path):
    q, u, rotation_measure, lambda_ref = QU_CONTROL
    return _load(
        tmp_path,
        QU_WAVELENGTH_COLUMNS,
        _row(
            "S09", 6.0, LOG_TERMS, True, repr(q), repr(u), repr(rotation_measure), "2.5"
        ),
    ).point


def _qu_control(lambda_for_angle, lambda_for_fraction):
    q, u, rotation_measure, _ = QU_CONTROL
    fraction, _ = dp3_fraction_and_angle(
        6.0, q, u, LOG_TERMS, rotation_measure, lambda_for_fraction
    )
    _, angle = dp3_fraction_and_angle(
        6.0, q, u, LOG_TERMS, rotation_measure, lambda_for_angle
    )

    def expected(nu):
        stokes_i = dp3_stokes_i(6.0, LOG_TERMS, nu, logarithmic=True)
        return dp3_qu(stokes_i, fraction, angle, rotation_measure, nu)

    return expected


def test_control_reference_wavelength_ignored_fails(qu_control_point):
    lambda0 = C_LIGHT / NU0_HZ
    assert _max_relative_error(qu_control_point, _qu_control(lambda0, lambda0)) > 0.5


def test_control_reference_wavelength_angle_only_fails(qu_control_point):
    """Moving only the angle, not the fraction, to lambda_ref is also wrong."""
    lambda0 = C_LIGHT / NU0_HZ
    error = _max_relative_error(qu_control_point, _qu_control(2.5, lambda0))
    assert error > 0.1


def test_control_reference_wavelength_full_reading_matches(qu_control_point):
    error = _max_relative_error(qu_control_point, _qu_control(2.5, 2.5))
    assert error <= _rounding_bound(QU_CONTROL[2], 2.5)


@pytest.mark.parametrize(
    ("q", "u", "rotation_measure", "lambda_ref"),
    [(-0.5, -0.2, 4.0, -1.5), (0.7, 0.3, -2.0, -2.5)],
)
def test_negative_reference_wavelength_without_spectral_terms(
    tmp_path, q, u, rotation_measure, lambda_ref
):
    """DP3 accepts it: only ``lambda_ref ** 2`` enters (calcRMParam)."""
    point = _load(
        tmp_path,
        QU_WAVELENGTH_COLUMNS,
        _row(
            "neg",
            3.0,
            (),
            False,
            repr(q),
            repr(u),
            repr(rotation_measure),
            repr(lambda_ref),
        ),
    ).point
    fraction, angle = dp3_fraction_and_angle(
        3.0, q, u, (), rotation_measure, lambda_ref
    )

    def expected(nu):
        return dp3_qu(3.0, fraction, angle, rotation_measure, nu)

    assert _max_relative_error(point, expected) <= _rounding_bound(
        rotation_measure, lambda_ref
    )


# ---------------------------------------------------------------------------
# 3a. The same fields given as format-line defaults
# ---------------------------------------------------------------------------


def test_fraction_angle_and_wavelength_from_format_line_defaults(tmp_path):
    """Defaults fill empty fields, and a row's own value wins."""
    columns = (
        BASE_COLUMNS.replace("ReferenceFrequency", f"ReferenceFrequency='{NU0_HZ!r}'")
        + ", RotationMeasure='-2.5', PolarizedFraction='0.35', "
        "PolarizationAngle='1.1', ReferenceWavelength='0'"
    )
    cases = (
        (("", "", "", ""), 0.35, 1.1, -2.5),
        (("1.5", "", "", ""), 0.35, 1.1, 1.5),
        (("", "0.2", "-0.6", "0"), 0.2, -0.6, -2.5),
    )
    for fields, fraction, angle, rotation_measure in cases:
        point = _load(
            tmp_path, columns, _row("d", 10.0, LOG_TERMS, True, *fields)
        ).point

        def expected(nu, fraction=fraction, angle=angle, rm=rotation_measure):
            stokes_i = dp3_stokes_i(10.0, LOG_TERMS, nu, logarithmic=True)
            return dp3_qu(stokes_i, fraction, angle, rm, nu)

        assert _max_relative_error(point, expected) <= _rounding_bound(rotation_measure)


def test_reference_wavelength_from_a_format_line_default(tmp_path):
    columns = QU_COLUMNS + ", ReferenceWavelength='2.5'"
    for wavelength_text, lambda_ref in (("", 2.5), ("1.2", 1.2)):
        point = _load(
            tmp_path,
            columns,
            _row("d", 6.0, LOG_TERMS, True, "1.0", "-0.5", "-3.0", wavelength_text),
        ).point
        fraction, angle = dp3_fraction_and_angle(
            6.0, 1.0, -0.5, LOG_TERMS, -3.0, lambda_ref
        )

        def expected(nu, fraction=fraction, angle=angle):
            stokes_i = dp3_stokes_i(6.0, LOG_TERMS, nu, logarithmic=True)
            return dp3_qu(stokes_i, fraction, angle, -3.0, nu)

        assert _max_relative_error(point, expected) <= _rounding_bound(-3.0, lambda_ref)


def test_fixed_polarization_values_apply_to_every_row(tmp_path):
    columns = (
        BASE_COLUMNS.replace("ReferenceFrequency", f"ReferenceFrequency='{NU0_HZ!r}'")
        + ", PolarizedFraction=fixed'0.35', PolarizationAngle=fixed'1.1', "
        "RotationMeasure"
    )
    point = _load(
        tmp_path,
        columns,
        _row("f", 10.0, LOG_TERMS, True, "-4.0"),
        empty_field_convention="dp3",
    ).point

    def expected(nu):
        stokes_i = dp3_stokes_i(10.0, LOG_TERMS, nu, logarithmic=True)
        return dp3_qu(stokes_i, 0.35, 1.1, -4.0, nu)

    assert _max_relative_error(point, expected) <= _rounding_bound(-4.0)


# ---------------------------------------------------------------------------
# 3b. Zero polarization
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fraction", ["0", "0.0", "-0.0"])
@pytest.mark.parametrize("angle", [0.3, 1.1, 2.0, -0.6])
@pytest.mark.parametrize("stokes_i", [10.0, -2.0])
def test_zero_fraction_stores_positive_zeros(tmp_path, fraction, angle, stokes_i):
    """No angle survives a zero fraction, so no sign of one does either."""
    point = _load(
        tmp_path,
        FRACTION_COLUMNS,
        _row("zero", stokes_i, (0.5,), False, fraction, repr(angle), "2.0"),
    ).point
    assert point.stokes_q.tobytes() == np.zeros(1).tobytes()
    assert point.stokes_u.tobytes() == np.zeros(1).tobytes()
    np.testing.assert_array_equal(point.polarization.rotation_measure, [2.0])


@pytest.mark.parametrize("lambda_ref", ["1.2", "2.5"])
def test_zero_qu_at_a_reference_wavelength_store_positive_zeros(tmp_path, lambda_ref):
    point = _load(
        tmp_path,
        QU_WAVELENGTH_COLUMNS,
        _row("zero", 6.0, LOG_TERMS, True, "0", "0", "-3.0", lambda_ref),
    ).point
    assert point.stokes_q.tobytes() == np.zeros(1).tobytes()
    assert point.stokes_u.tobytes() == np.zeros(1).tobytes()


@pytest.mark.parametrize(
    ("columns", "values"),
    [
        ("PolarizedFraction, PolarizationAngle, RotationMeasure", "0, 0.3, 2.0"),
        ("Q, U, ReferenceWavelength, RotationMeasure", "0, 0, 1.5, 2.0"),
        # DP3 refuses these two (SkymodelToSourceDB.cc:826-835); RadioSim
        # follows PointSourceData, where a rotation with nothing to turn needs
        # no reference frequency.
        ("Q, U, RotationMeasure", "0, 0, 2.0"),
        ("Q, U, RotationMeasure", "0.0, -0.0, 2.0"),
    ],
)
def test_zero_polarization_needs_no_reference_frequency(tmp_path, columns, values):
    """There is no Q/U to rotate (decision D09 item 1, as the owner accepted
    it)."""
    point = _load(
        tmp_path,
        f"Name, Type, Ra, Dec, I, {columns}",
        f"a, POINT, 01:00:00, +10.00.00, 10.0, {values}",
    ).point
    np.testing.assert_array_equal(point.stokes_q, [0.0])
    np.testing.assert_array_equal(point.stokes_u, [0.0])
    np.testing.assert_array_equal(point.ref_freq, [0.0])
    np.testing.assert_array_equal(point.polarization.rotation_measure, [2.0])
    for nu in FREQUENCIES_HZ:
        assert _loaded_qu(point, nu) == (0.0, 0.0)


def test_zero_fraction_with_a_spectral_index_still_needs_a_reference(tmp_path):
    """DP3 addSpectralIndices: SpectralIndex without ReferenceFrequency."""
    with pytest.raises(ValueError, match="SpectralIndex with a RotationMeasure needs"):
        _load(
            tmp_path,
            "Name, Type, Ra, Dec, I, SpectralIndex, PolarizedFraction, "
            "PolarizationAngle, RotationMeasure",
            "a, POINT, 01:00:00, +10.00.00, 10.0, [-0.7], 0, 0.3, 2.0",
        )


# ---------------------------------------------------------------------------
# 3c. The HEALPix route and the write_bbs round trip
# ---------------------------------------------------------------------------

# One row of each form: fraction and angle, Q/U at c / nu0, Q/U at lambda_ref.
MIXED_COLUMNS = FRACTION_COLUMNS + ", Q, U, V, ReferenceWavelength"
MIXED_POSITIONS_DEG = ((10.0, 5.0), (130.0, -40.0), (250.0, 60.0))
MIXED_ROWS = tuple(
    _row(name, stokes_i, LOG_TERMS, True, *fields).replace(
        "01:00:00, +10.00.00", f"{ra}deg, {dec}deg"
    )
    for (name, stokes_i, *fields), (ra, dec) in zip(
        (
            ("pf", 10.0, "0.35", "1.1", "-4.0", "", "", "0.5", ""),
            ("qu", 6.0, "", "", "5.5", "-0.4", "-0.9", "", ""),
            ("rw", 4.0, "", "", "-3.0", "1.0", "-0.5", "-0.25", "2.5"),
        ),
        MIXED_POSITIONS_DEG,
        strict=True,
    )
)


def _mixed_expected(nu):
    """DP3's (I, Q, U) of the three rows at ``nu``."""
    lambda0 = C_LIGHT / NU0_HZ
    polarization = [
        (0.35, 1.1),
        dp3_fraction_and_angle(6.0, -0.4, -0.9, LOG_TERMS, 5.5, lambda0),
        dp3_fraction_and_angle(4.0, 1.0, -0.5, LOG_TERMS, -3.0, 2.5),
    ]
    values = []
    for stokes_i0, (fraction, angle), rm in zip(
        (10.0, 6.0, 4.0), polarization, (-4.0, 5.5, -3.0), strict=True
    ):
        stokes_i = dp3_stokes_i(stokes_i0, LOG_TERMS, nu, logarithmic=True)
        values.append((stokes_i, *dp3_qu(stokes_i, fraction, angle, rm, nu)))
    return values


def test_healpix_route_follows_dp3(tmp_path):
    """Each source alone in its pixel: the map in Jy is DP3's I, Q and U."""
    import healpy as hp

    from radiosim.core.sky.operations.operations import materialize_healpix_model

    path = tmp_path / "mixed.skymodel"
    path.write_text(f"# ({MIXED_COLUMNS}) = format\n" + "\n".join(MIXED_ROWS) + "\n")
    # The preset that keeps HEALPix maps in float64.
    sky = load_bbs(str(path), precision=PrecisionConfig.extended())
    nside = 8
    maps = materialize_healpix_model(
        sky, nside=nside, frequencies=np.array(FREQUENCIES_HZ)
    ).healpix
    assert maps.maps.dtype == np.float64
    pixels = [
        hp.ang2pix(nside, lon, lat, lonlat=True) for lon, lat in MIXED_POSITIONS_DEG
    ]
    omega = 4.0 * math.pi / (12 * nside**2)
    boltzmann = 1.380649e-23
    for channel, nu in enumerate(FREQUENCIES_HZ):
        jansky_per_kelvin = 2.0 * boltzmann * nu**2 / C_LIGHT**2 * omega / 1e-26
        for pixel, (lon, lat), (stokes_i, q, u), rm in zip(
            pixels,
            np.radians(MIXED_POSITIONS_DEG),
            _mixed_expected(nu),
            (-4.0, 5.5, -3.0),
            strict=True,
        ):
            # A map's Q/U are written in the basis of the pixel centre.
            centred = at_pixel_centre(np.array(q + 1j * u), lon, lat, nside)
            q, u = float(centred.real), float(centred.imag)
            bound = _rounding_bound(rm, 2.5) * math.hypot(q, u)
            assert maps.maps[channel, pixel] * jansky_per_kelvin == pytest.approx(
                stokes_i, rel=1e-12
            )
            assert abs(maps.q_maps[channel, pixel] * jansky_per_kelvin - q) <= bound
            assert abs(maps.u_maps[channel, pixel] * jansky_per_kelvin - u) <= bound
        occupied = np.zeros(maps.q_maps.shape[1], dtype=bool)
        occupied[pixels] = True
        np.testing.assert_array_equal(maps.q_maps[channel, ~occupied], 0.0)


@pytest.mark.parametrize(
    "precision",
    [PrecisionConfig.double(), PrecisionConfig.mixed()],
    ids=["double", "mixed"],
)
def test_dp3_polarization_forms_survive_write_bbs(tmp_path, precision):
    """load -> write -> load keeps every bit, and the result is still DP3's."""
    from radiosim.core.sky.loaders.bbs import write_bbs

    path = tmp_path / "mixed.skymodel"
    path.write_text(f"# ({MIXED_COLUMNS}) = format\n" + "\n".join(MIXED_ROWS) + "\n")
    original = load_bbs(str(path), precision=precision)
    written = tmp_path / "written.skymodel"
    write_bbs(original, str(written))
    reloaded = load_bbs(str(written), precision=precision)
    assert reloaded.point == original.point
    assert reloaded.reference_frequency == original.reference_frequency == NU0_HZ
    np.testing.assert_array_equal(
        reloaded.point.stokes_v, np.array([0.5, 0.0, -0.25], original.point.flux.dtype)
    )
    if precision.sky_model.get_dtype("flux") != np.float64:
        return
    for nu in FREQUENCIES_HZ:
        _i, q, u, _v = evaluate_point_flux_at_freq(
            reloaded.point.flux,
            reloaded.point.stokes_q,
            reloaded.point.stokes_u,
            reloaded.point.stokes_v,
            reloaded.point.spectral_index,
            reloaded.point.spectral_coeffs,
            reloaded.point.ref_freq,
            reloaded.point.polarization.rotation_measure,
            *([None] * 5),
            nu,
        )
        for index, (_stokes_i, q_dp3, u_dp3) in enumerate(_mixed_expected(nu)):
            error = math.hypot(q[index] - q_dp3, u[index] - u_dp3)
            assert error <= _rounding_bound(5.5, 2.5) * math.hypot(q_dp3, u_dp3)


# ---------------------------------------------------------------------------
# 4. Rows without a rotation measure are unchanged
# ---------------------------------------------------------------------------


def test_qu_without_rotation_measure_are_stored_as_written(tmp_path):
    sky = _load(
        tmp_path,
        BASE_COLUMNS + ", Q, U, V",
        _row("a", 5.0, LOG_TERMS, True, "0.3", "-0.7", "0.1", ref_freq="150e6"),
        _row("b", 2.0, LOG_TERMS, True, "", "", "", ref_freq="150e6"),
        polarization_spectrum="follows_stokes_i",
    )
    point = sky.point
    np.testing.assert_array_equal(point.stokes_q, [0.3, 0.0])
    np.testing.assert_array_equal(point.stokes_u, [-0.7, 0.0])
    np.testing.assert_array_equal(point.stokes_v, [0.1, 0.0])
    assert point.polarization is None


@pytest.mark.parametrize("terms", ["-0.7 3.0", "-0.7 0", "0 3.0"])
def test_legacy_fixed_columns_have_no_reference_for_a_spectrum(tmp_path, terms):
    """A 12-column row with a reference frequency of 0 cannot carry a spectrum."""
    path = tmp_path / "fixed.skymodel"
    path.write_text(f"10.0 20.0 5.0 0.5 -0.2 0.1 0 {terms} 0 0 0\n")
    with pytest.raises(
        ValueError,
        match=r"fixed\.skymodel, line 1: BBS source '': .* needs a positive "
        r"ReferenceFrequency, and the row has 0 Hz\. In the numeric layout",
    ):
        load_bbs(str(path), precision=PrecisionConfig.double())


@pytest.mark.parametrize(("q", "u", "v"), [("0", "0", "0"), ("0", "0", "0.4")])
def test_legacy_fixed_columns_rotate_nothing_without_q_or_u(tmp_path, q, u, v):
    """A rotation measure with Q = U = 0 needs no reference frequency, also
    beside a Stokes V (decision D09 item 1, as the owner accepted it)."""
    path = tmp_path / "fixed.skymodel"
    path.write_text(f"10.0 20.0 5.0 {q} {u} {v} 0 0 3.0 0 0 0\n")
    point = load_bbs(str(path), precision=PrecisionConfig.double()).point
    np.testing.assert_array_equal(point.ref_freq, [0.0])
    np.testing.assert_array_equal(point.stokes_v, [float(v)])
    np.testing.assert_array_equal(point.polarization.rotation_measure, [3.0])


def test_legacy_fixed_columns_carry_a_reference_frequency(tmp_path):
    """The seventh column of the 12-column form is the reference frequency."""
    path = tmp_path / "fixed.skymodel"
    path.write_text("10.0 20.0 5.0 0.5 -0.2 0.1 150e6 -0.7 3.0 0 0 0\n")
    point = load_bbs(str(path), precision=PrecisionConfig.double()).point
    np.testing.assert_array_equal(point.ref_freq, [150e6])
    np.testing.assert_array_equal(point.spectral_index, [-0.7])
    np.testing.assert_array_equal(point.polarization.rotation_measure, [3.0])


def test_legacy_fixed_columns_load_flat_sources(tmp_path):
    """Files without a format line are outside DP3's rules and load as before."""
    path = tmp_path / "fixed.skymodel"
    path.write_text("10.0 20.0 5.0 0.5 -0.2 0.1 0 0 0 0 0 0\n")
    point = load_bbs(str(path), precision=PrecisionConfig.double()).point
    np.testing.assert_array_equal(point.stokes_q, [0.5])
    np.testing.assert_array_equal(point.stokes_u, [-0.2])
    np.testing.assert_array_equal(point.ref_freq, [0.0])


# ---------------------------------------------------------------------------
# 5. Combinations DP3 rejects (SkymodelToSourceDB.cc:820-851, :720-722)
# ---------------------------------------------------------------------------

REF = f"ReferenceFrequency='{NU0_HZ!r}'"
REJECTED = (
    pytest.param(
        f"Name, Type, Ra, Dec, I, {REF}, PolarizedFraction, PolarizationAngle",
        "bad, POINT, 01:00:00, +10.00.00, 10.0, , 0.5, 0.3",
        r"'bad'.*PolarizedFraction, PolarizationAngle given without RotationMeasure",
        id="fraction-and-angle-without-rm",
    ),
    pytest.param(
        f"Name, Type, Ra, Dec, I, {REF}, PolarizationAngle",
        "bad, POINT, 01:00:00, +10.00.00, 10.0, , 0.3",
        r"'bad'.*PolarizationAngle given without RotationMeasure",
        id="angle-without-rm",
    ),
    pytest.param(
        f"Name, Type, Ra, Dec, I, {REF}, PolarizedFraction",
        "bad, POINT, 01:00:00, +10.00.00, 10.0, , 0.5",
        r"'bad'.*PolarizedFraction given without RotationMeasure",
        id="fraction-without-rm",
    ),
    pytest.param(
        f"Name, Type, Ra, Dec, I, {REF}, Q, U, ReferenceWavelength",
        "bad, POINT, 01:00:00, +10.00.00, 10.0, , 1.0, 0.5, 2.0",
        r"'bad'.*ReferenceWavelength given without RotationMeasure",
        id="qu-with-wavelength-without-rm",
    ),
    pytest.param(
        f"Name, Type, Ra, Dec, I, {REF}, Q, RotationMeasure",
        "bad, POINT, 01:00:00, +10.00.00, 10.0, , 1.0, 2.0",
        r"'bad'.*RotationMeasure with only one of Q and U \(U is empty\)",
        id="q-only-with-rm",
    ),
    pytest.param(
        f"Name, Type, Ra, Dec, I, {REF}, U, RotationMeasure",
        "bad, POINT, 01:00:00, +10.00.00, 10.0, , 1.0, 2.0",
        r"'bad'.*RotationMeasure with only one of Q and U \(Q is empty\)",
        id="u-only-with-rm",
    ),
    pytest.param(
        f"Name, Type, Ra, Dec, I, {REF}, Q, U, PolarizedFraction, RotationMeasure",
        "bad, POINT, 01:00:00, +10.00.00, 10.0, , 1.0, 0.5, 0.2, 2.0",
        r"'bad'.*both Q/U and PolarizedFraction/PolarizationAngle",
        id="qu-and-fraction-with-rm",
    ),
    pytest.param(
        f"Name, Type, Ra, Dec, I, {REF}, Q, U, PolarizationAngle, RotationMeasure",
        "bad, POINT, 01:00:00, +10.00.00, 10.0, , 1.0, 0.5, 0.2, 2.0",
        r"'bad'.*both Q/U and PolarizedFraction/PolarizationAngle",
        id="qu-and-angle-with-rm",
    ),
    pytest.param(
        "Name, Type, Ra, Dec, I, Q, U, RotationMeasure",
        "bad, POINT, 01:00:00, +10.00.00, 10.0, 1.0, 0.5, 2.0",
        r"'bad'.*nonzero Q or U needs a ReferenceFrequency or a ReferenceWavelength",
        id="qu-rm-without-reference",
    ),
    pytest.param(
        "Name, Type, Ra, Dec, I, Q, U, RotationMeasure",
        "bad, POINT, 01:00:00, +10.00.00, 10.0, 0, 0.5, 2.0",
        r"'bad'.*nonzero Q or U needs a ReferenceFrequency or a ReferenceWavelength",
        id="u-only-nonzero-rm-without-reference",
    ),
    pytest.param(
        f"Name, Type, Ra, Dec, I, {REF}, SpectralIndex, Q, U, RotationMeasure, "
        "ReferenceWavelength",
        "bad, POINT, 01:00:00, +10.00.00, 10.0, , [-0.7], 1.0, 0.5, 2.0, 0",
        r"'bad'.*ReferenceWavelength=0 is not positive, but a SpectralIndex is given",
        id="qu-zero-wavelength-with-spectral-index",
    ),
    pytest.param(
        f"Name, Type, Ra, Dec, I, {REF}, RotationMeasure",
        "bad, POINT, 01:00:00, +10.00.00, 10.0, , 2.0",
        r"'bad'.*needs both PolarizedFraction and PolarizationAngle; "
        r"PolarizedFraction and PolarizationAngle are empty",
        id="rm-alone",
    ),
    pytest.param(
        f"Name, Type, Ra, Dec, I, {REF}, PolarizedFraction, RotationMeasure",
        "bad, POINT, 01:00:00, +10.00.00, 10.0, , 0.5, 2.0",
        r"'bad'.*PolarizationAngle is empty",
        id="rm-with-fraction-only",
    ),
    pytest.param(
        f"Name, Type, Ra, Dec, I, {REF}, PolarizationAngle, RotationMeasure",
        "bad, POINT, 01:00:00, +10.00.00, 10.0, , 0.3, 2.0",
        r"'bad'.*PolarizedFraction is empty",
        id="rm-with-angle-only",
    ),
    pytest.param(
        f"Name, Type, Ra, Dec, I, {REF}, PolarizedFraction, PolarizationAngle, "
        "RotationMeasure, ReferenceWavelength",
        "bad, POINT, 01:00:00, +10.00.00, 10.0, , 0.5, 0.3, 2.0, 2.0",
        r"'bad'.*PolarizationAngle with ReferenceWavelength=2.0",
        id="angle-with-nonzero-wavelength",
    ),
    pytest.param(
        f"Name, Type, Ra, Dec, I, {REF}, SpectralIndex, Q, U, RotationMeasure, "
        "ReferenceWavelength",
        "bad, POINT, 01:00:00, +10.00.00, 10.0, , [-0.7], 1.0, 0.5, 2.0, -2.5",
        r"'bad'.*ReferenceWavelength=-2.5 is not positive, but a SpectralIndex",
        id="qu-negative-wavelength-with-spectral-index",
    ),
    pytest.param(
        f"Name, Type, Ra, Dec, I, {REF}, PolarizedFraction, PolarizationAngle, "
        "RotationMeasure, ReferenceWavelength",
        "bad, POINT, 01:00:00, +10.00.00, 10.0, , 0.5, 0.3, 2.0, -2.0",
        r"'bad'.*PolarizationAngle with ReferenceWavelength=-2.0",
        id="angle-with-negative-wavelength",
    ),
    pytest.param(
        # A format-line default makes a field given on every row, as in DP3.
        f"Name, Type, Ra, Dec, I, {REF}, RotationMeasure='0'",
        "bad, POINT, 01:00:00, +10.00.00, 10.0, ,",
        r"'bad'.*RotationMeasure without Q/U",
        id="rm-from-format-default",
    ),
    pytest.param(
        # Rejected even on a row RadioSim would otherwise drop (Stokes I <= 0).
        f"Name, Type, Ra, Dec, I, {REF}, PolarizationAngle",
        "bad, POINT, 01:00:00, +10.00.00, -1.0, , 0.3",
        r"'bad'.*PolarizationAngle given without RotationMeasure",
        id="dropped-row-still-checked",
    ),
)


@pytest.mark.parametrize(("columns", "row", "message"), REJECTED)
def test_combinations_dp3_rejects_raise(tmp_path, columns, row, message):
    with pytest.raises(ValueError, match=message):
        _load(tmp_path, columns, row)


def test_rotation_measure_without_reference_frequency_is_rejected(tmp_path):
    """RadioSim-specific: DP3 accepts this row, RadioSim cannot anchor it."""
    with pytest.raises(
        ValueError, match=re.escape("RotationMeasure=2.0 needs a positive")
    ):
        _load(
            tmp_path,
            "Name, Type, Ra, Dec, I, PolarizedFraction, PolarizationAngle, "
            "RotationMeasure",
            "far, POINT, 01:00:00, +10.00.00, 10.0, 0.5, 0.3, 2.0",
        )


def test_polarized_row_with_zero_reference_flux_is_rejected(tmp_path):
    """RadioSim-specific: Q/U at nu0 cannot carry a fraction of I(nu0) = 0."""
    with pytest.raises(ValueError, match="Stokes I = 0 at ReferenceFrequency"):
        _load(
            tmp_path,
            FRACTION_COLUMNS,
            _row("zero", 0.0, (0.5,), False, "0.5", "0.3", "2.0"),
        )


OUT_OF_RANGE = (
    pytest.param(
        QU_WAVELENGTH_COLUMNS,
        _row("big", 2.0, LOG_TERMS, False, "0.5", "0.3", "3", "1e200"),
        r"Stokes I at the ReferenceWavelength is beyond the floating-point "
        r"range: the SpectralIndex \[-0\.7, 0\.1\] raises the frequency ratio",
        id="spectral-factor-overflows",
    ),
    pytest.param(
        QU_WAVELENGTH_COLUMNS,
        _row("big", 2.0, (-0.7,), False, "0.5", "0.3", "3", "inf"),
        r"ReferenceWavelength=inf with ReferenceFrequency=1\.5e\+08 gives a "
        r"frequency ratio .* that underflows to 0",
        id="frequency-ratio-underflows",
    ),
    pytest.param(
        QU_WAVELENGTH_COLUMNS,
        _row("big", 2.0, (-0.7,), False, "0.5", "0.3", "3", "1e155"),
        r"ReferenceWavelength=1e155 squared times RotationMeasure=3 is beyond "
        r"the floating-point range",
        id="angle-at-zero-overflows",
    ),
    pytest.param(
        FRACTION_COLUMNS,
        _row("big", 2.0, LOG_TERMS, True, "0.2", "1e308", "3"),
        r"the polarization angle at the ReferenceFrequency \(PolarizationAngle="
        r"1e308 plus RotationMeasure=3 times .*\) is beyond the floating-point",
        id="angle-overflows",
    ),
    pytest.param(
        FRACTION_COLUMNS.replace(f"='{NU0_HZ!r}'", ""),
        _row("big", 2.0, LOG_TERMS, True, "0.2", "0.1", "3", ref_freq="1e-300"),
        r"RotationMeasure=3 times \(c / ReferenceFrequency\)\*\*2 with "
        r"ReferenceFrequency=1e-300\) is beyond the floating-point range",
        id="rotation-at-reference-overflows",
    ),
)


@pytest.mark.parametrize(("columns", "row", "message"), OUT_OF_RANGE)
def test_out_of_range_polarization_names_the_line_and_field(
    tmp_path, columns, row, message
):
    """Arithmetic beyond the float range is a ValueError naming the row."""
    with pytest.raises(ValueError) as excinfo:
        _load(tmp_path, columns, row)
    assert re.match(r".*pol\.skymodel, line 2: BBS source 'big': ", str(excinfo.value))
    assert re.search(message, str(excinfo.value))


# ---------------------------------------------------------------------------
# 6. End to end: YAML (kind: bbs) -> Simulator -> rime visibilities
# ---------------------------------------------------------------------------


def test_simulator_visibilities_match_explicit_reference_stokes(tmp_path, monkeypatch):
    """A BBS file in DP3's forms and the same sources given as explicit Q/U at
    nu0 with the same RM give the same polarized visibilities."""
    from astropy import units as u
    from astropy.coordinates import ICRS, AltAz, EarthLocation, SkyCoord
    from astropy.time import Time
    from astropy.utils import iers

    from radiosim import Simulator
    from radiosim.core.sky.operations import parallel
    from radiosim.core.sky.operations.factories import create_from_arrays
    from tests.fixtures.configs import valid_config_mapping, with_receptor_frame

    monkeypatch.setattr(iers.conf, "auto_download", False)
    start = "2025-01-01T00:00:00"
    location = EarthLocation.from_geodetic(
        21.4283 * u.deg, -30.72152 * u.deg, 1051.69 * u.m
    )
    zenith = SkyCoord(
        alt=90.0 * u.deg,
        az=0.0 * u.deg,
        frame=AltAz(obstime=Time(start, scale="utc"), location=location),
    ).transform_to(ICRS())
    # Three sources a few degrees from the zenith at the start time.
    ra_deg = float(zenith.ra.deg) + np.array([0.0, 2.5, -2.0])
    dec_deg = float(zenith.dec.deg) + np.array([1.5, -1.0, -2.5])
    stokes_i = np.array([10.0, 6.0, 4.0])
    rotation_measure = np.array([2.0, -3.0, 5.5])
    lambda0 = C_LIGHT / NU0_HZ
    # Source 0: fraction 0.35 at angle 1.1 rad (lambda = 0).
    # Source 1: Q/U = (1.0, -0.5) at lambda_ref = 2.5 m.
    # Source 2: fraction 0.2 at angle -0.6 rad (lambda = 0).
    fraction1, angle1 = dp3_fraction_and_angle(6.0, 1.0, -0.5, LOG_TERMS, -3.0, 2.5)
    fractions = np.array([0.35, fraction1, 0.2])
    angles = np.array([1.1, angle1, -0.6])
    chi0 = angles + rotation_measure * lambda0**2
    q0 = stokes_i * fractions * np.cos(2 * chi0)
    u0 = stokes_i * fractions * np.sin(2 * chi0)

    sky_file = tmp_path / "dp3.skymodel"
    sky_file.write_text(
        "# (Name, Type, Ra, Dec, I, Q, U, ReferenceFrequency='150000000.0', "
        "SpectralIndex, RotationMeasure, PolarizedFraction, PolarizationAngle, "
        "ReferenceWavelength) = format\n"
        f"s0, POINT, {float(ra_deg[0])!r}deg, {float(dec_deg[0])!r}deg, 10.0, , , , [-0.7,0.1], "
        "2.0, 0.35, 1.1,\n"
        f"s1, POINT, {float(ra_deg[1])!r}deg, {float(dec_deg[1])!r}deg, 6.0, 1.0, -0.5, , "
        "[-0.7,0.1], -3.0, , , 2.5\n"
        f"s2, POINT, {float(ra_deg[2])!r}deg, {float(dec_deg[2])!r}deg, 4.0, , , , [-0.7,0.1], "
        "5.5, 0.2, -0.6,\n"
    )
    frequencies = [110e6, 140e6, 150e6, 170e6, 195e6]
    mapping = valid_config_mapping(
        tmp_path,
        frequency={
            "mode": "explicit",
            "channel_frequencies_hz": frequencies,
            "channel_widths_hz": [0.1e6] * len(frequencies),
        },
        sky_sources=[{"kind": "bbs", "filename": str(sky_file)}],
        # In-process loading, so the explicit sky below can stand in for the file.
        execution={"sky_loading": {"executor": "thread", "max_workers": 1}},
    )
    mapping["obs_time"] = {
        "start_time": start,
        "duration_seconds": 1.0,
        "time_step_seconds": 1.0,
        "exposure_rule": "full_cadence",
    }
    from_file = np.asarray(
        Simulator.from_mapping(with_receptor_frame(mapping), base_dir=tmp_path)
        .run(progress=False)
        .visibilities
    )

    def explicit_sky(stokes_q, stokes_u):
        return create_from_arrays(
            ra_rad=np.deg2rad(ra_deg),
            dec_rad=np.deg2rad(dec_deg),
            flux=stokes_i,
            spectral_index=np.full(3, LOG_TERMS[0]),
            spectral_coeffs=np.tile(LOG_TERMS, (3, 1)),
            stokes_q=stokes_q,
            stokes_u=stokes_u,
            stokes_v=np.zeros(3),
            rotation_measure=rotation_measure,
            ref_freq=np.full(3, NU0_HZ),
            model_name="explicit",
            precision=PrecisionConfig.double(),
        )

    explicit = explicit_sky(q0, u0)
    monkeypatch.setattr(parallel, "_run_one_loader", lambda *_args: explicit)
    from_arrays = np.asarray(
        Simulator.from_mapping(with_receptor_frame(mapping), base_dir=tmp_path)
        .run(progress=False)
        .visibilities
    )

    scale = np.max(np.abs(from_arrays))
    cross_hands = from_arrays[..., 1:3]
    assert np.max(np.abs(cross_hands)) > 0.05 * scale  # polarized cross hands
    np.testing.assert_allclose(from_file, from_arrays, rtol=0, atol=1e-12 * scale)

    # Control: the explicit sky with the angle read in degrees at nu0 (the old
    # reading) differs visibly from the file.
    old_chi = np.deg2rad(angles)
    old = explicit_sky(
        stokes_i * fractions * np.cos(2 * old_chi),
        stokes_i * fractions * np.sin(2 * old_chi),
    )
    monkeypatch.setattr(parallel, "_run_one_loader", lambda *_args: old)
    from_old = np.asarray(
        Simulator.from_mapping(with_receptor_frame(mapping), base_dir=tmp_path)
        .run(progress=False)
        .visibilities
    )
    assert np.max(np.abs(from_old - from_file)) > 0.05 * scale
