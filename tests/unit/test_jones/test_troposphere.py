"""The ``T`` term's delay, mapping functions, opacity, and flags.

The model is:

.. code-block:: text

    T_p(s, nu) = a_opacity(s) exp( -2 pi i nu tau_trop(s) ) I2

    tau_trop(s)  = ( ZHD m_h(el) + ZWD m_w(el) ) / c
    a_opacity(s) = exp( -tau_0 / (2 sin el) )

Asserted here: declared flags verified numerically, with a witness for each
declared ``False``; the batched shape; a positive delay is a negative phase;
and the opacity's power/voltage factor of two, on a baseline of two identical
antennas.  Also the model's own statements: ``T`` is scalar for every parameter combination, unitary exactly
when the opacity is disabled, exactly linear in frequency, and rejected below a
configurable minimum elevation.

The three-way delay discrimination
----------------------------------
``T``, ``Kd`` and ``Z`` are the tier's three delay-like terms and they are
distinguished by two independent axes rather than by their names:

============  ==========================  ==============================
Term          Phase versus frequency      Varies with direction?
============  ==========================  ==============================
``Kd``        ``-2 pi nu tau``, linear    no -- one number per feed
``T``         ``-2 pi nu tau(el)``        yes -- through the elevation
``Z``         ``-2 pi k sTEC / nu``       yes -- through the slant column
============  ==========================  ==============================

``test_the_three_delay_like_terms_are_distinguishable`` asserts every cell of
that table on the terms themselves.

Oracles
-------
The Saastamoinen delay is checked against its published sea-level value; the
Niell mapping functions against an extended-precision grid computed from the
published equations and coefficient tables and cross-checked against RTKLIB's
``nmf()`` (``tests/fixtures/niell_reference.py``), held to the float64 floor,
and against the physics the seasonal term encodes (largest in the local
winter), the ``1/sin(el)`` limit at high elevation, and the exact ``1`` at
zenith; the day of year against astropy over nineteen years of dates.
"""

from __future__ import annotations

import math
import sys

import numpy as np
import pytest
from astropy.time import Time

from radiosim.backends import get_backend
from radiosim.core.jones.directions import DirectionBatch
from radiosim.core.jones.troposphere import (
    NIELL_LATITUDES_DEG,
    SPEED_OF_LIGHT_M_PER_S,
    TroposphereJones,
    ZenithOpacityTable,
    day_of_year_from_mjd,
    niell_mapping_function,
    saastamoinen_zenith_hydrostatic_delay_m,
    simple_mapping_function,
)
from radiosim.core.jones_errors import InvalidJonesConfigError
from radiosim.core.sky.containers.constants import C_LIGHT
from tests.fixtures import niell_reference

_BACKEND = get_backend("numpy")

_SITE_LATITUDE_DEG = -30.72152
_SITE_HEIGHTS_M = np.array([1051.69, 1051.69], dtype=np.float64)
_TIME_MJD = 60_676.0


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _directions(alt_deg) -> DirectionBatch:
    return _directions_rad(
        np.radians(np.atleast_1d(np.asarray(alt_deg, dtype=np.float64)))
    )


def _directions_rad(alt_rad) -> DirectionBatch:
    alt = np.atleast_1d(np.asarray(alt_rad, dtype=np.float64))
    az = np.linspace(0.0, 2.0 * np.pi, alt.size, endpoint=False)
    return DirectionBatch.from_horizontal(
        alt_rad=alt,
        az_rad=az,
        dir_l=np.cos(alt) * np.sin(az),
        dir_m=np.cos(alt) * np.cos(az),
        dir_n=np.sin(alt),
        latitude_rad=math.radians(_SITE_LATITUDE_DEG),
        local_sidereal_time_rad=0.0,
    )


_FREQUENCY_HZ = 1.5e8


def _opacity_table(
    zenith_opacity: float, *, component: str = "hydrostatic", rows: int = 2
) -> ZenithOpacityTable:
    """One channel at :data:`_FREQUENCY_HZ`, the opacity in one component."""
    values = np.full((rows, 1), float(zenith_opacity))
    zeros = np.zeros((rows, 1))
    return ZenithOpacityTable(
        model="per_channel",
        frequencies_hz=[_FREQUENCY_HZ],
        hydrostatic=values if component == "hydrostatic" else zeros,
        wet=zeros if component == "hydrostatic" else values,
    )


def _term(
    *,
    hydrostatic_m: float = 2.3,
    wet_m: float = 0.1,
    mapping_function: str = "niell",
    zenith_opacity: float | None = None,
    opacity_component: str = "hydrostatic",
    minimum_elevation_deg: float = 0.0,
) -> TroposphereJones:
    return TroposphereJones(
        zenith_hydrostatic_delay_m=np.full(2, hydrostatic_m),
        zenith_wet_delay_m=np.full(2, wet_m),
        mapping_function=mapping_function,
        latitude_deg=_SITE_LATITUDE_DEG,
        orthometric_heights_m=_SITE_HEIGHTS_M,
        opacity=(
            None
            if zenith_opacity is None
            else _opacity_table(zenith_opacity, component=opacity_component)
        ),
        minimum_elevation_deg=minimum_elevation_deg,
    )


def _attenuation(term: TroposphereJones, directions: DirectionBatch) -> np.ndarray:
    """The voltage opacity factor of antenna row 0 at the one test channel."""
    return term.opacity_attenuation(
        0, directions, freq_idx=0, frequency_hz=_FREQUENCY_HZ, time_mjd=_TIME_MJD
    )


def _evaluate(
    term: TroposphereJones,
    directions: DirectionBatch,
    *,
    antenna_idx: int = 0,
    frequency_hz: float = _FREQUENCY_HZ,
) -> np.ndarray:
    return np.asarray(
        term.compute_jones_batch(
            antenna_idx=antenna_idx,
            directions=directions,
            frequency_hz=frequency_hz,
            freq_idx=0,
            time_mjd=_TIME_MJD,
            time_idx=0,
            backend=_BACKEND,
            dtype=np.complex128,
        )
    )


# ---------------------------------------------------------------------------
# The day of year, against astropy
# ---------------------------------------------------------------------------


def test_the_delay_uses_the_canonical_speed_of_light() -> None:
    """The Jones package's own ``c`` is the SI value, not a rounded one."""
    assert SPEED_OF_LIGHT_M_PER_S == float(C_LIGHT)


def test_the_day_of_year_matches_astropy_over_nineteen_years() -> None:
    """The calendar shortcut is checkable, which is what makes it allowed.

    ``day_of_year_from_mjd`` exists because an astropy ``Time`` construction
    inside the solver's ``(time, frequency)`` loop would cost more than the whole
    mapping function.  A shortcut that is not compared against the library it
    replaces is a different thing entirely, so it is compared here, across leap
    years, century boundaries and both ends of January.
    """
    samples = np.concatenate(
        [
            np.arange(55_000.0, 62_000.0, 13.0),
            np.array([58_849.0, 58_850.0, 59_214.0, 59_215.0, 60_675.9, 60_676.0]),
        ]
    )

    for mjd in samples:
        expected = Time(float(mjd), format="mjd").datetime.timetuple().tm_yday
        assert int(day_of_year_from_mjd(float(mjd))) == expected, mjd


def test_the_day_of_year_carries_the_fraction_of_the_day() -> None:
    """The seasonal sinusoid must not step at midnight."""
    assert day_of_year_from_mjd(60_676.0) == pytest.approx(
        day_of_year_from_mjd(60_676.5) - 0.5, abs=1e-12
    )


# ---------------------------------------------------------------------------
# Saastamoinen
# ---------------------------------------------------------------------------


def test_the_saastamoinen_delay_reproduces_its_published_sea_level_value() -> None:
    """About 2.31 m of dry zenith delay at standard pressure -- the number to know.

    At latitude 45 the gravity correction's cosine vanishes exactly, so the
    delay is ``0.0022768 * 1013.25`` metres and the formula can be checked by
    hand.  That is deliberately the case asserted first.
    """
    at_45 = saastamoinen_zenith_hydrostatic_delay_m(
        surface_pressure_hpa=1013.25, latitude_deg=45.0, height_m=0.0
    )
    assert at_45 == pytest.approx(0.0022768 * 1013.25, rel=1e-15)
    assert at_45 == pytest.approx(2.3070, abs=5e-4)

    at_equator = saastamoinen_zenith_hydrostatic_delay_m(
        surface_pressure_hpa=1013.25, latitude_deg=0.0, height_m=0.0
    )
    assert at_equator == pytest.approx(0.0022768 * 1013.25 / (1.0 - 0.00266), rel=1e-15)
    assert at_equator > at_45


def test_the_saastamoinen_delay_falls_with_pressure_and_rises_with_height() -> None:
    """Both dependences, in the direction the formula says."""
    sea_level = saastamoinen_zenith_hydrostatic_delay_m(
        surface_pressure_hpa=1013.25, latitude_deg=_SITE_LATITUDE_DEG, height_m=0.0
    )
    thin_air = saastamoinen_zenith_hydrostatic_delay_m(
        surface_pressure_hpa=900.0, latitude_deg=_SITE_LATITUDE_DEG, height_m=0.0
    )
    high = saastamoinen_zenith_hydrostatic_delay_m(
        surface_pressure_hpa=1013.25, latitude_deg=_SITE_LATITUDE_DEG, height_m=3000.0
    )

    assert thin_air < sea_level
    assert high > sea_level
    assert thin_air / sea_level == pytest.approx(900.0 / 1013.25, rel=1e-12)


# ---------------------------------------------------------------------------
# The mapping functions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("component", ["hydrostatic", "wet"])
def test_every_mapping_function_is_exactly_one_at_zenith(component: str) -> None:
    """The normalization that makes a *zenith* delay meaningful at all.

    Including the height correction, which vanishes at zenith because
    ``1/sin(el)`` and the correction's own continued fraction are both ``1``
    there.  If it did not vanish, a configured zenith delay would not be the
    delay at zenith.
    """
    value = niell_mapping_function(
        0.5 * np.pi,
        component=component,
        latitude_deg=_SITE_LATITUDE_DEG,
        height_m=1051.69,
        day_of_year=200.0,
    )
    assert float(value) == pytest.approx(1.0, abs=1e-12)
    assert float(simple_mapping_function(0.5 * np.pi)) == pytest.approx(1.0, abs=1e-15)


def test_the_niell_functions_stay_below_the_flat_atmosphere_limit() -> None:
    """A curved atmosphere is thinner along the line of sight than a flat one.

    At sea level both Niell components are smaller than ``1/sin(el)`` at every
    elevation below zenith, and the gap closes as the line of sight rises -- the
    qualitative statement that separates a real mapping function from the
    elementary one.
    """
    altitudes = np.radians(np.arange(5.0, 90.0, 1.0))
    flat = simple_mapping_function(altitudes)

    for component in ("hydrostatic", "wet"):
        curved = niell_mapping_function(
            altitudes,
            component=component,
            latitude_deg=45.0,
            height_m=0.0,
            day_of_year=28.0,
        )
        assert np.all(curved < flat)
        ratio = curved / flat
        assert np.all(np.diff(ratio) > 0.0)
        assert float(ratio[-1]) == pytest.approx(1.0, abs=2e-4)


def test_the_latitude_interpolation_is_linear_between_the_tabular_rows() -> None:
    """Niell interpolates linearly in latitude and does not extrapolate."""

    def value(latitude_deg: float) -> float:
        return float(
            niell_mapping_function(
                np.radians(10.0), component="wet", latitude_deg=latitude_deg
            )
        )

    midpoint = value(37.5)
    assert midpoint == pytest.approx(0.5 * (value(30.0) + value(45.0)), rel=1e-6)
    # Outside the table the nearest row is used, so a polar and an equatorial
    # site are defined rather than extrapolated into nonsense.
    assert value(89.0) == pytest.approx(value(NIELL_LATITUDES_DEG[-1]), rel=1e-15)
    assert value(1.0) == pytest.approx(value(NIELL_LATITUDES_DEG[0]), rel=1e-15)


def test_the_height_correction_applies_only_to_the_hydrostatic_component() -> None:
    """Water vapour is not in hydrostatic equilibrium, so it gets no correction."""
    altitudes = np.radians(np.array([10.0, 30.0]))
    sea_level = niell_mapping_function(
        altitudes, component="hydrostatic", latitude_deg=45.0, height_m=0.0
    )
    elevated = niell_mapping_function(
        altitudes, component="hydrostatic", latitude_deg=45.0, height_m=2000.0
    )
    assert np.all(elevated > sea_level)

    wet_sea_level = niell_mapping_function(
        altitudes, component="wet", latitude_deg=45.0, height_m=0.0
    )
    wet_elevated = niell_mapping_function(
        altitudes, component="wet", latitude_deg=45.0, height_m=2000.0
    )
    np.testing.assert_array_equal(wet_elevated, wet_sea_level)

    with pytest.raises(TypeError):
        niell_mapping_function(  # type: ignore[call-arg]
            altitudes, component="wet", latitude_deg=45.0, unknown=1.0
        )


_AT_OR_BELOW_THE_HORIZON_DEG = [0.0, -1e-6, -0.57, -5.0, -90.0, 180.0, 185.0]


@pytest.mark.parametrize("alt_deg", _AT_OR_BELOW_THE_HORIZON_DEG)
@pytest.mark.parametrize("component", ["hydrostatic", "wet"])
def test_the_niell_functions_refuse_a_direction_at_or_below_the_horizon(
    component: str, alt_deg: float
) -> None:
    """No slant path leaves the antenna there, so no number is the right one.

    The continued fraction does not diverge at the horizon: unrefused, it runs
    on to 56.3 (hydrostatic, 45 degrees north, sea level) and 130.2 (wet) at
    -0.57 degrees, which look like mapping factors.  The message names the
    function and the offending elevation, also when it hides in a batch of
    good ones.
    """
    alt_rad = math.radians(alt_deg)
    for value in (alt_rad, np.array([0.5, alt_rad, 1.0])):
        with pytest.raises(
            ValueError, match="niell_mapping_function is defined only above the"
        ) as caught:
            niell_mapping_function(
                value, component=component, latitude_deg=45.0, height_m=1073.0
            )
        assert f"alt_rad={alt_rad!r} " in str(caught.value)


@pytest.mark.parametrize("alt_deg", _AT_OR_BELOW_THE_HORIZON_DEG)
def test_the_flat_mapping_refuses_a_direction_at_or_below_the_horizon(
    alt_deg: float,
) -> None:
    """``1 / sin(el)`` is infinite at the horizon and negative below it."""
    with pytest.raises(
        ValueError, match="simple_mapping_function is defined only above the"
    ):
        simple_mapping_function(math.radians(alt_deg))


def test_a_nan_elevation_is_refused_rather_than_mapped() -> None:
    with pytest.raises(ValueError, match="niell_mapping_function .* alt_rad=nan"):
        niell_mapping_function(math.nan, component="wet", latitude_deg=45.0)
    with pytest.raises(ValueError, match="simple_mapping_function .* alt_rad=nan"):
        simple_mapping_function(math.nan)


@pytest.mark.parametrize("mapping_function", ["niell", "simple"])
@pytest.mark.parametrize("zenith_opacity", [None, 0.1])
def test_the_term_refuses_a_direction_below_the_horizon(
    mapping_function: str, zenith_opacity: float | None
) -> None:
    """``minimum_elevation_deg: 0`` accepts what the horizon mask passes, no more.

    Unrefused, an opacity below the horizon is a gain: ``exp(-tau_0 / (2 sin
    el))`` is 152 at -0.57 degrees for ``tau_0 = 0.1``.
    """
    term = _term(mapping_function=mapping_function, zenith_opacity=zenith_opacity)
    with pytest.raises(ValueError, match="is defined only above the horizon"):
        _evaluate(term, _directions(np.array([30.0, -0.57])))


@pytest.mark.parametrize("mapping_function", ["niell", "simple"])
def test_an_opacity_only_term_refuses_a_direction_below_the_horizon(
    mapping_function: str,
) -> None:
    """With both zenith delays zero the opacity is the term's only effect.

    The refusal must not depend on the delay path running first.
    """
    term = _term(
        hydrostatic_m=0.0,
        wet_m=0.0,
        mapping_function=mapping_function,
        zenith_opacity=0.1,
    )
    with pytest.raises(ValueError, match="is defined only above the horizon"):
        _evaluate(term, _directions(np.array([30.0, -0.57])))


@pytest.mark.parametrize("alt_deg", [0.0, -1e-6, -0.57, -5.0, -90.0])
@pytest.mark.parametrize("zenith_opacity", [None, 0.1])
def test_the_opacity_attenuation_refuses_a_direction_at_or_below_the_horizon(
    zenith_opacity: float | None, alt_deg: float
) -> None:
    """Called on its own, the factor would be a gain: 152 at -0.57 degrees.

    ``exp(-tau_0 / (2 sin el))`` with ``sin el < 0`` exceeds one, so an
    unrefused call would brighten the sky.  The refusal holds without an
    opacity too, so the method has one domain whatever the configuration.
    """
    term = _term(zenith_opacity=zenith_opacity)
    with pytest.raises(
        ValueError,
        match="TroposphereJones.opacity_attenuation is defined only above the",
    ):
        _attenuation(term, _directions(np.array([30.0, alt_deg])))


def test_the_refusal_names_the_first_offending_elevation() -> None:
    """In a batch with several bad directions the message names the first."""
    directions = _directions(np.array([30.0, -0.1, 60.0, -0.2]))
    altitudes = np.asarray(directions.alt_rad, dtype=np.float64)
    first, second = float(altitudes[1]), float(altitudes[3])
    calls = (
        lambda: niell_mapping_function(
            altitudes, component="hydrostatic", latitude_deg=45.0
        ),
        lambda: simple_mapping_function(altitudes),
        lambda: _attenuation(_term(zenith_opacity=0.1), directions),
    )
    for call in calls:
        with pytest.raises(ValueError) as caught:
            call()
        message = str(caught.value)
        assert f"alt_rad={first!r} " in message
        assert repr(second) not in message


# ---------------------------------------------------------------------------
# Just above the horizon, and past the zenith
# ---------------------------------------------------------------------------

#: The largest finite float64, from the interpreter rather than the module.
_FLOAT64_MAX = sys.float_info.max
#: Niell evaluated in 40-digit ``mpmath`` from the printed coefficients.
_MP, _REFERENCE_HYDROSTATIC, _REFERENCE_WET = niell_reference.mpmath_reference(40)
#: An elevation where ``1 / sin(el)``, 1e310, has no float64 value.
_GRAZING_RAD = 1e-310


def _reference_t_phase(mapping: object, *, zenith_m: float) -> object:
    """``2 pi nu ZHD m / c`` at the term's test frequency, in 40 digits."""
    mp = _MP
    return (2 * mp.pi * mp.mpf(1.5e8) * mp.mpf(zenith_m) * mp.mpf(mapping)) / mp.mpf(
        C_LIGHT
    )


@pytest.mark.parametrize(
    ("alt_rad", "height_m"),
    [(1e-309, 1.0), (_GRAZING_RAD, 1.0), (_GRAZING_RAD, -1.0), (2e-309, 100.0)],
)
def test_a_representable_height_correction_is_returned_just_above_the_horizon(
    alt_rad: float, height_m: float
) -> None:
    """``1 / sin(el)`` overflows below about 5.6e-309 rad; ``H / sin(el)`` need not.

    At 1 m and 1e-309 rad the hydrostatic function is 1.0e306, a finite
    float64, but the height correction was formed as ``(1 / sin(el) - f_ht)
    H_km`` and came back as ``inf``.  The oracle is the 40-digit evaluation of
    Niell's printed coefficients at the same double.
    """
    assert 1 / _MP.sin(_MP.mpf(alt_rad)) > _FLOAT64_MAX
    expected = float(_REFERENCE_HYDROSTATIC(alt_rad, 45.0, 28.0, height_m))
    assert math.isfinite(expected)

    value = float(
        niell_mapping_function(
            alt_rad,
            component="hydrostatic",
            latitude_deg=45.0,
            height_m=height_m,
            day_of_year=28.0,
        )
    )

    assert abs(value - expected) <= 4.0 * _EPSILON * abs(expected)


@pytest.mark.parametrize("alt_rad", [5e-324, _GRAZING_RAD, 5.5e-309])
def test_a_mapping_beyond_the_float64_range_is_refused_by_name(alt_rad: float) -> None:
    """No float64 holds the value, so the function says so instead of ``inf``.

    The 40-digit values exceed the largest float64; the refusal names the
    function, the elevation and the diverging part.  The continued fractions
    without a height correction stay finite down to the horizon, and the first
    representable flat value, just above 5.6e-309 rad, is returned.
    """
    sine = _MP.sin(_MP.mpf(alt_rad))
    assert 1 / sine > _FLOAT64_MAX
    assert _REFERENCE_HYDROSTATIC(alt_rad, 45.0, 28.0, 1073.0) > _FLOAT64_MAX

    with pytest.raises(OverflowError, match="has no float64 value") as flat:
        simple_mapping_function(alt_rad)
    assert f"simple_mapping_function at alt_rad={alt_rad!r} " in str(flat.value)
    assert "1 / sin(el) diverges" in str(flat.value)
    with pytest.raises(OverflowError, match="has no float64 value") as height:
        niell_mapping_function(
            np.array([0.5, alt_rad]),
            component="hydrostatic",
            latitude_deg=45.0,
            height_m=1073.0,
            day_of_year=28.0,
        )
    assert f"niell_mapping_function at alt_rad={alt_rad!r} " in str(height.value)
    assert "height correction" in str(height.value)

    for component, reference in (
        ("hydrostatic", _REFERENCE_HYDROSTATIC(alt_rad, 45.0, 28.0, 0.0)),
        ("wet", _REFERENCE_WET(alt_rad, 45.0)),
    ):
        value = float(
            niell_mapping_function(
                alt_rad, component=component, latitude_deg=45.0, day_of_year=28.0
            )
        )
        assert abs(value - float(reference)) <= 4.0 * _EPSILON * float(reference)
    first_representable = 5.6e-309
    assert float(simple_mapping_function(first_representable)) == pytest.approx(
        float(1 / _MP.sin(_MP.mpf(first_representable))), rel=2.0 * _EPSILON
    )


@pytest.mark.parametrize("mapping_function", ["niell", "simple"])
@pytest.mark.parametrize(("hydrostatic_m", "wet_m"), [(2.3, 0.1), (0.0, 0.0)])
def test_t_is_zero_where_the_opacity_rounds_it_to_zero_at_the_horizon(
    mapping_function: str, hydrostatic_m: float, wet_m: float
) -> None:
    """An opaque grazing path gives the correctly rounded matrix, ``0``.

    ``|T| = exp(-tau_0 / (2 sin el))`` is below the smallest subnormal, 2**-1075,
    at 1e-310 rad, so ``T`` rounds to zero whatever its phase.  The delay there
    has no float64 phase (or, with no zenith delay, is zero), which used to
    reach the finiteness check as a ``nan`` reported as a defect in the term.
    """
    mp = _MP
    assert mp.exp(-mp.mpf(0.1) / 2 / mp.sin(mp.mpf(_GRAZING_RAD))) < mp.mpf(2) ** -1075
    term = _term(
        hydrostatic_m=hydrostatic_m,
        wet_m=wet_m,
        mapping_function=mapping_function,
        zenith_opacity=0.1,
    )

    block = _evaluate(term, _directions_rad(np.array([_GRAZING_RAD, math.pi / 6])))

    assert np.all(block[0] == 0.0)
    # At 30 degrees the opacity rides the configured hydrostatic mapping (the
    # mapping itself is pinned against the extended-precision grid below).
    hydrostatic, _ = term.mapping_factors(
        np.array([math.pi / 6]), antenna_idx=0, time_mjd=_TIME_MJD
    )
    assert abs(complex(block[1, 0, 0])) == pytest.approx(
        math.exp(-0.05 * float(hydrostatic[0])), rel=1e-14
    )


def test_a_zero_zenith_delay_contributes_nothing_at_the_horizon() -> None:
    """``0 * inf`` is not a delay: an absent hydrostatic component adds zero.

    With only a wet delay, ``T`` at 1e-310 rad is the wet phase, from a wet
    mapping that stays finite (57.14 at 45 degrees north); the hydrostatic
    mapping at 1073 m, whose height correction overflows there, has a zero
    coefficient and is not evaluated.
    """
    term = TroposphereJones(
        zenith_hydrostatic_delay_m=np.zeros(1),
        zenith_wet_delay_m=np.full(1, 0.1),
        mapping_function="niell",
        latitude_deg=45.0,
        orthometric_heights_m=np.array([1073.0]),
        opacity=None,
        minimum_elevation_deg=0.0,
    )
    phase = _reference_t_phase(_REFERENCE_WET(_GRAZING_RAD, 45.0), zenith_m=0.1)
    expected = complex(_MP.cos(phase), -_MP.sin(phase))

    block = _evaluate(term, _directions_rad(np.array([_GRAZING_RAD])))

    assert abs(complex(block[0, 0, 0]) - expected) <= 1e-13
    assert complex(block[0, 0, 1]) == 0.0


@pytest.mark.parametrize("mapping_function", ["niell", "simple"])
@pytest.mark.parametrize("zenith_opacity", [None, 1e-320])
def test_t_names_a_delay_phase_beyond_the_float64_range(
    mapping_function: str, zenith_opacity: float | None
) -> None:
    """Where no float64 holds the phase and the matrix is not zero, ``T`` says so.

    At 1e-310 rad the phase ``2 pi nu ZHD m / c`` is beyond 1e310 for either
    mapping, and an opacity of 1e-320 attenuates by ``exp(-5e-11)``, not to
    zero.  The refusal names the phase and the diverging mapping, instead of
    the finiteness check calling the ``nan`` a defect in the term.  The delay
    itself, about 8e301 s, still has a float64 value, and ``delay_s`` returns
    it.
    """
    mp = _MP
    sine = mp.sin(mp.mpf(_GRAZING_RAD))
    assert _reference_t_phase(1 / sine, zenith_m=2.3) > _FLOAT64_MAX
    if zenith_opacity is not None:
        assert mp.exp(-mp.mpf(zenith_opacity) / 2 / sine) > mp.mpf("0.99")
    term = _term(mapping_function=mapping_function, zenith_opacity=zenith_opacity)
    directions = _directions_rad(np.array([math.pi / 6, _GRAZING_RAD]))

    cause = (
        "1 / sin(el) diverges"
        if mapping_function == "simple"
        else ("height correction (1 / sin(el) - f_ht) H_km diverges")
    )
    with pytest.raises(
        OverflowError, match="the delay phase 2 pi nu tau has no float64 value"
    ) as caught:
        _evaluate(term, directions)
    assert f"TroposphereJones.compute_jones_batch at alt_rad={_GRAZING_RAD!r} " in str(
        caught.value
    )
    assert cause in str(caught.value)

    delay = term.delay_s(0, _directions_rad(np.array([_GRAZING_RAD])), _TIME_MJD)
    if mapping_function == "simple":
        mapping_h = mapping_w = 1 / sine
    else:
        # The day of year moves the finite part of the mapping by O(1) against
        # a 1e310 total, far below a float64 rounding, so any day serves.
        mapping_h = _REFERENCE_HYDROSTATIC(
            _GRAZING_RAD, _SITE_LATITUDE_DEG, 1.0, 1051.69
        )
        mapping_w = _REFERENCE_WET(_GRAZING_RAD, _SITE_LATITUDE_DEG)
    expected = (mp.mpf(2.3) * mapping_h + mp.mpf(0.1) * mapping_w) / mp.mpf(C_LIGHT)
    assert float(delay[0]) == pytest.approx(float(expected), rel=4.0 * _EPSILON)


@pytest.mark.parametrize("mapping_function", ["niell", "simple"])
def test_a_delay_beyond_the_float64_range_is_refused_by_name(
    mapping_function: str,
) -> None:
    """Below about 4.3e-317 rad a 2.3 m zenith delay has no float64 value in seconds."""
    mp = _MP
    alt_rad = 1e-318
    assert mp.mpf(2.3) / mp.mpf(C_LIGHT) / mp.sin(mp.mpf(alt_rad)) > _FLOAT64_MAX
    term = _term(mapping_function=mapping_function)
    cause = (
        "1 / sin(el) diverges"
        if mapping_function == "simple"
        else ("height correction (1 / sin(el) - f_ht) H_km diverges")
    )

    with pytest.raises(OverflowError, match="the slant delay has no float64") as caught:
        term.delay_s(0, _directions_rad(np.array([alt_rad])), _TIME_MJD)
    assert f"TroposphereJones.delay_s at alt_rad={alt_rad!r} " in str(caught.value)
    assert cause in str(caught.value)


@pytest.mark.parametrize("zenith_opacity", [1e-320, 1e-310])
def test_the_opacity_keeps_its_half_where_the_airmass_overflows(
    zenith_opacity: float,
) -> None:
    """``exp(-(tau_0 / 2) / sin el)`` past the airmass overflow, not ``0``.

    At 1e-310 rad the airmass ``1 / sin el`` has no float64 value, but for a
    small enough ``tau_0`` the exponent does: ``exp(-5e-11)`` for 1e-320 and
    ``exp(-0.5)`` for 1e-310.  The oracle is the 40-digit value at the same
    doubles; the subnormal ``tau_0`` carries about 44 bits, so the tolerance
    is 1e-12.
    """
    mp = _MP
    expected = mp.exp(-(mp.mpf(zenith_opacity) / 2) / mp.sin(mp.mpf(_GRAZING_RAD)))
    term = _term(mapping_function="simple", zenith_opacity=zenith_opacity)

    factor = _attenuation(term, _directions_rad(np.array([_GRAZING_RAD])))

    assert float(factor[0]) == pytest.approx(float(expected), rel=1e-12)


@pytest.mark.parametrize("frequency_hz", [math.inf, math.nan])
def test_t_refuses_a_frequency_that_is_not_finite(frequency_hz: float) -> None:
    """A non-finite frequency is the caller's error, not a horizon overflow."""
    term = _term(zenith_opacity=0.1)
    with pytest.raises(ValueError, match="needs a finite frequency_hz"):
        _evaluate(term, _directions(np.array([28.6])), frequency_hz=frequency_hz)


def _past_the_zenith_rad() -> list[float]:
    """Elevations between 90 and 180 degrees, ending one double short of ``pi``."""
    reflected = [math.radians(180.0 - e) for e in niell_reference.ELEVATIONS_DEG[1:]]
    return [
        float(np.nextafter(math.pi / 2, 4.0)),
        math.radians(100.0),
        *reflected,
        math.radians(179.0),
        float(np.nextafter(math.pi, 0.0)),
    ]


@pytest.mark.parametrize("height_m", [0.0, 1073.0])
def test_an_elevation_past_the_zenith_is_mapped_through_its_sine(
    height_m: float,
) -> None:
    """``pi - el`` above the horizon on the far azimuth: the same slant path.

    An over-the-top mount reports elevations past 90 degrees; both mapping
    functions depend on the elevation only through ``sin(el)``, so they are
    accepted and held to the 40-digit evaluation at the same double.  This pins
    retained behaviour: the accepted range was already ``0 < alt_rad < pi``.
    """
    elevations = _past_the_zenith_rad()
    hydrostatic = niell_mapping_function(
        np.array(elevations),
        component="hydrostatic",
        latitude_deg=-30.7,
        height_m=height_m,
        day_of_year=210.625,
    )
    wet = niell_mapping_function(
        np.array(elevations), component="wet", latitude_deg=-30.7
    )
    flat = simple_mapping_function(np.array(elevations))
    for index, elevation in enumerate(elevations):
        sine = _MP.sin(_MP.mpf(elevation))
        checks = (
            (
                hydrostatic[index],
                _REFERENCE_HYDROSTATIC(elevation, -30.7, 210.625, height_m),
                height_m,
            ),
            (wet[index], _REFERENCE_WET(elevation, -30.7), 0.0),
            (flat[index], 1 / sine, 0.0),
        )
        for value, reference, height in checks:
            assert abs(float(value) - float(reference)) <= _float64_floor(
                float(reference), height_m=height, elevation_rad=elevation
            ), (math.degrees(elevation), float(value), float(reference))


def test_an_unknown_component_is_rejected() -> None:
    with pytest.raises(ValueError, match="hydrostatic"):
        niell_mapping_function(
            np.radians(45.0),
            component="dry",  # type: ignore[arg-type]
            latitude_deg=45.0,
        )


# ---------------------------------------------------------------------------
# The matrix: shape, scalarity, the delay, and its sign
# ---------------------------------------------------------------------------


def test_the_batch_has_one_matrix_per_direction() -> None:
    """``T`` is direction-dependent through the elevation."""
    term = _term()
    block = _evaluate(term, _directions(np.linspace(15.0, 85.0, 6)))

    assert block.shape == (6, 2, 2)
    assert term.is_direction_dependent is True


@pytest.mark.parametrize("opacity", [None, 0.0, 0.3])
@pytest.mark.parametrize("mapping_function", ["simple", "niell"])
def test_t_is_scalar_for_every_swept_parameter(
    opacity: float | None, mapping_function: str
) -> None:
    """Both factors are scalars times the identity.

    Asserted exactly -- the off-diagonals are zero and the two diagonal entries
    are the same object -- rather than to a tolerance, because a scalar that is
    only nearly scalar would not commute and the whole simplification would be
    an approximation nobody declared.
    """
    term = _term(mapping_function=mapping_function, zenith_opacity=opacity)
    block = _evaluate(term, _directions(np.array([12.0, 47.0, 88.0])))

    assert term.is_scalar() is True
    assert term.is_diagonal() is True
    for matrix in block:
        assert matrix[0, 1] == 0.0
        assert matrix[1, 0] == 0.0
        assert matrix[0, 0] == matrix[1, 1]


def test_the_delay_is_the_transcribed_closed_form() -> None:
    """``tau = (ZHD m_h + ZWD m_w) / c``, with the mapping factors written out."""
    term = _term(hydrostatic_m=2.31, wet_m=0.12, mapping_function="simple")
    directions = _directions(np.array([20.0, 60.0]))

    delay = term.delay_s(0, directions, _TIME_MJD)

    expected = (
        2.31 * simple_mapping_function(directions.alt_rad)
        + 0.12 * simple_mapping_function(directions.alt_rad)
    ) / SPEED_OF_LIGHT_M_PER_S
    np.testing.assert_allclose(delay, expected, rtol=1e-15, atol=0.0)
    # About 7-8 nanoseconds at zenith, tens at low elevation: the scale of a real
    # troposphere rather than an arbitrary number.
    assert 7.0e-9 < float(np.min(delay)) < 3.0e-8


def test_a_positive_delay_produces_a_negative_phase() -> None:
    """On ``T``: ``exp(-2 pi i nu tau)`` for a positive ``tau``."""
    term = _term(hydrostatic_m=2.3, wet_m=0.1, zenith_opacity=None)
    directions = _directions(np.array([35.0]))
    frequency = 1.5e8

    matrix = _evaluate(term, directions, frequency_hz=frequency)[0]

    delay = float(term.delay_s(0, directions, _TIME_MJD)[0])
    assert delay > 0.0
    assert np.angle(matrix[0, 0]) == pytest.approx(
        float(np.angle(np.exp(-2j * np.pi * frequency * delay))), abs=1e-12
    )
    assert matrix[0, 0] == pytest.approx(
        complex(np.exp(-2j * np.pi * frequency * delay)), abs=1e-14
    )


def test_the_delay_phase_is_exactly_linear_in_frequency() -> None:
    """Non-dispersive, which is what distinguishes ``T`` from ``Z``.

    The unwrapped phase divided by frequency is constant to 1e-12 across a 6:1
    band, which is a statement about the *model* and not about the numbers: the
    excess path of the neutral atmosphere does not depend on frequency.
    """
    term = _term(hydrostatic_m=2.3, wet_m=0.1)
    directions = _directions(np.array([40.0]))
    frequencies = np.linspace(5.0e7, 3.0e8, 10)
    delay = float(term.delay_s(0, directions, _TIME_MJD)[0])

    slopes = []
    for frequency in frequencies:
        matrix = _evaluate(term, directions, frequency_hz=float(frequency))[0]
        # Reconstruct the unwrapped phase from the known delay rather than from
        # the principal branch, which would wrap many times over this band.
        phase = -2.0 * np.pi * float(frequency) * delay
        assert matrix[0, 0] == pytest.approx(complex(np.exp(1j * phase)), abs=1e-12)
        slopes.append(phase / float(frequency))

    assert np.std(slopes) / abs(np.mean(slopes)) < 1e-12


def test_the_three_delay_like_terms_are_distinguishable() -> None:
    """``Kd``, ``T`` and ``Z``, separated on both of their axes at once.

    ``Kd`` and ``T`` are both linear in frequency and ``Z`` is not; ``T`` and
    ``Z`` both vary with direction and ``Kd`` does not.  Two axes, three terms,
    no pair sharing both cells -- which is why the three exist separately rather
    than as one configurable delay.
    """
    from radiosim.core.jones.delay import DelayJones
    from radiosim.core.jones.ionosphere import IonosphereJones, ResolvedTecModel

    directions = _directions(np.array([25.0, 75.0]))
    low, high = 1.0e8, 2.0e8

    troposphere = _term(hydrostatic_m=2.3, wet_m=0.1)
    instrumental = DelayJones(
        delays_s=np.full((2, 2), 5.0e-9), reference_frequency_hz=0.0
    )
    ionosphere = IonosphereJones(
        tec_model=ResolvedTecModel(vertical_tec_tecu=20.0),
        antenna_positions_enu_m=np.zeros((2, 3)),
        shell_height_m=350_000.0,
        rotation_measures_rad_m2=np.zeros(2),
        minimum_elevation_deg=0.0,
    )

    tropospheric_phase = np.array(
        [
            -2.0 * np.pi * frequency * troposphere.delay_s(0, directions, _TIME_MJD)
            for frequency in (low, high)
        ]
    )
    instrumental_phase = np.array(
        [-2.0 * np.pi * frequency * 5.0e-9 for frequency in (low, high)]
    )
    ionospheric_phase = np.array(
        [
            ionosphere.dispersive_phase_rad(0, directions, frequency)
            for frequency in (low, high)
        ]
    )

    # Axis 1 -- frequency.  Doubling the frequency doubles T's and Kd's phase
    # and halves Z's.
    assert np.allclose(tropospheric_phase[1] / tropospheric_phase[0], 2.0, rtol=1e-12)
    assert instrumental_phase[1] / instrumental_phase[0] == pytest.approx(
        2.0, rel=1e-12
    )
    assert np.allclose(ionospheric_phase[1] / ionospheric_phase[0], 0.5, rtol=1e-12)

    # Axis 2 -- direction.  T and Z differ between the two elevations; Kd cannot.
    assert abs(tropospheric_phase[0][0] - tropospheric_phase[0][1]) > 1e-3
    assert abs(ionospheric_phase[0][0] - ionospheric_phase[0][1]) > 1e-3
    assert instrumental_phase[0].shape == ()

    assert troposphere.is_direction_dependent is True
    assert ionosphere.is_direction_dependent is True
    assert instrumental.is_direction_dependent is False


# ---------------------------------------------------------------------------
# The opacity, and the unitarity flag it falsifies
# ---------------------------------------------------------------------------


def test_the_opacity_is_a_voltage_factor_of_half_the_power_opacity() -> None:
    """The opacity factor, on the terms themselves.

    ``T`` is a voltage matrix and ``tau_0`` is defined on power, so each antenna
    contributes ``exp(-tau_0 / 2)`` at zenith and the visibility of a baseline of
    two identical antennas is scaled by exactly ``exp(-tau_0)``.  The factor of
    two is the single easiest sign-class error in this term, and this is the test
    that would catch it.
    """
    zenith_opacity = 0.4
    term = _term(hydrostatic_m=0.0, wet_m=0.0, zenith_opacity=zenith_opacity)
    zenith = _directions(np.array([90.0]))

    matrix = _evaluate(term, zenith)[0]

    voltage = abs(complex(matrix[0, 0]))
    assert voltage == pytest.approx(math.exp(-0.5 * zenith_opacity), rel=1e-14)
    # The baseline product -- what a visibility is actually scaled by.
    assert voltage * voltage == pytest.approx(math.exp(-zenith_opacity), rel=1e-14)


def test_the_opacity_follows_the_airmass_towards_the_horizon() -> None:
    """``exp(-tau_0 / (2 sin el))``: more atmosphere, more absorption."""
    term = _term(
        hydrostatic_m=0.0, wet_m=0.0, mapping_function="simple", zenith_opacity=0.25
    )
    directions = _directions(np.array([10.0, 30.0, 90.0]))

    attenuation = _attenuation(term, directions)

    expected = np.exp(-0.5 * 0.25 / np.sin(directions.alt_rad))
    np.testing.assert_allclose(attenuation, expected, rtol=1e-15, atol=0.0)
    assert attenuation[0] < attenuation[1] < attenuation[2] < 1.0


def test_t_is_unitary_exactly_when_the_opacity_is_disabled() -> None:
    """Both directions of the flag check for the flag that separates ``T`` from ``Z``."""
    directions = _directions(np.array([20.0, 70.0]))

    transparent = _term(zenith_opacity=None)
    assert transparent.is_unitary() is True
    for matrix in _evaluate(transparent, directions):
        np.testing.assert_allclose(
            matrix @ matrix.conj().T, np.eye(2), rtol=0.0, atol=1e-14
        )

    absorbing = _term(zenith_opacity=0.5)
    assert absorbing.is_unitary() is False
    for matrix in _evaluate(absorbing, directions):
        product = matrix @ matrix.conj().T
        assert float(np.real(product[0, 0])) < 0.999

    # A configured zero opacity really is transparent, and says so.
    assert _term(zenith_opacity=0.0).is_unitary() is True


def test_the_frequency_dependence_flag_tracks_the_resolved_delay() -> None:
    """Opacity alone is achromatic in RadioSim's model, and the flag says so."""
    assert _term(hydrostatic_m=2.3, wet_m=0.0).is_frequency_dependent is True
    assert (
        _term(hydrostatic_m=0.0, wet_m=0.0, zenith_opacity=0.2).is_frequency_dependent
        is False
    )


def test_a_transparent_atmosphere_with_no_delay_is_the_identity() -> None:
    """The identity condition, computed from the resolved numbers."""
    empty = _term(hydrostatic_m=0.0, wet_m=0.0, zenith_opacity=None)
    assert empty.is_identity() is True
    for matrix in _evaluate(empty, _directions(np.array([30.0, 70.0]))):
        np.testing.assert_allclose(matrix, np.eye(2), rtol=0.0, atol=0.0)

    assert _term(hydrostatic_m=0.0, wet_m=1e-6).is_identity() is False
    assert (
        _term(hydrostatic_m=0.0, wet_m=0.0, zenith_opacity=1e-6).is_identity() is False
    )
    assert _term(hydrostatic_m=0.0, wet_m=0.0, zenith_opacity=0.0).is_identity() is True


# ---------------------------------------------------------------------------
# The low-elevation guard
# ---------------------------------------------------------------------------


def test_a_direction_below_the_minimum_elevation_is_rejected_with_r13() -> None:
    """The low-elevation guard's message, verbatim.

    Both mapping functions grow without bound as ``el -> 0``.  RadioSim refuses
    rather than writing an unbounded delay into a visibility, and the message
    names the two things a user can change.
    """
    term = _term(minimum_elevation_deg=5.0)

    with pytest.raises(InvalidJonesConfigError) as caught:
        _evaluate(term, _directions(np.array([60.0, 2.0])))

    assert str(caught.value) == (
        "jones.T.minimum_elevation_deg=5.0 excludes no direction, but the mapping "
        "function diverges below 5.0 deg; raise the minimum elevation or the "
        "horizon mask."
    )


def test_a_field_entirely_above_the_minimum_elevation_is_evaluated() -> None:
    term = _term(minimum_elevation_deg=5.0)

    block = _evaluate(term, _directions(np.array([5.0, 45.0, 89.0])))

    assert np.all(np.isfinite(block))


# ---------------------------------------------------------------------------
# Constructor validation and the record
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"mapping_function": "vienna"}, "mapping_function must be one of"),
        ({"zenith_opacity": -0.1}, "a negative opacity would amplify"),
        (
            {"minimum_elevation_deg": 91.0},
            r"minimum_elevation_deg must be in \[0, 90\)",
        ),
    ],
)
def test_the_constructor_rejects_an_impossible_atmosphere(kwargs, match: str) -> None:
    """The constructor is reachable from library code that never sees a document."""
    with pytest.raises(ValueError, match=match):
        _term(**kwargs)


def test_the_zenith_delays_must_have_one_entry_per_antenna_row() -> None:
    with pytest.raises(ValueError, match="one entry per"):
        TroposphereJones(
            zenith_hydrostatic_delay_m=np.full(2, 2.3),
            zenith_wet_delay_m=np.full(3, 0.1),
            mapping_function="niell",
            latitude_deg=_SITE_LATITUDE_DEG,
            orthometric_heights_m=_SITE_HEIGHTS_M,
            opacity=None,
            minimum_elevation_deg=0.0,
        )


def test_the_resolved_atmosphere_is_in_the_terms_own_record() -> None:
    term = _term(hydrostatic_m=2.25, wet_m=0.08, zenith_opacity=0.03)

    config = term.get_config()

    assert config["name"] == "T"
    assert config["term_status"] == "implemented"
    assert config["mapping_function"] == "niell"
    assert config["opacity"] == {
        "model": "per_channel",
        "frequencies_hz": [_FREQUENCY_HZ],
        "hydrostatic_zenith_opacity": [[0.03], [0.03]],
        "wet_zenith_opacity": [[0.0], [0.0]],
    }
    assert config["orthometric_heights_m"] == [1051.69, 1051.69]
    assert config["zenith_hydrostatic_delay_m"] == [2.25, 2.25]


def test_niell_needs_the_heights_and_simple_reads_none() -> None:
    """The Niell height correction cannot run on a height nobody gave."""
    common = {
        "zenith_hydrostatic_delay_m": np.full(2, 2.3),
        "zenith_wet_delay_m": np.full(2, 0.1),
        "latitude_deg": _SITE_LATITUDE_DEG,
        "orthometric_heights_m": None,
        "opacity": None,
        "minimum_elevation_deg": 0.0,
    }
    with pytest.raises(ValueError, match="needs orthometric_heights_m"):
        TroposphereJones(mapping_function="niell", **common)
    simple = TroposphereJones(mapping_function="simple", **common)
    assert simple.orthometric_heights_m is None
    assert np.all(np.isfinite(_evaluate(simple, _directions([20.0, 60.0]))))


def test_the_opacity_table_refuses_a_channel_at_another_frequency() -> None:
    """A lookup cannot quietly read the wrong channel's opacity."""
    term = _term(zenith_opacity=0.1)
    with pytest.raises(ValueError, match="not 150000001.0 Hz"):
        _evaluate(term, _directions([45.0]), frequency_hz=_FREQUENCY_HZ + 1.0)


# ---------------------------------------------------------------------------
# Through the solver
# ---------------------------------------------------------------------------


def _cube(
    tmp_path, jones, *, polarized: bool = True, **section_overrides
) -> np.ndarray:
    from radiosim.core.visibility import calculate_visibility
    from tests.characterization.test_tier6_current_behavior import (
        WORKLOAD_LOCATION,
        WORKLOAD_TIME_GRID,
        _workload_point_sources,
    )
    from tests.unit.test_core.test_jones_resolution import (
        solver_components_with_jones,
    )

    instrument, beam_system, receptors, jones_terms, frequencies = (
        solver_components_with_jones(tmp_path, jones, **section_overrides)
    )
    return np.asarray(
        calculate_visibility(
            instrument=instrument,
            beam_system=beam_system,
            source_arrays=_workload_point_sources(polarized=polarized, gaussian=False),
            location=WORKLOAD_LOCATION,
            time_grid=WORKLOAD_TIME_GRID,
            frequencies=frequencies,
            backend=_BACKEND,
            receptors=receptors,
            jones_terms=jones_terms,
        )
    )


#: Surface weather for the solver-level tests: standard sea-level pressure and
#: temperature, dry air, the standard-atmosphere lapse.
_SURFACE_METEOROLOGY: dict[str, object] = {
    "pressure_hpa": 1013.25,
    "temperature_k": 288.15,
    "relative_humidity_percent": 0.0,
    "saturation_vapour_pressure": "itu_r_p453_water",
    "temperature_lapse_rate_k_per_km": 6.5,
}

_SOLVER_DELAY_ONLY: dict[str, dict] = {
    "T": {
        "zenith_delay": {
            "kind": "saastamoinen",
            "wet_model": "explicit",
            "zenith_wet_delay_m": 0.2,
        },
        "surface_meteorology": _SURFACE_METEOROLOGY,
        "geoid_undulation_m": 0.0,
        "mapping_function": "niell",
        "antenna_geometry": "array_reference",
        "array_reference_tolerance": {"slant_delay_m": 1e-3},
        "minimum_elevation_deg": 0.0,
    }
}


def _sloped_layout(tmp_path) -> dict:
    """Return an ``instrument`` override whose two antennas differ in height.

    The shipped fixture's antennas share one ``U``, so their Saastamoinen zenith
    delays are identical and the tropospheric phase cancels exactly (see
    :func:`test_a_common_delay_cancels_on_a_flat_homogeneous_array`).  A real
    array on a slope does not have that symmetry, and this is the smallest
    instrument that breaks it.
    """
    layout = tmp_path / "sloped.txt"
    layout.write_text(
        "Name Number BeamID E N U Diameter\n"
        "ANT0 0 0 0.0 0.0 0.0 14.0\n"
        "ANT1 1 0 60.0 0.0 900.0 14.0\n"
    )
    return {"instrument": {"source": {"path": str(layout)}}}


def test_a_configured_troposphere_changes_the_visibilities(tmp_path) -> None:
    """A real atmosphere is not the same run as none.

    Both of ``T``'s halves are exercised, because they reach a visibility by
    different routes: the opacity attenuates each antenna's voltage and survives
    on any array, while the delay is a scalar phase and survives only where the
    two antennas' delays differ -- here, because they sit 900 m apart in height.
    """
    absorbing_clean = _cube(tmp_path, None)
    absorbing = _cube(
        tmp_path,
        {
            "T": {
                "mapping_function": "niell",
                "geoid_undulation_m": 0.0,
                "zenith_delay": {"kind": "explicit"},
                "antenna_geometry": "array_reference",
                "array_reference_tolerance": {
                    "slant_delay_m": 1e-3,
                    "slant_opacity": 1e-3,
                },
                "minimum_elevation_deg": 0.0,
                "opacity": {
                    "model": "per_channel",
                    "zenith_opacity": [0.3, 0.3, 0.3],
                    "mapping_component": "hydrostatic",
                },
            }
        },
    )
    assert (
        float(np.max(np.abs(absorbing - absorbing_clean)))
        / float(np.max(np.abs(absorbing_clean)))
        > 1e-10
    )

    sloped = _sloped_layout(tmp_path)
    delay_clean = _cube(tmp_path, None, **sloped)
    delayed = _cube(tmp_path, _SOLVER_DELAY_ONLY, **sloped)
    assert (
        float(np.max(np.abs(delayed - delay_clean)))
        / float(np.max(np.abs(delay_clean)))
        > 1e-10
    )


def test_a_common_delay_cancels_on_a_flat_homogeneous_array(tmp_path) -> None:
    """A delay both antennas share changes no visibility at all -- exactly.

    ``T``'s delay is a scalar, so on an array whose antennas resolve to the same
    zenith delay it enters the RIME as ``e^{i phi} C_s e^{-i phi} = C_s``, per
    source and therefore per baseline.  An interferometer measures the
    *differential* delay; that is a statement about interferometry rather than
    about this implementation, and it is asserted exactly (``< 1e-14``) so that
    an implementation which accidentally made the delay antenna-dependent would
    fail here loudly rather than pass a loose bound.

    The delay here is written out, so both antennas carry the same one.  A
    Saastamoinen delay would not cancel exactly even on this flat fixture: each
    antenna is read at its own ellipsoidal height, and 14 m along the tangent
    plane is 1.5e-5 m above the ellipsoid, a lower pressure and a shorter dry
    delay.  A turbulent screen is out of scope.
    """
    clean = _cube(tmp_path, None)
    delayed = _cube(
        tmp_path,
        {
            "T": {
                "zenith_delay": {
                    "kind": "explicit",
                    "zenith_hydrostatic_delay_m": 2.3,
                    "zenith_wet_delay_m": 0.2,
                },
                "mapping_function": "simple",
                "antenna_geometry": "array_reference",
                "array_reference_tolerance": {"slant_delay_m": 1e-3},
                "minimum_elevation_deg": 0.0,
            }
        },
    )

    assert float(np.max(np.abs(delayed - clean))) / float(np.max(np.abs(clean))) < 1e-14


def test_the_two_mapping_functions_are_different_runs(tmp_path) -> None:
    """``mapping_function`` is a real choice, not a label."""
    sloped = _sloped_layout(tmp_path)
    niell = _cube(tmp_path, _SOLVER_DELAY_ONLY, **sloped)
    simple = _cube(
        tmp_path,
        {"T": {**_SOLVER_DELAY_ONLY["T"], "mapping_function": "simple"}},
        **sloped,
    )

    difference = np.max(np.abs(simple - niell)) / np.max(np.abs(niell))
    assert float(difference) > 1e-10


def test_the_opacity_scales_the_visibility_by_exp_minus_tau(tmp_path) -> None:
    """The opacity factor, end to end, on a real baseline of two identical antennas.

    With no delay configured ``T`` is a pure real attenuation, and the shipped
    fixture's two antennas are identical -- so every source's contribution is
    scaled by the product of the two antennas' voltage factors, which is the
    *power* factor ``exp(-tau_0 / sin el)``.  The sources are not exactly at
    zenith, so the assertion brackets the ratio between the zenith value
    ``exp(-tau_0)`` and the value at 30 degrees elevation, ``exp(-2 tau_0)``:
    the factor of two this term exists to get right is what puts it between
    them rather than at ``exp(-tau_0 / 2)``.
    """
    zenith_opacity = 0.3
    clean = _cube(tmp_path, None, polarized=False)
    attenuated = _cube(
        tmp_path,
        {
            "T": {
                "zenith_delay": {"kind": "explicit"},
                "mapping_function": "simple",
                "antenna_geometry": "array_reference",
                "array_reference_tolerance": {
                    "slant_delay_m": 1e-3,
                    "slant_opacity": 1e-3,
                },
                "minimum_elevation_deg": 0.0,
                "opacity": {
                    "model": "per_channel",
                    "zenith_opacity": [zenith_opacity] * 3,
                    "mapping_component": "hydrostatic",
                },
            }
        },
        polarized=False,
    )

    nonzero = np.abs(clean) > 1e-12 * float(np.max(np.abs(clean)))
    ratios = np.abs(attenuated[nonzero]) / np.abs(clean[nonzero])
    assert float(np.max(ratios)) <= math.exp(-zenith_opacity) + 1e-12
    assert float(np.min(ratios)) > math.exp(-2.0 * zenith_opacity)
    # Half the opacity -- the voltage convention taken as if it were the power
    # one -- would land the whole cube above this bound.
    assert float(np.max(ratios)) < math.exp(-0.5 * zenith_opacity)


# ---------------------------------------------------------------------------
# Against reference values that do not come from this module
# ---------------------------------------------------------------------------
#
# ``tests/fixtures/niell_reference.py`` holds the Niell functions evaluated in
# 40-digit arithmetic from the published equations and a hand transcription of
# the coefficient tables, and cross-checked against RTKLIB's ``nmf()``; its
# docstring states the provenance in full.  Nothing in it imports RadioSim.

_EPSILON = float(np.finfo(np.float64).eps)


def _float64_floor(reference: float, *, height_m: float, elevation_rad: float) -> float:
    """The tolerance a float64 implementation can be held to at one point.

    The height correction is the difference of two numbers near ``1/sin E``, so
    its rounding scales with ``|H_km| / sin E`` rather than with the result.
    RTKLIB's ``nmf()`` and this module both land within ``1.34 eps (m + |H_km| /
    sin E)`` of the exact values on the fixture's grid; four is the margin.
    """
    return (
        4.0 * _EPSILON * (reference + abs(height_m) / 1000.0 / math.sin(elevation_rad))
    )


def test_the_niell_functions_match_the_extended_precision_grid() -> None:
    """Every latitude, season, height and elevation of the reference grid.

    Latitudes from pole to pole through every tabular node and the equator,
    four quarter-years from day 28 plus both ends of the year, heights from 430 m
    below sea level (the height correction is linear through zero) to 5 km,
    elevations from zenith down to 3 degrees -- held to the
    float64 floor, not to a percentage.
    """
    elevations = [math.radians(e) for e in niell_reference.ELEVATIONS_DEG]
    for (latitude, day, height), expected in niell_reference.HYDROSTATIC.items():
        computed = niell_mapping_function(
            np.array(elevations),
            component="hydrostatic",
            latitude_deg=latitude,
            height_m=height,
            day_of_year=day,
        )
        for value, reference, elevation in zip(
            computed, expected, elevations, strict=True
        ):
            assert abs(float(value) - reference) <= _float64_floor(
                reference, height_m=height, elevation_rad=elevation
            ), (latitude, day, height, math.degrees(elevation), float(value), reference)

    for latitude, expected in niell_reference.WET.items():
        computed = niell_mapping_function(
            np.array(elevations), component="wet", latitude_deg=latitude
        )
        for value, reference, elevation in zip(
            computed, expected, elevations, strict=True
        ):
            assert abs(float(value) - reference) <= _float64_floor(
                reference, height_m=0.0, elevation_rad=elevation
            ), (latitude, math.degrees(elevation), float(value), reference)


def test_the_seasonal_term_subtracts_the_amplitude() -> None:
    """Niell's ``a = a_avg - a_amp cos(2 pi (t - 28) / 365.25)``, by its value.

    At 45 degrees north on day 28, sea level, both RTKLIB's ``nmf()`` (compiled
    from ``rtkcmn.c`` unchanged apart from the day of year) and the 40-digit
    reference give the hydrostatic mapping function as 10.151761744987823 at 5
    degrees and 14.699039278358514 at 3 degrees.  With the amplitude *added*
    instead -- as Niell's eq. (5) is misprinted in JGR, and as RadioSim did
    before this was fixed -- the same points
    give 10.105662594405201 and 14.57568013539801, short by 0.0461 and 0.1234:
    106 mm and 285 mm of path on a 2.307 m zenith hydrostatic delay.
    """
    for elevation_deg, reference, added in (
        (5.0, 10.151761744987823, 10.105662594405201),
        (3.0, 14.699039278358514, 14.57568013539801),
    ):
        elevation = math.radians(elevation_deg)
        value = float(
            niell_mapping_function(
                elevation,
                component="hydrostatic",
                latitude_deg=45.0,
                height_m=0.0,
                day_of_year=28.0,
            )
        )
        assert abs(value - reference) <= _float64_floor(
            reference, height_m=0.0, elevation_rad=elevation
        )
        assert abs(value - added) > 0.04


@pytest.mark.parametrize("latitude_deg", [30.0, 37.5, 45.0, 60.0, 75.0, 89.0])
def test_the_hydrostatic_mapping_is_largest_in_winter(latitude_deg: float) -> None:
    """A colder, shallower atmosphere has a larger low-elevation mapping function.

    The ratio of slant to zenith path through a spherical shell grows as the
    shell thins relative to the Earth's radius, so the hydrostatic function
    peaks when the scale height is smallest: northern mid-winter, day 28 in
    Niell's fit, and half a year later in the south.  Asserted at the two
    solstice-like extremes for both hemispheres, at every elevation below
    zenith.
    """
    elevations = np.radians(np.array([3.0, 5.0, 10.0, 30.0, 60.0]))
    winter_day, summer_day = 28.0, 28.0 + 0.5 * 365.25

    def mapping(latitude: float, day: float) -> np.ndarray:
        return niell_mapping_function(
            elevations,
            component="hydrostatic",
            latitude_deg=latitude,
            height_m=0.0,
            day_of_year=day,
        )

    assert np.all(mapping(latitude_deg, winter_day) > mapping(latitude_deg, summer_day))
    assert np.all(
        mapping(-latitude_deg, summer_day) > mapping(-latitude_deg, winter_day)
    )


def test_the_tropics_have_no_season_and_the_equator_no_step() -> None:
    """At ``|phi| <= 15`` the amplitude is zero, so the hemispheres meet smoothly.

    The southern half-year phase shift switches on discontinuously at the
    equator, which is harmless only because no seasonal amplitude survives
    there: the two sides must agree to the last bit for every day of the year.
    """
    elevations = np.radians(np.array([3.0, 10.0, 45.0]))
    for day in np.linspace(1.0, 366.75, 23):
        values = [
            niell_mapping_function(
                elevations,
                component="hydrostatic",
                latitude_deg=latitude,
                height_m=0.0,
                day_of_year=float(day),
            )
            for latitude in (-14.0, -1e-9, 0.0, 1e-9, 14.0)
        ]
        for value in values[1:]:
            np.testing.assert_array_equal(value, values[0])


def test_the_year_boundary_steps_only_by_the_published_phase_mismatch() -> None:
    """Niell's sinusoid has a 365.25-day period on a calendar day of year.

    The day of year counts from January 0.0 and restarts at 1 on 1 January, so
    across a year boundary the phase jumps by the difference between the
    calendar year and 365.25 days: 0.75 day after a leap year and 0.25 day after
    a common one.  The mapping function may step by no more than its steepest
    seasonal slope times that mismatch -- and does step, because the definition
    really is discontinuous there.
    """
    elevation = math.radians(5.0)
    winter = niell_reference.HYDROSTATIC[(60.0, 28.0, 0.0)][3]
    summer = niell_reference.HYDROSTATIC[(60.0, 210.625, 0.0)][3]
    steepest_slope_per_day = 0.5 * (winter - summer) * 2.0 * math.pi / 365.25

    def mapping(day: float) -> float:
        return float(
            niell_mapping_function(
                elevation,
                component="hydrostatic",
                latitude_deg=60.0,
                height_m=0.0,
                day_of_year=day,
            )
        )

    # MJD 60675 is 31 December 2024 (leap year); 61040 is 31 December 2025.
    for last_day_mjd, calendar_days in ((60_675.0, 366), (61_040.0, 365)):
        before = day_of_year_from_mjd(last_day_mjd + 1.0 - 1e-9)
        after = day_of_year_from_mjd(last_day_mjd + 1.0)
        assert after == 1.0
        assert before == pytest.approx(calendar_days + 1.0, abs=1e-6)

        mismatch_days = abs(calendar_days - 365.25)
        step = abs(mapping(after) - mapping(before))
        assert 0.0 < step <= 1.01 * steepest_slope_per_day * mismatch_days


def test_the_absolute_delay_uses_the_reference_mapping_functions() -> None:
    """``TroposphereJones.delay_s`` -- the absolute delay the audit found wrong.

    At 45 degrees south and 1073 m on 28 January 2025 (MJD 60703.0, day 28, the
    southern summer), the delay must be ``(ZHD m_h + ZWD m_w) / c`` with both
    mapping factors taken from the extended-precision reference.
    """
    elevations_deg = np.array([30.0, 10.0, 5.0, 4.0, 3.0])
    reference_h = niell_reference.HYDROSTATIC[(-45.0, 28.0, 1073.0)][1:]
    reference_w = niell_reference.WET[-45.0][1:]
    term = TroposphereJones(
        zenith_hydrostatic_delay_m=np.full(2, 2.31),
        zenith_wet_delay_m=np.full(2, 0.12),
        mapping_function="niell",
        latitude_deg=-45.0,
        orthometric_heights_m=np.full(2, 1073.0),
        opacity=None,
        minimum_elevation_deg=0.0,
    )
    assert day_of_year_from_mjd(60_703.0) == 28.0

    delay = term.delay_s(1, _directions(elevations_deg), 60_703.0)

    expected = (
        2.31 * np.array(reference_h) + 0.12 * np.array(reference_w)
    ) / 299_792_458.0
    np.testing.assert_allclose(delay, expected, rtol=4e-15, atol=0.0)
