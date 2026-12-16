"""The ``T`` term's surface weather, heights and chromatic opacity.

Rows 22 and 60 of the 2026-12-11 work queue, one test (or group) per item:

* medium 9 -- the dry delay follows the pressure lapse with height;
* the wet delay from surface humidity and temperature (Saastamoinen);
* cmp-design-7 -- the opacity depends on frequency (ITU-R P.676);
* T1:jones-dde-F09 -- the opacity airmass is the configured mapping function;
* T1:jones-dde-F15 -- heights above sea level are ellipsoidal minus the geoid;
* cmp-code-29 -- each antenna's own ellipsoidal height, not site plus Up.

Oracles are independent of the code under test: the U.S. Standard Atmosphere
1976 table, Murphy & Koop (2005) for the saturation vapour pressure (itself
within 0.05 % of IAPWS over liquid water and ice), pyuvdata's ENU/ECEF/geodetic
conversions, the 40-digit Niell reference of ``tests/fixtures/niell_reference``,
and closed forms written out here from the papers.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from radiosim.core.jones import gaseous_absorption as absorption
from radiosim.core.jones.troposphere import (
    TroposphereJones,
    ZenithOpacityTable,
    pressure_at_height_hpa,
    saastamoinen_zenith_wet_delay_m,
    saturation_vapour_pressure_hpa,
    temperature_at_height_k,
)
from radiosim.core.jones_errors import InvalidJonesConfigError
from tests.fixtures import niell_reference
from tests.unit.test_core.test_jones_resolution import resolve_for, simulator_for
from tests.unit.test_jones.test_troposphere import (
    _BACKEND,
    _TIME_MJD,
    _cube,
    _directions,
)

_WEATHER: dict[str, Any] = {
    "pressure_hpa": 1013.25,
    "temperature_k": 288.15,
    "relative_humidity_percent": 60.0,
    "saturation_vapour_pressure": "itu_r_p453_water",
    "temperature_lapse_rate_k_per_km": 6.5,
}

#: Three channels inside ITU-R P.676-12 Annex 2: 1.4 GHz, 21.4 GHz (0.84 GHz
#: below the 22.235 GHz water line) and 41.4 GHz.
_GIGAHERTZ_CHANNELS: dict[str, Any] = {
    "mode": "grid",
    "starting_frequency": 1.4,
    "frequency_interval": 20.0,
    "frequency_bandwidth": 40.0,
    "channel_width": 0.001,
    "frequency_unit": "GHz",
}


def _layout(tmp_path, rows: str, name: str = "layout.txt") -> dict[str, Any]:
    path = tmp_path / name
    path.write_text("Name Number BeamID E N U Diameter\n" + rows)
    return {"instrument": {"source": {"path": str(path)}}}


def _murphy_koop_hpa(temperature_k: float, *, ice: bool) -> float:
    """Murphy & Koop (2005), QJRMS 131, 1539, eqs. (7) and (10), in hPa."""
    t = temperature_k
    if ice:
        log_pa = 9.550426 - 5723.265 / t + 3.53068 * math.log(t) - 0.00728332 * t
    else:
        log_pa = (
            54.842763
            - 6763.22 / t
            - 4.210 * math.log(t)
            + 0.000367 * t
            + math.tanh(0.0415 * (t - 218.8))
            * (53.878 - 1331.22 / t - 9.44523 * math.log(t) + 0.014025 * t)
        )
    return math.exp(log_pa) / 100.0


# ---------------------------------------------------------------------------
# Saturation vapour pressure
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("celsius", [0.0, 10.0, 20.0, 30.0, 40.0, 50.0])
def test_the_p453_water_formula_matches_an_independent_one(celsius: float) -> None:
    """P.453 eq. (9) without its enhancement factor, against Murphy & Koop.

    Measured agreement over 0-50 degrees Celsius: 4.6e-4 at worst.  The
    enhancement factor is divided out because Murphy & Koop give the pure-vapour
    value; it is checked on its own below.
    """
    temperature = celsius + 273.15
    pressure = 1013.25
    value = saturation_vapour_pressure_hpa(
        temperature_k=temperature,
        total_pressure_hpa=pressure,
        formula="itu_r_p453_water",
    )
    enhancement = 1.0 + 1e-4 * (7.2 + pressure * (0.0320 + 5.9e-6 * celsius**2))
    reference = _murphy_koop_hpa(temperature, ice=False)
    assert value / enhancement == pytest.approx(reference, rel=5e-4)


@pytest.mark.parametrize("celsius", [-80.0, -60.0, -40.0, -20.0, 0.0])
def test_the_p453_ice_formula_matches_an_independent_one(celsius: float) -> None:
    temperature = celsius + 273.15
    pressure = 700.0
    value = saturation_vapour_pressure_hpa(
        temperature_k=temperature,
        total_pressure_hpa=pressure,
        formula="itu_r_p453_ice",
    )
    enhancement = 1.0 + 1e-4 * (2.2 + pressure * (0.0383 + 6.4e-6 * celsius**2))
    reference = _murphy_koop_hpa(temperature, ice=True)
    assert value / enhancement == pytest.approx(reference, rel=7e-4)


@pytest.mark.parametrize("celsius", [-30.0, -10.0, 0.0, 20.0, 35.0])
def test_bolton_matches_an_independent_formula_to_its_stated_accuracy(
    celsius: float,
) -> None:
    """Bolton (1980) claims about 0.1 % over -30 to 35 degrees Celsius."""
    temperature = celsius + 273.15
    value = saturation_vapour_pressure_hpa(
        temperature_k=temperature, total_pressure_hpa=1000.0, formula="bolton_1980"
    )
    assert value == pytest.approx(_murphy_koop_hpa(temperature, ice=False), rel=2e-3)


@pytest.mark.parametrize(
    ("formula", "celsius"),
    [
        ("itu_r_p453_water", -40.01),
        ("itu_r_p453_water", 50.01),
        ("itu_r_p453_ice", 0.01),
        ("itu_r_p453_ice", -80.01),
        ("bolton_1980", -30.01),
        ("bolton_1980", 35.01),
    ],
)
def test_a_saturation_formula_is_not_extrapolated(formula: str, celsius: float) -> None:
    with pytest.raises(ValueError, match="published for"):
        saturation_vapour_pressure_hpa(
            temperature_k=celsius + 273.15, total_pressure_hpa=1000.0, formula=formula
        )


def test_the_three_formulae_are_different_numbers() -> None:
    """A required choice is only a choice if it changes the answer."""
    values = {
        formula: saturation_vapour_pressure_hpa(
            temperature_k=263.15, total_pressure_hpa=1000.0, formula=formula
        )
        for formula in ("itu_r_p453_water", "itu_r_p453_ice", "bolton_1980")
    }
    assert len(set(values.values())) == 3


# ---------------------------------------------------------------------------
# The pressure lapse (audit medium 9)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("geometric_m", "table_pa"),
    [(1000.0, 8.9876e4), (2000.0, 7.9501e4), (5000.0, 5.4048e4), (10000.0, 2.6500e4)],
)
def test_the_barometric_formula_reproduces_the_standard_atmosphere(
    geometric_m: float, table_pa: float
) -> None:
    """U.S. Standard Atmosphere 1976, Table I: pressure at a geometric altitude.

    The 1976 formula is written in geopotential height ``H = r0 Z / (r0 + Z)``
    (``r0 = 6356766`` m); given that height, the barometric formula must land
    on the five printed digits.
    """
    geopotential = 6356766.0 * geometric_m / (6356766.0 + geometric_m)
    pressure = pressure_at_height_hpa(
        reference_pressure_hpa=1013.25,
        reference_temperature_k=288.15,
        lapse_rate_k_per_km=6.5,
        height_above_reference_m=geopotential,
    )
    assert pressure * 100.0 == pytest.approx(table_pa, rel=1e-5)


def test_the_isothermal_layer_is_the_limit_of_a_vanishing_lapse() -> None:
    """``L = 0`` is a separate branch; it must be the limit of the general one."""
    common = {
        "reference_pressure_hpa": 1000.0,
        "reference_temperature_k": 260.0,
        "height_above_reference_m": 750.0,
    }
    isothermal = pressure_at_height_hpa(lapse_rate_k_per_km=0.0, **common)
    nearly = pressure_at_height_hpa(lapse_rate_k_per_km=1e-7, **common)
    inversion = pressure_at_height_hpa(lapse_rate_k_per_km=-1e-7, **common)
    # The true difference at |L| = 1e-7 K/km is the second-order term
    # ``(g0 M / (R L)) (L dH / T)^2 / 2``, 1.4e-11 here; before ``log1p`` the
    # general branch lost 1.7e-8 to rounding at this lapse.
    assert isothermal == pytest.approx(nearly, rel=1e-10)
    assert isothermal == pytest.approx(inversion, rel=1e-10)
    assert temperature_at_height_k(
        reference_temperature_k=260.0,
        lapse_rate_k_per_km=-3.0,
        height_above_reference_m=500.0,
    ) == pytest.approx(261.5, rel=1e-15)


def test_an_antenna_above_the_reference_has_a_shorter_dry_delay(tmp_path) -> None:
    """Audit medium 9: 100 m up is about 27 mm less zenith hydrostatic delay.

    On the parent the one configured pressure was used at every height, and
    the only height dependence was Saastamoinen's gravity term: +0.065 mm, the
    wrong sign and about 420 times too small.  The expected values are written
    out from the barometric formula and the Saastamoinen expression.
    """
    resolved = resolve_for(
        tmp_path,
        {
            "T": {
                "zenith_delay": {"kind": "saastamoinen", "wet_model": "saastamoinen"},
                "surface_meteorology": _WEATHER,
                "geoid_undulation_m": 0.0,
                "mapping_function": "simple",
                "antenna_geometry": "array_reference",
                "array_reference_tolerance": {"slant_delay_m": 1e-3},
                "minimum_elevation_deg": 0.0,
            }
        },
        **_layout(tmp_path, "ANT0 0 0 0.0 0.0 0.0 14.0\nANT1 1 0 0.0 0.0 100.0 14.0\n"),
    )
    term = resolved.term("T")
    assert isinstance(term, TroposphereJones)
    heights = term.orthometric_heights_m
    assert heights is not None
    rise = float(heights[1] - heights[0])
    assert rise == pytest.approx(100.0, abs=1e-6)

    exponent = 9.80665 * 0.0289644 / (8.31432 * 6.5e-3)
    pressure = 1013.25 * ((288.15 - 6.5e-3 * rise) / 288.15) ** exponent
    latitude = math.radians(-30.72152)

    def zhd(p: float, height: float) -> float:
        gravity = 1 - 0.00266 * math.cos(2 * latitude) - 0.00028 * height / 1000
        return 0.0022768 * p / gravity

    expected = zhd(pressure, float(heights[1])) - zhd(1013.25, float(heights[0]))
    difference = float(
        term.zenith_hydrostatic_delay_m[1] - term.zenith_hydrostatic_delay_m[0]
    )
    assert difference == pytest.approx(expected, rel=1e-9)
    assert -0.0285 < difference < -0.0260


# ---------------------------------------------------------------------------
# The wet delay from surface humidity and temperature
# ---------------------------------------------------------------------------


def test_the_wet_delay_is_saastamoinens_expression() -> None:
    """``ZWD = 0.002277 (1255 / T + 0.05) e``, written out at three points."""
    for temperature, vapour in ((288.15, 10.0), (300.0, 30.0), (260.0, 1.5)):
        expected = 0.002277 * (1255.0 / temperature + 0.05) * vapour
        assert saastamoinen_zenith_wet_delay_m(
            temperature_k=temperature, vapour_pressure_hpa=vapour
        ) == pytest.approx(expected, rel=1e-15)


def test_the_wet_delay_is_resolved_from_the_humidity(tmp_path) -> None:
    """60 % at 15 degrees Celsius: ``e`` from P.453, then Saastamoinen.

    About 0.10 m -- the order of a typical mid-latitude wet delay -- and zero
    for dry air, which is the case the wet model must not invent.
    """

    def resolved_wet(humidity: float) -> float:
        term = resolve_for(
            tmp_path,
            {
                "T": {
                    "zenith_delay": {
                        "kind": "saastamoinen",
                        "wet_model": "saastamoinen",
                    },
                    "surface_meteorology": {
                        **_WEATHER,
                        "relative_humidity_percent": humidity,
                    },
                    "geoid_undulation_m": 0.0,
                    "mapping_function": "simple",
                    "antenna_geometry": "array_reference",
                    "array_reference_tolerance": {"slant_delay_m": 1e-3},
                    "minimum_elevation_deg": 0.0,
                }
            },
        ).term("T")
        assert isinstance(term, TroposphereJones)
        return float(term.zenith_wet_delay_m[0])

    celsius = 15.0
    saturation = (1.0 + 1e-4 * (7.2 + 1013.25 * (0.0320 + 5.9e-6 * celsius**2))) * (
        6.1121 * math.exp((18.678 - celsius / 234.5) * celsius / (celsius + 257.14))
    )
    vapour = 0.60 * saturation
    expected = 0.002277 * (1255.0 / 288.15 + 0.05) * vapour
    # The fixture's two antennas sit at the reference height to 2e-5 m, so
    # their weather is the reference weather to well inside 1e-8.
    assert resolved_wet(60.0) == pytest.approx(expected, rel=1e-8)
    assert 0.09 < resolved_wet(60.0) < 0.11
    assert resolved_wet(0.0) == 0.0


# ---------------------------------------------------------------------------
# Heights: geoid (F15) and the antenna's own ellipsoidal height (cmp-code-29)
# ---------------------------------------------------------------------------


def test_each_antenna_reads_its_own_ellipsoidal_height(tmp_path) -> None:
    """10 km East on the tangent plane is 7.83 m above the ellipsoid there.

    The parent read the site height plus Up, 0 m for this antenna.  The
    expected height comes from pyuvdata's ENU-to-ECEF and ECEF-to-geodetic
    conversions, independent of the closed form the term uses.
    """
    from pyuvdata import utils as uvutils

    geoid = 12.5
    resolved = resolve_for(
        tmp_path,
        {
            "T": {
                "zenith_delay": {"kind": "explicit", "zenith_hydrostatic_delay_m": 2.3},
                "geoid_undulation_m": geoid,
                "mapping_function": "niell",
                "antenna_geometry": "per_antenna",
                "minimum_elevation_deg": 0.0,
            }
        },
        **_layout(
            tmp_path, "ANT0 0 0 0.0 0.0 0.0 14.0\nANT1 1 0 10000.0 0.0 0.0 14.0\n"
        ),
    )
    term = resolved.term("T")
    assert isinstance(term, TroposphereJones)
    heights = term.orthometric_heights_m
    assert heights is not None
    site = simulator_for(
        tmp_path,
        None,
        **_layout(
            tmp_path, "ANT0 0 0 0.0 0.0 0.0 14.0\nANT1 1 0 10000.0 0.0 0.0 14.0\n"
        ),
    )._instrument_state.instrument.location
    for row, east in enumerate((0.0, 10000.0)):
        geocentric = uvutils.ECEF_from_ENU(
            np.array([[east, 0.0, 0.0]]),
            latitude=math.radians(site.latitude_deg),
            longitude=math.radians(site.longitude_deg),
            altitude=site.height_m,
        )
        ellipsoidal = float(uvutils.LatLonAlt_from_XYZ(geocentric[0])[2])
        assert float(heights[row]) == pytest.approx(ellipsoidal - geoid, abs=1e-6)
    assert float(heights[1] - heights[0]) == pytest.approx(7.83, abs=0.01)


def test_the_geoid_undulation_shifts_every_height_above_sea_level(tmp_path) -> None:
    """F15: ``H = h - N`` for every antenna, and the dry delay follows ``H``."""

    def term_for(geoid: float) -> TroposphereJones:
        term = resolve_for(
            tmp_path,
            {
                "T": {
                    "zenith_delay": {
                        "kind": "saastamoinen",
                        "wet_model": "saastamoinen",
                    },
                    "surface_meteorology": _WEATHER,
                    "geoid_undulation_m": geoid,
                    "mapping_function": "niell",
                    "antenna_geometry": "array_reference",
                    "array_reference_tolerance": {"slant_delay_m": 1e-3},
                    "minimum_elevation_deg": 0.0,
                }
            },
        ).term("T")
        assert isinstance(term, TroposphereJones)
        return term

    ellipsoidal = term_for(0.0)
    orthometric = term_for(30.0)
    assert ellipsoidal.orthometric_heights_m is not None
    assert orthometric.orthometric_heights_m is not None
    np.testing.assert_allclose(
        ellipsoidal.orthometric_heights_m - orthometric.orthometric_heights_m,
        30.0,
        rtol=0.0,
        atol=1e-9,
    )
    # Saastamoinen's gravity term: 30 m lower is 0.00028 * 0.03 smaller
    # denominator correction, a relative change of about -8.4e-6.
    ratio = (
        orthometric.zenith_hydrostatic_delay_m / ellipsoidal.zenith_hydrostatic_delay_m
    )
    np.testing.assert_allclose(ratio, 1.0 - 8.4e-6, rtol=0.0, atol=2e-7)


# ---------------------------------------------------------------------------
# The opacity: chromatic (cmp-design-7) and carried by the mapping (F09)
# ---------------------------------------------------------------------------


def test_the_opacity_airmass_is_the_configured_mapping_function() -> None:
    """F09: under ``niell``, ``|T| = exp(-(tau_h m_h + tau_w m_w) / 2)``.

    The parent used ``1 / sin(el)`` for the opacity whatever the mapping
    function said: 3.7 % more airmass than Niell's hydrostatic function at
    10 degrees.  ``m_h`` and ``m_w`` are the 40-digit reference values.
    """
    latitude, height, tau_h, tau_w = -30.72152, 1051.69, 0.2, 0.1
    frequency = 1.4e9
    term = TroposphereJones(
        zenith_hydrostatic_delay_m=np.zeros(1),
        zenith_wet_delay_m=np.zeros(1),
        mapping_function="niell",
        latitude_deg=latitude,
        orthometric_heights_m=np.array([height]),
        opacity=ZenithOpacityTable(
            model="per_channel",
            frequencies_hz=[frequency],
            hydrostatic=[[tau_h]],
            wet=[[tau_w]],
        ),
        minimum_elevation_deg=0.0,
    )
    directions = _directions([10.0, 30.0, 70.0])
    factor = term.opacity_attenuation(
        0, directions, freq_idx=0, frequency_hz=frequency, time_mjd=_TIME_MJD
    )
    mp, hydrostatic, wet = niell_reference.mpmath_reference()
    day = 1.0  # MJD 60676.0 is 2025-01-01T00:00
    for index, elevation in enumerate(directions.alt_rad):
        m_h = hydrostatic(float(elevation), latitude, day, height)
        m_w = wet(float(elevation), latitude)
        expected = mp.exp(-(mp.mpf(tau_h) * m_h + mp.mpf(tau_w) * m_w) / 2)
        assert float(factor[index]) == pytest.approx(float(expected), rel=1e-13)
    flat = math.exp(-(tau_h + tau_w) / 2 / math.sin(float(directions.alt_rad[0])))
    assert float(factor[0]) > flat


def test_under_the_cosecant_law_the_slant_attenuation_is_p676_eq_40(tmp_path) -> None:
    """With ``simple`` mapping, ``|T|^2`` is P.676-12 eq. (40), ``(A_o + A_w) / sin(el)``.

    The zenith ``A_o`` and ``A_w`` come from the absorption module at the
    antenna's own weather; the analytic statement is that ``T T^H`` in dB is the
    Recommendation's slant attenuation, at every channel and elevation.
    """
    resolved = resolve_for(
        tmp_path,
        {
            "T": {
                "zenith_delay": {"kind": "explicit"},
                "surface_meteorology": _WEATHER,
                "geoid_undulation_m": 0.0,
                "mapping_function": "simple",
                "antenna_geometry": "array_reference",
                "array_reference_tolerance": {
                    "slant_delay_m": 1e-3,
                    "slant_opacity": 1e-3,
                },
                "minimum_elevation_deg": 5.0,
                "opacity": {
                    "model": "itu_r_p676_12_annex2",
                    "water_vapour": "surface_density",
                },
            }
        },
        obs_frequency=_GIGAHERTZ_CHANNELS,
    )
    term = resolved.term("T")
    assert isinstance(term, TroposphereJones)
    opacity = term.opacity
    assert opacity is not None
    directions = _directions([5.0, 20.0, 90.0])
    vapour = 0.60 * saturation_vapour_pressure_hpa(
        temperature_k=288.15, total_pressure_hpa=1013.25, formula="itu_r_p453_water"
    )
    for channel, frequency in enumerate(opacity.frequencies_hz):
        oxygen_db, water_db = absorption.zenith_attenuation_db(
            frequency / 1e9,
            dry_pressure_hpa=1013.25 - vapour,
            vapour_pressure_hpa=vapour,
            temperature_k=288.15,
            water_vapour="surface_density",
        )
        block = np.asarray(
            term.compute_jones_batch(
                antenna_idx=0,
                directions=directions,
                frequency_hz=float(frequency),
                freq_idx=channel,
                time_mjd=_TIME_MJD,
                time_idx=0,
                backend=_BACKEND,
                dtype=np.complex128,
            )
        )
        power_db = -10.0 * np.log10(np.abs(block[:, 0, 0]) ** 2)
        expected_db = float(oxygen_db[0] + water_db[0]) / np.sin(directions.alt_rad)
        np.testing.assert_allclose(power_db, expected_db, rtol=1e-6)


def test_the_opacity_depends_on_frequency(tmp_path) -> None:
    """cmp-design-7: the 21.4 GHz channel, next to the water line, is the most opaque.

    Measured zenith opacities at the 15 degree, 60 %, 1013.25 hPa site:
    0.0073 at 1.4 GHz, 0.096 at 21.4 GHz and 0.101 at 41.4 GHz; the parent
    applied one number at every channel.
    """
    resolved = resolve_for(
        tmp_path,
        {
            "T": {
                "zenith_delay": {"kind": "explicit"},
                "surface_meteorology": _WEATHER,
                "geoid_undulation_m": 0.0,
                "mapping_function": "niell",
                "antenna_geometry": "array_reference",
                "array_reference_tolerance": {
                    "slant_delay_m": 1e-3,
                    "slant_opacity": 1e-3,
                },
                "minimum_elevation_deg": 5.0,
                "opacity": {
                    "model": "itu_r_p676_12_annex2",
                    "water_vapour": "surface_density",
                },
            }
        },
        obs_frequency=_GIGAHERTZ_CHANNELS,
    )
    term = resolved.term("T")
    assert isinstance(term, TroposphereJones)
    assert term.is_frequency_dependent is True
    opacity = term.opacity
    assert opacity is not None
    total = opacity.hydrostatic[0] + opacity.wet[0]
    assert float(total[0]) < 0.01 < float(total[1])
    assert float(opacity.wet[0, 1]) > float(opacity.wet[0, 0]) * 100.0


def test_p676_opacity_changes_the_visibilities_channel_by_channel(tmp_path) -> None:
    """Effect-changes-visibility: each channel is attenuated by its own opacity.

    With no delay and ``simple`` mapping ``T`` is a real factor, so for every
    source the visibility ratio lies between the zenith power factor
    ``exp(-tau)`` and the factor at 30 degrees, ``exp(-2 tau)`` -- per channel,
    with that channel's opacity.
    """
    jones = {
        "T": {
            "zenith_delay": {"kind": "explicit"},
            "surface_meteorology": _WEATHER,
            "geoid_undulation_m": 0.0,
            "mapping_function": "simple",
            "antenna_geometry": "array_reference",
            "array_reference_tolerance": {"slant_delay_m": 1e-3, "slant_opacity": 1e-3},
            "minimum_elevation_deg": 5.0,
            "opacity": {
                "model": "itu_r_p676_12_annex2",
                "water_vapour": "surface_density",
            },
        }
    }
    clean = _cube(tmp_path, None, polarized=False, obs_frequency=_GIGAHERTZ_CHANNELS)
    attenuated = _cube(
        tmp_path, jones, polarized=False, obs_frequency=_GIGAHERTZ_CHANNELS
    )
    term = resolve_for(tmp_path, jones, obs_frequency=_GIGAHERTZ_CHANNELS).term("T")
    assert isinstance(term, TroposphereJones)
    assert term.opacity is not None
    taus = term.opacity.hydrostatic[0] + term.opacity.wet[0]
    for channel, tau in enumerate(taus):
        reference = clean[:, :, channel]
        nonzero = np.abs(reference) > 1e-12 * float(np.max(np.abs(reference)))
        ratios = np.abs(attenuated[:, :, channel][nonzero]) / np.abs(reference[nonzero])
        assert float(np.max(ratios)) <= math.exp(-float(tau)) + 1e-12
        assert float(np.min(ratios)) > math.exp(-2.0 * float(tau))


# ---------------------------------------------------------------------------
# Refusals at resolution
# ---------------------------------------------------------------------------


def test_p676_refuses_the_low_frequency_band(tmp_path) -> None:
    """The fixture's 100 MHz channels are outside 1-350 GHz: refused, not extrapolated."""
    with pytest.raises(InvalidJonesConfigError, match="outside ITU-R P.676-12"):
        resolve_for(
            tmp_path,
            {
                "T": {
                    "zenith_delay": {"kind": "explicit"},
                    "surface_meteorology": _WEATHER,
                    "geoid_undulation_m": 0.0,
                    "mapping_function": "simple",
                    "antenna_geometry": "array_reference",
                    "array_reference_tolerance": {
                        "slant_delay_m": 1e-3,
                        "slant_opacity": 1e-3,
                    },
                    "minimum_elevation_deg": 5.0,
                    "opacity": {
                        "model": "itu_r_p676_12_annex2",
                        "water_vapour": "surface_density",
                    },
                }
            },
        )


def test_a_per_channel_table_must_cover_every_channel(tmp_path) -> None:
    with pytest.raises(InvalidJonesConfigError, match="2 values for 3 channels"):
        resolve_for(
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
                        "zenith_opacity": [0.1, 0.1],
                        "mapping_component": "wet",
                    },
                }
            },
        )


def test_weather_outside_the_saturation_formula_is_refused(tmp_path) -> None:
    """37 degrees Celsius is outside Bolton's published -30 to 35."""
    with pytest.raises(InvalidJonesConfigError, match="published for -30.0 to 35.0"):
        resolve_for(
            tmp_path,
            {
                "T": {
                    "zenith_delay": {
                        "kind": "saastamoinen",
                        "wet_model": "saastamoinen",
                    },
                    "surface_meteorology": {
                        **_WEATHER,
                        "temperature_k": 310.15,
                        "saturation_vapour_pressure": "bolton_1980",
                    },
                    "geoid_undulation_m": 0.0,
                    "mapping_function": "simple",
                    "antenna_geometry": "array_reference",
                    "array_reference_tolerance": {"slant_delay_m": 1e-3},
                    "minimum_elevation_deg": 0.0,
                }
            },
        )
