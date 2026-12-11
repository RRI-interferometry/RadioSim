"""Gaseous absorption of the neutral atmosphere, after ITU-R P.676.

This module carries the opacity half of the tropospheric term ``T``: the
zenith opacity of oxygen and of water vapour at one frequency, computed from
the surface meteorology of one antenna.  It implements two published pieces of
Recommendation ITU-R P.676 and nothing else:

* **Annex 1, section 1** -- the line-by-line specific attenuation
  ``gamma = gamma_o + gamma_w = 0.1820 f (N''_Oxygen(f) + N''_WaterVapour(f))``
  in dB/km, summed over the 44 oxygen lines of Table 1 and the 35 water-vapour
  lines of Table 2 (the last a pseudo-line at 1780 GHz standing for the wet
  continuum), with the oxygen Debye spectrum and the pressure-induced nitrogen
  continuum of equation (8).  Tables 1 and 2 and equations (1)-(9) are the same
  in P.676-12 (08/2019) and P.676-13 (08/2022); the tables below were checked
  equal between the two editions row by row.

* **Annex 2 of P.676-12 (08/2019), section 2.2** -- the zenith attenuation
  ``A = gamma_o h_o + gamma_w h_w`` (equation 39) with the closed-form oxygen
  and water-vapour equivalent heights of equations (30)-(38), or, for the water
  vapour, the integrated-water-vapour method of section 2.3 (equations
  49-54).  P.676-13 replaced the oxygen equivalent height by coefficients read
  from a separate data file; RadioSim does not ship that file, so it names the
  edition it implements (``itu_r_p676_12_annex2``) rather than claiming the
  current one.

The scope is the Recommendation's own.  Annex 2 is stated for 1 GHz to
350 GHz, for elevations of 5 degrees and above, for earth stations up to
10 km, and away from line centres: "for frequencies within 0.5 GHz of
spectroscopic line centres ... the line-by-line method in Annex 1 should be
used".  :func:`refuse_outside_annex2_range` refuses every one of those cases
instead of extrapolating.  In particular nothing below 1 GHz is computed: the
Recommendation does not cover it.

Units follow the Recommendation: frequency in GHz, pressures in hPa (``p`` is
the **dry** pressure, ``e`` the water-vapour partial pressure, the barometer
reads ``p + e``), temperature in K, water-vapour density in g/m^3, heights in
km, attenuation in dB.  :data:`DB_TO_POWER_OPACITY` converts an attenuation in
dB to the dimensionless power opacity ``tau`` with ``10 log10(e) tau = A``.

Validation: ``tests/unit/test_jones/test_gaseous_absorption.py`` reproduces the
ITU validation examples (as tabulated by ITU-Rpy for P.676-12) to the six
printed digits.  Emission (the sky brightness the absorbing gas adds) is not
modelled here or anywhere in RadioSim.

References
----------
Recommendation ITU-R P.676-12 (08/2019) and P.676-13 (08/2022), *Attenuation by
atmospheric gases and related effects*, International Telecommunication Union.
"""

from __future__ import annotations

import math
from typing import Final, Literal

import numpy as np
import numpy.typing as npt

__all__ = [
    "ANNEX2_FREQUENCY_RANGE_GHZ",
    "ANNEX2_LINE_EXCLUSION_GHZ",
    "ANNEX2_MAXIMUM_STATION_HEIGHT_KM",
    "ANNEX2_MINIMUM_ELEVATION_DEG",
    "DB_TO_POWER_OPACITY",
    "OXYGEN_LINES",
    "WATER_VAPOUR_LINES",
    "integrated_water_vapour_zenith_attenuation_db",
    "oxygen_equivalent_height_km",
    "refuse_outside_annex2_range",
    "specific_attenuation_db_per_km",
    "vapour_pressure_from_density_hpa",
    "water_vapour_density_g_per_m3",
    "water_vapour_equivalent_height_km",
    "zenith_attenuation_db",
]

#: ``A_dB = 10 log10(exp(tau))``, so ``tau = A_dB ln(10) / 10``.
DB_TO_POWER_OPACITY: Final[float] = math.log(10.0) / 10.0

#: Annex 2's stated frequency range, in GHz, both ends included.
ANNEX2_FREQUENCY_RANGE_GHZ: Final[tuple[float, float]] = (1.0, 350.0)

#: Annex 2 is not for "frequencies within 0.5 GHz of spectroscopic line centres".
ANNEX2_LINE_EXCLUSION_GHZ: Final[float] = 0.5

#: Annex 2's equivalent heights are stated "for earth station altitudes up to
#: 10 km above the surface of the Earth".
ANNEX2_MAXIMUM_STATION_HEIGHT_KM: Final[float] = 10.0

#: Annex 2 section 2.2.1: the method covers elevations "between 5 and 90".
ANNEX2_MINIMUM_ELEVATION_DEG: Final[float] = 5.0

#: P.676 Table 1, spectroscopic data for oxygen: ``(f0 GHz, a1, a2, a3, a4,
#: a5, a6)``.  Generated from the Recommendation's text rather than typed.
OXYGEN_LINES: Final[tuple[tuple[float, ...], ...]] = (
    (50.474214, 0.975, 9.651, 6.690, 0.0, 2.566, 6.850),
    (50.987745, 2.529, 8.653, 7.170, 0.0, 2.246, 6.800),
    (51.503360, 6.193, 7.709, 7.640, 0.0, 1.947, 6.729),
    (52.021429, 14.320, 6.819, 8.110, 0.0, 1.667, 6.640),
    (52.542418, 31.240, 5.983, 8.580, 0.0, 1.388, 6.526),
    (53.066934, 64.290, 5.201, 9.060, 0.0, 1.349, 6.206),
    (53.595775, 124.600, 4.474, 9.550, 0.0, 2.227, 5.085),
    (54.130025, 227.300, 3.800, 9.960, 0.0, 3.170, 3.750),
    (54.671180, 389.700, 3.182, 10.370, 0.0, 3.558, 2.654),
    (55.221384, 627.100, 2.618, 10.890, 0.0, 2.560, 2.952),
    (55.783815, 945.300, 2.109, 11.340, 0.0, -1.172, 6.135),
    (56.264774, 543.400, 0.014, 17.030, 0.0, 3.525, -0.978),
    (56.363399, 1331.800, 1.654, 11.890, 0.0, -2.378, 6.547),
    (56.968211, 1746.600, 1.255, 12.230, 0.0, -3.545, 6.451),
    (57.612486, 2120.100, 0.910, 12.620, 0.0, -5.416, 6.056),
    (58.323877, 2363.700, 0.621, 12.950, 0.0, -1.932, 0.436),
    (58.446588, 1442.100, 0.083, 14.910, 0.0, 6.768, -1.273),
    (59.164204, 2379.900, 0.387, 13.530, 0.0, -6.561, 2.309),
    (59.590983, 2090.700, 0.207, 14.080, 0.0, 6.957, -0.776),
    (60.306056, 2103.400, 0.207, 14.150, 0.0, -6.395, 0.699),
    (60.434778, 2438.000, 0.386, 13.390, 0.0, 6.342, -2.825),
    (61.150562, 2479.500, 0.621, 12.920, 0.0, 1.014, -0.584),
    (61.800158, 2275.900, 0.910, 12.630, 0.0, 5.014, -6.619),
    (62.411220, 1915.400, 1.255, 12.170, 0.0, 3.029, -6.759),
    (62.486253, 1503.000, 0.083, 15.130, 0.0, -4.499, 0.844),
    (62.997984, 1490.200, 1.654, 11.740, 0.0, 1.856, -6.675),
    (63.568526, 1078.000, 2.108, 11.340, 0.0, 0.658, -6.139),
    (64.127775, 728.700, 2.617, 10.880, 0.0, -3.036, -2.895),
    (64.678910, 461.300, 3.181, 10.380, 0.0, -3.968, -2.590),
    (65.224078, 274.000, 3.800, 9.960, 0.0, -3.528, -3.680),
    (65.764779, 153.000, 4.473, 9.550, 0.0, -2.548, -5.002),
    (66.302096, 80.400, 5.200, 9.060, 0.0, -1.660, -6.091),
    (66.836834, 39.800, 5.982, 8.580, 0.0, -1.680, -6.393),
    (67.369601, 18.560, 6.818, 8.110, 0.0, -1.956, -6.475),
    (67.900868, 8.172, 7.708, 7.640, 0.0, -2.216, -6.545),
    (68.431006, 3.397, 8.652, 7.170, 0.0, -2.492, -6.600),
    (68.960312, 1.334, 9.650, 6.690, 0.0, -2.773, -6.650),
    (118.750334, 940.300, 0.010, 16.640, 0.0, -0.439, 0.079),
    (368.498246, 67.400, 0.048, 16.400, 0.0, 0.000, 0.000),
    (424.763020, 637.700, 0.044, 16.400, 0.0, 0.000, 0.000),
    (487.249273, 237.400, 0.049, 16.000, 0.0, 0.000, 0.000),
    (715.392902, 98.100, 0.145, 16.000, 0.0, 0.000, 0.000),
    (773.839490, 572.300, 0.141, 16.200, 0.0, 0.000, 0.000),
    (834.145546, 183.100, 0.145, 14.700, 0.0, 0.000, 0.000),
)

#: P.676 Table 2, spectroscopic data for water vapour: ``(f0 GHz, b1, b2, b3,
#: b4, b5, b6)``.  The last row is the 1780 GHz pseudo-line (wet continuum).
WATER_VAPOUR_LINES: Final[tuple[tuple[float, ...], ...]] = (
    (22.235080, 0.1079, 2.144, 26.38, 0.76, 5.087, 1.00),
    (67.803960, 0.0011, 8.732, 28.58, 0.69, 4.930, 0.82),
    (119.995940, 0.0007, 8.353, 29.48, 0.70, 4.780, 0.79),
    (183.310087, 2.273, 0.668, 29.06, 0.77, 5.022, 0.85),
    (321.225630, 0.0470, 6.179, 24.04, 0.67, 4.398, 0.54),
    (325.152888, 1.514, 1.541, 28.23, 0.64, 4.893, 0.74),
    (336.227764, 0.0010, 9.825, 26.93, 0.69, 4.740, 0.61),
    (380.197353, 11.67, 1.048, 28.11, 0.54, 5.063, 0.89),
    (390.134508, 0.0045, 7.347, 21.52, 0.63, 4.810, 0.55),
    (437.346667, 0.0632, 5.048, 18.45, 0.60, 4.230, 0.48),
    (439.150807, 0.9098, 3.595, 20.07, 0.63, 4.483, 0.52),
    (443.018343, 0.1920, 5.048, 15.55, 0.60, 5.083, 0.50),
    (448.001085, 10.41, 1.405, 25.64, 0.66, 5.028, 0.67),
    (470.888999, 0.3254, 3.597, 21.34, 0.66, 4.506, 0.65),
    (474.689092, 1.260, 2.379, 23.20, 0.65, 4.804, 0.64),
    (488.490108, 0.2529, 2.852, 25.86, 0.69, 5.201, 0.72),
    (503.568532, 0.0372, 6.731, 16.12, 0.61, 3.980, 0.43),
    (504.482692, 0.0124, 6.731, 16.12, 0.61, 4.010, 0.45),
    (547.676440, 0.9785, 0.158, 26.00, 0.70, 4.500, 1.00),
    (552.020960, 0.1840, 0.158, 26.00, 0.70, 4.500, 1.00),
    (556.935985, 497.0, 0.159, 30.86, 0.69, 4.552, 1.00),
    (620.700807, 5.015, 2.391, 24.38, 0.71, 4.856, 0.68),
    (645.766085, 0.0067, 8.633, 18.00, 0.60, 4.000, 0.50),
    (658.005280, 0.2732, 7.816, 32.10, 0.69, 4.140, 1.00),
    (752.033113, 243.4, 0.396, 30.86, 0.68, 4.352, 0.84),
    (841.051732, 0.0134, 8.177, 15.90, 0.33, 5.760, 0.45),
    (859.965698, 0.1325, 8.055, 30.60, 0.68, 4.090, 0.84),
    (899.303175, 0.0547, 7.914, 29.85, 0.68, 4.530, 0.90),
    (902.611085, 0.0386, 8.429, 28.65, 0.70, 5.100, 0.95),
    (906.205957, 0.1836, 5.110, 24.08, 0.70, 4.700, 0.53),
    (916.171582, 8.400, 1.441, 26.73, 0.70, 5.150, 0.78),
    (923.112692, 0.0079, 10.293, 29.00, 0.70, 5.000, 0.80),
    (970.315022, 9.009, 1.919, 25.50, 0.64, 4.940, 0.67),
    (987.926764, 134.6, 0.257, 29.85, 0.68, 4.550, 0.90),
    (1780.000000, 17506.0, 0.952, 196.3, 2.00, 24.15, 5.00),
)

#: P.676-12 Annex 2 Table 3: ``(c_i, f_i GHz)`` of the oxygen equivalent
#: height's ``t_2`` sum (equation 32).
OXYGEN_HEIGHT_LINES: Final[tuple[tuple[float, float], ...]] = (
    (0.1597, 118.750334),
    (0.1066, 368.498246),
    (0.1325, 424.763020),
    (0.1242, 487.249273),
    (0.0938, 715.392902),
    (0.1448, 773.839490),
    (0.1374, 834.145546),
)

#: P.676-12 Annex 2 Table 4: ``(f_i GHz, a_i, b_i)`` of the water-vapour
#: equivalent height (equation 35b).  Row 10 is printed as ``620.70087`` in
#: Table 4 while Table 2 lists the line at ``620.700807``; the value is kept as
#: Table 4 prints it, because that is the number the equivalent-height fit and
#: the ITU validation examples were made with.
WATER_VAPOUR_HEIGHT_LINES: Final[tuple[tuple[float, float, float], ...]] = (
    (22.235080, 1.52, 2.56),
    (183.310087, 7.62, 10.2),
    (325.152888, 1.56, 2.70),
    (380.197353, 4.15, 5.70),
    (439.150807, 0.20, 0.91),
    (448.001085, 1.63, 2.46),
    (474.689092, 0.76, 2.22),
    (488.490108, 0.26, 2.49),
    (556.935985, 7.81, 10.0),
    (620.70087, 1.25, 2.35),
    (752.033113, 16.2, 20.0),
    (916.171582, 1.47, 2.58),
    (970.315022, 1.36, 2.44),
    (987.926764, 1.60, 1.86),
)

_OXYGEN = np.array(OXYGEN_LINES, dtype=np.float64)
_WATER = np.array(WATER_VAPOUR_LINES, dtype=np.float64)


def water_vapour_density_g_per_m3(
    vapour_pressure_hpa: float, temperature_k: float
) -> float:
    """Return ``rho = 216.7 e / T`` in g/m^3 (P.676 eq. 4, P.453 eq. 10)."""
    return 216.7 * float(vapour_pressure_hpa) / float(temperature_k)


def vapour_pressure_from_density_hpa(
    density_g_per_m3: float, temperature_k: float
) -> float:
    """Return ``e = rho T / 216.7`` in hPa (P.676 eq. 4)."""
    return float(density_g_per_m3) * float(temperature_k) / 216.7


def _as_frequencies(frequency_ghz: object) -> npt.NDArray[np.float64]:
    frequencies = np.atleast_1d(np.asarray(frequency_ghz, dtype=np.float64))
    if frequencies.ndim != 1:
        raise ValueError("frequency_ghz must be a scalar or a 1-D array")
    return frequencies


def _line_shape(
    frequency: npt.NDArray[np.float64],
    centres: npt.NDArray[np.float64],
    width: npt.NDArray[np.float64],
    interference: npt.NDArray[np.float64] | float,
) -> npt.NDArray[np.float64]:
    """Return P.676 eq. (5), ``F_i``, shaped ``(n_freq, n_lines)``."""
    f = frequency[:, np.newaxis]
    below = centres - f
    above = centres + f
    return (f / centres) * (
        (width - interference * below) / (below**2 + width**2)
        + (width - interference * above) / (above**2 + width**2)
    )


def specific_attenuation_db_per_km(
    frequency_ghz: object,
    *,
    dry_pressure_hpa: float,
    vapour_pressure_hpa: float,
    temperature_k: float,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return ``(gamma_o, gamma_w)`` in dB/km by the line-by-line Annex 1 method.

    Equations (1)-(9) of P.676 Annex 1: line strength (3), line shape (5),
    widths (6a) with the oxygen Zeeman and water-vapour Doppler corrections
    (6b), the oxygen interference correction (7), and the dry continuum (8)
    with its width (9).  ``gamma_o`` includes the dry continuum, as equation
    (2a) does.

    Parameters
    ----------
    frequency_ghz
        One frequency or a 1-D array, in GHz.
    dry_pressure_hpa
        ``p``, the dry-air pressure.  The barometer reads ``p + e``.
    vapour_pressure_hpa
        ``e``, the water-vapour partial pressure.
    temperature_k
        ``T``.
    """
    frequency = _as_frequencies(frequency_ghz)
    p = float(dry_pressure_hpa)
    e = float(vapour_pressure_hpa)
    temperature = float(temperature_k)
    if not (p >= 0.0 and e >= 0.0 and temperature > 0.0):
        raise ValueError(
            "specific_attenuation_db_per_km needs p >= 0, e >= 0 and T > 0; got "
            f"p={p!r}, e={e!r}, T={temperature!r}"
        )
    theta = 300.0 / temperature

    centre, a1, a2, a3, a4, a5, a6 = _OXYGEN.T
    strength = a1 * 1e-7 * p * theta**3 * np.exp(a2 * (1.0 - theta))
    width = a3 * 1e-4 * (p * theta ** (0.8 - a4) + 1.1 * e * theta)
    width = np.sqrt(width**2 + 2.25e-6)
    interference = (a5 + a6 * theta) * 1e-4 * (p + e) * theta**0.8
    oxygen_lines = _line_shape(frequency, centre, width, interference) @ strength
    debye_width = 5.6e-4 * (p + e) * theta**0.8
    dry_continuum = (
        frequency
        * p
        * theta**2
        * (
            6.14e-5 / (debye_width * (1.0 + (frequency / debye_width) ** 2))
            + 1.4e-12 * p * theta**1.5 / (1.0 + 1.9e-5 * frequency**1.5)
        )
    )
    gamma_o = 0.1820 * frequency * (oxygen_lines + dry_continuum)

    centre, b1, b2, b3, b4, b5, b6 = _WATER.T
    strength = b1 * 1e-1 * e * theta**3.5 * np.exp(b2 * (1.0 - theta))
    width = b3 * 1e-4 * (p * theta**b4 + b5 * e * theta**b6)
    width = 0.535 * width + np.sqrt(0.217 * width**2 + 2.1316e-12 * centre**2 / theta)
    water_lines = _line_shape(frequency, centre, width, 0.0) @ strength
    gamma_w = 0.1820 * frequency * water_lines
    return gamma_o, gamma_w


def oxygen_equivalent_height_km(
    frequency_ghz: object,
    *,
    dry_pressure_hpa: float,
    vapour_pressure_hpa: float,
    temperature_k: float,
) -> npt.NDArray[np.float64]:
    """Return ``h_o`` in km, P.676-12 Annex 2 equations (30)-(35a).

    ``h_o = 6.1 A / (1 + 0.17 r_p^-1.1) (1 + t1 + t2 + t3)`` with
    ``r_p = (p + e) / 1013.25`` and ``A = 0.7832 + 0.00709 (T - 273.15)``,
    capped at ``10.7 r_p^0.3`` below 70 GHz.
    """
    f = _as_frequencies(frequency_ghz)
    rp = (float(dry_pressure_hpa) + float(vapour_pressure_hpa)) / 1013.25
    t1 = (
        5.1040
        / (1.0 + 0.066 * rp**-2.3)
        * np.exp(-(((f - 59.7) / (2.87 + 12.4 * math.exp(-7.9 * rp))) ** 2))
    )
    t2 = np.zeros_like(f)
    for coefficient, centre in OXYGEN_HEIGHT_LINES:
        t2 = t2 + coefficient * math.exp(2.12 * rp) / (
            (f - centre) ** 2 + 0.025 * math.exp(2.2 * rp)
        )
    t3 = (
        0.0114
        * f
        / (1.0 + 0.14 * rp**-2.6)
        * (15.02 * f**2 - 1353.0 * f + 5.333e4)
        / (f**3 - 151.3 * f**2 + 9629.0 * f - 6803.0)
    )
    scale = 0.7832 + 0.00709 * (float(temperature_k) - 273.15)
    height = 6.1 * scale / (1.0 + 0.17 * rp**-1.1) * (1.0 + t1 + t2 + t3)
    return np.where(f < 70.0, np.minimum(height, 10.7 * rp**0.3), height)


def water_vapour_equivalent_height_km(
    frequency_ghz: object,
    *,
    dry_pressure_hpa: float,
    vapour_pressure_hpa: float,
    temperature_k: float,
) -> npt.NDArray[np.float64]:
    """Return ``h_w`` in km, P.676-12 Annex 2 equations (35b)-(38)."""
    f = _as_frequencies(frequency_ghz)
    e = float(vapour_pressure_hpa)
    temperature = float(temperature_k)
    rho = water_vapour_density_g_per_m3(e, temperature)
    rp = (float(dry_pressure_hpa) + e) / 1013.25
    sigma = 1.013 / (1.0 + math.exp(-8.6 * (rp - 0.57)))
    offset = 1.9298 - 0.04166 * (temperature - 273.15) + 0.0517 * rho
    scale = 1.1674 - 0.00622 * (temperature - 273.15) + 0.0063 * rho
    total = np.zeros_like(f)
    for centre, a, b in WATER_VAPOUR_HEIGHT_LINES:
        total = total + a * sigma / ((f - centre) ** 2 + b * sigma)
    return offset + scale * total


#: P.676-12 section 2.3: the reference frequency and dry pressure of the
#: integrated-water-vapour method.
IWV_REFERENCE_FREQUENCY_GHZ: Final[float] = 20.6
IWV_REFERENCE_PRESSURE_HPA: Final[float] = 845.0


def integrated_water_vapour_zenith_attenuation_db(
    frequency_ghz: object,
    *,
    integrated_water_vapour_kg_per_m2: float,
    station_height_km: float,
) -> npt.NDArray[np.float64]:
    """Return the zenith water-vapour attenuation ``A_w`` in dB, P.676-12 eqs. (49)-(54).

    ``A_w = 0.0176 V_t gamma_w(f, p_ref, rho_ref, t_ref) / gamma_w(f_ref, ...)``,
    times ``(a h^b + 1)`` above 20 GHz, with ``rho_ref = V_t / 2.38`` g/m^3,
    ``t_ref = 14 ln(0.22 V_t / 2.38) + 3`` degrees Celsius, ``p_ref = 845`` hPa
    used as the dry pressure (the reading under which the ITU validation
    examples are reproduced), ``f_ref = 20.6`` GHz, and the station height
    ``h`` clipped to ``[0, 4]`` km (eq. 52).
    """
    f = _as_frequencies(frequency_ghz)
    column = float(integrated_water_vapour_kg_per_m2)
    if not column > 0.0:
        raise ValueError(
            f"integrated_water_vapour_kg_per_m2 must be positive, got {column!r}"
        )
    density = column / 2.38
    temperature = 14.0 * math.log(0.22 * column / 2.38) + 3.0 + 273.15
    vapour = vapour_pressure_from_density_hpa(density, temperature)
    _, numerator = specific_attenuation_db_per_km(
        f,
        dry_pressure_hpa=IWV_REFERENCE_PRESSURE_HPA,
        vapour_pressure_hpa=vapour,
        temperature_k=temperature,
    )
    _, denominator = specific_attenuation_db_per_km(
        IWV_REFERENCE_FREQUENCY_GHZ,
        dry_pressure_hpa=IWV_REFERENCE_PRESSURE_HPA,
        vapour_pressure_hpa=vapour,
        temperature_k=temperature,
    )
    attenuation = 0.0176 * column * numerator / denominator[0]
    a = (
        0.2048 * np.exp(-(((f - 22.43) / 3.097) ** 2))
        + 0.2326 * np.exp(-(((f - 183.5) / 4.096) ** 2))
        + 0.2073 * np.exp(-(((f - 325.0) / 3.651) ** 2))
        - 0.1113
    )
    b = 8.741e4 * np.exp(-0.587 * f) + 312.2 * f**-2.38 + 0.723
    height = min(max(float(station_height_km), 0.0), 4.0)
    with np.errstate(divide="ignore"):
        height_term = np.where(height > 0.0, a * height**b, 0.0)
    return np.where(f <= 20.0, attenuation, attenuation * (height_term + 1.0))


def refuse_outside_annex2_range(
    frequency_ghz: object, *, context: str
) -> npt.NDArray[np.float64]:
    """Return the frequencies, refusing any that Annex 2 does not cover.

    Refused: below 1 GHz, above 350 GHz, and within 0.5 GHz of any line centre
    of Tables 1 and 2 (the Recommendation sends those to the line-by-line
    Annex 1 slant-path integration, which needs atmospheric profiles RadioSim
    does not take).  The 50-70 GHz oxygen band is therefore refused almost
    entirely, which is what the Recommendation's own caveat about that band
    amounts to.

    Raises
    ------
    ValueError
        Naming the first refused frequency and the reason.
    """
    frequencies = _as_frequencies(frequency_ghz)
    low, high = ANNEX2_FREQUENCY_RANGE_GHZ
    for frequency in frequencies:
        value = float(frequency)
        if not (low <= value <= high):
            raise ValueError(
                f"{context}: {value!r} GHz is outside ITU-R P.676-12 Annex 2's "
                f"range [{low}, {high}] GHz; RadioSim computes no gaseous "
                "opacity there (use the per_channel opacity model with your own "
                "values)."
            )
        centres = np.concatenate((_OXYGEN[:, 0], _WATER[:, 0]))
        distance = np.abs(centres - value)
        nearest = int(np.argmin(distance))
        if float(distance[nearest]) <= ANNEX2_LINE_EXCLUSION_GHZ:
            raise ValueError(
                f"{context}: {value!r} GHz is within "
                f"{ANNEX2_LINE_EXCLUSION_GHZ} GHz of the line centre "
                f"{float(centres[nearest])!r} GHz, where ITU-R P.676-12 Annex 2 "
                "does not apply (the Recommendation requires its Annex 1 "
                "slant-path integration over atmospheric profiles there)."
            )
    return frequencies


def zenith_attenuation_db(
    frequency_ghz: object,
    *,
    dry_pressure_hpa: float,
    vapour_pressure_hpa: float,
    temperature_k: float,
    water_vapour: Literal["surface_density", "integrated_water_vapour"],
    integrated_water_vapour_kg_per_m2: float | None = None,
    station_height_km: float | None = None,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return the zenith ``(A_o, A_w)`` in dB at one antenna's surface conditions.

    ``A_o = gamma_o h_o`` always.  ``A_w = gamma_w h_w`` for
    ``water_vapour="surface_density"`` (P.676-12 eq. 39) or the section 2.3
    integrated-water-vapour value for ``"integrated_water_vapour"``, which needs
    the column and the station height above mean sea level.  The caller is
    responsible for :func:`refuse_outside_annex2_range`.
    """
    gamma_o, gamma_w = specific_attenuation_db_per_km(
        frequency_ghz,
        dry_pressure_hpa=dry_pressure_hpa,
        vapour_pressure_hpa=vapour_pressure_hpa,
        temperature_k=temperature_k,
    )
    oxygen = gamma_o * oxygen_equivalent_height_km(
        frequency_ghz,
        dry_pressure_hpa=dry_pressure_hpa,
        vapour_pressure_hpa=vapour_pressure_hpa,
        temperature_k=temperature_k,
    )
    if water_vapour == "surface_density":
        water = gamma_w * water_vapour_equivalent_height_km(
            frequency_ghz,
            dry_pressure_hpa=dry_pressure_hpa,
            vapour_pressure_hpa=vapour_pressure_hpa,
            temperature_k=temperature_k,
        )
    elif water_vapour == "integrated_water_vapour":
        if integrated_water_vapour_kg_per_m2 is None or station_height_km is None:
            raise ValueError(
                "the integrated_water_vapour method needs the column and the "
                "station height"
            )
        water = integrated_water_vapour_zenith_attenuation_db(
            frequency_ghz,
            integrated_water_vapour_kg_per_m2=integrated_water_vapour_kg_per_m2,
            station_height_km=station_height_km,
        )
    else:
        raise ValueError(
            "water_vapour must be 'surface_density' or 'integrated_water_vapour', "
            f"got {water_vapour!r}"
        )
    return oxygen, water
