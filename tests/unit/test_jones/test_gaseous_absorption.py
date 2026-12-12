"""ITU-R P.676 gaseous absorption against the ITU's own validation examples.

The expected values are the ITU-R Study Group 3 validation examples for
P.676-12 ("ITU Validation examples file (rev 5.1)": ``ITURP676-12_gamma.csv``,
``ITURP676-12_A_gas.csv``, ``ITURP676-12_zenith_attenuation.csv``) as
tabulated, six decimals each, in ITU-Rpy's ``docs/validation/itur676_12.rst``
(https://github.com/iportillo/ITU-Rpy).  They are independent of this code: the
oracle is the ITU's spreadsheet, not a second call of the function under test.

Each value is printed to six decimals, so the comparison is to half a unit in
the sixth decimal plus a relative 1e-6 for rounding inside the reference.

Reading of the inputs, fixed by these examples: the pressure column ``P`` is
the **dry** pressure ``p`` of Annex 1 (with ``P`` read as total pressure the
oxygen values miss by 1-2 %), the temperature column is in kelvin although the
spreadsheet header says Celsius, and ``rho`` is in g/m^3.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from radiosim.core.jones import gaseous_absorption as absorption

_HALF_SIXTH_DECIMAL = 5e-7

#: ``(f GHz, gamma_o dB/km, gamma_w dB/km)`` at p = 1013.25 hPa, rho = 7.5 g/m^3,
#: T = 288.15 K (``ITURP676-12_gamma.csv``, ``gamma0_exact`` and
#: ``gammaw_exact``).
GAMMA_EXAMPLES = (
    (1.0, 0.005389, 0.000051),
    (2.0, 0.006716, 0.000204),
    (5.0, 0.007400, 0.001313),
    (10.0, 0.008224, 0.005974),
    (12.0, 0.008698, 0.009535),
    (15.0, 0.009619, 0.019439),
    (20.0, 0.011884, 0.097047),
    (22.0, 0.013130, 0.174207),
    (23.0, 0.013847, 0.180442),
    (25.0, 0.015505, 0.130730),
    (30.0, 0.021450, 0.072375),
    (40.0, 0.052117, 0.078969),
    (45.0, 0.100081, 0.093400),
    (50.0, 0.277269, 0.111159),
    (55.0, 4.193282, 0.131674),
    (60.0, 14.623475, 0.154842),
    (61.0, 15.007159, 0.159827),
    (65.0, 3.808804, 0.181535),
    (70.0, 0.304105, 0.209888),
    (80.0, 0.072307, 0.270060),
    (90.0, 0.038870, 0.341973),
    (100.0, 0.033625, 0.424434),
    (107.0, 0.047453, 0.489024),
    (130.0, 0.041509, 0.751845),
)

#: ``ITURP676-12_A_gas.csv`` rows: ``f GHz, el deg, rho g/m^3, p hPa, T K,
#: h km, V_t kg/m^2, A dB`` -- the slant-path total with the oxygen equivalent
#: height and the integrated-water-vapour method.
SLANT_EXAMPLES = """
14.25,31.076991,13.796537,1009.485612,283.610876,0.031383,33.729465,0.226874
14.25,40.232036,18.262420,1007.721474,288.089737,0.046123,36.048109,0.189481
14.25,46.359693,22.730002,1013.250000,293.369680,0.000000,37.955600,0.176011
14.25,31.076991,14.412531,1009.485612,283.610876,0.031383,35.725554,0.236085
14.25,40.232036,18.749209,1007.721474,288.089737,0.046123,37.513014,0.194969
14.25,46.359693,23.199501,1013.250000,293.369680,0.000000,40.511906,0.184676
14.25,31.076991,14.783593,1009.485612,283.610876,0.031383,37.295953,0.243411
14.25,40.232036,19.092542,1007.721474,288.089737,0.046123,38.329647,0.198062
14.25,46.359693,23.514645,1013.250000,293.369680,0.000000,42.210224,0.190521
14.25,31.076991,15.041048,1009.485612,283.610876,0.031383,38.244078,0.247880
14.25,40.232036,19.346819,1007.721474,288.089737,0.046123,39.051281,0.200805
14.25,46.359693,23.759345,1013.250000,293.369680,0.000000,43.410461,0.194697
29.00,31.076991,13.796537,1009.485612,283.610876,0.031383,33.729465,0.837660
29.00,40.232036,18.262420,1007.721474,288.089737,0.046123,36.048109,0.706966
29.00,46.359693,22.730002,1013.250000,293.369680,0.000000,37.955600,0.665978
29.00,31.076991,14.412531,1009.485612,283.610876,0.031383,35.725554,0.880473
29.00,40.232036,18.749209,1007.721474,288.089737,0.046123,37.513014,0.732381
29.00,46.359693,23.199501,1013.250000,293.369680,0.000000,40.511906,0.706485
29.00,31.076991,14.783593,1009.485612,283.610876,0.031383,37.295953,0.914534
29.00,40.232036,19.092542,1007.721474,288.089737,0.046123,38.329647,0.746677
29.00,46.359693,23.514645,1013.250000,293.369680,0.000000,42.210224,0.733784
29.00,31.076991,15.041048,1009.485612,283.610876,0.031383,38.244078,0.935286
29.00,40.232036,19.346819,1007.721474,288.089737,0.046123,39.051281,0.759364
29.00,46.359693,23.759345,1013.250000,293.369680,0.000000,43.410461,0.753268
14.25,22.278335,20.739431,1013.250000,297.453541,0.000000,49.513184,0.411484
14.25,52.678985,22.466488,1012.215224,297.574654,0.008617,57.497546,0.223232
14.25,22.278335,21.046143,1013.250000,297.453541,0.000000,52.007390,0.428947
14.25,52.678985,22.792038,1012.215224,297.574654,0.008617,59.222332,0.229296
14.25,22.278335,21.247533,1013.250000,297.453541,0.000000,53.485111,0.439437
14.25,52.678985,23.000809,1012.215224,297.574654,0.008617,60.314611,0.233171
14.25,22.278335,21.369403,1013.250000,297.453541,0.000000,54.631809,0.447641
14.25,52.678985,23.163948,1012.215224,297.574654,0.008617,61.161560,0.236195
29.00,22.278335,20.739431,1013.250000,297.453541,0.000000,49.513184,1.627537
29.00,52.678985,22.466488,1012.215224,297.574654,0.008617,57.497546,0.900283
29.00,22.278335,21.046143,1013.250000,297.453541,0.000000,52.007390,1.708828
29.00,52.678985,22.792038,1012.215224,297.574654,0.008617,59.222332,0.928337
29.00,22.278335,21.247533,1013.250000,297.453541,0.000000,53.485111,1.757604
29.00,52.678985,23.000809,1012.215224,297.574654,0.008617,60.314611,0.946255
29.00,22.278335,21.369403,1013.250000,297.453541,0.000000,54.631809,1.795751
29.00,52.678985,23.163948,1012.215224,297.574654,0.008617,61.161560,0.960229
14.25,48.241171,24.710531,988.348774,298.058499,0.209384,70.591345,0.285722
14.25,85.804596,23.474627,1007.108268,299.605408,0.051251,62.584697,0.191743
14.25,20.143358,11.723170,743.187216,290.210093,2.539862,25.925669,0.222224
14.25,48.241171,25.120009,988.348774,298.058499,0.209384,72.477248,0.293396
14.25,85.804596,23.756613,1007.108268,299.605408,0.051251,63.593435,0.194664
14.25,20.143358,12.085274,743.187216,290.210093,2.539862,26.641637,0.226881
14.25,48.241171,25.398943,988.348774,298.058499,0.209384,73.574292,0.297904
14.25,85.804596,23.952441,1007.108268,299.605408,0.051251,64.336356,0.196825
14.25,20.143358,12.348773,743.187216,290.210093,2.539862,27.087127,0.229798
14.25,48.241171,25.599327,988.348774,298.058499,0.209384,74.502008,0.301735
14.25,85.804596,24.105412,1007.108268,299.605408,0.051251,64.946376,0.198608
14.25,20.143358,12.547214,743.187216,290.210093,2.539862,27.511871,0.232580
29.00,48.241171,24.710531,988.348774,298.058499,0.209384,70.591345,1.158466
29.00,85.804596,23.474627,1007.108268,299.605408,0.051251,62.584697,0.778114
29.00,20.143358,11.723170,743.187216,290.210093,2.539862,25.925669,0.704136
29.00,48.241171,25.120009,988.348774,298.058499,0.209384,72.477248,1.192810
29.00,85.804596,23.756613,1007.108268,299.605408,0.051251,63.593435,0.791490
29.00,20.143358,12.085274,743.187216,290.210093,2.539862,26.641637,0.720856
29.00,48.241171,25.398943,988.348774,298.058499,0.209384,73.574292,1.212963
29.00,85.804596,23.952441,1007.108268,299.605408,0.051251,64.336356,0.801390
29.00,20.143358,12.348773,743.187216,290.210093,2.539862,27.087127,0.731314
29.00,48.241171,25.599327,988.348774,298.058499,0.209384,74.502008,1.230094
29.00,85.804596,24.105412,1007.108268,299.605408,0.051251,64.946376,0.809550
29.00,20.143358,12.547214,743.187216,290.210093,2.539862,27.511871,0.741298
"""

#: ``ITURP676-12_zenith_attenuation.csv`` rows: ``f GHz, h km, V_t kg/m^2,
#: A_w dB`` (``zenit_water_vapour_attenuation``).
ZENITH_WATER_EXAMPLES = """
14.25,0.031383,33.729465,0.070935
14.25,0.046123,36.048109,0.076415
14.25,0.000000,37.955600,0.080993
14.25,0.000000,43.410461,0.094442
29.00,0.031383,33.729465,0.334146
29.00,0.046123,36.048109,0.358893
29.00,0.000000,37.955600,0.383457
29.00,0.000000,43.410461,0.446465
14.25,0.008617,57.497546,0.131634
29.00,0.008617,61.161560,0.666170
14.25,0.209384,70.591345,0.169409
14.25,2.539862,25.925669,0.053180
14.25,2.539862,27.511871,0.056704
29.00,0.209384,70.591345,0.771408
29.00,0.051251,62.584697,0.680016
29.00,2.539862,25.925669,0.192886
29.00,2.539862,27.087127,0.202174
29.00,2.539862,27.511871,0.205590
"""


def _rows(text: str) -> list[tuple[float, ...]]:
    return [
        tuple(float(value) for value in line.split(","))
        for line in text.strip().splitlines()
    ]


def _close(value: float, expected: float) -> bool:
    return abs(value - expected) <= _HALF_SIXTH_DECIMAL + 1e-6 * abs(expected)


def test_the_tables_hold_every_published_line() -> None:
    """44 oxygen lines, 35 water-vapour lines, with the published end rows."""
    assert len(absorption.OXYGEN_LINES) == 44
    assert len(absorption.WATER_VAPOUR_LINES) == 35
    assert absorption.OXYGEN_LINES[0] == (
        50.474214,
        0.975,
        9.651,
        6.690,
        0.0,
        2.566,
        6.850,
    )
    assert absorption.OXYGEN_LINES[-1][0] == 834.145546
    assert absorption.WATER_VAPOUR_LINES[0][0] == 22.235080
    assert absorption.WATER_VAPOUR_LINES[-1] == (
        1780.0,
        17506.0,
        0.952,
        196.3,
        2.00,
        24.15,
        5.00,
    )


@pytest.mark.parametrize(("frequency_ghz", "gamma_o", "gamma_w"), GAMMA_EXAMPLES)
def test_the_specific_attenuation_reproduces_the_itu_examples(
    frequency_ghz: float, gamma_o: float, gamma_w: float
) -> None:
    temperature = 288.15
    vapour = absorption.vapour_pressure_from_density_hpa(7.5, temperature)
    oxygen, water = absorption.specific_attenuation_db_per_km(
        frequency_ghz,
        dry_pressure_hpa=1013.25,
        vapour_pressure_hpa=vapour,
        temperature_k=temperature,
    )
    assert _close(float(oxygen[0]), gamma_o), (float(oxygen[0]), gamma_o)
    assert _close(float(water[0]), gamma_w), (float(water[0]), gamma_w)


@pytest.mark.parametrize("row", _rows(SLANT_EXAMPLES))
def test_the_slant_path_attenuation_reproduces_the_itu_examples(
    row: tuple[float, ...],
) -> None:
    frequency, elevation, density, pressure, temperature, height, column, total = row
    vapour = absorption.vapour_pressure_from_density_hpa(density, temperature)
    oxygen, water = absorption.zenith_attenuation_db(
        frequency,
        dry_pressure_hpa=pressure,
        vapour_pressure_hpa=vapour,
        temperature_k=temperature,
        water_vapour="integrated_water_vapour",
        integrated_water_vapour_kg_per_m2=column,
        station_height_km=height,
    )
    slant = float(oxygen[0] + water[0]) / math.sin(math.radians(elevation))
    assert _close(slant, total), (slant, total)


@pytest.mark.parametrize("row", _rows(ZENITH_WATER_EXAMPLES))
def test_the_integrated_water_vapour_method_reproduces_the_itu_examples(
    row: tuple[float, ...],
) -> None:
    frequency, height, column, expected = row
    value = absorption.integrated_water_vapour_zenith_attenuation_db(
        frequency,
        integrated_water_vapour_kg_per_m2=column,
        station_height_km=height,
    )
    assert _close(float(value[0]), expected), (float(value[0]), expected)


def test_the_oxygen_height_is_capped_below_seventy_gigahertz() -> None:
    """Eq. (35a): ``h_o <= 10.7 r_p^0.3`` for ``f < 70`` GHz, and only there."""
    kwargs = {
        "dry_pressure_hpa": 1013.25,
        "vapour_pressure_hpa": 0.0,
        "temperature_k": 288.15,
    }
    cap = 10.7 * 1.0**0.3
    below = absorption.oxygen_equivalent_height_km(
        np.linspace(1.0, 69.9, 400), **kwargs
    )
    assert float(below.max()) <= cap


def test_the_water_vapour_height_is_the_transcribed_closed_form() -> None:
    """Eqs. (35b)-(38) at one point, written out term by term.

    No ITU validation example exercises the surface-density method, so this is
    a transcription check only: it fixes the formula against later edits; no
    independent value for it was found.
    """
    frequency, pressure, temperature, density = 10.0, 1000.0, 290.0, 10.0
    vapour = density * temperature / 216.7
    rp = (pressure + vapour) / 1013.25
    sigma = 1.013 / (1.0 + math.exp(-8.6 * (rp - 0.57)))
    offset = 1.9298 - 0.04166 * (temperature - 273.15) + 0.0517 * density
    scale = 1.1674 - 0.00622 * (temperature - 273.15) + 0.0063 * density
    expected = offset + scale * sum(
        a * sigma / ((frequency - centre) ** 2 + b * sigma)
        for centre, a, b in absorption.WATER_VAPOUR_HEIGHT_LINES
    )
    value = absorption.water_vapour_equivalent_height_km(
        frequency,
        dry_pressure_hpa=pressure,
        vapour_pressure_hpa=vapour,
        temperature_k=temperature,
    )
    assert float(value[0]) == pytest.approx(expected, rel=1e-14)


@pytest.mark.parametrize("frequency_ghz", [1.0, 10.0, 21.7, 22.8, 118.0, 350.0])
def test_annex_2_accepts_frequencies_inside_its_range(frequency_ghz: float) -> None:
    assert (
        absorption.refuse_outside_annex2_range(frequency_ghz, context="t")[0]
        == frequency_ghz
    )


@pytest.mark.parametrize(
    ("frequency_ghz", "match"),
    [
        (0.15, "outside"),
        (0.999, "outside"),
        (350.5, "outside"),
        (22.0, "22.23508"),
        (60.0, "line centre"),
        (118.5, "118.750334"),
        (183.5, "183.310087"),
    ],
)
def test_annex_2_refuses_what_the_recommendation_does_not_cover(
    frequency_ghz: float, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        absorption.refuse_outside_annex2_range(frequency_ghz, context="t")


def test_a_decibel_is_converted_to_a_power_opacity() -> None:
    """``A_dB = 10 log10(exp(tau))``: 10 dB of attenuation is ``tau = ln 10``."""
    assert 10.0 * absorption.DB_TO_POWER_OPACITY == pytest.approx(
        math.log(10.0), rel=1e-15
    )
