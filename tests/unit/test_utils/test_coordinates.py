"""Angular separation and zenith angle/azimuth, against 50-digit references.

The references build unit vectors with mpmath and take the angle between them,
or their components along a site's own east, north and up; neither uses the
spherical formulas of ``radiosim.utils.coordinates``.
"""

from __future__ import annotations

from collections.abc import Iterator

import mpmath as mp
import numpy as np
import pytest

from radiosim.utils.coordinates import angular_separation_deg, radec_to_za_az

MAS_PER_DEG = 3.6e6


@pytest.fixture(autouse=True)
def fifty_digits() -> Iterator[None]:
    with mp.workdps(50):
        yield


def _rad(degrees: float) -> mp.mpf:
    return mp.mpf(float(degrees)) * mp.pi / 180


def _unit(ra_deg: float, dec_deg: float) -> mp.matrix:
    ra, dec = _rad(ra_deg), _rad(dec_deg)
    return mp.matrix([mp.cos(dec) * mp.cos(ra), mp.cos(dec) * mp.sin(ra), mp.sin(dec)])


def _exact_separation_deg(a: tuple[float, float], b: tuple[float, float]) -> mp.mpf:
    first, second = _unit(*a), _unit(*b)
    return 2 * mp.atan2(mp.norm(first - second), mp.norm(first + second)) * 180 / mp.pi


def _exact_za_az(
    direction: tuple[float, float], zenith: tuple[float, float]
) -> tuple[mp.mpf, mp.mpf]:
    ra, dec = _rad(zenith[0]), _rad(zenith[1])
    vector = _unit(*direction)
    basis = mp.matrix(
        [
            [-mp.sin(ra), mp.cos(ra), 0],
            [-mp.sin(dec) * mp.cos(ra), -mp.sin(dec) * mp.sin(ra), mp.cos(dec)],
            [mp.cos(dec) * mp.cos(ra), mp.cos(dec) * mp.sin(ra), mp.sin(dec)],
        ]
    )
    east, north, up = basis * vector
    return mp.atan2(mp.hypot(east, north), up), mp.atan2(east, north) % (2 * mp.pi)


def _az_error(actual: float, exact: mp.mpf) -> float:
    difference = abs(mp.mpf(float(actual)) - exact)
    return float(min(difference, 2 * mp.pi - difference))


def _pairs(separation_mas: float, count: int = 50):
    rng = np.random.default_rng(72)
    step = separation_mas / MAS_PER_DEG
    for _ in range(count):
        ra, dec = rng.uniform(0.0, 360.0), rng.uniform(-85.0, 85.0)
        turn = rng.uniform(0.0, 2.0 * np.pi)
        yield (
            (ra, dec),
            (
                ra + step * np.sin(turn) / np.cos(np.deg2rad(dec)),
                dec + step * np.cos(turn),
            ),
        )


@pytest.mark.parametrize("separation_mas", [1e-3, 1.0, 1e3, 3.6e6])
def test_a_small_separation_is_relatively_exact(separation_mas: float) -> None:
    for first, second in _pairs(separation_mas):
        exact = _exact_separation_deg(first, second)
        actual = mp.mpf(float(angular_separation_deg(*first, *second)))
        # The two positions' own float64 difference is exact, so what is left
        # is a few roundings.
        assert abs(actual - exact) <= mp.mpf("2e-15") * exact


@pytest.mark.parametrize("supplement_mas", [1e-3, 1.0, 1e3, 3.6e6])
def test_a_separation_near_180_degrees_resolves_its_supplement(
    supplement_mas: float,
) -> None:
    for first, near in _pairs(supplement_mas):
        second = (near[0] + 180.0, -near[1])
        exact = _exact_separation_deg(first, second)
        actual = mp.mpf(float(angular_separation_deg(*first, *second)))
        # 180 degrees itself is stored to 1.4e-14 degrees, 5e-8 mas.
        assert abs(actual - exact) * MAS_PER_DEG < 5e-7


def test_separation_of_equal_wrapped_and_antipodal_positions() -> None:
    assert angular_separation_deg(123.4, -56.7, 123.4, -56.7) == 0.0
    assert angular_separation_deg(359.5, 10.0, -0.5, 10.0) == 0.0
    assert angular_separation_deg(30.0, 40.0, 210.0, -40.0) == pytest.approx(
        180.0, abs=3e-14
    )
    assert angular_separation_deg(0.0, 90.0, 137.0, -90.0) == pytest.approx(
        180.0, abs=3e-14
    )


@pytest.mark.parametrize("zenith_dec", [-90.0, 90.0])
def test_azimuth_at_a_pole_is_measured_from_the_zenith_meridian(
    zenith_dec: float,
) -> None:
    ra = np.arange(0.0, 360.0, 60.0)
    dec = np.linspace(-80.0, 80.0, ra.size)
    za, az = radec_to_za_az(ra, dec, 10.0, zenith_dec)

    for index in range(ra.size):
        exact_za, exact_az = _exact_za_az((ra[index], dec[index]), (10.0, zenith_dec))
        assert float(abs(mp.mpf(float(za[index])) - exact_za)) < 1e-15
        assert _az_error(az[index], exact_az) < 2e-15
    # Seen from the south pole azimuth runs with right ascension, from the north
    # pole against it; the zenith's own meridian is north at one, south at the
    # other.
    expected = ra - 10.0 if zenith_dec < 0 else 190.0 - ra
    np.testing.assert_allclose(np.rad2deg(az), expected % 360.0, atol=1e-12)


def test_the_pole_continues_the_azimuth_of_sites_next_to_it() -> None:
    ra = np.arange(0.0, 360.0, 25.0)
    dec = np.full(ra.size, -40.0)
    for pole in (-90.0, 90.0):
        _, at_pole = radec_to_za_az(ra, dec, 10.0, pole)
        _, beside = radec_to_za_az(ra, dec, 10.0, pole * (1.0 - 1e-9))
        assert np.abs(np.angle(np.exp(1j * (at_pole - beside)))).max() < 1e-8


@pytest.mark.parametrize("za_rad", [1e-9, 1e-7, 1e-4, 0.1])
def test_directions_close_to_the_zenith_keep_angle_and_azimuth(za_rad: float) -> None:
    for zenith, direction in _pairs(np.rad2deg(za_rad) * MAS_PER_DEG):
        za, az = radec_to_za_az(
            np.array([direction[0]]), np.array([direction[1]]), *zenith
        )
        exact_za, exact_az = _exact_za_az(direction, zenith)
        assert abs(mp.mpf(float(za[0])) - exact_za) <= mp.mpf("2e-15") * exact_za
        assert _az_error(az[0], exact_az) < 5e-15


@pytest.mark.parametrize("offset_deg", [1e-9, 1e-6, 1e-3])
def test_azimuth_beside_the_antipode_of_the_zenith(offset_deg: float) -> None:
    """Due east and west of the antipode, north is all that can be in error.

    It is of second order in the offset there, so a north formed by cancelling
    terms of order one is wrong by 1e-16 / offset in azimuth.
    """
    for zenith_dec in np.linspace(-85.0, 85.0, 35):
        for sign in (-1.0, 1.0):
            direction = (180.0 + sign * offset_deg, -zenith_dec)
            za, az = radec_to_za_az(
                np.array([direction[0]]), np.array([direction[1]]), 0.0, zenith_dec
            )
            exact_za, exact_az = _exact_za_az(direction, (0.0, zenith_dec))
            assert float(abs(mp.mpf(float(za[0])) - exact_za)) < 1e-15
            assert _az_error(az[0], exact_az) < 2e-15


def test_random_directions_match_the_reference() -> None:
    rng = np.random.default_rng(5)
    for _ in range(200):
        zenith = (rng.uniform(0.0, 360.0), rng.uniform(-90.0, 90.0))
        direction = (rng.uniform(-180.0, 360.0), rng.uniform(-90.0, 90.0))
        za, az = radec_to_za_az(
            np.array([direction[0]]), np.array([direction[1]]), *zenith
        )
        exact_za, exact_az = _exact_za_az(direction, zenith)
        assert float(abs(mp.mpf(float(za[0])) - exact_za)) < 2e-15
        assert _az_error(az[0], exact_az) * float(mp.sin(exact_za)) < 2e-15


def test_the_exact_zenith_has_angle_and_azimuth_zero() -> None:
    for zenith in ((10.0, -30.7), (350.0, 90.0), (0.0, -90.0)):
        za, az = radec_to_za_az(np.array([zenith[0]]), np.array([zenith[1]]), *zenith)
        assert za[0] == 0.0
        assert az[0] == 0.0
