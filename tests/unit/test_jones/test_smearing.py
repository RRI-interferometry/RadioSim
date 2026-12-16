"""The ``Q`` term's two smearing envelopes and their bounds.

Bridle & Schwab 1999 and TMS 2017 Section 6.4, with every reference value
derived in the test body -- twice over,
where it matters: once from the closed form written out by hand, and once from a
numerical average of the *solver's own* phase over the channel and over the
integration.  The second oracle is what makes this file more than a restatement
of the implementation: it decorrelates the visibility the way an instrument
does, by averaging, and asks whether the analytic envelope agrees.

Asserted here: ``Q <= 1``
always; ``Q > 0`` below the first sinc zero; ``Q = 1`` exactly at the phase
centre for the *bandwidth* factor; the *time* factor at the zenith is near 1
only on a baseline with no East-West component, because RadioSim's phase centre
is the fixed zenith and the sky moves through it. The time envelope's fringe
rate is checked against the fringe averaged over the integration at Astropy's
apparent positions, which share no code with the rate.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from radiosim.backends import get_backend
from radiosim.core.jones.baseline_errors import SmearingFactorJones
from radiosim.core.jones_errors import InvalidJonesConfigError, JonesEvaluationError
from tests.unit.test_core.test_jones_resolution import resolve_for

_BACKEND = get_backend("numpy")

#: The shipped fixture's site, geodetic (WGS84).
_LATITUDE_RAD = math.radians(-30.72152)
_LONGITUDE_RAD = math.radians(21.4283)
_HEIGHT_M = 1051.69

#: One sample grid the tests resolve every term against.
_FREQUENCIES = np.array([1.0e8, 1.1e8], dtype=np.float64)
_WIDTHS = np.array([1.0e6, 4.0e6], dtype=np.float64)
_INTEGRATIONS = np.array([10.0, 10.0], dtype=np.float64)
_TIMES_MJD = np.array([60_676.0, 60_676.0 + 10.0 / 86_400.0], dtype=np.float64)

_SPEED_OF_LIGHT = 299_792_458.0


def _term(
    *,
    bandwidth: bool = True,
    time: bool = True,
    widths: np.ndarray = _WIDTHS,
    integrations: np.ndarray = _INTEGRATIONS,
) -> SmearingFactorJones:
    return SmearingFactorJones(
        bandwidth_smearing=bandwidth,
        time_smearing=time,
        channel_frequencies_hz=_FREQUENCIES,
        channel_widths_hz=np.asarray(widths, dtype=np.float64),
        integration_time_s=np.asarray(integrations, dtype=np.float64),
        sample_times_mjd=_TIMES_MJD,
        longitude_rad=_LONGITUDE_RAD,
        latitude_rad=_LATITUDE_RAD,
        height_m=_HEIGHT_M,
        non_geometric_delays=None,
    )


def _directions_from_equatorial(
    hour_angle_rad: np.ndarray,
    dec_rad: np.ndarray,
    *,
    latitude_rad: float = _LATITUDE_RAD,
):
    """Return a batch built from the standard equatorial-to-ENU transform.

    Written out here rather than taken from the production helper, because the
    direction cosines are half of what the smearing envelopes are a statement
    about::

        l = -cos(dec) sin(H)
        m =  cos(lat) sin(dec) - sin(lat) cos(dec) cos(H)
        n =  sin(lat) sin(dec) + cos(lat) cos(dec) cos(H)
    """
    from radiosim.core.jones.directions import DirectionBatch

    hour_angle = np.asarray(hour_angle_rad, dtype=np.float64)
    dec = np.asarray(dec_rad, dtype=np.float64)
    sin_lat = math.sin(latitude_rad)
    cos_lat = math.cos(latitude_rad)

    dir_l = -np.cos(dec) * np.sin(hour_angle)
    dir_m = cos_lat * np.sin(dec) - sin_lat * np.cos(dec) * np.cos(hour_angle)
    dir_n = sin_lat * np.sin(dec) + cos_lat * np.cos(dec) * np.cos(hour_angle)
    altitude = np.arcsin(np.clip(dir_n, -1.0, 1.0))
    azimuth = np.arctan2(dir_l, dir_m)

    return DirectionBatch(
        alt_rad=altitude,
        az_rad=azimuth,
        dir_l=dir_l,
        dir_m=dir_m,
        dir_n=dir_n,
        ra_rad=np.mod(-hour_angle, 2.0 * np.pi),
        dec_rad=dec,
        hour_angle_rad=hour_angle,
        n_dir=int(dec.size),
    )


def _factor(
    term: SmearingFactorJones,
    *,
    uvw_wavelengths: np.ndarray,
    directions,
    freq_idx: int = 0,
    time_idx: int = 0,
    dtype: Any = np.float64,
) -> np.ndarray:
    pairs = tuple((0, index + 1) for index in range(len(uvw_wavelengths)))
    return np.asarray(
        term.compute_baseline_factor(
            baseline_pairs=pairs,
            baseline_uvw_wavelengths=np.asarray(uvw_wavelengths, dtype=np.float64),
            directions=directions,
            frequency_hz=float(_FREQUENCIES[freq_idx]),
            freq_idx=freq_idx,
            time_mjd=float(_TIMES_MJD[time_idx]),
            time_idx=time_idx,
            backend=_BACKEND,
            dtype=dtype,
        )
    )


def _residual_delay_s(uvw_wavelengths, directions, frequency_hz: float) -> np.ndarray:
    """``(u l + v m + w (n - 1)) / nu`` -- the delay the correlator did not remove."""
    uvw = np.asarray(uvw_wavelengths, dtype=np.float64)
    return (
        uvw[:, 0:1] * directions.dir_l
        + uvw[:, 1:2] * directions.dir_m
        + uvw[:, 2:3] * (directions.dir_n - 1.0)
    ) / float(frequency_hz)


# ---------------------------------------------------------------------------
# The closed forms, against the numerical average they approximate
# ---------------------------------------------------------------------------


def test_the_bandwidth_envelope_is_the_sinc_of_the_residual_delay() -> None:
    """``sinc(pi dnu tau_res)``, with ``tau_res`` measured from the phase centre.

    Written against the kernel's own phase, ``exp(-2 pi i (u l + v m + w (n-1)))``:
    the ``-1`` is what makes the residual delay vanish at the phase centre, and
    a ``tau = b.s/c`` written without it would make the envelope less than one
    at zenith on a baseline with any vertical component at all.
    """
    uvw = np.array([[120.0, -35.0, 4.0], [3.0, 900.0, -12.0]], dtype=np.float64)
    directions = _directions_from_equatorial(
        np.array([0.0, 0.05, -0.2, 0.4]),
        np.array([_LATITUDE_RAD, _LATITUDE_RAD + 0.1, -0.2, 0.6]),
    )
    term = _term(time=False)

    factor = _factor(term, uvw_wavelengths=uvw, directions=directions)

    delay = _residual_delay_s(uvw, directions, float(_FREQUENCIES[0]))
    expected = np.sinc(float(_WIDTHS[0]) * delay)
    np.testing.assert_allclose(factor, expected, rtol=1e-14, atol=0.0)


def test_the_bandwidth_envelope_matches_a_numerical_channel_average() -> None:
    """The independent oracle: average the phase across the channel and look.

    A top-hat channel of width ``dnu`` centred on ``nu0`` decorrelates a source
    whose residual delay is ``tau`` by exactly the mean of ``exp(-2 pi i nu tau)``
    over the channel, which is ``sinc(pi dnu tau)`` times the phase at the
    centre.  This computes that mean by quadrature over the *solver's* phase
    expression and compares its modulus to the envelope.
    """
    uvw_centre = np.array([[600.0, -220.0, 15.0]], dtype=np.float64)
    directions = _directions_from_equatorial(
        np.array([0.03, 0.12, -0.25]),
        np.array([_LATITUDE_RAD + 0.05, -0.35, 0.25]),
    )
    term = _term(time=False)
    factor = _factor(term, uvw_wavelengths=uvw_centre, directions=directions)

    centre = float(_FREQUENCIES[0])
    width = float(_WIDTHS[0])
    offsets = np.linspace(-0.5, 0.5, 20_001) * width
    channel = centre + offsets

    # (u, v, w) are in wavelengths, so they scale with frequency; the geometry
    # in metres is what stays fixed across the channel.
    uvw_metres = uvw_centre * (_SPEED_OF_LIGHT / centre)
    averaged = []
    for index in range(directions.n_dir):
        path_m = (
            uvw_metres[0, 0] * directions.dir_l[index]
            + uvw_metres[0, 1] * directions.dir_m[index]
            + uvw_metres[0, 2] * (directions.dir_n[index] - 1.0)
        )
        phases = np.exp(-2j * np.pi * channel * path_m / _SPEED_OF_LIGHT)
        mean = np.trapezoid(phases, channel) / width
        centre_phase = np.exp(-2j * np.pi * centre * path_m / _SPEED_OF_LIGHT)
        averaged.append((mean / centre_phase).real)

    np.testing.assert_allclose(factor[0], np.array(averaged), rtol=1e-8, atol=1e-12)


#: Sidereal rate used only to size the first-order floor of the oracle below,
#: with margin (the apparent rate stays within 1e-4 of it).
_OMEGA_BOUND_RAD_S = 7.2921151e-5 * 1.0001


def _astropy_directions(coords, times) -> np.ndarray:
    """``(..., 3)`` ENU direction cosines from Astropy ``AltAz`` (pressure 0)."""
    from astropy import units as u
    from astropy.coordinates import AltAz, EarthLocation

    location = EarthLocation.from_geodetic(
        _LONGITUDE_RAD * u.rad, _LATITUDE_RAD * u.rad, _HEIGHT_M * u.m
    )
    horizontal = coords.transform_to(
        AltAz(obstime=times, location=location, pressure=0 * u.hPa)
    )
    alt = np.asarray(horizontal.alt.rad)
    az = np.asarray(horizontal.az.rad)
    return np.stack(
        [np.cos(alt) * np.sin(az), np.cos(alt) * np.cos(az), np.sin(alt)], axis=-1
    )


def _batch(directions: np.ndarray, coords):
    from radiosim.core.jones.directions import DirectionBatch

    return DirectionBatch(
        alt_rad=np.arcsin(directions[:, 2]),
        az_rad=np.arctan2(directions[:, 0], directions[:, 1]),
        dir_l=directions[:, 0],
        dir_m=directions[:, 1],
        dir_n=directions[:, 2],
        ra_rad=np.asarray(coords.ra.rad),
        dec_rad=np.asarray(coords.dec.rad),
        hour_angle_rad=np.zeros(directions.shape[0]),
        n_dir=directions.shape[0],
    )


@pytest.mark.parametrize("tracked", [False, True], ids=["zenith-drift", "tracked"])
def test_the_time_envelope_matches_the_fringe_averaged_at_astropy_positions(
    tracked: bool,
) -> None:
    """The fringe rate, against an average that differentiates nothing.

    The oracle evaluates ``exp(-2 pi i b.(s(t) - c(t)) / lambda)`` at Astropy's
    apparent positions (``AltAz``, pressure 0, under the pinned IERS table) on
    2001 instants across the integration, with ``c`` the zenith or a tracked
    ICRS centre carried through the same transform, averages it by Simpson's
    rule and divides by the central phase. The envelope is the first-order
    (constant-rate) model, so the bound is ten times its truncation floor:
    the cubic phase term ``|phi3| dt^3 / 192`` plus the squared quadratic term
    ``(|phi2| dt^2 / 8)^2 / 2``, with ``|phi_k| <= 2 pi (|b|/lambda) omega^k``.
    The earlier rigid rotation about the geodetic site pole at a fixed rate
    missed this average by 3.0e-7 (zenith drift) and 1.2e-7 (tracked) against
    the 2.1e-9 bound; the current law meets it to 1.8e-11 and 1.3e-11.
    """
    from astropy import units as u
    from astropy.coordinates import SkyCoord
    from astropy.time import Time, TimeDelta
    from scipy.integrate import simpson

    from radiosim.core.iers import pinned_earth_orientation

    # Long baselines and a short integration keep the first-order floor small
    # (2.1e-10 here) while the envelope still smears by more than 2 %.
    uvw = np.array(
        [[4000.0, -1500.0, 250.0], [-1200.0, 3800.0, -100.0], [2500.0, 2500.0, 50.0]],
        dtype=np.float64,
    )
    integration = 1.0
    centre_time = Time(_TIMES_MJD[0], format="mjd", scale="utc")
    with pinned_earth_orientation():
        lst = centre_time.sidereal_time("apparent", longitude=21.4283 * u.deg).rad
        coords = SkyCoord(
            (lst + np.array([0.0, 0.6, -0.9, 0.3])) * u.rad,
            (_LATITUDE_RAD + np.array([0.0, -0.15, 0.35, 0.5])) * u.rad,
        )
        phase_centre = SkyCoord(lst * u.rad, (_LATITUDE_RAD + 0.2) * u.rad)
        directions = _astropy_directions(coords, centre_time)
        offsets = np.linspace(-0.5, 0.5, 2001) * integration
        instants = centre_time + TimeDelta(offsets, format="sec")
        path = np.stack([_astropy_directions(coords, t) for t in instants])
        if tracked:
            centre = np.stack([_astropy_directions(phase_centre, t) for t in instants])
            centre_now = _astropy_directions(phase_centre, centre_time)
            relative = path - centre[:, None, :]
        else:
            centre_now = None
            relative = path - np.array([0.0, 0.0, 1.0])
    phases = np.exp(-2j * np.pi * np.einsum("ksj,bj->kbs", relative, uvw))
    average = simpson(phases, x=offsets, axis=0) / integration
    oracle = average / phases[offsets.size // 2]

    term = _term(bandwidth=False, integrations=np.array([integration, integration]))
    factor = np.asarray(
        term.compute_baseline_factor(
            baseline_pairs=((0, 1), (0, 2), (0, 3)),
            baseline_uvw_wavelengths=uvw,
            directions=_batch(directions, coords),
            frequency_hz=float(_FREQUENCIES[0]),
            freq_idx=0,
            time_mjd=float(_TIMES_MJD[0]),
            time_idx=0,
            backend=_BACKEND,
            dtype=np.float64,
            phase_center_enu=None if centre_now is None else centre_now.reshape(3),
        )
    )
    scale = 2.0 * math.pi * float(np.linalg.norm(uvw, axis=1).max())
    phi2 = scale * _OMEGA_BOUND_RAD_S**2
    phi3 = scale * _OMEGA_BOUND_RAD_S**3
    floor = phi3 * integration**3 / 192.0 + 0.5 * (phi2 * integration**2 / 8.0) ** 2
    assert float(np.min(factor)) < 0.99  # the case smears
    np.testing.assert_allclose(factor, oracle.real, rtol=0.0, atol=10.0 * floor)


def test_the_sky_rotation_is_the_exact_angle_turned_per_second() -> None:
    """``omega`` against the rotation angle itself, not a difference quotient.

    The oracle takes ERFA's celestial-to-terrestrial matrix 5 s either side of
    the sample and reads the angle of the rotation between them with
    ``arctan2``, which is exact for any angle; over 10 s the rate is constant
    far below the bound. A plain 1 s central difference is low by
    ``(omega h)^2 / 6 = 8.9e-10`` of the rate, so the 4e-10 bound holds only
    with the Richardson step. Rounding in the time scales moves the two apart by
    up to 2.1e-10 (measured at 14 epochs in 2024-2026; 1.2e-10 at this one).
    """
    import erfa
    from astropy import units as u
    from astropy.time import Time, TimeDelta
    from astropy.utils import iers

    from radiosim.core.iers import pinned_earth_orientation
    from radiosim.core.jones.baseline_errors import apparent_sky_motion_enu

    half = 5.0
    with pinned_earth_orientation():
        times = Time(_TIMES_MJD[0], format="mjd", scale="utc") + TimeDelta(
            [-half, half], format="sec"
        )
        tt, ut1 = times.tt, times.ut1
        xp, yp = iers.earth_orientation_table.get().pm_xy(times)
        before, after = erfa.c2t06a(
            tt.jd1, tt.jd2, ut1.jd1, ut1.jd2, xp.to_value(u.rad), yp.to_value(u.rad)
        )
    turned = after @ before.T
    axial = 0.5 * np.array(
        [
            turned[2, 1] - turned[1, 2],
            turned[0, 2] - turned[2, 0],
            turned[1, 0] - turned[0, 1],
        ]
    )
    angle = math.atan2(float(np.linalg.norm(axial)), 0.5 * (np.trace(turned) - 1.0))

    omega, _ = apparent_sky_motion_enu(
        _TIMES_MJD[:1],
        longitude_rad=_LONGITUDE_RAD,
        latitude_rad=_LATITUDE_RAD,
        height_m=_HEIGHT_M,
    )
    assert float(np.linalg.norm(omega[0])) == pytest.approx(
        angle / (2.0 * half), rel=4e-10, abs=0.0
    )


def test_the_two_envelopes_multiply() -> None:
    """``Q = Q_bandwidth * Q_time``, and each is selectable on its own."""
    uvw = np.array([[500.0, 300.0, -20.0]], dtype=np.float64)
    directions = _directions_from_equatorial(
        np.array([0.2, -0.5]), np.array([-0.1, 0.4])
    )

    both = _factor(_term(), uvw_wavelengths=uvw, directions=directions)
    bandwidth = _factor(_term(time=False), uvw_wavelengths=uvw, directions=directions)
    time = _factor(_term(bandwidth=False), uvw_wavelengths=uvw, directions=directions)

    np.testing.assert_allclose(both, bandwidth * time, rtol=1e-15, atol=0.0)
    assert float(np.max(np.abs(bandwidth - 1.0))) > 1e-6
    assert float(np.max(np.abs(time - 1.0))) > 1e-9


# ---------------------------------------------------------------------------
# Bounds, the phase centre, and the limits
# ---------------------------------------------------------------------------


def test_the_envelope_never_exceeds_one_anywhere() -> None:
    """The bound that holds without qualification."""
    rng = np.random.default_rng(7)
    uvw = rng.normal(scale=2_000.0, size=(11, 3))
    directions = _directions_from_equatorial(
        rng.uniform(-np.pi, np.pi, 64), rng.uniform(-1.4, 1.4, 64)
    )

    factor = _factor(_term(), uvw_wavelengths=uvw, directions=directions)

    assert float(np.max(factor)) <= 1.0
    assert np.all(np.isfinite(factor))


def test_the_bandwidth_envelope_is_exactly_one_at_the_phase_centre() -> None:
    """The phase-centre clause, for the factor it holds of exactly.

    The phase centre is the zenith: ``l = m = 0``, ``n = 1``.  The residual
    delay is exactly zero there for every baseline, including one with a large
    vertical component, and ``numpy.sinc(0)`` is exactly ``1``.
    """
    zenith = _directions_from_equatorial(np.array([0.0]), np.array([_LATITUDE_RAD]))
    uvw = np.array([[900.0, -400.0, 250.0]], dtype=np.float64)

    factor = _factor(_term(time=False), uvw_wavelengths=uvw, directions=zenith)

    assert factor.shape == (1, 1)
    assert factor[0, 0] == 1.0


def test_the_time_envelope_is_one_at_zenith_only_without_an_east_west_arm() -> None:
    """The time-factor clause, and the physics behind it.

    RadioSim's phase centre is the *fixed zenith*, not a tracked source, so a
    source at the zenith still drifts through it during an integration. Its
    residual fringe rate is ``omega u cos(lat)`` up to the pole's polar-motion
    offset and diurnal aberration (a few parts in 1e6 of ``omega``), so a
    North-South arm keeps an envelope within 1e-11 of 1 (not exactly 1: the
    CIP is 1.6e-6 rad from the geodetic pole, so the zenith moves North-South
    a little), while an East-West arm decorrelates its own zenith source by the
    textbook amount.
    """
    zenith = _directions_from_equatorial(np.array([0.0]), np.array([_LATITUDE_RAD]))
    north_south = np.array([[0.0, 900.0, 250.0]], dtype=np.float64)
    east_west = np.array([[900.0, 0.0, 0.0]], dtype=np.float64)
    term = _term(bandwidth=False)

    north_south_factor = float(
        _factor(term, uvw_wavelengths=north_south, directions=zenith)[0, 0]
    )
    assert 1.0 - 1e-11 <= north_south_factor <= 1.0

    east_west_factor = float(
        _factor(term, uvw_wavelengths=east_west, directions=zenith)[0, 0]
    )
    textbook = float(
        np.sinc(
            float(_INTEGRATIONS[0]) * 7.2921151e-5 * 900.0 * math.cos(_LATITUDE_RAD)
        )
    )
    assert east_west_factor < 1.0 - 1e-3
    assert east_west_factor == pytest.approx(textbook, rel=1e-5)


def test_an_autocorrelation_is_never_smeared() -> None:
    """A zero baseline has no delay and no fringe, so both factors are one."""
    directions = _directions_from_equatorial(
        np.array([0.4, -0.9]), np.array([-0.3, 0.5])
    )
    factor = _factor(
        _term(),
        uvw_wavelengths=np.zeros((1, 3), dtype=np.float64),
        directions=directions,
    )

    np.testing.assert_array_equal(factor, np.ones((1, 2)))


def test_the_envelope_approaches_one_as_the_width_and_the_integration_shrink() -> None:
    """``Q -> 1`` as ``dnu -> 0`` and ``dt -> 0``, quadratically.

    The geometry is deliberately in the small-argument regime -- both sinc
    arguments about ``0.05`` -- because that is where the limit is a statement
    about a leading quadratic term.  Beyond the first zero a sinc is not
    monotone at all, which is why the bounds test above asserts ``Q <= 1`` and
    not ``Q > 0``.
    """
    uvw = np.array([[80.0, -30.0, 4.0]], dtype=np.float64)
    directions = _directions_from_equatorial(
        np.array([0.05]), np.array([_LATITUDE_RAD + 0.05])
    )

    losses = []
    for scale in (1.0, 0.5, 0.25):
        term = SmearingFactorJones(
            bandwidth_smearing=True,
            time_smearing=True,
            channel_frequencies_hz=_FREQUENCIES,
            channel_widths_hz=_WIDTHS * scale,
            integration_time_s=_INTEGRATIONS * scale,
            sample_times_mjd=_TIMES_MJD,
            longitude_rad=_LONGITUDE_RAD,
            latitude_rad=_LATITUDE_RAD,
            height_m=_HEIGHT_M,
            non_geometric_delays=None,
        )
        losses.append(
            1.0 - float(_factor(term, uvw_wavelengths=uvw, directions=directions)[0, 0])
        )

    assert losses[0] > losses[1] > losses[2] > 0.0
    # Halving both halves the argument of each sinc, so the loss falls by four.
    # ``5e-3`` and not machine precision: the next term in each sinc expansion is
    # of order ``x^2/20``, which at these arguments is a few parts in a thousand
    # of the leading one, and asserting exactly four would be asserting that the
    # envelope is a parabola rather than a sinc.
    np.testing.assert_allclose(losses[0] / losses[1], 4.0, rtol=5e-3)
    np.testing.assert_allclose(losses[1] / losses[2], 4.0, rtol=5e-3)


def test_a_longer_baseline_decorrelates_more_toward_the_field_edge() -> None:
    """A structural test: monotonic in baseline length.

    The three baselines here are the same direction at three lengths, so any
    ``u``/``v`` transposition or sign error breaks the ordering rather than
    merely shifting it.
    """
    directions = _directions_from_equatorial(
        np.array([0.0, 0.25, 0.5]),
        np.array([_LATITUDE_RAD, _LATITUDE_RAD + 0.25, _LATITUDE_RAD + 0.5]),
    )
    uvw = np.array(
        [[100.0, 60.0, 5.0], [400.0, 240.0, 20.0], [1_600.0, 960.0, 80.0]],
        dtype=np.float64,
    )

    factor = _factor(_term(), uvw_wavelengths=uvw, directions=directions)

    # At the phase centre (the first direction) the bandwidth factor is one on
    # every baseline; away from it the ordering is strict and in the right
    # direction.
    for direction_index in (1, 2):
        column = factor[:, direction_index]
        assert column[0] > column[1] > column[2]
    assert float(factor[2, 2]) < 0.999


# ---------------------------------------------------------------------------
# Q6 -- the channel width and the integration time come from the resolved grids
# ---------------------------------------------------------------------------


def test_each_channel_smears_by_its_own_declared_width() -> None:
    """The width is per channel, and it is the *declared* one.

    The two channels of the fixture grid here carry widths that differ by a
    factor of four while their centres differ by ten percent, so a term that
    used the channel *spacing* -- or the first channel's width everywhere --
    gives a visibly different answer from the one asserted.
    """
    uvw = np.array([[700.0, -250.0, 30.0]], dtype=np.float64)
    directions = _directions_from_equatorial(np.array([0.3]), np.array([0.1]))
    term = _term(time=False)

    first = _factor(term, uvw_wavelengths=uvw, directions=directions, freq_idx=0)
    second = _factor(term, uvw_wavelengths=uvw, directions=directions, freq_idx=1)

    for index, factor in ((0, first), (1, second)):
        delay = _residual_delay_s(uvw, directions, float(_FREQUENCIES[index]))
        np.testing.assert_allclose(
            factor,
            np.sinc(float(_WIDTHS[index]) * delay),
            rtol=1e-14,
            atol=0.0,
        )
    assert abs(float(first[0, 0]) - float(second[0, 0])) > 1e-3


def test_each_sample_smears_by_its_own_integration_time() -> None:
    """The time axis of the same rule: sample ``k`` reads integration ``k``.

    Swapping one sample's integration changes only that sample's envelope, bit
    for bit, whatever the fringe-rate law.
    """
    uvw = np.array([[700.0, -250.0, 30.0]], dtype=np.float64)
    directions = _directions_from_equatorial(np.array([0.3]), np.array([0.1]))
    mixed = _term(bandwidth=False, integrations=np.array([10.0, 40.0]))
    short = _term(bandwidth=False, integrations=np.array([10.0, 10.0]))
    long = _term(bandwidth=False, integrations=np.array([40.0, 40.0]))

    def at(term: SmearingFactorJones, time_idx: int) -> np.ndarray:
        return _factor(
            term, uvw_wavelengths=uvw, directions=directions, time_idx=time_idx
        )

    np.testing.assert_array_equal(at(mixed, 0), at(short, 0))
    np.testing.assert_array_equal(at(mixed, 1), at(long, 1))
    assert abs(float(at(mixed, 1)[0, 0]) - float(at(short, 1)[0, 0])) > 1e-3


def test_a_grid_index_the_term_was_not_resolved_against_is_refused() -> None:
    """Reading channel 2's width for channel 5 is exactly the silent defect."""
    term = _term()
    uvw = np.array([[100.0, 0.0, 0.0]], dtype=np.float64)
    directions = _directions_from_equatorial(np.array([0.1]), np.array([0.1]))

    with pytest.raises(JonesEvaluationError):
        term.compute_baseline_factor(
            baseline_pairs=((0, 1),),
            baseline_uvw_wavelengths=uvw,
            directions=directions,
            frequency_hz=float(_FREQUENCIES[0]),
            freq_idx=7,
            time_mjd=float(_TIMES_MJD[0]),
            time_idx=0,
            backend=_BACKEND,
            dtype=np.float64,
        )

    with pytest.raises(JonesEvaluationError) as caught:
        term.compute_baseline_factor(
            baseline_pairs=((0, 1),),
            baseline_uvw_wavelengths=uvw,
            directions=directions,
            frequency_hz=1.23e8,
            freq_idx=0,
            time_mjd=float(_TIMES_MJD[0]),
            time_idx=0,
            backend=_BACKEND,
            dtype=np.float64,
        )
    assert "Q" in str(caught.value)


# ---------------------------------------------------------------------------
# Declarations, shapes, and rejections
# ---------------------------------------------------------------------------


def test_the_term_declares_what_it_is() -> None:
    term = _term()

    assert term.name == "Q"
    assert term.term_status == "implemented"
    assert term.is_direction_dependent is True
    assert term.hadamard_target == "envelope"


def test_the_factor_is_returned_in_the_real_dtype_it_was_given() -> None:
    """The envelope is real and multiplies a real Gaussian envelope."""
    uvw = np.array([[300.0, 100.0, 0.0]], dtype=np.float64)
    directions = _directions_from_equatorial(np.array([0.2]), np.array([0.1]))

    for dtype in (np.float64, np.float32):
        factor = _factor(
            _term(), uvw_wavelengths=uvw, directions=directions, dtype=dtype
        )
        assert factor.dtype == dtype


def test_the_factor_is_shaped_by_baseline_and_direction() -> None:
    """``(B, n_dir)`` -- exactly the kernel's ``envelope`` argument shape."""
    uvw = np.array([[300.0, 100.0, 0.0], [50.0, -20.0, 3.0]], dtype=np.float64)
    for n_dir in (1, 5, 23):
        directions = _directions_from_equatorial(
            np.linspace(-0.5, 0.5, n_dir), np.linspace(-0.2, 0.6, n_dir)
        )
        assert _factor(_term(), uvw_wavelengths=uvw, directions=directions).shape == (
            2,
            n_dir,
        )


def test_a_term_with_both_kinds_disabled_cannot_be_constructed() -> None:
    """The constructor half of the check: an envelope of ones is not a term."""
    with pytest.raises(ValueError):
        SmearingFactorJones(
            bandwidth_smearing=False,
            time_smearing=False,
            channel_frequencies_hz=_FREQUENCIES,
            channel_widths_hz=_WIDTHS,
            integration_time_s=_INTEGRATIONS,
            sample_times_mjd=_TIMES_MJD,
            longitude_rad=_LONGITUDE_RAD,
            latitude_rad=_LATITUDE_RAD,
            height_m=_HEIGHT_M,
            non_geometric_delays=None,
        )


def test_the_constructor_refuses_grids_it_cannot_index() -> None:
    for widths, integrations in (
        (np.array([1.0e6]), _INTEGRATIONS),
        (np.array([1.0e6, -1.0]), _INTEGRATIONS),
        (_WIDTHS, np.array([10.0, 0.0])),
    ):
        with pytest.raises(ValueError):
            SmearingFactorJones(
                bandwidth_smearing=True,
                time_smearing=True,
                channel_frequencies_hz=_FREQUENCIES,
                channel_widths_hz=np.asarray(widths, dtype=np.float64),
                integration_time_s=np.asarray(integrations, dtype=np.float64),
                sample_times_mjd=_TIMES_MJD,
                longitude_rad=_LONGITUDE_RAD,
                latitude_rad=_LATITUDE_RAD,
                height_m=_HEIGHT_M,
                non_geometric_delays=None,
            )


def test_the_constructor_refuses_the_physics_keyword_a_stub_would_swallow() -> None:
    with pytest.raises(TypeError):
        SmearingFactorJones()  # type: ignore[call-arg]


def test_both_kinds_disabled_is_rejected_with_the_r16_message(tmp_path) -> None:
    """The both-disabled message, verbatim."""
    with pytest.raises(InvalidJonesConfigError) as caught:
        resolve_for(
            tmp_path,
            {"Q": {"bandwidth_smearing": False, "time_smearing": False}},
        )

    assert str(caught.value) == (
        "jones.Q is enabled with both smearing kinds disabled; remove the "
        "section instead."
    )


def test_a_resolved_q_reads_the_runs_own_grids(tmp_path) -> None:
    """Neither ``dnu`` nor ``dt`` is a free parameter of the term.

    The shipped fixture is three 1 MHz channels on a 1-second cadence, and that
    is what the resolved term must carry -- not a default, and not anything the
    ``jones.Q`` block could have said.
    """
    resolved = resolve_for(
        tmp_path, {"Q": {"bandwidth_smearing": True, "time_smearing": True}}
    )

    (term,) = resolved.baseline_terms
    assert isinstance(term, SmearingFactorJones)
    np.testing.assert_allclose(term.channel_widths_hz, np.full(3, 1.0e6))
    np.testing.assert_allclose(term.integration_time_s, np.full(2, 1.0))
    assert resolved.chain_terms == ()
    assert resolved.baseline_letters == ("Q",)


def test_a_nonuniform_frequency_grid_keeps_its_declared_widths(tmp_path) -> None:
    """The per-channel width, at the resolution boundary.

    An explicit nonuniform array carries a declared width per channel, and those
    are the widths the term smears by -- not the spacing between the centres,
    which here is different for every pair.
    """
    resolved = resolve_for(
        tmp_path,
        {"Q": {"bandwidth_smearing": True, "time_smearing": False}},
        frequency={
            "mode": "explicit",
            "channel_frequencies_hz": [1.0e8, 1.05e8, 1.3e8],
            "channel_widths_hz": [2.0e6, 5.0e5, 8.0e6],
        },
    )

    (term,) = resolved.baseline_terms
    np.testing.assert_allclose(term.channel_widths_hz, np.array([2.0e6, 5.0e5, 8.0e6]))
    np.testing.assert_allclose(
        term.channel_frequencies_hz, np.array([1.0e8, 1.05e8, 1.3e8])
    )


# ---------------------------------------------------------------------------
# Through the solver
# ---------------------------------------------------------------------------


def _single_source() -> dict[str, Any]:
    """One point source, so a visibility is one direction's and not a sum.

    The amplitude-only property of ``Q`` is a statement about a *direction*: two
    sources that decorrelate by different amounts sum to a visibility whose
    phase has moved, and that is decorrelation rather than an error.  A
    single-source workload is what lets the phase clause be asserted at all.
    """
    from tests.characterization.test_tier6_current_behavior import (
        _workload_point_sources,
    )

    sources = _workload_point_sources(polarized=True, gaussian=False)
    return {
        key: (value[:1] if isinstance(value, np.ndarray) else value)
        for key, value in sources.items()
    }


def _cube(
    tmp_path,
    jones: dict[str, Any] | None,
    *,
    single_source: bool = False,
) -> np.ndarray:
    """Return one point-path cube for the shipped fixture workload."""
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
        solver_components_with_jones(tmp_path, jones)
    )
    sources = (
        _single_source()
        if single_source
        else _workload_point_sources(polarized=True, gaussian=False)
    )
    return np.asarray(
        calculate_visibility(
            instrument=instrument,
            beam_system=beam_system,
            source_arrays=sources,
            location=WORKLOAD_LOCATION,
            time_grid=WORKLOAD_TIME_GRID,
            frequencies=frequencies,
            backend=_BACKEND,
            receptors=receptors,
            jones_terms=jones_terms,
        )
    )


#: The shipped fixture is a single 14 m East-West baseline observing near
#: zenith with 1 MHz channels on a 1-second cadence, so both envelopes are of
#: order ``1e-7`` below one.  Small, and *correct*: it is what that instrument
#: really loses, and inflating it would mean simulating a different array.
_SMEARING = {"Q": {"bandwidth_smearing": True, "time_smearing": True}}


def test_a_configured_smearing_changes_the_visibilities(tmp_path) -> None:
    """A configured term changes the visibilities."""
    clean = _cube(tmp_path, None)
    smeared = _cube(tmp_path, _SMEARING)

    scale = float(np.max(np.abs(clean)))
    assert float(np.max(np.abs(smeared - clean))) / scale > 1e-10
    assert np.all(np.isfinite(smeared))


def test_smearing_reduces_amplitude_and_leaves_every_phase_alone(tmp_path) -> None:
    """The envelope at the solver: it is real, positive here, and ``<= 1``.

    Asserted on the cube rather than on the factor, because the property that
    matters to a user is about the visibility: a smeared visibility is the clean
    one scaled down, with its phase untouched to ``1e-12``.

    One source, deliberately.  With two sources decorrelating by different
    amounts the *sum* does move in phase, by about ``3e-7`` radians on this
    workload -- which is the physics of an average and not a defect in ``Q``, and
    is why the clause is a statement about a direction.
    """
    clean = _cube(tmp_path, None, single_source=True)
    smeared = _cube(tmp_path, _SMEARING, single_source=True)

    nonzero = np.abs(clean) > 0.0
    ratio = np.abs(smeared[nonzero]) / np.abs(clean[nonzero])
    assert float(np.max(ratio)) <= 1.0
    assert float(np.min(ratio)) > 0.0

    phase_shift = np.angle(smeared[nonzero] / clean[nonzero])
    np.testing.assert_allclose(phase_shift, 0.0, rtol=0.0, atol=1e-12)


def test_the_autocorrelation_baseline_is_left_bit_identical(tmp_path) -> None:
    """A zero-length baseline has no delay and no fringe, so ``Q`` is one.

    Bit-identical and not merely close: ``numpy.sinc(0)`` is exactly ``1``, and
    multiplying by it must not perturb the accumulated block at all.  The
    shipped ``correlations: all`` selection puts the two autocorrelations first
    and third, which is what makes this assertable on a real run.
    """
    from tests.unit.test_core.test_jones_resolution import (
        solver_components_with_jones,
    )

    instrument = solver_components_with_jones(tmp_path, _SMEARING)[0]
    pairs = list(instrument.selected_pairs)
    autos = [index for index, (p, q) in enumerate(pairs) if p == q]
    assert autos, pairs

    clean = _cube(tmp_path, None)
    smeared = _cube(tmp_path, _SMEARING)

    for index in autos:
        np.testing.assert_array_equal(smeared[:, index], clean[:, index])
    # ... while the cross baseline in the same run really did move.
    cross = [index for index, (p, q) in enumerate(pairs) if p != q]
    assert any(
        not np.array_equal(smeared[:, index], clean[:, index]) for index in cross
    )


# ---------------------------------------------------------------------------
# The non-geometric delays of the bandwidth envelope
# ---------------------------------------------------------------------------

_CHANNEL_HZ = 150.0e6
_CHANNEL_WIDTH_HZ = 1.0e6


def _both_feeds(antenna: int, delay_s: float) -> list[dict[str, Any]]:
    return [{"antenna": antenna, "feed": feed, "delay_s": delay_s} for feed in (0, 1)]


_DELAY = {
    "Kd": {
        "reference_frequency_hz": 1.4e8,
        "per_antenna": [*_both_feeds(1, 3.0e-7), *_both_feeds(2, -2.0e-7)],
    }
}
#: One antenna for the shared two-antenna fixture.
_PAIR_DELAY = {
    "Kd": {"reference_frequency_hz": 1.4e8, "per_antenna": _both_feeds(1, 3.0e-7)}
}
#: The layout rises by 300 m, so the surface weather carried to each antenna's
#: height gives the antennas different zenith delays.
_TROPOSPHERE = {
    "T": {
        "antenna_geometry": "per_antenna",
        "mapping_function": "niell",
        "geoid_undulation_m": 0.0,
        "minimum_elevation_deg": 1.0,
        "zenith_delay": {"kind": "saastamoinen", "wet_model": "saastamoinen"},
        "surface_meteorology": {
            "pressure_hpa": 1013.25,
            "temperature_k": 288.15,
            "relative_humidity_percent": 60.0,
            "saturation_vapour_pressure": "itu_r_p453_water",
            "temperature_lapse_rate_k_per_km": 6.5,
        },
    }
}
_IONOSPHERE = {
    "Z": {
        "antenna_geometry": "per_antenna",
        "minimum_elevation_deg": 1.0,
        "tec": {
            "kind": "gradient",
            "vertical_tec_tecu": 20.0,
            "gradient_east_tecu_per_km": 1.0,
            "evaluated_at": "antenna",
        },
    }
}


def _smear(*terms: str) -> dict[str, Any]:
    return {
        "Q": {
            "bandwidth_smearing": True,
            "time_smearing": False,
            "bandwidth_delay_terms": list(terms),
        }
    }


def _channel_cube(tmp_path, jones, frequencies, widths, *, receptors=None):
    """One flat-spectrum source through a frequency-independent beam.

    Returns the first time sample, ``(B, F, 4)``, and the baseline pairs, so
    only the delays vary across a channel.
    """
    from radiosim.core.visibility import calculate_visibility
    from tests.characterization.test_tier6_current_behavior import (
        WORKLOAD_LOCATION,
        WORKLOAD_TIME_GRID,
    )
    from tests.unit.test_core.test_jones_resolution import (
        solver_components_with_jones,
    )

    layout = tmp_path / "long.txt"
    layout.write_text(
        "Name Number BeamID E N U Diameter\n"
        "ANT0 0 0 0.0 0.0 0.0 14.0\n"
        "ANT1 1 0 100.0 30.0 2.0 14.0\n"
        "ANT2 2 0 -600.0 800.0 300.0 14.0\n"
    )
    instrument, beams, receptors, terms, resolved = solver_components_with_jones(
        tmp_path,
        jones,
        instrument={"source": {"path": str(layout)}},
        beams={"mode": "analytic", "model": {"kind": "short_dipole"}},
        receptors=receptors or {"frame": "celestial"},
        frequency={
            "mode": "explicit",
            "channel_frequencies_hz": [float(value) for value in frequencies],
            "channel_widths_hz": [float(value) for value in widths],
        },
    )
    sources = _single_source()
    sources["spectral_index"] = np.zeros_like(sources["spectral_index"])
    cube = calculate_visibility(
        instrument=instrument,
        beam_system=beams,
        source_arrays=sources,
        location=WORKLOAD_LOCATION,
        time_grid=WORKLOAD_TIME_GRID,
        frequencies=resolved,
        backend=_BACKEND,
        receptors=receptors,
        jones_terms=terms,
    )
    first = np.asarray(cube)[0]
    return first.reshape(*first.shape[:2], -1), tuple(instrument.selected_pairs)


def _channel_average(tmp_path, jones, *, receptors=None) -> np.ndarray:
    """Average the run over the channel: 48 Gauss-Legendre monochromatic runs."""
    nodes, weights = np.polynomial.legendre.leggauss(48)
    frequencies = _CHANNEL_HZ + 0.5 * _CHANNEL_WIDTH_HZ * nodes
    cube, _ = _channel_cube(
        tmp_path,
        jones,
        frequencies,
        np.full(48, np.min(np.diff(frequencies))),
        receptors=receptors,
    )
    return np.einsum("bfc,f->bc", cube, 0.5 * weights)


@pytest.mark.parametrize(
    ("jones", "listed", "tolerance", "missed"),
    [
        (_DELAY, ("Kd",), 1.0e-12, 0.1),
        (_TROPOSPHERE, ("T",), 1.0e-12, 1.0e-7),
        # First order in the dispersion: the curvature of 1/nu over the channel
        # is what remains.
        (_IONOSPHERE, ("Z",), 2.0e-4, 1.0e-3),
        ({**_DELAY, **_TROPOSPHERE, **_IONOSPHERE}, ("Kd", "T", "Z"), 2.0e-4, 0.1),
    ],
    ids=["Kd", "T", "Z", "Kd+T+Z"],
)
def test_the_included_delays_reproduce_the_channel_average(
    tmp_path, jones, listed, tolerance, missed
) -> None:
    """The envelope equals the run averaged over the channel, delays included."""
    truth = _channel_average(tmp_path, jones)
    included, pairs = _channel_cube(
        tmp_path, {**jones, **_smear(*listed)}, [_CHANNEL_HZ], [_CHANNEL_WIDTH_HZ]
    )
    excluded, _ = _channel_cube(
        tmp_path, {**jones, **_smear()}, [_CHANNEL_HZ], [_CHANNEL_WIDTH_HZ]
    )
    plain, _ = _channel_cube(tmp_path, jones, [_CHANNEL_HZ], [_CHANNEL_WIDTH_HZ])
    scale = float(np.max(np.abs(truth)))

    np.testing.assert_allclose(included[:, 0], truth, rtol=0.0, atol=tolerance * scale)
    # The other reading keeps the geometric envelope and misses the average.
    assert np.max(np.abs(excluded[:, 0] - truth)) > missed * scale
    for index, (first, second) in enumerate(pairs):
        if first == second:
            np.testing.assert_array_equal(included[index], plain[index])


def test_an_empty_list_leaves_the_geometric_envelope(tmp_path) -> None:
    """``[]`` multiplies by the envelope of a run that has no delay term."""
    channel = ([_CHANNEL_HZ], [_CHANNEL_WIDTH_HZ])
    geometric = {"Q": {"bandwidth_smearing": True, "time_smearing": False}}
    clean, _ = _channel_cube(tmp_path, None, *channel)
    smeared, _ = _channel_cube(tmp_path, geometric, *channel)
    delayed, _ = _channel_cube(tmp_path, _DELAY, *channel)
    excluded, _ = _channel_cube(tmp_path, {**_DELAY, **_smear()}, *channel)

    np.testing.assert_allclose(
        excluded[..., 0] / delayed[..., 0],
        smeared[..., 0] / clean[..., 0],
        rtol=1e-14,
    )


@pytest.mark.parametrize(
    ("jones", "named"),
    [
        (_PAIR_DELAY, "Kd"),
        ({"X": {"reference_frequency_hz": 0.0, "delay_s": 1.0e-9}}, "X"),
        ({"Rc": {"amplitude": 0.1, "cable_delay_s": 1.0e-7}}, "Rc"),
        (_TROPOSPHERE, "T"),
        (_IONOSPHERE, "Z"),
        ({**_IONOSPHERE, **_PAIR_DELAY}, "Kd, Z"),
    ],
)
def test_the_choice_is_required_when_a_term_carries_a_delay(
    tmp_path, jones, named
) -> None:
    block = {"Q": {"bandwidth_smearing": True, "time_smearing": True}}
    with pytest.raises(
        InvalidJonesConfigError,
        match=rf"bandwidth_delay_terms is required .* carry a delay: {named}\.",
    ):
        resolve_for(tmp_path, {**jones, **block})
    resolved = resolve_for(tmp_path, {**jones, **_smear()})
    (term,) = resolved.baseline_terms
    assert isinstance(term, SmearingFactorJones)
    assert term.non_geometric_delays is None
    assert resolved.provenance.term_snapshots["Q"]["bandwidth_delay_terms"] == []


@pytest.mark.parametrize(
    "jones",
    [
        {"G": {"amplitude_error": 0.05}},
        {
            "value_convention": "casa_disk",
            "X": {"reference_frequency_hz": 0.0, "phase_rad": 0.3},
        },
        {"Rc": {"amplitude": 0.1, "cable_delay_s": 0.0}},
        {
            "Z": {
                "antenna_geometry": "per_antenna",
                "minimum_elevation_deg": 1.0,
                "tec": {"kind": "constant", "vertical_tec_tecu": 0.0},
                "faraday": {"rotation_measure_rad_m2": 0.5},
            }
        },
    ],
    ids=["G", "X-phase", "Rc-flat", "Z-faraday-only"],
)
def test_the_choice_is_refused_when_no_term_carries_a_delay(tmp_path, jones) -> None:
    block = {"Q": {"bandwidth_smearing": True, "time_smearing": True}}
    resolved = resolve_for(tmp_path, {**jones, **block})
    assert resolved.provenance.term_snapshots["Q"] == block["Q"]
    with pytest.raises(InvalidJonesConfigError, match="nothing reads it"):
        resolve_for(tmp_path, {**jones, **_smear()})


def test_the_choice_is_refused_without_the_bandwidth_envelope(tmp_path) -> None:
    block = {
        "bandwidth_smearing": False,
        "time_smearing": True,
        "bandwidth_delay_terms": ["Kd"],
    }
    with pytest.raises(InvalidJonesConfigError, match="bandwidth_smearing is false"):
        resolve_for(tmp_path, {**_PAIR_DELAY, "Q": block})


def test_a_listed_term_must_carry_a_delay(tmp_path) -> None:
    with pytest.raises(InvalidJonesConfigError, match="'T', but jones.T is not"):
        resolve_for(tmp_path, {**_PAIR_DELAY, **_smear("Kd", "T")})


def test_an_absent_feed_does_not_count_as_a_different_delay(tmp_path) -> None:
    """A single-feed antenna has one delay, whatever the absent feed's row says."""
    from radiosim.core.jones.delay import DelayJones
    from radiosim.core.jones_terms import _common_feed_delays

    term = DelayJones(
        delays_s=np.array([[1.0e-7, 1.0e-7], [3.0e-7, 0.0], [0.0, 4.0e-7]]),
        reference_frequency_hz=0.0,
    )
    common = _common_feed_delays(
        term,
        antenna_numbers=(0, 5, 7),
        receptor_slots={0: (True, True), 5: (True, False), 7: (False, True)},
    )
    np.testing.assert_array_equal(common, [1.0e-7, 3.0e-7, 4.0e-7])


def test_the_listed_terms_enter_the_fingerprint_in_chain_order(tmp_path) -> None:
    jones = {**_PAIR_DELAY, **_IONOSPHERE}
    digests = {
        resolve_for(tmp_path, {**jones, **_smear(*terms)}).provenance.jones_sha256
        for terms in ((), ("Kd",), ("Z",), ("Kd", "Z"), ("Z", "Kd"))
    }
    assert len(digests) == 4


# ---------------------------------------------------------------------------
# Delays that differ between the products of two feeds
# ---------------------------------------------------------------------------

_SPLIT_DELAY = {
    "Kd": {
        "reference_frequency_hz": 1.4e8,
        "per_antenna": [
            {"antenna": 1, "feed": 0, "delay_s": 3.0e-7},
            {"antenna": 2, "feed": 0, "delay_s": -2.0e-7},
            {"antenna": 2, "feed": 1, "delay_s": 5.0e-7},
        ],
    }
}
_CROSSHAND = {
    "value_convention": "casa_disk",
    "X": {
        "reference_frequency_hz": 1.4e8,
        "phase_rad": 0.7,
        "per_antenna": [{"antenna": 1, "delay_s": 2.0e-7}],
    },
}
#: A strong reflection, different on every feed: 0.9 is where a first-order
#: expansion in the amplitude would be useless.
_REFLECTION = {
    "Rc": {
        "amplitude": 0.1,
        "cable_delay_s": 1.0e-6,
        "per_antenna": [
            {"antenna": 1, "feed": 0, "amplitude": 0.9, "cable_delay_s": 7.0e-7},
            {"antenna": 2, "feed": 1, "amplitude": 0.5, "phase_rad": 1.1},
        ],
    }
}
#: Terms that mix feeds on the sky side of the delays, and diagonal ones on the
#: other side.
_AROUND = {
    "value_convention": "casa_disk",
    "G": {"amplitude_error": 0.05},
    "D": {"d_terms": {"kind": "explicit", "d0": [0.1, 0.05], "d1": [-0.08, 0.12]}},
}
#: Every per-feed delay on the shared two-antenna fixture.
_PAIR_FEED_DELAYS = {
    "Kd": {
        "reference_frequency_hz": 1.4e8,
        "per_antenna": [{"antenna": 1, "feed": 0, "delay_s": 3.0e-7}],
    },
    "X": {"reference_frequency_hz": 0.0, "delay_s": 2.0e-7},
    "Rc": {"amplitude": 0.6, "cable_delay_s": 1.0e-6},
}
_EVERY_FEED_DELAY = {**_SPLIT_DELAY, **_CROSSHAND, **_REFLECTION}
#: Linear receptors reported in a circular basis, so ``H`` mixes the products.
_CIRCULAR_REPORT = {"frame": "celestial", "output_basis": "circular"}


@pytest.mark.parametrize(
    ("jones", "listed", "receptors"),
    [
        (_SPLIT_DELAY, ("Kd",), None),
        (_CROSSHAND, ("X",), None),
        (_REFLECTION, ("Rc",), None),
        (_EVERY_FEED_DELAY, ("Rc", "Kd", "X"), None),
        ({**_AROUND, **_EVERY_FEED_DELAY}, ("Rc", "Kd", "X"), _CIRCULAR_REPORT),
        (
            {**_AROUND, **_EVERY_FEED_DELAY, **_TROPOSPHERE},
            ("Rc", "Kd", "X", "T"),
            _CIRCULAR_REPORT,
        ),
        ({**_DELAY, **_REFLECTION}, ("Rc", "Kd"), _CIRCULAR_REPORT),
    ],
    ids=["Kd-split", "X", "Rc", "all", "all+D+H", "all+D+H+T", "Rc+Kd-common"],
)
def test_the_per_feed_delays_reproduce_the_channel_average(
    tmp_path, jones, listed, receptors
) -> None:
    """All four products equal the run averaged over 48 sub-channels.

    The average runs the solver without ``Q``, so it shares none of the smearing
    code. Left out of the list, the same terms miss it by more than 5 percent.
    """
    channel = ([_CHANNEL_HZ], [_CHANNEL_WIDTH_HZ])
    truth = _channel_average(tmp_path, jones, receptors=receptors)
    included, _ = _channel_cube(
        tmp_path, {**jones, **_smear(*listed)}, *channel, receptors=receptors
    )
    excluded, _ = _channel_cube(
        tmp_path, {**jones, **_smear()}, *channel, receptors=receptors
    )
    scale = float(np.max(np.abs(truth)))

    np.testing.assert_allclose(included[:, 0], truth, rtol=0.0, atol=1e-12 * scale)
    assert np.max(np.abs(excluded[:, 0] - truth)) > 0.05 * scale


def test_a_listed_and_an_unlisted_feed_delay_do_not_mix(tmp_path) -> None:
    """With ``Kd`` listed and ``X`` not, only ``Kd`` is averaged.

    ``X`` then multiplies the finished products by its value at the channel
    centre, written out here: ``exp(i theta)`` on feed 1 of an antenna.
    """
    channel = ([_CHANNEL_HZ], [_CHANNEL_WIDTH_HZ])
    both, pairs = _channel_cube(
        tmp_path, {**_SPLIT_DELAY, **_CROSSHAND, **_smear("Kd")}, *channel
    )
    alone, _ = _channel_cube(tmp_path, {**_SPLIT_DELAY, **_smear("Kd")}, *channel)
    delays = {0: 0.0, 1: 2.0e-7, 2: 0.0}
    feeds = {
        antenna: np.array(
            [1.0, np.exp(1j * (0.7 + 2.0 * np.pi * (_CHANNEL_HZ - 1.4e8) * delay))]
        )
        for antenna, delay in delays.items()
    }
    expected = np.stack(
        [
            alone[index, 0].reshape(2, 2) * np.outer(feeds[p], np.conj(feeds[q]))
            for index, (p, q) in enumerate(pairs)
        ]
    )
    np.testing.assert_allclose(both[:, 0].reshape(-1, 2, 2), expected, rtol=1e-13)


def test_the_feed_path_equals_the_envelope_when_the_feeds_agree() -> None:
    """One common ``Kd`` through the per-product path is the plain envelope."""
    from radiosim.core.contraction import _feed_smearing_factor
    from radiosim.core.jones.baseline_errors import NonGeometricDelays
    from radiosim.core.jones.delay import DelayJones

    common = np.array([0.0, 3.0e-7, -2.0e-7])
    numbers = (0, 1, 2)
    pairs = ((0, 1), (0, 2), (1, 2), (1, 1))
    hour_angle = np.array([0.1, -0.4, 0.0])
    directions = _directions_from_equatorial(
        hour_angle, np.full(hour_angle.size, _LATITUDE_RAD + 0.2)
    )
    step = {
        "baseline_pairs": pairs,
        "baseline_uvw_wavelengths": np.array(
            [[30.0, 5.0, 1.0], [-200.0, 90.0, 4.0], [-230.0, 85.0, 3.0], [0, 0, 0]],
            dtype=np.float64,
        ),
        "directions": directions,
        "frequency_hz": float(_FREQUENCIES[1]),
        "freq_idx": 1,
        "time_mjd": float(_TIMES_MJD[0]),
        "time_idx": 0,
        "backend": _BACKEND,
        "dtype": np.float64,
    }

    def term(delays: NonGeometricDelays) -> SmearingFactorJones:
        return SmearingFactorJones(
            bandwidth_smearing=True,
            time_smearing=False,
            channel_frequencies_hz=_FREQUENCIES,
            channel_widths_hz=_WIDTHS,
            integration_time_s=_INTEGRATIONS,
            sample_times_mjd=_TIMES_MJD,
            longitude_rad=_LONGITUDE_RAD,
            latitude_rad=_LATITUDE_RAD,
            height_m=_HEIGHT_M,
            non_geometric_delays=delays,
        )

    plain = term(NonGeometricDelays(numbers, instrumental_delay_s=common))
    split = term(
        NonGeometricDelays(
            numbers,
            feed_delay=DelayJones(
                delays_s=np.stack([common, common], axis=1), reference_frequency_hz=0.0
            ),
        )
    )
    envelope = plain.compute_baseline_factor(**step)
    smearing = split.compute_feed_smearing(**step, complex_dtype=np.complex128)
    factor = _feed_smearing_factor(smearing, _BACKEND)

    assert factor.shape == (4, 3, 2, 2)
    np.testing.assert_allclose(
        factor, np.broadcast_to(envelope[..., None, None], factor.shape), atol=1e-13
    )
    # Neither form answers for the other one.
    with pytest.raises(JonesEvaluationError, match="no single envelope"):
        split.compute_baseline_factor(**step)
    with pytest.raises(JonesEvaluationError, match="one envelope for all four"):
        plain.compute_feed_smearing(**step, complex_dtype=np.complex128)


def test_the_autocorrelation_stays_hermitian_and_its_hands_smear(tmp_path) -> None:
    """On one antenna ``X`` smears the cross hands and leaves the parallel ones.

    Closed form: the delay between the feeds is the only one left, so the cross
    hands lose ``sinc(pi dnu tau_x)``.
    """
    channel = ([_CHANNEL_HZ], [_CHANNEL_WIDTH_HZ])
    smeared, pairs = _channel_cube(tmp_path, {**_CROSSHAND, **_smear("X")}, *channel)
    plain, _ = _channel_cube(tmp_path, _CROSSHAND, *channel)
    auto = pairs.index((1, 1))
    ratio = (smeared[auto, 0] / plain[auto, 0]).reshape(2, 2)
    cross = float(np.sinc(_CHANNEL_WIDTH_HZ * 2.0e-7))

    np.testing.assert_allclose(ratio, [[1.0, cross], [cross, 1.0]], atol=1e-13)
    block = smeared[auto, 0].reshape(2, 2)
    np.testing.assert_allclose(block, block.conj().T, rtol=1e-13)


def test_the_time_envelope_multiplies_the_per_feed_factor(tmp_path) -> None:
    """With one source, switching the time factor on is one real factor."""
    channel = ([_CHANNEL_HZ], [_CHANNEL_WIDTH_HZ])
    both = {"Q": {**_smear("Rc", "Kd", "X")["Q"], "time_smearing": True}}
    time_only = {"Q": {"bandwidth_smearing": False, "time_smearing": True}}
    full, _ = _channel_cube(tmp_path, {**_EVERY_FEED_DELAY, **both}, *channel)
    band, _ = _channel_cube(
        tmp_path, {**_EVERY_FEED_DELAY, **_smear("Rc", "Kd", "X")}, *channel
    )
    time, _ = _channel_cube(tmp_path, {**_EVERY_FEED_DELAY, **time_only}, *channel)
    plain, _ = _channel_cube(tmp_path, _EVERY_FEED_DELAY, *channel)

    assert np.max(np.abs(time - plain)) > 1e-9 * np.max(np.abs(plain))
    np.testing.assert_allclose(full / band, time / plain, rtol=1e-12)


def test_the_diffuse_path_reproduces_the_channel_average(tmp_path) -> None:
    """The same average on a polarized HEALPix sky.

    The maps fall as ``nu^-2`` in temperature, so every pixel has the same flux
    density at every sub-channel and only the delays vary across the channel.
    """
    from radiosim.core.precision import PrecisionConfig
    from radiosim.core.sky import SkyModel
    from radiosim.core.sky.containers.healpix import HealpixData
    from radiosim.core.visibility_healpix import calculate_visibility_healpix
    from tests.characterization.test_tier6_current_behavior import (
        WORKLOAD_LOCATION,
        WORKLOAD_TIME_GRID,
    )
    from tests.unit.test_core.test_jones_resolution import (
        solver_components_with_jones,
    )

    jones = {**_AROUND, **_PAIR_FEED_DELAYS}

    def cube(block, frequencies, widths) -> np.ndarray:
        instrument, beams, receptors, terms, resolved = solver_components_with_jones(
            tmp_path,
            block,
            beams={"mode": "analytic", "model": {"kind": "short_dipole"}},
            receptors=_CIRCULAR_REPORT,
            frequency={
                "mode": "explicit",
                "channel_frequencies_hz": [float(value) for value in frequencies],
                "channel_widths_hz": [float(value) for value in widths],
            },
        )
        pattern = np.linspace(1.0, 2.0, 48)
        scale = (_CHANNEL_HZ / np.asarray(resolved))[:, None] ** 2
        sky = SkyModel(
            healpix=HealpixData(
                maps=pattern * scale,
                nside=2,
                frequencies=np.asarray(resolved),
                coordinate_frame="icrs",
                q_maps=0.3 * pattern[::-1] * scale,
                u_maps=-0.2 * pattern * scale,
                v_maps=0.1 * pattern * scale,
            ),
            model_name="flat-flux",
            brightness_conversion="rayleigh-jeans",
            precision=PrecisionConfig.double(),
        )
        return np.asarray(
            calculate_visibility_healpix(
                sky_model=sky,
                instrument=instrument,
                beam_system=beams,
                location=WORKLOAD_LOCATION,
                time_grid=WORKLOAD_TIME_GRID,
                frequencies=resolved,
                backend=_BACKEND,
                receptors=receptors,
                jones_terms=terms,
                include_polarization=True,
                pixel_measure="catalogue_flux",
            )
        )[0]

    nodes, weights = np.polynomial.legendre.leggauss(48)
    frequencies = _CHANNEL_HZ + 0.5 * _CHANNEL_WIDTH_HZ * nodes
    fine = cube(jones, frequencies, np.full(48, np.min(np.diff(frequencies))))
    truth = np.einsum("bfij,f->bij", fine, 0.5 * weights)
    channel = ([_CHANNEL_HZ], [_CHANNEL_WIDTH_HZ])
    included = cube({**jones, **_smear("Rc", "Kd", "X")}, *channel)[:, 0]
    excluded = cube({**jones, **_smear()}, *channel)[:, 0]
    scale = float(np.max(np.abs(truth)))

    np.testing.assert_allclose(included, truth, rtol=0.0, atol=1e-12 * scale)
    assert np.max(np.abs(excluded - truth)) > 0.05 * scale
