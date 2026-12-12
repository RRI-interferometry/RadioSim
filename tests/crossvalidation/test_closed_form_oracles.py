"""External oracles for three effects no reference simulator here can express.

Audit item w3-weak-5 found that the oracles for the time-smearing fringe rate
(``Q``), beam squint and the open-waveguide illumination were taken from
RadioSim's own documentation or rotated the sky with RadioSim's own
zenith-drift model.  The oracles below share no code with RadioSim: astropy's
apparent positions, a published law, or a direct numerical integral of the
physical definition, each compared with RadioSim run through its public
``Simulator`` (or, for the illumination formula, its public analytic helper).

No reference simulator is needed, so the module runs in the ``crossval``
environment beside the pyuvsim comparison and skips at import elsewhere, like
every module in this directory::

    pixi run --environment crossval -- python -m pytest \\
        tests/crossvalidation/test_closed_form_oracles.py -m crossval

Which external references were tried, and why none of them is used
===================================================================

* Squint: pyuvsim/pyuvdata ``UVBeam`` holds one beam per feed but RadioSim's
  squint is an analytic-mode beam only (``beams.squint`` is refused with a FITS
  beam), so the same squinted beam cannot be handed to both; OSKAR, matvis,
  fftvis and africanus have no squint model.  The oracle is therefore the
  closed form of Uson and Cotton (2008, A&A 486, 647): the two circular hands
  are each a copy of the scalar voltage beam pointed ``+/- delta`` apart,
  ``sin delta(nu) = (nu_ref / nu) sin delta_ref``.
* ``Q``: OSKAR applies time smearing with its own ``sinc`` of its own fringe
  rate (audit W2-04 compared it at 1e-15), which is the same first-order model;
  it does not test the rate.  The oracle averages the fringe itself over the
  integration at astropy's apparent positions.  It found a disagreement
  (``xfail(strict=True)``): on a 9 km array, 1 s integrations, 150 MHz, two
  sources, RadioSim's envelope (0.85 to 0.86 deep) misses the averaged fringe
  by 3.0e-7 and 3.2e-7, against a derived truncation floor of 3.5e-10 (bound
  3.5e-9).  The sinc of the fringe rate taken from the astropy samples
  themselves meets the average to 3e-8 on the 0.9 km, 10 s version of the
  case, at that case's floor (3.5e-8), so the first-order model is not the
  cause; RadioSim's rate is off by up to 1.1e-6 relative.  Measured parts
  (scratch scripts, 2026-12-11): the rotation axis RadioSim uses is the
  geodetic site pole, 1.64e-6 rad from the CIP (polar motion), worth 1.2e-7
  of the 3.2e-7; its rate constant 7.2921150e-5 rad/s is 1.2e-7 relative
  below the Earth-rotation-angle rate; the remaining ~6e-7 relative rate error
  was not identified.
* Open waveguide: no reference simulator models a feed illumination.  The H
  plane factor is the Fourier transform of the TE10 mode's cosine aperture
  distribution, computed here by quadrature.  The E-plane ``cos(theta)`` and the
  rotational symmetrisation ``sqrt(|E| |H|)`` are RadioSim's modelling choices;
  no external reference expresses them and none is claimed.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

pytestmark = [pytest.mark.crossval, pytest.mark.slow]

pytest.importorskip(
    "pyuvsim",
    reason=(
        "the closed-form oracles run with the other cross-checks in the optional "
        "`crossval` pixi environment; run `pixi run --environment crossval -- "
        "python -m pytest tests/crossvalidation/test_closed_form_oracles.py -m crossval`"
    ),
)

import crossval_shared as shared  # noqa: E402

#: Earth's rotation, rad/s, sidereal (IERS); only the controls' sizes use it.
OMEGA_EARTH = 7.2921150e-5


@pytest.fixture(autouse=True)
def _pinned_earth_orientation():
    """Every reference-side astropy transform uses RadioSim's pinned IERS table."""
    with shared.pinned_earth_orientation():
        yield


# ---------------------------------------------------------------------------
# Q: the time-smearing fringe rate
# ---------------------------------------------------------------------------

#: A 9 km array and 1 s integrations: the envelope is as deep as for 0.9 km
#: and 10 s (``dt nu_f`` is the same), while the first-order model's truncation
#: floor, ``~ |b| dt^3``, is a hundred times smaller, so a fringe-rate error
#: of 1e-6 relative stands out against it.
Q_ANTENNA_ENU_M = (
    (0.0, 0.0, 0.0),
    (8500.0, 3100.0, 25.0),
    (-2400.0, 6200.0, -15.0),
)
Q_FREQUENCY_HZ = 1.5e8
Q_INTEGRATION_S = 1.0
Q_TIME_SAMPLES = 2
Q_SAMPLES_PER_INTEGRATION = 4001


def _q_run(tmp_path, ra, dec, *, smearing: bool):
    tmp_path.mkdir(parents=True, exist_ok=True)
    frequencies = np.array([Q_FREQUENCY_HZ])
    stokes = np.zeros((4, 1, 1))
    stokes[0] = 1.0
    shared.write_point_skyh5(tmp_path / "sky.skyh5", ra, dec, stokes, frequencies)
    layout = shared.write_layout(tmp_path / "layout.txt", Q_ANTENNA_ENU_M, 10.0)
    beamfits = shared.write_unit_beamfits(tmp_path / "unit.beamfits")
    mapping = shared.base_mapping(
        layout=layout,
        diameter_m=10.0,
        skyh5=tmp_path / "sky.skyh5",
        start_time_iso="2025-01-01T00:00:00",
        time_samples=Q_TIME_SAMPLES,
        cadence_s=Q_INTEGRATION_S,
        frequencies_hz=frequencies,
        channel_width_hz=1.0e3,
        output=tmp_path / "out",
        beams={"mode": "shared_fits", "beam": {"kind": "fits", "path": str(beamfits)}},
    )
    mapping["receptors"] = {
        "default": {"basis": "linear", "feed_rotation_deg": 0.0},
        "output_basis": "auto",
        "frame": "celestial",
    }
    if smearing:
        mapping["jones"] = {"Q": {"bandwidth_smearing": False, "time_smearing": True}}
    result = shared.run_radiosim(mapping)
    return result, shared.resolved_geometry(result)


def _fringe_average(geometry, ra, dec, *, integration_s, swap_uv=False):
    """Average ``exp(-2 pi i (u l + v m + w (n - 1)))`` over each integration.

    The direction cosines come from astropy's pressure-zero ``AltAz`` at
    ``Q_SAMPLES_PER_INTEGRATION`` instants spread evenly across
    ``[t - dt/2, t + dt/2]`` about each sample centre ``t`` RadioSim reports;
    Simpson's rule averages the fringe, and the result is divided by the
    fringe at ``t``.  Returns ``(time, baseline)`` complex.
    """
    from astropy import units
    from astropy.coordinates import AltAz, SkyCoord
    from astropy.time import Time, TimeDelta
    from scipy.integrate import simpson

    source = SkyCoord(ra=ra * units.rad, dec=dec * units.rad, frame="icrs")
    offsets = np.linspace(-0.5, 0.5, Q_SAMPLES_PER_INTEGRATION) * integration_s
    baselines = np.asarray(geometry.baseline_enu_m, dtype=np.float64)
    if swap_uv:
        baselines = baselines[:, [1, 0, 2]]
    uvw = baselines * Q_FREQUENCY_HZ / shared.C_LIGHT
    out = np.zeros((geometry.jd1.size, baselines.shape[0]), dtype=np.complex128)
    for index, (jd1, jd2) in enumerate(zip(geometry.jd1, geometry.jd2, strict=True)):
        centre = Time(jd1, jd2, format="jd", scale="utc")
        instants = centre + TimeDelta(offsets, format="sec")
        frame = AltAz(
            obstime=instants, location=shared.earth_location(), pressure=0 * units.hPa
        )
        horizontal = source.transform_to(frame)
        alt = np.asarray(horizontal.alt.rad).reshape(-1)
        az = np.asarray(horizontal.az.rad).reshape(-1)
        lmn = np.stack(
            [np.cos(alt) * np.sin(az), np.cos(alt) * np.cos(az), np.sin(alt) - 1.0],
            axis=-1,
        )
        phase = np.exp(-2j * np.pi * (lmn @ uvw.T))  # (instant, baseline)
        mean = simpson(phase, x=offsets, axis=0) / integration_s
        out[index] = mean / phase[Q_SAMPLES_PER_INTEGRATION // 2]
    return out


def _q_floor(geometry) -> tuple[float, float]:
    """Bounds on what the first-order (constant-rate) envelope leaves out.

    Write the phase about the sample centre as ``phi0 + phi1 t + phi2 t^2/2 +
    phi3 t^3/6``.  Its derivatives are bounded by ``|d^k s/dt^k| <= omega^k``
    on the unit sphere, so ``|phi_k| <= 2 pi (|b|/lambda) omega^k`` (``omega``
    the sky's rotation rate, ``k >= 2``).  Over the symmetric window the
    ``phi2`` term is odd in its contribution, purely imaginary at first order,
    and bounded by ``|phi2| dt^2 / 24``; the real part, which RadioSim's real
    envelope models, first changes through ``phi3`` (``|phi3| dt^3 / 192``)
    and ``phi2`` squared (``(|phi2| dt^2 / 8)^2 / 2``).  Returns
    ``(real_floor, imaginary_floor)``.
    """
    longest = float(np.linalg.norm(geometry.baseline_enu_m, axis=1).max())
    scale = 2.0 * math.pi * longest * Q_FREQUENCY_HZ / shared.C_LIGHT
    omega = OMEGA_EARTH * 1.0001  # the apparent rate stays within 1e-4 of it
    dt = Q_INTEGRATION_S
    phi2 = scale * omega**2
    phi3 = scale * omega**3
    real = phi3 * dt**3 / 192.0 + 0.5 * (phi2 * dt**2 / 8.0) ** 2
    imaginary = phi2 * dt**2 / 24.0
    return real, imaginary


@pytest.fixture(scope="module", params=[0, 1], ids=["source0", "source1"])
def q_case(request, tmp_path_factory):
    """One source's envelope, its oracle, the floors and the two controls."""
    source_index = request.param
    tmp_path = tmp_path_factory.mktemp(f"q{source_index}")
    ra, dec = shared.sources_above_horizon("2025-01-01T00:00:00", 2, 20261211, 35.0)
    ra, dec = ra[source_index : source_index + 1], dec[source_index : source_index + 1]
    with shared.pinned_earth_orientation():
        smeared, geometry = _q_run(tmp_path / "on", ra, dec, smearing=True)
        plain, _ = _q_run(tmp_path / "off", ra, dec, smearing=False)
        ratio = (
            np.asarray(smeared.visibilities)[..., 0, 0]
            / np.asarray(plain.visibilities)[..., 0, 0]
        )
        oracle = _fringe_average(geometry, ra, dec, integration_s=Q_INTEGRATION_S)
        swapped = _fringe_average(
            geometry, ra, dec, integration_s=Q_INTEGRATION_S, swap_uv=True
        )
        halved = _fringe_average(geometry, ra, dec, integration_s=Q_INTEGRATION_S / 2.0)
    real_floor, imaginary_floor = _q_floor(geometry)
    rounding = 64.0 * shared.UNIT_ROUNDOFF
    metrics = {
        "residual_real": float(np.max(np.abs(ratio - oracle.real))),
        "bound": 10.0 * (real_floor + rounding),
        "real_floor": real_floor,
        "max_abs_oracle_imaginary": float(np.max(np.abs(oracle.imag))),
        "imaginary_floor": imaginary_floor,
        "min_envelope": float(np.min(ratio.real)),
        "max_abs_ratio_imaginary": float(np.max(np.abs(ratio.imag))),
        "control_uv_swapped": float(np.max(np.abs(ratio - swapped.real))),
        "control_half_integration": float(np.max(np.abs(ratio - halved.real))),
        "rounding": rounding,
    }
    shared.emit_metrics(f"oracle_q_time_smearing_{source_index}", metrics)
    return metrics


def test_time_smearing_oracle_is_sensitive_and_well_posed(q_case):
    """The case tests something, the oracle is consistent, and the controls fail.

    The envelope departs from 1 by more than 5 %; RadioSim's envelope is real;
    the oracle's imaginary part (the ``phi2`` term the real envelope omits by
    construction) is within its derived bound; and the oracle with ``u`` and
    ``v`` swapped, or over half the integration, misses RadioSim's envelope by
    more than the residual the next test measures, by a factor above 1e4.
    """
    assert q_case["min_envelope"] < 0.95
    assert q_case["max_abs_ratio_imaginary"] <= q_case["rounding"]
    assert q_case["max_abs_oracle_imaginary"] <= q_case["imaginary_floor"]
    assert q_case["control_uv_swapped"] > 1e4 * q_case["bound"]
    assert q_case["control_half_integration"] > 1e4 * q_case["bound"]


@pytest.mark.xfail(
    strict=True,
    reason=(
        "RadioSim's fringe rate (core/jones/baseline_errors.py:755-758) rotates "
        "the sky about the geodetic site pole (0, cos lat, sin lat) at "
        "7.2921150e-5 rad/s; the true axis is the CIP, 1.64e-6 rad away on "
        "2025-01-01 (polar motion), and the Earth-rotation-angle rate is "
        "7.2921158553e-5 rad/s.  Its rate is off by up to 1.1e-6 relative, so "
        "the envelope misses the astropy-averaged fringe by about 3e-7 against "
        "a bound of 10 x the derived truncation floor (measured: see the "
        "module docstring)"
    ),
)
def test_time_smearing_envelope_equals_the_averaged_fringe(q_case):
    """RadioSim's ``Q`` time envelope against the fringe averaged at astropy positions.

    ``V(Q on) / V(Q off)`` for one source is RadioSim's envelope on every
    baseline and sample.  The oracle averages the fringe over the integration
    with no fringe-rate formula at all.  The bound on the real part is ten
    times the derived truncation floor of the first-order model plus float64
    rounding of Simpson's sum.
    """
    assert q_case["residual_real"] <= q_case["bound"], q_case


# ---------------------------------------------------------------------------
# Beam squint: Uson and Cotton's two displaced hands
# ---------------------------------------------------------------------------

SQUINT_DIAMETER_M = 14.0
SQUINT_FREQUENCIES_HZ = (1.2e8, 1.5e8, 1.8e8)
SQUINT_REFERENCE_HZ = 1.5e8
SQUINT_OFFSET_DEG = 1.0
SQUINT_MECHANICAL_DEG = 35.0
SQUINT_SOURCE_COUNT = 4
#: Sources within 6 deg of the zenith, inside the main lobe at every channel
#: (the first null at 180 MHz is asin(3.83 lambda / (pi D)) = 8.3 deg from each
#: hand's pointing, which is 1.25 deg or less from the zenith).
SQUINT_MIN_ALTITUDE_DEG = 84.0


def _squint_run(tmp_path, ra, dec, stokes, *, squint: bool):
    tmp_path.mkdir(parents=True, exist_ok=True)
    frequencies = np.array(SQUINT_FREQUENCIES_HZ)
    shared.write_point_skyh5(tmp_path / "sky.skyh5", ra, dec, stokes, frequencies)
    layout = shared.write_layout(
        tmp_path / "layout.txt",
        ((0.0, 0.0, 0.0), (21.0, 8.0, 0.3), (-6.0, 17.0, -0.2)),
        SQUINT_DIAMETER_M,
    )
    beams = {
        "mode": "analytic",
        "model": {"kind": "circular_aperture", "taper": {"kind": "uniform"}},
    }
    if squint:
        beams["squint"] = {
            "default": {
                "convention": "cotton_uson_exact_v1",
                "reference_frequency_hz": SQUINT_REFERENCE_HZ,
                "per_feed_offset_deg_at_reference": SQUINT_OFFSET_DEG,
                "mechanical_feed_position_angle_deg": SQUINT_MECHANICAL_DEG,
                "positive_native_feed": "r",
            }
        }
    mapping = shared.base_mapping(
        layout=layout,
        diameter_m=SQUINT_DIAMETER_M,
        skyh5=tmp_path / "sky.skyh5",
        start_time_iso="2025-01-01T00:00:00",
        time_samples=2,
        cadence_s=600.0,
        frequencies_hz=frequencies,
        channel_width_hz=1.0e5,
        output=tmp_path / "out",
        beams=beams,
    )
    mapping["receptors"] = {
        "default": {"basis": "circular", "feed_rotation_deg": 0.0},
        "output_basis": "auto",
        "frame": "celestial",
    }
    result = shared.run_radiosim(mapping)
    return result, shared.resolved_geometry(result)


def _airy_voltage(theta: np.ndarray, frequency_hz: float) -> np.ndarray:
    """``2 J1(x) / x``, ``x = pi D sin(theta) / lambda``: a uniformly lit disc."""
    from scipy.special import j1

    x = np.pi * SQUINT_DIAMETER_M * np.sin(theta) * frequency_hz / shared.C_LIGHT
    return np.where(x == 0.0, 1.0, 2.0 * j1(x) / np.where(x == 0.0, 1.0, x))


def _angle_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``atan2(|a x b|, a . b)``: accurate at small angles, unlike ``arccos``."""
    return np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1), np.sum(a * b, axis=-1))


def _squint_oracle(geometry, ra, dec, *, law="exact", sense=1.0, along_ray=False):
    """``(e_R / e_0)^2``, ``(e_L / e_0)^2`` (``(time, source, frequency)``), slope.

    The third value is the largest ``|d ln e / d theta|`` over the angles used.

    Uson and Cotton: the two circular hands are the scalar beam pointed
    ``+/- delta(nu)`` apart, perpendicular to the plane of the feed offset,
    with ``sin delta(nu) = (nu_ref / nu) sin delta_ref`` (``law="small"``
    takes ``delta = delta_ref nu_ref / nu`` instead, for a control).  Which
    hand moves which way is RadioSim's input definition, not physics: the
    ``positive_native_feed`` hand (``r``) moves by ``+delta`` along the feed ray
    at body position angle ``beta`` turned by a further ``+90`` deg, North
    through East (``sense=-1`` and ``along_ray=True`` are the controls).
    Directions are astropy's pressure-zero ``AltAz`` at RadioSim's instants.
    """
    from astropy import units
    from astropy.coordinates import AltAz, SkyCoord
    from astropy.time import Time

    beta = math.radians(SQUINT_MECHANICAL_DEG) + (0.0 if along_ray else math.pi / 2)
    unit = np.array([math.sin(beta), math.cos(beta), 0.0])  # East, North, Up
    zenith = np.array([0.0, 0.0, 1.0])
    source = SkyCoord(ra=ra * units.rad, dec=dec * units.rad, frame="icrs")
    frequencies = np.array(SQUINT_FREQUENCIES_HZ)
    out_r = np.zeros((geometry.jd1.size, ra.size, frequencies.size))
    out_l = np.zeros_like(out_r)
    sensitivity = 0.0
    reference = math.radians(SQUINT_OFFSET_DEG)
    for index, (jd1, jd2) in enumerate(zip(geometry.jd1, geometry.jd2, strict=True)):
        frame = AltAz(
            obstime=Time(jd1, jd2, format="jd", scale="utc"),
            location=shared.earth_location(),
            pressure=0.0 * units.hPa,
        )
        horizontal = source.transform_to(frame)
        alt, az = np.asarray(horizontal.alt.rad), np.asarray(horizontal.az.rad)
        direction = np.stack(
            [np.cos(alt) * np.sin(az), np.cos(alt) * np.cos(az), np.sin(alt)], axis=-1
        )
        theta_0 = _angle_between(direction, zenith[None, :])
        for channel, frequency in enumerate(frequencies):
            ratio = SQUINT_REFERENCE_HZ / frequency
            delta = (
                math.asin(ratio * math.sin(reference))
                if law == "exact"
                else reference * ratio
            )
            delta *= sense
            e_0 = _airy_voltage(theta_0, frequency)
            sensitivity = max(sensitivity, _log_slope(theta_0, frequency))
            for sign, out in ((1.0, out_r), (-1.0, out_l)):
                pointing = math.cos(delta) * zenith + sign * math.sin(delta) * unit
                theta = _angle_between(direction, pointing[None, :])
                sensitivity = max(sensitivity, _log_slope(theta, frequency))
                out[index, :, channel] = (_airy_voltage(theta, frequency) / e_0) ** 2
    return out_r, out_l, sensitivity


def _log_slope(theta: np.ndarray, frequency_hz: float) -> float:
    """``max |d ln e / d theta| = |J2(x) / J1(x)| pi D cos(theta) / lambda``."""
    from scipy.special import j1, jv

    scale = np.pi * SQUINT_DIAMETER_M * frequency_hz / shared.C_LIGHT
    x = scale * np.sin(theta)
    return float(np.max(np.abs(jv(2, x) / j1(x)) * scale * np.cos(theta)))


def test_circular_squint_matches_uson_cotton_displaced_hands(tmp_path):
    """RadioSim's ``RR`` and ``LL`` under squint against two displaced Airy beams.

    A source of Stokes ``I`` and ``V`` only (``V`` does not depend on the
    receptor frame) gives ``RR = (I + V)/2 e_R^2 K`` and ``LL = (I - V)/2 e_L^2
    K`` for circular feeds; dividing by the unsquinted run leaves
    ``(e_R / e_0)^2`` and ``(e_L / e_0)^2`` on every baseline.  ``RL`` and ``LR``
    stay zero.  The floor of each ratio is rounding: each of the four Airy
    values carries a few ``u`` of its own plus its argument's rounding
    (``4 u`` rad of angle) times ``|d ln e / d theta| = (J2/J1)(x) pi D cos(theta)
    / lambda``, for both codes.  The bound is ten times that.  Controls: the
    opposite sense, the displacement along the feed ray rather than across it,
    and the small-angle ``1/nu`` law must each fail.
    """
    ra, dec = shared.sources_above_horizon(
        "2025-01-01T00:00:00", SQUINT_SOURCE_COUNT, 20261212, SQUINT_MIN_ALTITUDE_DEG
    )
    frequencies = np.array(SQUINT_FREQUENCIES_HZ)
    u = shared.UNIT_ROUNDOFF

    worst, effect, floor, controls = 0.0, 0.0, 0.0, {}
    for index in range(ra.size):
        one_ra, one_dec = ra[index : index + 1], dec[index : index + 1]
        stokes = np.zeros((4, frequencies.size, 1))
        stokes[0] = 1.0
        stokes[3] = -0.2 + 0.15 * index
        squinted, geometry = _squint_run(
            tmp_path / f"s{index}", one_ra, one_dec, stokes, squint=True
        )
        plain, _ = _squint_run(
            tmp_path / f"p{index}", one_ra, one_dec, stokes, squint=False
        )
        assert tuple(str(c) for c in squinted.correlations) == ("RR", "RL", "LR", "LL")
        sq = np.asarray(squinted.visibilities)
        pl = np.asarray(plain.visibilities)
        assert np.max(np.abs(sq[..., 1:3])) <= 1e-15 * np.max(np.abs(sq))
        measured_r = sq[..., 0] / pl[..., 0]  # (time, baseline, frequency)
        measured_l = sq[..., 3] / pl[..., 3]
        assert np.max(np.abs(measured_r.imag)) <= 64.0 * u
        assert np.max(np.abs(measured_l.imag)) <= 64.0 * u

        def miss(oracle_r, oracle_l, measured_r=measured_r, measured_l=measured_l):
            return max(
                float(np.max(np.abs(measured_r.real - oracle_r[:, 0][:, None, :]))),
                float(np.max(np.abs(measured_l.real - oracle_l[:, 0][:, None, :]))),
            )

        oracle_r, oracle_l, sensitivity = _squint_oracle(geometry, one_ra, one_dec)
        # Each Airy value: a few u of its own, plus 4 u rad of angle times its
        # log slope; two codes, a ratio of two values, each squared.
        floor = max(floor, 2.0 * 2.0 * 2.0 * (8.0 * u + 4.0 * u * sensitivity))
        worst = max(worst, miss(oracle_r, oracle_l))
        effect = max(effect, float(np.max(np.abs(oracle_r - oracle_l))))
        for name, kwargs in (
            ("opposite_sense", {"sense": -1.0}),
            ("along_feed_ray", {"along_ray": True}),
            ("small_angle_law", {"law": "small"}),
        ):
            wrong = miss(*_squint_oracle(geometry, one_ra, one_dec, **kwargs)[:2])
            controls[name] = min(controls.get(name, np.inf), wrong)
    bound = 10.0 * floor
    shared.emit_metrics(
        "oracle_squint_circular",
        {
            "residual": worst,
            "floor": floor,
            "bound": bound,
            "false_v_effect": effect,
            **{f"control_{k}": v for k, v in controls.items()},
        },
    )
    assert effect > 1e-3
    assert worst <= bound
    for value in controls.values():
        assert value > bound


# ---------------------------------------------------------------------------
# Open waveguide: the H-plane factor of the TE10 aperture
# ---------------------------------------------------------------------------

#: Broad-wall widths in wavelengths: 0.7 (the documented default) puts the
#: removable singularity at sin(theta) = 0.714, 1.2 at 0.417.
WAVEGUIDE_B_OVER_LAMBDA = (0.7, 1.2)
#: Distances ``1 - 2 b sin(theta) / lambda`` from the removable singularity.
WAVEGUIDE_NEAR = (1e-6, 1e-9, 1e-11, 1e-12, 1e-13)
WAVEGUIDE_GAUSS_NODES = 64


def _te10_h_plane(x: np.ndarray) -> np.ndarray:
    """The TE10 aperture's H-plane factor by quadrature, normalized to 1 on axis.

    The field across the broad wall is ``cos(pi t)``, ``t`` in ``[-1/2, 1/2]``
    of the width ``b``; the far field at ``x = b sin(theta) / lambda`` is its
    Fourier transform ``int cos(pi t) cos(2 pi x t) dt``, and at ``x = 0`` it is
    ``2 / pi``.  The integrand is entire, so 64-node Gauss-Legendre is exact to
    rounding: ``u (log2 64 + 4)`` relative, the sum's growth plus the cosines.
    """
    nodes, weights = np.polynomial.legendre.leggauss(WAVEGUIDE_GAUSS_NODES)
    t = 0.5 * nodes
    integrand = np.cos(np.pi * t)[None, :] * np.cos(
        2.0 * np.pi * np.asarray(x, dtype=np.float64)[:, None] * t[None, :]
    )
    return (0.5 * integrand @ weights) / (2.0 / np.pi)


def _waveguide_cases(near: bool):
    from radiosim.core.beam.analytic import _open_waveguide
    from radiosim.core.jones.beam.analytic import open_waveguide_illumination

    rows = []
    for b_over_lambda in WAVEGUIDE_B_OVER_LAMBDA:
        singular = 1.0 / (2.0 * b_over_lambda)
        if near:
            sines = np.array([singular * (1.0 - d) for d in WAVEGUIDE_NEAR])
        else:
            sines = np.concatenate(
                [
                    np.linspace(0.0, 1.0, 41),
                    [singular * (1.0 - 1e-3), singular],
                ]
            )
        theta = np.arcsin(np.clip(sines, 0.0, 1.0))
        expected = _te10_h_plane(b_over_lambda * np.sin(theta))
        _, runtime = _open_waveguide(
            theta, b_over_lambda, real_dtype=np.dtype(np.float64)
        )
        _, public = open_waveguide_illumination(theta, b_over_lambda)
        rows.append((b_over_lambda, expected, runtime, public))
    return rows


def _waveguide_bound() -> float:
    """Ten times the floor: the quadrature's ``u (log2 N + 4)`` plus ``4 u`` for
    the input ``b sin(theta)`` (``|dF/dx| <= 1.6``), both relative to ``F <= 1``."""
    u = shared.UNIT_ROUNDOFF
    return 10.0 * u * (math.log2(WAVEGUIDE_GAUSS_NODES) + 4.0 + 4.0 * 1.6)


def test_open_waveguide_h_plane_matches_the_te10_aperture_transform():
    """RadioSim's H-plane factor against the Fourier transform of the TE10 mode.

    Both RadioSim implementations, the runtime ``core/beam/analytic.py``
    ``_open_waveguide`` and the public ``open_waveguide_illumination``, on a
    41-point grid of ``sin(theta)`` for two widths, plus the point ``1e-3``
    from the removable singularity and the singularity itself (where RadioSim
    substitutes the limit ``pi/4``).  Control: the factor of
    a uniform aperture, ``sinc(x)``, must fail.
    """
    bound = _waveguide_bound()
    worst = 0.0
    control = np.inf
    for b_over_lambda, expected, runtime, public in _waveguide_cases(near=False):
        worst = max(worst, float(np.max(np.abs(runtime - expected))))
        worst = max(worst, float(np.max(np.abs(public - expected))))
        x = b_over_lambda * np.sin(np.arcsin(np.linspace(0.0, 1.0, 41)))
        control = min(control, float(np.max(np.abs(np.sinc(x) - expected[: x.size]))))
    shared.emit_metrics(
        "oracle_open_waveguide_h_plane",
        {"residual": worst, "bound": bound, "control_uniform_aperture": control},
    )
    assert worst <= bound
    assert control > 1e-2


@pytest.mark.xfail(
    strict=True,
    reason=(
        "core/beam/analytic.py:571-579 (and the public copy in "
        "core/jones/beam/analytic/illumination.py:110-121) evaluates "
        "cos(pi x) / (1 - (2 x)^2) as written and switches to pi/4 only "
        "below |1 - (2x)^2| < 1e-12, so it cancels near the removable "
        "singularity: measured 2.0e-11 (b/lambda 0.7) at 1 - 2x = 1e-6, "
        "7.2e-9 at 1e-9, 1.2e-6 at 1e-11 and 4.5e-5 at 1e-12; inside the "
        "switch, at 1e-13, the substituted limit is 3.9e-14 off.  The function "
        "is smooth there; the bound is 1.8e-14"
    ),
)
def test_open_waveguide_h_plane_near_the_removable_singularity():
    """The same comparison at ``1 - 2x`` of 1e-6, 1e-9, 1e-11, 1e-12 and 1e-13."""
    bound = _waveguide_bound()
    worst = 0.0
    for _, expected, runtime, public in _waveguide_cases(near=True):
        worst = max(
            worst,
            float(np.max(np.abs(runtime - expected))),
            float(np.max(np.abs(public - expected))),
        )
    shared.emit_metrics(
        "oracle_open_waveguide_h_plane_near_singularity",
        {"residual": worst, "bound": bound},
    )
    assert worst <= bound
