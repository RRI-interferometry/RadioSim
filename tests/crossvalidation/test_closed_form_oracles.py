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
