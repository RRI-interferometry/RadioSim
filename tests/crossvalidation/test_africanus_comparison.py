"""Cross-simulator comparison of the polarized RIME against ``codex-africanus``.

Runs only in the optional ``crossval-africanus`` pixi environment
(``codex-africanus 0.4.5``); elsewhere the module skips at import.  Marked
``crossval`` and ``slow``::

    pixi run -e crossval-africanus crossval-africanus

``codex-africanus`` has no pyuvsim lineage, so it checks RadioSim's Stokes-V
sign, Q/U orientation and phase convention against a third code (audit case
W2-11).  The RIME on the reference side is assembled only from africanus
kernels: ``model.coherency.convert`` for the brightness,
``rime.phase_delay(..., convention='fourier')`` for the fringe,
``rime.feed_rotation`` for the receptor rotation and ``rime.predict_vis`` for
the sum.  The source directions and per-channel Stokes values are shared:
apparent topocentric direction cosines from astropy (``AltAz``, pressure 0,
the transform RadioSim itself uses) and one per-channel Stokes table written to
the skyh5 file both read.

The convention mapping, stated before any number is looked at
=============================================================

* **Brightness.**  africanus's ``convert`` has no 1/2 and puts ``X`` along
  North (``XX = I+Q``, ``XY = U+iV``; ``RR = I+V``, ``RL = Q+iU``).  RadioSim's
  coherency carries the 1/2 and its linear ``X`` is East
  (``C = [[0, 1], [1, 0]]`` on the (North, East) pair).  So::

      linear: RS[XX, XY, YX, YY] = A[YY, YX, XY, XX] / 2
      circular: RS[RR, RL, LR, LL] = A[RR, RL, LR, LL] / 2

* **Phase.**  ``convention='fourier'`` is
  ``exp(-2 pi i (u l + v m + w (n - 1)) nu/c)``, RadioSim's own, with
  ``uvw = x(ant2) - x(ant1)`` in ENU for a zenith drift scan: no mapping.
* **Receptor frame.**  RadioSim states the coherency in the *apparent*
  equatorial pair about the site's pole, reached from the catalogue's ICRS
  (North, East) pair by the rotation part of the tangent map (its polar
  decomposition, which removes the aberration and light-deflection shear;
  ``core/polarization_transport.py``).  Call that rotation ``chi`` and the
  parallactic angle ``psi``.  africanus's ``feed_rotation(pa)`` is
  ``R = [[c, s], [-s, c]]`` applied as ``R B R^H``, which sends
  ``Q + iU -> (Q + iU) exp(-2i pa)``.  So under ``receptors.frame: celestial``
  (receptors on the apparent pair) africanus gets ``pa = -chi``, and under
  ``az_za`` (receptors on each direction's vertical circle) ``pa = psi - chi``.
  Both angles are measured here with astropy, independently of RadioSim's
  code (``_directions_and_angles``).

Tolerance
=========

The bound is ten times one derived floor, ``rho64`` plus a basis-angle term:
an angle error ``d`` moves a source's polarized response by at most
``2 d |P| / 2``, so the floor adds ``2 * ANGLE_ERROR_RAD * sum |P| / 2 / max|V|``.
Both ``chi`` sides are now closed forms (RadioSim pushes the tangents through
an exact analytic derivative of the astropy transform,
``core/apparent_tangents.py``; the reference carries them through the ERFA
steps by ``crossval_shared.closed_form_transport``), so the angle error is a
rounding error: the two agree to 1.3e-15 rad (12 u) on five sources at three
epochs, and ``ANGLE_ERROR_RAD = 16 u``.  The allowance carries no margin of
its own; the factor of ten is applied once, to the sum.  The previous
difference-quotient angle (1e-11 rad allowance, then times ten) made the
``az_za`` bound 1.2e-10, about 370 times the measured residual.  On this case
the measured residuals are 2.0e-14 to 2.1e-14, 0.084 to 0.087 times
``rho64`` (this Mac, 2026-12-11); with the difference-quotient angle they were
3.0e-13 to 4.3e-13, so that quotient, not the RIME, set the old residual.  The
audit measured 4.1e-13 to 6.3e-13 on its polarized rows.  Controls: the
unmapped cube, a sky with the sign of V flipped, the reference without the
ICRS-to-apparent transport (1e-3 here: precession since J2000) and the
opposite parallactic sign must all fail.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytestmark = [pytest.mark.crossval, pytest.mark.slow]

africanus = pytest.importorskip(
    "africanus",
    reason=(
        "codex-africanus is only present in the optional `crossval-africanus` "
        "pixi environment; run `pixi run -e crossval-africanus crossval-africanus`"
    ),
)

import crossval_shared as shared  # noqa: E402

REFERENCE_AFRICANUS_VERSION = "0.4.5"

DIAMETER_M = 10.0
# Non-coplanar, so the w (n - 1) term is exercised.
ANTENNA_ENU_M = (
    (0.0, 0.0, 0.0),
    (37.5, 12.1, 1.8),
    (-21.3, 48.7, -2.6),
    (66.2, -31.4, 4.1),
    (-45.0, -27.9, 0.9),
)
FREQUENCIES_HZ = (1.10e8, 1.35e8, 1.60e8, 1.85e8)
CHANNEL_WIDTH_HZ = 1.0e5
START_TIME_ISO = "2025-01-01T00:00:00"
TIME_SAMPLES = 3
CADENCE_S = 600.0
SOURCE_COUNT = 30
SKY_SEED = 20261118
MIN_ALTITUDE_DEG = 25.0
FLOOR_MULTIPLE = 10.0
ANGLE_ERROR_RAD = 16.0 * shared.UNIT_ROUNDOFF


@pytest.fixture(autouse=True)
def _pinned_earth_orientation():
    """Every reference-side astropy transform uses RadioSim's pinned IERS table."""
    with shared.pinned_earth_orientation():
        yield


LINEAR_PERMUTATION = [3, 2, 1, 0]
SCHEMA = {
    "linear": [["XX", "XY"], ["YX", "YY"]],
    "circular": [["RR", "RL"], ["LR", "LL"]],
}


def _stokes_table(frequencies: np.ndarray) -> np.ndarray:
    """``(4, n_freq, n_src)`` full-Stokes power laws referenced to 150 MHz."""
    rng = np.random.default_rng(SKY_SEED + 7)
    i0 = rng.uniform(0.5, 3.0, SOURCE_COUNT)
    fraction = rng.uniform(0.05, 0.5, SOURCE_COUNT)
    angle = rng.uniform(0.0, np.pi, SOURCE_COUNT)
    q0 = i0 * fraction * np.cos(2 * angle)
    u0 = i0 * fraction * np.sin(2 * angle)
    v0 = i0 * rng.uniform(-0.15, 0.15, SOURCE_COUNT)
    alpha = rng.uniform(-1.2, 0.5, SOURCE_COUNT)
    scale = (frequencies[:, None] / 1.5e8) ** alpha[None, :]
    return np.stack([value[None, :] * scale for value in (i0, q0, u0, v0)])


def _run_case(tmp_path: Path, basis: str, frame: str, stokes: np.ndarray, ra, dec):
    frequencies = np.array(FREQUENCIES_HZ)
    shared.write_point_skyh5(tmp_path / "sky.skyh5", ra, dec, stokes, frequencies)
    layout = shared.write_layout(tmp_path / "layout.txt", ANTENNA_ENU_M, DIAMETER_M)
    beamfits = shared.write_unit_beamfits(tmp_path / "unit.beamfits")
    mapping = shared.base_mapping(
        layout=layout,
        diameter_m=DIAMETER_M,
        skyh5=tmp_path / "sky.skyh5",
        start_time_iso=START_TIME_ISO,
        time_samples=TIME_SAMPLES,
        cadence_s=CADENCE_S,
        frequencies_hz=frequencies,
        channel_width_hz=CHANNEL_WIDTH_HZ,
        output=tmp_path / "out",
        beams={
            "mode": "shared_fits",
            "beam": {
                "kind": "fits",
                "angular_interpolation": "bilinear",
                "path": str(beamfits),
            },
        },
    )
    mapping["receptors"] = {
        "default": {"basis": basis, "feed_rotation_deg": 0.0},
        "output_basis": "auto",
        "frame": frame,
        **(
            {
                "antenna_geometry": "array_reference",
                "array_reference_tolerance": {"frame_angle_rad": 1e-3},
            }
            if frame == "az_za"
            else {}
        ),
    }
    result = shared.run_radiosim(mapping)
    return result, shared.resolved_geometry(result)


def _directions_and_angles(geometry, ra, dec):
    """Apparent ENU direction cosines ``(t, s, 3)`` and two angles ``(t, s)``.

    ``chi`` is the rotation of each source's ICRS (North, East) pair into the
    apparent equatorial pair about the celestial pole of date in ENU: the rotation part ``atan2(c - b, a + d)`` of the 2x2 tangent map
    ``[[a, b], [c, d]]`` whose columns are the images of ICRS North and East,
    in closed form (``crossval_shared.closed_form_transport``: the ERFA steps of
    astropy's pressure-zero ``AltAz`` path, with the tangents carried through
    light deflection and aberration by their invariance about each step's
    centre; no difference quotient).  ``psi`` is the position angle of the zenith seen from the source, North
    through East in that apparent pair.
    """
    from astropy import units
    from astropy.coordinates import AltAz, SkyCoord
    from astropy.time import Time

    coords = SkyCoord(ra=ra * units.rad, dec=dec * units.rad, frame="icrs")
    times = geometry.jd1.size
    lmn = np.zeros((times, ra.size, 3))
    chi = np.zeros((times, ra.size))
    psi = np.zeros((times, ra.size))

    def enu(frame, target):
        horizontal = target.transform_to(frame)
        alt, az = np.asarray(horizontal.alt.rad), np.asarray(horizontal.az.rad)
        return np.stack(
            [np.cos(alt) * np.sin(az), np.cos(alt) * np.cos(az), np.sin(alt)], axis=-1
        )

    for index, (jd1, jd2) in enumerate(zip(geometry.jd1, geometry.jd2, strict=True)):
        frame = AltAz(
            obstime=Time(jd1, jd2, format="jd", scale="utc"),
            location=shared.earth_location(),
            pressure=0.0 * units.hPa,
        )
        direction = enu(frame, coords)
        pole = shared.celestial_pole_enu(frame.obstime, shared.earth_location())
        lmn[index] = direction
        local_north = pole[None, :] - (direction @ pole)[:, None] * direction
        local_north /= np.linalg.norm(local_north, axis=1)[:, None]
        local_east = np.cross(np.broadcast_to(pole, direction.shape), direction)
        local_east /= np.linalg.norm(local_east, axis=1)[:, None]
        chi[index] = shared.closed_form_transport(
            ra, dec, frame.obstime, shared.earth_location()
        )
        zenith = np.array([0.0, 0.0, 1.0])
        towards_zenith = zenith[None, :] - direction[:, 2:3] * direction
        psi[index] = np.arctan2(
            np.sum(towards_zenith * local_east, axis=1),
            np.sum(towards_zenith * local_north, axis=1),
        )
    return lmn, chi, psi


def _africanus_cube(geometry, lmn, stokes, basis, feed_angle=None) -> np.ndarray:
    from africanus.model.coherency import convert
    from africanus.rime import feed_rotation, phase_delay, predict_vis

    frequencies = geometry.frequencies_hz
    times, sources, freqs = lmn.shape[0], lmn.shape[1], frequencies.size
    pairs = geometry.index_pairs
    baselines = pairs.shape[0]
    uvw = geometry.baseline_enu_m
    stokes_sfc = np.ascontiguousarray(np.transpose(stokes, (2, 1, 0)))  # (s, f, 4)
    coherency = convert(
        stokes_sfc.reshape(sources * freqs, 4), ["I", "Q", "U", "V"], SCHEMA[basis]
    ).reshape(sources, freqs, 2, 2)
    phase = np.concatenate(
        [
            phase_delay(
                np.ascontiguousarray(lmn[t, :, :2]),
                uvw,
                frequencies,
                convention="fourier",
            )
            for t in range(times)
        ],
        axis=1,
    )  # (s, row, f)
    source_coh = phase[..., None, None] * coherency[:, None, :, :, :]
    kwargs = {}
    if feed_angle is not None:
        pa = np.ascontiguousarray(
            np.broadcast_to(
                feed_angle.T[:, :, None], (sources, times, len(geometry.numbers))
            )
        )
        rotation = feed_rotation(pa, feed_type=basis)  # (s, t, a, 2, 2)
        dde = np.ascontiguousarray(
            np.broadcast_to(
                rotation[:, :, :, None],
                (sources, times, len(geometry.numbers), freqs, 2, 2),
            )
        )
        kwargs = {"dde1_jones": dde, "dde2_jones": dde}
    visibilities = predict_vis(
        np.repeat(np.arange(times), baselines),
        np.tile(pairs[:, 0], times),
        np.tile(pairs[:, 1], times),
        source_coh=source_coh,
        **kwargs,
    )
    return visibilities.reshape(times, baselines, freqs, 4)


def _map_to_radiosim(cube: np.ndarray, basis: str) -> np.ndarray:
    return 0.5 * (cube[..., LINEAR_PERMUTATION] if basis == "linear" else cube)


def _angle_term(stokes, ours) -> float:
    """Bound of a ``ANGLE_ERROR_RAD`` basis-angle error on the polarized part, relative."""
    polarized = float(np.hypot(stokes[1], stokes[2]).sum(axis=1).max())
    return 2.0 * ANGLE_ERROR_RAD * polarized / 2.0 / float(np.max(np.abs(ours)))


def _floor(geometry, stokes, ours) -> float:
    bmax = float(np.linalg.norm(geometry.baseline_enu_m, axis=1).max())
    s1 = float(np.abs(stokes[0]).sum(axis=1).max())
    return shared.rho64(
        bmax,
        float(geometry.frequencies_hz.max()),
        SOURCE_COUNT,
        s1 / np.max(np.abs(ours)),
    )


@pytest.fixture(scope="module")
def sky():
    ra, dec = shared.sources_above_horizon(
        START_TIME_ISO, SOURCE_COUNT, SKY_SEED, MIN_ALTITUDE_DEG
    )
    return ra, dec, _stokes_table(np.array(FREQUENCIES_HZ))


def test_africanus_version_is_the_pinned_reference():
    assert africanus.__version__ == REFERENCE_AFRICANUS_VERSION


@pytest.mark.parametrize("basis", ["linear", "circular"])
def test_celestial_frame_full_stokes_agrees_with_africanus(tmp_path, sky, basis):
    ra, dec, stokes = sky
    result, geometry = _run_case(tmp_path, basis, "celestial", stokes, ra, dec)
    ours = np.asarray(result.visibilities)
    lmn, chi, _ = _directions_and_angles(geometry, ra, dec)
    theirs = _map_to_radiosim(
        _africanus_cube(geometry, lmn, stokes, basis, feed_angle=-chi), basis
    )
    flipped = stokes.copy()
    flipped[3] *= -1.0
    control_v = _map_to_radiosim(
        _africanus_cube(geometry, lmn, flipped, basis, feed_angle=-chi), basis
    )
    control_icrs = _map_to_radiosim(
        _africanus_cube(geometry, lmn, stokes, basis), basis
    )
    floor = _floor(geometry, stokes, ours)
    residual = shared.headline_relative(ours, theirs)
    control_unmapped = shared.headline_relative(
        ours, _africanus_cube(geometry, lmn, stokes, basis)
    )
    control_v_flip = shared.headline_relative(ours, control_v)
    control_no_transport = shared.headline_relative(ours, control_icrs)
    shared.emit_metrics(
        f"africanus_{basis}_celestial",
        {
            "headline_relative": residual,
            "rho64": floor,
            "ratio_to_rho64": residual / floor,
            "control_unmapped": control_unmapped,
            "control_v_flipped": control_v_flip,
            "control_without_transport": control_no_transport,
        },
    )
    assert residual <= FLOOR_MULTIPLE * (floor + _angle_term(stokes, ours))
    assert control_unmapped > 1e-1
    assert control_v_flip > 1e-2
    assert control_no_transport > 1e-4


def test_az_za_frame_linear_full_stokes_agrees_with_africanus(tmp_path, sky):
    ra, dec, stokes = sky
    result, geometry = _run_case(tmp_path, "linear", "az_za", stokes, ra, dec)
    ours = np.asarray(result.visibilities)
    lmn, chi, psi = _directions_and_angles(geometry, ra, dec)
    theirs = _map_to_radiosim(
        _africanus_cube(geometry, lmn, stokes, "linear", feed_angle=psi - chi), "linear"
    )
    control_sign = _map_to_radiosim(
        _africanus_cube(geometry, lmn, stokes, "linear", feed_angle=-psi - chi),
        "linear",
    )
    floor = _floor(geometry, stokes, ours)
    angle_term = _angle_term(stokes, ours)
    residual = shared.headline_relative(ours, theirs)
    control = shared.headline_relative(ours, control_sign)
    shared.emit_metrics(
        "africanus_linear_az_za",
        {
            "headline_relative": residual,
            "rho64": floor,
            "angle_term": angle_term,
            "ratio_to_bound_unit": residual / (floor + angle_term),
            "control_feed_angle_sign": control,
        },
    )
    assert residual <= FLOOR_MULTIPLE * (floor + angle_term)
    assert control > 1e-2
