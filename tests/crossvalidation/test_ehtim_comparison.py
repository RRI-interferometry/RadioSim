"""Cross-simulator comparison of circular-receptor Jones algebra against eht-imaging.

Runs only in the optional ``crossval-ehtim`` pixi environment
(``ehtim 1.3.2``); elsewhere the module skips at import.  Marked ``crossval``
and ``slow``::

    pixi run -e crossval-ehtim crossval-ehtim

What is compared (audit case W2-10, tier 1)
===========================================

eht-imaging tracks a phase centre with no ``w`` term, while RadioSim is a
zenith drift scan, so the two codes' *visibilities* cannot be compared at
machine precision.  What they share is the 2x2 corruption algebra
``V -> J_p V J_q^H`` for circular receptors: field rotation on alt-az, Nasmyth
and equatorial mounts, a static feed rotation, leakage ``D`` and complex gains
``G``.  The test therefore runs RadioSim twice on one polarized source:

* ``U``: circular receptors, ``receptors.frame: celestial``, no ``jones:``
  section -- the uncorrupted cube (fringe, unit beam, Q/U transport and the
  1/2 coherency all included);
* ``C``: the same with ``receptors.frame: az_za``, one antenna's
  ``feed_rotation_deg = 45``, and ``jones: {D, G}``;

and hands ``U`` to eht-imaging's own ``add_jones_and_noise`` (thermal noise
off), which corrupts it with its own ``make_jones``.  The result must equal
``C``.

The convention mapping, stated before any number is looked at
=============================================================

* **Mount.**  eht-imaging's field rotation is
  ``phi = fr_elev * el + fr_par * par + fr_off`` with ``J = diag(e^-i phi,
  e^+i phi)`` (``observing/obs_simulate.py``); RadioSim's ``az_za`` angle is
  ``psi + nasmyth * el`` plus the feed rotation, ``nasmyth = +1`` for
  ``alt-az+nasmyth-r`` and ``-1`` for ``-l``, and ``0`` (never rotated) for an
  equatorial mount.  So ``(fr_par, fr_elev) = (1, 0), (1, +1), (1, -1), (0, 0)``
  and ``fr_off = feed_rotation_deg``.
* **D and G.**  Transfer unchanged: ``D = [[1, dR], [dL, 1]]`` is RadioSim's
  ``d0 = dR``, ``d1 = dL`` (``value_convention: casa_disk``), and a gain ``g``
  is ``amplitude_error = |g| - 1``, ``phase_error_rad = arg g``.  eht-imaging
  cannot take explicit gains: it draws them from a seed hashed with Python's
  ``hash()`` (``observing/obs_helpers.py``, ``hashrandn``), which is randomised
  per process.  The test shadows that module's ``hash`` with a SHA-256 of the
  same string (fixture ``_deterministic_ehtim_draw``), so eht-imaging's own
  generator draws the same gains in every process, reads them off its own
  ``make_jones`` and hands them to RadioSim: the same physical gains enter
  both codes, transferred, never fitted.
* **Geometry.**  eht-imaging derives the parallactic angle and elevation from
  its own station XYZ, sidereal time and catalogue coordinates.  To compare the
  algebra, every station is placed at ``R (cos lat, 0, sin lat)`` (so
  eht-imaging's latitude is the site's geodetic latitude), the observation uses
  ``timetype='GMST'`` with ``ra = 0`` and the time set to ``H / HOUR``, and
  ``dec`` is the source's apparent declination about the site pole.  ``(H,
  dec)`` invert the astropy ``AltAz`` direction RadioSim uses, so eht-imaging's
  ``el`` and ``par`` equal RadioSim's ``alt`` and ``psi`` up to rounding.
  eht-imaging's ``DEGREE`` and ``HOUR`` constants use a truncated pi
  (``3.141592653589``); the time is not wrapped into ``[0, 24)`` hours and
  ``fr_off`` is passed as ``45 * (pi/180) / DEGREE`` degrees, so that neither
  truncation enters (the audit named both: 2.5e-13 on ``fr_off``).

Tolerance
=========

Only 2x2 products and the rotation phases are compared; the uncorrupted cube
``U`` is handed to eht-imaging as is, so it carries no error of its own.  The
floor is a first-order worst case, in units of ``u = 2**-53``, per code:

* a Jones entry ``g * d * exp(+-i phi)`` is two complex products
  (``sqrt(5) u`` each) and one phase.  The phase carries ``u |phi|`` from the
  argument, ``|phi| <= pi + pi/2 + pi/4`` (parallactic angle, elevation,
  ``fr_off``), plus 8 u for each of the two angles (each code derives them
  from the same direction by a different route), plus 1 u for ``exp``;
* an output element is a sum of four terms ``J_p[i, k] V[k, l] conj(J_q[j, l])``,
  two more complex products each, and three additions.

That is ``2 (2 sqrt(5) + 7 pi / 4 + 17) + 2 sqrt(5) + 3`` u per term, doubled
for the two codes (about 123 u), times ``max sum_kl |J_p||V||J_q|`` over the
elements, divided by ``max|V'|`` (``_floor``; 1.4e-14 on this case).  Because
it is already a worst case, not an rms, the bound is the floor itself
(multiple 1).  The previous fixed bound 1e-14 had the same size but no
derivation.  Measured: about 5e-16 (``5.06e-16`` and ``5.4e-16`` in two runs
before the draw was made deterministic; the value with the deterministic draw
is in the docs table).  Controls (each must fail): the opposite field-rotation
sign, the Nasmyth sign flipped, and ``dR``/``dL`` swapped.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

pytestmark = [pytest.mark.crossval, pytest.mark.slow]

ehtim = pytest.importorskip(
    "ehtim",
    reason=(
        "eht-imaging is only present in the optional `crossval-ehtim` pixi "
        "environment; run `pixi run -e crossval-ehtim crossval-ehtim`"
    ),
)

import crossval_shared as shared  # noqa: E402

REFERENCE_EHTIM_VERSION = "1.3.2"

DIAMETER_M = 10.0
ANTENNA_ENU_M = (
    (0.0, 0.0, 0.0),
    (31.0, 12.0, 0.7),
    (-18.0, 44.0, -1.2),
    (52.0, -27.0, 2.1),
)
SITES = ("A0", "A1", "A2", "A3")
MOUNT_TYPES = ("alt-az", "alt-az+nasmyth-r", "alt-az+nasmyth-l", "equatorial")
FR_PAR_FR_ELEV = ((1.0, 0.0), (1.0, 1.0), (1.0, -1.0), (0.0, 0.0))
FEED_ROTATION_DEG = (0.0, 0.0, 45.0, 0.0)
D_R = (0.031 + 0.012j, -0.024 + 0.041j, 0.017 - 0.036j, -0.045 - 0.008j)
D_L = (-0.019 + 0.027j, 0.038 - 0.015j, -0.029 - 0.022j, 0.011 + 0.049j)
GAIN_KW = {
    "ampcal": False,
    "phasecal": False,
    "rlgaincal": False,
    "opacitycal": True,
    "gainp": 0.1,
    "gain_offset": 0.15,
    "phase_std": 0.6,
    "rlratio_std": 0.08,
    "rlphase_std": 0.4,
    "sigmat": 0.0,
    "phasesigmat": 0.0,
    "rlgsigmat": 0.0,
    "rlpsigmat": 0.0,
    "seed": 20261118,
}
FREQUENCIES_HZ = (1.2e8, 1.5e8)
CHANNEL_WIDTH_HZ = 1.0e5
START_TIME_ISO = "2025-01-01T00:00:00"
TIME_SAMPLES = 3
CADENCE_S = 900.0
SOURCE_IQUV = (2.0, 0.3, -0.5, 0.15)
SOURCE_SEED = 7
FLOOR_MULTIPLE = 1.0
STATION_RADIUS_M = 6371000.0


@pytest.fixture(autouse=True)
def _pinned_earth_orientation():
    """Every reference-side astropy transform uses RadioSim's pinned IERS table."""
    with shared.pinned_earth_orientation():
        yield


def _stable_hash(text: str) -> int:
    """A process-independent stand-in for ``hash(str)``."""
    import hashlib

    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "little")


@pytest.fixture(autouse=True)
def _deterministic_ehtim_draw(monkeypatch):
    """Make eht-imaging's hash-seeded draws the same in every process.

    ``obs_helpers.hashrandn`` and its siblings seed NumPy with
    ``hash(",".join(map(repr, args))) % 4294967295``; the name ``hash`` is looked
    up in that module's globals first, so shadowing it there changes only the
    seed, not eht-imaging's generator or its use.
    """
    from ehtim.observing import obs_helpers

    monkeypatch.setattr(obs_helpers, "hash", _stable_hash, raising=False)


def _floor(plain: np.ndarray, gains, ours: np.ndarray) -> float:
    """The first-order worst-case float64 floor of the corruption, relative."""
    u = shared.UNIT_ROUNDOFF
    root5 = math.sqrt(5.0)
    phase = math.pi + math.pi / 2.0 + math.pi / 4.0
    jones_entry = 2.0 * root5 + phase + 2.0 * 8.0 + 1.0
    per_code = 2.0 * jones_entry + 2.0 * root5 + 3.0
    lookup = np.abs(
        np.array(
            [
                [[abs(g_r), abs(g_r) * abs(d_r)], [abs(g_l) * abs(d_l), abs(g_l)]]
                for (g_r, g_l), d_r, d_l in zip(gains, D_R, D_L, strict=True)
            ]
        )
    )
    return float(2.0 * per_code * u * _envelope(plain, lookup) / np.max(np.abs(ours)))


def _envelope(plain: np.ndarray, jones_abs: np.ndarray) -> float:
    """``max sum_kl |J_p[i,k]| |V[k,l]| |J_q[j,l]|`` over the cube's elements.

    Baselines follow antenna order (the layout numbers 0..3 in ``SITES`` order).
    """
    pairs = [(i, j) for i in range(len(SITES)) for j in range(i + 1, len(SITES))]
    value = np.abs(plain).reshape(plain.shape[:-1] + (2, 2))
    largest = 0.0
    for baseline, (first, second) in enumerate(pairs):
        envelope = jones_abs[first] @ value[:, baseline] @ jones_abs[second].T
        largest = max(largest, float(np.max(envelope)))
    return largest


def _eht_gains() -> list[tuple[complex, complex]]:
    """``(gR, gL)`` per station from eht-imaging's own ``make_jones`` in this process."""
    import ehtim.const_def as ehc
    from ehtim.obsdata import Obsdata
    from ehtim.observing.obs_simulate import make_jones

    rows = [(s, 6.0e6, 0.0, 1.0e5, 1.0, 1.0, 0j, 0j, 0.0, 0.0, 0.0) for s in SITES]
    tarr = np.array(rows, dtype=ehc.DTARR)
    data = []
    for i in range(len(SITES)):
        for j in range(i + 1, len(SITES)):
            data.append(
                (
                    1.0,
                    60.0,
                    SITES[i],
                    SITES[j],
                    0,
                    0,
                    1,
                    1,
                    1 + 0j,
                    1 + 0j,
                    0j,
                    0j,
                    1,
                    1,
                    1,
                    1,
                )
            )
    # Ragged time groups: with numpy 2, equal-length groups make Obsdata.tlist()
    # a 2-D object array that make_jones cannot index (audit W2-10).
    data.append(
        (2.0, 60.0, SITES[0], SITES[1], 0, 0, 1, 1, 1 + 0j, 1 + 0j, 0j, 0j, 1, 1, 1, 1)
    )
    obs = Obsdata(
        0.0,
        -20.0,
        1.2e8,
        1e6,
        np.array(data, dtype=ehc.DTPOL_CIRC),
        tarr,
        polrep="circ",
        mjd=60676,
        timetype="GMST",
    )
    jones = make_jones(obs, dcal=True, frcal=True, dterm_offset=0.0, **GAIN_KW)
    gains = []
    for site in SITES:
        matrix = jones[site][1.0]
        assert matrix[0, 1] == 0 and matrix[1, 0] == 0
        gains.append((complex(matrix[0, 0]), complex(matrix[1, 1])))
    return gains


def _run(tmp_path: Path, *, corrupted: bool, gains, ra, dec):
    tmp_path.mkdir(parents=True, exist_ok=True)
    frequencies = np.array(FREQUENCIES_HZ)
    stokes = np.array(SOURCE_IQUV)[:, None, None] * np.ones((4, frequencies.size, 1))
    shared.write_point_skyh5(tmp_path / "sky.skyh5", ra, dec, stokes, frequencies)
    array = shared.write_uvfits_array(
        tmp_path / "array.uvfits", ANTENNA_ENU_M, MOUNT_TYPES, DIAMETER_M, frequencies
    )
    beamfits = shared.write_unit_beamfits(tmp_path / "unit.beamfits")
    mapping = shared.base_mapping(
        layout=tmp_path / "unused.txt",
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
    mapping["instrument"] = {
        "source": {"kind": "layout_file", "path": str(array), "format": "uvfits"},
        "default_diameter_m": DIAMETER_M,
    }
    receptors: dict = {
        "default": {"basis": "circular", "feed_rotation_deg": 0.0},
        "output_basis": "auto",
        "frame": "celestial",
    }
    if corrupted:
        receptors["frame"] = "az_za"
        receptors["antenna_geometry"] = "array_reference"
        receptors["array_reference_tolerance"] = {"frame_angle_rad": 1e-3}
        receptors["overrides"] = [
            {"antenna": {"kind": "number", "number": index}, "feed_rotation_deg": angle}
            for index, angle in enumerate(FEED_ROTATION_DEG)
            if angle != 0.0
        ]
        mapping["jones"] = {
            "value_convention": "casa_disk",
            "G": {
                "per_antenna": [
                    {
                        "antenna": index,
                        "feed": feed,
                        "amplitude_error": abs(gain) - 1.0,
                        "phase_error_rad": float(np.angle(gain)),
                    }
                    for index, pair in enumerate(gains)
                    for feed, gain in enumerate(pair)
                ]
            },
            "D": {
                "d_terms": {"kind": "explicit", "d0": [0.0, 0.0], "d1": [0.0, 0.0]},
                "per_antenna": [
                    {
                        "antenna": index,
                        "feed": feed,
                        "d_term": {"kind": "explicit", "d": [value.real, value.imag]},
                    }
                    for index in range(len(SITES))
                    for feed, value in enumerate((D_R[index], D_L[index]))
                ],
            },
        }
    mapping["receptors"] = receptors
    result = shared.run_radiosim(mapping)
    return result, shared.resolved_geometry(result)


def _hour_angle_and_dec(geometry, ra, dec):
    from astropy import units
    from astropy.coordinates import AltAz, SkyCoord
    from astropy.time import Time

    coords = SkyCoord(ra=ra * units.rad, dec=dec * units.rad, frame="icrs")
    out = []
    for jd1, jd2 in zip(geometry.jd1, geometry.jd2, strict=True):
        frame = AltAz(
            obstime=Time(jd1, jd2, format="jd", scale="utc"),
            location=shared.earth_location(),
            pressure=0.0 * units.hPa,
        )
        horizontal = coords.transform_to(frame)
        alt, az = float(horizontal.alt.rad[0]), float(horizontal.az.rad[0])
        hour_angle, apparent_dec, _ = shared.hour_angle_and_dec_of_date(
            alt, az, frame.obstime, shared.earth_location()
        )
        out.append((float(hour_angle), float(apparent_dec)))
    return out


def _ehtim_corrupt(uncorrupted, geometry, angles, *, control: str = "none"):
    import ehtim.const_def as ehc

    # The altitude of the pole the hour angles are about, at the first sample:
    # polar motion moves it by under 1e-11 rad over the run.
    from astropy.time import Time
    from ehtim.obsdata import Obsdata
    from ehtim.observing.obs_simulate import add_jones_and_noise

    *_, latitude = shared.hour_angle_and_dec_of_date(
        0.0,
        0.0,
        Time(geometry.jd1[0], geometry.jd2[0], format="jd", scale="utc"),
        shared.earth_location(),
    )
    rows = []
    for index, site in enumerate(SITES):
        fr_par, fr_elev = FR_PAR_FR_ELEV[index]
        if control == "flip_par":
            fr_par = -fr_par
        if control == "flip_nasmyth":
            fr_elev = -fr_elev
        d_r, d_l = D_R[index], D_L[index]
        if control == "swap_d":
            d_r, d_l = d_l, d_r
        fr_off = FEED_ROTATION_DEG[index] * (math.pi / 180.0) / ehc.DEGREE
        rows.append(
            (
                site,
                STATION_RADIUS_M * math.cos(latitude),
                0.0,
                STATION_RADIUS_M * math.sin(latitude),
                1.0,
                1.0,
                d_r,
                d_l,
                fr_par,
                fr_elev,
                fr_off,
            )
        )
    tarr = np.array(rows, dtype=ehc.DTARR)
    keywords = {"dcal": False, "frcal": False, "dterm_offset": 0.0, **GAIN_KW}
    lookup = {int(n): k for k, n in enumerate(geometry.numbers)}
    out = np.zeros_like(uncorrupted)
    for time_index, (hour_angle, apparent_dec) in enumerate(angles):
        hours = hour_angle / ehc.HOUR  # not wrapped into [0, 24): see the docstring
        for freq_index, frequency in enumerate(geometry.frequencies_hz):
            data = []
            for baseline, (first, second) in enumerate(geometry.pairs):
                rr, rl, lr, ll = uncorrupted[time_index, baseline, freq_index]
                data.append(
                    (
                        hours,
                        60.0,
                        SITES[lookup[int(first)]],
                        SITES[lookup[int(second)]],
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        rr,
                        ll,
                        rl,
                        lr,
                        1.0,
                        1.0,
                        1.0,
                        1.0,
                    )
                )
            data.append(
                (
                    hours + 0.5,
                    60.0,
                    SITES[0],
                    SITES[1],
                    0,
                    0,
                    0,
                    0,
                    0j,
                    0j,
                    0j,
                    0j,
                    1,
                    1,
                    1,
                    1,
                )
            )
            obs = Obsdata(
                0.0,
                apparent_dec / ehc.DEGREE,
                float(frequency),
                1e6,
                np.array(data, dtype=ehc.DTPOL_CIRC),
                tarr,
                polrep="circ",
                mjd=60676,
                timetype="GMST",
            )
            corrupted = add_jones_and_noise(
                obs, add_th_noise=False, verbose=False, **keywords
            )
            for baseline, (first, second) in enumerate(geometry.pairs):
                match = corrupted[
                    (corrupted["time"] == hours)
                    & (corrupted["t1"] == SITES[lookup[int(first)]])
                    & (corrupted["t2"] == SITES[lookup[int(second)]])
                ]
                assert len(match) == 1
                out[time_index, baseline, freq_index] = [
                    match["rrvis"][0],
                    match["rlvis"][0],
                    match["lrvis"][0],
                    match["llvis"][0],
                ]
    return out


def test_ehtim_version_is_the_pinned_reference():
    import importlib.metadata

    assert importlib.metadata.version("ehtim") == REFERENCE_EHTIM_VERSION


def test_circular_field_rotation_leakage_and_gains_agree_with_ehtim(tmp_path):
    ra, dec = shared.sources_above_horizon(START_TIME_ISO, 1, SOURCE_SEED, 40.0)
    gains = _eht_gains()
    plain, geometry = _run(tmp_path / "u", corrupted=False, gains=gains, ra=ra, dec=dec)
    full, geometry_c = _run(tmp_path / "c", corrupted=True, gains=gains, ra=ra, dec=dec)
    assert tuple(str(c) for c in plain.correlations) == ("RR", "RL", "LR", "LL")
    assert np.array_equal(geometry.pairs, geometry_c.pairs)
    angles = _hour_angle_and_dec(geometry, ra, dec)
    ours = np.asarray(full.visibilities)
    theirs = _ehtim_corrupt(np.asarray(plain.visibilities), geometry, angles)
    residual = shared.headline_relative(ours, theirs)
    controls = {
        name: shared.headline_relative(
            ours,
            _ehtim_corrupt(
                np.asarray(plain.visibilities), geometry, angles, control=name
            ),
        )
        for name in ("flip_par", "flip_nasmyth", "swap_d")
    }
    assert [tuple(int(n) for n in pair) for pair in geometry.pairs] == [
        (i, j) for i in range(len(SITES)) for j in range(i + 1, len(SITES))
    ]
    bound = FLOOR_MULTIPLE * _floor(np.asarray(plain.visibilities), gains, ours)
    shared.emit_metrics(
        "ehtim_circular_P_D_G",
        {
            "headline_relative": residual,
            "floor": bound / FLOOR_MULTIPLE,
            "bound": bound,
            "gains": [str(g) for pair in gains for g in pair],
            **{f"control_{k}": v for k, v in controls.items()},
        },
    )
    assert residual <= bound
    for value in controls.values():
        assert value > 1e-3
