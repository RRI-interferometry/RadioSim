"""Cross-simulator comparison of the direction-independent G, B, Kd and Rc terms against hera_sim.

Runs only in the optional ``crossval-herasim`` pixi environment
(``hera_sim 4.3.1``); elsewhere the module skips at import.  Marked
``crossval`` and ``slow``::

    pixi run -e crossval-herasim crossval-herasim

What is compared (audit case W1-17)
===================================

hera_sim's ``sigchain`` corrupts finished visibilities with per-antenna gains
``V_ij -> V_ij g_i conj(g_j)`` (``sigchain.apply_gains``).  The test runs
RadioSim twice on one small polarized sky -- once without a ``jones:`` section
(``U``) and once with ``G``, ``B``, ``Kd`` and ``Rc`` (``C``) -- and lets
hera_sim apply the same physical gains to ``U``.  Each (antenna, feed) gets its
own value, and the gains are applied per correlation with pseudo-antenna keys
``(antenna, feed)``, so that correlation ``ab`` on baseline ``(i, j)`` gets
``g_{i,a} conj(g_{j,b})``.  The bandpass, delay and reflection gains come from
hera_sim's own generators (``Bandpass`` with ``gain_spread = 0`` and a fixed
delay, ``Reflections`` with zero jitter); hera_sim has no generator for a
constant complex gain, so ``G`` is ``(1 + a) exp(i phi)`` written here.

The convention mapping, stated before any number is looked at
=============================================================

hera_sim works in pyuvdata's visibility domain, which holds the complex
conjugate of RadioSim's in-memory cube (a per-baseline ``w`` phase is common to
``U`` and ``C`` and cancels).  RadioSim's ``jones.value_convention: pyuvdata``
names exactly that domain for the values a user types: it conjugates every
complex ``G`` and ``B`` value before building matrices.  So the ``G``
amplitudes and phases and the ``B`` coefficients are written once and given
to both codes unchanged.  Delays in seconds and every ``Rc`` value are read in
RadioSim's internal convention under either setting, so for those the mapping
is explicit:

* ``Kd``: RadioSim ``exp(-2 pi i nu tau)`` (``nu_ref = 0``) is, conjugated,
  hera_sim's ``exp(+2 pi i nu tau)``: the same ``tau``.
* ``Rc``: RadioSim ``1 + A exp(-2 pi i nu tau + i phi)`` is, conjugated,
  hera_sim's ``Reflections(amp=A, dly=tau, phs=-phi)``.

Frequencies and delays are passed to hera_sim in hertz and seconds, so the
``GHz * ns`` product of hera_sim's documented units does not enter.

Tolerance
=========

Both sides start from RadioSim's own uncorrupted cube, so no fringe rounding
enters.  The floor is a first-order worst case, evaluated for every
``(time, baseline, channel, correlation)`` element from that element's own
antennas and feeds (``_element_floor``).  Each code builds the corruption
``g_i(nu) conj(g_j(nu))`` once, with a relative rounding of at most, in units
of ``u = 2**-53``:

* ``7 sqrt(5)``: seven complex products join the eight factors;
* ``2 x 6``: each antenna's quadratic bandpass polynomial;
* ``|phi_G,i| + |phi_G,j| + 2``: the two gain phases and their ``exp``;
* ``2 pi nu (|tau_i| + |tau_j|) + 2``: the two delay phases;
* ``A / (1 - A) * (2 (2 pi nu tau_Rc + 1) + |phi_Rc,i| + |phi_Rc,j|) + 2``:
  the reflection phase rounds on a term of amplitude ``A = 0.03``, so it is
  scaled by ``A`` relative to ``|1 + A exp(...)| >= 1 - A``, plus the ``1 +``.

Call that ``e``.  RadioSim applies it to each source before the source sum and
hera_sim to the sum, so the element is off by at most
``e (S1 + |V|) + 2 u log2(N) S1``, with ``S1 = |g_i g_j| sum_s I_s(nu)`` (each
correlation of a source is at most its ``I``) and the last term the two
source sums of the two RadioSim runs.  The test asserts every element's
difference is within that floor (multiple 1: it is already a worst case) and
reports the headline ``max|diff| / max|V|``.  The previous bound charged the
whole 170 rad reflection phase to a unit-amplitude term and took the worst
antenna for every baseline: 2.1e-13, about 430 times the measured 4.9e-16.
The audit measured 4.6e-15.  Controls: ``Rc`` with the phase not negated,
and the two feeds swapped, must fail.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

pytestmark = [pytest.mark.crossval, pytest.mark.slow]

hera_sim = pytest.importorskip(
    "hera_sim",
    reason=(
        "hera_sim is only present in the optional `crossval-herasim` pixi "
        "environment; run `pixi run -e crossval-herasim crossval-herasim`"
    ),
)

import crossval_shared as shared  # noqa: E402

REFERENCE_HERASIM_VERSION = "4.3.1"

DIAMETER_M = 14.0
ANTENNA_ENU_M = (
    (0.0, 0.0, 0.0),
    (14.6, 0.0, 0.3),
    (7.3, 12.644, -0.4),
    (-21.9, 25.3, 0.8),
)
FREQUENCIES_HZ = (1.20e8, 1.35e8, 1.50e8, 1.65e8, 1.80e8)
CHANNEL_WIDTH_HZ = 1.0e5
START_TIME_ISO = "2025-01-01T00:00:00"
TIME_SAMPLES = 2
CADENCE_S = 300.0
SOURCE_COUNT = 12
SKY_SEED = 20261117
FLOOR_MULTIPLE = 1.0

# Per (antenna, feed), written in the pyuvdata/hera_sim domain.
GAIN_AMPLITUDE_ERROR = ((0.05, -0.03), (-0.02, 0.07), (0.11, 0.0), (-0.06, 0.04))
GAIN_PHASE_RAD = ((0.3, -0.2), (-0.45, 0.1), (0.05, 0.6), (-0.15, -0.35))
BANDPASS_REFERENCE_HZ = 1.5e8
BANDPASS_SCALE_HZ = 3.0e7
BANDPASS_COEFFICIENTS = (
    ((1.0, (0.02, 0.01), (-0.01, 0.0)), (1.0, (-0.03, 0.02), (0.005, -0.004))),
    ((1.0, (0.01, -0.02), (0.0, 0.01)), (1.0, (0.04, 0.0), (-0.02, 0.003))),
    ((1.0, (-0.02, 0.0), (0.01, 0.01)), (1.0, (0.0, 0.03), (0.0, -0.01))),
    ((1.0, (0.03, 0.01), (-0.004, 0.0)), (1.0, (-0.01, -0.01), (0.006, 0.002))),
)
DELAY_S = ((2.0e-9, -3.5e-9), (5.0e-9, 1.2e-9), (-4.1e-9, 0.0), (2.6e-8, -1.1e-9))
REFLECTION_AMPLITUDE = 0.03
REFLECTION_DELAY_S = 1.5e-7
REFLECTION_PHASE_RAD = ((0.4, -0.9), (1.3, 0.2), (-0.6, 2.1), (0.8, -1.7))


@pytest.fixture(autouse=True)
def _pinned_earth_orientation():
    """Every reference-side astropy transform uses RadioSim's pinned IERS table."""
    with shared.pinned_earth_orientation():
        yield


def _complex(value) -> complex:
    return complex(*value) if isinstance(value, tuple) else complex(value)


def _jones_section() -> dict:
    def as_input(value):
        return list(value) if isinstance(value, tuple) else value

    antennas = range(len(ANTENNA_ENU_M))
    return {
        "value_convention": "pyuvdata",
        "G": {
            "per_antenna": [
                {
                    "antenna": antenna,
                    "feed": feed,
                    "amplitude_error": GAIN_AMPLITUDE_ERROR[antenna][feed],
                    "phase_error_rad": GAIN_PHASE_RAD[antenna][feed],
                }
                for antenna in antennas
                for feed in (0, 1)
            ]
        },
        "B": {
            "model": {
                "kind": "polynomial",
                "coefficients": [1.0],
                "reference_frequency_hz": BANDPASS_REFERENCE_HZ,
                "scale_frequency_hz": BANDPASS_SCALE_HZ,
            },
            "per_antenna": [
                {
                    "antenna": antenna,
                    "feed": feed,
                    "model": {
                        "kind": "polynomial",
                        "coefficients": [
                            as_input(c) for c in BANDPASS_COEFFICIENTS[antenna][feed]
                        ],
                        "reference_frequency_hz": BANDPASS_REFERENCE_HZ,
                        "scale_frequency_hz": BANDPASS_SCALE_HZ,
                    },
                }
                for antenna in antennas
                for feed in (0, 1)
            ],
        },
        "Kd": {
            "reference_frequency_hz": 0.0,
            "per_antenna": [
                {"antenna": antenna, "feed": feed, "delay_s": DELAY_S[antenna][feed]}
                for antenna in antennas
                for feed in (0, 1)
                if DELAY_S[antenna][feed] != 0.0
            ],
        },
        "Rc": {
            "amplitude": REFLECTION_AMPLITUDE,
            "cable_delay_s": REFLECTION_DELAY_S,
            "per_antenna": [
                {
                    "antenna": antenna,
                    "feed": feed,
                    "phase_rad": REFLECTION_PHASE_RAD[antenna][feed],
                }
                for antenna in antennas
                for feed in (0, 1)
            ],
        },
    }


def _run(tmp_path, *, with_jones: bool, ra, dec, stokes):
    tmp_path.mkdir(parents=True, exist_ok=True)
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
        "default": {"basis": "linear", "feed_rotation_deg": 0.0},
        "output_basis": "auto",
        "frame": "celestial",
    }
    if with_jones:
        mapping["jones"] = _jones_section()
    result = shared.run_radiosim(mapping)
    return result, shared.resolved_geometry(result)


def _hera_sim_gains(frequencies, *, rc_phase_sign: float = -1.0):
    """``{(antenna, feed): gain(nu)}`` in the pyuvdata domain, from hera_sim generators."""
    from hera_sim import sigchain

    x = (frequencies - BANDPASS_REFERENCE_HZ) / BANDPASS_SCALE_HZ
    gains = {}
    for antenna in range(len(ANTENNA_ENU_M)):
        for feed in (0, 1):
            coefficients = [_complex(c) for c in BANDPASS_COEFFICIENTS[antenna][feed]]
            shape = sum(c * x**k for k, c in enumerate(coefficients))
            delay = DELAY_S[antenna][feed]
            bandpass = sigchain.Bandpass(
                gain_spread=0.0, dly_rng=(delay, delay), bp_poly=lambda f, s=shape: s
            )
            reflection = sigchain.Reflections(
                amp=REFLECTION_AMPLITUDE,
                dly=REFLECTION_DELAY_S,
                phs=rc_phase_sign * REFLECTION_PHASE_RAD[antenna][feed],
                conj=False,
                amp_jitter=0,
                dly_jitter=0,
            )
            rng = np.random.default_rng(0)
            constant = (1.0 + GAIN_AMPLITUDE_ERROR[antenna][feed]) * np.exp(
                1j * GAIN_PHASE_RAD[antenna][feed]
            )
            gains[(antenna, feed)] = (
                constant
                * bandpass(frequencies, [0], rng=rng)[0]
                * reflection(frequencies, [0], rng=rng)[0]
            )
    return gains


def _apply(uncorrupted_pyuvdata, geometry, gains, *, swap_feeds: bool = False):
    """hera_sim's ``apply_gains`` on each (baseline, correlation); feeds X = 0, Y = 1."""
    from hera_sim import sigchain

    feeds = {"XX": (0, 0), "XY": (0, 1), "YX": (1, 0), "YY": (1, 1)}
    lookup = {int(n): k for k, n in enumerate(geometry.numbers)}
    out = np.empty_like(uncorrupted_pyuvdata)
    for baseline, (first, second) in enumerate(geometry.pairs):
        i, j = lookup[int(first)], lookup[int(second)]
        for pol, (fa, fb) in enumerate(feeds.values()):
            if swap_feeds:
                fa, fb = 1 - fa, 1 - fb
            keyed = {("i", "a"): gains[(i, fa)], ("j", "b"): gains[(j, fb)]}
            out[:, baseline, :, pol] = sigchain.apply_gains(
                uncorrupted_pyuvdata[:, baseline, :, pol],
                keyed,
                (("i", "a"), ("j", "b")),
            )
    return out


def _element_floor(geometry, gains, stokes, visibilities) -> np.ndarray:
    """The first-order worst-case absolute floor of every element (module docstring)."""
    u = shared.UNIT_ROUNDOFF
    frequencies = np.asarray(geometry.frequencies_hz, dtype=np.float64)
    feeds = ((0, 0), (0, 1), (1, 0), (1, 1))
    lookup = {int(n): k for k, n in enumerate(geometry.numbers)}
    amplitude = REFLECTION_AMPLITUDE / (1.0 - REFLECTION_AMPLITUDE)
    rc_argument = 2.0 * math.pi * frequencies * REFLECTION_DELAY_S + 1.0
    intensity = np.abs(stokes[0]).sum(axis=1)  # (n_freq,)
    log_n = math.log2(SOURCE_COUNT)
    floor = np.zeros(visibilities.shape, dtype=np.float64)
    for baseline, (first, second) in enumerate(geometry.pairs):
        i, j = lookup[int(first)], lookup[int(second)]
        for pol, (fa, fb) in enumerate(feeds):
            relative = (
                7.0 * math.sqrt(5.0)
                + 2.0 * 6.0
                + abs(GAIN_PHASE_RAD[i][fa])
                + abs(GAIN_PHASE_RAD[j][fb])
                + 2.0
                + 2.0
                * math.pi
                * frequencies
                * (abs(DELAY_S[i][fa]) + abs(DELAY_S[j][fb]))
                + 2.0
                + amplitude
                * (
                    2.0 * rc_argument
                    + abs(REFLECTION_PHASE_RAD[i][fa])
                    + abs(REFLECTION_PHASE_RAD[j][fb])
                )
                + 2.0
            ) * u
            s1 = np.abs(gains[(i, fa)]) * np.abs(gains[(j, fb)]) * intensity
            element = np.abs(visibilities[:, baseline, :, pol])
            floor[:, baseline, :, pol] = (
                relative[None, :] * (s1[None, :] + element) + 2.0 * u * log_n * s1
            )
    return floor


def test_herasim_version_is_the_pinned_reference():
    assert hera_sim.__version__ == REFERENCE_HERASIM_VERSION


def test_g_b_kd_rc_agree_with_hera_sim_sigchain(tmp_path):
    frequencies = np.array(FREQUENCIES_HZ)
    ra, dec = shared.sources_above_horizon(START_TIME_ISO, SOURCE_COUNT, SKY_SEED, 30.0)
    rng = np.random.default_rng(SKY_SEED + 3)
    intensity = rng.uniform(0.5, 4.0, SOURCE_COUNT)
    stokes = np.zeros((4, frequencies.size, SOURCE_COUNT))
    stokes[0] = intensity
    stokes[1] = intensity * rng.uniform(-0.2, 0.2, SOURCE_COUNT)
    stokes[2] = intensity * rng.uniform(-0.2, 0.2, SOURCE_COUNT)
    stokes[3] = intensity * rng.uniform(-0.05, 0.05, SOURCE_COUNT)
    plain, geometry = _run(
        tmp_path / "u", with_jones=False, ra=ra, dec=dec, stokes=stokes
    )
    corrupted, geometry_c = _run(
        tmp_path / "c", with_jones=True, ra=ra, dec=dec, stokes=stokes
    )
    assert np.array_equal(geometry.pairs, geometry_c.pairs)
    assert tuple(str(c) for c in plain.correlations) == ("XX", "XY", "YX", "YY")

    ours = np.conj(np.asarray(corrupted.visibilities))
    uncorrupted = np.conj(np.asarray(plain.visibilities))
    gains = _hera_sim_gains(frequencies)
    theirs = _apply(uncorrupted, geometry, gains)
    residual = shared.headline_relative(ours, theirs)
    control_rc = shared.headline_relative(
        ours,
        _apply(uncorrupted, geometry, _hera_sim_gains(frequencies, rc_phase_sign=1.0)),
    )
    control_feeds = shared.headline_relative(
        ours,
        _apply(uncorrupted, geometry, _hera_sim_gains(frequencies), swap_feeds=True),
    )

    floor = _element_floor(geometry, gains, stokes, theirs)
    worst = float(np.max(np.abs(ours - theirs) / floor))
    bound = FLOOR_MULTIPLE * float(np.max(floor)) / float(np.max(np.abs(theirs)))
    shared.emit_metrics(
        "herasim_G_B_Kd_Rc",
        {
            "headline_relative": residual,
            "largest_element_floor_relative": bound,
            "max_element_ratio_to_floor": worst,
            "control_rc_phase_not_negated": control_rc,
            "control_feeds_swapped": control_feeds,
        },
    )
    assert worst <= FLOOR_MULTIPLE
    assert residual <= bound
    assert control_rc > 1e-3
    assert control_feeds > 1e-3
