"""Cross-simulator comparison of the Stokes-I point-source RIME against ``matvis``.

Runs only in the optional ``crossval-matvis`` pixi environment (``matvis 1.3.3``
from PyPI); in every other environment the module skips at import.  Every test
is marked ``crossval`` and ``slow``, so the standard gate deselects it::

    pixi run -e crossval-matvis crossval-matvis

The case (audit case W1-02, shrunk)
===================================

Seven antennas with ``Up`` offsets of several metres (so ``w`` is never zero),
40 point sources uniform in solid angle above 20 degrees altitude at the first
sample, a power-law Stokes-I spectrum stored exactly on the three channels
(``spectral_type='full'``), three samples 60 s apart, and the same analytic Airy
beam on both sides: RadioSim's ``circular_aperture`` with a uniform taper and
``pyuvdata.analytic_beam.AiryBeam(diameter=14)``, both
``2 J1(x) / x`` with ``x = pi D sin(theta) / lambda``.  ``matvis`` receives
RadioSim's resolved antenna ENU, two-part UTC instants and baseline order.

The convention mapping, stated before any number is looked at
=============================================================

``matvis`` forms ``V_ij = sum_s conj(z_i) z_j`` with
``z = A sqrt(I/2) exp(+2 pi i nu x.s / c)`` (``matvis/cpu/matprod.py``,
``matvis/core/tau.py``), so its fringe is ``exp(+2 pi i (x_j - x_i).s nu/c)``
with the full ``w n`` term.  RadioSim evaluates
``exp(-2 pi i (u l + v m + w (n - 1)))`` on ``x(ant2) - x(ant1)``.  Both carry
the 1/2 coherency.  Hence, with ``(i, j) = (ant1, ant2)``::

    V_matvis = conj(V_RS) * exp(+2 pi i w nu / c),   w = Up(ant2) - Up(ant1)

``matvis`` is Stokes I only (``polarized=False``); it is compared with
RadioSim's ``XX``, and RadioSim's ``YY`` must equal its ``XX`` bit for bit for an
unpolarized sky and a scalar beam.

Tolerance
=========

The bound is ten times the float64 floor ``rho64`` of the case (the audit's
"at the floor" criterion), with ``S1`` the beam-weighted ``sum I A^2 / 2``
evaluated independently with astropy altitudes and ``scipy.special.j1``.  The audit
measured 3.7e-14 against a floor of 7.2e-13 on a 22-antenna, 1.4 km array.  The
measured value on this case is recorded in the docs table.  Two controls
(no mapping; conjugate without the ``w`` phase) must fail at order one, which
shows the comparison can see a convention error.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytestmark = [pytest.mark.crossval, pytest.mark.slow]

matvis = pytest.importorskip(
    "matvis",
    reason=(
        "matvis is only present in the optional `crossval-matvis` (and "
        "`crossval-fftvis`) pixi environment; run `pixi run -e crossval-matvis "
        "crossval-matvis`"
    ),
)

import crossval_shared as shared  # noqa: E402

REFERENCE_MATVIS_VERSION = "1.3.3"

DIAMETER_M = 14.0
ANTENNA_ENU_M = (
    (0.0, 0.0, 0.0),
    (14.6, 0.0, 0.31),
    (7.3, 12.644, -0.42),
    (-21.9, 12.644, 0.18),
    (37.5, 12.1, 1.8),
    (-45.3, 48.7, -2.6),
    (96.2, -61.4, 4.1),
)
FREQUENCIES_HZ = (1.00e8, 1.50e8, 1.90e8)
CHANNEL_WIDTH_HZ = 1.0e5
START_TIME_ISO = "2025-01-01T00:00:00"
TIME_SAMPLES = 3
CADENCE_S = 60.0
SOURCE_COUNT = 40
SKY_SEED = 20261211
MIN_ALTITUDE_DEG = 20.0
FLOOR_MULTIPLE = 10.0


@pytest.fixture(autouse=True)
def _pinned_earth_orientation():
    """Every reference-side astropy transform uses RadioSim's pinned IERS table."""
    with shared.pinned_earth_orientation():
        yield


def build_airy_case(tmp_path: Path):
    """Run RadioSim on the shared Airy case; return the result, catalogue and floor."""
    frequencies = np.array(FREQUENCIES_HZ, dtype=np.float64)
    ra, dec = shared.sources_above_horizon(
        START_TIME_ISO, SOURCE_COUNT, SKY_SEED, MIN_ALTITUDE_DEG
    )
    rng = np.random.default_rng(SKY_SEED + 1)
    flux_150 = 10.0 ** rng.uniform(-1.0, 1.0, SOURCE_COUNT)
    alpha = rng.uniform(-1.2, -0.2, SOURCE_COUNT)
    stokes = np.zeros((4, frequencies.size, SOURCE_COUNT))
    stokes[0] = flux_150[None, :] * (frequencies[:, None] / 1.5e8) ** alpha[None, :]
    sky = shared.write_point_skyh5(tmp_path / "sky.skyh5", ra, dec, stokes, frequencies)
    layout = shared.write_layout(tmp_path / "layout.txt", ANTENNA_ENU_M, DIAMETER_M)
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
            "mode": "analytic",
            "model": {"kind": "circular_aperture", "taper": {"kind": "uniform"}},
        },
    )
    result = shared.run_radiosim(mapping)
    geometry = shared.resolved_geometry(result)
    flux = np.asarray(sky.stokes[0].value, dtype=np.float64)  # (freq, source)
    ours = np.asarray(result.visibilities)
    bmax = float(np.linalg.norm(geometry.baseline_enu_m, axis=1).max())
    s1 = _beam_weighted_s1(geometry, sky, flux)
    floor = shared.rho64(
        bmax, float(frequencies.max()), SOURCE_COUNT, s1 / np.max(np.abs(ours[..., 0]))
    )
    return result, geometry, sky, flux, floor, s1


def _beam_weighted_s1(geometry, sky, flux) -> float:
    """``max over (t, f) of sum_s I_s A_s^2 / 2``, the summed per-source amplitude.

    Evaluated independently of both codes: astropy altitudes (pressure 0) and
    ``scipy.special.j1``.  The unweighted ``sum I / 2`` would overstate the floor
    by orders of magnitude here, because most sources sit in the 14 m dish's
    sidelobes.
    """
    from astropy import units
    from astropy.coordinates import AltAz, SkyCoord
    from astropy.time import Time
    from scipy.special import j1

    coords = SkyCoord(ra=sky.ra.to(units.rad), dec=sky.dec.to(units.rad), frame="icrs")
    best = 0.0
    for jd1, jd2 in zip(geometry.jd1, geometry.jd2, strict=True):
        frame = AltAz(
            obstime=Time(jd1, jd2, format="jd", scale="utc"),
            location=shared.earth_location(),
            pressure=0.0 * units.hPa,
        )
        zenith_angle = np.pi / 2 - np.asarray(coords.transform_to(frame).alt.rad)
        for freq_index, frequency in enumerate(geometry.frequencies_hz):
            x = np.pi * DIAMETER_M * np.sin(zenith_angle) * frequency / shared.C_LIGHT
            airy = np.where(x == 0.0, 1.0, 2.0 * j1(x) / np.where(x == 0.0, 1.0, x))
            visible = zenith_angle < np.pi / 2
            best = max(best, float(np.sum(0.5 * flux[freq_index] * airy**2 * visible)))
    return best


def map_radiosim_to_pyuvdata_convention(ours_xx: np.ndarray, geometry) -> np.ndarray:
    """``conj(V_RS) * exp(+2 pi i w nu / c)``: RadioSim memory -> matvis/fftvis/pyuvsim."""
    w = geometry.baseline_enu_m[:, 2]
    phase = np.exp(
        2j
        * np.pi
        * w[None, :, None]
        * geometry.frequencies_hz[None, None, :]
        / shared.C_LIGHT
    )
    return np.conj(ours_xx) * phase


def _matvis_cube(geometry, sky, flux) -> np.ndarray:
    from astropy import units
    from astropy.coordinates import SkyCoord
    from astropy.time import Time
    from matvis import cpu
    from pyuvdata.analytic_beam import AiryBeam

    times = Time(geometry.jd1, geometry.jd2, format="jd", scale="utc")
    skycoords = SkyCoord(
        ra=sky.ra.to(units.rad), dec=sky.dec.to(units.rad), frame="icrs"
    )
    cube = np.zeros(
        (times.size, len(geometry.pairs), geometry.frequencies_hz.size),
        dtype=np.complex128,
    )
    for freq_index, frequency in enumerate(geometry.frequencies_hz):
        cube[:, :, freq_index] = cpu.simulate(
            antpos=np.ascontiguousarray(geometry.enu_m),
            freq=float(frequency),
            times=times,
            skycoords=skycoords,
            telescope_loc=shared.earth_location(),
            I_sky=np.ascontiguousarray(flux[freq_index]),
            beam_list=[AiryBeam(diameter=DIAMETER_M)],
            precision=2,
            polarized=False,
            antpairs=geometry.index_pairs,
            coord_method="CoordinateRotationAstropy",
            source_buffer=1.0,
        )
    return cube


def test_matvis_version_is_the_pinned_reference():
    assert matvis.__version__ == REFERENCE_MATVIS_VERSION


def test_stokes_i_airy_point_sources_agree_with_matvis(tmp_path):
    result, geometry, sky, flux, floor, _ = build_airy_case(tmp_path)
    ours = np.asarray(result.visibilities)
    assert np.array_equal(ours[..., 0], ours[..., 3])

    theirs = _matvis_cube(geometry, sky, flux)
    mapped = map_radiosim_to_pyuvdata_convention(ours[..., 0], geometry)
    residual = shared.headline_relative(mapped, theirs)
    control_raw = shared.headline_relative(ours[..., 0], theirs)
    control_no_w = shared.headline_relative(np.conj(ours[..., 0]), theirs)
    shared.emit_metrics(
        "matvis_stokes_i_airy",
        {
            "headline_relative": residual,
            "rho64": floor,
            "ratio_to_rho64": residual / floor,
            "control_unmapped": control_raw,
            "control_conj_without_w": control_no_w,
        },
    )
    assert residual <= FLOOR_MULTIPLE * floor
    assert control_raw > 1e-2
    assert control_no_w > 1e-2
