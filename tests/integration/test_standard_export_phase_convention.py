"""Gating physics contract for the visibility convention of UVFITS and MS exports.

RadioSim evaluates ``V_pq = sum_s J_p B J_q^H exp(-2*pi*i*(u*l + v*m + w*(n-1)))``
in memory, with ``(u, v, w) = (x_q - x_p) / lambda`` in local ENU: a zenith
reference and an ``exp(+i*omega*t)`` time convention.  A standard file must
instead follow pyuvdata's convention, ``V_12 ∝ exp(+2*pi*i*(x_2 - x_1).s / lambda)``
for unprojected data, projected by pyuvdata onto the declared phase centre
``s_0``, so that the stored phased data carry
``exp(+2*pi*i*(x_2 - x_1).(s - s_0) / lambda)``.

Nothing here compares a file with RadioSim's own projection.  Every expectation
is written from first principles in this module:

* the source and phase-centre directions come from Astropy ``ICRS -> AltAz``
  (no refraction) at the file's own time stamps;
* the antenna positions are the literal ENU layout written below;
* the expected polarization products are written out from the source's Stokes
  parameters in pyuvdata's (pyradiosky's) coherency convention, with the
  rotation of ICRS north into the local frame measured from Astropy.

A writer that stores RadioSim's internal cube unconverted fails every test in
this module: it is phase-conjugated, carries a spurious ``exp(-2*pi*i*w)`` on the
non-coplanar baselines below, and flips the sign of Stokes V in the cross hands.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import ICRS, AltAz, EarthLocation, SkyCoord
from astropy.time import Time
from astropy.utils import iers
from pyuvdata import UVData

from radiosim import ResultFormat
from radiosim.api.simulator import Simulator
from tests.support.uvfits_choices import uvfits_choices_for

pytestmark = pytest.mark.integration

SPEED_OF_LIGHT_M_PER_S = 299_792_458.0
LONGITUDE_DEG = 21.4283
LATITUDE_DEG = -30.72152
HEIGHT_M = 1073.0
START_ISO = "2025-01-01T00:00:00"
TIME_STEP_SECONDS = 200.0
DURATION_SECONDS = 600.0
FREQUENCIES_HZ = (120.0e6, 120.1e6)
CHANNEL_WIDTH_HZ = 0.1e6

# Antennas at different heights: every cross baseline has a nonzero ENU Up
# component, which is what exposes a missing exp(+2*pi*i*w) restoration.
ANTENNA_ENU_M = {
    0: (0.0, 0.0, 0.0),
    1: (40.0, 0.0, 3.0),
    2: (0.0, 30.0, 7.0),
}
CROSS_PAIRS = ((0, 1), (0, 2), (1, 2))

# One polarized point source with nonzero Q, U, and V (Jy, flat spectrum).
STOKES_IQUV = (2.0, 0.6, 0.4, -0.2)

# An off-axis direction at the first time sample (ENU altitude/azimuth, degrees).
OFF_AXIS_ALT_AZ_DEG = (62.0, 135.0)

PARALLEL_HANDS = {"linear": ("xx", "yy"), "circular": ("rr", "ll")}
ALL_POLS = {
    "linear": ("xx", "xy", "yx", "yy"),
    "circular": ("rr", "rl", "lr", "ll"),
}

LOCATION = EarthLocation.from_geodetic(
    LONGITUDE_DEG * u.deg,
    LATITUDE_DEG * u.deg,
    HEIGHT_M * u.m,
)
START_TIME = Time(START_ISO, scale="utc")


@pytest.fixture(autouse=True, scope="module")
def _offline_iers():
    previous = iers.conf.auto_download
    iers.conf.auto_download = False
    yield
    iers.conf.auto_download = previous


def _enu_unit_vectors(coordinate: SkyCoord, times: Time) -> np.ndarray:
    """Return ``(n_time, 3)`` geometric (unrefracted) ENU unit vectors."""
    altaz = coordinate.transform_to(AltAz(obstime=times, location=LOCATION))
    altitude = np.atleast_1d(altaz.alt.rad)
    azimuth = np.atleast_1d(altaz.az.rad)
    return np.stack(
        [
            np.cos(altitude) * np.sin(azimuth),
            np.cos(altitude) * np.cos(azimuth),
            np.sin(altitude),
        ],
        axis=-1,
    )


def _icrs_of_altaz(altitude_deg: float, azimuth_deg: float) -> SkyCoord:
    return SkyCoord(
        alt=altitude_deg * u.deg,
        az=azimuth_deg * u.deg,
        frame=AltAz(obstime=START_TIME, location=LOCATION),
    ).transform_to(ICRS())


def _local_position_angle_of_icrs_north(source: SkyCoord, when: Time) -> float:
    """Measure, N through E, where ICRS north at ``source`` points locally."""
    step = 1e-7
    north = SkyCoord(ra=source.ra, dec=source.dec + step * u.rad, frame="icrs")
    here = _enu_unit_vectors(source, when)[0]
    there = _enu_unit_vectors(north, when)[0]
    delta = there - here
    delta -= here * float(np.dot(delta, here))
    return math.atan2(float(delta[0]), float(delta[1]))


def _sexagesimal_ra(degrees: float) -> str:
    hours = (degrees % 360.0) / 15.0
    whole = int(hours)
    minutes = int((hours - whole) * 60.0)
    seconds = ((hours - whole) * 60.0 - minutes) * 60.0
    return f"{whole:02d}:{minutes:02d}:{seconds:012.9f}"


def _sexagesimal_dec(degrees: float) -> str:
    sign = "-" if degrees < 0 else "+"
    value = abs(degrees)
    whole = int(value)
    minutes = int((value - whole) * 60.0)
    seconds = ((value - whole) * 60.0 - minutes) * 60.0
    return f"{sign}{whole:02d}.{minutes:02d}.{seconds:012.9f}"


@dataclass(frozen=True)
class ExportedRun:
    basis: str
    source: SkyCoord
    files: dict[str, UVData]


def _export(work: Path, *, source: SkyCoord, basis: str) -> ExportedRun:
    work.mkdir(parents=True, exist_ok=True)
    layout = work / "layout.txt"
    layout.write_text(
        "Name Number BeamID E N U Diameter\n"
        + "".join(
            f"A{number} {number} 0 {east!r} {north!r} {up!r} 1.0\n"
            for number, (east, north, up) in ANTENNA_ENU_M.items()
        ),
        encoding="utf-8",
    )
    stokes_i, stokes_q, stokes_u, stokes_v = STOKES_IQUV
    sky = work / "sky.skymodel"
    sky.write_text(
        "# (Name, Type, Ra, Dec, I, Q, U, V, ReferenceFrequency='120e6', "
        "SpectralIndex='[]') = format\n"
        f"src, POINT, {_sexagesimal_ra(float(source.ra.deg))}, "
        f"{_sexagesimal_dec(float(source.dec.deg))}, {stokes_i}, {stokes_q}, "
        f"{stokes_u}, {stokes_v}, 120e6, [0.0]\n",
        encoding="utf-8",
    )
    mapping: dict[str, object] = {
        "instrument": {
            "source": {
                "kind": "layout_file",
                "path": str(layout),
                "format": "radiosim",
                "telescope_name": "ConventionArray",
            },
            "location": {
                "longitude_deg": LONGITUDE_DEG,
                "latitude_deg": LATITUDE_DEG,
                "height_m": HEIGHT_M,
            },
        },
        "baseline_selection": {"correlations": "all"},
        "obs_time": {
            "start_time": START_ISO,
            "duration_seconds": DURATION_SECONDS,
            "time_step_seconds": TIME_STEP_SECONDS,
        },
        "obs_frequency": {
            "mode": "explicit",
            "channel_frequencies_hz": list(FREQUENCIES_HZ),
            "channel_widths_hz": [CHANNEL_WIDTH_HZ] * len(FREQUENCIES_HZ),
        },
        "sky_model": {"sources": [{"kind": "bbs", "filename": str(sky)}]},
        "execution": {"backend": "numpy", "simulator": "rime", "offline": True},
    }
    # A rime run whose result the receptor frame can change names it; ``celestial``
    # is the frame these values were pinned under.
    mapping.setdefault("receptors", {})["frame"] = "celestial"
    if basis == "circular":
        mapping["receptors"]["default"] = {"basis": "circular"}
    simulator = Simulator.from_mapping(mapping, base_dir=work)
    simulator.run(progress=False)
    files: dict[str, UVData] = {}
    for name, result_format in (
        ("uvfits", ResultFormat.UVFITS),
        ("ms", ResultFormat.MS),
    ):
        choices = (
            uvfits_choices_for(simulator.result)
            if result_format is ResultFormat.UVFITS
            else {}
        )
        path = simulator.save(work / f"export.{name}", format=result_format, **choices)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            files[name] = UVData.from_file(str(path))
    return ExportedRun(basis=basis, source=source, files=files)


@pytest.fixture(scope="module")
def phase_centre_runs(tmp_path_factory) -> dict[str, ExportedRun]:
    """The source sits exactly on the ICRS zenith of the first time sample."""
    source = _icrs_of_altaz(90.0, 0.0)
    return {
        basis: _export(
            tmp_path_factory.mktemp(f"phase-centre-{basis}"),
            source=source,
            basis=basis,
        )
        for basis in ("linear", "circular")
    }


@pytest.fixture(scope="module")
def off_axis_runs(tmp_path_factory) -> dict[str, ExportedRun]:
    source = _icrs_of_altaz(*OFF_AXIS_ALT_AZ_DEG)
    return {
        basis: _export(
            tmp_path_factory.mktemp(f"off-axis-{basis}"),
            source=source,
            basis=basis,
        )
        for basis in ("linear", "circular")
    }


def _file_times(uvdata: UVData) -> Time:
    return Time(np.unique(uvdata.time_array), format="jd", scale="utc")


def _declared_phase_centre(uvdata: UVData) -> SkyCoord:
    assert len(uvdata.phase_center_catalog) == 1
    catalog = next(iter(uvdata.phase_center_catalog.values()))
    assert catalog["cat_type"] == "sidereal"
    assert catalog["cat_frame"] == "icrs"
    return SkyCoord(
        ra=float(catalog["cat_lon"]) * u.rad,
        dec=float(catalog["cat_lat"]) * u.rad,
        frame="icrs",
    )


def _baseline_enu(first: int, second: int) -> np.ndarray:
    return np.subtract(ANTENNA_ENU_M[second], ANTENNA_ENU_M[first])


def _wavenumbers() -> np.ndarray:
    return 2.0 * np.pi * np.asarray(FREQUENCIES_HZ) / SPEED_OF_LIGHT_M_PER_S


def _expected_products(basis: str, position_angle_rad: float) -> dict[str, complex]:
    """Return the unit-gain products of the source in pyuvdata's convention.

    pyradiosky / pyuvsim / pyuvdata write the coherency in the source's
    (north, east) frame as ``(1/2) [[I+Q, U-iV], [U+iV, I-Q]]``.  The exported
    linear feeds are ``X = east``, ``Y = north`` (pyuvdata ``feed_angle``
    ``(pi/2, 0)``), so ``XX = (I-Q)/2``, ``XY = (U+iV)/2``, ``YX = (U-iV)/2``,
    ``YY = (I+Q)/2``.  The circular receptors ``R = (N - iE)/sqrt(2)`` and
    ``L = (N + iE)/sqrt(2)`` then give ``RR = (I+V)/2`` (IAU: positive V is
    right-handed), ``LL = (I-V)/2``, ``RL = (Q-iU)/2``, ``LR = (Q+iU)/2``.
    ``Q`` and ``U`` are first rotated from ICRS north into the local frame:
    ``Q' + iU' = (Q + iU) exp(2i * PA)``, with ``PA`` the local position angle
    of ICRS north.
    """
    stokes_i, stokes_q, stokes_u, stokes_v = STOKES_IQUV
    rotated = (stokes_q + 1j * stokes_u) * np.exp(2j * position_angle_rad)
    q_local, u_local = float(rotated.real), float(rotated.imag)
    if basis == "linear":
        return {
            "xx": (stokes_i - q_local) / 2.0,
            "xy": (u_local + 1j * stokes_v) / 2.0,
            "yx": (u_local - 1j * stokes_v) / 2.0,
            "yy": (stokes_i + q_local) / 2.0,
        }
    return {
        "rr": (stokes_i + stokes_v) / 2.0,
        "rl": (q_local - 1j * u_local) / 2.0,
        "lr": (q_local + 1j * u_local) / 2.0,
        "ll": (stokes_i - stokes_v) / 2.0,
    }


def _gain(uvdata: UVData, basis: str, antenna: int) -> np.ndarray:
    """Real per-(time, channel) power gain from the parallel-hand autos."""
    first, second = PARALLEL_HANDS[basis]
    total = uvdata.get_data(antenna, antenna, first) + uvdata.get_data(
        antenna, antenna, second
    )
    np.testing.assert_allclose(np.imag(total), 0.0, atol=1e-6)
    gain = np.real(total) / STOKES_IQUV[0]
    assert np.all(gain > 0.1)
    return gain


# ---------------------------------------------------------------------------
# 1. A source at the declared phase centre has zero fringe phase
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("basis", ["linear", "circular"])
@pytest.mark.parametrize("file_format", ["uvfits", "ms"])
def test_a_source_at_the_declared_phase_centre_has_zero_phase(
    phase_centre_runs: dict[str, ExportedRun],
    basis: str,
    file_format: str,
) -> None:
    run = phase_centre_runs[basis]
    uvdata = run.files[file_format]
    centre = _declared_phase_centre(uvdata)
    assert centre.separation(run.source).rad < 1e-9
    for first, second in CROSS_PAIRS:
        for pol in PARALLEL_HANDS[basis]:
            phase = np.angle(uvdata.get_data(first, second, pol))
            np.testing.assert_allclose(phase[0], 0.0, rtol=0.0, atol=2e-6)
            # The source is sidereal and so is the phase centre: it stays on
            # the phase centre at every later time sample as well.
            np.testing.assert_allclose(phase, 0.0, rtol=0.0, atol=2e-6)
        for pol in ALL_POLS[basis]:
            # Each cross equals the (fringe-free) autocorrelation product.
            np.testing.assert_allclose(
                uvdata.get_data(first, second, pol),
                uvdata.get_data(first, first, pol),
                rtol=0.0,
                atol=2e-6,
            )


@pytest.mark.parametrize("basis", ["linear", "circular"])
@pytest.mark.parametrize("file_format", ["uvfits", "ms"])
def test_unprojected_file_data_carry_the_full_astropy_fringe(
    phase_centre_runs: dict[str, ExportedRun],
    basis: str,
    file_format: str,
) -> None:
    """Undoing pyuvdata's phasing leaves exp(+2*pi*i*b.s/lambda), with full w*n."""
    run = phase_centre_runs[basis]
    unprojected = run.files[file_format].copy()
    unprojected.unproject_phase()
    times = _file_times(unprojected)
    directions = _enu_unit_vectors(run.source, times)
    # The source is not at zenith at the later samples, so this fringe is
    # nontrivial there (several radians on these baselines).
    assert np.min(directions[:, 2]) < 0.9999
    for first, second in CROSS_PAIRS:
        path = directions @ _baseline_enu(first, second)
        fringe = np.exp(1j * path[:, None] * _wavenumbers()[None, :])
        for pol in ALL_POLS[basis]:
            np.testing.assert_allclose(
                unprojected.get_data(first, second, pol),
                unprojected.get_data(first, first, pol) * fringe,
                rtol=0.0,
                atol=2e-6,
            )


# ---------------------------------------------------------------------------
# 2. Non-coplanar array, off-axis source: first-principles projected phase
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("basis", ["linear", "circular"])
@pytest.mark.parametrize("file_format", ["uvfits", "ms"])
def test_off_axis_non_coplanar_file_data_match_the_projected_fringe(
    off_axis_runs: dict[str, ExportedRun],
    basis: str,
    file_format: str,
) -> None:
    run = off_axis_runs[basis]
    uvdata = run.files[file_format]
    times = _file_times(uvdata)
    source = _enu_unit_vectors(run.source, times)
    centre = _enu_unit_vectors(_declared_phase_centre(uvdata), times)
    for first, second in CROSS_PAIRS:
        baseline = _baseline_enu(first, second)
        assert baseline[2] != 0.0
        path = (source - centre) @ baseline
        fringe = np.exp(1j * path[:, None] * _wavenumbers()[None, :])
        for pol in ALL_POLS[basis]:
            np.testing.assert_allclose(
                uvdata.get_data(first, second, pol),
                uvdata.get_data(first, first, pol) * fringe,
                rtol=0.0,
                atol=2e-6,
            )


@pytest.mark.parametrize("basis", ["linear", "circular"])
@pytest.mark.parametrize("file_format", ["uvfits", "ms"])
def test_rephasing_the_file_to_the_true_source_removes_every_fringe(
    off_axis_runs: dict[str, ExportedRun],
    basis: str,
    file_format: str,
) -> None:
    run = off_axis_runs[basis]
    rephased = run.files[file_format].copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rephased.phase(
            lon=float(run.source.ra.rad),
            lat=float(run.source.dec.rad),
            cat_name="true_source",
            cat_type="sidereal",
            phase_frame="icrs",
        )
    for first, second in CROSS_PAIRS:
        for pol in PARALLEL_HANDS[basis]:
            np.testing.assert_allclose(
                np.angle(rephased.get_data(first, second, pol)),
                0.0,
                rtol=0.0,
                atol=2e-6,
            )
        for pol in ALL_POLS[basis]:
            np.testing.assert_allclose(
                rephased.get_data(first, second, pol),
                rephased.get_data(first, first, pol),
                rtol=0.0,
                atol=2e-6,
            )


# ---------------------------------------------------------------------------
# 3. Polarized products follow pyuvdata's convention per correlation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("basis", ["linear", "circular"])
@pytest.mark.parametrize("file_format", ["uvfits", "ms"])
def test_polarized_products_at_the_first_sample_match_the_stokes_expectation(
    phase_centre_runs: dict[str, ExportedRun],
    basis: str,
    file_format: str,
) -> None:
    """At the first sample the source is at zenith, where the feeds see (E, N)."""
    run = phase_centre_runs[basis]
    uvdata = run.files[file_format]
    position_angle = _local_position_angle_of_icrs_north(run.source, START_TIME)
    expected = _expected_products(basis, position_angle)
    for first, second in ((0, 0), (1, 1), (2, 2), *CROSS_PAIRS):
        gain = _gain(uvdata, basis, first)[0]
        for pol, value in expected.items():
            np.testing.assert_allclose(
                uvdata.get_data(first, second, pol)[0],
                gain * value,
                rtol=0.0,
                atol=5e-6,
                err_msg=f"{file_format} {basis} {(first, second)} {pol}",
            )


@pytest.mark.parametrize("basis", ["linear", "circular"])
@pytest.mark.parametrize("file_format", ["uvfits", "ms"])
def test_rotation_invariant_stokes_survive_at_every_sample_and_direction(
    phase_centre_runs: dict[str, ExportedRun],
    off_axis_runs: dict[str, ExportedRun],
    basis: str,
    file_format: str,
) -> None:
    """I, the sign of V, and |Q + iU| per sample, from the rephased crosses."""
    stokes_i, stokes_q, stokes_u, stokes_v = STOKES_IQUV
    polarized = math.hypot(stokes_q, stokes_u)
    for run in (phase_centre_runs[basis], off_axis_runs[basis]):
        rephased = run.files[file_format].copy()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rephased.phase(
                lon=float(run.source.ra.rad),
                lat=float(run.source.dec.rad),
                cat_name="true_source",
                cat_type="sidereal",
                phase_frame="icrs",
            )
        for first, second in CROSS_PAIRS:
            gain = _gain(rephased, basis, first)
            products = {
                pol: rephased.get_data(first, second, pol) / gain
                for pol in ALL_POLS[basis]
            }
            if basis == "linear":
                total = products["xx"] + products["yy"]
                # pyuvdata: XY - YX = i V (X = east, Y = north).
                circular = np.imag(products["xy"] - products["yx"])
                linear = np.abs(
                    (products["yy"] - products["xx"])
                    + 1j * (products["xy"] + products["yx"])
                )
            else:
                total = products["rr"] + products["ll"]
                circular = np.real(products["rr"] - products["ll"])
                linear = 2.0 * np.abs(products["rl"])
                np.testing.assert_allclose(
                    products["lr"], np.conj(products["rl"]), rtol=0.0, atol=5e-6
                )
            np.testing.assert_allclose(total, stokes_i, rtol=0.0, atol=5e-6)
            np.testing.assert_allclose(circular, stokes_v, rtol=0.0, atol=5e-6)
            np.testing.assert_allclose(linear, polarized, rtol=0.0, atol=5e-6)
