"""Cross-simulator comparison of the Stokes-I point-source RIME against OSKAR.

OSKAR is on neither conda-forge nor PyPI.  Build it once, then run the
comparison, both in the optional ``crossval-oskar`` environment::

    pixi run -e crossval-oskar crossval-oskar-build   # tests/crossvalidation/build_oskar.sh
    pixi run -e crossval-oskar crossval-oskar

The module skips at import when the build is absent (it looks under
``$OSKAR_ROOT``, default ``<repo>/.pixi/crossval-build/oskar``).  Marked
``crossval`` and ``slow``.

The case (audit case W2-01, Part A)
===================================

Four stations whose baselines run from about 15 m to 1.4 km, non-coplanar,
20 unpolarized flat-spectrum sources above 30 degrees altitude, three channels
(OSKAR needs ``start + k * inc``), three samples 120 s apart.  RadioSim uses a
BeamFITS whose response is identically 1; OSKAR uses ``Isotropic beam``
stations (``E = I2``), ``pol_mode Full``, double precision, CPU, drift scan
(AZEL zenith phase centre), no beam normalisation, no horizon clip, no
smearing, and ``allow_station_beam_duplication`` so every station shares one
Jones ``R`` (irrelevant for Stokes I).

OSKAR's astrometry is bypassed, not compared
============================================

OSKAR treats catalogue RA/Dec as apparent with ``LST = GAST_fast(UTC) + lon``
(``oskar_interferometer_run_block.c``).  For every sample OSKAR is run twice:
first with a dummy source to read its own dump time from the ``.vis`` header,
then with each source at ``RA = GAST(t_dump) + lon - H`` and ``Dec = dec``,
where ``(H, dec)`` invert, in OSKAR's own ENU formula, the astropy direction
RadioSim uses for that sample, and ``GAST`` is liboskar's compiled
``oskar_convert_mjd_to_gast_fast``, called through ``ctypes``.  OSKAR's
direction cosines then equal RadioSim's, whatever OSKAR's time model is, so
this compares the fringe, the ``w (n - 1)`` term and the brightness
normalisation -- not the astrometry.

The convention mapping, stated before any number is looked at
=============================================================

OSKAR's station phase is ``K_a = exp(+i k x_a.(l, m, n - 1))`` and
``V(a1 < a2) = K_a1 B K_a2*`` (``define_evaluate_jones_K.h``, the default
``casa_phase_convention``), i.e. ``exp(-2 pi i (x_a2 - x_a1).(l, m, n-1) nu/c)``
-- RadioSim's phase exactly, with no conjugate.  OSKAR's ``B`` has no 1/2
(``define_correlate_utils.h``).  So, for Stokes I::

    V_OSKAR = 2 * V_RS        (each correlation; XX = YY = I/2 in RadioSim)

Tolerance
=========

Ten times ``rho64``.  The audit measured 4.0e-13 against ``rho64 = 1.1e-12``
on its four-station array.  Controls: no factor 2, and the conjugate, must
fail at order one.
"""

from __future__ import annotations

import ctypes
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytestmark = [pytest.mark.crossval, pytest.mark.slow]

_REPO = Path(__file__).resolve().parents[2]
OSKAR_ROOT = Path(
    os.environ.get("OSKAR_ROOT", _REPO / ".pixi" / "crossval-build" / "oskar")
)
OSKAR_BIN = OSKAR_ROOT / "prefix" / "bin" / "oskar_sim_interferometer"
_SKIP = (
    f"OSKAR is not built under {OSKAR_ROOT}; run `pixi run -e crossval-oskar "
    "crossval-oskar-build`, then `pixi run -e crossval-oskar crossval-oskar`"
)
if not OSKAR_BIN.exists() or not (OSKAR_ROOT / "python" / "oskar").is_dir():
    pytest.skip(_SKIP, allow_module_level=True)


def _build_environment() -> Path | None:
    info = OSKAR_ROOT / "BUILD-INFO.txt"
    if not info.exists():
        return None
    for line in info.read_text().splitlines():
        if line.startswith("environment prefix: "):
            return Path(line.removeprefix("environment prefix: ")).resolve()
    return None


# The Python bindings are compiled for the interpreter of the environment that
# built them; in any other environment the module skips rather than load them.
if _build_environment() != Path(sys.prefix).resolve():
    pytest.skip(
        f"OSKAR under {OSKAR_ROOT} was built for {_build_environment()}, not this "
        "environment; run `pixi run -e crossval-oskar crossval-oskar`",
        allow_module_level=True,
    )
sys.path.insert(0, str(OSKAR_ROOT / "python"))
oskar = pytest.importorskip("oskar", reason=_SKIP)

import crossval_shared as shared  # noqa: E402

PINNED_COMMIT_PREFIX = "a31fa3e"

DIAMETER_M = 14.0
ANTENNA_ENU_M = (
    (0.0, 0.0, 0.0),
    (12.3, 8.1, 0.4),
    (-310.5, 420.2, 3.1),
    (1100.0, -830.0, 9.5),
)
FREQUENCIES_HZ = (1.00e8, 1.20e8, 1.40e8)
CHANNEL_WIDTH_HZ = 1.0e5
START_TIME_ISO = "2025-01-01T00:00:00"
TIME_SAMPLES = 3
CADENCE_S = 120.0
SOURCE_COUNT = 20
SKY_SEED = 20261119
MIN_ALTITUDE_DEG = 30.0
FLOOR_MULTIPLE = 10.0
OSKAR_RUN_LENGTH_S = 1.0


@pytest.fixture(autouse=True)
def _pinned_earth_orientation():
    """Every reference-side astropy transform uses RadioSim's pinned IERS table."""
    with shared.pinned_earth_orientation():
        yield


def _liboskar():
    suffix = ".dylib" if sys.platform == "darwin" else ".so"
    library = ctypes.CDLL(str(OSKAR_ROOT / "prefix" / "lib" / f"liboskar{suffix}"))
    library.oskar_convert_mjd_to_gast_fast.restype = ctypes.c_double
    library.oskar_convert_mjd_to_gast_fast.argtypes = [ctypes.c_double]
    return library


def _hour_angle_and_dec(lmn: np.ndarray, latitude_rad: float):
    """Invert OSKAR's ENU formula ``l = -cos d sin H``, ``m = cos lat sin d - ...``."""
    east, north, up = lmn[:, 0], lmn[:, 1], lmn[:, 2]
    x = up * math.cos(latitude_rad) - north * math.sin(latitude_rad)
    hour_angle = np.arctan2(-east, x)
    dec = np.arctan2(
        north * math.cos(latitude_rad) + up * math.sin(latitude_rad), np.hypot(east, x)
    )
    return hour_angle, dec


def _write_telescope(directory: Path, enu: np.ndarray) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "position.txt").write_text(
        f"{shared.LONGITUDE_DEG!r} {shared.LATITUDE_DEG!r} {shared.HEIGHT_M!r}\n"
    )
    (directory / "layout.txt").write_text(
        "".join(f"{x!r} {y!r} {z!r}\n" for x, y, z in enu.tolist())
    )
    for index in range(len(enu)):
        station = directory / f"station{index:03d}"
        station.mkdir(exist_ok=True)
        (station / "layout.txt").write_text("0.0 0.0\n")


def _run_oskar(work: Path, sky_file: Path, start_utc: str, frequencies: np.ndarray):
    vis_file = work / "out.vis"
    increment = float(frequencies[1] - frequencies[0])
    settings = {
        "simulator/double_precision": "true",
        "simulator/use_gpus": "false",
        "sky/oskar_sky_model/file": str(sky_file),
        "sky/advanced/apply_horizon_clip": "false",
        "observation/mode": "Drift scan",
        "observation/start_frequency_hz": repr(float(frequencies[0])),
        "observation/num_channels": str(frequencies.size),
        "observation/frequency_inc_hz": repr(increment),
        "observation/start_time_utc": start_utc,
        "observation/length": repr(OSKAR_RUN_LENGTH_S),
        "observation/num_time_steps": "1",
        "telescope/input_directory": str(work / "telescope.tm"),
        "telescope/normalise_beams_at_phase_centre": "false",
        "telescope/pol_mode": "Full",
        "telescope/station_type": "Isotropic beam",
        "telescope/allow_station_beam_duplication": "true",
        "interferometer/channel_bandwidth_hz": "0",
        "interferometer/time_average_sec": "0",
        "interferometer/oskar_vis_filename": str(vis_file),
        "interferometer/ms_filename": "",
    }
    ini = work / "settings.ini"
    ini.write_text("")
    tree = oskar.SettingsTree("oskar_sim_interferometer", str(ini))
    tree.from_dict(settings)
    if vis_file.exists():
        vis_file.unlink()
    process = subprocess.run(
        [str(OSKAR_BIN), "-q", str(ini)], cwd=work, capture_output=True, text=True
    )
    assert process.returncode == 0, process.stdout + process.stderr
    header, handle = oskar.VisHeader.read(str(vis_file))
    block = oskar.VisBlock.create_from_header(header)
    block.read(header, handle, 0)
    # ``cross_correlations()`` is a view into the block's own buffer, which is
    # freed with the block: copy while it is alive.
    return header, np.array(block.cross_correlations(), dtype=np.complex128, copy=True)


def _oskar_cube(work_root: Path, geometry, lmn: np.ndarray, flux: np.ndarray):
    """OSKAR's cube ``(time, baseline, freq, pol)`` in RadioSim's baseline order."""
    from astropy.time import Time, TimeDelta

    library = _liboskar()
    latitude = shared.LATITUDE_DEG * math.pi / 180.0  # oskar_telescope_load_position.c
    longitude = shared.LONGITUDE_DEG * math.pi / 180.0
    enu = geometry.enu_m
    index_pairs = [(a, b) for a in range(len(enu)) for b in range(a + 1, len(enu))]
    order = [index_pairs.index(tuple(pair)) for pair in geometry.index_pairs.tolist()]
    cube = np.zeros(
        (geometry.jd1.size, len(order), geometry.frequencies_hz.size, 4), complex
    )
    for time_index, (jd1, jd2) in enumerate(
        zip(geometry.jd1, geometry.jd2, strict=True)
    ):
        work = work_root / f"t{time_index}"
        _write_telescope(work / "telescope.tm", enu)
        start = Time(jd1, jd2, format="jd", scale="utc") - TimeDelta(
            OSKAR_RUN_LENGTH_S / 2.0, format="sec"
        )
        start.precision = 3
        dummy = work / "dummy.osm"
        dummy.write_text(
            f"{shared.LONGITUDE_DEG!r} {shared.LATITUDE_DEG!r} 1.0 0 0 0 0 0 0 0 0 0\n"
        )
        header, _ = _run_oskar(work, dummy, start.iso, geometry.frequencies_hz)
        t_dump = (
            header.get_time_start_mjd_utc() + header.get_time_inc_sec() / 86400.0 * 0.5
        )
        lst = library.oskar_convert_mjd_to_gast_fast(t_dump) + longitude
        hour_angle, dec = _hour_angle_and_dec(lmn[time_index], latitude)
        ra = lst - hour_angle
        sky_file = work / "sky.osm"
        sky_file.write_text(
            "".join(
                f"{math.degrees(a)!r} {math.degrees(d)!r} {i!r} 0 0 0 0 0 0 0 0 0\n"
                for a, d, i in zip(
                    ra.tolist(), dec.tolist(), flux.tolist(), strict=True
                )
            )
        )
        header, correlations = _run_oskar(
            work, sky_file, start.iso, geometry.frequencies_hz
        )
        assert (
            header.get_time_start_mjd_utc()
            == t_dump - header.get_time_inc_sec() / 86400.0 * 0.5
        )
        # OSKAR (time, channel, baseline, pol) -> (baseline, freq, pol)
        cube[time_index] = np.transpose(correlations[0], (1, 0, 2))[order]
    return cube


def _directions(geometry, ra, dec) -> np.ndarray:
    from astropy import units
    from astropy.coordinates import AltAz, SkyCoord
    from astropy.time import Time

    coords = SkyCoord(ra=ra * units.rad, dec=dec * units.rad, frame="icrs")
    out = np.zeros((geometry.jd1.size, ra.size, 3))
    for index, (jd1, jd2) in enumerate(zip(geometry.jd1, geometry.jd2, strict=True)):
        frame = AltAz(
            obstime=Time(jd1, jd2, format="jd", scale="utc"),
            location=shared.earth_location(),
            pressure=0.0 * units.hPa,
        )
        horizontal = coords.transform_to(frame)
        alt, az = np.asarray(horizontal.alt.rad), np.asarray(horizontal.az.rad)
        out[index] = np.stack(
            [np.cos(alt) * np.sin(az), np.cos(alt) * np.cos(az), np.sin(alt)], axis=-1
        )
    return out


def test_oskar_build_is_the_pinned_commit():
    info = (OSKAR_ROOT / "BUILD-INFO.txt").read_text()
    assert f"OSKAR commit: {PINNED_COMMIT_PREFIX}" in info


def test_stokes_i_point_sources_agree_with_oskar(tmp_path):
    frequencies = np.array(FREQUENCIES_HZ)
    ra, dec = shared.sources_above_horizon(
        START_TIME_ISO, SOURCE_COUNT, SKY_SEED, MIN_ALTITUDE_DEG
    )
    flux = np.random.default_rng(SKY_SEED + 1).uniform(0.5, 5.0, SOURCE_COUNT)
    stokes = np.zeros((4, frequencies.size, SOURCE_COUNT))
    stokes[0] = flux[None, :]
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
    result = shared.run_radiosim(mapping)
    geometry = shared.resolved_geometry(result)
    ours = np.asarray(result.visibilities)
    lmn = _directions(geometry, ra, dec)
    theirs = _oskar_cube(tmp_path / "oskar", geometry, lmn, flux)

    mapped = 0.5 * theirs
    residual = shared.headline_relative(ours, mapped)
    control_no_factor = shared.headline_relative(ours, theirs)
    control_conjugate = shared.headline_relative(np.conj(ours), mapped)
    bmax = float(np.linalg.norm(geometry.baseline_enu_m, axis=1).max())
    floor = shared.rho64(
        bmax,
        float(frequencies.max()),
        SOURCE_COUNT,
        float(0.5 * flux.sum()) / float(np.max(np.abs(ours[..., 0]))),
    )
    shared.emit_metrics(
        "oskar_stokes_i_isotropic",
        {
            "headline_relative": residual,
            "rho64": floor,
            "ratio_to_rho64": residual / floor,
            "control_no_factor_2": control_no_factor,
            "control_conjugate": control_conjugate,
        },
    )
    assert residual <= FLOOR_MULTIPLE * floor
    # Exactly 0.5 when the factor 2 is left out: |V - 2V| / |2V|.
    assert control_no_factor > 0.4
    assert control_conjugate > 1e-2
