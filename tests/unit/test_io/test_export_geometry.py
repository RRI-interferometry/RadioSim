"""The geometry and the times of a UVFITS or Measurement Set export.

The oracles do not use the exporter or its helpers:

* ``u, v, w`` come from Astropy's ``frame -> AltAz`` directions at the exact
  two-part sample times; the frame's north is a fourth-order difference along
  the great circle through the frame's pole, not the analytic derivative;
* antenna offsets are rotated with 40-digit ``mpmath``;
* times are compared as exact fractions with the values decoded from the
  file's own bytes and columns.
"""

from __future__ import annotations

import math
import warnings
from fractions import Fraction
from pathlib import Path
from typing import Any

import erfa
import mpmath as mp
import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import AltAz, EarthLocation, SkyCoord
from astropy.io import fits
from pyuvdata import UVData

from radiosim import Simulator
from radiosim.core.iers import pinned_earth_orientation
from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky import create_from_arrays
from radiosim.core.sky.operations import parallel
from radiosim.io.measurement_set import read_measurement_set, write_measurement_set
from radiosim.io.standard_visibility import project_simulation_result
from radiosim.io.uvfits import read_uvfits, write_uvfits
from tests.fixtures.configs import valid_config_mapping

SPEED_OF_LIGHT_M_PER_S = 299_792_458.0
CHOICES = {"export_pol_convention": "sum", "export_feed_label_order": "x_east"}
LAYOUT = (
    "Name Number BeamID E N U Diameter\n"
    "A1 1 0 0 0 0 14\n"
    "A2 2 0 900 37 3 14\n"
    "A3 3 0 -200 1400 40 14\n"
)
TRACKED = {"kind": "tracked", "ra_deg": 217.3, "name": "F"}
CASES = {
    "drift-hera": (-30.72152, None),
    "drift-near-pole": (89.0, None),
    "icrs-dec-69": (69.2, {**TRACKED, "frame": "icrs", "dec_deg": 69.2}),
    "fk5-dec-89": (
        69.2,
        {**TRACKED, "frame": "fk5", "equinox": "J2000.0", "dec_deg": 89.0},
    ),
}


def _run(root: Path, monkeypatch, case: str):
    latitude, centre = CASES[case]
    rng = np.random.default_rng(3)
    sky = create_from_arrays(
        rng.uniform(0.0, 2.0 * np.pi, 200),
        np.arcsin(rng.uniform(-1.0, 1.0, 200)),
        rng.uniform(1.0, 3.0, 200),
        spectral_index=np.zeros(200),
        reference_frequency=1e8,
        precision=PrecisionConfig.double(),
    )
    monkeypatch.setattr(parallel, "_run_one_loader", lambda *args: sky)
    root.mkdir(parents=True)
    mapping = valid_config_mapping(
        root,
        execution={
            "backend": "numpy",
            "sky_loading": {"executor": "thread", "max_workers": 1},
        },
        obs_time={
            # Neither the start nor the step is a float64 Julian date; the
            # samples cross a UTC midnight, and 10477.0625 s is exact in the
            # float32 INTTIM column.
            "start_time": "2025-03-04T21:06:07.123456",
            "duration_seconds": 41908.25,
            "time_step_seconds": 10477.0625,
            "exposure_rule": "full_cadence",
        },
    )
    mapping["instrument"]["location"]["latitude_deg"] = latitude
    mapping.setdefault("receptors", {})["frame"] = "celestial"
    if centre is not None:
        mapping["visibility"]["phase_center"] = dict(centre)
    Path(mapping["instrument"]["source"]["path"]).write_text(LAYOUT)
    return Simulator.from_mapping(mapping, base_dir=root).run(progress=False)


def _site(result: Any) -> EarthLocation:
    return EarthLocation.from_geocentric(
        *result.instrument.location.itrs_xyz_m, unit="m"
    )


def _expected_uvw(result: Any, frame: str, lon: float, lat: float) -> np.ndarray:
    """``(n_time, n_baseline, 3)`` from Astropy directions and a difference."""
    times, site = result.time_grid.as_astropy(), _site(result)
    position = np.array(
        [math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat)]
    )
    northward = np.array(
        [-math.sin(lat) * math.cos(lon), -math.sin(lat) * math.sin(lon), math.cos(lat)]
    )

    def direction(step: float) -> np.ndarray:
        q = position * math.cos(step) + northward * math.sin(step)
        altaz = SkyCoord(
            math.atan2(q[1], q[0]) * u.rad,
            math.atan2(q[2], math.hypot(q[0], q[1])) * u.rad,
            frame=frame,
        ).transform_to(AltAz(obstime=times, location=site))
        alt, az = altaz.alt.rad, altaz.az.rad
        return np.stack(
            [np.cos(alt) * np.sin(az), np.cos(alt) * np.cos(az), np.sin(alt)], axis=-1
        )

    with pinned_earth_orientation():
        w = direction(0.0)
        h = 1e-3
        north = 8.0 * (direction(h) - direction(-h))
        north -= direction(2.0 * h) - direction(-2.0 * h)
    north -= w * np.einsum("ti,ti->t", north, w)[:, None]
    north /= np.linalg.norm(north, axis=1)[:, None]
    axes = np.stack([np.cross(north, w), north, w], axis=1)
    vectors = np.array([b.vector_enu_m for b in result.selection.baselines])
    return np.einsum("bj,tkj->tbk", vectors, axes)


def _longest(result: Any) -> float:
    vectors = np.array([b.vector_enu_m for b in result.selection.baselines])
    return float(np.max(np.linalg.norm(vectors, axis=1)))


@pytest.mark.parametrize("case", list(CASES))
def test_files_hold_the_exact_phased_geometry(tmp_path, monkeypatch, case) -> None:
    result = _run(tmp_path / "run", monkeypatch, case)
    uvfits = read_uvfits(
        write_uvfits(
            result, tmp_path / "a.uvfits", uvfits_precision="float64", **CHOICES
        )
    )
    measurement_set = read_measurement_set(
        write_measurement_set(result, tmp_path / "a.ms", **CHOICES)
    )
    centre = uvfits.phase_center
    expected = _expected_uvw(
        result, centre.frame, centre.longitude_rad, centre.latitude_rad
    )
    # Measured: at most 6.4e-13 of the longest baseline.  The 1 degree chord
    # pyuvdata uses is off by 1.2e-5 (HERA), 8.4e-5 (dec 69) and 4e-2 (dec 89),
    # and a one-part Julian date moves w by 1e-6 m.
    for view in (uvfits, measurement_set):
        np.testing.assert_allclose(
            view.uvw_m, expected, rtol=0.0, atol=5e-12 * _longest(result)
        )

    # The stored data are phased with that same w, not with a rounded time.
    vectors = np.array([b.vector_enu_m for b in result.selection.baselines])
    reference = expected[..., 2] if CASES[case][1] else vectors[:, 2]
    turns = (reference - expected[..., 2])[:, :, None] * np.asarray(
        result.frequencies_hz
    )
    phased = (
        np.conj(result.visibilities)
        * np.exp(2j * np.pi * turns / SPEED_OF_LIGHT_M_PER_S)[..., None]
    )
    scale = float(np.max(np.abs(phased)))
    assert scale > 0.1
    assert np.max(np.abs(uvfits.visibilities - phased)) <= 1e-12 * scale
    assert np.max(np.abs(measurement_set.visibilities - phased)) <= 2e-7 * scale
    if CASES[case][1]:
        # The file's centre is the solver's own: nothing is left to phase.
        np.testing.assert_array_equal(uvfits.visibilities, np.conj(result.visibilities))


@pytest.mark.parametrize("case", list(CASES))
def test_the_projected_view_carries_the_exact_sidereal_time(
    tmp_path, monkeypatch, case
) -> None:
    """LST and apparent place at the two-part times, against erfa."""
    result = _run(tmp_path / "run", monkeypatch, case)
    view = project_simulation_result(result, format="ms", **CHOICES).uvdata
    times, site = result.time_grid.as_astropy(), _site(result)
    n_baseline = len(result.selection.baselines)
    with pinned_earth_orientation():
        ut1, tt = times.ut1, times.tt
        lst = (
            erfa.gst06a(ut1.jd1, ut1.jd2, tt.jd1, tt.jd2)
            + erfa.sp00(tt.jd1, tt.jd2)
            + site.lon.rad
        )
        nearest = view.copy()
        nearest._set_app_coords_helper()

    def turn(value: np.ndarray) -> np.ndarray:
        return np.abs(np.angle(np.exp(1j * value)))

    assert np.max(turn(view.lst_array - np.repeat(lst, n_baseline))) <= 1e-12
    # pyuvdata's erfa apparent place, and its position angle up to the chord.
    assert np.max(turn(view.phase_center_app_ra - nearest.phase_center_app_ra)) <= 5e-11
    assert np.max(np.abs(view.phase_center_app_dec - nearest.phase_center_app_dec)) <= (
        1e-12
    )
    chord = {"drift-hera": 5e-5, "icrs-dec-69": 5e-4}.get(case, 0.1)
    assert (
        np.max(turn(view.phase_center_frame_pa - nearest.phase_center_frame_pa))
        <= chord
    )


def _uvfits_days(path: Path, n_time: int) -> list[Fraction]:
    """Decode the DATE parameters of every time's first group, exactly."""
    with fits.open(path, memmap=False) as handle:
        header, start = handle[0].header, handle.fileinfo(0)["datLoc"]
        kind = {-32: ">f4", -64: ">f8"}[header["BITPIX"]]
        size = header["PCOUNT"] + int(
            np.prod([header[f"NAXIS{i}"] for i in range(2, header["NAXIS"] + 1)])
        )
        rows = header["GCOUNT"]
    groups = np.frombuffer(
        path.read_bytes(), dtype=kind, count=rows * size, offset=start
    ).reshape(rows, size)
    dates = [
        i
        for i in range(header["PCOUNT"])
        if header[f"PTYPE{i + 1}"].strip().startswith("DATE")
    ]
    assert len(dates) == (2 if kind == ">f4" else 1)
    return [
        sum(
            (
                Fraction(float(groups[row, i]))
                + Fraction(float(header[f"PZERO{i + 1}"]))
                for i in dates
            ),
            Fraction(0),
        )
        for row in range(0, rows, rows // n_time)
    ]


def _exact_days(result: Any) -> list[Fraction]:
    grid = result.time_grid
    return [
        Fraction(first) + Fraction(second)
        for first, second in zip(
            grid.utc_jd1.tolist(), grid.utc_jd2.tolist(), strict=True
        )
    ]


def _worst_seconds(left: list[Fraction], right: list[Fraction]) -> float:
    return max(abs(float((a - b) * 86400)) for a, b in zip(left, right, strict=True))


def _view_days(view: Any) -> list[Fraction]:
    return [
        Fraction(first) + Fraction(second)
        for first, second in zip(
            view.utc_jd1.tolist(), view.utc_jd2.tolist(), strict=True
        )
    ]


@pytest.mark.parametrize(
    ("precision", "limit_s"), [("float32", 1e-9), ("float64", 3e-11)]
)
def test_uvfits_stores_and_returns_two_part_times(
    tmp_path, monkeypatch, precision, limit_s
) -> None:
    result = _run(tmp_path / "run", monkeypatch, "drift-hera")
    path = write_uvfits(
        result, tmp_path / "a.uvfits", uvfits_precision=precision, **CHOICES
    )
    exact = _exact_days(result)
    # One float64 Julian date per row, pyuvdata's own, is off by over 1e-6 s.
    rounded = [Fraction(float(day)) for day in exact]
    assert _worst_seconds(rounded, exact) > 1e-6
    assert _worst_seconds(_uvfits_days(path, len(exact)), exact) <= limit_s
    view = read_uvfits(path)
    assert _worst_seconds(_view_days(view), exact) <= limit_s
    assert np.all(view.utc_jd1 == np.rint(view.utc_jd1))
    # pyuvdata reads the same file and sees the nearest one-part dates.
    loaded = UVData.from_file(str(path), file_type="uvfits")
    np.testing.assert_allclose(
        np.unique(loaded.time_array), [float(day) for day in exact], rtol=0, atol=5e-10
    )


def test_a_measurement_set_stores_the_nearest_second_count(
    tmp_path, monkeypatch
) -> None:
    tables = pytest.importorskip("casacore.tables")
    result = _run(tmp_path / "run", monkeypatch, "drift-hera")
    path = write_measurement_set(result, tmp_path / "a.ms", **CHOICES)
    exact = _exact_days(result)
    seconds = [float((day - Fraction(4_800_001, 2)) * 86400) for day in exact]
    for table_name, columns in (
        ("", ("TIME", "TIME_CENTROID")),
        ("POINTING", ("TIME", "TIME_ORIGIN")),
    ):
        table = tables.table(str(path / table_name), ack=False)
        try:
            for column in columns:
                assert np.unique(table.getcol(column)).tolist() == seconds
        finally:
            table.close()
    # TIME is one float64 near 5.2e9 s, so half its spacing is 4.8e-7 s.
    assert _worst_seconds(_view_days(read_measurement_set(path)), exact) <= 4.8e-7


def test_the_reader_checks_uvw_without_the_position_angle(
    tmp_path, monkeypatch
) -> None:
    """A turn about w is not reported; a wrong baseline is."""
    result = _run(tmp_path / "run", monkeypatch, "drift-near-pole")
    path = write_uvfits(
        result, tmp_path / "a.uvfits", uvfits_precision="float64", **CHOICES
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        read_uvfits(path)
    with pytest.warns(UserWarning, match="uvw_array does not match"):
        UVData.from_file(str(path), file_type="uvfits")
    with fits.open(path, mode="update") as handle:
        handle[0].data.par("UU")[:] *= 2.0
    with pytest.warns(UserWarning, match="disagree with its antenna positions"):
        read_uvfits(path)


def test_antenna_offsets_keep_their_own_precision(tmp_path, monkeypatch) -> None:
    result = _run(tmp_path / "run", monkeypatch, "icrs-dec-69")
    path = write_uvfits(
        result, tmp_path / "a.uvfits", uvfits_precision="float64", **CHOICES
    )
    telescope = UVData.from_file(str(path), file_type="uvfits").telescope
    site = _site(result)
    with mp.workdps(40):
        lat, lon = mp.mpf(float(site.lat.rad)), mp.mpf(float(site.lon.rad))
        sin_lat, cos_lat, sin_lon, cos_lon = (
            mp.sin(lat),
            mp.cos(lat),
            mp.sin(lon),
            mp.cos(lon),
        )
        for index, antenna in enumerate(result.instrument.antennas):
            east, north, up = (mp.mpf(float(v)) for v in antenna.position_enu_m)
            expected = [
                -sin_lon * east - sin_lat * cos_lon * north + cos_lat * cos_lon * up,
                cos_lon * east - sin_lat * sin_lon * north + cos_lat * sin_lon * up,
                cos_lat * north + sin_lat * up,
            ]
            # Through absolute ECEF the offsets were up to 1.2e-9 m off here.
            for axis in range(3):
                stored = mp.mpf(float(telescope.antenna_positions[index, axis]))
                assert abs(stored - expected[axis]) <= 2e-12
    # The reader rotates back the same way.
    for antenna, stored in zip(
        result.instrument.antennas,
        read_uvfits(path).telescope_snapshot["antennas"],
        strict=True,
    ):
        np.testing.assert_allclose(
            stored["position_enu_m"], antenna.position_enu_m, rtol=0.0, atol=2e-12
        )
