"""Tracked phase centre through HDF5, UVFITS and Measurement Set (oracle d).

The standard files are read back by pyuvdata itself, and every expectation is
written here: the declared catalogue entry, the phase of a source that sits at
the centre, and the projected ``uvw`` frame (``w`` toward the apparent centre,
``v`` toward the declared frame's north) measured from Astropy.

The phasing inside a standard file is pyuvdata's: the export undoes RadioSim's
tracked phase with the solver's own ``s0(t)`` and calls ``UVData.phase``, which
recomputes the apparent centre with erfa at the times in its ``time_array``.
That array is a single float64 Julian date, which rounds a sample time by up to
about 1e-5 s on an ordinary grid; the centre then moves by about 7e-10 rad and
the file phase by ``2 pi |b|/lambda`` times that.  The grid here (start at JD
2460676.5, step 675 s = 2**-7 day) is one float64 holds exactly, and on it the
file equals the solver cube to rounding: erfa's apparent place and Astropy's
agree to about 1e-12 rad (measured 8.8e-13 rad against pyuvsim 1.4.2 and
pyuvdata 3.2.4).
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import AltAz, SkyCoord
from pyuvdata import UVData

from radiosim import Simulator
from radiosim.core.beam import BeamSystem
from radiosim.core.iers import pinned_earth_orientation
from radiosim.core.phase_center import TrackedPhaseCenter
from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky import create_from_arrays
from radiosim.core.sky.operations import parallel
from radiosim.io.hdf5 import load_result_hdf5, write_result_hdf5
from radiosim.io.measurement_set import read_measurement_set, write_measurement_set
from radiosim.io.result_errors import FormatRepresentationError
from radiosim.io.uvfits import read_uvfits, write_uvfits
from tests.fixtures.configs import valid_config_mapping

SPEED_OF_LIGHT_M_PER_S = 299_792_458.0
FREQUENCIES_HZ = (120.0e6, 120.1e6)
LAYOUT = (
    "Name Number BeamID E N U Diameter\n"
    "A0 0 0 0 0 0 14\n"
    "A1 1 0 400 0 3 14\n"
    "A2 2 0 -200 700 40 14\n"
)
CENTRE_RA_RAD = float(np.deg2rad(30.0))
CENTRE_DEC_RAD = float(np.deg2rad(-35.0))
EXPORT_CHOICES = {"export_pol_convention": "sum", "export_feed_label_order": "x_east"}


def _block(frame: str, equinox: str = "J2000.0") -> dict[str, Any]:
    block: dict[str, Any] = {
        "kind": "tracked",
        "frame": frame,
        "ra_deg": float(np.rad2deg(CENTRE_RA_RAD)),
        "dec_deg": float(np.rad2deg(CENTRE_DEC_RAD)),
        "name": "FIELD-A",
    }
    if frame == "fk5":
        block["equinox"] = equinox
    return block


def _run(root: Path, monkeypatch, frame: str, equinox: str = "J2000.0"):
    monkeypatch.setattr(
        BeamSystem,
        "evaluate_jones",
        lambda self, antenna, **kw: np.broadcast_to(
            np.eye(2), (len(kw["altitude_rad"]), 2, 2)
        ),
    )
    sky = create_from_arrays(
        np.array([CENTRE_RA_RAD]),
        np.array([CENTRE_DEC_RAD]),
        np.array([2.0]),
        spectral_index=np.zeros(1),
        reference_frequency=120e6,
        precision=PrecisionConfig.double(),
    )
    monkeypatch.setattr(parallel, "_run_one_loader", lambda *args: sky)
    root.mkdir(parents=True)
    mapping = valid_config_mapping(
        root,
        frequency={
            "mode": "explicit",
            "channel_frequencies_hz": list(FREQUENCIES_HZ),
            "channel_widths_hz": [1e5, 1e5],
        },
        execution={
            "backend": "numpy",
            "sky_loading": {"executor": "thread", "max_workers": 1},
        },
        obs_time={
            "start_time": "2025-01-01T00:00:00",
            # 2**-7 day: every sample time is exact as a float64 Julian date.
            "duration_seconds": 2025,
            "time_step_seconds": 675,
            "exposure_rule": "full_cadence",
        },
    )
    mapping.setdefault("receptors", {})["frame"] = "celestial"
    mapping["visibility"] = {"phase_center": _block(frame, equinox)}
    Path(mapping["instrument"]["source"]["path"]).write_text(LAYOUT)
    return Simulator.from_mapping(mapping, base_dir=root).run(progress=False)


def _read(path: Path) -> UVData:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        uvdata = UVData.from_file(str(path))
    uvdata.reorder_blts("time", minor_order="baseline")
    return uvdata


def _enu(coordinate: SkyCoord, times, location) -> np.ndarray:
    altaz = coordinate.transform_to(AltAz(obstime=times, location=location))
    alt, az = np.atleast_1d(altaz.alt.rad), np.atleast_1d(altaz.az.rad)
    return np.stack(
        [np.cos(alt) * np.sin(az), np.cos(alt) * np.cos(az), np.sin(alt)], axis=-1
    )


@pytest.mark.parametrize("frame", ["icrs", "fk5"])
def test_hdf5_round_trips_the_tracked_identity(tmp_path, monkeypatch, frame) -> None:
    result = _run(tmp_path / "run", monkeypatch, frame)
    target = tmp_path / "result.h5"
    write_result_hdf5(result, target)
    loaded = load_result_hdf5(target)
    assert type(loaded.phase_center) is TrackedPhaseCenter
    assert dict(loaded.phase_center.to_snapshot()) == dict(
        result.phase_center.to_snapshot()
    )
    assert loaded.solver.convention == "radiosim.rime-tracked-phase-center.v1"
    assert loaded.scientific_sha256 == result.scientific_sha256
    np.testing.assert_array_equal(loaded.visibilities, result.visibilities)


@pytest.mark.parametrize("frame", ["icrs", "fk5"])
@pytest.mark.parametrize("file_format", ["uvfits", "ms"])
def test_standard_files_declare_and_hold_the_tracked_centre(
    tmp_path, monkeypatch, frame, file_format
) -> None:
    result = _run(tmp_path / "run", monkeypatch, frame)
    if file_format == "uvfits":
        path = write_uvfits(
            result,
            tmp_path / "export.uvfits",
            uvfits_antenna_numbers="add_one",
            uvfits_precision="float64",
            **EXPORT_CHOICES,
        )
        reread = read_uvfits(path)
    else:
        path = write_measurement_set(result, tmp_path / "export.ms", **EXPORT_CHOICES)
        reread = read_measurement_set(path)

    # RadioSim's own reader keeps the tracked identity beside the projection.
    assert reread.phase_center.frame == frame
    assert dict(reread.phase_center.original_phase_snapshot) == dict(
        result.phase_center.to_snapshot()
    )
    assert reread.source_scientific_sha256 == result.scientific_sha256

    uvdata = _read(path)
    assert len(uvdata.phase_center_catalog) == 1
    catalog = next(iter(uvdata.phase_center_catalog.values()))
    assert catalog["cat_type"] == "sidereal"
    assert catalog["cat_frame"] == frame
    assert catalog["cat_name"] == "FIELD-A"
    assert float(catalog["cat_epoch"]) == 2000.0
    np.testing.assert_allclose(
        [float(catalog["cat_lon"]), float(catalog["cat_lat"])],
        [CENTRE_RA_RAD, CENTRE_DEC_RAD],
        rtol=0.0,
        atol=1e-12,
    )

    times = result.time_grid.as_astropy()
    location = uvdata.telescope.location
    n_time, n_baseline = len(times), len(result.selection.baselines)
    vectors = np.asarray([b.vector_enu_m for b in result.selection.baselines])
    file_uvw = np.asarray(uvdata.uvw_array).reshape(n_time, n_baseline, 3)
    with pinned_earth_orientation():
        centre = result.phase_center.sky_coordinate()
        w_hat = _enu(centre, times, location)
        step = 1e-7 * u.rad
        north = _enu(
            SkyCoord(centre.ra, centre.dec + step, frame=centre.frame), times, location
        ) - _enu(
            SkyCoord(centre.ra, centre.dec - step, frame=centre.frame), times, location
        )
    # w: the projection of x2 - x1 on the apparent centre (pyuvdata's sign).
    expected_w = np.einsum("bi,ti->tb", vectors, w_hat)
    np.testing.assert_allclose(file_uvw[..., 2], expected_w, rtol=0.0, atol=1e-6)
    # v: along the declared frame's north; pyuvdata takes its position angle
    # from a 1-degree chord, which turns u, v by about 9e-6 rad about w.
    north -= w_hat * np.einsum("ti,ti->t", north, w_hat)[:, None]
    north /= np.linalg.norm(north, axis=1)[:, None]
    expected_v = np.einsum("bi,ti->tb", vectors, north)
    lengths = np.linalg.norm(vectors, axis=1)[None, :]
    assert np.max(np.abs(file_uvw[..., 1] - expected_v)) <= 2e-5 * np.max(lengths)
    np.testing.assert_allclose(
        np.linalg.norm(file_uvw, axis=-1),
        np.broadcast_to(lengths, file_uvw.shape[:2]),
        rtol=1e-12,
        atol=1e-9,
    )

    # The file holds the solver cube, conjugated to pyuvdata's sign convention.
    data = np.asarray(uvdata.data_array).reshape(n_time, n_baseline, -1, 4)
    pols = [int(code) for code in np.atleast_1d(uvdata.polarization_array)]
    xx = data[..., pols.index(-5)]
    solver_xx = np.asarray(result.visibilities)[..., 0]
    scale = float(np.max(np.abs(solver_xx)))
    cycles = np.max(lengths) * max(FREQUENCIES_HZ) / SPEED_OF_LIGHT_M_PER_S
    # UVFITS stores float64: the residual is a pointing difference of at most
    # 1e-12 rad between erfa and Astropy (1.7e-13 rad measured here).  The
    # Measurement Set stores complex64.
    tolerance = 2.0 * np.pi * cycles * 1e-12 if file_format == "uvfits" else 2e-7
    assert np.max(np.abs(xx - np.conj(solver_xx))) <= tolerance * scale
    # ... and its HISTORY states the formula with that conjugate.  A UVFITS header
    # wraps the line over several cards, so the lines are joined.
    assert (
        "visibility_convention=pyuvdata-phased:"
        "V_12=sum_s(conj(J_1 B J_2^H))*exp(+2j*pi*(x2-x1).(s-s0)/lambda);"
        "from_radiosim=conj(V_radiosim)*exp(+2j*pi*(x2-x1).s0_radiosim*nu/c)-then-phase"
    ) in "".join(reread.history)

    # A source at the centre is real in the file.  Under fk5 the source is the
    # ICRS (30, -35) and the centre the FK5 one: the frame bias (~20 mas) is a
    # real offset of the source from the centre.
    cross = [i for i, b in enumerate(result.selection.baselines) if b.ant1 != b.ant2]
    offset_rad = 2e-7 if frame == "fk5" else 1e-11
    if file_format == "ms" and frame == "icrs":
        offset_rad = 1e-11 + 2e-7 / (2.0 * np.pi * cycles)
    assert np.max(np.abs(np.angle(xx[:, cross]))) <= 2.0 * np.pi * cycles * offset_rad
    np.testing.assert_allclose(np.abs(xx), 1.0, rtol=2e-7)


def test_fk5_at_another_equinox_goes_to_uvfits_and_is_refused_by_ms(
    tmp_path, monkeypatch
) -> None:
    result = _run(tmp_path / "run", monkeypatch, "fk5", equinox="J1950")
    path = write_uvfits(
        result,
        tmp_path / "export.uvfits",
        uvfits_antenna_numbers="add_one",
        uvfits_precision="float64",
        **EXPORT_CHOICES,
    )
    catalog = next(iter(_read(path).phase_center_catalog.values()))
    assert catalog["cat_frame"] == "fk5"
    assert float(catalog["cat_epoch"]) == 1950.0

    target = tmp_path / "export.ms"
    with pytest.raises(FormatRepresentationError, match="J1950.0"):
        write_measurement_set(result, target, **EXPORT_CHOICES)
    assert not target.exists()
