"""Exports state the correlator delay that a run's smearing is measured from."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from radiosim import Simulator
from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky import create_from_arrays
from radiosim.core.sky.operations import parallel
from radiosim.io.measurement_set import read_measurement_set, write_measurement_set
from radiosim.io.standard_visibility import (
    _smearing_line,
    projection_record_from_history,
    smearing_convention,
)
from radiosim.io.summary_json import write_result_summary_json
from radiosim.io.uvfits import read_uvfits, write_uvfits
from tests.fixtures.configs import valid_config_mapping

EXPORT = {"export_pol_convention": "sum", "export_feed_label_order": "x_east"}
PREFIX = "RADIOSIM_PROJECTION_JSON="
TRACKED = {
    "kind": "tracked",
    "frame": "icrs",
    "ra_deg": 110.0,
    "dec_deg": -30.0,
    "name": "F",
}


def test_the_listed_delay_terms_are_repeated() -> None:
    """A ``Q`` snapshot that names its delay terms passes the list through."""

    def stated(terms: list[str]) -> dict[str, Any] | None:
        snapshot = {"bandwidth_smearing": True, "bandwidth_delay_terms": terms}
        return smearing_convention(
            SimpleNamespace(  # type: ignore[arg-type]
                jones={"term_snapshots": {"Q": snapshot}},
                phase_center=SimpleNamespace(kind="zenith_drift"),
            )
        )

    both, none = stated(["Kd", "T"]), stated([])
    assert both is not None and none is not None
    assert both["bandwidth_delay_terms"] == ["Kd", "T"]
    assert _smearing_line(both).endswith(";bandwidth_delay_terms=Kd+T")
    assert _smearing_line(none).endswith(";bandwidth_delay_terms=none")


def _run(root: Path, *, jones: dict[str, Any] | None, centre: dict[str, Any] | None):
    root.mkdir(parents=True)
    mapping = valid_config_mapping(root, **({} if jones is None else {"jones": jones}))
    mapping["receptors"] = {"frame": "celestial"}
    if centre is not None:
        mapping["visibility"]["phase_center"] = dict(centre)
    return Simulator.from_mapping(mapping, base_dir=root).run(progress=False)


def _histories(result: Any, folder: Path) -> list[tuple[str, ...]]:
    uvfits = write_uvfits(
        result,
        folder / "a.uvfits",
        uvfits_antenna_numbers="add_one",
        uvfits_precision="float64",
        **EXPORT,
    )
    measurement_set = write_measurement_set(result, folder / "a.ms", **EXPORT)
    return [read_uvfits(uvfits).history, read_measurement_set(measurement_set).history]


def _record(history: tuple[str, ...]) -> dict[str, Any]:
    return projection_record_from_history("\n".join(history))[0]


def _text(history: tuple[str, ...]) -> str:
    """The plain lines, with UVFITS's 72-character HISTORY cards joined."""
    return "".join(history).split(PREFIX)[0]


def _summary(result: Any, folder: Path) -> dict[str, Any]:
    path = write_result_summary_json(result, folder / "a.summary.json")
    return json.loads(Path(path).read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    ("centre", "smearing", "line", "record"),
    [
        (
            None,
            {"bandwidth_smearing": True, "time_smearing": True},
            "smearing=bandwidth+time;"
            "correlator_delay_reference=local_zenith_at_each_sample;"
            "residual_delay=b.(s-z)/c",
            {
                "kinds": ["bandwidth", "time"],
                "correlator_delay_reference": "local_zenith_at_each_sample",
                "residual_delay": "b.(s-z)/c",
            },
        ),
        (
            TRACKED,
            {"bandwidth_smearing": True, "time_smearing": False},
            "smearing=bandwidth;"
            "correlator_delay_reference=tracked_phase_center;"
            "residual_delay=b.(s-s0(t))/c",
            {
                "kinds": ["bandwidth"],
                "correlator_delay_reference": "tracked_phase_center",
                "residual_delay": "b.(s-s0(t))/c",
            },
        ),
    ],
    ids=["drift", "tracked"],
)
def test_a_smeared_run_states_the_correlator_delay(
    tmp_path, centre, smearing, line, record
) -> None:
    pytest.importorskip("casacore.tables")
    result = _run(tmp_path / "run", jones={"Q": smearing}, centre=centre)
    for history in _histories(result, tmp_path):
        assert _text(history).count("smearing=") == 1
        assert line in _text(history)
        assert _record(history)["smearing"] == record
    assert _summary(result, tmp_path)["jones"]["smearing"] == record


def test_a_run_without_smearing_states_none(tmp_path) -> None:
    """Also with another Jones term on: only ``Q`` smears."""
    pytest.importorskip("casacore.tables")
    result = _run(tmp_path / "run", jones={"G": {"amplitude_error": 0.1}}, centre=None)
    assert smearing_convention(result) is None
    for history in _histories(result, tmp_path):
        assert "smearing=" not in _text(history)
        assert "smearing" not in _record(history)
    assert "smearing" not in _summary(result, tmp_path)["jones"]


def test_the_stated_reference_is_the_one_the_solver_smears_about(
    tmp_path, monkeypatch
) -> None:
    """A source at the stated reference keeps its amplitude; the other does not.

    One source at the tracked centre, 10 degrees east of the meridian, on a 1 km
    baseline with 1 MHz channels: smeared about the tracked centre it is
    untouched, smeared about the zenith it loses ``sinc(b.(s - z) dnu / c)``.
    """
    from radiosim.core.iers import pinned_earth_orientation
    from radiosim.core.phase_center import TrackedPhaseCenter, phase_center_enu

    sky = create_from_arrays(
        np.deg2rad([TRACKED["ra_deg"]]),
        np.deg2rad([TRACKED["dec_deg"]]),
        np.array([5.0]),
        spectral_index=np.zeros(1),
        reference_frequency=1e8,
        precision=PrecisionConfig.double(),
    )
    monkeypatch.setattr(parallel, "_run_one_loader", lambda *args: sky)
    amplitude = {}
    for name, centre in (("zenith_drift", None), ("tracked", TRACKED)):
        root = tmp_path / name
        root.mkdir()
        mapping = valid_config_mapping(
            root, jones={"Q": {"bandwidth_smearing": True, "time_smearing": False}}
        )
        mapping["obs_time"]["start_time"] = "2025-01-01T22:30:00"
        mapping["receptors"] = {"frame": "celestial"}
        Path(mapping["instrument"]["source"]["path"]).write_text(
            "Name Number BeamID E N U Diameter\nA 0 0 0 0 0 14\nB 1 0 1000 0 0 14\n"
        )
        mapping["execution"]["sky_loading"] = {"executor": "thread", "max_workers": 1}
        if centre is not None:
            mapping["visibility"]["phase_center"] = dict(centre)
        result = Simulator.from_mapping(mapping, base_dir=root).run(progress=False)
        amplitude[name] = np.abs(np.asarray(result.visibilities))[0, :, 0, 0]
        pairs = [(b.ant1.number, b.ant2.number) for b in result.selection.baselines]
        assert pairs == [(0, 0), (0, 1), (1, 1)]
    with pinned_earth_orientation():
        from astropy.coordinates import EarthLocation

        site = EarthLocation.from_geocentric(
            *result.instrument.location.itrs_xyz_m, unit="m"
        )
        east = phase_center_enu(
            TrackedPhaseCenter(frame="icrs", ra_deg=110.0, dec_deg=-30.0, name="F"),
            result.time_grid.as_astropy()[0],
            site,
        )[0]
    expected = np.sinc(1000.0 * east * 1e6 / 299_792_458.0)
    assert abs(expected) < 0.9
    tracked = amplitude["tracked"][1] / amplitude["tracked"][0]
    drift = amplitude["zenith_drift"][1] / amplitude["zenith_drift"][0]
    assert tracked == pytest.approx(1.0, abs=1e-12)
    assert drift == pytest.approx(abs(expected), rel=1e-9)
