"""Table metadata of UVFITS and Measurement Set exports that CASA reads.

Read with casacore and Astropy directly; the expected values are written out
here.  CASA 6.7.6 itself was run on such files when they were added
(``importuvfits``, ``listobs`` and ``msmetadata``): it labels the times UTC,
counts the layout's antennas and finds the observation's time range.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from astropy.io import fits
from pyuvdata import UVData

from radiosim import Simulator
from radiosim.io.measurement_set import read_measurement_set, write_measurement_set
from radiosim.io.result_errors import UnsafeResultInputError
from radiosim.io.uvfits import read_uvfits, uvfits_instrument_failures, write_uvfits
from tests.fixtures.configs import valid_config_mapping

CONVENTION = {"export_pol_convention": "sum"}
LINEAR = {**CONVENTION, "export_feed_label_order": "x_east"}
#: 2025-03-04T05:06:07.5 UTC as MJD seconds: MJD 60738 is 2025-03-04.
FIRST_CENTRE_S = 60738 * 86400 + 5 * 3600 + 6 * 60 + 7.5


def _result(
    root: Path,
    numbers: tuple[int, ...] = (1, 2, 3),
    *,
    diameters: tuple[str, ...] = ("14", "14", "14"),
    basis: str = "linear",
    telescope: str = "Metadata Array",
) -> Any:
    root.mkdir(parents=True)
    mapping = valid_config_mapping(
        root,
        obs_time={
            "start_time": "2025-03-04T05:06:07.5",
            "duration_seconds": 25.0,
            "time_step_seconds": 10.0,
            "exposure_rule": "clip_last",
        },
    )
    mapping["instrument"]["source"]["telescope_name"] = telescope
    mapping["receptors"] = {"default": {"basis": basis}}
    positions = ("0 0 0", "90 3 1", "-20 140 4")
    rows = [
        f"S{number} {number} 0 {position} {diameter}\n"
        for number, position, diameter in zip(
            numbers, positions, diameters, strict=True
        )
    ]
    Path(mapping["instrument"]["source"]["path"]).write_text(
        "Name Number BeamID E N U Diameter\n" + "".join(rows)
    )
    return Simulator.from_mapping(mapping, base_dir=root).run(progress=False)


@pytest.fixture
def table() -> Any:
    return pytest.importorskip("casacore.tables").table


@pytest.mark.parametrize("numbers", [(1, 2, 3), (5, 9, 30), (0, 1, 2)])
def test_a_measurement_set_has_one_antenna_row_per_antenna(
    tmp_path, table, numbers
) -> None:
    result = _result(tmp_path / "run", numbers, diameters=("14", "12", "13"))
    path = write_measurement_set(result, tmp_path / "a.ms", **LINEAR)
    with table(str(path / "ANTENNA"), ack=False) as handle:
        assert handle.getcol("NAME") == [f"S{number}" for number in numbers]
        assert handle.getcol("DISH_DIAMETER").tolist() == [14.0, 12.0, 13.0]
        keyword = handle.getkeywords().get("radiosim_antenna_numbers")
    # The keyword is there only when the rows are not the numbers.
    assert (None if keyword is None else keyword.tolist()) == (
        None if numbers == (0, 1, 2) else list(numbers)
    )
    with table(str(path / "FEED"), ack=False) as handle:
        assert handle.getcol("ANTENNA_ID").tolist() == [0, 1, 2]
    with table(str(path), ack=False) as handle:
        rows = list(
            zip(
                handle.getcol("ANTENNA1").tolist(),
                handle.getcol("ANTENNA2").tolist(),
                strict=True,
            )
        )
        first_auto = np.asarray(handle.getcol("UVW"))[0]
    assert set(rows) == {(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)}
    assert first_auto.tolist() == [0.0, 0.0, 0.0]

    # RadioSim's reader returns the layout's numbers, on the right antennas.
    view = read_measurement_set(path)
    assert [
        (antenna["number"], antenna["name"], antenna["diameter_m"])
        for antenna in view.telescope_snapshot["antennas"]
    ] == [
        (number, f"S{number}", diameter)
        for number, diameter in zip(numbers, (14.0, 12.0, 13.0), strict=True)
    ]
    assert list(
        zip(view.antenna1_numbers.tolist(), view.antenna2_numbers.tolist(), strict=True)
    ) == [(b.ant1.number, b.ant2.number) for b in result.selection.baselines]
    np.testing.assert_allclose(
        np.abs(view.visibilities), np.abs(result.visibilities), rtol=2e-7, atol=1e-12
    )
    # Another reader sees the rows, with the names and positions of the layout.
    loaded = UVData.from_file(str(path), file_type="ms")
    assert loaded.telescope.antenna_numbers.tolist() == [0, 1, 2]
    assert list(loaded.telescope.antenna_names) == [f"S{n}" for n in numbers]


@pytest.mark.parametrize(
    "keyword",
    [[1, 2], [3, 2, 1], [-1, 2, 3], [1.0, 2.0, 3.0]],
    ids=["short", "decreasing", "negative", "float"],
)
def test_the_reader_refuses_a_bad_antenna_number_keyword(
    tmp_path, table, keyword
) -> None:
    result = _result(tmp_path / "run")
    path = write_measurement_set(result, tmp_path / "a.ms", **LINEAR)
    with table(str(path / "ANTENNA"), readonly=False, ack=False) as handle:
        handle.removekeyword("radiosim_antenna_numbers")
        handle.putkeyword("radiosim_antenna_numbers", np.asarray(keyword))
    with pytest.raises(UnsafeResultInputError, match="radiosim_antenna_numbers"):
        read_measurement_set(path)


@pytest.mark.parametrize("basis", ["linear", "circular"])
def test_a_measurement_set_states_its_time_range_and_feed_response(
    tmp_path, table, basis
) -> None:
    result = _result(tmp_path / "run", basis=basis)
    path = write_measurement_set(
        result, tmp_path / "a.ms", **(LINEAR if basis == "linear" else CONVENTION)
    )
    with table(str(path / "OBSERVATION"), ack=False) as handle:
        observed = np.asarray(handle.getcol("TIME_RANGE")).ravel().tolist()
    # Centres 0, 10 and 17.5 s after the first; exposures 10, 10 and 5 s
    # (``start_time`` is the first centre, so the run ends at +20 s).
    assert observed == [FIRST_CENTRE_S - 5.0, FIRST_CENTRE_S + 20.0]
    with table(str(path / "FEED"), ack=False) as handle:
        response = np.asarray(handle.getcol("POL_RESPONSE"))
    np.testing.assert_array_equal(response, np.tile(np.eye(2), (3, 1, 1)))


@pytest.mark.parametrize(
    "telescope", ["Metadata Array", "Very Long Array Name " * 70], ids=["fits", "grows"]
)
def test_uvfits_names_its_time_system_in_both_spellings(tmp_path, telescope) -> None:
    """The card also goes in when the antenna header needs another block."""
    result = _result(tmp_path / "run", telescope=telescope.strip())
    path = write_uvfits(
        result, tmp_path / "a.uvfits", uvfits_precision="float32", **LINEAR
    )
    with fits.open(path) as handle:
        header = handle["AIPS AN"].header
        assert header["TIMSYS"] == "UTC"
        assert header["TIMESYS"] == "UTC"
        assert "TIMSYS" not in handle[0].header
    view = read_uvfits(path)
    assert view.telescope_snapshot["name"] == telescope.strip()
    np.testing.assert_array_equal(view.antenna1_numbers[:3], [1, 1, 1])


def test_uvfits_rounds_a_dish_diameter_to_single_precision(tmp_path) -> None:
    result = _result(tmp_path / "run", diameters=("14.6", "6.1", "13.5"))
    path = write_uvfits(
        result, tmp_path / "a.uvfits", uvfits_precision="float64", **LINEAR
    )
    expected = [14.600000381469727, 6.099999904632568, 13.5]
    with fits.open(path) as handle:
        assert handle["AIPS AN"].data["DIAMETER"].tolist() == expected
    assert [
        antenna["diameter_m"]
        for antenna in read_uvfits(path).telescope_snapshot["antennas"]
    ] == expected


@pytest.mark.parametrize("diameter", ["1e39", "1e-46"])
def test_uvfits_refuses_a_diameter_outside_single_precision(diameter) -> None:
    from types import SimpleNamespace

    antenna = SimpleNamespace(
        id=SimpleNamespace(number=1, name="S1"), diameter_m=float(diameter)
    )
    failures = uvfits_instrument_failures(
        SimpleNamespace(antennas=[antenna], name="T")  # type: ignore[arg-type]
    )
    assert failures == [
        "UVFITS antenna diameters must round to a positive finite "
        "single-precision value"
    ]
