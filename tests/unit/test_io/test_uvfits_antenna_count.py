"""UVFITS files of more than 255 antennas, read back by pyuvdata and RadioSim.

RadioSim refused a UVFITS export of more than 255 antennas.  pyuvdata writes
such a file with the antenna numbers in the ``ANTENNA1`` and ``ANTENNA2`` group
parameters and no ``BASELINE`` parameter (it drops ``BASELINE`` once a number
reaches 255), so the one-byte baseline code that limit came from is not used.

The oracle is the in-memory cube of the same run, looked up by the antenna
numbers pyuvdata reads from the file.  The file holds the complex conjugate of
each cell times one phase factor per (row, channel), common to the four
correlations (see ``test_jones_value_convention_files``).  So each cell's
amplitude equals the in-memory amplitude, and the ratio of file to conjugated
cell is the same for the four correlations.  A row assigned to the wrong
antenna pair reads another baseline's amplitudes and fails the first check.
"""

from __future__ import annotations

import importlib
import math
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from radiosim import Simulator
from radiosim.io.result_format import ResultFormat
from radiosim.io.standard_visibility import UvfitsAntennaNumbers
from radiosim.io.uvfits import UvfitsAntennaNumberWarning, read_uvfits
from tests.fixtures.configs import valid_config_mapping

pytest.importorskip("pyuvdata")

#: pyuvdata's polarization codes and the result's correlation slots
#: (``XX``, ``XY``, ``YX``, ``YY``).
_SLOT = {-5: 0, -7: 1, -8: 2, -6: 3}
_OFFSET = {"keep": 0, "add_one": 1}


def _run(tmp_path: Path, count: int) -> Simulator:
    """Simulate ``count`` antennas numbered 0 to ``count - 1``, one time.

    The grid is jittered so that no two baselines share a vector, and the sky
    holds 10 sources, so the amplitude differs from baseline to baseline (two
    sources left one above the horizon and every amplitude equal).
    """
    layout = tmp_path / "layout.txt"
    _ = layout.write_text(
        "Name Number BeamID E N U Diameter\n"
        + "".join(
            f"A{number} {number} 0 "
            f"{(number % 16) * 20.0 + 3.0 * math.sin(number):.6f} "
            f"{(number // 16) * 20.0 + 3.0 * math.cos(1.7 * number):.6f} 0.0 14.0\n"
            for number in range(count)
        ),
        encoding="utf-8",
    )
    mapping = valid_config_mapping(tmp_path)
    mapping["instrument"]["source"]["path"] = str(layout)
    mapping["obs_time"].update(duration_seconds=1.0, time_step_seconds=1.0)
    mapping["sky_model"]["sources"][0]["num_sources"] = 10
    simulator = Simulator.from_mapping(mapping, base_dir=tmp_path)
    _ = simulator.run(progress=False)
    return simulator


@pytest.fixture(scope="module", params=[256, 300], ids=["256", "300"])
def large_run(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> Simulator:
    return _run(tmp_path_factory.mktemp(f"antennas{request.param}"), request.param)


@pytest.mark.parametrize("numbering", ["keep", "add_one"])
def test_pyuvdata_reads_back_every_antenna_and_baseline(
    large_run: Simulator, tmp_path: Path, numbering: UvfitsAntennaNumbers
) -> None:
    uvdata_class: Any = importlib.import_module("pyuvdata").UVData
    result = large_run.result
    assert result is not None
    numbers = [antenna.id.number for antenna in result.instrument.antennas]
    offset = _OFFSET[numbering]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        path = large_run.save(
            tmp_path / "large.uvfits",
            format=ResultFormat.UVFITS,
            uvfits_antenna_numbers=numbering,
            export_pol_convention="sum",
            export_feed_label_order="x_east",
            uvfits_precision="float64",
        )
    # Numbers above 254 still bring RadioSim's caution.
    assert any(w.category is UvfitsAntennaNumberWarning for w in caught)

    uvdata: Any = uvdata_class.from_file(str(path))
    assert uvdata.telescope.Nants == len(numbers)
    assert sorted(uvdata.telescope.antenna_numbers.tolist()) == [
        number + offset for number in numbers
    ]

    cells = {
        (baseline.ant1.number, baseline.ant2.number): index
        for index, baseline in enumerate(result.selection.baselines)
    }
    file_pairs = {
        (int(p) - offset, int(q) - offset)
        for p, q in zip(uvdata.ant_1_array, uvdata.ant_2_array, strict=True)
    }
    assert file_pairs == set(cells)
    assert uvdata.Nblts == len(cells) * result.visibilities.shape[0]

    times: NDArray[np.float64] = np.unique(
        np.asarray(uvdata.time_array, dtype=np.float64)
    )
    slots = [_SLOT[int(code)] for code in uvdata.polarization_array]
    in_memory: NDArray[np.complex128] = np.stack(
        [
            result.visibilities[
                int(np.searchsorted(times, float(time))),
                cells[(int(p) - offset, int(q) - offset)],
            ][:, slots]
            for time, p, q in zip(
                uvdata.time_array, uvdata.ant_1_array, uvdata.ant_2_array, strict=True
            )
        ]
    )
    stored = np.asarray(uvdata.data_array).reshape(in_memory.shape)
    scale = float(np.max(np.abs(in_memory)))
    # The oracle has teeth only if baselines differ in amplitude.
    crosses: NDArray[np.bool_] = np.asarray(uvdata.ant_1_array) != np.asarray(
        uvdata.ant_2_array
    )
    distinct = np.unique(np.round(np.abs(in_memory[crosses, 0, 0]) / scale, 9))
    assert distinct.size > 0.99 * int(np.count_nonzero(crosses))
    assert float(np.max(np.abs(np.abs(stored) - np.abs(in_memory)))) / scale < 1e-12
    # The cross hands of this unpolarized run are exactly zero; they must be
    # stored as zeros, and the phase factor is compared where a cell is not.
    nonzero = in_memory != 0
    assert np.all(stored[~nonzero] == 0)
    parallel = slots.index(0)  # XX, non-zero in every row of this run
    assert np.all(nonzero[..., parallel])
    ratio = stored / np.where(nonzero, np.conj(in_memory), 1.0)
    spread = np.abs(ratio - ratio[..., parallel : parallel + 1])[nonzero]
    assert float(np.max(spread)) < 1e-12


@pytest.mark.parametrize("numbering", ["keep", "add_one"])
def test_radiosim_reads_back_the_run_own_numbers(
    large_run: Simulator, tmp_path: Path, numbering: UvfitsAntennaNumbers
) -> None:
    result = large_run.result
    assert result is not None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        path = large_run.save(
            tmp_path / "large.uvfits",
            format=ResultFormat.UVFITS,
            uvfits_antenna_numbers=numbering,
            export_pol_convention="sum",
            export_feed_label_order="x_east",
            uvfits_precision="float64",
        )
    loaded: Any = read_uvfits(path)

    expected = [
        (baseline.ant1.number, baseline.ant2.number)
        for baseline in result.selection.baselines
    ]
    observed = list(
        zip(
            loaded.antenna1_numbers.tolist(),
            loaded.antenna2_numbers.tolist(),
            strict=True,
        )
    )
    assert sorted(observed) == sorted(expected)
    assert loaded.visibilities.shape[1] == len(expected)
