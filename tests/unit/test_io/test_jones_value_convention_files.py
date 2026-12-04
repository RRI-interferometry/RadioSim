"""``jones.value_convention`` through the files RadioSim writes.

The two settings are promises about two different reading domains, so each is
checked in its own domain, with matrices written out here from the typed
numbers and nothing asked of RadioSim:

* ``pyuvdata``: RadioSim's UVFITS file, written with the antenna numbers kept
  and at ``float64``, read back by pyuvdata into a ``UVData`` object, carries
  the typed values unchanged:
  ``V(with) = M o (J V(without) J^H)`` with ``J = G X D`` built from the typed
  numbers as written.
* ``casa_disk``: the raw ``DATA`` column of RadioSim's Measurement Set, read
  with python-casacore (what CASA's ``applycal`` operates on), carries the
  typed values unchanged in the same sense.

Both comparisons hold per cell because the writers' phasing factor is one
scalar per (row, channel), common to the four correlations.
"""

from __future__ import annotations

import cmath
import json
from typing import Any

import numpy as np
import pytest

from radiosim.io.result_format import ResultFormat
from tests.integration.test_jones_end_to_end import _simulator

#: Typed values, keyed by antenna number: (G phase per feed, D per feed, X phase).
_TYPED = {
    0: ((0.4, -1.1), (0.04 + 0.02j, -0.01 + 0.03j), 0.45),
    1: ((2.3, 0.6), (-0.02 - 0.05j, 0.06 + 0.01j), -1.2),
}
_M_CROSS = np.array(
    [[1.02 + 0.03j, 0.97 - 0.05j], [1.01 + 0.04j, 0.96 - 0.02j]], dtype=np.complex128
)
_POLARIZATION_SLOT = {-5: (0, 0), -6: (1, 1), -7: (0, 1), -8: (1, 0)}


def _pair(value: complex) -> list[float]:
    return [value.real, value.imag]


def _jones(convention: str) -> dict[str, Any]:
    return {
        "value_convention": convention,
        "G": {
            "per_antenna": [
                {"antenna": antenna, "feed": feed, "phase_error_rad": phase}
                for antenna, (phases, _, _) in _TYPED.items()
                for feed, phase in enumerate(phases)
            ]
        },
        "X": {
            "reference_frequency_hz": 0.0,
            "per_antenna": [
                {"antenna": antenna, "phase_rad": phase}
                for antenna, (_, _, phase) in _TYPED.items()
            ],
        },
        "D": {
            "d_terms": {"kind": "explicit", "d0": 0.0, "d1": 0.0},
            "per_antenna": [
                {
                    "antenna": antenna,
                    "feed": feed,
                    "d_term": {"kind": "explicit", "d": _pair(value)},
                }
                for antenna, (_, values, _) in _TYPED.items()
                for feed, value in enumerate(values)
            ],
        },
        "M": {
            "per_baseline": [
                {
                    "antennas": [0, 1],
                    "matrix": [[_pair(entry) for entry in row] for row in _M_CROSS],
                }
            ]
        },
    }


def _typed_antenna_matrix(antenna: int) -> np.ndarray:
    """``G X D`` from the typed numbers as written, in RadioSim's chain order."""
    phases, (d0, d1), crosshand = _TYPED[antenna]
    gain = np.diag([cmath.exp(1j * phases[0]), cmath.exp(1j * phases[1])])
    cross = np.diag([1.0, cmath.exp(1j * crosshand)])
    leakage = np.array([[1.0, d0], [d1, 1.0]])
    return gain @ cross @ leakage


def _expected(clean: np.ndarray, first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """``(rows, freq, 2, 2)``: ``M o (J_1 V J_2^H)`` row by row."""
    expected = np.empty_like(clean)
    for row, (p, q) in enumerate(zip(first, second, strict=True)):
        corrupted = np.einsum(
            "ij,fjk,lk->fil",
            _typed_antenna_matrix(int(p)),
            clean[row],
            _typed_antenna_matrix(int(q)).conjugate(),
        )
        if p != q:
            corrupted = _M_CROSS[None] * corrupted
        expected[row] = corrupted
    return expected


def _uvdata_cube(path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from pyuvdata import UVData

    uvdata = UVData.from_file(str(path))
    data = np.asarray(uvdata.data_array).reshape(uvdata.Nblts, uvdata.Nfreqs, -1)
    cube = np.empty((uvdata.Nblts, uvdata.Nfreqs, 2, 2), dtype=np.complex128)
    for slot, code in enumerate(uvdata.polarization_array):
        row, column = _POLARIZATION_SLOT[int(code)]
        cube[..., row, column] = data[..., slot]
    return cube, np.asarray(uvdata.ant_1_array), np.asarray(uvdata.ant_2_array)


def _ms_cube(path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from casacore.tables import table

    with table(str(path / "POLARIZATION"), ack=False) as polarization:
        correlation_types = list(polarization.getcol("CORR_TYPE")[0])
    assert correlation_types == [9, 10, 11, 12]  # XX, XY, YX, YY
    with table(str(path), ack=False) as main:
        data = np.asarray(main.getcol("DATA"), dtype=np.complex128)
        first = np.asarray(main.getcol("ANTENNA1"))
        second = np.asarray(main.getcol("ANTENNA2"))
    return data.reshape(data.shape[0], data.shape[1], 2, 2), first, second


def test_pyuvdata_values_appear_unchanged_in_the_uvdata_object(tmp_path) -> None:
    pytest.importorskip("pyuvdata")

    # ``keep``: the oracle looks up the typed values by the antenna numbers
    # pyuvdata reads from the file, and ``_TYPED`` is keyed by the run's own
    # numbers 0 and 1. pyuvdata does not undo ``add_one``, so that choice would
    # hand the oracle 1 and 2. ``float64``: the comparison is at 1e-12, and a
    # ``float32`` file of this run departs from the oracle by 5.4e-8.
    choices = {
        "export_pol_convention": "sum",
        "export_feed_label_order": "x_east",
        "uvfits_antenna_numbers": "keep",
        "uvfits_precision": "float64",
    }
    clean_sim = _simulator(tmp_path, None)
    clean_sim.run(progress=False)
    clean_path = clean_sim.save(
        tmp_path / "clean.uvfits", format=ResultFormat.UVFITS, **choices
    )
    sim = _simulator(tmp_path, _jones("pyuvdata"))
    sim.run(progress=False)
    path = sim.save(tmp_path / "typed.uvfits", format=ResultFormat.UVFITS, **choices)

    clean, first, second = _uvdata_cube(clean_path)
    corrupted, first_c, second_c = _uvdata_cube(path)
    assert np.array_equal(first, first_c) and np.array_equal(second, second_c)
    assert np.any(first != second)

    expected = _expected(clean, first, second)
    scale = float(np.max(np.abs(expected)))
    assert float(np.max(np.abs(corrupted - expected))) / scale < 1e-12


def test_casa_disk_values_appear_unchanged_in_the_measurement_set(tmp_path) -> None:
    pytest.importorskip("pyuvdata")
    pytest.importorskip("casacore")

    clean_sim = _simulator(tmp_path, None)
    clean_sim.run(progress=False)
    clean_path = clean_sim.save(
        tmp_path / "clean.ms",
        format=ResultFormat.MS,
        export_pol_convention="sum",
        export_feed_label_order="x_east",
    )
    sim = _simulator(tmp_path, _jones("casa_disk"))
    sim.run(progress=False)
    path = sim.save(
        tmp_path / "typed.ms",
        format=ResultFormat.MS,
        export_pol_convention="sum",
        export_feed_label_order="x_east",
    )

    clean, first, second = _ms_cube(clean_path)
    corrupted, first_c, second_c = _ms_cube(path)
    assert np.array_equal(first, first_c) and np.array_equal(second, second_c)

    expected = _expected(clean, first, second)
    scale = float(np.max(np.abs(expected)))
    # The DATA column is complex64: a few units of 2**-24 relative.
    assert float(np.max(np.abs(corrupted - expected))) / scale < 1e-6
    # The other reading of the same numbers is far outside that floor.
    conjugated = _expected(clean.conjugate(), first, second).conjugate()
    assert float(np.max(np.abs(corrupted - conjugated))) / scale > 1e-2


def test_the_convention_is_recorded_in_hdf5_and_the_summary(tmp_path) -> None:
    from radiosim.io.hdf5 import load_result_hdf5

    sim = _simulator(tmp_path, _jones("pyuvdata"))
    result = sim.run(progress=False)
    hdf5_path = sim.save(tmp_path / "typed.h5", format=ResultFormat.HDF5)
    summary_path = sim.save(
        tmp_path / "typed.summary.json", format=ResultFormat.SUMMARY_JSON
    )

    loaded = load_result_hdf5(hdf5_path)
    assert dict(loaded.jones) == dict(result.jones)
    assert loaded.scientific_sha256 == result.scientific_sha256
    for letter in ("G", "X", "D", "M"):
        snapshot = loaded.jones["term_snapshots"][letter]
        assert snapshot["value_convention"] == "pyuvdata", letter

    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    assert payload["jones"]["value_convention"] == "pyuvdata"
    assert payload["jones"]["terms"]["G"]["value_convention"] == "pyuvdata"
