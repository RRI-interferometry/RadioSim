"""CASA side of ``test_casa_comparison.py``, run in its own process.

Not a test module.  ``test_casa_comparison.py`` runs it with the environment's
Python and a JSON request file, because RadioSim's Measurement Set writer
loads ``python-casacore`` and CASA's ``casatools`` loads its own casacore build;
one process never holds both.  The caller sets ``CASASITECONFIG`` to a site
configuration inside the test's temporary directory (measures from the
``casadata`` package, no auto-update, no logger), and ``--noconfig`` below
keeps CASA from reading a user configuration, so nothing is read from or
written to ``~/.casa``.

Requests (``{"op": ...}``):

``kref``     ``{"ms": path}`` -> the single-channel frequency CASA gives a
             ``K Jones`` table created against that MS (CASA's ``nu_K``).
``corrupt``  ``{"ms": path, "work": dir, "tables": [[viscal, values_npy,
             singlechan], ...]}`` -> copies the MS into ``work``, sets
             ``MODEL_DATA = DATA``, builds each caltable with
             ``calibrater.createcaltable`` and fills it with the table tool
             (one row per antenna, ``ANTENNA2 = -1``, one ``TIME`` at the
             observation midpoint), applies them with ``calibrater.setapply``
             + ``corrupt`` (``interp='nearest'``, no parallactic angle), and
             saves ``MODEL_DATA`` -- ``J_i V J_j^H`` with CASA's own Jones
             matrices -- as ``(row, chan, corr)``.
``read``     ``{"ms": path}`` -> ``DATA``, ``TIME``, ``ANTENNA1``,
             ``ANTENNA2`` as ``(row, chan, corr)``.

The result is written to ``request["out"]`` as an ``.npz`` file.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.argv.append("--noconfig")

import casatools  # noqa: E402


def _read(ms: str, column: str) -> dict[str, np.ndarray]:
    table = casatools.table()
    table.open(ms)
    out = {
        "data": np.transpose(table.getcol(column), (2, 1, 0)),
        "time": table.getcol("TIME"),
        "ant1": table.getcol("ANTENNA1"),
        "ant2": table.getcol("ANTENNA2"),
    }
    table.close()
    return out


def _make_caltable(
    ms: str, path: str, viscal: str, values: np.ndarray, singlechan: bool
):
    shutil.rmtree(path, ignore_errors=True)
    partype = "Float" if viscal.startswith("K") else "Complex"
    calibrater = casatools.calibrater()
    calibrater.open(ms, addcorr=False, addmodel=False)
    created = calibrater.createcaltable(path, partype, viscal, singlechan)
    calibrater.close()
    if not created:
        raise RuntimeError(f"createcaltable failed for {viscal}")
    table = casatools.table()
    table.open(ms)
    midpoint = float(np.mean(np.unique(table.getcol("TIME"))))
    table.close()
    table.open(path, nomodify=False)
    table.addrows(values.shape[0])
    column = "FPARAM" if partype == "Float" else "CPARAM"
    dtype = np.float64 if partype == "Float" else np.complex128
    for antenna in range(values.shape[0]):
        cell = np.asarray(values[antenna], dtype=dtype)
        table.putcell("TIME", antenna, midpoint)
        table.putcell("FIELD_ID", antenna, 0)
        table.putcell("SPECTRAL_WINDOW_ID", antenna, 0)
        table.putcell("ANTENNA1", antenna, antenna)
        table.putcell("ANTENNA2", antenna, -1)
        table.putcell("INTERVAL", antenna, 0.0)
        table.putcell("SCAN_NUMBER", antenna, -1)
        table.putcell("OBSERVATION_ID", antenna, 0)
        table.putcell(column, antenna, cell)
        table.putcell("PARAMERR", antenna, np.zeros(cell.shape))
        table.putcell("FLAG", antenna, np.zeros(cell.shape, dtype=bool))
        table.putcell("SNR", antenna, np.ones(cell.shape))
        table.putcell("WEIGHT", antenna, np.ones(cell.shape))
    table.flush()
    table.close()
    return path


def _kref(request: dict) -> dict[str, np.ndarray]:
    work = Path(request["work"])
    work.mkdir(parents=True, exist_ok=True)
    count = int(request["antennas"])
    path = _make_caltable(
        request["ms"], str(work / "kref.tab"), "K Jones", np.zeros((count, 2, 1)), True
    )
    table = casatools.table()
    table.open(f"{path}/SPECTRAL_WINDOW")
    frequency = float(table.getcol("CHAN_FREQ")[0, 0])
    table.close()
    return {"nu_k_hz": np.array(frequency)}


def _corrupt(request: dict) -> dict[str, np.ndarray]:
    work = Path(request["work"])
    work.mkdir(parents=True, exist_ok=True)
    ms = str(work / "corrupt.ms")
    shutil.rmtree(ms, ignore_errors=True)
    shutil.copytree(request["ms"], ms)
    # Opening with addmodel=True adds the MODEL_DATA column (what casatasks'
    # clearcal does), so casatasks is not needed.
    calibrater = casatools.calibrater()
    calibrater.open(ms, addcorr=False, addmodel=True)
    calibrater.close()
    data = _read(ms, "DATA")
    table = casatools.table()
    table.open(ms, nomodify=False)
    table.putcol(
        "MODEL_DATA", np.ascontiguousarray(np.transpose(data["data"], (2, 1, 0)))
    )
    table.flush()
    table.close()
    paths = [
        _make_caltable(ms, str(work / f"t{index}.tab"), viscal, np.load(values), single)
        for index, (viscal, values, single) in enumerate(request["tables"])
    ]
    calibrater = casatools.calibrater()
    calibrater.open(ms, addcorr=False, addmodel=False)
    for path in paths:
        calibrater.setapply(table=path, interp="nearest", calwt=False)
    calibrater.corrupt()
    calibrater.close()
    return _read(ms, "MODEL_DATA")


def main() -> None:
    request = json.loads(Path(sys.argv[1]).read_text())
    operation = {
        "kref": _kref,
        "corrupt": _corrupt,
        "read": lambda r: _read(r["ms"], "DATA"),
    }
    result = operation[request["op"]](request)
    np.savez(request["out"], **result)


if __name__ == "__main__":
    main()
