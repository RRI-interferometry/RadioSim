"""An ``extended`` run gives the same fingerprint and file bytes every time (row X1).

Two defects made it differ on x86-64, where ``np.longdouble`` is the x87 80-bit
format in a 16-byte slot:

* the six padding bytes of every value held leftovers that entered
  ``scientific_sha256`` and every byte written from the cube, and
* the ``float128`` analytic beam changed mpmath's process-wide precision, so
  two solver workers lowered it under each other and one of them evaluated its
  Bessel functions at binary64 precision.

The test runs where ``np.longdouble`` has padding (a measured property, not the
platform name); elsewhere there is no ``float128`` result to check.  Each run
uses the same working directory, because ``provenance_sha256`` binds paths.

The only file format that holds a ``complex256`` result is the summary JSON,
and it records each run's wall-clock timings (``performance``) and its run id,
which differ by design; every other byte of it must be the same.
"""

from __future__ import annotations

import contextlib
import io
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from radiosim import Simulator
from radiosim.core.long_double import LONG_DOUBLE_PADDING_BYTES, has_long_double_padding
from radiosim.io.summary_json import write_result_summary_json
from tests.fixtures.configs import (
    frame_section,
    valid_config_mapping,
    visibility_section,
)

pytestmark = pytest.mark.skipif(
    not has_long_double_padding(),
    reason="this platform's np.longdouble has no padding bytes",
)

_ANTENNAS = (
    "Name Number BeamID E N U Diameter\n"
    "ANT0 0 0 0.0 0.0 0.0 14.0\n"
    "ANT1 1 0 14.0 0.0 0.5 14.0\n"
    "ANT2 2 1 0.0 20.0 1.0 12.0\n"
    "ANT3 3 1 30.0 -10.0 2.0 12.0\n"
)


def _sources(sky: str) -> list[dict[str, Any]]:
    def source(representation: str) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "kind": "test_sources",
            "representation": representation,
            "distribution": "uniform",
            "seed": 7,
            "polarization_fraction": 0.3,
            "stokes_v_fraction": 0.1,
        }
        if representation == "healpix_map":
            entry["nside"] = 4
        else:
            entry["num_sources"] = 8
        return entry

    if sky == "hybrid":
        return [source("point_sources"), source("healpix_map")]
    return [source(sky)]


def _mapping(work: Path, *, sky: str, workers: int) -> dict[str, Any]:
    overrides: dict[str, Any] = {
        "obs_time": {
            "start_time": "2025-01-01T00:00:00",
            "duration_seconds": 4 * 600.0,
            "time_step_seconds": 600.0,
            "exposure_rule": "full_cadence",
        }
    }
    if sky == "hybrid":
        overrides["sky_model"] = {"mixed_model_policy": "allow"}
    mapping = valid_config_mapping(
        work,
        sky_sources=_sources(sky),
        visibility=visibility_section(sky),
        execution={
            "backend": "numpy",
            "solver": {"workers": workers},
            "precision": {"preset": "extended"},
        },
        **overrides,
    )
    layout = work / "antennas4.txt"
    layout.write_text(_ANTENNAS)
    mapping["instrument"]["source"]["path"] = str(layout)
    mapping["receptors"] = frame_section("az_za")
    return mapping


def _without_run_records(document: bytes) -> object:
    """The summary without the two records that differ between runs by design."""
    parsed = json.loads(document)
    del parsed["performance"]
    removed = 0
    stack: list[object] = [parsed]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            if "run_id" in node:
                del node["run_id"]
                removed += 1
            stack.extend(node.values())
        elif isinstance(node, list):
            stack.extend(node)
    assert removed == 1
    return parsed


def _run_and_write(work: Path, *, sky: str, workers: int) -> tuple[Any, bytes]:
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    with contextlib.redirect_stdout(io.StringIO()):
        simulator = Simulator.from_mapping(
            _mapping(work, sky=sky, workers=workers), base_dir=work
        )
        simulator.setup()
        result = simulator.run(progress=False)
    target = work / "result.summary.json"
    write_result_summary_json(result, target)
    return result, target.read_bytes()


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("sky", ["point_sources", "healpix_map", "hybrid"])
def test_two_extended_runs_give_identical_fingerprints_and_files(
    tmp_path: Path, sky: str, workers: int
) -> None:
    work = tmp_path / "work"
    first, first_file = _run_and_write(work, sky=sky, workers=workers)
    second, second_file = _run_and_write(work, sky=sky, workers=workers)

    assert first.visibilities.dtype == np.dtype(np.clongdouble)
    itemsize = np.dtype(np.longdouble).itemsize
    slots = np.asarray(first.visibilities).view(np.uint8).reshape(-1, itemsize)
    assert not slots[:, list(LONG_DOUBLE_PADDING_BYTES)].any()
    assert first.visibilities.tobytes() == second.visibilities.tobytes()
    assert first.scientific_sha256 == second.scientific_sha256
    assert first.provenance_sha256 == second.provenance_sha256
    assert _without_run_records(first_file) == _without_run_records(second_file)
