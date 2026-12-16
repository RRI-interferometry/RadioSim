"""What enters ``scientific_sha256`` and what only the provenance digest binds.

Queue row 69 and owner item A7 (2026-12-14):

* ``receptor_sha256`` hashes what each receptor is, not which rule chose it, so
  an override that restates the default keeps it and the scientific digest;
* ``scientifically_equal`` ignores the backend, as ``scientific_sha256`` does;
* an m-mode run's gate record, with the document's ``deficit_tolerance``, is
  provenance: two tolerances that both pass give one scientific digest.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from radiosim import Simulator
from tests.fixtures.configs import backend_execution, valid_config_mapping
from tests.unit.test_core.test_mmode_receptor_frames import mmode_mapping


def _run(mapping: dict[str, Any], root: Path) -> Any:
    root.mkdir(parents=True, exist_ok=True)
    return Simulator.from_mapping(mapping, base_dir=root).run(progress=False)


def test_an_override_that_restates_the_default_keeps_the_scientific_digest(
    tmp_path: Path,
) -> None:
    plain = valid_config_mapping(tmp_path)
    restated = copy.deepcopy(plain)
    restated["receptors"] = {
        **restated.get("receptors", {}),
        "default": {"basis": "linear"},
        "overrides": [{"antenna": {"kind": "number", "number": 1}, "basis": "linear"}],
    }
    plain["receptors"] = {**plain.get("receptors", {}), "default": {"basis": "linear"}}

    first = _run(plain, tmp_path)
    second = _run(restated, tmp_path)

    assert np.array_equal(first.visibilities, second.visibilities)
    sources = {
        row.source.value for row in second.receptors.receptor_by_antenna.values()
    }
    assert len(sources) == 2  # the rule that chose each receptor differs ...
    assert (
        first.receptors.provenance.receptor_sha256
        == second.receptors.provenance.receptor_sha256
    )  # ... and is not part of what the receptors are.
    assert first.scientific_sha256 == second.scientific_sha256
    assert first.provenance_sha256 != second.provenance_sha256


def test_bit_identical_results_from_two_backends_are_scientifically_equal(
    tmp_path: Path,
) -> None:
    results = [
        _run(
            valid_config_mapping(tmp_path, execution=backend_execution(name)),
            tmp_path,
        )
        for name in ("numpy", "dask")
    ]

    assert np.array_equal(results[0].visibilities, results[1].visibilities)
    assert results[0].scientific_sha256 == results[1].scientific_sha256
    assert results[0].scientifically_equal(results[1])
    assert results[0].provenance_sha256 != results[1].provenance_sha256


@pytest.mark.slow
def test_the_gate_tolerance_is_provenance_not_science(tmp_path: Path) -> None:
    results = []
    for name, tolerance in (("recorded", "recorded_only"), ("loose", 0.5)):
        mapping = mmode_mapping(tmp_path / name, polarized=False)
        mapping["execution"]["mmode"]["deficit_tolerance"] = tolerance
        results.append(_run(mapping, tmp_path / name))

    recorded, loose = results
    assert recorded.solver.direct_gate.deficit_tolerance is None
    assert loose.solver.direct_gate.deficit_tolerance == 0.5
    assert np.array_equal(recorded.visibilities, loose.visibilities)
    assert recorded.scientific_sha256 == loose.scientific_sha256
    assert recorded.provenance_sha256 != loose.provenance_sha256
