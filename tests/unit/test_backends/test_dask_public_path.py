"""The public Dask path: ``execution.backend: dask`` computes on Dask arrays.

Before queue row 12 the public ``dask`` backend ran plain NumPy: the backend
used Dask arrays only with ``use_dask_arrays=True`` and nothing in the package
set it. These tests run the public ``Simulator`` path and check three things:

- Dask arrays reach the solver (a spy on ``DaskBackend.asarray`` counts them);
- the chunking choice is required, refused on another backend, reachable from
  the document, the overrides and the CLI, and named in result provenance;
- the cube is bit-identical to the NumPy backend under ``whole_array`` and a
  4096-byte limit on point, HEALPix and hybrid skies, polarized and not, with
  and without a ``jones:`` block. The oracle is a NumPy-backend run of the
  same document. A 64-byte limit splits the source sums into chunks; that case
  is checked against a stated bound, not for identity.
"""

from __future__ import annotations

import itertools
from pathlib import Path
from typing import Any

import dask.array as da
import numpy as np
import pytest

from radiosim.api import Simulator
from radiosim.backends.dask_backend import DaskBackend
from radiosim.io.config import DaskExecutionConfig
from radiosim.io.config_resolution import (
    ConfigSchemaError,
    ConfigSemanticError,
    ConfigurationSource,
    SimulationOverrides,
    resolve_config,
)
from tests.fixtures.configs import (
    hybrid_config_mapping,
    valid_config_mapping,
    visibility_section,
    with_receptor_frame,
)

_POLARIZATION = {
    "polarization_fraction": 0.3,
    "polarization_angle_deg": 20.0,
    "stokes_v_fraction": 0.05,
}
#: Every chain term without a sky-geometry rule, plus both Hadamard terms. The
#: complex ``D`` and ``X`` on a polarized sky are the case that once broke
#: identity through a split matrix axis.
_JONES = {
    "value_convention": "casa_disk",
    "G": {"amplitude_error": 0.02},
    "B": {"model": {"kind": "polynomial", "coefficients": [1.0, 0.0, -0.05]}},
    "D": {"d_terms": {"kind": "explicit", "d0": [0.02, 0.0], "d1": [0.0, 0.02]}},
    "X": {"reference_frequency_hz": 0.0, "phase_rad": 0.35},
    "Rc": {"amplitude": 0.02, "cable_delay_s": 1.5e-7},
    "Kd": {"reference_frequency_hz": 0.0, "delay_s": 2.0e-9},
    # Hermitian positive semidefinite on the autocorrelations, a general closure
    # error on the cross-baseline.
    "M": {
        "matrix": [[[1.04, 0.0], [0.98, 0.02]], [[0.98, -0.02], [0.96, 0.0]]],
        "per_baseline": [
            {
                "antennas": [0, 1],
                "matrix": [[[1.04, 0.0], [0.98, 0.02]], [[1.01, -0.03], [0.96, 0.0]]],
            }
        ],
    },
    "Q": {
        "bandwidth_smearing": True,
        "time_smearing": False,
        "bandwidth_delay_terms": ["Kd"],
    },
}


#: The same inventory with delays that differ between the feeds and all of them
#: in ``Q``, so the channel average is one factor per product of two feeds.
_FEED_DELAY_JONES = {
    **_JONES,
    "X": {"reference_frequency_hz": 0.0, "phase_rad": 0.35, "delay_s": 2.0e-7},
    "Kd": {
        "reference_frequency_hz": 0.0,
        "delay_s": 2.0e-9,
        "per_antenna": [{"antenna": 1, "feed": 0, "delay_s": 3.0e-7}],
    },
    "Q": {**_JONES["Q"], "bandwidth_delay_terms": ["Rc", "Kd", "X"]},
}


def _mapping(
    tmp_path: Path, sky: str, polarized: bool, jones: bool | dict[str, Any]
) -> dict:
    if sky == "hybrid":
        mapping = hybrid_config_mapping(tmp_path)
    else:
        mapping = valid_config_mapping(tmp_path)
        if sky == "healpix":
            mapping["sky_model"]["sources"] = [
                {
                    "kind": "test_sources",
                    "representation": "healpix_map",
                    "nside": 8,
                    "num_sources": 40,
                    "seed": 3,
                }
            ]
            mapping["visibility"].update(visibility_section("healpix_map"))
        else:
            mapping["sky_model"]["sources"][0]["num_sources"] = 40
    if polarized:
        for source in mapping["sky_model"]["sources"]:
            source.update(_POLARIZATION)
        mapping = with_receptor_frame(mapping)
    if jones:
        mapping["jones"] = _JONES if jones is True else jones
    return mapping


def _run(
    tmp_path: Path,
    sky: str,
    polarized: bool,
    jones: bool | dict[str, Any],
    chunks: object | None,
) -> Any:
    tmp_path.mkdir(parents=True, exist_ok=True)
    mapping = _mapping(tmp_path, sky, polarized, jones)
    if chunks is None:
        mapping["execution"]["backend"] = "numpy"
    else:
        mapping["execution"]["backend"] = "dask"
        mapping["execution"]["dask"] = {"chunks": chunks}
    return Simulator.from_mapping(mapping, base_dir=tmp_path).run()


@pytest.fixture
def dask_array_count(monkeypatch) -> list[int]:
    """Count the Dask arrays ``DaskBackend.asarray`` hands to its callers."""
    counter = [0]
    original = DaskBackend.asarray

    def spy(self, arr, dtype=None):
        out = original(self, arr, dtype)
        counter[0] += isinstance(out, da.Array)
        return out

    monkeypatch.setattr(DaskBackend, "asarray", spy)
    return counter


_CASES = list(
    itertools.product(["point", "healpix", "hybrid"], [False, True], [False, True])
)


def _case_id(case: tuple[str, bool, bool]) -> str:
    sky, polarized, jones = case
    return f"{sky}-{'pol' if polarized else 'unpol'}-{'jones' if jones else 'nojones'}"


@pytest.mark.parametrize("chunks", ["whole_array", 4096])
@pytest.mark.parametrize("case", _CASES, ids=_case_id)
def test_public_dask_run_uses_dask_arrays_and_is_bit_identical_to_numpy(
    tmp_path: Path,
    dask_array_count: list[int],
    case: tuple[str, bool, bool],
    chunks: object,
) -> None:
    sky, polarized, jones = case
    reference = _run(tmp_path / "numpy", sky, polarized, jones, None)
    candidate = _run(tmp_path / "dask", sky, polarized, jones, chunks)

    # Before row 12 this was 0: every array the solver got was NumPy.
    assert dask_array_count[0] > 0
    label = "whole_array" if chunks == "whole_array" else f"max_chunk_bytes={chunks}"
    assert candidate.backend.actual_backend == f"dask-cpu[{label}]"
    assert candidate.backend.requested_backend == "dask"
    assert float(np.max(np.abs(reference.visibilities))) > 0.0
    assert candidate.visibilities.dtype == reference.visibilities.dtype
    assert np.array_equal(candidate.visibilities, reference.visibilities)
    # The backend is not science: the scientific fingerprint does not move.
    assert candidate.scientific_sha256 == reference.scientific_sha256


@pytest.mark.parametrize("chunks", ["whole_array", 4096])
@pytest.mark.parametrize("sky", ["point", "healpix", "hybrid"])
def test_the_per_feed_smearing_is_bit_identical_on_dask(
    tmp_path: Path, sky: str, chunks: object
) -> None:
    reference = _run(tmp_path / "numpy", sky, True, _FEED_DELAY_JONES, None)
    candidate = _run(tmp_path / "dask", sky, True, _FEED_DELAY_JONES, chunks)
    unsmeared = _run(
        tmp_path / "centre",
        sky,
        True,
        {
            **_FEED_DELAY_JONES,
            "Q": {**_JONES["Q"], "bandwidth_delay_terms": []},
        },
        None,
    )

    assert np.array_equal(candidate.visibilities, reference.visibilities)
    assert candidate.scientific_sha256 == reference.scientific_sha256
    # The listed delays changed the run, and its fingerprint.
    scale = float(np.max(np.abs(unsmeared.visibilities)))
    moved = float(np.max(np.abs(reference.visibilities - unsmeared.visibilities)))
    assert moved > 1e-4 * scale
    assert reference.scientific_sha256 != unsmeared.scientific_sha256


@pytest.mark.parametrize("case", _CASES, ids=_case_id)
def test_small_chunks_stay_within_a_few_ulps_of_numpy(
    tmp_path: Path, case: tuple[str, bool, bool]
) -> None:
    """64-byte chunks split the source sums; measured up to 2.3e-16 relative."""
    sky, polarized, jones = case
    reference = _run(tmp_path / "numpy", sky, polarized, jones, None).visibilities
    candidate = _run(tmp_path / "dask", sky, polarized, jones, 64).visibilities

    scale = float(np.max(np.abs(reference)))
    assert float(np.max(np.abs(candidate - reference))) <= 4e-15 * scale


def _resolve(tmp_path: Path, mapping: dict, overrides=None):
    return resolve_config(
        mapping,
        source=ConfigurationSource.for_mapping(
            base_dir=tmp_path, invocation_dir=tmp_path
        ),
        overrides=overrides,
    )


def test_backend_dask_without_its_block_is_refused(tmp_path: Path) -> None:
    mapping = valid_config_mapping(tmp_path, execution={"backend": "dask"})

    with pytest.raises(ConfigSemanticError) as info:
        _resolve(tmp_path, mapping)
    assert [issue.code for issue in info.value.issues] == ["dask_block_required"]


def test_the_block_on_another_backend_is_refused(tmp_path: Path) -> None:
    mapping = valid_config_mapping(
        tmp_path, execution={"backend": "numpy", "dask": {"chunks": "whole_array"}}
    )

    with pytest.raises(ConfigSemanticError) as info:
        _resolve(tmp_path, mapping)
    assert [issue.code for issue in info.value.issues] == ["dask_block_forbidden"]


@pytest.mark.parametrize("chunks", [0, -4, True, "auto", 1.5, None])
def test_invalid_chunks_are_schema_errors(tmp_path: Path, chunks: object) -> None:
    mapping = valid_config_mapping(
        tmp_path, execution={"backend": "dask", "dask": {"chunks": chunks}}
    )

    with pytest.raises(ConfigSchemaError):
        _resolve(tmp_path, mapping)


@pytest.mark.parametrize("chunks", ["whole_array", 1, 1048576])
def test_the_block_resolves_into_backend_options_and_the_echo(
    tmp_path: Path, chunks: object
) -> None:
    mapping = valid_config_mapping(
        tmp_path, execution={"backend": "dask", "dask": {"chunks": chunks}}
    )

    runtime = _resolve(tmp_path, mapping).runtime

    assert runtime.execution.dask == DaskExecutionConfig(chunks=chunks)
    assert runtime.execution.backend_options() == {"chunks": chunks}
    assert runtime.to_json_safe()["execution"]["dask"] == {"chunks": chunks}


def test_a_numpy_document_has_no_dask_key_anywhere(tmp_path: Path) -> None:
    """An absent block stays out of the dump and the echo (digest stability)."""
    bundle = _resolve(tmp_path, valid_config_mapping(tmp_path))

    assert bundle.runtime.execution.backend_options() == {}
    assert "dask" not in bundle.runtime.to_json_safe()["execution"]
    assert "execution.dask" not in bundle.provenance.override_origins


def test_overrides_set_drop_and_require_the_block(tmp_path: Path) -> None:
    numpy_doc = valid_config_mapping(tmp_path, execution={"backend": "numpy"})
    dask_doc = valid_config_mapping(
        tmp_path, execution={"backend": "dask", "dask": {"chunks": "whole_array"}}
    )

    switched = _resolve(
        tmp_path,
        numpy_doc,
        SimulationOverrides(backend="dask", dask_chunks=4096),
    ).runtime.execution
    assert switched.backend_options() == {"chunks": 4096}

    dropped = _resolve(tmp_path, dask_doc, SimulationOverrides(backend="numpy"))
    assert dropped.runtime.execution.dask is None
    assert dropped.provenance.override_origins["execution.dask"] == "override"

    with pytest.raises(ConfigSemanticError, match="dask_block_required|execution.dask"):
        _resolve(tmp_path, numpy_doc, SimulationOverrides(backend="dask"))
