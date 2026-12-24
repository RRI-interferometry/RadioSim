"""Saved results verify against the RadioSim version that wrote them.

``provenance_sha256`` binds the producer RadioSim version.  A reader that
recomputed it from the version installed *at read time* made every saved file
unreadable after any upgrade.  These tests write a real result through the
public ``Simulator.run`` / ``Simulator.save`` path, then read it back with the
installed version (and, separately, every installed dependency version)
replaced, and check that

* the read succeeds, round-trips the arrays bit for bit, and reports the
  producer version that wrote the file;
* tampering with the recorded producer version, or with a scientific field, is
  still detected;
* an unknown future format version is still refused, with a message that names
  the upgrade remedy;
* the summary JSON records the producer version its ``provenance_sha256``
  binds, so that digest is recomputable from the document alone (checked with
  an independent re-implementation of the documented digest recipe); and
* the UVFITS HISTORY reports the producer, not the reader.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import warnings
from pathlib import Path

import h5py
import numpy as np
import pytest

import radiosim
import radiosim.__about__ as about_module
import radiosim.core.result as result_module
import radiosim.io.hdf5 as hdf5_module
import radiosim.io.standard_visibility as standard_module
from radiosim.api.simulator import Simulator
from radiosim.io.hdf5 import SCHEMA_VERSION, load_result_hdf5
from radiosim.io.result_errors import (
    ResultProducerVersionWarning,
    UnsafeResultInputError,
    UnsupportedSchemaVersionError,
)
from radiosim.io.result_format import ResultFormat
from radiosim.io.summary_json import write_result_summary_json
from tests.support.uvfits_choices import uvfits_choices_for
from tests.unit.test_core.test_result import _mapping, _oracle_json

#: Recorded before any test patches anything: the version the producer run
#: actually records.
PRODUCER_VERSION = importlib.metadata.version("pyradiosim")
_REAL_METADATA_VERSION = importlib.metadata.version


def _install(monkeypatch, radiosim_version, *, dependency_version=None):
    """Make the *installed* RadioSim (and optionally every dependency) differ.

    Every route by which RadioSim code can learn an installed version is
    replaced: ``importlib.metadata.version`` itself, the names modules bound
    from it at import time, ``radiosim.__version__``, and -- when
    ``dependency_version`` is given -- ``numpy.__version__`` and the metadata
    version of every other distribution (``astropy-iers-data``, ``pyuvdata``,
    ``astropy``, ``h5py`` ...).
    """

    def fake_version(distribution_name):
        if distribution_name.lower() == "pyradiosim":
            return radiosim_version
        if dependency_version is not None:
            return dependency_version
        return _REAL_METADATA_VERSION(distribution_name)

    monkeypatch.setattr(importlib.metadata, "version", fake_version)
    for module in (result_module, hdf5_module, standard_module):
        monkeypatch.setattr(module, "version", fake_version, raising=False)
    monkeypatch.setattr(about_module, "__version__", radiosim_version)
    monkeypatch.setattr(radiosim, "__version__", radiosim_version)
    if dependency_version is not None:
        monkeypatch.setattr(np, "__version__", dependency_version)


@pytest.fixture(scope="module")
def saved(tmp_path_factory):
    """One real run, saved as HDF5 and as summary JSON, under the real version."""
    directory = tmp_path_factory.mktemp("cross-version")
    simulator = Simulator.from_mapping(_mapping(directory), base_dir=directory)
    result = simulator.run(progress=False)
    hdf5_path = simulator.save(directory / "result.h5")
    summary_path = simulator.save(
        directory / "result.summary.json",
        format=ResultFormat.SUMMARY_JSON,
    )
    return result, hdf5_path, summary_path


def _copy(path: Path, tmp_path: Path, name: str) -> Path:
    target = tmp_path / name
    target.write_bytes(path.read_bytes())
    return target


def _set_root_text(handle, name: str, value: str) -> None:
    """Rewrite a root attribute in the exact fixed-width UTF-8 form RadioSim uses."""
    encoded = value.encode("utf-8")
    del handle.attrs[name]
    handle.attrs.create(
        name,
        np.bytes_(encoded),
        shape=(),
        dtype=h5py.string_dtype(encoding="utf-8", length=len(encoded)),
    )


def _raw_hdf5_arrays(path: Path) -> dict[str, np.ndarray]:
    """Read the stored science arrays with h5py alone, bypassing the reader."""
    names = (
        "data/visibilities",
        "data/flags",
        "data/weights",
        "coordinates/time/utc_jd1",
        "coordinates/time/utc_jd2",
        "coordinates/frequency/center_hz",
        "coordinates/frequency/channel_width_hz",
    )
    with h5py.File(path, "r") as handle:
        return {name: np.array(handle[name][()]) for name in names}


# ---------------------------------------------------------------------------
# (a) a different installed RadioSim reads the file
# ---------------------------------------------------------------------------


def test_the_file_records_the_producer_version_of_the_real_run(saved):
    result, hdf5_path, summary_path = saved

    assert result.radiosim_version == PRODUCER_VERSION
    with h5py.File(hdf5_path, "r") as handle:
        recorded = handle.attrs["radiosim_version"]
    recorded = recorded.decode("utf-8") if isinstance(recorded, bytes) else recorded
    assert recorded == PRODUCER_VERSION
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["result"]["radiosim_version"] == PRODUCER_VERSION


@pytest.mark.parametrize("installed", ["0.4.1", "9.9.9"])
def test_hdf5_reads_bit_identically_under_a_different_installed_radiosim(
    saved,
    tmp_path,
    monkeypatch,
    installed,
):
    result, hdf5_path, _summary = saved
    path = _copy(hdf5_path, tmp_path, "result.h5")
    raw = _raw_hdf5_arrays(path)
    _install(monkeypatch, installed)
    assert importlib.metadata.version("pyradiosim") == installed

    with pytest.warns(ResultProducerVersionWarning) as record:
        loaded = load_result_hdf5(path)

    # The producer, not the reader, is what the loaded result reports.
    assert loaded.radiosim_version == PRODUCER_VERSION
    assert loaded.radiosim_version != installed
    warning = record[0].message
    assert warning.producer_version == PRODUCER_VERSION
    assert warning.installed_version == installed
    # Both digests verify and equal the producer's own.
    assert loaded.scientific_sha256 == result.scientific_sha256
    assert loaded.provenance_sha256 == result.provenance_sha256
    # Bit-identical round trip, checked against the producer's in-memory arrays
    # and against an h5py-only read of the stored datasets.
    for name, loaded_array, live_array in (
        ("data/visibilities", loaded.visibilities, result.visibilities),
        ("data/flags", loaded.flags, result.flags),
        ("data/weights", loaded.weights, result.weights),
        (
            "coordinates/time/utc_jd1",
            loaded.time_grid.utc_jd1,
            result.time_grid.utc_jd1,
        ),
        (
            "coordinates/time/utc_jd2",
            loaded.time_grid.utc_jd2,
            result.time_grid.utc_jd2,
        ),
        (
            "coordinates/frequency/center_hz",
            loaded.frequencies_hz,
            result.frequencies_hz,
        ),
        (
            "coordinates/frequency/channel_width_hz",
            loaded.channel_widths_hz,
            result.channel_widths_hz,
        ),
    ):
        assert loaded_array.dtype == live_array.dtype, name
        assert loaded_array.shape == live_array.shape, name
        assert loaded_array.tobytes() == live_array.tobytes(), name
        assert np.array_equal(raw[name].astype(live_array.dtype), loaded_array), name
    assert loaded.history == result.history
    assert loaded.correlations == result.correlations


def test_hdf5_reads_when_every_installed_dependency_version_differs(
    saved,
    tmp_path,
    monkeypatch,
):
    """Library versions recorded in provenance verify from the stored values.

    The ``rime`` solver record carries ``iers_package_version`` and the backend
    record carries ``numpy_version``; both are bound by ``provenance_sha256``.
    """
    result, hdf5_path, _summary = saved
    path = _copy(hdf5_path, tmp_path, "result.h5")
    stored_solver = dict(result.solver.to_snapshot())
    assert "iers_package_version" in stored_solver
    _install(monkeypatch, "9.9.9", dependency_version="99.0.0")
    assert importlib.metadata.version("astropy-iers-data") == "99.0.0"
    assert importlib.metadata.version("pyuvdata") == "99.0.0"
    assert np.__version__ == "99.0.0"

    with pytest.warns(ResultProducerVersionWarning):
        loaded = load_result_hdf5(path)

    assert loaded.provenance_sha256 == result.provenance_sha256
    assert (
        loaded.solver_snapshot["iers_package_version"]
        == (stored_solver["iers_package_version"])
    )
    assert loaded.solver_snapshot["iers_package_version"] != "99.0.0"
    assert loaded.visibilities.tobytes() == result.visibilities.tobytes()


def test_a_same_version_read_emits_no_producer_warning(saved, tmp_path):
    result, hdf5_path, _summary = saved
    path = _copy(hdf5_path, tmp_path, "result.h5")

    with warnings.catch_warnings():
        warnings.simplefilter("error", ResultProducerVersionWarning)
        loaded = load_result_hdf5(path)

    assert loaded.radiosim_version == PRODUCER_VERSION
    assert loaded.provenance_sha256 == result.provenance_sha256


# ---------------------------------------------------------------------------
# (b) tampering is still detected
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("forged", ["0.4.1", "9.9.9"])
def test_editing_the_recorded_producer_version_is_rejected(
    saved,
    tmp_path,
    monkeypatch,
    forged,
):
    """A forged producer version fails even when it matches the installed one."""
    _result, hdf5_path, _summary = saved
    path = _copy(hdf5_path, tmp_path, "forged-version.h5")
    with h5py.File(path, "r+") as handle:
        _set_root_text(handle, "radiosim_version", forged)
    _install(monkeypatch, forged)

    with pytest.raises(UnsafeResultInputError, match="fingerprint validation"):
        load_result_hdf5(path)


@pytest.mark.parametrize(
    "forged",
    ["-0.4.0", " 0.4.0", "0.4.0\n", "0.4.0 evil", "../0.4.0", "x" * 129],
    ids=["leading-dash", "leading-space", "newline", "space", "path", "too-long"],
)
def test_a_malformed_recorded_producer_version_is_rejected(saved, tmp_path, forged):
    _result, hdf5_path, _summary = saved
    path = _copy(hdf5_path, tmp_path, "malformed-version.h5")
    with h5py.File(path, "r+") as handle:
        _set_root_text(handle, "radiosim_version", forged)

    with pytest.raises(UnsafeResultInputError):
        load_result_hdf5(path)


def test_editing_one_scientific_sample_is_rejected_under_a_new_version(
    saved,
    tmp_path,
    monkeypatch,
):
    _result, hdf5_path, _summary = saved
    path = _copy(hdf5_path, tmp_path, "forged-sample.h5")
    with h5py.File(path, "r+") as handle:
        dataset = handle["data/visibilities"]
        sample = dataset[0, 0, 0, 0]
        dataset[0, 0, 0, 0] = sample + (1.0 + 0.0j)
    _install(monkeypatch, "0.4.1")

    with pytest.raises(UnsafeResultInputError, match="fingerprint validation") as info:
        load_result_hdf5(path)
    assert "scientific fingerprint mismatch" in str(info.value.__cause__)


def test_editing_a_provenance_record_is_rejected_under_a_new_version(
    saved,
    tmp_path,
    monkeypatch,
):
    """A same-width edit of the stored history still breaks ``provenance_sha256``."""
    _result, hdf5_path, _summary = saved
    path = _copy(hdf5_path, tmp_path, "forged-history.h5")
    with h5py.File(path, "r+") as handle:
        dataset = handle["provenance/history_json"]
        original = bytes(dataset[()])
        assert b"canonical visibility simulation" in original
        forged = original.replace(
            b"canonical visibility simulation",
            b"Canonical visibility simulation",
            1,
        )
        assert len(forged) == len(original) and forged != original
        dataset[()] = np.bytes_(forged)
    _install(monkeypatch, "0.4.1")

    with pytest.raises(UnsafeResultInputError) as info:
        load_result_hdf5(path)
    assert "provenance fingerprint mismatch" in str(info.value.__cause__)


# ---------------------------------------------------------------------------
# (c) the format version, not the producer version, is the compatibility key
# ---------------------------------------------------------------------------


def test_the_error_names_the_format_the_hdf5_reader_implements():
    assert UnsupportedSchemaVersionError.SUPPORTED_VERSION == SCHEMA_VERSION


@pytest.mark.parametrize("future", ["8.0.1", "8.1.0", "9.0.0", "999.0.0"])
def test_an_unknown_future_format_is_rejected_with_an_upgrade_message(
    saved,
    tmp_path,
    future,
):
    _result, hdf5_path, _summary = saved
    path = _copy(hdf5_path, tmp_path, "future-format.h5")
    with h5py.File(path, "r+") as handle:
        _set_root_text(handle, "schema_version", future)

    with pytest.raises(UnsupportedSchemaVersionError) as info:
        load_result_hdf5(path)
    message = str(info.value)
    assert future in message
    assert "newer RadioSim" in message
    assert "Upgrade RadioSim" in message
    assert "re-run" not in message.lower()


@pytest.mark.parametrize(
    "old",
    ["6.0.0", "5.0.0", "4.0.0", "3.0.0", "2.0.0", "1.0.0", "4", "banana", "7.0.\u00b2"],
)
def test_an_older_or_unparseable_format_keeps_the_rerun_guidance(
    saved,
    tmp_path,
    old,
):
    _result, hdf5_path, _summary = saved
    path = _copy(hdf5_path, tmp_path, "older-format.h5")
    with h5py.File(path, "r+") as handle:
        _set_root_text(handle, "schema_version", old)

    with pytest.raises(UnsupportedSchemaVersionError) as info:
        load_result_hdf5(path)
    message = str(info.value)
    assert "re-run the simulation" in message
    assert "newer RadioSim" not in message


# ---------------------------------------------------------------------------
# summary JSON: the producer version makes the digest checkable from the file
# ---------------------------------------------------------------------------


def _summary_provenance_digest(document: dict) -> str:
    """Recompute ``provenance_sha256`` from a summary document alone.

    An independent re-implementation of the documented digest recipe
    (length-prefixed tag, compact sorted UTF-8 JSON, SHA-256): it reads only
    the summary, not any RadioSim object.
    """
    digest = hashlib.sha256()
    for tag, value in (
        ("scientific_sha256", document["result"]["scientific_sha256"]),
        ("backend", document["backend"]),
        ("resolved_config", document["resolved_config"]),
        ("configuration_provenance", document["configuration_provenance"]),
        ("package_version", document["result"]["radiosim_version"]),
        ("history", document["history"]),
    ):
        _oracle_json(digest, tag, value)
    if "iers_package_version" in document["solver"]:
        _oracle_json(
            digest,
            "solver_provenance",
            {"iers_package_version": document["solver"]["iers_package_version"]},
        )
    _oracle_json(digest, "earth_orientation", document["earth_orientation"])
    return digest.hexdigest()


def test_the_summary_provenance_digest_is_recomputable_from_the_document(saved):
    _result, _hdf5, summary_path = saved
    document = json.loads(summary_path.read_text(encoding="utf-8"))

    assert document["schema"] == {
        "name": "radiosim.result-summary",
        "version": "1.5.0",
    }
    assert (
        _summary_provenance_digest(document)
        == (document["result"]["provenance_sha256"])
    )


@pytest.mark.parametrize("forged", ["0.4.1", "9.9.9"])
def test_a_forged_summary_producer_version_breaks_its_digest(saved, forged):
    _result, _hdf5, summary_path = saved
    document = json.loads(summary_path.read_text(encoding="utf-8"))
    document["result"]["radiosim_version"] = forged

    assert (
        _summary_provenance_digest(document)
        != (document["result"]["provenance_sha256"])
    )


def test_a_summary_written_later_records_the_producer_not_the_writer(
    saved,
    tmp_path,
    monkeypatch,
):
    result, _hdf5, _summary = saved
    _install(monkeypatch, "9.9.9")

    target = write_result_summary_json(result, tmp_path / "later", overwrite=False)
    document = json.loads(target.read_text(encoding="utf-8"))

    assert document["result"]["radiosim_version"] == PRODUCER_VERSION
    assert document["result"]["provenance_sha256"] == result.provenance_sha256
    assert _summary_provenance_digest(document) == result.provenance_sha256


def test_an_hdf5_saved_later_records_the_producer_not_the_writer(
    saved,
    tmp_path,
    monkeypatch,
):
    """The writer stores the result's version, so its read-back stays valid."""
    result, _hdf5, _summary = saved
    _install(monkeypatch, "9.9.9")

    path = hdf5_module.write_result_hdf5(result, tmp_path / "later.h5")
    with h5py.File(path, "r") as handle:
        recorded = handle.attrs["radiosim_version"]
    recorded = recorded.decode("utf-8") if isinstance(recorded, bytes) else recorded

    assert recorded == PRODUCER_VERSION
    with pytest.warns(ResultProducerVersionWarning):
        loaded = load_result_hdf5(path)
    assert loaded.provenance_sha256 == result.provenance_sha256


# ---------------------------------------------------------------------------
# standard formats: the HISTORY names the producer
# ---------------------------------------------------------------------------


def test_uvfits_history_reports_the_producer_and_reads_under_a_new_version(
    saved,
    tmp_path,
    monkeypatch,
):
    pytest.importorskip("pyuvdata")
    from radiosim.io.uvfits import read_uvfits, write_uvfits

    result, _hdf5, _summary = saved
    _install(monkeypatch, "9.9.9")
    target = write_uvfits(
        result, tmp_path / "later.uvfits", **uvfits_choices_for(result)
    )
    _install(monkeypatch, "0.4.1")

    data = read_uvfits(target)

    assert f"radiosim_version={PRODUCER_VERSION}" in data.history
    assert "radiosim_version=9.9.9" not in data.history
    assert "radiosim_version=0.4.1" not in data.history
    assert data.source_provenance_sha256 == result.provenance_sha256
    assert data.source_scientific_sha256 == result.scientific_sha256


def test_the_producer_warning_survives_a_process_boundary():
    import pickle

    warning = ResultProducerVersionWarning(
        producer_version="0.4.0",
        installed_version="0.4.1",
    )
    copied = pickle.loads(pickle.dumps(warning))

    assert type(copied) is ResultProducerVersionWarning
    assert issubclass(ResultProducerVersionWarning, UserWarning)
    assert (copied.producer_version, copied.installed_version) == ("0.4.0", "0.4.1")
    assert str(copied) == str(warning)
