"""``execution.jax.device``: a document names the device the JAX backend uses.

Where the work ran is observed, not read from the backend's own report: in
queue row 16 a ``cpu`` backend in a CUDA build said ``cpu`` while computing on
the GPU. The observations are the devices of the arrays the solver hands to
``to_numpy`` (every cube passes through it) and, on a GPU, the CUDA allocator's
own ``num_allocs`` counter.

The ``gpu`` tests skip where JAX has no GPU and never fall back to a CPU run.
JAX reserves most of the device per process, so run them in one worker
(``-m gpu -n 1``) or with ``XLA_PYTHON_CLIENT_PREALLOCATE=false``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from click.testing import CliRunner

from radiosim.api import Simulator
from radiosim.backends import BackendNotAvailableError
from radiosim.io.config import (
    RadioSimConfig,
    collect_semantic_issues,
    load_config,
)
from radiosim.io.config_resolution import ConfigSemanticError, SimulationOverrides
from tests.fixtures.configs import (
    valid_config_mapping,
    visibility_section,
    with_receptor_frame,
    write_config_yaml,
)
from tests.unit.test_backends import test_backend_parity as parity

_REPOSITORY = Path(__file__).resolve().parents[3]


def _jax(device: str, device_index: int | None = None) -> dict[str, Any]:
    block: dict[str, Any] = {"device": device}
    if device_index is not None:
        block["device_index"] = device_index
    return {"backend": "jax", "jax": block}


def _codes(mapping: dict[str, Any]) -> set[str]:
    return {
        issue.code
        for issue in collect_semantic_issues(RadioSimConfig.model_validate(mapping))
    }


# =========================================================================
# Validation (pure: no JAX import, no device probe)
# =========================================================================


def test_a_jax_document_must_name_its_device(tmp_path: Path) -> None:
    mapping = valid_config_mapping(tmp_path, execution={"backend": "jax"})

    with pytest.raises(ConfigSemanticError) as raised:
        load_config(write_config_yaml(tmp_path, mapping))

    message = str(raised.value)
    assert "execution.jax" in message
    # Both readings are named: a strict device, or the runtime's own default.
    for reading in ("'cpu'", "'gpu'", "'tpu'", "'runtime_default'"):
        assert reading in message


@pytest.mark.parametrize("backend", ["numpy", "auto", "dask"])
def test_a_device_on_another_backend_is_refused_not_ignored(
    tmp_path: Path, backend: str
) -> None:
    execution: dict[str, Any] = {"backend": backend, "jax": {"device": "gpu"}}
    if backend == "dask":
        execution["dask"] = {"chunks": "whole_array"}

    assert "jax_block_forbidden" in _codes(
        valid_config_mapping(tmp_path, execution=execution)
    )


@pytest.mark.parametrize("device", ["cuda:0", "GPU", "default", 0, None])
def test_an_unknown_device_is_a_schema_error(tmp_path: Path, device: object) -> None:
    mapping = valid_config_mapping(
        tmp_path, execution={"backend": "jax", "jax": {"device": device}}
    )

    with pytest.raises(Exception, match="execution.jax.device"):
        load_config(write_config_yaml(tmp_path, mapping))


@pytest.mark.parametrize(
    ("device", "refused"),
    [("cpu", False), ("gpu", True), ("tpu", True), ("runtime_default", True)],
)
def test_mmode_takes_only_the_cpu_device(
    tmp_path: Path, device: str, refused: bool
) -> None:
    """m-mode computes on NumPy on the host; only ``cpu`` describes that."""
    mapping = valid_config_mapping(
        tmp_path, execution={**_jax(device), "simulator": "mmode"}
    )

    assert ("mmode_jax_device" in _codes(mapping)) is refused


def test_validation_and_auto_setup_never_import_jax(tmp_path: Path) -> None:
    """A ``gpu`` document validates without JAX; ``auto`` sets up without it."""
    gpu_document = write_config_yaml(
        tmp_path,
        valid_config_mapping(tmp_path, execution=_jax("gpu", 1)),
        name="gpu.yaml",
    )
    auto_document = write_config_yaml(
        tmp_path,
        valid_config_mapping(tmp_path, execution={"backend": "auto"}),
        name="auto.yaml",
    )
    script = (
        "import json, sys\n"
        "from radiosim.io.config import load_config\n"
        "from radiosim.api import Simulator\n"
        "load_config(sys.argv[1])\n"
        "after_validation = 'jax' in sys.modules\n"
        "simulator = Simulator.from_yaml(sys.argv[2]).setup()\n"
        "print('IMPORTS=' + json.dumps([after_validation, 'jax' in sys.modules,"
        " simulator._backend.name]))\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script, str(gpu_document), str(auto_document)],
        capture_output=True,
        text=True,
        cwd=_REPOSITORY,
        env={**os.environ, "PYTHONPATH": str(_REPOSITORY / "src")},
        check=True,
    )
    line = next(
        row for row in completed.stdout.splitlines() if row.startswith("IMPORTS=")
    )
    after_validation, after_auto_setup, auto_backend = json.loads(line[8:])

    assert after_validation is False
    assert after_auto_setup is False
    assert auto_backend.startswith("numpy")


@pytest.mark.parametrize(
    ("device", "device_index", "expected"),
    [
        ("cpu", None, {"device": "cpu"}),
        ("gpu", 0, {"device": "gpu", "device_index": 0}),
        ("gpu", 3, {"device": "gpu", "device_index": 3}),
        ("tpu", 1, {"device": "tpu", "device_index": 1}),
        ("runtime_default", None, {"device": "runtime_default"}),
    ],
)
def test_the_document_device_reaches_the_backend_factory(
    tmp_path: Path, device: str, device_index: int | None, expected: dict[str, Any]
) -> None:
    bundle = load_config(
        write_config_yaml(
            tmp_path,
            valid_config_mapping(tmp_path, execution=_jax(device, device_index)),
        )
    )

    assert bundle.runtime.execution.backend_options() == expected
    assert bundle.provenance.override_origins["execution.jax"] == "document"


def test_overrides_set_and_drop_the_jax_block(tmp_path: Path) -> None:
    numpy_document = write_config_yaml(
        tmp_path, valid_config_mapping(tmp_path), name="numpy.yaml"
    )
    jax_document = write_config_yaml(
        tmp_path,
        valid_config_mapping(tmp_path, execution=_jax("gpu", 1)),
        name="jax.yaml",
    )

    chosen = load_config(
        numpy_document,
        overrides=SimulationOverrides(
            backend="jax", jax_device="tpu", jax_device_index=2
        ),
    )
    dropped = load_config(jax_document, overrides=SimulationOverrides(backend="numpy"))

    assert chosen.runtime.execution.backend_options() == {
        "device": "tpu",
        "device_index": 2,
    }
    assert chosen.provenance.override_origins["execution.jax"] == "override"
    assert dropped.runtime.execution.jax is None
    assert dropped.runtime.execution.backend_options() == {}


# =========================================================================
# execution.jax.device_index
# =========================================================================


@pytest.mark.parametrize("device", ["gpu", "tpu"])
def test_gpu_and_tpu_require_a_device_index(tmp_path: Path, device: str) -> None:
    mapping = valid_config_mapping(tmp_path, execution=_jax(device))

    assert "jax_device_index_required" in _codes(mapping)
    with pytest.raises(ConfigSemanticError, match="execution.jax.device_index"):
        load_config(write_config_yaml(tmp_path, mapping))


@pytest.mark.parametrize("device", ["cpu", "runtime_default"])
def test_cpu_and_runtime_default_refuse_a_device_index(
    tmp_path: Path, device: str
) -> None:
    mapping = valid_config_mapping(tmp_path, execution=_jax(device, 0))

    assert "jax_device_index_forbidden" in _codes(mapping)


@pytest.mark.parametrize("device", ["gpu", "tpu"])
def test_an_indexed_device_passes_validation(tmp_path: Path, device: str) -> None:
    mapping = valid_config_mapping(tmp_path, execution=_jax(device, 0))

    assert not {
        "jax_device_index_required",
        "jax_device_index_forbidden",
    } & _codes(mapping)


@pytest.mark.parametrize("device_index", [-1, "1", 1.0, True])
def test_a_malformed_device_index_is_a_schema_error(
    tmp_path: Path, device_index: object
) -> None:
    mapping = valid_config_mapping(
        tmp_path,
        execution={
            "backend": "jax",
            "jax": {"device": "gpu", "device_index": device_index},
        },
    )

    with pytest.raises(Exception, match="device_index"):
        load_config(write_config_yaml(tmp_path, mapping))


@pytest.mark.parametrize("backend", ["numpy", "auto"])
def test_a_device_index_on_another_backend_is_refused(
    tmp_path: Path, backend: str
) -> None:
    execution = {"backend": backend, "jax": {"device": "gpu", "device_index": 0}}

    assert "jax_block_forbidden" in _codes(
        valid_config_mapping(tmp_path, execution=execution)
    )


@pytest.mark.parametrize(("device", "device_index"), [("gpu", 0), ("cpu", 0)])
def test_mmode_refuses_a_device_index(
    tmp_path: Path, device: str, device_index: int
) -> None:
    """m-mode takes only ``cpu``, and ``cpu`` takes no index."""
    codes = _codes(
        valid_config_mapping(
            tmp_path,
            execution={**_jax(device, device_index), "simulator": "mmode"},
        )
    )

    assert codes & {"mmode_jax_device", "jax_device_index_forbidden"}


def test_an_index_override_alone_replaces_the_documents_index(tmp_path: Path) -> None:
    document = write_config_yaml(
        tmp_path, valid_config_mapping(tmp_path, execution=_jax("gpu", 0))
    )

    bundle = load_config(document, overrides=SimulationOverrides(jax_device_index=1))

    assert bundle.runtime.execution.backend_options() == {
        "device": "gpu",
        "device_index": 1,
    }
    assert bundle.provenance.override_origins["execution.jax"] == "override"


def test_a_device_override_does_not_inherit_the_documents_index(
    tmp_path: Path,
) -> None:
    """The index the document gave its own GPU says nothing about a TPU."""
    document = write_config_yaml(
        tmp_path, valid_config_mapping(tmp_path, execution=_jax("gpu", 1))
    )

    with pytest.raises(ConfigSemanticError, match="device_index"):
        load_config(document, overrides=SimulationOverrides(jax_device="tpu"))


def test_an_index_override_without_a_jax_block_is_refused(tmp_path: Path) -> None:
    from radiosim.io.config_resolution import ConfigOverrideError

    document = write_config_yaml(tmp_path, valid_config_mapping(tmp_path))

    with pytest.raises(ConfigOverrideError, match="--jax-device"):
        load_config(document, overrides=SimulationOverrides(jax_device_index=0))


def test_an_absent_device_index_stays_out_of_the_dump(tmp_path: Path) -> None:
    """A ``cpu`` document echoes exactly the block it had before the field existed."""
    cpu = RadioSimConfig.model_validate(
        valid_config_mapping(tmp_path, execution=_jax("cpu"))
    )
    gpu = RadioSimConfig.model_validate(
        valid_config_mapping(tmp_path, execution=_jax("gpu", 2))
    )

    assert cpu.model_dump(mode="json")["execution"]["jax"] == {"device": "cpu"}
    assert gpu.model_dump(mode="json")["execution"]["jax"] == {
        "device": "gpu",
        "device_index": 2,
    }


def _fake_gpus(monkeypatch: pytest.MonkeyPatch, ids: list[int]) -> None:
    """Replace the JAX module the backend reads with one reporting these GPUs."""
    import types

    import radiosim.backends as backend_module
    import radiosim.backends.jax_backend as module

    class FakeConfig:
        @staticmethod
        def update(name: str, enabled: bool) -> None:
            pass

    gpus = [
        types.SimpleNamespace(platform="gpu", id=i, device_kind="Fake", process_index=0)
        for i in ids
    ]
    fake = types.SimpleNamespace(
        config=FakeConfig(),
        devices=lambda kind=None: list(gpus) if kind == "gpu" else [],
        process_index=lambda: 0,
    )
    monkeypatch.setattr(backend_module, "JAX_AVAILABLE", True)
    monkeypatch.setattr(module, "jax", fake)
    monkeypatch.setattr(module, "jnp", types.SimpleNamespace())
    monkeypatch.setattr(module, "_load_jax", lambda: True)


def test_an_index_the_machine_lacks_refuses_the_run_at_setup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mocked two-GPU machine: id 5 is refused at setup, never moved to 0 or 1."""
    _fake_gpus(monkeypatch, [0, 1])
    seen = _spy_on_cube_devices(monkeypatch)
    simulator = Simulator.from_mapping(
        _polarized_mapping(tmp_path, _jax("gpu", 5), "point_sources"),
        base_dir=tmp_path,
    )

    with pytest.raises(BackendNotAvailableError, match=r"id 5.*\[0, 1\]"):
        simulator.setup()
    assert seen == []
    assert simulator.result is None


def test_the_cli_index_option_reaches_the_document(tmp_path: Path) -> None:
    """``--jax-device-index`` without a device kind to index is refused."""
    from radiosim.cli.main import cli

    config_path = write_config_yaml(tmp_path, valid_config_mapping(tmp_path))
    outcome = CliRunner().invoke(
        cli, ["--config", str(config_path), "--jax-device-index", "0"]
    )

    assert outcome.exit_code != 0
    assert "--jax-device" in outcome.output


def test_the_cli_refuses_a_negative_index(tmp_path: Path) -> None:
    from radiosim.cli.main import cli

    config_path = write_config_yaml(tmp_path, valid_config_mapping(tmp_path))
    outcome = CliRunner().invoke(
        cli,
        [
            "--config",
            str(config_path),
            "--backend",
            "jax",
            "--jax-device",
            "gpu",
            "--jax-device-index",
            "-1",
        ],
    )

    assert outcome.exit_code == 2
    assert "--jax-device-index" in outcome.output


def test_a_document_without_jax_echoes_no_jax_key(tmp_path: Path) -> None:
    """The absent block stays out of every dump, so other runs keep their digests."""
    config = RadioSimConfig.model_validate(valid_config_mapping(tmp_path))

    assert "jax" not in config.model_dump(mode="json")["execution"]
    assert "jax" not in config.execution.model_dump(mode="json")


# =========================================================================
# End to end: where the work ran
# =========================================================================


def _spy_on_cube_devices(monkeypatch: pytest.MonkeyPatch) -> list[set[str]]:
    """Record the device strings of every array a JAX backend hands to the host."""
    import radiosim.backends.jax_backend as module

    seen: list[set[str]] = []
    original = module.JAXBackend.to_numpy

    def spy(self: Any, arr: Any) -> np.ndarray:
        devices = getattr(arr, "devices", None)
        if devices is not None:
            seen.append({str(device) for device in devices()})
        return original(self, arr)

    monkeypatch.setattr(module.JAXBackend, "to_numpy", spy)
    return seen


def _polarized_mapping(root: Path, execution: dict[str, Any], sky: str) -> dict:
    root.mkdir(parents=True, exist_ok=True)
    source: dict[str, Any] = {
        "kind": "test_sources",
        "representation": sky,
        "num_sources": 30,
        "seed": 17,
        "polarization_fraction": 0.3,
        "polarization_angle_deg": 20.0,
        "stokes_v_fraction": 0.05,
    }
    if sky == "healpix_map":
        source["nside"] = 8
    return with_receptor_frame(
        valid_config_mapping(
            root,
            sky_sources=[source],
            visibility=visibility_section(sky),
            execution={**execution, "precision": {"preset": "double"}},
            jones={
                "value_convention": "casa_disk",
                "G": {"amplitude_error": 0.02},
                "X": {"reference_frequency_hz": 0.0, "phase_rad": 0.35},
            },
        )
    )


def _run(root: Path, execution: dict[str, Any], sky: str = "point_sources") -> Any:
    mapping = _polarized_mapping(root, execution, sky)
    return Simulator.from_mapping(mapping, base_dir=root).run(progress=False)


def test_a_cpu_document_computes_on_the_cpu_and_names_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import jax

    cpu = jax.devices("cpu")[0]
    seen = _spy_on_cube_devices(monkeypatch)

    reference = _run(tmp_path / "numpy", {"backend": "numpy"})
    candidate = _run(tmp_path / "jax", _jax("cpu"))

    assert seen and all(devices == {str(cpu)} for devices in seen)
    assert candidate.backend.requested_backend == "jax"
    assert candidate.backend.actual_backend == f"jax-cpu-{cpu}"
    assert candidate.backend.device_kind == "cpu"
    assert candidate.scientific_sha256 != ""
    parity.assert_within_section_13_5(
        np.asarray(reference.visibilities), np.asarray(candidate.visibilities)
    )


def test_runtime_default_names_the_device_the_runtime_chose(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import jax

    default = jax.devices()[0]
    seen = _spy_on_cube_devices(monkeypatch)

    result = _run(tmp_path, _jax("runtime_default"))

    assert seen and all(devices == {str(default)} for devices in seen)
    assert result.backend.actual_backend.startswith(f"jax-{default.platform}-{default}")
    assert result.backend.device_kind == default.platform


def _platform_devices(platform: str) -> list[Any]:
    import jax

    try:
        return list(jax.devices(platform))
    except RuntimeError:
        return []


@pytest.mark.parametrize("device", ["gpu", "tpu"])
def test_an_absent_device_refuses_the_run_at_setup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, device: str
) -> None:
    """Strict: no fallback to the CPU, and nothing is computed."""
    if _platform_devices(device):
        pytest.skip(f"this process has a {device}")
    seen = _spy_on_cube_devices(monkeypatch)
    simulator = Simulator.from_mapping(
        _polarized_mapping(tmp_path, _jax(device, 0), "point_sources"),
        base_dir=tmp_path,
    )

    with pytest.raises(BackendNotAvailableError, match=device):
        simulator.setup()
    assert seen == []
    assert simulator.result is None


# =========================================================================
# Real GPU
# =========================================================================


@pytest.fixture
def gpu_device() -> Any:
    devices = _platform_devices("gpu")
    if not devices:
        pytest.skip("JAX has no GPU device in this process")
    return devices[0]


def _gpu_name(gpu_device: Any) -> str:
    return f"jax-gpu-{gpu_device}[{gpu_device.device_kind}]"


@pytest.mark.gpu
@pytest.mark.parametrize("device", ["gpu", "runtime_default"])
@pytest.mark.parametrize("sky", ["point_sources", "healpix_map"])
def test_a_gpu_document_computes_on_the_gpu_and_names_it(
    gpu_device: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    device: str,
    sky: str,
) -> None:
    """``runtime_default`` is the GPU too, because the CUDA build defaults to it."""
    reference = _run(tmp_path / "numpy", {"backend": "numpy"}, sky)
    seen = _spy_on_cube_devices(monkeypatch)
    before = gpu_device.memory_stats()["num_allocs"]

    candidate = _run(
        tmp_path / "jax",
        _jax(device, gpu_device.id if device == "gpu" else None),
        sky,
    )

    assert gpu_device.memory_stats()["num_allocs"] > before
    assert seen and all(devices == {str(gpu_device)} for devices in seen)
    assert candidate.backend.actual_backend == _gpu_name(gpu_device)
    assert candidate.backend.device_kind == "gpu"
    assert candidate.backend.compilation_used is True
    parity.assert_within_section_13_5(
        np.asarray(reference.visibilities), np.asarray(candidate.visibilities)
    )


@pytest.mark.gpu
def test_a_cpu_document_leaves_the_gpu_alone(
    gpu_device: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _spy_on_cube_devices(monkeypatch)
    before = gpu_device.memory_stats()["num_allocs"]

    result = _run(tmp_path, _jax("cpu"))

    assert gpu_device.memory_stats()["num_allocs"] == before
    assert seen and all(devices == {"cpu:0"} for devices in seen)
    assert result.backend.actual_backend == "jax-cpu-cpu:0"


@pytest.mark.gpu
def test_the_cli_runs_on_the_gpu_and_the_file_names_it(
    gpu_device: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``radiosim --config ... --backend jax --jax-device gpu`` to an HDF5 file."""
    from radiosim.cli.main import cli
    from radiosim.io.hdf5 import load_result_hdf5

    mapping = _polarized_mapping(tmp_path, {"backend": "numpy"}, "point_sources")
    mapping["workflow"].update(save_results=True, run_subdir=None)
    config_path = write_config_yaml(tmp_path, mapping)
    seen = _spy_on_cube_devices(monkeypatch)
    before = gpu_device.memory_stats()["num_allocs"]

    outcome = CliRunner().invoke(
        cli,
        [
            "--config",
            str(config_path),
            "--backend",
            "jax",
            "--jax-device",
            "gpu",
            "--jax-device-index",
            str(gpu_device.id),
        ],
    )

    assert outcome.exit_code == 0, outcome.output
    assert gpu_device.memory_stats()["num_allocs"] > before
    assert seen and all(devices == {str(gpu_device)} for devices in seen)
    (written,) = sorted((tmp_path / "output").rglob("*.h5"))
    backend = load_result_hdf5(written).backend_snapshot
    assert backend["requested_backend"] == "jax"
    assert backend["actual_backend"] == _gpu_name(gpu_device)
    assert backend["device_kind"] == "gpu"
