"""Where the JAX backend computes, on a virtual second device and on a real GPU.

JAX runs an operation whose operands are all uncommitted on the process default
device, wherever the operands are stored. ``JAXBackend`` used to create
uncommitted arrays, so ``get_backend("jax", device="cpu")`` in a CUDA build put
its inputs on the CPU, computed on the GPU and reported ``device_kind: cpu``.

The first half needs no accelerator: XLA can split the host into two CPU
devices, and a backend bound to the second one must not compute on the first.
The ``gpu`` half skips where JAX has no GPU and never falls back to a CPU run.
Its oracle is a NumPy-backend run of the same inputs. JAX reserves most of the
device per process, so run this half in one worker (``-m gpu -n 1``) or set
``XLA_PYTHON_CLIENT_PREALLOCATE=false``.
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

from radiosim.api import Simulator
from radiosim.backends import BackendNotAvailableError, get_backend
from tests.fixtures.configs import (
    valid_config_mapping,
    visibility_section,
    with_receptor_frame,
)
from tests.unit.test_backends import test_backend_parity as parity

_SECOND_DEVICE_SCRIPT = """
import json, pathlib, sys
import jax
from radiosim.backends import get_backend
from tests.unit.test_backends import test_backend_parity as parity

first, second = jax.devices("cpu")
backend = get_backend("jax", device="cpu")
backend.device = second
parity._backend = lambda name: backend
seen = []

def record(arr):
    return sorted(device.id for device in arr.devices())

import radiosim.backends.jax_backend as module
to_numpy = module.JAXBackend.to_numpy
def spy(self, arr):
    seen.append(record(arr))
    return to_numpy(self, arr)
module.JAXBackend.to_numpy = spy

value = backend.asarray([[1.0, 2.0], [3.0, 4.0]])
operations = {
    "sum": record(value + value),
    "matmul": record(backend.matmul(value, value)),
    "exp": record(backend.exp(value)),
    "stack": record(backend.stack([value, value])),
    "compiled": record(backend.compile(lambda x: x @ x)(value)),
    "zeros": record(backend.zeros((2,)) + 1.0),
    "batch_eye": record(backend.batch_eye((3,), 2)),
    "xp.array": record(backend.xp.array([1.0]) * 2.0),
}
root = pathlib.Path(sys.argv[1])
for index, name in enumerate(sorted(parity.WORKLOADS)):
    directory = root / str(index)
    directory.mkdir()
    parity.WORKLOADS[name]("jax", directory)
print("PLACEMENT=" + json.dumps({"second": second.id, "ops": operations, "solves": seen}))
"""


def test_a_backend_computes_on_its_own_device_not_on_the_default_one(tmp_path) -> None:
    """Every operation and every parity solve stays on the second device."""
    repository = Path(__file__).resolve().parents[3]
    completed = subprocess.run(
        [sys.executable, "-c", _SECOND_DEVICE_SCRIPT, str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
        env={
            **os.environ,
            "JAX_PLATFORMS": "cpu",
            "XLA_FLAGS": "--xla_force_host_platform_device_count=2",
            "PYTHONPATH": os.pathsep.join([str(repository / "src"), str(repository)]),
        },
    )
    assert completed.returncode == 0, completed.stderr
    line = completed.stdout.splitlines()[-1]
    report = json.loads(line.removeprefix("PLACEMENT="))

    own = [report["second"]]
    assert own != [0]
    assert report["ops"] == dict.fromkeys(report["ops"], own)
    assert len(report["solves"]) >= len(parity.WORKLOADS)
    assert all(devices == own for devices in report["solves"])


@pytest.mark.parametrize(
    ("function", "arguments"),
    [
        ("arange", (3,)),
        ("array", ([1.0],)),
        ("asarray", ([1.0],)),
        ("empty", ((2,),)),
        ("eye", (2,)),
        ("full", ((2,), 1.0)),
        ("identity", (2,)),
        ("linspace", (0.0, 1.0, 3)),
        ("ones", ((2,),)),
        ("zeros", ((2,),)),
    ],
)
def test_the_namespace_commits_what_it_creates(function: str, arguments: Any) -> None:
    import jax.numpy as jnp

    backend = get_backend("jax", device="cpu")
    created = getattr(backend.xp, function)(*arguments)
    expected = getattr(jnp, function)(*arguments)

    assert created.committed
    assert created.devices() == {backend.device}
    assert created.dtype == expected.dtype
    if function != "empty":
        np.testing.assert_array_equal(np.asarray(created), np.asarray(expected))


def test_a_cpu_device_reports_no_device_memory_figures() -> None:
    """Absent counters stay absent; they are not reported as zero."""
    info = get_backend("jax", device="cpu").memory_info()
    assert not [key for key in info if key.startswith("device_")]


# =========================================================================
# Real GPU
# =========================================================================


def _gpu_devices() -> list[Any]:
    import jax

    try:
        return list(jax.devices("gpu"))
    except RuntimeError:
        return []


@pytest.fixture
def gpu_device() -> Any:
    """The JAX GPU, or a skip where this process has none."""
    devices = _gpu_devices()
    if not devices:
        pytest.skip("JAX has no GPU device in this process")
    return devices[0]


def test_a_gpu_request_without_a_gpu_is_refused() -> None:
    if _gpu_devices():
        pytest.skip("this process has a GPU")
    with pytest.raises(BackendNotAvailableError):
        get_backend("gpu", device_index=0)
    with pytest.raises(BackendNotAvailableError):
        get_backend("jax", device="gpu", device_index=0)


@pytest.mark.gpu
@pytest.mark.parametrize("workload", sorted(parity.WORKLOADS))
def test_gpu_solves_match_numpy(
    gpu_device, tmp_path, monkeypatch, workload: str
) -> None:
    """Every parity workload, solved on the GPU, within the CPU tolerance."""
    reference_dir, gpu_dir = tmp_path / "numpy", tmp_path / "gpu"
    reference_dir.mkdir()
    gpu_dir.mkdir()
    reference = parity.WORKLOADS[workload]("numpy", reference_dir)

    backend = get_backend("gpu", device_index=gpu_device.id)
    assert backend.device == gpu_device
    assert backend.device_kind == "gpu"
    cubes: list[Any] = []
    to_numpy = backend.to_numpy

    def spy(arr: Any) -> np.ndarray:
        cubes.append(arr.devices())
        return to_numpy(arr)

    monkeypatch.setattr(backend, "to_numpy", spy)
    monkeypatch.setattr(parity, "_backend", lambda name: backend)
    candidate = parity.WORKLOADS[workload]("gpu", gpu_dir)

    assert cubes
    assert all(devices == {gpu_device} for devices in cubes)
    assert backend.compiled_calls > 0
    assert candidate.dtype == np.complex128
    parity.assert_within_section_13_5(reference, candidate)


@pytest.mark.gpu
def test_a_cpu_request_leaves_the_gpu_alone(gpu_device, tmp_path, monkeypatch) -> None:
    """The GPU allocator's own counter does not move during a ``cpu`` solve."""
    backend = get_backend("jax", device="cpu")
    monkeypatch.setattr(parity, "_backend", lambda name: backend)
    before = gpu_device.memory_stats()["num_allocs"]
    for index, name in enumerate(sorted(parity.WORKLOADS)):
        directory = tmp_path / str(index)
        directory.mkdir()
        parity.WORKLOADS[name]("jax", directory)
    assert gpu_device.memory_stats()["num_allocs"] == before


@pytest.mark.gpu
@pytest.mark.parametrize("other_batch", [1, 1000])
def test_a_complex64_product_keeps_float32_precision(
    gpu_device, other_batch: int
) -> None:
    """XLA may compute a float32 product in TF32, whose mantissa has 10 bits.

    The shapes are the Jones chain's: a batch of directions times one matrix,
    and times one matrix per direction. The oracle is the same product in
    ``complex128`` on the host.
    """
    rng = np.random.default_rng(16)

    def draw(batch: int) -> np.ndarray:
        values = rng.normal(size=(batch, 2, 2)) + 1j * rng.normal(size=(batch, 2, 2))
        return values.astype(np.complex64)

    left, right = draw(1000), draw(other_batch)
    exact = np.matmul(left.astype(np.complex128), right.astype(np.complex128))
    backend = get_backend("gpu", device_index=gpu_device.id, precision="single")
    assert backend.device == gpu_device
    for a, b, expected in (
        (left, right, exact),
        (
            right,
            left,
            np.matmul(right.astype(np.complex128), left.astype(np.complex128)),
        ),
    ):
        product = backend.matmul(backend.asarray(a), backend.asarray(b))
        assert product.dtype == np.complex64
        error = np.abs(backend.to_numpy(product) - expected).max()
        assert error < 1e-6 * np.abs(expected).max()


@pytest.mark.gpu
def test_gpu_memory_info_counts_the_backends_own_arrays(gpu_device) -> None:
    """Measured by releasing the array, not by allocating it.

    ``device_bytes_in_use`` is shared by every array in the process. Reading
    it before and after an allocation fails whenever an earlier test's arrays
    are collected between the two readings (seen once on the RTX 3090:
    ``8388608 - 63488 >= 8388608``). Deleting the held array instead can only
    be joined by other releases, which make the drop larger, never smaller.
    """
    backend = get_backend("gpu", device_index=gpu_device.id)
    held = backend.synchronize(backend.zeros((1024, 1024)))
    nbytes = held.nbytes
    info = backend.memory_info()

    assert info["device_bytes_in_use"] >= nbytes
    assert info["device_peak_bytes_in_use"] >= info["device_bytes_in_use"]
    assert info["device_bytes_limit"] > info["device_peak_bytes_in_use"]

    held.delete()
    released = backend.memory_info()["device_bytes_in_use"]
    assert info["device_bytes_in_use"] - released >= nbytes


@pytest.mark.gpu
@pytest.mark.parametrize("sky", ["point_sources", "healpix_map"])
def test_the_public_path_runs_on_the_gpu_and_says_so(
    gpu_device, tmp_path, sky: str
) -> None:
    """A document naming ``execution.jax.device: gpu`` computes there.

    A polarized sky with an optional Jones chain, through ``Simulator.run()``.
    """

    def run(backend: str) -> Any:
        root = tmp_path / backend
        root.mkdir()
        source: dict[str, Any] = {
            "kind": "test_sources",
            "representation": sky,
            "num_sources": 40,
            "seed": 5,
            "polarization_fraction": 0.3,
            "polarization_angle_deg": 20.0,
            "stokes_v_fraction": 0.05,
        }
        if sky == "healpix_map":
            source["nside"] = 8
        config = with_receptor_frame(
            valid_config_mapping(
                root,
                sky_sources=[source],
                visibility=visibility_section(sky),
                execution={
                    "backend": backend,
                    **(
                        {"jax": {"device": "gpu", "device_index": gpu_device.id}}
                        if backend == "jax"
                        else {}
                    ),
                    "precision": {"preset": "double"},
                },
                jones={
                    "value_convention": "casa_disk",
                    "G": {"amplitude_error": 0.02},
                    "X": {"reference_frequency_hz": 0.0, "phase_rad": 0.35},
                    "Q": {"bandwidth_smearing": True, "time_smearing": True},
                },
            )
        )
        return Simulator.from_mapping(config, base_dir=root).run(progress=False)

    reference, candidate = run("numpy"), run("jax")

    assert candidate.backend.device_kind == "gpu"
    assert candidate.backend.compilation_used is True
    parity.assert_within_section_13_5(
        np.asarray(reference.visibilities), np.asarray(candidate.visibilities)
    )
