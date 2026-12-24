"""Backend-resolution tests."""

from __future__ import annotations

import subprocess
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

import radiosim.backends as backend_module
import radiosim.backends.jax_backend as jax_backend_module
from radiosim.backends import NumPyBackend, get_backend, list_backends
from radiosim.backends.base import BackendNotAvailableError, JAXDeviceRequiredError
from radiosim.backends.jax_backend import JAXBackend


def test_auto_is_deterministic_numpy_without_importing_jax() -> None:
    """The default path is selection, not implicit accelerator discovery."""
    code = """
import sys
from radiosim.backends import NumPyBackend, get_backend

assert "jax" not in sys.modules
assert "jaxlib" not in sys.modules
backend = get_backend("auto")
assert isinstance(backend, NumPyBackend)
assert backend.name == "numpy-cpu"
assert "jax" not in sys.modules
assert "jaxlib" not in sys.modules
"""
    completed = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr or completed.stdout


def test_auto_ignores_installed_jax_and_never_constructs_it(monkeypatch) -> None:
    class ForbiddenBackend:
        def __init__(self, *args, **kwargs):
            pytest.fail("auto constructed an optional JAX backend")

    monkeypatch.setattr(backend_module, "JAX_AVAILABLE", True)
    monkeypatch.setattr(backend_module, "JAXBackend", ForbiddenBackend)

    assert isinstance(get_backend("auto"), NumPyBackend)


@pytest.mark.parametrize("name", ["jax"])
@pytest.mark.parametrize("kwargs", [{}, {"device": None}])
def test_bare_jax_request_is_refused_and_names_the_four_readings(
    monkeypatch, name, kwargs
) -> None:
    class ForbiddenBackend:
        def __init__(self, *args, **kwargs):
            pytest.fail("a JAX request without a device constructed a backend")

    monkeypatch.setattr(backend_module, "JAX_AVAILABLE", True)
    monkeypatch.setattr(backend_module, "JAXBackend", ForbiddenBackend)

    with pytest.raises(JAXDeviceRequiredError) as exc_info:
        get_backend(name, **kwargs)

    message = str(exc_info.value)
    for reading in ("'cpu'", "'gpu'", "'tpu'", "'runtime_default'"):
        assert reading in message
    assert isinstance(exc_info.value, ValueError)


def test_bare_jax_request_is_refused_before_jax_availability(monkeypatch) -> None:
    """The request shape is checked first, so the refusal is machine-independent."""
    monkeypatch.setattr(backend_module, "JAX_AVAILABLE", False)

    with pytest.raises(JAXDeviceRequiredError):
        get_backend("jax")


def test_runtime_default_must_be_asked_for_by_name(monkeypatch) -> None:
    observed: list[object] = []

    class BackendSpy:
        def __init__(self, *, device, device_index, precision):
            observed.append((device, device_index, precision))

    monkeypatch.setattr(backend_module, "JAX_AVAILABLE", True)
    monkeypatch.setattr(backend_module, "JAXBackend", BackendSpy)

    result = get_backend("jax", device="runtime_default")

    assert isinstance(result, BackendSpy)
    assert observed[0][:2] == ("runtime_default", None)


@pytest.mark.parametrize(
    ("name", "kwargs", "match"),
    [
        ("jax", {"device": "gpu"}, "requires device_index"),
        ("jax", {"device": "tpu"}, "requires device_index"),
        ("gpu", {}, "requires device_index"),
        ("tpu", {}, "requires device_index"),
        ("jax", {"device": "cpu", "device_index": 0}, "only valid with"),
        ("jax", {"device": "runtime_default", "device_index": 0}, "only valid with"),
        ("jax", {"device": "gpu", "device_index": -1}, "non-negative"),
        ("jax", {"device": "gpu", "device_index": True}, "non-negative"),
        ("jax", {"device": "cuda"}, "Unknown JAX device"),
        ("gpu", {"device": "cpu", "device_index": 0}, "already names the device"),
    ],
)
def test_device_index_rules_are_refused_before_construction(
    monkeypatch, name, kwargs, match
) -> None:
    class ForbiddenBackend:
        def __init__(self, *args, **kwargs):
            pytest.fail("a malformed JAX device request constructed a backend")

    monkeypatch.setattr(backend_module, "JAX_AVAILABLE", True)
    monkeypatch.setattr(backend_module, "JAXBackend", ForbiddenBackend)

    with pytest.raises(JAXDeviceRequiredError, match=match):
        get_backend(name, **kwargs)


@pytest.mark.parametrize(("name", "kwargs"), [("gpu", {}), ("jax", {"device": "gpu"})])
def test_device_index_reaches_the_backend(monkeypatch, name, kwargs) -> None:
    observed: list[object] = []

    class BackendSpy:
        def __init__(self, *, device, device_index, precision):
            observed.append((device, device_index))

    monkeypatch.setattr(backend_module, "JAX_AVAILABLE", True)
    monkeypatch.setattr(backend_module, "JAXBackend", BackendSpy)

    get_backend(name, device_index=3, **kwargs)

    assert observed == [("gpu", 3)]


class _StandInRuntimeError(RuntimeError):
    """The stand-in runtime's ``jax.errors.JaxRuntimeError``."""


def _compiling_runtime() -> dict[str, object]:
    """Fields a stand-in ``jax`` needs so its GPU passes the construction probe.

    The probe puts a 2x2 array on the device and runs two compiled functions;
    here they run eagerly on NumPy, as a GPU that compiles would run them.
    """
    return {
        "errors": SimpleNamespace(JaxRuntimeError=_StandInRuntimeError),
        "device_put": lambda array, _device: array,
        "jit": lambda function: function,
        "block_until_ready": lambda value: value,
    }


def _fake_multi_device_jax(monkeypatch, devices_by_kind, process_index=0):
    calls: list[tuple[object, ...]] = []

    class FakeConfig:
        @staticmethod
        def update(name: str, enabled: bool) -> None:
            assert (name, enabled) == ("jax_enable_x64", True)

    def devices(*args):
        calls.append(args)
        return list(devices_by_kind[args[0] if args else "default"])

    fake_jax = SimpleNamespace(
        config=FakeConfig(),
        devices=devices,
        process_index=lambda: process_index,
        **_compiling_runtime(),
    )
    monkeypatch.setattr(jax_backend_module, "jax", fake_jax)
    monkeypatch.setattr(jax_backend_module, "jnp", SimpleNamespace(sin=np.sin))
    monkeypatch.setattr(jax_backend_module, "_load_jax", lambda: True)
    return calls


class _FakeDevice(SimpleNamespace):
    def __str__(self) -> str:
        return f"{self.prefix}:{self.id}"


def _gpu(device_id, kind, process_index=0):
    return _FakeDevice(
        platform="gpu",
        id=device_id,
        prefix="cuda",
        device_kind=kind,
        process_index=process_index,
    )


@pytest.mark.parametrize("device_index", [0, 1, 2])
def test_device_index_selects_that_gpu_and_names_it(monkeypatch, device_index) -> None:
    """Mocked three-GPU machine with two GPU types: the index picks one by JAX id."""
    gpus = [
        _gpu(0, "NVIDIA GeForce RTX 3090"),
        _gpu(1, "NVIDIA RTX A4000"),
        _gpu(2, "NVIDIA GeForce RTX 3090"),
    ]
    calls = _fake_multi_device_jax(monkeypatch, {"gpu": gpus})

    backend = JAXBackend(device="gpu", device_index=device_index)

    assert backend.device is gpus[device_index]
    assert calls == [("gpu",)]
    assert backend.name == (
        f"jax-gpu-cuda:{device_index}[{gpus[device_index].device_kind}]"
    )


def test_device_index_matches_the_jax_id_not_the_list_position(monkeypatch) -> None:
    gpus = [_gpu(3, "A"), _gpu(1, "B")]
    _fake_multi_device_jax(monkeypatch, {"gpu": gpus})

    assert JAXBackend(device="gpu", device_index=1).device is gpus[1]
    assert JAXBackend(device="gpu", device_index=3).device is gpus[0]


def test_absent_device_index_is_refused_never_replaced(monkeypatch) -> None:
    _fake_multi_device_jax(monkeypatch, {"gpu": [_gpu(0, "A"), _gpu(1, "B")]})

    with pytest.raises(BackendNotAvailableError, match=r"id 2.*\[0, 1\]"):
        JAXBackend(device="gpu", device_index=2)


def test_device_index_of_another_process_is_refused(monkeypatch) -> None:
    _fake_multi_device_jax(
        monkeypatch, {"gpu": [_gpu(0, "A"), _gpu(1, "B", process_index=1)]}
    )

    with pytest.raises(BackendNotAvailableError, match="process 1"):
        JAXBackend(device="gpu", device_index=1)


def test_duplicate_device_ids_are_refused(monkeypatch) -> None:
    _fake_multi_device_jax(monkeypatch, {"gpu": [_gpu(0, "A"), _gpu(0, "B")]})

    with pytest.raises(BackendNotAvailableError, match="does not name one device"):
        JAXBackend(device="gpu", device_index=0)


def test_tpu_device_index_selects_that_core(monkeypatch) -> None:
    cores = [
        _FakeDevice(platform="tpu", id=i, prefix="TPU", device_kind="TPU v4")
        for i in range(4)
    ]
    _fake_multi_device_jax(monkeypatch, {"tpu": cores})

    backend = JAXBackend(device="tpu", device_index=2)

    assert backend.device is cores[2]
    assert backend.name == "jax-tpu-TPU:2[TPU v4]"


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"device": None},
        {"device": "gpu"},
        {"device": "cpu", "device_index": 0},
        {"device": "runtime_default", "device_index": 0},
    ],
)
def test_jax_backend_constructor_applies_the_same_rules(monkeypatch, kwargs) -> None:
    def forbidden() -> bool:
        pytest.fail("JAX was loaded for a malformed device request")

    monkeypatch.setattr(jax_backend_module, "_load_jax", forbidden)

    with pytest.raises((JAXDeviceRequiredError, TypeError)):
        JAXBackend(**kwargs)


def test_runtime_default_jax_device_uses_the_unqualified_runtime_query(
    monkeypatch,
) -> None:
    calls: list[tuple[object, ...]] = []
    runtime_device = SimpleNamespace(platform="gpu", id=0)

    class FakeConfig:
        @staticmethod
        def update(name: str, enabled: bool) -> None:
            assert (name, enabled) == ("jax_enable_x64", True)

    def devices(*args):
        calls.append(args)
        return [runtime_device]

    fake_jax = SimpleNamespace(
        config=FakeConfig(), devices=devices, **_compiling_runtime()
    )
    monkeypatch.setattr(jax_backend_module, "jax", fake_jax)
    monkeypatch.setattr(jax_backend_module, "jnp", SimpleNamespace(sin=np.sin))
    monkeypatch.setattr(jax_backend_module, "_load_jax", lambda: True)

    backend = JAXBackend(device="runtime_default")

    assert backend.device is runtime_device
    assert calls == [()]


@pytest.mark.parametrize("device", ["cpu", "gpu", "tpu"])
def test_explicit_jax_device_is_strict_and_preserves_runtime_failure(
    monkeypatch,
    device,
) -> None:
    cpu_device = SimpleNamespace(platform="cpu", id=0)
    failure = RuntimeError(f"{device} runtime is unavailable")
    calls: list[object] = []

    class FakeConfig:
        @staticmethod
        def update(name: str, enabled: bool) -> None:
            assert (name, enabled) == ("jax_enable_x64", True)

    def devices(requested=None):
        calls.append(requested)
        if requested == device:
            raise failure
        if requested == "cpu":
            return [cpu_device]
        raise AssertionError(f"unexpected device query {requested!r}")

    fake_jax = SimpleNamespace(config=FakeConfig(), devices=devices)
    monkeypatch.setattr(jax_backend_module, "jax", fake_jax)
    monkeypatch.setattr(jax_backend_module, "jnp", SimpleNamespace())
    monkeypatch.setattr(jax_backend_module, "_load_jax", lambda: True)

    with pytest.raises(BackendNotAvailableError, match=device) as exc_info:
        JAXBackend(device=device, device_index=None if device == "cpu" else 0)

    assert exc_info.value.__cause__ is failure
    assert calls == [device]


@pytest.mark.parametrize(
    ("backend_name", "kwargs", "required_device"),
    [
        ("gpu", {"device_index": 0}, "gpu"),
        ("tpu", {"device_index": 0}, "tpu"),
        ("jax", {"device": "cpu"}, "cpu"),
        ("jax", {"device": "gpu", "device_index": 0}, "gpu"),
        ("jax", {"device": "tpu", "device_index": 0}, "tpu"),
    ],
)
def test_factory_preserves_strict_device_runtime_failure(
    monkeypatch,
    backend_name,
    kwargs,
    required_device,
) -> None:
    failure = RuntimeError(f"{required_device} plugin failed")

    class FakeConfig:
        @staticmethod
        def update(name: str, enabled: bool) -> None:
            assert (name, enabled) == ("jax_enable_x64", True)

    def devices(device=None):
        assert device == required_device
        raise failure

    fake_jax = SimpleNamespace(config=FakeConfig(), devices=devices)
    monkeypatch.setattr(backend_module, "JAX_AVAILABLE", True)
    monkeypatch.setattr(jax_backend_module, "jax", fake_jax)
    monkeypatch.setattr(jax_backend_module, "jnp", SimpleNamespace())
    monkeypatch.setattr(jax_backend_module, "_load_jax", lambda: True)

    with pytest.raises(
        BackendNotAvailableError,
        match=required_device,
    ) as exc_info:
        get_backend(backend_name, **kwargs)

    assert exc_info.value.__cause__ is failure


@pytest.mark.parametrize("returned_devices", [[], [SimpleNamespace(platform="cpu")]])
def test_strict_gpu_result_never_falls_back_or_accepts_the_wrong_platform(
    monkeypatch,
    returned_devices,
) -> None:
    calls: list[object] = []

    class FakeConfig:
        @staticmethod
        def update(name: str, enabled: bool) -> None:
            assert (name, enabled) == ("jax_enable_x64", True)

    def devices(device=None):
        calls.append(device)
        return returned_devices

    fake_jax = SimpleNamespace(config=FakeConfig(), devices=devices)
    monkeypatch.setattr(jax_backend_module, "jax", fake_jax)
    monkeypatch.setattr(jax_backend_module, "jnp", SimpleNamespace())
    monkeypatch.setattr(jax_backend_module, "_load_jax", lambda: True)

    with pytest.raises(BackendNotAvailableError, match="gpu"):
        JAXBackend(device="gpu", device_index=0)

    assert calls == ["gpu"]


def test_runtime_default_rejects_an_unreportable_device_platform(monkeypatch) -> None:
    class FakeConfig:
        @staticmethod
        def update(name: str, enabled: bool) -> None:
            assert (name, enabled) == ("jax_enable_x64", True)

    fake_jax = SimpleNamespace(
        config=FakeConfig(),
        devices=lambda: [SimpleNamespace(platform="unknown-plugin")],
    )
    monkeypatch.setattr(jax_backend_module, "jax", fake_jax)
    monkeypatch.setattr(jax_backend_module, "jnp", SimpleNamespace())
    monkeypatch.setattr(jax_backend_module, "_load_jax", lambda: True)

    with pytest.raises(BackendNotAvailableError, match="unsupported device platform"):
        JAXBackend(device="runtime_default")


@pytest.mark.parametrize(("broken", "working"), [("gpu", "tpu"), ("tpu", "gpu")])
def test_discovery_isolates_gpu_and_tpu_runtime_queries(
    monkeypatch,
    broken,
    working,
) -> None:
    fake_jax = ModuleType("jax")

    def devices(device=None):
        if device == broken:
            raise RuntimeError(f"{broken} plugin is broken")
        if device == working:
            return [SimpleNamespace(platform=working)]
        return [SimpleNamespace(platform="cpu")]

    fake_jax.devices = devices  # type: ignore[attr-defined]
    monkeypatch.setattr(backend_module, "JAX_AVAILABLE", True)
    monkeypatch.setitem(sys.modules, "jax", fake_jax)

    availability = list_backends()

    assert availability["jax"] is True
    assert availability[f"jax_{broken}"] is False
    assert availability[f"jax_{working}"] is True


def test_broken_jax_import_is_reported_as_a_typed_backend_failure(
    monkeypatch,
) -> None:
    failure = RuntimeError("incompatible jaxlib")

    def broken_runtime() -> bool:
        raise failure

    monkeypatch.setattr(jax_backend_module, "_load_jax", broken_runtime)

    with pytest.raises(BackendNotAvailableError, match="JAX runtime") as exc_info:
        JAXBackend(device="runtime_default")

    assert exc_info.value.__cause__ is failure


def test_broken_jax_x64_initialization_is_a_typed_backend_failure(
    monkeypatch,
) -> None:
    failure = RuntimeError("configuration is frozen")

    class BrokenConfig:
        @staticmethod
        def update(name: str, enabled: bool) -> None:
            raise failure

    monkeypatch.setattr(
        jax_backend_module, "jax", SimpleNamespace(config=BrokenConfig())
    )
    monkeypatch.setattr(jax_backend_module, "jnp", SimpleNamespace())
    monkeypatch.setattr(jax_backend_module, "_load_jax", lambda: True)

    with pytest.raises(BackendNotAvailableError, match="x64") as exc_info:
        JAXBackend(device="runtime_default")

    assert exc_info.value.__cause__ is failure
