"""A GPU that JAX lists but cannot compile for is refused when the backend is built.

Measured case (2026-12-23, ``compute04``): JAX 0.10.2 with its CUDA 13 plugin
lists a GTX 1080 Ti (compute capability 6.1) and then fails at the first
compiled operation with ``UNIMPLEMENTED: ... ptxas too old``. These tests stand
in for that runtime with a fake device, so they run without a GPU.
"""

from __future__ import annotations

from typing import Any

import pytest

from radiosim.backends import BackendNotAvailableError, jax_backend

pytestmark = pytest.mark.skipif(
    not jax_backend._load_jax(), reason="JAX is not installed"
)

_XLA_MESSAGE = (
    "UNIMPLEMENTED: /env/nvidia/cu13/bin/ptxas ptxas too old. "
    "Falling back to the driver to compile."
)


class _FakePascalDevice:
    id = 0
    platform = "gpu"
    device_kind = "NVIDIA GeForce GTX 1080 Ti"
    compute_capability = "6.1"

    def __str__(self) -> str:
        return "cuda:0"


def _fail_like_xla(*_args: Any, **_kwargs: Any) -> Any:
    raise RuntimeError(_XLA_MESSAGE + "\n--------------------\nmore detail")


def test_a_gpu_that_cannot_compile_is_refused_at_construction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    jax = jax_backend.jax
    monkeypatch.setattr(jax, "devices", lambda *_a, **_k: [_FakePascalDevice()])
    monkeypatch.setattr(jax, "device_put", _fail_like_xla)

    with pytest.raises(BackendNotAvailableError) as raised:
        jax_backend.JAXBackend(device="gpu", device_index=0)

    message = str(raised.value)
    assert "cuda:0" in message
    assert "NVIDIA GeForce GTX 1080 Ti" in message
    assert "compute capability 6.1" in message
    assert _XLA_MESSAGE in message
    assert "more detail" not in message
    assert isinstance(raised.value.__cause__, RuntimeError)


def test_the_runtime_default_resolving_to_such_a_gpu_is_refused_too(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    jax = jax_backend.jax
    monkeypatch.setattr(jax, "devices", lambda *_a, **_k: [_FakePascalDevice()])
    monkeypatch.setattr(jax, "device_put", _fail_like_xla)

    with pytest.raises(BackendNotAvailableError, match="compute capability 6.1"):
        jax_backend.JAXBackend(device="runtime_default")


def test_a_cpu_device_is_not_probed(monkeypatch: pytest.MonkeyPatch) -> None:
    called: list[object] = []
    monkeypatch.setattr(jax_backend, "_refuse_a_gpu_that_cannot_compile", called.append)

    backend = jax_backend.JAXBackend(device="cpu")

    assert backend.device_kind == "cpu"
    assert called == []


def test_a_device_that_compiles_passes_the_probe() -> None:
    cpu = jax_backend.jax.devices("cpu")[0]

    jax_backend._refuse_a_gpu_that_cannot_compile(cpu)


def test_a_long_xla_message_is_cut(monkeypatch: pytest.MonkeyPatch) -> None:
    jax = jax_backend.jax
    hlo = "INTERNAL: Autotuning failed for HLO: " + "x" * 5000

    def fail(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError(hlo)

    monkeypatch.setattr(jax, "devices", lambda *_a, **_k: [_FakePascalDevice()])
    monkeypatch.setattr(jax, "device_put", fail)

    with pytest.raises(BackendNotAvailableError) as raised:
        jax_backend.JAXBackend(device="gpu", device_index=0)

    message = str(raised.value)
    assert "INTERNAL: Autotuning failed for HLO" in message
    assert message.endswith(" [...]")
    assert len(message) < 600
