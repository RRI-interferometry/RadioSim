"""A GPU that JAX lists but cannot compile for is refused when the backend is built.

Measured case (2026-12-23, ``compute04``): JAX 0.10.2 with its CUDA 13 plugin
lists a GTX 1080 Ti (compute capability 6.1) and then fails at the first
compiled operation with ``UNIMPLEMENTED: ... ptxas too old``. These tests stand
in for that runtime with a fake device, so they run without a GPU.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from types import SimpleNamespace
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


def _runtime_error(message: str) -> Exception:
    return jax_backend.jax.errors.JaxRuntimeError(message)


def _fail_like_xla(*_args: Any, **_kwargs: Any) -> Any:
    raise _runtime_error(_XLA_MESSAGE + "\n--------------------\nmore detail")


def _list_only_the_pascal_card(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        jax_backend.jax, "devices", lambda *_a, **_k: [_FakePascalDevice()]
    )


def _put_on_the_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    jax = jax_backend.jax
    cpu = jax.devices("cpu")[0]
    real_put = jax.device_put
    monkeypatch.setattr(jax, "device_put", lambda array, _device: real_put(array, cpu))


def _fail_when_compiling(
    monkeypatch: pytest.MonkeyPatch, failing: Callable[[Any], Any]
) -> list[str]:
    """Make only the compiled form of ``failing`` fail, as XLA would at run time."""
    jax = jax_backend.jax
    real_jit = jax.jit
    compiled: list[str] = []

    def jit(function: Callable[[Any], Any]) -> Callable[[Any], Any]:
        compiled.append(function.__name__)
        if function is failing:
            return _fail_like_xla
        return real_jit(function)

    monkeypatch.setattr(jax, "jit", jit)
    return compiled


def test_a_gpu_that_cannot_compile_is_refused_at_construction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _list_only_the_pascal_card(monkeypatch)
    monkeypatch.setattr(jax_backend.jax, "device_put", _fail_like_xla)

    with pytest.raises(BackendNotAvailableError) as raised:
        jax_backend.JAXBackend(device="gpu", device_index=0)

    message = str(raised.value)
    assert "cuda:0" in message
    assert "NVIDIA GeForce GTX 1080 Ti" in message
    assert "compute capability 6.1" in message
    assert "UNIMPLEMENTED: ptxas ptxas too old." in message
    assert "/env/nvidia" not in message
    assert "more detail" not in message
    assert "this JAX build" not in message
    assert isinstance(raised.value.__cause__, jax_backend.jax.errors.JaxRuntimeError)


def test_the_runtime_default_resolving_to_such_a_gpu_is_refused_too(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _list_only_the_pascal_card(monkeypatch)
    monkeypatch.setattr(jax_backend.jax, "device_put", _fail_like_xla)

    with pytest.raises(BackendNotAvailableError, match="compute capability 6.1"):
        jax_backend.JAXBackend(device="runtime_default")


@pytest.mark.parametrize("kernel", ["_probe_elementwise", "_probe_product"])
def test_a_failure_of_either_probe_kernel_alone_refuses_the_gpu(
    monkeypatch: pytest.MonkeyPatch, kernel: str
) -> None:
    _put_on_the_cpu(monkeypatch)
    _list_only_the_pascal_card(monkeypatch)
    compiled = _fail_when_compiling(monkeypatch, getattr(jax_backend, kernel))

    with pytest.raises(BackendNotAvailableError, match="ptxas too old"):
        jax_backend.JAXBackend(device="gpu", device_index=0)

    assert kernel in compiled


def test_both_probe_kernels_run_on_a_gpu_that_compiles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _put_on_the_cpu(monkeypatch)
    _list_only_the_pascal_card(monkeypatch)
    compiled = _fail_when_compiling(monkeypatch, lambda a: a)

    jax_backend._refuse_a_gpu_that_cannot_compile(_FakePascalDevice())

    assert compiled == ["_probe_elementwise", "_probe_product"]


def test_a_programming_error_is_not_reported_as_the_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken(*_args: Any, **_kwargs: Any) -> Any:
        raise AttributeError("no attribute 'device_put'")

    _list_only_the_pascal_card(monkeypatch)
    monkeypatch.setattr(jax_backend.jax, "device_put", broken)

    with pytest.raises(AttributeError, match="device_put"):
        jax_backend.JAXBackend(device="gpu", device_index=0)


def test_a_cpu_device_is_not_probed(monkeypatch: pytest.MonkeyPatch) -> None:
    called: list[object] = []
    monkeypatch.setattr(jax_backend, "_refuse_a_gpu_that_cannot_compile", called.append)

    backend = jax_backend.JAXBackend(device="cpu")

    assert backend.device_kind == "cpu"
    assert called == []


def test_a_device_that_compiles_passes_the_probe() -> None:
    cpu = jax_backend.jax.devices("cpu")[0]

    jax_backend._refuse_a_gpu_that_cannot_compile(cpu)


def test_a_long_runtime_message_is_cut(monkeypatch: pytest.MonkeyPatch) -> None:
    hlo = "INTERNAL: Autotuning failed for HLO: " + "x" * 5000

    def fail(*_args: Any, **_kwargs: Any) -> Any:
        raise _runtime_error(hlo)

    _list_only_the_pascal_card(monkeypatch)
    monkeypatch.setattr(jax_backend.jax, "device_put", fail)

    with pytest.raises(BackendNotAvailableError) as raised:
        jax_backend.JAXBackend(device="gpu", device_index=0)

    message = str(raised.value)
    assert "INTERNAL: Autotuning failed for HLO" in message
    assert message.endswith(" [...]")
    assert len(message) < 700


_REPORTED = "The JAX runtime reported: "


def _reported(monkeypatch: pytest.MonkeyPatch, first_line: str) -> str:
    """The runtime's part of the refusal for an XLA error with ``first_line``."""

    def fail(*_args: Any, **_kwargs: Any) -> Any:
        raise _runtime_error(first_line + "\nsecond line")

    _list_only_the_pascal_card(monkeypatch)
    monkeypatch.setattr(jax_backend.jax, "device_put", fail)
    with pytest.raises(BackendNotAvailableError) as raised:
        jax_backend.JAXBackend(device="gpu", device_index=0)
    message = str(raised.value)
    assert _REPORTED in message
    return message.split(_REPORTED, 1)[1]


def _assert_no_plain_word_is_lost(first_line: str, reported: str) -> None:
    """Every word of the input without a ``/`` is still in the refusal."""
    words = reported.split()
    for word in first_line.split():
        if "/" not in word:
            assert word in words, (word, reported)


_KEEPS_ITS_PROSE = [
    (
        "UNIMPLEMENTED: /env/nvidia/cu13/bin/ptxas ptxas too old. "
        "Update CUDA/cuDNN and retry.",
        "UNIMPLEMENTED: ptxas ptxas too old. Update CUDA/cuDNN and retry.",
    ),
    (
        "RESOURCE_EXHAUSTED: /a/b/alloc failed while allocating 12 GiB on GPU/0",
        "RESOURCE_EXHAUSTED: alloc failed while allocating 12 GiB on GPU/0",
    ),
    (
        "INTERNAL: /opt/x/lib.so failed to load; check the CUDA/XLA install.",
        "INTERNAL: lib.so failed to load; check the CUDA/XLA install.",
    ),
    (
        "INTERNAL: /a/b/first and /c/d/second differ (see xla/stream_executor)",
        "INTERNAL: first and second differ (see xla/stream_executor)",
    ),
    (
        "INTERNAL: see https://github.com/jax-ml/jax/issues/1 for this error",
        "INTERNAL: see https://github.com/jax-ml/jax/issues/1 for this error",
    ),
    ("INTERNAL: no path at all", "INTERNAL: no path at all"),
]


@pytest.mark.parametrize(("first_line", "expected"), _KEEPS_ITS_PROSE)
def test_paths_are_cut_and_no_other_text_is_removed(
    monkeypatch: pytest.MonkeyPatch, first_line: str, expected: str
) -> None:
    reported = _reported(monkeypatch, first_line)

    assert reported == expected
    _assert_no_plain_word_is_lost(first_line, reported)


def test_a_path_under_the_python_prefix_is_replaced_whole_even_with_spaces(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "prefix", "/opt/My Envs/radiosim gpu")
    first_line = (
        "UNIMPLEMENTED: /opt/My Envs/radiosim gpu/lib/nvidia/cu13/bin/ptxas "
        "ptxas too old. Update CUDA/cuDNN and retry."
    )

    reported = _reported(monkeypatch, first_line)

    assert reported == (
        "UNIMPLEMENTED: <python-prefix>/lib/nvidia/cu13/bin/ptxas "
        "ptxas too old. Update CUDA/cuDNN and retry."
    )
    assert "My Envs" not in reported
    _assert_no_plain_word_is_lost(first_line, reported)


def test_a_path_under_the_home_directory_is_replaced_whole_even_with_spaces(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HOME", "/Users/A User")
    first_line = "INTERNAL: /Users/A User/cache/xla/kernel.ptx failed to load"

    reported = _reported(monkeypatch, first_line)

    assert reported == "INTERNAL: ~/cache/xla/kernel.ptx failed to load"
    _assert_no_plain_word_is_lost(first_line, reported)


def test_a_prefix_is_replaced_only_where_a_path_starts_with_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HOME", "/Users/al")
    first_line = "INTERNAL: /Users/alice/x failed"

    reported = _reported(monkeypatch, first_line)

    assert "~" not in reported
    assert reported == "INTERNAL: x failed"


def test_a_relative_home_is_not_taken_as_a_prefix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HOME", ".")
    first_line = "INTERNAL: see . and ./x for details"

    reported = _reported(monkeypatch, first_line)

    assert reported == first_line
    assert "~" not in reported


def test_the_cap_still_holds_and_keeps_the_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first_line = "INTERNAL: /a/b/c failed " + "word " * 200

    reported = _reported(monkeypatch, first_line)

    assert reported.startswith("INTERNAL: c failed word")
    assert reported.endswith(" [...]")
    assert len(reported) == 300 + len(" [...]")


def test_the_runtime_error_class_is_found_by_its_public_name() -> None:
    assert jax_backend._jax_runtime_error() is jax_backend.jax.errors.JaxRuntimeError


def test_without_the_public_name_the_old_name_is_used(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class OldXlaRuntimeError(RuntimeError):
        pass

    old_jax = SimpleNamespace(
        errors=SimpleNamespace(),
        lib=SimpleNamespace(
            xla_client=SimpleNamespace(XlaRuntimeError=OldXlaRuntimeError)
        ),
    )
    monkeypatch.setattr(jax_backend, "jax", old_jax)

    assert jax_backend._jax_runtime_error() is OldXlaRuntimeError
