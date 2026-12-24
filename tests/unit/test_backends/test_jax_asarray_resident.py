"""On a CPU device ``JAXBackend.asarray`` returns an array that is already what it asks for (row P2).

A small JAX-CPU solve made about 500 ``asarray`` calls on arrays that were
already committed to the backend's device with the requested dtype, each one a
``jnp.asarray``, a ``jax.device_put`` and a device context that returned the
same array. These tests pin that such a call makes no transfer at all, and that
everything else is still converted.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

jax = pytest.importorskip("jax")

from radiosim.backends import get_backend  # noqa: E402


@pytest.fixture
def backend() -> Any:
    return get_backend("jax", device="cpu")


@pytest.fixture
def device_puts(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    calls: list[Any] = []
    original = jax.device_put

    def counted(*args: Any, **kwargs: Any) -> Any:
        calls.append(args[0])
        return original(*args, **kwargs)

    monkeypatch.setattr(jax, "device_put", counted)
    return calls


def test_a_resident_array_makes_no_transfer(
    backend: Any, device_puts: list[Any]
) -> None:
    resident = backend.asarray(np.arange(6.0).reshape(2, 3), dtype=np.float64)
    device_puts.clear()
    for _ in range(100):
        assert backend.asarray(resident) is resident
        assert backend.asarray(resident, dtype=np.float64) is resident
    assert len(device_puts) == 0


def test_host_data_is_transferred(backend: Any, device_puts: list[Any]) -> None:
    host = np.arange(4.0)
    result = backend.asarray(host)
    assert len(device_puts) == 1
    assert result.devices() == {backend.device}
    np.testing.assert_array_equal(np.asarray(result), host)


def test_another_dtype_is_converted(backend: Any) -> None:
    resident = backend.asarray(np.arange(4.0), dtype=np.float64)
    converted = backend.asarray(resident, dtype=np.complex128)
    assert converted is not resident
    assert converted.dtype == np.complex128


def test_a_weakly_typed_array_is_converted(backend: Any) -> None:
    """``jnp.asarray`` would make it strongly typed, which changes promotion."""
    weak = jax.device_put(jax.numpy.asarray(1.0), backend.device)
    assert weak.weak_type
    strong = backend.asarray(weak, dtype=np.float64)
    assert not strong.weak_type


def test_an_uncommitted_array_is_committed(backend: Any) -> None:
    loose = jax.numpy.arange(3.0)
    assert not loose.committed
    placed = backend.asarray(loose)
    assert placed.committed
    assert placed.devices() == {backend.device}


def test_inside_a_trace_the_array_is_still_converted(backend: Any) -> None:
    @jax.jit
    def twice(values: Any) -> Any:
        return backend.asarray(values, dtype=np.float64) * 2.0

    np.testing.assert_array_equal(
        np.asarray(twice(backend.asarray(np.arange(3.0)))), [0.0, 2.0, 4.0]
    )


def test_off_a_cpu_device_every_call_still_converts(
    backend: Any, device_puts: list[Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A GPU or TPU keeps its measured path: one ``device_put`` per call."""
    from radiosim.backends.jax_backend import JAXBackend

    resident = backend.asarray(np.arange(3.0), dtype=np.float64)
    monkeypatch.setattr(
        JAXBackend, "elementwise_2x2_contraction", property(lambda self: False)
    )
    device_puts.clear()
    backend.asarray(resident)
    backend.asarray(resident, dtype=np.float64)
    assert len(device_puts) == 2
