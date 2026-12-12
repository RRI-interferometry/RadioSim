"""The renamed Dask backend, and the claims removed with the old name.

``NumbaBackend`` was renamed to ``DaskBackend`` and three things that named
capabilities the class never had were deleted: the ``mode="gpu"``
CUDA-validation path, the ``jit_compile()`` helper, and the ``numba``
selector. The rename is not a capability gain, so the tests below assert the
removals as well as the new name.
"""

from __future__ import annotations

import sys

import dask.array as da
import numpy as np
import pytest
from dask.callbacks import Callback

from radiosim.backends import DaskBackend, get_backend, list_backends
from radiosim.backends.dask_backend import DASK_MODES


def test_the_backend_reports_what_it_is() -> None:
    backend = DaskBackend(mode="cpu", chunks="whole_array")

    assert backend.name == "dask-cpu[whole_array]"
    assert backend.backend_type == "dask"
    assert backend.xp is not np
    assert backend.device_kind == "cpu"
    assert backend.supports_compilation is False
    assert backend.is_available() is True


def test_distributed_mode_keeps_its_own_name() -> None:
    assert DASK_MODES == ("cpu", "distributed")
    # Constructing the distributed mode would start a cluster; the naming rule
    # is a property of the class, so assert it without paying for one.
    assert (
        DaskBackend.name.fget(_FakeMode("distributed", 4096))
        == "dask-distributed[max_chunk_bytes=4096]"
    )
    assert DaskBackend.name.fget(_FakeMode("cpu", "whole_array")) == (
        "dask-cpu[whole_array]"
    )


class _FakeMode:
    def __init__(self, mode: str, chunks: object) -> None:
        self.mode = mode
        self.chunks = chunks


def test_gpu_mode_is_removed_and_names_its_replacement() -> None:
    """It validated a CUDA device and then executed NumPy (defect D8)."""
    with pytest.raises(ValueError) as exc_info:
        DaskBackend(mode="gpu", chunks="whole_array")

    message = str(exc_info.value)
    assert "removed before v1.0" in message
    assert "executed NumPy" in message
    assert "mode='cpu'" in message


def test_an_unknown_mode_is_rejected() -> None:
    with pytest.raises(ValueError, match="mode must be one of"):
        DaskBackend(mode="cuda", chunks="whole_array")


def test_jit_compile_is_removed_and_names_its_replacement() -> None:
    """The helper had no caller and compiled nothing for the solver."""
    backend = DaskBackend(mode="cpu", chunks="whole_array")

    for removed in ("jit_compile", "jit", "prange"):
        with pytest.raises(AttributeError) as exc_info:
            getattr(backend, removed)
        assert "removed before v1.0" in str(exc_info.value)
        assert "supports_compilation" in str(exc_info.value)


def test_the_numba_module_and_name_are_gone() -> None:
    assert "radiosim.backends.numba_backend" not in sys.modules
    with pytest.raises(ImportError):
        __import__("radiosim.backends.numba_backend")

    import radiosim.backends as backends_package

    assert not hasattr(backends_package, "NumbaBackend")
    assert not hasattr(backends_package, "is_numba_available")
    assert not hasattr(backends_package, "is_cuda_available")


def test_the_registry_advertises_dask_not_numba() -> None:
    available = list_backends()

    assert "numba" not in available
    assert "cuda" not in available
    assert available["dask"] is True
    assert available["numpy"] is True


def test_numba_is_not_constructible_and_the_error_names_dask() -> None:
    with pytest.raises(ValueError) as exc_info:
        get_backend("numba")

    message = str(exc_info.value)
    assert "removed before v1.0" in message
    assert "get_backend('dask', chunks=...)" in message


def test_synchronize_computes_a_lazy_array() -> None:
    """A Dask array is a task graph; ``synchronize`` returns it computed."""
    backend = DaskBackend(mode="cpu", chunks="whole_array")
    array = backend.asarray([1.0, 2.0, 3.0])

    assert isinstance(array, da.Array)
    assert backend.synchronize() is None
    computed = backend.synchronize(array)
    assert type(computed) is np.ndarray
    assert np.array_equal(computed, [1.0, 2.0, 3.0])


# ---------------------------------------------------------------------------
# The public Dask path: Dask arrays always, chunking required (row 12)
# ---------------------------------------------------------------------------


class _TaskCounter(Callback):
    """Count the Dask tasks the scheduler executes inside the block."""

    def __init__(self) -> None:
        super().__init__()
        self.executed = 0

    def _pretask(self, key: object, dask: object, state: object) -> None:
        self.executed += 1


@pytest.mark.parametrize("chunks", ["whole_array", 64])
def test_get_backend_returns_dask_arrays(chunks: object) -> None:
    """Before row 12 ``get_backend('dask')`` returned NumPy arrays."""
    backend = get_backend("dask", chunks=chunks)

    assert isinstance(backend.asarray([1.0, 2.0]), da.Array)
    assert isinstance(backend.xp.asarray([1.0, 2.0]), da.Array)
    assert isinstance(backend.zeros_complex((2, 2)), da.Array)


def test_get_backend_refuses_a_missing_chunking_choice() -> None:
    with pytest.raises(ValueError, match="requires chunks='whole_array'"):
        get_backend("dask")


@pytest.mark.parametrize("chunks", [0, -1, True, "auto", 1.5, None])
def test_an_invalid_chunking_choice_is_refused(chunks: object) -> None:
    with pytest.raises(ValueError, match="chunks must be 'whole_array'"):
        DaskBackend(chunks=chunks)  # type: ignore[arg-type]


def test_the_removed_flag_names_its_replacement() -> None:
    with pytest.raises(TypeError, match="use_dask_arrays=...\\): removed"):
        DaskBackend(chunks="whole_array", use_dask_arrays=True)
    with pytest.raises(TypeError, match="removed before v1.0"):
        get_backend("dask", chunks="whole_array", use_dask_arrays=True)


def test_whole_array_is_one_chunk_and_a_byte_limit_splits() -> None:
    host = np.arange(1000, dtype=np.float64)  # 8000 bytes

    whole = get_backend("dask", chunks="whole_array").asarray(host)
    bounded = get_backend("dask", chunks=800).asarray(host)

    assert whole.numblocks == (1,)
    assert bounded.numblocks[0] >= 10
    assert max(bounded.chunks[0]) * host.itemsize <= 800


def test_asarray_of_a_dask_array_does_not_compute_it() -> None:
    """``numpy.asarray`` computes a Dask array; the backend must not."""
    backend = get_backend("dask", chunks="whole_array")
    lazy = backend.exp(backend.asarray(np.linspace(0.0, 1.0, 8)))

    with _TaskCounter() as counter:
        cast_lazy = backend.asarray(lazy, dtype=np.complex128)
        same = backend.asarray(lazy)
        through_xp = backend.xp.asarray(lazy, dtype=np.complex128)
    assert counter.executed == 0
    assert same is lazy
    assert isinstance(cast_lazy, da.Array) and cast_lazy.dtype == np.complex128
    assert isinstance(through_xp, da.Array)
    np.testing.assert_array_equal(
        backend.to_numpy(cast_lazy), np.exp(np.linspace(0.0, 1.0, 8))
    )


@pytest.mark.parametrize("chunks", ["whole_array", 64])
def test_every_solver_facing_method_returns_dask_and_matches_numpy(
    chunks: object,
) -> None:
    """The ``ArrayBackend`` methods the solvers call, on Dask arrays.

    The oracle is NumPy itself, called directly here. One chunk per array is
    bit-identical; 64-byte chunks split even the 2x2 matrix axes, and the
    split ``matmul`` contraction differs from ``numpy.matmul`` in the last
    bits (measured up to 8.9e-16 absolute on these unit-variance values).
    """
    backend = get_backend("dask", chunks=chunks)
    rng = np.random.default_rng(12)
    a = rng.normal(size=(3, 4, 2, 2)) + 1j * rng.normal(size=(3, 4, 2, 2))
    b = rng.normal(size=(3, 4, 2, 2)) + 1j * rng.normal(size=(3, 4, 2, 2))
    idx = np.array([0, 2, 2, 5, 1])
    w = np.array([0.5, 1.0, 2.0, 4.0, 8.0])
    lazy_a, lazy_b = backend.asarray(a), backend.asarray(b)

    with _TaskCounter() as counter:
        results = {
            "matmul": (backend.matmul(lazy_a, lazy_b), np.matmul(a, b)),
            "conjugate_transpose": (
                backend.conjugate_transpose(lazy_a),
                np.conj(np.swapaxes(a, -2, -1)),
            ),
            "exp": (backend.exp(lazy_a), np.exp(a)),
            "sin": (backend.sin(lazy_a), np.sin(a)),
            "cos": (backend.cos(lazy_a), np.cos(a)),
            "sum": (backend.sum(lazy_a, axis=1), np.sum(a, axis=1)),
            "stack": (backend.stack([lazy_a, b], axis=1), np.stack([a, b], axis=1)),
            "add": (backend.add(lazy_a, b), a + b),
            "batch_eye": (
                backend.batch_eye((3,), 2, dtype=np.complex128),
                np.broadcast_to(np.eye(2, dtype=np.complex128), (3, 2, 2)),
            ),
            "zeros_complex": (
                backend.zeros_complex((2, 3)),
                np.zeros((2, 3), dtype=np.complex128),
            ),
        }
    assert counter.executed == 0
    results["bincount"] = (
        backend.bincount(backend.asarray(idx), weights=w, minlength=3),
        np.bincount(idx, weights=w, minlength=3),
    )
    for name, (got, expected) in results.items():
        assert isinstance(got, da.Array), name
        if chunks == "whole_array":
            np.testing.assert_array_equal(backend.to_numpy(got), expected, err_msg=name)
        else:
            np.testing.assert_allclose(
                backend.to_numpy(got), expected, rtol=1e-14, atol=1e-14, err_msg=name
            )


@pytest.mark.parametrize("chunks", ["whole_array", 64])
def test_matmul_over_a_stacked_coherency_is_bit_identical_to_numpy(
    chunks: object,
) -> None:
    """The case that broke bit identity before the matrix axes were merged.

    A coherency built by stacking its four components (as
    ``stokes_to_coherency`` does through ``xp.stack``) arrives with one chunk
    per component, so ``da.matmul`` contracted over a split axis. The oracle
    is ``numpy.matmul`` on the same values.
    """
    backend = get_backend("dask", chunks=chunks)
    rng = np.random.default_rng(7)
    n = 24
    i, q, u, v = (rng.normal(size=n) for _ in range(4))
    jones = rng.normal(size=(3, n, 2, 2)) + 1j * rng.normal(size=(3, n, 2, 2))
    host_coherency = 0.5 * np.stack(
        [np.stack([i + q, u + 1j * v], -1), np.stack([u - 1j * v, i - q], -1)], -2
    )

    lazy_parts = [backend.asarray(x) for x in (i, q, u, v)]
    li, lq, lu, lv = lazy_parts
    lazy_coherency = 0.5 * np.stack(
        [np.stack([li + lq, lu + 1j * lv], -1), np.stack([lu - 1j * lv, li - lq], -1)],
        -2,
    )
    assert isinstance(lazy_coherency, da.Array)
    assert lazy_coherency.numblocks[-1] == 2  # the split that used to leak

    got = backend.to_numpy(backend.matmul(backend.asarray(jones), lazy_coherency))
    np.testing.assert_array_equal(got, np.matmul(jones, host_coherency))
