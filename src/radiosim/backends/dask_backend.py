"""Dask-array backend: NumPy kernels on chunked, lazily evaluated arrays.

Every array this backend creates is a ``dask.array.Array`` whose chunks are
NumPy arrays, and the solver's operations build a Dask task graph that is
computed at :meth:`DaskBackend.to_numpy` / :meth:`DaskBackend.synchronize`.
How the arrays are chunked is a required choice (:data:`DaskChunks`), because
it changes results:

- ``"whole_array"``: each array is one chunk, so each Dask task runs the same
  NumPy call on the same whole array that the NumPy backend runs;
- a positive integer: an upper bound in bytes on each chunk (Dask's ``"auto"``
  chunking under that ``array.chunk-size``). A reduction that spans several
  chunks is then summed in Dask's tree order instead of NumPy's, and the last
  bits of the result can differ from the NumPy backend.

``docs/user_guide/backends.rst`` records what was measured for each choice.

Until 2026-12 the backend had a ``use_dask_arrays`` flag that nothing in the
package set, so ``execution.backend: dask`` ran plain NumPy under a Dask name.
The flag is gone: this backend always uses Dask arrays.

It was formerly called ``NumbaBackend``. That name was wrong in a way
worth recording: the class imported ``numba.jit``/``numba.prange``, advertised
"JIT and parallel loops", and exposed a ``jit_compile()`` helper, but it never
compiled a single kernel of its own, ``prange`` was never called, and its
``mode="gpu"`` path validated a CUDA device and then ran NumPy anyway. The
rename removed the claim. Numba itself remains a declared dependency because
PySM needs it, not because RadioSim computes with it.

Usage:
    >>> from radiosim.backends import get_backend
    >>> backend = get_backend("dask", chunks="whole_array")
    >>> backend.name
    'dask-cpu[whole_array]'
    >>> type(backend.asarray([1.0, 2.0])).__module__
    'dask.array.core'

With precision control:
    >>> backend = get_backend("dask", chunks=1048576, precision="mixed")
    >>> backend.name
    'dask-cpu[max_chunk_bytes=1048576]'

The strict high-level resolver rejects incompatible Dask/float128 requests
before constructing this lower-level backend.
"""

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal, TypeGuard, Union

import numpy as np
from typing_extensions import override

from radiosim.backends.base import ArrayBackend, BackendNotAvailableError
from radiosim.backends.numpy_backend import folded_sum

if TYPE_CHECKING:
    from radiosim.core.precision import PrecisionConfig

_dask_module: Any
_dask_array_module: Any
_client_class: Any
_local_cluster_class: Any
try:
    import dask as _dask_module
    import dask.array as _dask_array_module
    from dask.distributed import Client as _client_class
    from dask.distributed import LocalCluster as _local_cluster_class

    _dask_available = True
except ImportError:  # pragma: no cover - exercised only without Dask installed
    _dask_module = None
    _dask_array_module = None
    _client_class = None
    _local_cluster_class = None
    _dask_available = False

#: The Dask modules, typed ``Any``: the backend requires Dask at construction,
#: so every use below runs with them present.
dask: Any = _dask_module
da: Any = _dask_array_module
Client: Any = _client_class
LocalCluster: Any = _local_cluster_class
DASK_AVAILABLE: bool = _dask_available


#: The modes this backend accepts. ``"gpu"`` was removed: it
#: validated a CUDA device and then executed NumPy, which made every
#: ``actual_backend`` provenance value it produced misleading.
DASK_MODES = ("cpu", "distributed")

#: The required chunking choice: ``"whole_array"`` (one chunk per array) or a
#: positive ``int``, the largest chunk in bytes.
DaskChunks = Literal["whole_array"] | int

#: The removed flag, named in the error raised when it is passed.
REMOVED_USE_DASK_ARRAYS_GUIDANCE = (
    "DaskBackend(use_dask_arrays=...): removed before v1.0; nothing in the "
    "package set it, so the 'dask' backend ran NumPy. The backend now always "
    "uses Dask arrays: pass chunks='whole_array' or chunks=<max bytes per chunk>."
)


def validate_dask_chunks(chunks: object) -> DaskChunks:
    """Return ``chunks`` if it is a valid :data:`DaskChunks`, else raise.

    Raises
    ------
    ValueError
        If ``chunks`` is neither ``"whole_array"`` nor a positive ``int``
        (``bool`` is refused although it is an ``int`` subclass).
    """
    if chunks == "whole_array" and isinstance(chunks, str):
        return "whole_array"
    if type(chunks) is int and chunks > 0:
        return chunks
    raise ValueError(
        "Dask chunks must be 'whole_array' or a positive int (the largest "
        f"chunk in bytes), got {chunks!r}"
    )


def _is_list_or_tuple(value: object) -> TypeGuard[list[Any] | tuple[Any, ...]]:
    """Whether ``value`` is a list or tuple of arbitrary array-like items."""
    return isinstance(value, (list, tuple))


def dask_chunks_label(chunks: DaskChunks) -> str:
    """The provenance spelling of a chunking choice."""
    if chunks == "whole_array":
        return "whole_array"
    return f"max_chunk_bytes={chunks}"


class _DaskArrayNamespace:
    """The ``xp`` namespace of :class:`DaskBackend`.

    It is NumPy, except that ``asarray`` and ``array`` return Dask arrays
    chunked by the backend's policy and keep an input that already is a Dask
    array lazy (``numpy.asarray`` would compute it). Every other NumPy function
    given a Dask array dispatches to ``dask.array`` through NumPy's
    ``__array_function__`` protocol, so it stays lazy as well.
    """

    def __init__(self, backend: "DaskBackend") -> None:
        self._backend = backend

    def asarray(self, arr: Any, dtype: Any | None = None) -> Any:
        return self._backend.asarray(arr, dtype=dtype)

    def array(self, arr: Any, dtype: Any | None = None) -> Any:
        return self._backend.asarray(arr, dtype=dtype)

    def __getattr__(self, item: str) -> Any:
        return getattr(np, item)


class DaskBackend(ArrayBackend):
    """Backend whose arrays are Dask arrays of NumPy chunks.

    This backend provides:

    - Dask arrays, chunked by the required ``chunks`` choice
    - optional Dask client/cluster management
    - precision control (float32/float64 only)

    It compiles nothing. Each Dask task runs a NumPy function on a chunk.

    Modes:

    - ``'cpu'``: Dask's local threaded scheduler, or a local threaded cluster
      when ``n_workers`` is given
    - ``'distributed'``: a Dask client, local processes or ``scheduler_address``

    Example:
        >>> backend = DaskBackend(chunks="whole_array")
        >>> backend.name
        'dask-cpu[whole_array]'
    """

    def __init__(
        self,
        mode: str = "cpu",
        n_workers: int | None = None,
        threads_per_worker: int = 1,
        scheduler_address: str | None = None,
        precision: Union["PrecisionConfig", str] | None = None,
        *,
        chunks: DaskChunks,
        **removed: Any,
    ):
        """Initialize the Dask-array backend.

        Parameters
        ----------
        mode : str
            Execution mode, ``'cpu'`` or ``'distributed'``.
        n_workers : int, optional
            Number of Dask workers (default: auto-detect).
        threads_per_worker : int
            Threads per Dask worker.
        scheduler_address : str, optional
            Dask scheduler address for a remote cluster.
        precision : PrecisionConfig, str, or None
            Precision configuration. Can be:
            - None: Use the ``double`` precision preset
            - str: Preset name ("single", "mixed", "double", "extended")
            - PrecisionConfig: Full configuration object
            Note: float128 is not supported and falls back to float64.
        chunks : ``"whole_array"`` or int
            Required. ``"whole_array"`` makes each array one chunk; a positive
            ``int`` is the largest chunk in bytes.

        Raises
        ------
        BackendNotAvailableError
            If Dask is not installed.
        ValueError
            If ``mode`` is not one of :data:`DASK_MODES` or ``chunks`` is
            invalid.
        TypeError
            If the removed ``use_dask_arrays`` flag or another unknown keyword
            is passed.
        """
        if "use_dask_arrays" in removed:
            raise TypeError(REMOVED_USE_DASK_ARRAYS_GUIDANCE)
        if removed:
            raise TypeError(
                f"DaskBackend got unexpected keyword arguments {sorted(removed)}"
            )
        if mode == "gpu":
            raise ValueError(
                'DaskBackend mode="gpu": removed before v1.0; the mode validated '
                "a CUDA device and then executed NumPy. Use mode='cpu' or "
                "mode='distributed'."
            )
        if mode not in DASK_MODES:
            raise ValueError(
                f"DaskBackend mode must be one of {list(DASK_MODES)}, got {mode!r}"
            )

        if not DASK_AVAILABLE:
            raise BackendNotAvailableError(
                "Dask not available. Install with:\n  pip install dask[complete]"
            )
        self.chunks: DaskChunks = validate_dask_chunks(chunks)
        self.mode = mode
        self._xp = _DaskArrayNamespace(self)
        self.dask_client = None

        if mode == "distributed":
            if scheduler_address:
                # Connect to remote cluster
                self.dask_client = Client(scheduler_address)
            else:
                # Create local cluster
                cluster = LocalCluster(
                    n_workers=n_workers,
                    threads_per_worker=threads_per_worker,
                    processes=True,
                )
                self.dask_client = Client(cluster)

        elif mode == "cpu":
            # CPU mode with optional Dask for parallelism
            if n_workers:
                cluster = LocalCluster(
                    n_workers=n_workers,
                    threads_per_worker=threads_per_worker,
                    processes=False,  # Use threads for shared memory
                )
                self.dask_client = Client(cluster)

        # Resolve and set precision (with float128 fallback warning)
        if precision is not None:
            from radiosim.core.precision import resolve_precision

            self.precision = resolve_precision(precision)

    @property
    @override
    def name(self) -> str:
        """Backend name, with the chunking choice, as provenance records it."""
        mode = "dask-distributed" if self.mode == "distributed" else "dask-cpu"
        return f"{mode}[{dask_chunks_label(self.chunks)}]"

    @property
    @override
    def xp(self) -> Any:
        """NumPy namespace whose ``asarray``/``array`` return Dask arrays."""
        return self._xp

    @property
    @override
    def device_kind(self) -> str:
        """Execution device kind. Always ``'cpu'``: this backend runs NumPy."""
        return "cpu"

    @override
    def is_available(self) -> bool:
        """Check whether this backend can be used.

        Every mode needs Dask, which the constructor already required.
        """
        return DASK_AVAILABLE

    # =========================================================================
    # Array Creation and Conversion
    # =========================================================================

    @override
    def asarray(self, arr: Any, dtype: Any | None = None) -> Any:
        """Return ``arr`` as a Dask array chunked by :attr:`chunks`.

        A Dask array stays lazy: it is cast with ``astype`` when ``dtype``
        differs, never computed. A sequence holding Dask arrays is stacked
        lazily. Anything else goes through ``numpy.asarray`` and is wrapped.
        """
        if isinstance(arr, da.Array):
            if dtype is None or arr.dtype == np.dtype(dtype):
                return arr
            return arr.astype(dtype)
        if _is_list_or_tuple(arr) and any(isinstance(item, da.Array) for item in arr):
            return self.asarray(
                da.stack([self.asarray(item) for item in arr]),
                dtype=dtype,
            )
        return self._wrap(np.asarray(arr, dtype=dtype))

    def _wrap(self, host: np.ndarray) -> Any:
        """Wrap a host array under the chunking choice."""
        if self.chunks == "whole_array":
            return da.from_array(host, chunks=-1, name=False)
        with dask.config.set({"array.chunk-size": f"{self.chunks}B"}):
            return da.from_array(host, chunks="auto", name=False)

    @override
    def zeros(self, shape: tuple[int, ...], dtype: Any | None = None) -> Any:
        """Zeros as a Dask array chunked by :attr:`chunks`."""
        return self._wrap(super().zeros(shape, dtype=dtype))

    @override
    def zeros_complex(self, shape: tuple[int, ...], dtype: Any | None = None) -> Any:
        """Complex zeros as a Dask array chunked by :attr:`chunks`."""
        return self._wrap(super().zeros_complex(shape, dtype=dtype))

    @override
    def ones(self, shape: tuple[int, ...], dtype: Any | None = None) -> Any:
        """Ones as a Dask array chunked by :attr:`chunks`."""
        return self._wrap(super().ones(shape, dtype=dtype))

    @override
    def eye(self, n: int, dtype: Any | None = None) -> Any:
        """Identity as a Dask array chunked by :attr:`chunks`."""
        return self._wrap(super().eye(n, dtype=dtype))

    @override
    def eye_complex(self, n: int, dtype: Any | None = None) -> Any:
        """Complex identity as a Dask array chunked by :attr:`chunks`."""
        return self._wrap(super().eye_complex(n, dtype=dtype))

    @override
    def batch_eye(
        self,
        batch_shape: tuple[int, ...],
        n: int,
        dtype: Any | None = None,
    ) -> Any:
        """A batch of identities as a Dask array chunked by :attr:`chunks`."""
        if dtype is None:
            dtype = self.default_real_dtype
        identity = np.eye(n, dtype=dtype)
        return self._wrap(np.broadcast_to(identity, (*batch_shape, n, n)).copy())

    @override
    def set_at(self, arr: Any, index: Any, value: Any) -> Any:
        """Return ``arr`` with ``value`` set at ``index``.

        Dask arrays support item assignment, which rewrites the task graph; the
        array object is updated and returned.
        """
        arr[index] = value
        return arr

    @override
    def stack(self, arrays: Sequence[Any], axis: int = 0) -> Any:
        """Stack lazily; host inputs are wrapped first."""
        return da.stack([self.asarray(item) for item in arrays], axis=axis)

    @override
    def add(self, a: Any, b: Any) -> Any:
        """Element-wise sum, lazy."""
        return da.add(self.asarray(a), self.asarray(b))

    @override
    def bincount(
        self,
        x: Any,
        weights: Any | None = None,
        minlength: int = 0,
    ) -> Any:
        """``numpy.bincount`` semantics, lazy.

        ``dask.array.bincount`` needs a known ``minlength`` to give its output
        a known shape, so the length is taken from the data (one small
        compute of ``max(x)``) when it is not already at least that long.
        """
        x_backend = self.asarray(x)
        weights_backend = None if weights is None else self.asarray(weights)
        size = int(x_backend.size)
        needed = int(x_backend.max().compute()) + 1 if size else 0
        return da.bincount(
            x_backend, weights=weights_backend, minlength=max(minlength, needed)
        )

    @override
    def to_numpy(self, arr: Any) -> np.ndarray:
        """Convert to NumPy array.

        For Dask arrays, this triggers computation.

        Args:
            arr: Input array

        Returns:
            NumPy array
        """
        if isinstance(arr, da.Array):
            return np.asarray(arr.compute())
        return np.asarray(arr)

    # =========================================================================
    # Mathematical Operations
    # =========================================================================

    def _operand(self, x: Any, *, whole_axes: tuple[int, ...] = ()) -> Any:
        """Wrap ``x`` and merge the chunks of ``whole_axes`` into one.

        Under ``"whole_array"`` every axis is merged. An array derived through
        NumPy dispatch (``numpy.stack`` of Dask arrays becomes ``da.stack``)
        has one chunk per stacked input even when each input was one chunk, so
        the policy is re-established here, before a contraction or reduction.
        """
        arr = self.asarray(x)
        if self.chunks == "whole_array":
            whole_axes = tuple(range(arr.ndim))
        split = {
            axis % arr.ndim: -1
            for axis in whole_axes
            if arr.ndim and arr.numblocks[axis % arr.ndim] > 1
        }
        return arr.rechunk(split) if split else arr

    @override
    def matmul(self, a: Any, b: Any) -> Any:
        """Batched matrix product, lazy.

        The two matrix axes of each operand are always one chunk, whatever the
        chunking choice: ``da.matmul`` over a split contraction axis sums
        separate partial products, which differs from ``numpy.matmul`` in the
        last bits (measured: 2.2e-16 absolute in ``J_p C`` for a polarized
        coherency built by stacking its four components, with a ``D`` term).
        Batch axes keep their chunks.
        """
        return da.matmul(
            self._operand(a, whole_axes=(-2, -1)),
            self._operand(b, whole_axes=(-2, -1)),
        )

    @override
    def sum(self, x: Any, axis: int | None = None) -> Any:
        """Sum, lazy. Under ``"whole_array"`` the summed array is one chunk.

        With a byte limit a sum spanning several chunks is combined in Dask's
        tree order, which is the documented cost of that choice.
        """
        return da.sum(self._operand(x), axis=axis)

    @override
    def stable_sum(self, x: Any, axis: int) -> Any:
        """Sum along one axis with :func:`folded_sum`, lazy.

        Under ``"whole_array"`` the array is one chunk and the additions are
        the NumPy backend's. With a byte limit each chunk is folded and the
        partial sums are folded again, in an order the chunk boundaries set.
        """
        operand = self._operand(x)
        return da.reduction(
            operand,
            chunk=folded_sum,
            aggregate=folded_sum,
            axis=axis,
            dtype=operand.dtype,
        )

    @override
    def conjugate_transpose(self, a: Any) -> Any:
        """Hermitian conjugate.

        Args:
            a: Input matrix

        Returns:
            Conjugate transpose
        """
        a = self.asarray(a)
        return da.conj(da.swapaxes(a, -2, -1))

    @override
    def exp(self, x: Any) -> Any:
        """Exponential function.

        Args:
            x: Input array

        Returns:
            exp(x)
        """
        return da.exp(self.asarray(x))

    @override
    def sin(self, x: Any) -> Any:
        """Sine function.

        Args:
            x: Input array

        Returns:
            sin(x)
        """
        return da.sin(self.asarray(x))

    @override
    def cos(self, x: Any) -> Any:
        """Cosine function.

        Args:
            x: Input array

        Returns:
            cos(x)
        """
        return da.cos(self.asarray(x))

    # =========================================================================
    # Memory Management
    # =========================================================================

    @override
    def free_memory(self, arr: Any) -> None:
        """Free array memory.

        Args:
            arr: Array to free
        """
        # A Dask graph holds no device memory; dropping the reference is all.
        del arr

    @override
    def memory_info(self) -> dict[str, Any]:
        """Get memory information.

        Returns:
            Dictionary with memory stats
        """
        info: dict[str, Any] = {
            "backend": "dask",
            "mode": self.mode,
            "chunks": dask_chunks_label(self.chunks),
        }

        try:
            import psutil

            mem = psutil.virtual_memory()
            info.update(
                {
                    "total_bytes": mem.total,
                    "available_bytes": mem.available,
                    "used_bytes": mem.used,
                    "percent_used": mem.percent,
                }
            )
        except ImportError:
            info["note"] = "Install psutil for detailed memory info"

        return info

    @override
    def get_device_info(self) -> dict[str, Any]:
        """Get device information.

        Returns:
            Dictionary with device details
        """
        import platform

        info: dict[str, Any] = {
            "backend": "dask",
            "mode": self.mode,
            "dask_version": dask.__version__ if DASK_AVAILABLE else None,
            "chunks": dask_chunks_label(self.chunks),
            "architecture": platform.machine(),
            "device": "CPU",
        }

        try:
            import psutil

            info["cores_physical"] = psutil.cpu_count(logical=False)
            info["cores_logical"] = psutil.cpu_count(logical=True)
        except ImportError:
            pass

        if self.dask_client:
            try:
                scheduler_info = self.dask_client.scheduler_info()
                info["dask_workers"] = len(scheduler_info.get("workers", {}))
                info["dask_threads"] = sum(
                    w.get("nthreads", 1)
                    for w in scheduler_info.get("workers", {}).values()
                )
            except Exception:
                pass

        return info

    @override
    def synchronize(self, arr: Any = None) -> Any:
        """Wait for pending work and return the materialized array.

        NumPy arrays are already materialized. A Dask array is only a task
        graph, so an explicit array argument is computed here; without one there
        is nothing meaningful to wait for.
        """
        if arr is None:
            return None
        if isinstance(arr, da.Array):
            return np.asarray(arr.compute())
        return arr

    @override
    def get_config(self) -> dict[str, Any]:
        """Backend configuration, with the chunking choice."""
        config = super().get_config()
        config["chunks"] = dask_chunks_label(self.chunks)
        return config

    # =========================================================================
    # Removed surface
    # =========================================================================

    def __getattr__(self, item: str) -> Any:
        """Give the removed names an actionable error instead of a bare miss."""
        if item in {"jit_compile", "jit", "prange"}:
            raise AttributeError(
                f"DaskBackend.{item}: removed before v1.0; the backend formerly "
                "named 'numba' never compiled any kernel and had no caller for "
                "this helper. Use execution.backend=jax, whose ArrayBackend."
                "supports_compilation is True and whose ArrayBackend.compile "
                "is jax.jit."
            )
        raise AttributeError(
            f"{type(self).__name__!r} object has no attribute {item!r}"
        )

    # =========================================================================
    # Lifecycle
    # =========================================================================

    def shutdown(self):
        """Shutdown Dask client if active."""
        # ``getattr`` with a default, not ``self.dask_client``: ``__del__`` runs
        # even for an instance whose ``__init__`` rejected its arguments before
        # the attribute existed.
        client = getattr(self, "dask_client", None)
        if client:
            try:
                client.close()
            except Exception:
                pass
            self.dask_client = None

    def __del__(self):
        """Cleanup on deletion."""
        self.shutdown()


def is_dask_available() -> bool:
    """Check if Dask is available for distributed computing.

    Returns:
        True if Dask is installed
    """
    return DASK_AVAILABLE
