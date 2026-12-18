"""NumPy-based CPU backend.

This is the default backend that is always available. It supports both
x86-64 and ARM architectures (including Apple Silicon).

Usage:

>>> from radiosim.backends import get_backend
>>> backend = get_backend("numpy")
>>> backend.name
'numpy-cpu'

With precision control:

>>> from radiosim.core.precision import PrecisionConfig
>>> get_backend("numpy", precision=PrecisionConfig.double()).name
'numpy-cpu'

``PrecisionConfig.extended()`` requests ``float128``, which this backend
rejects with ``BackendNotAvailableError`` wherever the platform does not
provide that dtype, so it is not shown as an executed example.
"""

import platform
from typing import TYPE_CHECKING, Any, Union

import numpy as np
from typing_extensions import override

from radiosim.backends.base import ArrayBackend

if TYPE_CHECKING:
    from radiosim.core.precision import PrecisionConfig


def folded_sum(
    x: Any, axis: int | tuple[int, ...], keepdims: bool = False
) -> np.ndarray:
    """Sum one axis pairwise, in an order fixed by the indices alone.

    With ``h`` the largest power of two below the length ``n``, entry ``h + i``
    is added to entry ``i``; the ``h`` results are folded the same way until one
    is left. Every term passes at most ``ceil(log2(n))`` additions, against
    ``n - 1`` for a running sum, so the rounding error does not grow with ``n``
    in practice.

    Each step is an elementwise addition. The result therefore depends neither
    on the memory layout of ``x`` nor on how NumPy splits a reduction, and
    zeros appended to the axis leave it unchanged (up to the sign of a zero),
    which is not true of ``numpy.sum`` over a contiguous axis.

    Parameters
    ----------
    x : array
        Array to sum. It is not modified.
    axis : int or tuple of one int
        The axis to sum; a one-element tuple is what ``dask.array.reduction``
        passes.
    keepdims : bool
        Keep the summed axis with length one.

    Returns
    -------
    ndarray
        The sum, in the dtype of ``x``.
    """
    values = np.asarray(x)
    if isinstance(axis, tuple):
        (axis,) = axis
    axis = axis % values.ndim
    size = values.shape[axis]
    if size == 0:
        return np.sum(values, axis=axis, keepdims=keepdims, dtype=values.dtype)

    def span(start: int, stop: int) -> tuple[slice, ...]:
        return (slice(None),) * axis + (slice(start, stop),)

    folded = values
    if size > 1:
        half = 1 << ((size - 1).bit_length() - 1)
        paired = size - half
        folded = np.empty(
            (*values.shape[:axis], half, *values.shape[axis + 1 :]), dtype=values.dtype
        )
        _ = np.add(
            values[span(0, paired)],
            values[span(half, size)],
            out=folded[span(0, paired)],
        )
        folded[span(paired, half)] = values[span(paired, half)]
        while half > 1:
            half //= 2
            folded[span(0, half)] += folded[span(half, 2 * half)]
    result = folded[span(0, 1)].copy()
    return result if keepdims else np.squeeze(result, axis=axis)


class NumPyBackend(ArrayBackend):
    """NumPy-based CPU backend.

    This backend uses NumPy for all array operations. It is always available
    and serves as the baseline implementation and fallback for other backends.

    Features:
    - Works on any platform with Python (x86, ARM, etc.)
    - Single-threaded by default (NumPy uses BLAS for some ops)
    - No additional dependencies required
    - Supports all NumPy dtypes including float128/complex256 (platform-dependent)
    - Full precision control support

    Example:
        >>> backend = NumPyBackend()
        >>> arr = backend.asarray([1, 2, 3], dtype=np.float64)
        >>> result = backend.exp(arr)

        # With precision control:
        >>> from radiosim.core.precision import PrecisionConfig
        >>> backend = NumPyBackend(precision=PrecisionConfig.mixed())
    """

    def __init__(
        self,
        precision: Union["PrecisionConfig", str] | None = None,
    ):
        """Initialize NumPy backend.

        Parameters
        ----------
        precision : PrecisionConfig, str, or None
            Precision configuration. Can be:
            - None: Use the ``double`` precision preset
            - str: Preset name ("single", "mixed", "double", "extended")
            - PrecisionConfig: Full configuration object
        """
        self._xp = np

        # Resolve and set precision
        if precision is not None:
            from radiosim.core.precision import resolve_precision

            self.precision = resolve_precision(precision)

    @property
    @override
    def name(self) -> str:
        """Backend name."""
        return "numpy-cpu"

    @property
    @override
    def xp(self) -> Any:
        """NumPy module."""
        return self._xp

    @override
    def is_available(self) -> bool:
        """NumPy is always available."""
        return True

    # =========================================================================
    # Array Creation and Conversion
    # =========================================================================

    @override
    def asarray(self, arr: Any, dtype: Any | None = None) -> np.ndarray:
        """Convert to NumPy array.

        Args:
            arr: Input array-like
            dtype: Optional data type

        Returns:
            NumPy array
        """
        return np.asarray(arr, dtype=dtype)

    @override
    def to_numpy(self, arr: Any) -> np.ndarray:
        """Convert to NumPy array (no-op for NumPy backend).

        Args:
            arr: Input array

        Returns:
            NumPy array
        """
        return np.asarray(arr)

    # =========================================================================
    # Mathematical Operations
    # =========================================================================

    @override
    def matmul(self, a: Any, b: Any) -> np.ndarray:
        """Matrix multiplication using NumPy.

        Uses optimized BLAS routines when available.

        Args:
            a: First matrix
            b: Second matrix

        Returns:
            Matrix product
        """
        return np.matmul(a, b)

    @override
    def stable_sum(self, x: Any, axis: int) -> np.ndarray:
        """Sum along one axis in the order :func:`folded_sum` defines."""
        return folded_sum(x, axis)

    @override
    def conjugate_transpose(self, a: Any) -> np.ndarray:
        """Hermitian conjugate.

        Args:
            a: Input matrix

        Returns:
            Conjugate transpose
        """
        # Use swapaxes for proper handling of batched matrices
        return np.conj(np.swapaxes(a, -2, -1))

    @override
    def exp(self, x: Any) -> np.ndarray:
        """Exponential function.

        Args:
            x: Input array

        Returns:
            exp(x)
        """
        return np.exp(x)

    @override
    def sin(self, x: Any) -> np.ndarray:
        """Sine function.

        Args:
            x: Input array

        Returns:
            sin(x)
        """
        return np.sin(x)

    @override
    def cos(self, x: Any) -> np.ndarray:
        """Cosine function.

        Args:
            x: Input array

        Returns:
            cos(x)
        """
        return np.cos(x)

    # =========================================================================
    # Memory Management
    # =========================================================================

    @override
    def free_memory(self, arr: Any) -> None:
        """Free array memory.

        For NumPy, we simply delete the reference and let Python's
        garbage collector handle the rest.

        Args:
            arr: Array to free
        """
        del arr

    @override
    def memory_info(self) -> dict[str, Any]:
        """Get system memory information.

        Returns:
            Dictionary with memory statistics
        """
        try:
            import psutil

            mem = psutil.virtual_memory()
            return {
                "total_bytes": mem.total,
                "available_bytes": mem.available,
                "used_bytes": mem.used,
                "percent_used": mem.percent,
            }
        except ImportError:
            # psutil not available, return basic info
            return {
                "note": "Install psutil for detailed memory info",
                "total_bytes": None,
                "available_bytes": None,
            }

    @override
    def get_device_info(self) -> dict[str, Any]:
        """Get CPU and system information.

        Returns:
            Dictionary with device details
        """
        info: dict[str, str | int | float | None] = {
            "backend": "numpy",
            "device": "CPU",
            "architecture": platform.machine(),
            "processor": platform.processor(),
            "platform": platform.platform(),
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
        }

        # Try to get more detailed CPU info
        try:
            import psutil

            info["cores_physical"] = psutil.cpu_count(logical=False)
            info["cores_logical"] = psutil.cpu_count(logical=True)
            info["memory_total_gb"] = round(
                psutil.virtual_memory().total / (1024**3), 2
            )
        except ImportError:
            pass

        return info

    # =========================================================================
    # Additional NumPy-specific methods
    # =========================================================================

    def einsum(self, subscripts: str, *operands: Any) -> np.ndarray:
        r"""Einstein summation convention.

        Useful for complex tensor operations in RIME calculations.

        Args:
            subscripts: Specifies the subscripts for summation
            \*operands: Input arrays

        Returns:
            Result of einsum operation
        """
        return np.einsum(subscripts, *operands)

    def broadcast_arrays(self, *args: Any) -> tuple[np.ndarray, ...]:
        r"""Broadcast arrays to common shape.

        Args:
            \*args: Arrays to broadcast

        Returns:
            Tuple of broadcasted arrays
        """
        return np.broadcast_arrays(*args)
