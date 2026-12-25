"""Abstract base class for lower-level array computation backends.

This module defines the common array interface. Capability is backend- and
runtime-specific; implementing this interface does not prove that every
high-level Simulator kernel executes on the selected device.

Available implementations:
- NumPyBackend: CPU baseline, always available
- DaskBackend: NumPy operations with optional Dask arrays and client
- JAXBackend: JAX arrays on devices exposed by the installed JAX runtime
"""

from abc import ABC, abstractmethod
from collections.abc import Hashable, Sequence
from typing import TYPE_CHECKING, Any, Optional

import numpy as np
from typing_extensions import override

if TYPE_CHECKING:
    from radiosim.core.precision import PrecisionConfig


def bincount_at_weight_width(indices: Any, weights: Any, minlength: int = 0) -> Any:
    """``np.bincount`` for float weights wider than float64, at their width.

    ``np.bincount`` sums in float64 and refuses wider weights (an x86-64
    ``long double``). This sums them with ``np.add.at`` in the same index
    order, and refuses what ``np.bincount`` refuses: indices that are not a
    1-D integer array, negative indices, and weights of another length. The
    result is as long as ``np.bincount``'s, ``max(minlength, max index + 1)``.
    """
    index_array = np.asarray(indices)
    weight_array = np.asarray(weights)
    if index_array.ndim != 1:
        raise ValueError(
            f"bincount: indices must be 1-D, got {index_array.ndim} dimensions."
        )
    if index_array.size and index_array.dtype.kind not in "iub":
        raise TypeError(
            f"bincount: indices must be integers, got dtype {index_array.dtype}."
        )
    if weight_array.shape != index_array.shape:
        raise ValueError(
            "bincount: the weights and the indices do not have the same length "
            f"({weight_array.shape} and {index_array.shape})."
        )
    if index_array.size and int(index_array.min()) < 0:
        raise ValueError(
            "bincount: indices must have no negative elements (np.add.at would "
            "wrap them to the end)."
        )
    length = max(minlength, int(index_array.max()) + 1 if index_array.size else 0)
    sums = np.zeros(length, dtype=weight_array.dtype)
    np.add.at(sums, index_array, weight_array)
    return sums


class BackendNotAvailableError(Exception):
    """Raised when a requested backend is not available on this system."""

    pass


#: The four readings of a JAX device request.  ``cpu``, ``gpu`` and ``tpu`` are
#: strict requirements; ``runtime_default`` is whatever device the JAX runtime
#: itself defaults to (the GPU in a CUDA build, the CPU otherwise).
JAX_DEVICE_READINGS: tuple[str, ...] = ("cpu", "gpu", "tpu", "runtime_default")

#: The JAX device kinds whose devices are told apart by ``device_index``.  A
#: machine may hold several GPUs or TPU cores that differ in hardware, memory
#: and load, so which one runs is part of the request.
JAX_INDEXED_DEVICES: tuple[str, ...] = ("gpu", "tpu")


class JAXDeviceRequiredError(ValueError):
    """A JAX backend was requested without naming its device, or misnamed it.

    The same call otherwise runs on the CPU on one machine and on a GPU on
    another, and the two differ in the last bits, so the device has no default.
    The message names the four readings (:data:`JAX_DEVICE_READINGS`) and, for
    ``gpu`` and ``tpu``, the required ``device_index``.
    """


class ArrayBackend(ABC):
    """Abstract base class for array computation backends.

    All backends must implement this interface to ensure consistent behavior
    across the NumPy, NumPy/Dask, and JAX implementations.

    The abstraction provides a shared array surface across NumPy, optional
    Dask arrays, and JAX arrays. Callers must verify which scientific kernels
    use that surface before making device or performance claims.

    Attributes
    ----------
    precision : PrecisionConfig, optional
        Precision configuration for controlling dtypes throughout computation.

    Example usage:
        >>> from radiosim.backends import get_backend
        >>> backend = get_backend("auto")  # Auto-detect best available
        >>> xp = backend.xp  # Get array namespace (numpy-like API)
        >>> arr = backend.asarray([1, 2, 3])
        >>> result = backend.exp(arr)

        # With precision control:
        >>> from radiosim.core.precision import PrecisionConfig
        >>> backend = get_backend("numpy", precision=PrecisionConfig.mixed())
    """

    _precision: Optional["PrecisionConfig"] = None

    @property
    def precision(self) -> Optional["PrecisionConfig"]:
        """Get the precision configuration for this backend."""
        return self._precision

    @precision.setter
    def precision(self, value: Optional["PrecisionConfig"]) -> None:
        """Set the precision configuration for this backend."""
        self._precision = value
        if value is not None:
            # Validate precision for this backend
            warnings_list = value.validate_for_backend(self.backend_type)
            for warning in warnings_list:
                import warnings as warn_module

                warn_module.warn(warning, UserWarning, stacklevel=2)

    @property
    def backend_type(self) -> str:
        """Get the backend type name (numpy, jax, dask)."""
        # Extract base type from full name like "numpy-cpu", "jax-gpu-cuda:0[...]"
        return self.name.split("-")[0]

    @property
    def device_kind(self) -> str:
        """Kind of device this backend actually executes on.

        One of ``"cpu"``, ``"gpu"``, or ``"tpu"``. This is an execution fact
        recorded in :class:`~radiosim.core.result.BackendResultProvenance`, not
        a capability claim: the base default is ``"cpu"`` and only a backend
        that can prove otherwise from its runtime overrides it.
        """
        return "cpu"

    # =========================================================================
    # Compilation boundary
    # =========================================================================

    @property
    def supports_compilation(self) -> bool:
        """Whether :meth:`compile` returns a genuinely compiled callable.

        The base default is ``False``, so backend-agnostic code can opt into
        compilation without importing any accelerator library. A backend that
        reports ``True`` and then does not compile would be exactly the kind of
        unfulfilled capability claim.
        """
        return False

    def compile(self, func: Any) -> Any:
        """Return a compiled form of ``func``, or ``func`` itself.

        The base default is the identity, which is why every caller can use it
        unconditionally: the uncompiled function stays the reference
        implementation and is what NumPy and Dask always execute.
        """
        return func

    @property
    def compile_scope(self) -> Hashable | None:
        """What may share one compiled kernel with this backend, or ``None``.

        Two backends with equal scopes must give a kernel the same operations,
        whatever their other settings. ``None``, the default, shares nothing.
        """
        return None

    @property
    def elementwise_2x2_contraction(self) -> bool:
        """Whether the compiled contraction writes its 2x2 products out elementwise.

        ``False``, the default, keeps :meth:`matmul`, the reference arithmetic
        NumPy, Dask and the GPU run. The JAX backend on a CPU device returns
        ``True``: XLA's CPU runtime executes a batched ``2x2`` complex matrix
        product as one tiny matrix product per batch element, which made the
        compiled contraction about nine times slower than the same sums written
        as elementwise products (row P2, ``docs/user_guide/backends.rst``).
        """
        return False

    def get_real_dtype(
        self,
        component: str | None = None,
        sub_component: str | None = None,
    ) -> Any:
        """Get real dtype based on precision config.

        Parameters
        ----------
        component : str, optional
            ``default``, ``accumulation``, ``output``, ``sky_model`` (with
            ``sub_component``) or ``phase`` (always float64)
        sub_component : str, optional
            Sky-model component, with ``component="sky_model"``

        Returns
        -------
        dtype
            NumPy-compatible real dtype
        """
        if self._precision is None:
            return np.float64

        return self._precision.get_real_dtype(
            component or "default", sub_component, self.backend_type
        )

    def get_complex_dtype(
        self,
        component: str | None = None,
        sub_component: str | None = None,
    ) -> Any:
        """Get complex dtype based on precision config.

        Parameters
        ----------
        component : str, optional
            ``default``, ``accumulation``, ``output`` or ``phase`` (always
            complex128)
        sub_component : str, optional
            Unused; accepted for call-signature symmetry

        Returns
        -------
        dtype
            NumPy-compatible complex dtype
        """
        if self._precision is None:
            return np.complex128

        return self._precision.get_complex_dtype(
            component or "default", sub_component, self.backend_type
        )

    @property
    def default_real_dtype(self) -> Any:
        """Default real dtype based on precision config."""
        return self.get_real_dtype()

    @property
    def default_complex_dtype(self) -> Any:
        """Default complex dtype based on precision config."""
        return self.get_complex_dtype()

    @property
    @abstractmethod
    def name(self) -> str:
        """Backend identifier string.

        Returns:
            Human-readable name like 'numpy-cpu', 'dask-cpu[whole_array]', 'jax-gpu-cuda:0[NVIDIA GeForce RTX 3090]'
        """
        pass

    @property
    @abstractmethod
    def xp(self) -> Any:
        """Array namespace (numpy-like module).

        Returns:
            Module with numpy-compatible API (numpy, jax.numpy, etc.)
            Use this for array creation and operations.

        Example:
            >>> from radiosim.backends import get_backend
            >>> backend = get_backend("numpy")
            >>> xp = backend.xp
            >>> arr = xp.zeros((10, 10), dtype=complex)
            >>> complex(xp.sum(arr))
            0j
        """
        pass

    @abstractmethod
    def is_available(self) -> bool:
        """Check if this backend is available on the current system.

        Returns:
            True if backend can be used, False otherwise
        """
        pass

    # =========================================================================
    # Array Creation and Conversion
    # =========================================================================

    @abstractmethod
    def asarray(self, arr: Any, dtype: Any | None = None) -> Any:
        """Convert input to backend array.

        Args:
            arr: Input array-like (list, numpy array, etc.)
            dtype: Optional data type (e.g., np.complex128)

        Returns:
            Array on the backend device (CPU/GPU/TPU)
        """
        pass

    @abstractmethod
    def to_numpy(self, arr: Any) -> np.ndarray:
        """Convert backend array to NumPy array.

        This may involve copying data from device (GPU/TPU) to host (CPU).

        Args:
            arr: Backend array

        Returns:
            NumPy array on CPU
        """
        pass

    def zeros(self, shape: tuple[int, ...], dtype: Any | None = None) -> Any:
        """Create array of zeros.

        Args:
            shape: Array shape
            dtype: Data type (if None, uses precision config default)

        Returns:
            Zero-filled array on backend device
        """
        if dtype is None:
            dtype = self.default_real_dtype
        return self.xp.zeros(shape, dtype=dtype)

    def zeros_complex(self, shape: tuple[int, ...], dtype: Any | None = None) -> Any:
        """Create complex array of zeros.

        Args:
            shape: Array shape
            dtype: Complex data type (if None, uses precision config default)

        Returns:
            Zero-filled complex array on backend device
        """
        if dtype is None:
            dtype = self.default_complex_dtype
        return self.xp.zeros(shape, dtype=dtype)

    def ones(self, shape: tuple[int, ...], dtype: Any | None = None) -> Any:
        """Create array of ones.

        Args:
            shape: Array shape
            dtype: Data type (if None, uses precision config default)

        Returns:
            One-filled array on backend device
        """
        if dtype is None:
            dtype = self.default_real_dtype
        return self.xp.ones(shape, dtype=dtype)

    def eye(self, n: int, dtype: Any | None = None) -> Any:
        """Create identity matrix.

        Args:
            n: Matrix dimension (n x n)
            dtype: Data type (if None, uses precision config default)

        Returns:
            Identity matrix on backend device
        """
        if dtype is None:
            dtype = self.default_real_dtype
        return self.xp.eye(n, dtype=dtype)

    def eye_complex(self, n: int, dtype: Any | None = None) -> Any:
        """Create complex identity matrix (useful for Jones matrices).

        Args:
            n: Matrix dimension (n x n)
            dtype: Complex data type (if None, uses precision config default)

        Returns:
            Complex identity matrix on backend device
        """
        if dtype is None:
            dtype = self.default_complex_dtype
        return self.xp.eye(n, dtype=dtype)

    def batch_eye(
        self,
        batch_shape: tuple[int, ...],
        n: int,
        dtype: Any | None = None,
    ) -> Any:
        """Create a batch of identity matrices without item assignment.

        This helper avoids in-place diagonal writes, which are illegal for
        immutable array backends such as JAX.
        """
        identity = self.eye(n, dtype=dtype)
        return self.xp.broadcast_to(identity, (*batch_shape, n, n)).copy()

    def diagonal_matrix(self, diagonal: Any, dtype: Any | None = None) -> Any:
        """Create batched diagonal matrices from trailing-axis diagonals."""
        diagonal_array = self.asarray(diagonal, dtype=dtype)
        n = int(diagonal_array.shape[-1])
        eye = self.eye(n, dtype=diagonal_array.dtype)
        return diagonal_array[..., :, None] * eye

    def set_at(self, arr: Any, index: Any, value: Any) -> Any:
        """Return ``arr`` with ``value`` set at ``index``.

        NumPy and Dask arrays are updated in place. Immutable backends such as
        JAX use their functional ``.at[index].set(...)`` update API.

        This is a general-purpose helper and is deliberately *not* used to
        accumulate solver output: a per-cell functional update copies the whole
        cube on an immutable backend. The solvers assemble blocks with
        :meth:`stack` instead.
        """
        if hasattr(arr, "at"):
            return arr.at[index].set(value)
        arr[index] = value
        return arr

    def stack(self, arrays: Sequence[Any], axis: int = 0) -> Any:
        """Assemble equal-shaped arrays along a new axis.

        This is the solvers' one accumulation primitive. It is functional on
        every backend -- the inputs are never written to -- so a whole block of
        results is materialized in a single operation instead of ``O(T*B*F)``
        per-cell updates.

        Args:
            arrays: Sequence of arrays that share one shape and dtype.
            axis: Position of the new axis in the result.

        Returns:
            One array whose shape is the common input shape with ``axis``
            inserted, and whose dtype is the common input dtype.
        """
        return self.xp.stack(arrays, axis=axis)

    def add(self, a: Any, b: Any) -> Any:
        """Return the element-wise sum of two arrays in the backend domain.

        This is the hybrid solve mode's one summation primitive:
        component cubes are added
        while they are still backend arrays, before the single host transfer, so
        one canonical result is built per run.  Routing through the backend
        rather than Python ``+`` keeps the operation defined for array types
        whose ``__add__`` is not NumPy's.

        Args:
            a: First array.
            b: Second array, broadcastable against ``a``.

        Returns:
            The element-wise sum, in the backend's own array type.
        """
        return self.xp.add(a, b)

    def bincount(
        self,
        x: Any,
        weights: Any | None = None,
        minlength: int = 0,
    ) -> Any:
        """Count/bin values using the backend namespace."""
        x_backend = self.asarray(x)
        weights_backend = None if weights is None else self.asarray(weights)
        if self.xp is np:
            if weights_backend is not None:
                weights_np = np.asarray(weights_backend)
                if (
                    weights_np.dtype.kind == "f"
                    and np.finfo(weights_np.dtype).nmant > np.finfo(np.float64).nmant
                ):
                    # ``np.bincount`` sums in float64 and refuses wider weights
                    # (an x86-64 ``long double``): sum those at their own width,
                    # in the same index order, instead of rounding them away.
                    return bincount_at_weight_width(
                        np.asarray(x_backend), weights_np, minlength
                    )
            return np.bincount(
                np.asarray(x_backend),
                weights=(
                    None
                    if weights_backend is None
                    else np.asarray(weights_backend, dtype=np.float64)
                ),
                minlength=minlength,
            )
        try:
            return self.xp.bincount(
                x_backend,
                weights=weights_backend,
                length=minlength,
            )
        except TypeError:
            return self.xp.bincount(
                x_backend,
                weights=weights_backend,
                minlength=minlength,
            )

    # =========================================================================
    # Mathematical Operations
    # =========================================================================

    @abstractmethod
    def matmul(self, a: Any, b: Any) -> Any:
        """Matrix multiplication.

        Args:
            a: First matrix, shape (..., M, K)
            b: Second matrix, shape (..., K, N)

        Returns:
            Product matrix, shape (..., M, N)
        """
        pass

    @abstractmethod
    def conjugate_transpose(self, a: Any) -> Any:
        """Hermitian conjugate (conjugate transpose).

        Args:
            a: Input matrix, shape (..., M, N)

        Returns:
            Conjugate transpose, shape (..., N, M)
        """
        pass

    def conj(self, x: Any) -> Any:
        """Complex conjugate.

        Args:
            x: Input array

        Returns:
            Complex conjugate of input
        """
        return self.xp.conj(x)

    @abstractmethod
    def exp(self, x: Any) -> Any:
        """Exponential function.

        Args:
            x: Input array

        Returns:
            Element-wise exp(x)
        """
        pass

    @abstractmethod
    def sin(self, x: Any) -> Any:
        """Sine function.

        Args:
            x: Input array (radians)

        Returns:
            Element-wise sin(x)
        """
        pass

    @abstractmethod
    def cos(self, x: Any) -> Any:
        """Cosine function.

        Args:
            x: Input array (radians)

        Returns:
            Element-wise cos(x)
        """
        pass

    def sqrt(self, x: Any) -> Any:
        """Square root.

        Args:
            x: Input array

        Returns:
            Element-wise sqrt(x)
        """
        return self.xp.sqrt(x)

    def abs(self, x: Any) -> Any:
        """Absolute value.

        Args:
            x: Input array

        Returns:
            Element-wise ``|x|``
        """
        return self.xp.abs(x)

    def sum(self, x: Any, axis: int | None = None) -> Any:
        """Sum of array elements.

        Args:
            x: Input array
            axis: Axis along which to sum (None = all elements)

        Returns:
            Sum of elements
        """
        return self.xp.sum(x, axis=axis)

    def stable_sum(self, x: Any, axis: int) -> Any:
        """Sum along one axis, with rounding that does not grow with its length.

        The solvers' sum over sources. NumPy's own reduction of an axis that is
        not the contiguous one adds its terms one after another, so the NumPy
        and Dask backends override this with
        :func:`radiosim.backends.numpy_backend.folded_sum`. The base returns
        the backend's own reduction, which suits XLA: its CPU reduction stayed
        within 2e-16 of the exact sum up to 1,048,576 terms.

        Args:
            x: Input array
            axis: The axis to sum

        Returns:
            The sum, without ``axis``
        """
        return self.sum(x, axis=axis)

    # =========================================================================
    # Complex Number Operations
    # =========================================================================

    def complex_multiply(self, a: Any, b: Any) -> Any:
        """Complex multiplication (element-wise).

        Default implementation uses xp.multiply.
        Backends may override for optimization.

        Args:
            a: First array
            b: Second array

        Returns:
            Element-wise product a * b
        """
        return self.xp.multiply(a, b)

    def real(self, x: Any) -> Any:
        """Real part of complex array.

        Args:
            x: Complex array

        Returns:
            Real part
        """
        return self.xp.real(x)

    def imag(self, x: Any) -> Any:
        """Imaginary part of complex array.

        Args:
            x: Complex array

        Returns:
            Imaginary part
        """
        return self.xp.imag(x)

    # =========================================================================
    # Memory Management
    # =========================================================================

    @abstractmethod
    def free_memory(self, arr: Any) -> None:
        """Free array memory.

        Important for GPU backends to avoid memory leaks.
        CPU backends may simply delete the reference.

        Args:
            arr: Array to free
        """
        pass

    @abstractmethod
    def memory_info(self) -> dict[str, Any]:
        """Get memory usage statistics.

        Returns:
            Dictionary with memory info (keys vary by backend):
            - 'total_bytes': Total memory
            - 'available_bytes': Available memory
            - 'used_bytes': Used memory
            - For GPU: 'gpu_total_bytes', 'gpu_free_bytes'
        """
        pass

    @abstractmethod
    def get_device_info(self) -> dict[str, Any]:
        """Get device information.

        Returns:
            Dictionary with device info:
            - 'backend': Backend name
            - 'device': Device type ('CPU', 'GPU', 'TPU')
            - 'architecture': CPU architecture (x86_64, arm64)
            - For GPU: 'vendor', 'gpu_name', 'compute_capability'
        """
        pass

    # =========================================================================
    # Synchronization
    # =========================================================================

    def synchronize(self, arr: Any = None) -> Any:
        """Block until pending work on ``arr`` has completed, and return it.

        Important for backends whose operations are asynchronous or lazy: a
        timing measurement taken without this is a measurement of dispatch, not
        of computation.

        Passing the array whose completion is being awaited is the meaningful
        call. Without an argument a backend can only make a best-effort barrier,
        which for a lazy backend may be no barrier at all.

        Args:
            arr: Optional array to block on.

        Returns:
            ``arr``, materialized, or ``None`` when no array was given.
        """
        return arr

    # =========================================================================
    # Backend Info
    # =========================================================================

    @override
    def __repr__(self) -> str:
        """String representation."""
        return f"{self.__class__.__name__}(name='{self.name}')"

    def get_config(self) -> dict[str, Any]:
        """Get backend configuration.

        Returns:
            Dictionary with backend configuration for logging/reproducibility
        """
        config = {
            "name": self.name,
            "available": self.is_available(),
            "device_info": self.get_device_info(),
        }
        if self._precision is not None:
            config["precision"] = self._precision.model_dump()
        return config


def require_jax_device_request(
    device: object, device_index: object, *, call: str
) -> tuple[str, int | None]:
    """Check the shape of a JAX device request; return ``(device, device_index)``.

    Pure: it reads the two values and imports nothing, so a refusal does not
    depend on whether JAX is installed.  ``call`` names the call being checked
    in the message.

    Rules (no silent default anywhere):

    - ``device`` is required and is one of :data:`JAX_DEVICE_READINGS`.
    - ``device_index`` is required with ``gpu`` and ``tpu``: a non-negative
      integer, the JAX ``id`` of the device to use (``cuda:1`` is id 1).
    - ``device_index`` is refused with ``cpu`` (the CPU backend computes on the
      first CPU device JAX reports, ``cpu:0``) and with ``runtime_default``
      (the runtime, not the caller, picks that device).

    Raises
    ------
    JAXDeviceRequiredError
        For a missing or unknown device, a missing index with ``gpu`` or
        ``tpu``, or an index given with ``cpu`` or ``runtime_default``.
    """
    readings = ", ".join(repr(reading) for reading in JAX_DEVICE_READINGS)
    if device is None:
        raise JAXDeviceRequiredError(
            f"{call} requires device= naming the JAX device: one of {readings}. "
            "'cpu', 'gpu' and 'tpu' are strict (the call is refused when no such "
            "device is present, never moved to another; 'gpu' and 'tpu' also "
            "need device_index=); 'runtime_default' takes the device the JAX "
            "runtime defaults to (the GPU in a CUDA build, the CPU otherwise). "
            "The readings can differ in the last bits of a result, so there is "
            "no default; execution.jax.device is the config spelling."
        )
    if not isinstance(device, str) or device not in JAX_DEVICE_READINGS:
        raise JAXDeviceRequiredError(
            f"Unknown JAX device {device!r} in {call}; expected one of {readings}."
        )
    if device in JAX_INDEXED_DEVICES:
        if device_index is None:
            raise JAXDeviceRequiredError(
                f"{call} with device={device!r} requires device_index=, the JAX "
                f"id of the {device} to use (0 for cuda:0 on a GPU). A machine "
                "may hold several, so which one runs has no default; "
                "execution.jax.device_index is the config spelling."
            )
        if (
            isinstance(device_index, bool)
            or not isinstance(device_index, int)
            or device_index < 0
        ):
            raise JAXDeviceRequiredError(
                f"device_index must be a non-negative integer, got {device_index!r}."
            )
        return device, device_index
    if device_index is not None:
        meaning = (
            "the CPU backend computes on the first CPU device JAX reports"
            if device == "cpu"
            else "the JAX runtime, not the caller, picks that device"
        )
        raise JAXDeviceRequiredError(
            f"device_index is only valid with device='gpu' or 'tpu'; with "
            f"device={device!r} {meaning}. Remove device_index, or name 'gpu' "
            "or 'tpu'."
        )
    return device, None
