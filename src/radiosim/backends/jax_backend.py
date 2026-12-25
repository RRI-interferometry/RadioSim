"""Lower-level JAX array backend.

Available devices depend on the installed JAX build and local runtime. Selecting
this backend controls its array operations; it does not establish that every
high-level Simulator kernel remains on that device.

Usage:
    >>> from radiosim.backends import get_backend
    >>> backend = get_backend("jax", device="cpu")
    >>> backend.name
    'jax-cpu-cpu:0'

With precision control:
    >>> from radiosim.core.precision import PrecisionConfig
    >>> backend = get_backend("jax", device="runtime_default", precision="mixed")

Note: JAX does not support float128/complex256. Precision configurations
requesting float128 will automatically fall back to float64 with a warning.
"""

import functools
import importlib.util
import re
from collections.abc import Hashable
from typing import TYPE_CHECKING, Any, Union

import numpy as np
from typing_extensions import override

from radiosim.backends.base import (
    ArrayBackend,
    BackendNotAvailableError,
    require_jax_device_request,
)

if TYPE_CHECKING:
    from radiosim.core.precision import PrecisionConfig

# JAX is imported lazily. A CPU-only JAX is a declared dependency of every
# standard pixi gate so backend parity is measured rather than skipped; importing
# it eagerly here would then put roughly a second of XLA start-up into the
# import graph of every caller that merely touches ``radiosim.backends``, including point-source runs
# that never select it. ``jax`` is treated like the other heavy optional
# dependencies (``healpy``, ``pyuvdata``): detected by spec, imported on first
# construction of this backend.
jax: Any = None
jnp: Any = None


def _load_jax() -> bool:
    """Import JAX on first use, caching the modules in this module's globals."""
    global jax, jnp
    if jax is not None:
        return True
    try:
        import jax as _jax
        import jax.numpy as _jnp
    except ImportError:
        return False
    jax = _jax
    jnp = _jnp
    return True


def _select_indexed_device(devices: Any, kind: str, device_index: int) -> Any:
    """Return the one device of ``devices`` whose JAX ``id`` is ``device_index``.

    Strict: an id the runtime does not report is refused with the ids it does
    report, and a device another process owns is refused, never replaced.
    """
    matches = [candidate for candidate in devices if int(candidate.id) == device_index]
    if not matches:
        present = sorted(int(candidate.id) for candidate in devices)
        raise BackendNotAvailableError(
            f"No JAX {kind} device has id {device_index}; this runtime reports "
            f"{kind} id(s) {present}. The run is refused rather than moved to "
            "another device. Note that CUDA_VISIBLE_DEVICES renumbers GPUs from 0."
        )
    if len(matches) > 1:
        raise BackendNotAvailableError(
            f"The JAX runtime reports {len(matches)} {kind} devices with id "
            f"{device_index}; the request does not name one device."
        )
    selected = matches[0]
    process_index = getattr(selected, "process_index", None)
    if process_index is not None and int(process_index) != int(jax.process_index()):
        raise BackendNotAvailableError(
            f"JAX {kind} id {device_index} belongs to process {process_index}, "
            f"not to this process ({jax.process_index()})."
        )
    return selected


#: Characters of the runtime's message kept in a probe refusal: XLA's first line
#: can carry a whole HLO instruction.
_PROBE_MESSAGE_CHARS = 300

#: An absolute path of two or more components with no space in it, starting
#: where a word starts (after whitespace, a quote, a bracket or ``=``, or at the
#: start), reduced to its last component. A slash inside a word (``CUDA/cuDNN``,
#: ``GPU/0``) or after a colon (a URL) never starts a match, and a match never
#: crosses whitespace, so no word without a ``/`` is ever removed.
_ABSOLUTE_PATH = re.compile(r"(?<![^\s'\"(\[=])(?:/[^\s/:'\"]+)+/([^\s/:'\"]+)")


def _machine_prefixes() -> list[tuple[str, str]]:
    """Known install locations of this machine, longest first, with stand-ins.

    The Python environment (``sys.prefix``, ``sys.base_prefix`` and their real
    paths), the home directory and the working directory, each only if it is
    an absolute path other than ``/``. They are replaced literally, so a space
    in them is handled exactly, with no guessing.
    """
    import os
    import sys
    from pathlib import Path

    found: dict[str, str] = {}

    def add(path: str, stand_in: str) -> None:
        for candidate in (path, os.path.realpath(path)):
            candidate = candidate.rstrip("/")
            # A relative or empty value (a HOME of ".") is not a location.
            if candidate.startswith("/") and candidate not in found:
                found[candidate] = stand_in

    add(sys.prefix, "<python-prefix>")
    add(sys.base_prefix, "<python-base-prefix>")
    try:
        add(str(Path.home()), "~")
    except (RuntimeError, KeyError):
        pass
    try:
        add(os.getcwd(), "<cwd>")
    except OSError:
        pass
    return sorted(found.items(), key=lambda item: len(item[0]), reverse=True)


def _without_machine_paths(text: str) -> str:
    """Cut the install locations of this machine out of a runtime message.

    Only a path that starts a word is treated: at the start of the line, or
    after whitespace, a quote, ``(``, ``[`` or ``=``. First the known prefixes
    of :func:`_machine_prefixes` are replaced literally where such a path
    starts with one; then any other such absolute path of two or more
    components without spaces is reduced to its last component
    (:data:`_ABSOLUTE_PATH`). Text that is not part of a path is never removed.
    Limits: a path that follows any other character (``:``, a backtick, ``<``,
    ``{``) is shown as it is; outside those prefixes a path with a space is
    shortened only up to its first space; Windows backslash paths are not
    treated, nor are URLs unless ``=``, ``(``, ``[`` or a quote inside one is
    followed by a path.
    """
    for prefix, stand_in in _machine_prefixes():
        pattern = re.compile(
            r"(?<![^\s'\"(\[=])" + re.escape(prefix) + r"(?=/|$|[\s'\":,;)\]])"
        )
        text = pattern.sub(stand_in, text)
    return _ABSOLUTE_PATH.sub(r"\1", text)


def _jax_runtime_error() -> type[Exception]:
    """Return the JAX runtime's error class on every JAX version RadioSim allows.

    JAX 0.4.34 made it public as ``jax.errors.JaxRuntimeError`` and deprecated
    its earlier name ``jax.lib.xla_client.XlaRuntimeError``, the same class.
    Only this one class is looked up; the probe never widens its catch.
    """
    public = getattr(jax.errors, "JaxRuntimeError", None)
    if public is not None:
        return public
    return jax.lib.xla_client.XlaRuntimeError


def _probe_elementwise(a: Any) -> Any:
    """Elementwise kernel of the GPU probe; XLA compiles it through ptxas."""
    return jnp.sin(a) * 2.0


def _probe_product(a: Any) -> Any:
    """Matrix product of the GPU probe; XLA sends it to cuBLAS."""
    return a @ a


def _refuse_a_gpu_that_cannot_compile(device: Any) -> None:
    """Run two tiny compiled operations on ``device``; refuse it if JAX fails.

    A JAX build can list a GPU it cannot compile for: JAX 0.10.2 with CUDA 13
    lists a compute capability 6.1 card (GTX 1080 Ti) and then fails at the
    first compiled operation with XLA's ``UNIMPLEMENTED: ... ptxas too old``.
    Without this check that happens mid-solve; with it the backend is refused
    at construction, never moved to another device.

    Only the JAX runtime's own failure (:class:`jax.errors.JaxRuntimeError`) is
    turned into a refusal. Anything else, a programming error included,
    propagates unchanged, because it says nothing about the device. The
    refusal's own message cuts paths; the runtime's exception stays chained as
    ``__cause__``, with its full original message, for debugging.
    """
    runtime_error = _jax_runtime_error()
    try:
        probe = jax.device_put(np.ones((2, 2), dtype=np.float64), device)
        # Most of a solve is elementwise kernels, which XLA compiles through
        # ptxas; a product goes to cuBLAS. Both must work.
        jax.block_until_ready(jax.jit(_probe_elementwise)(probe))
        jax.block_until_ready(jax.jit(_probe_product)(probe))
    except runtime_error as exc:
        capability = getattr(device, "compute_capability", None)
        kind = getattr(device, "device_kind", None)
        described = ", ".join(
            part
            for part in (
                str(kind) if kind else "",
                f"compute capability {capability}" if capability else "",
            )
            if part
        )
        text = str(exc).strip()
        message = _without_machine_paths(text.splitlines()[0]) if text else ""
        if len(message) > _PROBE_MESSAGE_CHARS:
            message = message[:_PROBE_MESSAGE_CHARS] + " [...]"
        raise BackendNotAvailableError(
            f"The JAX gpu device {device}"
            + (f" ({described})" if described else "")
            + " failed the probe run when the backend was built (a compiled "
            + "elementwise kernel and a 2x2 product); the run is refused, not "
            + f"moved to another device. The JAX runtime reported: {message}"
        ) from exc


#: ``jax.numpy`` functions that create an array from something other than a JAX
#: array, so that only their caller can say which device it belongs to.
_CREATION_FUNCTIONS = frozenset(
    {
        "arange",
        "array",
        "asarray",
        "empty",
        "eye",
        "full",
        "identity",
        "linspace",
        "ones",
        "zeros",
    }
)


class _JAXArrayNamespace:
    """The ``xp`` namespace of :class:`JAXBackend`.

    It is ``jax.numpy``, except that a newly created array is committed to the
    backend's device. JAX runs an operation whose operands are all uncommitted
    on the process default device, which in a CUDA build is the GPU even when
    the operands were created on the CPU.
    """

    def __init__(self, backend: "JAXBackend") -> None:
        self._backend = backend

    def __getattr__(self, item: str) -> Any:
        function = getattr(jnp, item)
        if item in _CREATION_FUNCTIONS:
            function = functools.partial(self._backend.on_device, function)
        # Cached on the instance, so ``__getattr__`` runs once per name.
        setattr(self, item, function)
        return function


class JAXBackend(ArrayBackend):
    """JAX array backend for a requested available device.

    This backend uses JAX for its own array operations. Device availability and
    behavior come from the installed JAX runtime.
    JAX provides:
    - Automatic differentiation (for Bayesian inference workflows)
    - JIT compilation
    - Vectorization

    Features:
    - Automatic device detection
    - XLA compilation
    - Gradient computation for optimization
    - Precision control (float32/float64 only; float128 falls back to float64)

    Example:
        >>> import jax.numpy as jnp
        >>> from radiosim.backends.jax_backend import JAXBackend
        >>> backend = JAXBackend(device="cpu")
        >>> arr = backend.asarray([1, 2, 3], dtype=jnp.float32)
        >>> backend.exp(arr).shape
        (3,)

        With precision control:

        >>> mixed = JAXBackend(
        ...     device="cpu", precision="mixed"
        ... )  # float32 outside the phase path
    """

    def __init__(
        self,
        *,
        device: str,
        device_index: int | None = None,
        precision: Union["PrecisionConfig", str] | None = None,
    ):
        """Initialize JAX backend.

        Parameters
        ----------
        device : str
            Required, one of ``'cpu'``, ``'gpu'``, ``'tpu'`` or
            ``'runtime_default'``. The first three are strict requirements and
            never fall back to another device; ``'runtime_default'`` takes the
            device the JAX runtime defaults to (``jax.devices()[0]``).
        device_index : int or None
            Required with ``'gpu'`` and ``'tpu'``, refused with ``'cpu'`` and
            ``'runtime_default'``: the JAX ``id`` of the device to use
            (``cuda:1`` is id 1). An id the runtime does not report is refused,
            never replaced by another device. ``'cpu'`` computes on the first
            CPU device JAX reports.
        precision : PrecisionConfig, str, or None
            Precision configuration. Can be:
            - None: Use the ``double`` precision preset
            - str: Preset name ("single", "mixed", "double", "extended")
            - PrecisionConfig: Full configuration object
            Note: float128 is not supported by JAX and falls back to float64.

        Raises
        ------
        JAXDeviceRequiredError
            If ``device`` is missing or unknown, ``device_index`` is missing
            with ``'gpu'`` or ``'tpu'``, or given with another device. Checked
            before JAX is imported.
        BackendNotAvailableError
            If JAX is not installed or the requested device is unavailable
        """
        device, device_index = require_jax_device_request(
            device, device_index, call="JAXBackend()"
        )
        try:
            loaded = _load_jax()
        except Exception as exc:
            raise BackendNotAvailableError(
                "The installed JAX runtime could not be initialized."
            ) from exc
        if not loaded:
            raise BackendNotAvailableError(
                "JAX not installed. Standard pixi gates declare CPU-only\n"
                "jax/jaxlib, so `pixi install` is the supported fix. Outside pixi:\n"
                "  pip install jax jaxlib\n"
                "There is no device-named extra: a CUDA, ROCm or TPU build is\n"
                "the vendor's JAX wheel, installed directly."
            )

        # RadioSim's default compute/output paths use float64/complex128. JAX
        # disables x64 by default, so enable it before creating backend arrays
        # to honor the dtype contract instead of silently truncating requested
        # dtypes.
        try:
            jax.config.update("jax_enable_x64", True)
        except Exception as exc:
            raise BackendNotAvailableError(
                "The installed JAX runtime could not enable x64 support."
            ) from exc

        self._device_type = device
        self._device_index = device_index
        self._xp = _JAXArrayNamespace(self)
        self._compiled_calls = 0

        # Query no platform when the caller asked for JAX's runtime default.
        # Named devices are requirements, not preferences.
        try:
            self.devices = (
                jax.devices() if device == "runtime_default" else jax.devices(device)
            )
        except Exception as exc:
            raise BackendNotAvailableError(
                f"The JAX {device} device requirement is unavailable."
            ) from exc
        if not self.devices:
            raise BackendNotAvailableError(f"No JAX {device} devices are available.")
        actual_platforms = sorted(
            {str(candidate.platform) for candidate in self.devices}
        )
        unsupported = set(actual_platforms) - {"cpu", "gpu", "tpu"}
        if unsupported:
            raise BackendNotAvailableError(
                "The JAX runtime reported unsupported device platform(s) "
                f"{sorted(unsupported)}; expected cpu, gpu, or tpu."
            )
        if device != "runtime_default" and any(
            str(candidate.platform) != device for candidate in self.devices
        ):
            raise BackendNotAvailableError(
                f"The JAX {device} device requirement resolved to "
                f"{actual_platforms}, so the runtime result was rejected."
            )
        if device_index is None:
            self.device = self.devices[0]
        else:
            self.device = _select_indexed_device(self.devices, device, device_index)
        if str(self.device.platform) == "gpu":
            _refuse_a_gpu_that_cannot_compile(self.device)

        # Resolve and set precision (with float128 fallback warning)
        if precision is not None:
            from radiosim.core.precision import resolve_precision

            self.precision = resolve_precision(precision)

    @property
    @override
    def name(self) -> str:
        """Backend name naming the device this backend computes on.

        ``jax-<platform>-<device>``, then the device's hardware kind in brackets
        when it says more than the platform: ``jax-cpu-cpu:0`` or
        ``jax-gpu-cuda:0[NVIDIA GeForce RTX 3090]``. Every part is read from the
        accepted live device, never from the request or from the process default
        backend, which in a CUDA build is the GPU even for a ``cpu`` backend.
        The result's backend provenance records this string as
        ``actual_backend``.
        """
        platform = str(self.device.platform)
        name = f"jax-{platform}-{self.device}"
        try:
            kind = str(self.device.device_kind)
        except Exception:
            kind = ""
        if kind and kind.lower() != platform:
            name += f"[{kind}]"
        return name

    @property
    @override
    def xp(self) -> Any:
        """``jax.numpy``, with new arrays committed to this backend's device."""
        return self._xp

    def on_device(self, create: Any, *args: Any, **kwargs: Any) -> Any:
        """Return ``create(*args, **kwargs)`` committed to this backend's device.

        ``jax.default_device`` alone only says where the new array is stored. The
        array stays uncommitted, and the next operation on it runs on the process
        default device. Committing it with ``jax.device_put`` makes every later
        operation follow the array.
        """
        with jax.default_device(self.device):
            return jax.device_put(create(*args, **kwargs), self.device)

    @property
    @override
    def device_kind(self) -> str:
        """Device kind actually in use: ``'cpu'``, ``'gpu'``, or ``'tpu'``.

        Read from the accepted live JAX device rather than from the request.
        Construction rejects an unsupported or mismatched platform, and an
        explicit device requirement never falls back.
        """
        return str(self.device.platform)

    @property
    @override
    def supports_compilation(self) -> bool:
        """JAX compiles. See :meth:`compile`."""
        return True

    @override
    def compile(self, func: Any) -> Any:
        """Return an XLA-compiled form of ``func`` via :func:`jax.jit`.

        This is the only compilation entry point the solvers use (the GPU probe
        at construction calls :func:`jax.jit` on two tiny functions).  The
        direct-sum solvers apply it to the contraction, batched over baselines
        and over blocks of channels and time steps (``core/contraction.py``); the
        m-mode solver to its two dense stages, the per-``m`` block contraction and
        the exposure synthesis (``core/mmode/solver.py``). The uncompiled functions
        remain the reference.

        JAX keys its executables on the identity of ``func`` and on the operand
        shapes, dtypes and devices, so compiling one function object again costs
        nothing for a signature already seen.

        The returned function counts its calls in :attr:`compiled_calls`, so a
        run can record whether the compiled kernel actually ran rather than
        whether it could have.
        """
        compiled = jax.jit(func)

        @functools.wraps(func)
        def counted(*args: Any, **kwargs: Any) -> Any:
            self._compiled_calls += 1
            return compiled(*args, **kwargs)

        return counted

    @property
    @override
    def compile_scope(self) -> Hashable:
        """The class and the contraction's formulation.

        Instances with the same :attr:`elementwise_2x2_contraction` trace a
        kernel to the same operations: device and dtypes reach a kernel through
        its operands, and JAX keys its own cache on both. A CPU and a GPU
        backend in one process therefore get leaves of their own.
        """
        return (type(self), self.elementwise_2x2_contraction)

    @property
    @override
    def elementwise_2x2_contraction(self) -> bool:
        """``True`` on a CPU device, ``False`` on a GPU or TPU.

        On XLA's CPU runtime a batched ``2x2`` complex ``dot_general`` runs one
        tiny matrix product per batch element. Row P2 measured the compiled
        contraction at 15.3 s of a 21.2 s solve (37 antennas, 1000 sources) and
        the same products written out elementwise at 1.74 s, on the same
        operands. The bits are those of the ``dot`` where the Jones matrices and
        coherencies are diagonal and differ otherwise, over 44 corpus documents,
        by up to 4.4e-16 of the largest visibility at ``double`` and 2.9e-7 at
        ``single`` (float32 round-off). Read from the resolved
        device, so validation never asks. The GPU keeps :meth:`matmul` at
        ``Precision.HIGHEST``, so its arithmetic is unchanged.
        """
        return str(self.device.platform) == "cpu"

    @property
    def compiled_calls(self) -> int:
        """Calls made so far to functions this backend compiled.

        The count only grows. Solver worker threads share it without a lock, so
        two concurrent calls may count once; it is exact about whether any
        compiled call happened between two readings, which is what
        ``compilation_used`` in a result records.
        """
        return self._compiled_calls

    @override
    def is_available(self) -> bool:
        """Check if JAX is available with devices."""
        return jax is not None and len(self.devices) > 0

    # =========================================================================
    # Array Creation and Conversion
    # =========================================================================

    @override
    def asarray(self, arr: Any, dtype: Any | None = None) -> Any:
        """Convert to JAX array on target device.

        Args:
            arr: Input array-like
            dtype: Optional data type

        Returns:
            JAX array committed to the device, so that what is computed from it
            stays there

        An array that already is what the call asks for -- a concrete,
        strongly typed array of that dtype, committed to this device and to it
        alone -- is returned as it is: ``jnp.asarray`` and ``jax.device_put``
        would return it unchanged, after two dispatches and a device context.
        A small solve made about 500 such calls (row P2). Only on a CPU device
        (:attr:`elementwise_2x2_contraction`, read from the resolved device):
        a GPU or TPU keeps the code path it was measured on.
        """
        if (
            self.elementwise_2x2_contraction
            and isinstance(arr, jax.Array)
            and not isinstance(arr, jax.core.Tracer)
            and not arr.weak_type
            and arr.committed
            and (dtype is None or arr.dtype == np.dtype(dtype))
            and arr.devices() == {self.device}
        ):
            return arr
        return self.on_device(jnp.asarray, arr, dtype=dtype)

    @override
    def to_numpy(self, arr: Any) -> np.ndarray:
        """Convert JAX array to NumPy (copies from device).

        Args:
            arr: JAX array

        Returns:
            NumPy array on CPU
        """
        # JAX arrays can be converted directly
        return np.asarray(arr)

    # =========================================================================
    # Mathematical Operations
    # =========================================================================

    @override
    def matmul(self, a: Any, b: Any) -> Any:
        """Matrix multiplication on the selected JAX device.

        The precision is asked for explicitly: at JAX's default, XLA may compute
        a ``complex64`` product on an NVIDIA GPU in TF32, which keeps 10 of
        ``float32``'s 23 mantissa bits.

        Args:
            a: First matrix
            b: Second matrix

        Returns:
            Matrix product
        """
        return jnp.matmul(a, b, precision=jax.lax.Precision.HIGHEST)

    @override
    def conjugate_transpose(self, a: Any) -> Any:
        """Hermitian conjugate.

        Args:
            a: Input matrix

        Returns:
            Conjugate transpose
        """
        return jnp.conj(jnp.swapaxes(a, -2, -1))

    @override
    def exp(self, x: Any) -> Any:
        """Exponential function.

        Args:
            x: Input array

        Returns:
            exp(x)
        """
        return jnp.exp(x)

    @override
    def sin(self, x: Any) -> Any:
        """Sine function.

        Args:
            x: Input array

        Returns:
            sin(x)
        """
        return jnp.sin(x)

    @override
    def cos(self, x: Any) -> Any:
        """Cosine function.

        Args:
            x: Input array

        Returns:
            cos(x)
        """
        return jnp.cos(x)

    # =========================================================================
    # Memory Management
    # =========================================================================

    @override
    def free_memory(self, arr: Any) -> None:
        """Free device memory.

        JAX handles memory via XLA runtime. Deleting reference
        allows garbage collection.

        Args:
            arr: Array to free
        """
        del arr

    @override
    def memory_info(self) -> dict[str, Any]:
        """Get device memory information.

        Returns:
            Dictionary with memory info. Where the device counts its allocations
            (a GPU does, the CPU does not), ``device_bytes_in_use``,
            ``device_peak_bytes_in_use`` and ``device_bytes_limit`` are the JAX
            allocator's figures. The peak is over the whole process so far, and
            the limit is the share of the device JAX reserved, not its size.
        """
        info: dict[str, Any] = {
            "backend": "jax",
            "platform": self.device.platform,
            "note": "JAX manages memory automatically via XLA",
        }

        # Try to get more detailed info for GPU
        if self.device.platform == "gpu":
            try:
                # This works for some JAX installations
                info["device_kind"] = self.device.device_kind
            except Exception:
                pass

        stats: dict[str, Any] = self.device.memory_stats() or {}
        for key in ("bytes_in_use", "peak_bytes_in_use", "bytes_limit"):
            if key in stats:
                info[f"device_{key}"] = int(stats[key])

        return info

    @override
    def get_device_info(self) -> dict[str, Any]:
        """Get detailed device information.

        Returns:
            Dictionary with device details
        """
        platform = self.device.platform
        try:
            backend = jax.default_backend()
        except Exception:
            backend = "unknown"

        info = {
            "backend": "jax",
            "device": platform.upper(),
            "platform": backend,
            "device_id": self.device.id,
            "num_devices": len(self.devices),
        }

        # Add device kind if available
        try:
            info["device_kind"] = self.device.device_kind
        except Exception:
            pass

        # Add platform-specific vendor info
        if platform == "gpu":
            if backend == "cuda":
                info["vendor"] = "NVIDIA"
            elif backend == "rocm":
                info["vendor"] = "AMD"
            elif backend == "metal":
                info["vendor"] = "Apple"
            elif backend == "oneapi":
                info["vendor"] = "Intel"
        elif platform == "tpu":
            info["vendor"] = "Google"

        return info

    @override
    def synchronize(self, arr: Any = None) -> Any:
        """Block until ``arr`` is materialized on the device, and return it.

        JAX dispatch is asynchronous, so a timing measurement that does not
        block on the array it produced measures dispatch, not computation.
        A naive implementation would block on a freshly constructed throwaway
        constant (``jax.block_until_ready(jnp.array(0))``), which completes
        immediately and orders nothing, making every JAX timing number
        meaningless, so this method blocks on the array itself.

        Args:
            arr: Array to block on. Omitting it keeps the previous best-effort
                behavior, which does **not** order the caller's own work.

        Returns:
            ``arr`` once ready, or ``None`` when no array was given.
        """
        if arr is None:
            jax.block_until_ready(jnp.array(0))
            return None
        return jax.block_until_ready(arr)


def is_jax_available() -> bool:
    """Check if JAX is available, without importing it.

    Returns:
        True if JAX is installed
    """
    if jax is not None:
        return True
    try:
        return importlib.util.find_spec("jax") is not None
    except (ImportError, ValueError):  # pragma: no cover - broken install
        return False
