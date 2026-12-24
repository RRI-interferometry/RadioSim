"""Lower-level array backend management for RadioSim.

This module selects array implementations and optional devices. Backend or
device selection alone does not establish end-to-end acceleration or numerical
parity for every high-level simulation kernel.

Backends:
- numpy: CPU baseline, always available
- dask: NumPy operations on Dask arrays, computed once at the host transfer;
  the chunking choice is required (formerly named ``numba``; it never
  compiled anything)
- jax: JAX array operations on a device supported by the installed JAX runtime

Usage:

>>> from radiosim.backends import get_backend, list_backends
>>>
>>> # Discover the reported backend keys; NumPy is always available
>>> availability = list_backends()
>>> sorted(availability)
['dask', 'jax', 'jax_gpu', 'jax_tpu', 'numpy']
>>> availability["numpy"]
True
>>>
>>> # Select a backend explicitly.  ``"auto"`` is deterministic NumPy and
>>> # does not probe optional runtimes.
>>> backend = get_backend("numpy")
>>> backend.name
'numpy-cpu'
>>>
>>> # Use backend for computation
>>> xp = backend.xp
>>> arr = backend.asarray([1, 2, 3])
>>> result = backend.exp(arr)

With precision control:

>>> from radiosim.core.precision import PrecisionConfig
>>> get_backend("numpy", precision="mixed").name  # Use the mixed preset
'numpy-cpu'
>>> get_backend("numpy", precision=PrecisionConfig.double()).name
'numpy-cpu'

``PrecisionConfig.extended()`` requests
``float128``, which the NumPy backend rejects with
``BackendNotAvailableError`` on platforms that do not provide it (Apple
Silicon among them), so it is not shown as an executed example here.
"""

from typing import TYPE_CHECKING, Any, TypedDict, Union

from typing_extensions import Unpack

from radiosim.backends.base import (
    JAX_DEVICE_READINGS,
    ArrayBackend,
    BackendNotAvailableError,
    JAXDeviceRequiredError,
    require_jax_device_request,
)
from radiosim.backends.numpy_backend import NumPyBackend

if TYPE_CHECKING:
    from radiosim.backends.dask_backend import DaskChunks
    from radiosim.core.precision import PrecisionConfig

# Optional backends. ``jax_backend`` itself imports JAX lazily, so importing it
# here costs nothing beyond a module-spec lookup.
try:
    from radiosim.backends.jax_backend import JAXBackend, is_jax_available

    _jax_available = is_jax_available()
except ImportError:  # pragma: no cover - the module has no import-time deps
    JAXBackend = None
    _jax_available = False

    def is_jax_available() -> bool:
        return False


JAX_AVAILABLE = _jax_available

try:
    from radiosim.backends.dask_backend import DaskBackend, is_dask_available

    _dask_available = is_dask_available()
except ImportError:  # pragma: no cover - exercised only without Dask installed
    DaskBackend = None
    _dask_available = False

    def is_dask_available() -> bool:
        return False


DASK_AVAILABLE = _dask_available


class BackendOptions(TypedDict, total=False):
    """Keyword options :func:`get_backend` reads, by backend.

    ``mode``, ``n_workers``, ``scheduler_address`` and ``chunks`` go to
    :class:`DaskBackend`; ``device`` and ``device_index`` go to
    :class:`JAXBackend`;
    ``use_dask_arrays`` is the removed Dask flag, refused with guidance.
    """

    mode: str
    n_workers: int | None
    scheduler_address: str | None
    chunks: "DaskChunks"
    device: str | None
    device_index: int | None
    use_dask_arrays: object


def _require_supported_precision(
    precision: Union["PrecisionConfig", str] | None,
    backend_name: str,
) -> "PrecisionConfig":
    """Resolve precision and reject any backend dtype downgrade."""
    from radiosim.core.precision import resolve_precision

    resolved = resolve_precision(precision)
    issues = resolved.validate_for_backend(backend_name)
    if issues:
        raise BackendNotAvailableError(
            f"The {backend_name} backend cannot honor the requested precision: "
            + "; ".join(issues)
        )
    return resolved


def get_backend(
    name: str = "auto",
    precision: Union["PrecisionConfig", str] | None = None,
    **kwargs: Unpack[BackendOptions],
) -> ArrayBackend:
    """Get computation backend.

    Parameters
    ----------
    name : str
        Backend name:

        - "auto": deterministic NumPy selection. It never imports or probes
          JAX and never selects Dask.
        - "numpy" or "cpu": NumPy CPU backend (always available)
        - "dask": NumPy operations on Dask arrays; requires ``chunks``
          (``"whole_array"`` or a positive byte limit)
        - "jax": JAX arrays on the device named by the required ``device``
          (``"cpu"``, ``"gpu"``, ``"tpu"`` or ``"runtime_default"``); a bare
          ``get_backend("jax")`` raises :class:`JAXDeviceRequiredError`
        - "gpu": ``get_backend("jax", device="gpu", ...)``; requires
          ``device_index``
        - "tpu": ``get_backend("jax", device="tpu", ...)``; requires
          ``device_index``

        ``"numba"`` was removed before v1.0: that backend never compiled a
        kernel. Use ``"dask"`` or ``"numpy"``. None of these selections proves
        end-to-end Simulator device execution.
    precision : PrecisionConfig, str, or None
        Precision configuration. Can be:

        - None: Use the ``double`` precision preset
        - str: Preset name ("single", "mixed", "double", "extended")
        - PrecisionConfig: Full configuration object
    **kwargs
        Backend-specific options:

        - For dask: ``chunks`` (required: ``"whole_array"`` or the largest
          chunk in bytes), mode, n_workers, scheduler_address
        - For jax: ``device`` (required) and ``device_index`` (required with
          ``"gpu"`` and ``"tpu"``, refused with ``"cpu"`` and
          ``"runtime_default"``: the JAX id of the device, ``cuda:1`` is 1)

    Returns
    -------
    ArrayBackend
        Configured backend instance

    Raises
    ------
    BackendNotAvailableError
        If requested backend is unavailable, or the named JAX device (kind or
        index) is not present
    JAXDeviceRequiredError
        If a JAX selection does not name its device, or ``device_index`` is
        missing with ``"gpu"``/``"tpu"`` or given with another device
    ValueError
        If backend name is unknown

    Examples
    --------
    >>> # Deterministic automatic selection
    >>> backend = get_backend("auto")

    >>> # Force CPU (NumPy)
    >>> backend = get_backend("numpy")

    >>> # With precision control
    >>> backend = get_backend("numpy", precision="mixed")

    >>> # Dask arrays, one chunk per array
    >>> backend = get_backend("dask", chunks="whole_array")

    >>> # JAX on an explicitly requested device, when available
    >>> from radiosim.core.precision import PrecisionConfig
    >>> backend = get_backend("jax", device="cpu", precision=PrecisionConfig.mixed())
    """
    name = name.lower()

    if name == "auto":
        # Deterministic selection is deliberately separate from
        # explicit discovery. Precision resolution and NumPy validation do not
        # touch an optional backend module or runtime.
        resolved_precision = _require_supported_precision(precision, "numpy")
        return NumPyBackend(precision=resolved_precision)

    elif name in ("numpy", "cpu"):
        resolved_precision = _require_supported_precision(precision, "numpy")
        return NumPyBackend(precision=resolved_precision)

    elif name == "numba":
        raise ValueError(
            "Unknown backend 'numba': removed before v1.0; the backend never "
            "compiled any kernel. Use get_backend('dask', chunks=...) for the "
            "Dask-array backend or get_backend('numpy')."
        )

    elif name == "dask":
        resolved_precision = _require_supported_precision(precision, "dask")
        if not DASK_AVAILABLE or DaskBackend is None:
            raise BackendNotAvailableError(
                "Dask not available. Install with: pip install dask[complete]"
            )
        if "chunks" not in kwargs:
            raise ValueError(
                "get_backend('dask') requires chunks='whole_array' (one chunk "
                "per array) or chunks=<largest chunk in bytes>. The choice can "
                "change the last bits of a result, so it has no default; "
                "execution.dask.chunks is the config spelling."
            )
        if "use_dask_arrays" in kwargs:
            from radiosim.backends.dask_backend import (
                REMOVED_USE_DASK_ARRAYS_GUIDANCE,
            )

            raise TypeError(REMOVED_USE_DASK_ARRAYS_GUIDANCE)
        return DaskBackend(
            mode=kwargs.get("mode", "cpu"),
            n_workers=kwargs.get("n_workers"),
            scheduler_address=kwargs.get("scheduler_address"),
            precision=resolved_precision,
            chunks=kwargs["chunks"],
        )

    elif name in ("jax", "gpu", "tpu"):
        if name == "jax":
            requested_device = kwargs.get("device")
            call = "get_backend('jax')"
        else:
            # The aliases fix the device kind; a ``device`` kwarg would be a
            # second, possibly contradictory, answer to the same question.
            if kwargs.get("device") is not None:
                raise JAXDeviceRequiredError(
                    f"get_backend({name!r}) already names the device; pass "
                    f"device= only with get_backend('jax')."
                )
            requested_device = name
            call = f"get_backend({name!r})"
        device, device_index = require_jax_device_request(
            requested_device, kwargs.get("device_index"), call=call
        )
        resolved_precision = _require_supported_precision(precision, "jax")
        if not JAX_AVAILABLE or JAXBackend is None:
            raise BackendNotAvailableError(
                "JAX not available. In a RadioSim clone, `pixi install` "
                "provides CPU-only JAX. Outside Pixi:\n"
                "  pip install jax jaxlib\n"
                "The device-named extras were removed before 0.3.0: RadioSim "
                "ships no accelerator build, so supply a vendor JAX wheel "
                "yourself if you have a device."
            )
        # cpu/gpu/tpu are strict requirements in JAXBackend; runtime_default
        # was asked for by name.
        return JAXBackend(
            device=device, device_index=device_index, precision=resolved_precision
        )

    else:
        available = ["auto", "numpy", "cpu", "dask", "jax", "gpu", "tpu"]
        raise ValueError(f"Unknown backend '{name}'. Available: {available}")


def list_backends() -> dict[str, bool]:
    """List available backends.

    Returns:
        Dictionary mapping backend name to availability

    Examples:
        >>> backends = list_backends()
        >>> print(backends)
        {'numpy': True, 'dask': True, 'jax': True, 'jax_gpu': False,
         'jax_tpu': False}
    """
    backends = {
        "numpy": True,  # Always available
        "dask": DASK_AVAILABLE,
        "jax": False,
    }

    # Explicit discovery may initialize JAX. Probe accelerator plugins
    # independently because one failed plugin says nothing about the other.
    if JAX_AVAILABLE:
        try:
            import jax as _jax_module
        except Exception:
            backends["jax_gpu"] = False
            backends["jax_tpu"] = False
        else:
            # ``jax.devices`` returns ``list[xla_client.Device]``, a type from
            # jaxlib's compiled extension that the type checker cannot see;
            # only the list's truth value is read here.
            jax: Any = _jax_module
            try:
                backends["jax"] = bool(jax.devices())
            except Exception:
                backends["jax"] = False
            for key, device_kind in (("jax_gpu", "gpu"), ("jax_tpu", "tpu")):
                try:
                    backends[key] = bool(jax.devices(device_kind))
                except Exception:
                    backends[key] = False
    else:
        backends["jax_gpu"] = False
        backends["jax_tpu"] = False

    return backends


def get_backend_info() -> dict[str, dict[str, Any]]:
    """Get detailed information about all available backends.

    Returns:
        Dictionary with backend details

    Examples:
        >>> info = get_backend_info()
        >>> info["numpy"]["device"]
        'CPU'
    """
    info: dict[str, dict[str, Any]] = {}

    # NumPy (always available)
    try:
        backend = NumPyBackend()
        info["numpy"] = backend.get_device_info()
    except Exception as e:
        info["numpy"] = {"error": str(e)}

    # Dask
    if DaskBackend is not None:
        try:
            backend = DaskBackend(mode="cpu", chunks="whole_array")
            info["dask"] = backend.get_device_info()
        except Exception as e:
            info["dask"] = {"error": str(e)}

    # JAX
    if JAX_AVAILABLE and JAXBackend is not None:
        try:
            # Explicit discovery describes the runtime's own default device.
            backend = JAXBackend(device="runtime_default")
            info["jax"] = backend.get_device_info()
        except Exception as e:
            info["jax"] = {"error": str(e)}

    return info


__all__ = [
    # Base classes
    "ArrayBackend",
    "BackendNotAvailableError",
    "JAXDeviceRequiredError",
    "JAX_DEVICE_READINGS",
    # Backend implementations
    "NumPyBackend",
    "DaskBackend",
    "JAXBackend",
    # Factory functions
    "get_backend",
    "list_backends",
    "get_backend_info",
    # Availability checks
    "is_jax_available",
    "is_dask_available",
]
