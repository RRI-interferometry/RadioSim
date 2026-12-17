"""Backend-cast helpers shared across the sky package.

Consolidates the ``None if x is None else backend.asarray(x)`` ternary that
was repeated ~10× across ``operations/convert.py`` and ``combine/healpix.py``
(spec item B1). Routing through a single helper keeps the optional-array,
optional-backend, optional-dtype handling consistent.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from radiosim.backends.base import bincount_at_weight_width

if TYPE_CHECKING:
    from radiosim.backends import ArrayBackend


def maybe_asarray(
    backend: ArrayBackend | None,
    x: Any,
    dtype: Any | None = None,
) -> Any:
    """Cast ``x`` to a backend (or numpy) array, preserving ``None``.

    Parameters
    ----------
    backend : ArrayBackend or None
        Array backend whose ``asarray`` is used when provided. When
        ``None``, :func:`numpy.asarray` is used instead.
    x : array-like or None
        Value to cast. Returned unchanged when ``None`` so optional
        payload arrays (Q/U/V maps, optional point columns) flow through
        untouched.
    dtype : dtype or None, optional
        Target dtype. ``None`` leaves the dtype to the caster.

    Returns
    -------
    array or None
        ``None`` when ``x is None``; otherwise ``backend.asarray(x,
        dtype=dtype)`` when ``backend`` is not None, else
        ``np.asarray(x, dtype=dtype)``.
    """
    if x is None:
        return None
    if backend is not None:
        return backend.asarray(x, dtype=dtype)
    return np.asarray(x, dtype=dtype)


def widens_float64(dtype: Any) -> bool:
    """Return whether ``dtype`` is a real float with more precision than float64.

    True only for an extended ``long double`` (80-bit x87 on x86-64, or a wider
    quad type); on arm64 macOS ``np.longdouble`` is float64 and this is False.
    """
    resolved = np.dtype(dtype)
    return (
        resolved.kind == "f" and np.finfo(resolved).nmant > np.finfo(np.float64).nmant
    )


def working_float_dtype(*values: Any) -> np.dtype:
    """Return the float dtype to compute in: float64 or the widest input.

    Sky arithmetic has always run in at least float64; an input stored wider
    (the ``extended`` preset's ``float128`` columns) widens it, so the user's
    precision is not rounded away. ``None`` entries are skipped and only the
    ``dtype`` attribute is read, so backend arrays are not transferred.
    """
    dtypes = [
        np.dtype(v.dtype) for v in values if v is not None and hasattr(v, "dtype")
    ]
    return np.dtype(np.result_type(np.float64, *dtypes))


def sum_per_pixel(
    ipix: Any,
    weights: Any,
    npix: int,
    backend: ArrayBackend | None,
) -> Any:
    """Sum per-source ``weights`` into ``npix`` pixels.

    Weights of float64 or narrower are summed by ``np.bincount`` in float64.
    ``np.bincount`` refuses wider weights (``casting='safe'``), so weights
    wider than float64 (the ``extended`` preset's ``float128`` on x86-64) are
    summed at their own width by ``np.add.at``, in the same index order
    (:func:`~radiosim.backends.base.bincount_at_weight_width`, which refuses
    the negative indices ``np.bincount`` refuses).
    """
    if backend is not None:
        return backend.bincount(ipix, weights=weights, minlength=npix)
    weights_np = np.asarray(weights)
    if widens_float64(weights_np.dtype):
        return bincount_at_weight_width(ipix, weights_np, npix)
    return np.bincount(
        ipix, weights=np.asarray(weights_np, dtype=np.float64), minlength=npix
    )
