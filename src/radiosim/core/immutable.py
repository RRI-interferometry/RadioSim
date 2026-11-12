"""Detached, read-only NumPy snapshots for public scientific boundaries."""

from collections.abc import Mapping
from types import MappingProxyType
from typing import cast

import numpy as np
from numpy.typing import NDArray


def readonly_array(value: NDArray[np.generic]) -> NDArray[np.generic]:
    """Copy an array into a bytes-backed buffer whose writes cannot be enabled.

    Shape, dtype and values are preserved, including empty and noncontiguous
    arrays. The snapshot owns its metadata independently of the input array.

    Parameters
    ----------
    value : ndarray
        Array to snapshot without modifying its buffer or flags.

    Returns
    -------
    ndarray
        A detached array whose immutable backing buffer prevents write access.

    Raises
    ------
    TypeError
        If the dtype contains Python objects.
    """
    array = np.asarray(value)
    if array.dtype.hasobject:
        raise TypeError("object arrays cannot form a read-only numeric snapshot")
    return np.ndarray(array.shape, dtype=array.dtype, buffer=array.tobytes(order="C"))


def readonly_array_mapping(
    values: Mapping[str, object],
) -> Mapping[str, NDArray[np.generic] | None]:
    """Copy a column mapping and its arrays, preserving absent optional values.

    Parameters
    ----------
    values : mapping
        Named NumPy columns or ``None`` for absent optional columns.

    Returns
    -------
    mapping
        A read-only mapping of detached, read-only array snapshots.

    Raises
    ------
    TypeError
        If a column is neither a NumPy array nor ``None``, or has object dtype.
    """
    copied: dict[str, NDArray[np.generic] | None] = {}
    for name, value in values.items():
        if value is None:
            copied[name] = None
        elif isinstance(value, np.ndarray):
            copied[name] = readonly_array(cast(NDArray[np.generic], value))
        else:
            raise TypeError(f"source array {name!r} must be a NumPy array or None")
    return MappingProxyType(copied)
