"""Detached, read-only NumPy snapshots for public scientific boundaries."""

import copy
import dataclasses
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any, cast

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
) -> Mapping[str, object]:
    """Copy a column mapping and its arrays, preserving absent optional values.

    A column may also be a frozen dataclass whose array fields are its data,
    such as the point-source ``piecewise`` and ``polarization_table`` blocks:
    it is rebuilt with a detached read-only snapshot of every array field, so
    no caller-owned buffer reaches the mapping through it either.

    Parameters
    ----------
    values : mapping
        Named NumPy columns, frozen dataclass blocks, or ``None`` for absent
        optional columns.

    Returns
    -------
    mapping
        A read-only mapping of detached, read-only snapshots.

    Raises
    ------
    TypeError
        If a column is neither a NumPy array, a frozen dataclass instance nor
        ``None``, or an array has object dtype.
    """
    copied: dict[str, object] = {}
    for name, value in values.items():
        if value is None:
            copied[name] = None
        elif isinstance(value, np.ndarray):
            copied[name] = readonly_array(cast(NDArray[np.generic], value))
        elif _is_frozen_dataclass_instance(value):
            copied[name] = _readonly_block(value)
        else:
            raise TypeError(
                f"source array {name!r} must be a NumPy array, a frozen "
                "dataclass block or None"
            )
    return MappingProxyType(copied)


def _readonly_block(value: object) -> object:
    """Return a shallow copy of a frozen dataclass with snapshot array fields.

    The block was validated when it was built, so it is copied without running
    its validators again: they would copy each snapshot into an ordinary array,
    whose write flag could be enabled again.
    """
    block = copy.copy(value)
    for field in dataclasses.fields(cast(Any, value)):
        item = getattr(value, field.name)
        if isinstance(item, np.ndarray):
            # The copy is frozen against rebinding; this fills it once.
            object.__setattr__(
                block, field.name, readonly_array(cast(NDArray[np.generic], item))
            )
    return block


def _is_frozen_dataclass_instance(value: object) -> bool:
    """Return whether ``value`` is an instance of a frozen dataclass."""
    if isinstance(value, type) or not dataclasses.is_dataclass(value):
        return False
    params = getattr(type(value), "__dataclass_params__", None)
    return bool(getattr(params, "frozen", False))
