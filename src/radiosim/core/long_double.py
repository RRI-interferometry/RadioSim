"""The canonical bytes of a long-double array.

On x86-64 a ``np.longdouble`` is the x87 80-bit extended format stored in a
16-byte slot: ten bytes carry the value and six are padding.  An x87 store
writes only the ten, so the padding keeps whatever the buffer held before (a
fresh ``np.empty`` block, a reused allocation), and it differs from run to run
although every value is the same.  A digest or a file written from the raw
bytes then differs too.  :func:`canonical_long_double` returns an array of the
same values whose padding bytes are zero, so equal values give equal bytes.

Which bytes are padding is derived once, at import, from the format NumPy
reports (``np.finfo``), not assumed from the platform name.  Where ``np.longdouble`` is ``float64`` (macOS on arm64, Windows) or
IEEE binary128 (Linux on aarch64), every byte is written, no byte is padding
and the function returns its argument unchanged.  So the only arrays it can
ever change are long-double ones on a platform with padding, and on such a
platform only in bytes that carry no value.
"""

from __future__ import annotations

from typing import Final

import numpy as np
import numpy.typing as npt

__all__ = [
    "LONG_DOUBLE_PADDING_BYTES",
    "canonical_long_double",
    "has_long_double_padding",
]


def _measure_padding() -> tuple[int, ...]:
    """Return the byte offsets of one ``np.longdouble`` that carry no value bit.

    Read from the format NumPy reports, not from the platform's name: a sign
    bit, ``nexp`` exponent bits and ``nmant`` stored fraction bits, plus the
    explicit integer bit that only the x87 extended format stores (the one
    format with a 15-bit exponent and a 63-bit fraction).  The value occupies
    the low-order bytes of the slot; the rest is padding.
    """
    info = np.finfo(np.longdouble)
    itemsize = np.dtype(np.longdouble).itemsize
    explicit_integer_bit = 1 if (info.nexp, info.nmant) == (15, 63) else 0
    value_bits = 1 + info.nexp + info.nmant + explicit_integer_bit
    value_bytes = -(-value_bits // 8)
    low_order = range(value_bytes, itemsize)
    if np.little_endian:
        return tuple(low_order)
    return tuple(itemsize - 1 - offset for offset in low_order)


#: Byte offsets, within one ``np.longdouble``, that carry no part of the value
#: (``(10, 11, 12, 13, 14, 15)`` on x86-64; empty where there is no padding).
LONG_DOUBLE_PADDING_BYTES: Final[tuple[int, ...]] = _measure_padding()


def has_long_double_padding() -> bool:
    """Whether this platform's ``np.longdouble`` has padding bytes."""
    return bool(LONG_DOUBLE_PADDING_BYTES)


def canonical_long_double(array: npt.NDArray[np.generic]) -> npt.NDArray[np.generic]:
    """Return ``array`` with every long-double padding byte set to zero.

    A real ``np.longdouble`` or complex ``np.clongdouble`` array (either byte
    order) is copied to a C-contiguous array of the same dtype and its padding
    bytes are zeroed; the values, the dtype and the shape are unchanged.  Any
    other array, and any array on a platform without padding, is returned as it
    is, the same object, so a caller can apply this to every array it hashes or
    writes without changing a single byte of the others.
    """
    if not LONG_DOUBLE_PADDING_BYTES:
        return array
    dtype = array.dtype
    if dtype.type not in (np.longdouble, np.clongdouble):
        return array
    canonical = np.array(array, dtype=dtype, order="C", copy=True, subok=False)
    if canonical.size == 0:
        return canonical
    itemsize = np.dtype(np.longdouble).itemsize
    offsets = list(LONG_DOUBLE_PADDING_BYTES)
    if not dtype.isnative:
        # A byte-swapped slot holds the native bytes in reverse order.
        offsets = [itemsize - 1 - offset for offset in offsets]
    # ``reshape(-1)`` is a view of the C-contiguous copy (also of a 0-d one,
    # whose dtype NumPy will not reinterpret in place).
    slots = canonical.reshape(-1).view(np.uint8).reshape(-1, itemsize)
    slots[:, offsets] = 0
    return canonical
