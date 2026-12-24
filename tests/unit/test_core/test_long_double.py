"""The canonical bytes of long-double arrays (row X1)."""

from __future__ import annotations

import numpy as np
import pytest

from radiosim.core.long_double import (
    LONG_DOUBLE_PADDING_BYTES,
    canonical_long_double,
    has_long_double_padding,
)

padded = pytest.mark.skipif(
    not has_long_double_padding(),
    reason="this platform's np.longdouble has no padding bytes",
)


@pytest.mark.parametrize(
    "dtype", ["float32", "float64", "complex64", "complex128", "int64", "bool"]
)
def test_every_other_dtype_is_returned_as_the_same_object(dtype: str) -> None:
    array = np.arange(6).astype(dtype).reshape(2, 3)
    assert canonical_long_double(array) is array


def test_without_padding_a_long_double_array_is_returned_as_it_is() -> None:
    array = np.arange(4, dtype=np.longdouble)
    if has_long_double_padding():
        pytest.skip("this platform's np.longdouble has padding bytes")
    assert LONG_DOUBLE_PADDING_BYTES == ()
    assert canonical_long_double(array) is array


@padded
def test_the_padding_offsets_are_the_bytes_a_store_leaves_alone() -> None:
    """Cross-check the format-derived offsets against what a store writes."""
    itemsize = np.dtype(np.longdouble).itemsize
    numerators = np.array([-1.0, 1.0 / 3.0, 7.25e300], dtype=np.longdouble)
    untouched = np.ones((numerators.size, itemsize), dtype=bool)
    for fill in (0x00, 0xFF):
        slots = np.full(numerators.size * itemsize, fill, dtype=np.uint8)
        # A ufunc stores each result into the slot itself (an assignment of a
        # long-double array would copy the source's padding along with it).
        np.divide(numerators, 7, out=slots.view(np.longdouble))
        untouched &= slots.reshape(numerators.size, itemsize) == fill
    measured = tuple(int(i) for i in np.flatnonzero(untouched.all(axis=0)))
    assert measured == LONG_DOUBLE_PADDING_BYTES


@padded
@pytest.mark.parametrize("dtype", [np.longdouble, np.clongdouble])
@pytest.mark.parametrize("order", ["=", ">"])
def test_padding_is_zeroed_and_values_kept(dtype: type, order: str) -> None:
    itemsize = np.dtype(np.longdouble).itemsize
    resolved = np.dtype(dtype).newbyteorder(order)
    values = (np.arange(12, dtype=np.longdouble) / 7 - 0.5).reshape(3, 4)
    if dtype is np.clongdouble:
        values = values + 1j * values[::-1]
    padding = list(LONG_DOUBLE_PADDING_BYTES)
    if order == ">":
        padding = [itemsize - 1 - offset for offset in padding]

    def with_leftovers(fill: int) -> np.ndarray:
        array = np.asarray(values).astype(resolved)
        slots = array.view(np.uint8).reshape(-1, itemsize)
        slots[:, padding] = fill  # what an earlier use of the buffer left
        return array

    array = with_leftovers(0xA5)
    canonical = canonical_long_double(array)

    assert canonical is not array
    assert canonical.dtype == resolved
    assert np.array_equal(canonical, array)
    assert not canonical.view(np.uint8).reshape(-1, itemsize)[:, padding].any()
    # Equal values, different leftovers: equal canonical bytes.
    other = with_leftovers(0x3C)
    assert other.tobytes() != array.tobytes()
    assert canonical_long_double(other).tobytes() == canonical.tobytes()


@padded
@pytest.mark.parametrize("dtype", [np.longdouble, np.clongdouble])
def test_a_zero_dimensional_array_is_handled(dtype: type[np.generic]) -> None:
    itemsize = np.dtype(np.longdouble).itemsize
    scalar = np.asarray(1.0 / 3.0, dtype=dtype)
    dirty = scalar.copy()
    dirty.reshape(-1).view(np.uint8).reshape(-1, itemsize)[
        :, list(LONG_DOUBLE_PADDING_BYTES)
    ] = 0xC3
    canonical = canonical_long_double(dirty)
    assert canonical.shape == ()
    assert canonical == scalar
    assert canonical.tobytes() == canonical_long_double(scalar).tobytes()
    padding = np.frombuffer(canonical.tobytes(), np.uint8).reshape(-1, itemsize)
    assert not padding[:, list(LONG_DOUBLE_PADDING_BYTES)].any()


@padded
def test_an_empty_or_non_contiguous_array_is_handled() -> None:
    empty = np.empty((0, 3), dtype=np.clongdouble)
    assert canonical_long_double(empty).shape == (0, 3)
    strided = (np.arange(20, dtype=np.longdouble) / 3)[::2]
    canonical = canonical_long_double(strided)
    assert canonical.flags.c_contiguous
    assert np.array_equal(canonical, strided)


@padded
def test_the_aperture_digest_encodes_long_doubles_with_zero_padding() -> None:
    from radiosim.core.beam.aperture import (
        _encode_float,  # pyright: ignore[reportPrivateUsage]
    )

    encoded = _encode_float(1.0 / 3.0, np.dtype(np.longdouble))
    itemsize = np.dtype(np.longdouble).itemsize
    assert len(encoded) == itemsize
    assert not any(encoded[offset] for offset in LONG_DOUBLE_PADDING_BYTES)


@padded
def test_the_benchmark_input_identity_ignores_long_double_padding() -> None:
    from radiosim.benchmarks.harness import perf001_input_identity_sha256

    itemsize = np.dtype(np.longdouble).itemsize
    values = np.arange(6, dtype=np.longdouble) / 7
    dirty = values.copy()
    dirty.view(np.uint8).reshape(-1, itemsize)[:, list(LONG_DOUBLE_PADDING_BYTES)] = (
        0x5A
    )
    manifest = {"schema_version": "x1.test.v1"}
    assert perf001_input_identity_sha256(
        manifest, [("flux", values)]
    ) == perf001_input_identity_sha256(manifest, [("flux", dirty)])
