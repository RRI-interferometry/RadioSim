"""The order of the sum over sources in the uncompiled contraction.

NumPy and Dask fold the source axis pairwise, entry ``h + i`` onto entry ``i``
with ``h`` the largest power of two below the length. Held here: the order
itself, its rounding against an exactly rounded sum, and that the result does
not depend on memory layout, appended zero-weight sources, or how many cells
share one call.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from radiosim.backends import get_backend
from radiosim.backends.numpy_backend import folded_sum
from radiosim.core.contraction import baseline_contraction
from radiosim.core.jones.baseline_errors import FeedSmearing


def _complex(rng: np.random.Generator, *shape: int) -> np.ndarray:
    return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)


def _written_out(terms: list[complex]) -> complex:
    """The documented order, one Python number at a time."""
    while len(terms) > 1:
        half = 1
        while 2 * half < len(terms):
            half *= 2
        terms = [
            terms[i] + terms[half + i] if half + i < len(terms) else terms[i]
            for i in range(half)
        ]
    return terms[0]


@pytest.mark.parametrize("size", [1, 2, 3, 5, 8, 13, 64, 100, 129])
@pytest.mark.parametrize("axis", [0, 1, -1])
def test_the_order_is_the_documented_one(size: int, axis: int) -> None:
    rng = np.random.default_rng(size)
    columns = _complex(rng, 3, size) * 10.0 ** rng.uniform(-8, 8, (3, size))
    values = columns if axis != 0 else columns.T
    before = values.copy()

    result = folded_sum(values, axis)

    assert result.tolist() == [_written_out(column.tolist()) for column in columns]
    np.testing.assert_array_equal(values, before)


def test_empty_axis_and_kept_axis() -> None:
    assert folded_sum(np.zeros((2, 0, 3), np.complex64), 1).dtype == np.complex64
    np.testing.assert_array_equal(folded_sum(np.zeros((2, 0, 3)), 1), np.zeros((2, 3)))
    assert folded_sum(np.ones((2, 5, 3)), (1,), keepdims=True).shape == (2, 1, 3)


@pytest.mark.parametrize("backend_name", ["numpy", "dask"])
def test_rounding_does_not_grow_with_the_source_count(backend_name: str) -> None:
    """262144 sources against ``math.fsum`` of the same rounded terms.

    Unit Jones matrices leave only the sum to round. A running sum, which is
    what reducing this axis with ``numpy.sum`` gives, is off by 7e-15.
    """
    kwargs: dict[str, Any] = {"chunks": "whole_array"} if backend_name == "dask" else {}
    backend = get_backend(backend_name, **kwargs)
    rng = np.random.default_rng(54)
    n_sources = 262_144
    jones = np.broadcast_to(np.eye(2, dtype=complex), (1, n_sources, 2, 2)).copy()
    stokes_i = rng.pareto(1.5, n_sources) + 0.1
    phase = np.exp(-2e-3j * np.pi * rng.uniform(size=(1, n_sources)))
    terms = (stokes_i * phase / 2.0)[0]
    exact = complex(math.fsum(terms.real), math.fsum(terms.imag))

    block = baseline_contraction(
        backend.asarray(jones),
        backend.asarray(jones),
        None,
        backend.asarray(phase),
        1.0,
        backend.asarray(stokes_i),
        backend=backend,
    )

    assert abs(backend.to_numpy(block)[0, 0, 0] - exact) <= 5e-16 * abs(exact)


def _operands(n_baselines: int, n_cells: int, n_sources: int) -> tuple[Any, ...]:
    rng = np.random.default_rng(n_sources)
    shape = (n_baselines, n_cells, n_sources)
    return (
        _complex(rng, *shape, 2, 2),
        _complex(rng, *shape, 2, 2),
        _complex(rng, *shape[1:], 2, 2),
        _complex(rng, *shape),
        rng.uniform(0.1, 1.0, shape),
        None,
        FeedSmearing(
            turns=rng.normal(size=shape),
            shifts=rng.normal(size=(n_baselines, n_cells, 4, 2, 2)),
            weights=_complex(rng, n_baselines, n_cells, 4, 2, 2),
        ),
    )


@pytest.mark.parametrize("smeared", [False, True])
def test_layout_and_appended_zeros_leave_the_bits(smeared: bool) -> None:
    backend = get_backend("numpy")
    jones_p, jones_q, coherency, phase, envelope, _, smearing = _operands(3, 2, 77)
    extra = (smearing,) if smeared else ()
    expected = baseline_contraction(
        jones_p, jones_q, coherency, phase, envelope, None, *extra, backend=backend
    )

    reordered = baseline_contraction(
        np.asfortranarray(jones_p),
        np.asfortranarray(jones_q),
        np.asfortranarray(coherency),
        np.asfortranarray(phase),
        np.asfortranarray(envelope),
        None,
        *(type(smearing)(*map(np.asfortranarray, smearing)) for _ in extra),
        backend=backend,
    )
    assert reordered.tobytes() == expected.tobytes()

    def padded(values: np.ndarray, axis: int, fill: str) -> np.ndarray:
        widths = [(0, 0)] * values.ndim
        widths[axis] = (0, 51)
        return np.pad(values, widths, mode=fill)  # type: ignore[call-overload]

    appended = baseline_contraction(
        padded(jones_p, 2, "edge"),
        padded(jones_q, 2, "edge"),
        padded(coherency, 1, "constant"),
        padded(phase, 2, "edge"),
        padded(envelope, 2, "edge"),
        None,
        *(s._replace(turns=padded(s.turns, 2, "edge")) for s in extra),
        backend=backend,
    )
    np.testing.assert_array_equal(appended, expected)


def test_a_smeared_cell_does_not_depend_on_its_call() -> None:
    """Above 256 KiB NumPy writes into an unnamed operand and swaps the factors.

    Twenty-five cells of 187 sources are past that size and one is not.
    """
    backend = get_backend("numpy")
    *operands, smearing = _operands(1, 25, 187)
    jones_p, jones_q, coherency, phase, envelope, _ = operands
    together = baseline_contraction(*operands, smearing, backend=backend)

    for cell in range(25):
        one = slice(cell, cell + 1)
        alone = baseline_contraction(
            jones_p[:, one],
            jones_q[:, one],
            coherency[one],
            phase[:, one],
            envelope[:, one],
            None,
            type(smearing)(*(values[:, one] for values in smearing)),
            backend=backend,
        )
        assert alone.tobytes() == together[:, one].tobytes()
