"""The one place a Jones chain is evaluated for a solver.

If the point solver composed a :class:`~radiosim.core.jones.chain.JonesChain`
while the HEALPix solver built its own constant ``H_p @ C_p`` product, a term
added to the chain would apply to point sources and silently **not** to diffuse
sky -- the
failure mode that makes a forward model quietly wrong rather than loudly broken.

:func:`evaluate_antenna_jones` closes that permanently.  Both solvers call this
function and nothing else to obtain per-antenna Jones matrices, so there is
exactly one composition site and no term can reach one sky representation
without reaching the other.

The chain evaluation stays host-orchestrated and is deliberately *not* pushed
into the compiled kernel: the direct-sum solvers compile exactly one kernel
(``core/contraction.py``; the m-mode dense stages are the only other
``backend.compile`` call site), and the chain calls into astropy-derived
quantities and, for ``E``, pyuvdata interpolation.  This module does not widen
that boundary, add another ``backend.compile`` call site, or change the
kernel's signature.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import numpy.typing as npt

from radiosim.core.jones.directions import DirectionBatch

if TYPE_CHECKING:
    from radiosim.core.jones.base import JonesTerm
    from radiosim.core.jones.chain import JonesChain

__all__ = ["JonesTermMemo", "evaluate_antenna_jones"]


def _host_array(value: Any) -> npt.NDArray[Any] | None:
    """``value`` as a host NumPy array, or ``None`` for any other array type."""
    return cast("npt.NDArray[Any]", value) if isinstance(value, np.ndarray) else None


class JonesTermMemo:
    """One solver call's store of chain factors that repeat between its calls.

    A solver evaluates the chain once per antenna, channel and time step.  Two
    kinds of factor come out the same every time and are kept here instead of
    being rebuilt:

    - the ``(1, 2, 2)`` identity seed of the product, one per dtype;
    - the matrix of a direction-independent term (``G``, ``B``, ``Rc``, ``Kd``,
      ``X``, ``D``, ``C``, ``H``) for one antenna, at every time step when the
      term declares it is not time dependent and at every channel when it
      declares it is not frequency dependent (``JonesTerm.is_time_dependent``,
      ``is_frequency_dependent``; their truth is tested term by term).

    A direction-dependent term is always evaluated: its batch is a new set of
    directions at every time step.

    Antennas whose matrix of one term is equal to the bit (the same receptor
    on every antenna, say) are handed one shared array, and within one cell
    (one channel of one time step) a product of two arrays that has been formed
    for one antenna is reused for the next (:meth:`product`).  With one beam
    and one receptor for the whole array every antenna's chain is then one
    product, formed once per cell.  The operands of every product are the same
    values in the same order as before, so the result is the same to the bit;
    only repeats of an identical computation are left out.

    The value handed back is the array the first evaluation returned, so every
    product is formed from the same operands in the same order as without the
    memo, and the result is the same to the bit.  A NumPy value is made
    read-only, so a caller that tried to write into a shared factor would fail
    instead of changing another cell.  The memo holds the terms it has seen, so
    their identities stay valid for its lifetime.

    Solver worker threads share one memo; two threads that miss the same entry
    both evaluate it and one value is kept, which changes nothing because the
    evaluation is pure.
    """

    __slots__ = ("_canonical", "_lock", "_seeds", "_values")

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._seeds: dict[str, Any] = {}
        self._values: dict[tuple[Any, ...], tuple[Any, Any]] = {}
        self._canonical: dict[tuple[Any, ...], Any] = {}

    @staticmethod
    def _frozen(value: Any) -> Any:
        array = _host_array(value)
        if array is not None:
            array.flags.writeable = False
        return value

    def seed(self, backend: Any, dtype: Any) -> Any:
        """Return the ``(1, 2, 2)`` identity in ``dtype`` on ``backend``."""
        key = str(np.dtype(dtype))
        value: Any = self._seeds.get(key)
        if value is None:
            value = self._frozen(backend.batch_eye((1,), 2, dtype=dtype))
            with self._lock:
                value = self._seeds.setdefault(key, value)
        return value

    def term_value(
        self,
        term: JonesTerm,
        *,
        antenna_idx: int,
        directions: DirectionBatch,
        frequency_hz: float,
        freq_idx: int,
        time_idx: int,
        dtype: Any,
        evaluate: Callable[[], Any],
    ) -> Any:
        """Return ``evaluate()``, or the value an earlier equal call returned.

        ``evaluate`` is ``term.compute_jones_batch`` at these arguments.
        """
        if term.is_direction_dependent:
            if term.is_frequency_dependent:
                return evaluate()
            # The same directions at every channel of a step: once per step,
            # stored on the step's own batch so it dies with the step.
            return directions.memoized(
                ("jones_term", id(term), antenna_idx, str(np.dtype(dtype))),
                lambda: (term, self._frozen(evaluate())),
            )[1]
        key = (
            id(term),
            antenna_idx,
            freq_idx if term.is_frequency_dependent else None,
            time_idx if term.is_time_dependent else None,
            str(np.dtype(dtype)),
        )
        entry = self._values.get(key)
        if entry is None:
            value = self._frozen(evaluate())
            # Equal to the bit -> one object, so products of it can be shared.
            # Only host bytes are compared: a host NumPy value's own, else the
            # host input the term names; a device value is never read back.
            array = _host_array(value)
            if array is not None:
                content: tuple[Any, ...] | None = (
                    "value",
                    array.dtype.str,
                    array.shape,
                    array.tobytes(),
                )
            else:
                host = term.host_value_content(
                    antenna_idx=antenna_idx, frequency_hz=frequency_hz
                )
                content = None if host is None else ("host", host)
            with self._lock:
                if content is not None:
                    value = self._canonical.setdefault(
                        (key[0], *key[2:], *content), value
                    )
                entry = self._values.setdefault(key, (term, value))
        return entry[1]

    @staticmethod
    def product(
        products: dict[tuple[int, int], tuple[Any, Any, Any]],
        left: Any,
        right: Any,
        multiply: Callable[[Any, Any], Any],
    ) -> Any:
        """Return ``multiply(left, right)``, formed once per pair of arrays.

        ``products`` belongs to one cell. It is keyed on the two operands'
        identities and holds the operands, so an identity cannot be reused by
        another array while the entry exists.
        """
        key = (id(left), id(right))
        entry = products.get(key)
        if entry is None:
            entry = (left, right, JonesTermMemo._frozen(multiply(left, right)))
            products[key] = entry
        return entry[2]


def evaluate_antenna_jones(
    *,
    chain: JonesChain,
    antenna_rows: Sequence[int],
    directions: DirectionBatch,
    frequency_hz: float,
    freq_idx: int,
    time_mjd: float,
    time_idx: int,
    backend: Any,
    dtype: Any,
    memo: JonesTermMemo | None = None,
) -> dict[int, Any]:
    """Evaluate one chain for several antennas over one direction batch.

    Parameters
    ----------
    chain : JonesChain
        The composed per-antenna chain, correlator-side term first.
    antenna_rows : sequence of int
        Solver instrument view rows to evaluate, in the caller's order.  Rows,
        not antenna numbers: every chain term indexes the instrument by row, and
        keying the result by that same index is what makes a row/number mix-up
        structurally impossible instead of something a runtime cross-check has
        to catch.  A repeated row is evaluated once.
    directions : DirectionBatch
        The directions for this ``(time, frequency)`` step.
    frequency_hz, time_mjd : float
        Physical frequency and time, passed as values and not only as indices,
        so no term has to be pre-loaded with the observation
        grids at construction just to know what it is being evaluated at.
    freq_idx, time_idx : int
        The corresponding grid indices.
    backend : ArrayBackend
        The array backend every term computes through.  It must be the chain's
        own backend: two backends in one chain would silently mix array domains.
    dtype : dtype
        The resolved complex dtype for this chain.  The solver resolves it once
        from ``PrecisionConfig`` and hands it down, so no term chooses its own.
    memo : JonesTermMemo, optional
        The calling solver's memo, created once per solver call, so factors that
        do not change between its calls are evaluated once.  It never changes a
        value.  ``None`` evaluates every factor.

    Returns
    -------
    dict of int to array
        ``{antenna_row: J}``, where ``J`` is ``(n_dir, 2, 2)`` for a chain that
        carries at least one direction-dependent term and ``(1, 2, 2)`` for a
        chain that is entirely direction-independent, in the backend's own array
        domain and in ``dtype``.
    """
    if type(directions) is not DirectionBatch:
        raise TypeError("directions must be an exact DirectionBatch")
    if backend is not chain.backend:
        raise ValueError(
            "evaluate_antenna_jones must be called with the chain's own backend"
        )

    evaluated: dict[int, Any] = {}
    # Products formed in this cell, shared by antennas with equal factors.
    products: dict[tuple[int, int], tuple[Any, Any, Any]] | None = (
        None if memo is None else {}
    )
    for antenna_row in antenna_rows:
        if antenna_row in evaluated:
            continue
        evaluated[antenna_row] = chain.compute_antenna_jones_batch(
            antenna_idx=antenna_row,
            directions=directions,
            frequency_hz=frequency_hz,
            freq_idx=freq_idx,
            time_mjd=time_mjd,
            time_idx=time_idx,
            dtype=dtype,
            memo=memo,
            products=products,
        )
    return evaluated
