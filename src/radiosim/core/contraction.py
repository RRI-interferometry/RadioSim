"""The one compiled solver kernel: the per-time contraction over channels.

RadioSim compiles exactly **one** kernel, and this module is it: the
contraction, batched over baselines and frequency channels, that turns the
per-antenna Jones matrices, the coherency matrices, the geometric phase, and the
Gaussian envelope of one time step into its ``(B, F, 2, 2)`` block.

Three properties make the private six-argument leaf the right and only
compilation boundary:

- it is pure -- every input is an array, nothing is read from or written to
  enclosing state;
- the solvers stabilize its source axis and this module schedules its baseline
  and channel axes; a full chunk and an uneven tail may have different shapes,
  but each recurring leaf signature is reusable;
- it is where essentially all of the solver's floating-point work happens, while
  the astropy coordinate transforms, the horizon mask, the Planck conversion and
  the beam evaluation around it are host-side by nature and are explicitly out
  of scope for compilation.

The uncompiled :func:`baseline_contraction` function is the reference leaf and
is what NumPy and Dask execute. Its operands may carry a channel axis between
the baseline and the source axis; the sum runs over sources only, so a channel
computed in a batch is the same arithmetic as that channel computed alone.
:func:`baseline_contraction_for` always returns an uncompiled Python scheduling
wrapper. The wrapper chunks only baseline-bearing operands, calls one private
six-argument leaf in baseline order, and concatenates its outputs. A backend
whose ``supports_compilation`` is ``True`` gets ``backend.compile`` applied
exactly once to that private leaf, never to the scheduling wrapper; there is no
separate "enable jit" switch.

:func:`contract_channel_block` is what both solvers call. It takes the
per-channel host-side operands of a block of channels, forms the
baseline-bearing ones -- the gathered antenna Jones matrices and the geometric
phase -- one bounded baseline chunk at a time, and hands each chunk to the
contraction. :func:`channel_blocks` picks the block.

``vmap`` is deliberately not used: each leaf is already expressed as batched
array operations over leading baseline and channel axes, which XLA fuses
directly, and ``vmap`` is permitted only *inside* that leaf, never over the
wrapper or the time axis.
"""

import math
import operator
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from radiosim.backends.base import ArrayBackend

__all__ = [
    "ChannelOperands",
    "baseline_contraction",
    "baseline_contraction_for",
    "channel_blocks",
    "contract_channel_block",
]


#: Maximum desired baseline-channel-source pairs in one contraction leaf
#: invocation. It is a target rather than a hard cap because preserving the
#: accepted source reduction order means a source axis larger than this value
#: still executes one complete baseline at a time.
_TARGET_KERNEL_PAIRS = 131_072

#: The same target for plain NumPy, where a leaf's temporaries are allocated and
#: released by the host allocator on every call. At ``_TARGET_KERNEL_PAIRS`` they
#: are megabytes each and the kernel maps fresh pages for them every time; at
#: this size they are reused. The split never changes a result.
_TARGET_NUMPY_KERNEL_PAIRS = 4_096

#: Maximum desired ``2x2`` matrices held for one block of channels before any
#: baseline chunk is formed: 64 MiB at ``complex128``. One channel is always
#: taken, however large its operands are.
_TARGET_CHANNEL_BLOCK_MATRICES = 1_048_576


def baseline_contraction(
    jones_p: Any,
    jones_q: Any,
    coherency: Any,
    phase: Any,
    envelope: Any,
    stokes_i: Any,
    *,
    backend: "ArrayBackend",
) -> Any:
    """Contract one time step over sources, for all baselines and channels.

    Computes, for every baseline ``b`` and channel ``f``::

        V[b, f] = sum_s  weight[b, f, s] * (J_p[b, f, s] @ C[f, s] @ J_q[b, f, s]^H)

    The channel axis is optional: every operand has it, as the shapes below, or
    none does.

    Parameters
    ----------
    jones_p, jones_q : array
        Per-baseline antenna Jones matrices, shape ``(B, F, S, 2, 2)``.
    coherency : array or None
        Per-source coherency matrices, shape ``(F, S, 2, 2)``. ``None`` selects the
        unpolarized specialization, which skips both coherency products and
        applies the Stokes I scaling as a scalar instead. The two forms are not
        interchangeable bit-for-bit -- floating-point multiplication is not
        associative -- so which one runs is part of the scientific identity of a
        run, not an optimization detail.
    phase : array
        Geometric phase ``exp(-2*pi*i*b.s)``, shape ``(B, F, S)``.
    envelope : array or float
        Gaussian morphology attenuation, shape ``(B, F, S)``, or the scalar ``1.0``
        when no source is resolved.
    stokes_i : array or None
        Per-source Stokes I in Jy, shape ``(F, S)``. Required exactly when
        ``coherency`` is ``None``.
    backend : ArrayBackend
        Array backend supplying ``matmul``, ``conjugate_transpose``, and ``sum``.

    Returns
    -------
    array
        One ``(B, F, 2, 2)`` block, in the backend's own array domain and in
        selected-baseline order.

    Notes
    -----
    ``coherency`` and ``stokes_i`` are ``None``-switched rather than passed as a
    boolean flag on purpose: ``None`` is pytree *structure* to JAX, so the branch
    is resolved once at trace time and never becomes a traced value inside the
    compiled graph.
    """
    jones_q_hermitian = backend.conjugate_transpose(jones_q)

    if coherency is None:
        if stokes_i is None:
            raise ValueError(
                "baseline_contraction requires stokes_i when coherency is None"
            )
        product = backend.matmul(jones_p, jones_q_hermitian)
        weight = stokes_i * phase * envelope / 2.0
    else:
        product = backend.matmul(backend.matmul(jones_p, coherency), jones_q_hermitian)
        weight = phase * envelope

    return backend.sum(product * weight[..., None, None], axis=-3)


def _require_target_kernel_pairs(value: int | None) -> int | None:
    """Return one valid leaf pair target, or the explicit unbounded control."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise TypeError("target_kernel_pairs must be a positive integer or None")
    try:
        target = operator.index(value)
    except TypeError as exc:
        raise TypeError(
            "target_kernel_pairs must be a positive integer or None"
        ) from exc
    if target <= 0:
        raise ValueError("target_kernel_pairs must be positive")
    return target


def _baseline_chunk(n_baselines: int, pairs_per_baseline: int, target: int) -> int:
    """Return how many baselines one leaf takes: at least one, at most all."""
    return max(1, min(n_baselines, target // max(1, pairs_per_baseline)))


def _baseline_contraction_for_policy(
    backend: "ArrayBackend",
    *,
    target_kernel_pairs: int | None,
) -> Any:
    """Build the contraction scheduler for one explicit pair-count policy.

    ``None`` is the retained unbounded control used by performance comparisons.
    A positive target chunks only the baseline-bearing operands. The source
    axis is never split because doing so would change its accepted floating-
    point reduction order.
    """
    target = _require_target_kernel_pairs(target_kernel_pairs)

    def leaf(
        jones_p: Any,
        jones_q: Any,
        coherency: Any,
        phase: Any,
        envelope: Any,
        stokes_i: Any,
    ) -> Any:
        return baseline_contraction(
            jones_p,
            jones_q,
            coherency,
            phase,
            envelope,
            stokes_i,
            backend=backend,
        )

    compiled_leaf = backend.compile(leaf) if backend.supports_compilation else leaf

    def kernel(
        jones_p: Any,
        jones_q: Any,
        coherency: Any,
        phase: Any,
        envelope: Any,
        stokes_i: Any,
    ) -> Any:
        # Everything between the baseline axis and the 2x2 matrix is one
        # baseline's share of the leaf: channels, if present, times sources.
        n_baselines = int(jones_p.shape[0])
        pairs_per_baseline = math.prod(int(size) for size in jones_p.shape[1:-2])
        if target is None or n_baselines == 0 or pairs_per_baseline == 0:
            return compiled_leaf(
                jones_p,
                jones_q,
                coherency,
                phase,
                envelope,
                stokes_i,
            )

        chunk_baselines = _baseline_chunk(n_baselines, pairs_per_baseline, target)
        if chunk_baselines == n_baselines:
            return compiled_leaf(
                jones_p,
                jones_q,
                coherency,
                phase,
                envelope,
                stokes_i,
            )

        envelope_shape = getattr(envelope, "shape", None)
        envelope_is_scalar = envelope_shape is None or len(envelope_shape) == 0
        chunks: list[Any] = []
        for start in range(0, n_baselines, chunk_baselines):
            stop = min(start + chunk_baselines, n_baselines)
            chunk_envelope = envelope if envelope_is_scalar else envelope[start:stop]
            chunks.append(
                compiled_leaf(
                    jones_p[start:stop],
                    jones_q[start:stop],
                    coherency,
                    phase[start:stop],
                    chunk_envelope,
                    stokes_i,
                )
            )
        return backend.xp.concatenate(chunks, axis=0)

    return kernel


def baseline_contraction_for(backend: "ArrayBackend") -> Any:
    """Return the production contraction scheduler for one solver call.

    Build this **once per solver call**, above the time loop, and reuse it. A
    freshly created closure on every step would defeat the compilation cache and
    turn a one-off compile into a per-step compile.

    Returns
    -------
    callable
        ``kernel(jones_p, jones_q, coherency, phase, envelope, stokes_i)``. It
        schedules baseline chunks in Python around exactly one compiled leaf
        when the backend supports compilation, or one plain leaf otherwise.
    """
    return _baseline_contraction_for_policy(
        backend,
        target_kernel_pairs=_TARGET_KERNEL_PAIRS,
    )


@dataclass(frozen=True, slots=True)
class ChannelOperands:
    """The operands of one channel of one time step, as the solvers build them.

    ``jones`` holds one ``(S, 2, 2)`` matrix batch per evaluated antenna, in the
    order ``contract_channel_block``'s ``antenna_pairs`` index. ``envelope`` is
    an array for every channel of a run or the scalar ``1.0`` for every one, and
    exactly one of ``coherency`` and ``stokes_i`` is an array likewise.
    """

    jones: tuple[Any, ...]
    coherency: Any
    stokes_i: Any
    uvw_wavelengths: Any
    envelope: Any


def _leaf_pair_target(backend: "ArrayBackend") -> int:
    """Return the baseline-channel-source pairs one leaf of ``backend`` aims at."""
    return _TARGET_NUMPY_KERNEL_PAIRS if backend.xp is np else _TARGET_KERNEL_PAIRS


def channel_blocks(
    n_channels: int,
    *,
    n_antennas: int,
    n_baselines: int,
    n_sources: int,
    has_envelope: bool,
    backend: "ArrayBackend | None" = None,
) -> list[range]:
    """Split the channel axis into the blocks one contraction batch covers.

    A block holds every channel it can while the operands kept for all of its
    channels at once stay within ``_TARGET_CHANNEL_BLOCK_MATRICES``, and while
    one baseline of it stays within the pair target of ``backend``'s leaf. The
    kept operands are the per-antenna Jones matrices, and the ``(B, S)`` real
    envelope when the run has one (eight reals to a matrix). The split never
    changes a result: channels are independent.

    A lazy backend takes one channel at a time: batching saves dispatches and
    compilations, and a task graph has neither, only more chunks to merge.
    ``backend=None`` gives the largest blocks any backend forms, which is what
    the memory estimate needs.
    """
    target = _TARGET_KERNEL_PAIRS
    if backend is not None:
        if backend.xp is not np and not backend.supports_compilation:
            return [range(channel, channel + 1) for channel in range(n_channels)]
        target = _leaf_pair_target(backend)
    matrices = n_antennas * n_sources
    if has_envelope:
        matrices += n_baselines * n_sources // 8
    size = max(
        1,
        min(
            n_channels,
            _TARGET_CHANNEL_BLOCK_MATRICES // max(1, matrices),
            target // max(1, n_sources),
        ),
    )
    return [
        range(start, min(start + size, n_channels))
        for start in range(0, n_channels, size)
    ]


def _gather(backend: "ArrayBackend", values: Any, rows: np.ndarray) -> Any:
    """Return ``values[rows]`` along the leading axis.

    A compiling backend builds one executable for every distinct static slice,
    so there the rows are handed over as an array: every chunk of one shape then
    shares one executable.
    """
    if backend.supports_compilation:
        return backend.xp.take(values, backend.asarray(rows), axis=0, mode="clip")
    return values[rows]


def contract_channel_block(
    contraction: Any,
    channels: Sequence[ChannelOperands],
    *,
    antenna_pairs: tuple[Sequence[int], Sequence[int]],
    phase: Callable[[Any], Any],
    backend: "ArrayBackend",
) -> list[Any]:
    """Contract one block of channels of one time step, for all baselines.

    Parameters
    ----------
    contraction : callable
        The scheduler from :func:`baseline_contraction_for`, built once per
        solver call.
    channels : sequence of ChannelOperands
        The block's channels, in order.
    antenna_pairs : tuple of two sequences of int
        For every baseline, the position of its first and of its second antenna
        in ``ChannelOperands.jones``.
    phase : callable
        ``phase(uvw_wavelengths)`` returns the ``(N, S)`` geometric phase of
        ``N`` baseline vectors at the accumulation precision.
    backend : ArrayBackend
        Array backend of every operand.

    Returns
    -------
    list of array
        One ``(B, 2, 2)`` block per channel of the block, in channel order, each
        in selected-baseline order.

    Notes
    -----
    The ``(B, F, S)`` operands are never formed whole: their size is that of
    the leaf's own baseline chunk, so batching the channels does not multiply
    the solver's memory by their number.
    """
    xp = backend.xp
    n_channels = len(channels)
    first = channels[0]

    # ``xp.stack`` rather than ``ArrayBackend.stack``: that method is the solvers'
    # one *accumulation* primitive, and this is input batching for the kernel.
    if backend.supports_compilation:
        # (A, F, S, 2, 2): antenna-major, so a gather copies whole antennas.
        stacked = xp.stack(
            [
                channel.jones[position]
                for position in range(len(first.jones))
                for channel in channels
            ],
            axis=0,
        )
        jones = stacked.reshape((len(first.jones), n_channels, *stacked.shape[1:]))

        def baseline_jones(positions: np.ndarray) -> Any:
            return _gather(backend, jones, positions)

    else:
        # Straight from the per-antenna arrays. Gathering from a stack would
        # copy twice on NumPy, and on Dask cut one task per antenna and channel
        # out of every gathered chunk.
        def baseline_jones(positions: np.ndarray) -> Any:
            rows_of_jones = xp.stack(
                [channel.jones[p] for p in positions for channel in channels], axis=0
            )
            return rows_of_jones.reshape(
                (len(positions), n_channels, *rows_of_jones.shape[1:])
            )

    uvw = xp.stack([channel.uvw_wavelengths for channel in channels], axis=1)
    coherency = (
        None
        if first.coherency is None
        else xp.stack([channel.coherency for channel in channels], axis=0)
    )
    stokes_i = (
        None
        if first.stokes_i is None
        else xp.stack([channel.stokes_i for channel in channels], axis=0)
    )
    envelope = (
        first.envelope
        if isinstance(first.envelope, float)
        else xp.stack([channel.envelope for channel in channels], axis=1)
    )

    signal = coherency if coherency is not None else stokes_i
    if signal is None:
        raise ValueError("a channel needs either a coherency or a Stokes I array")
    n_sources = int(signal.shape[1])
    n_baselines = len(antenna_pairs[0])
    position_p = np.asarray(antenna_pairs[0], dtype=np.intp)
    position_q = np.asarray(antenna_pairs[1], dtype=np.intp)
    chunk = _baseline_chunk(
        n_baselines, n_channels * n_sources, _leaf_pair_target(backend)
    )
    blocks: list[Any] = []
    for start in range(0, n_baselines, chunk):
        rows = np.arange(start, min(start + chunk, n_baselines), dtype=np.intp)
        n_rows = len(rows)
        chunk_phase = phase(
            _gather(backend, uvw, rows).reshape((n_rows * n_channels, 3))
        )
        blocks.append(
            contraction(
                baseline_jones(position_p[rows]),
                baseline_jones(position_q[rows]),
                coherency,
                chunk_phase.reshape((n_rows, n_channels, n_sources)),
                envelope
                if isinstance(envelope, float)
                else _gather(backend, envelope, rows),
                stokes_i,
            )
        )
    block = blocks[0] if len(blocks) == 1 else xp.concatenate(blocks, axis=0)
    return list(xp.moveaxis(block, 1, 0))
