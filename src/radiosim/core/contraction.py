"""The one compiled solver kernel: the contraction over a block of cells.

RadioSim compiles exactly **one** kernel, and this module is it: the
contraction, batched over baselines and over *cells* (one frequency channel of
one time step each), that turns the per-antenna Jones matrices, the coherency
matrices, the geometric phase, and the Gaussian envelope of a block of time
steps and channels into its ``(B, F, 2, 2)`` block, ``F`` counting the cells.

Three properties make the private leaf the right and only compilation boundary:

- it is pure -- every input is an array, nothing is read from or written to
  enclosing state;
- the solvers stabilize its source axis and this module schedules its baseline
  and cell axes; a full chunk and an uneven tail may have different shapes,
  but each recurring leaf signature is reusable;
- it is where essentially all of the solver's floating-point work happens, while
  the astropy coordinate transforms, the horizon mask, the Planck conversion and
  the beam evaluation around it are host-side by nature and are explicitly out
  of scope for compilation.

The uncompiled :func:`baseline_contraction` function is the reference leaf and
is what NumPy and Dask execute. Its operands may carry a cell axis between the
baseline and the source axis; the sum runs over sources only, so a cell
computed in a batch is the same arithmetic as that cell computed alone.
On NumPy and Dask that sum is pairwise, in an order fixed by the source indices
(:func:`~radiosim.backends.numpy_backend.folded_sum`): its rounding does not
grow with the source count, and zero-weight sources appended to the axis do not
change it. Under JAX it is XLA's own reduction.
:func:`baseline_contraction_for` always returns an uncompiled Python scheduling
wrapper. The wrapper chunks only baseline-bearing operands, calls one private
leaf in baseline order, and concatenates its outputs. A backend
whose ``supports_compilation`` is ``True`` gets ``backend.compile`` applied
exactly once to that private leaf, never to the scheduling wrapper; there is no
separate "enable jit" switch. That leaf is one function object for the life of the
process, because JAX finds its executables by function identity: a repeated
solve compiles nothing for a shape it has already met (:func:`kernel_traces`).

:func:`contract_channel_block` is what both solvers call. It takes the
per-cell operands of a block, forms the baseline-bearing ones -- the gathered
antenna Jones matrices and the geometric phase -- one bounded baseline chunk at
a time, and hands each chunk to the contraction. Two rules pick the block:
:func:`time_blocks` groups consecutive time steps that fit one leaf call
together, and :func:`channel_blocks` splits the channels of a time step that
does not fit one. The per-time inputs (coordinates, horizon mask, beams) are
always prepared one time step at a time, on the host.

``vmap`` is deliberately not used: each leaf is already expressed as batched
array operations over leading baseline and cell axes, which XLA fuses directly,
and ``vmap`` is permitted only *inside* that leaf, never over the wrapper.
"""

import math
import operator
from collections.abc import Callable, Hashable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from radiosim.core.jones.geometric import geometric_phase

if TYPE_CHECKING:
    from radiosim.backends.base import ArrayBackend
    from radiosim.core.jones.baseline_errors import FeedSmearing

__all__ = [
    "ChannelOperands",
    "GatheredRows",
    "PhaseOperands",
    "TimeStep",
    "baseline_contraction",
    "baseline_contraction_for",
    "block_phase",
    "channel_blocks",
    "contract_channel_block",
    "feed_smearing_at",
    "kernel_traces",
    "time_block_limit",
    "time_blocks",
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

#: Maximum desired ``2x2`` matrices held for one block of cells before any
#: baseline chunk is formed: 64 MiB at ``complex128``. One cell is always taken,
#: however large its operands are.
_TARGET_CHANNEL_BLOCK_MATRICES = 1_048_576

#: Most time steps a compiling backend contracts in one block. Swept 1 to 60 on
#: an M1 Max and a Ryzen 9 5900X: three or four were fastest on all but a
#: two-antenna run, and more add compilation.
_MAX_COMPILED_TIME_STEPS = 4

#: How many arrays a compiling backend stacks, or unstacks, in one operation.
#: XLA compiles one program per argument count, in a time that grows with it.
_STACK_WIDTH = 16


def _feed_smearing_factor(smearing: "FeedSmearing", backend: "ArrayBackend") -> Any:
    """Return ``sum_k weights_k sinc(turns + shifts_k)``, ``(B, F, S, 2, 2)``.

    One channel-average factor per source and native-feed product. The signal
    paths ``k`` are summed one at a time, so the factor's temporaries do not
    grow with their number, and in order, so the result is reproducible.
    """
    turns = smearing.turns[..., None, None]
    factor: Any = None
    for path in range(int(smearing.shifts.shape[-3])):
        shift = smearing.shifts[..., None, path, :, :]
        weight = smearing.weights[..., None, path, :, :]
        term = weight * backend.xp.sinc(turns + shift)
        factor = term if factor is None else factor + term
    return factor


def baseline_contraction(
    jones_p: Any,
    jones_q: Any,
    coherency: Any,
    phase: Any,
    envelope: Any,
    stokes_i: Any,
    feed_smearing: "FeedSmearing | None" = None,
    *,
    backend: "ArrayBackend",
) -> Any:
    """Contract one block of cells over sources, for all baselines.

    Computes, for every baseline ``b`` and cell ``f`` (one channel of one time
    step)::

        V[b, f] = sum_s  weight[b, f, s] * (J_p[b, f, s] @ C[f, s] @ J_q[b, f, s]^H)

    The cell axis is optional: every operand has it, as the shapes below, or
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
    feed_smearing : FeedSmearing or None
        ``Q``'s channel average when it differs between the four products of two
        feeds, with the cell axis after the baseline axis. Its factor multiplies
        each source's product elementwise, so ``jones_p`` and ``jones_q`` must
        then be the chains up to the native feeds, without the reporting-basis
        transform ``H``. ``None`` leaves the arithmetic exactly as it is without
        the argument.
    backend : ArrayBackend
        Array backend supplying ``matmul``, ``conjugate_transpose``, and
        ``stable_sum``.

    Returns
    -------
    array
        One ``(B, F, 2, 2)`` block, in the backend's own array domain and in
        selected-baseline order.

    Notes
    -----
    ``coherency``, ``stokes_i`` and ``feed_smearing`` are ``None``-switched rather than passed as a
    boolean flag on purpose: ``None`` is pytree *structure* to JAX, so the branch
    is resolved once at trace time and never becomes a traced value inside the
    compiled graph.
    """
    if backend.elementwise_2x2_contraction:
        return _elementwise_contraction(
            jones_p,
            jones_q,
            coherency,
            phase,
            envelope,
            stokes_i,
            feed_smearing,
            backend=backend,
        )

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

    if feed_smearing is not None:
        # Named, not passed inline: NumPy writes a product into an unnamed
        # operand above 256 KiB and swaps the two to do it, and a complex product
        # with fused multiply-adds is not bit-commutative. The bits would then
        # depend on how many cells share the call.
        factor = _feed_smearing_factor(feed_smearing, backend)
        product = product * factor
    return backend.stable_sum(product * weight[..., None, None], axis=-3)


class GatheredRows(NamedTuple):
    """Rows of an array, taken inside the compiled leaf: ``values[rows]``.

    The fused operand form of the elementwise contraction: the gather then runs
    in the same XLA loop as the products instead of copying the rows first.
    """

    values: Any
    rows: Any


class PhaseOperands(NamedTuple):
    """The inputs of :func:`geometric_phase` for the baselines ``rows``.

    The fused form of the elementwise contraction's ``phase`` operand: the phase
    is formed inside the compiled leaf, not as a ``(B, F, S)`` array beforehand.
    ``centre`` is ``None`` (zenith drift) or one ENU vector per cell.
    """

    uvw: Any
    rows: Any
    dir_l: Any
    dir_m: Any
    dir_n: Any
    centre: Any


def _resolve_fused(value: Any, backend: "ArrayBackend") -> Any:
    """Take the rows of a :class:`GatheredRows`; anything else is returned as is."""
    if isinstance(value, GatheredRows):
        return backend.xp.take(value.values, value.rows, axis=0, mode="clip")
    return value


def _elementwise_contraction(
    jones_p: Any,
    jones_q: Any,
    coherency: Any,
    phase: Any,
    envelope: Any,
    stokes_i: Any,
    feed_smearing: "FeedSmearing | None",
    *,
    backend: "ArrayBackend",
) -> Any:
    """:func:`baseline_contraction` with its 2x2 products written out.

    The same sums in the same association, ``(J_p C) J_q^H`` entry by entry,
    each entry ``a_i0 b_0j + a_i1 b_1j``. A backend whose
    :attr:`~radiosim.backends.base.ArrayBackend.elementwise_2x2_contraction` is
    ``True`` (JAX on a CPU) runs this: XLA fuses it into a few loops, where a
    batched ``2x2`` ``dot_general`` runs one tiny matrix product per batch
    element. Each of the four output entries is summed over sources on its own.
    """
    xp = backend.xp
    if coherency is None and stokes_i is None:
        raise ValueError(
            "baseline_contraction requires stokes_i when coherency is None"
        )
    jones_p = _resolve_fused(jones_p, backend)
    jones_q = _resolve_fused(jones_q, backend)
    envelope = _resolve_fused(envelope, backend)
    if isinstance(phase, PhaseOperands):
        # The phasor at the accumulation precision, as block_phase casts it;
        # contract_channel_block fuses only when that is the Jones dtype.
        phase = geometric_phase(
            uvw_wavelengths=xp.take(phase.uvw, phase.rows, axis=0, mode="clip"),
            dir_l=phase.dir_l,
            dir_m=phase.dir_m,
            dir_n=phase.dir_n,
            backend=backend,
            phase_center_enu=phase.centre,
        ).astype(jones_p.dtype)
    p00, p01 = jones_p[..., 0, 0], jones_p[..., 0, 1]
    p10, p11 = jones_p[..., 1, 0], jones_p[..., 1, 1]
    # (J_q^H)[k, j] = conj(J_q[j, k])
    h00, h10 = xp.conj(jones_q[..., 0, 0]), xp.conj(jones_q[..., 0, 1])
    h01, h11 = xp.conj(jones_q[..., 1, 0]), xp.conj(jones_q[..., 1, 1])
    if coherency is None:
        m00, m01, m10, m11 = p00, p01, p10, p11
        weight = stokes_i * phase * envelope / 2.0
    else:
        c00, c01 = coherency[..., 0, 0], coherency[..., 0, 1]
        c10, c11 = coherency[..., 1, 0], coherency[..., 1, 1]
        m00 = p00 * c00 + p01 * c10
        m01 = p00 * c01 + p01 * c11
        m10 = p10 * c00 + p11 * c10
        m11 = p10 * c01 + p11 * c11
        weight = phase * envelope
    entries = [
        [m00 * h00 + m01 * h10, m00 * h01 + m01 * h11],
        [m10 * h00 + m11 * h10, m10 * h01 + m11 * h11],
    ]
    if feed_smearing is not None:
        factor = _feed_smearing_factor(feed_smearing, backend)
        entries = [
            [entries[i][j] * factor[..., i, j] for j in range(2)] for i in range(2)
        ]
    rows = [
        xp.stack(
            [backend.stable_sum(entries[i][j] * weight, axis=-1) for j in range(2)],
            axis=-1,
        )
        for i in range(2)
    ]
    return xp.stack(rows, axis=-2)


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


def _map_feed_smearing(
    function: Callable[[Any], Any], smearing: "FeedSmearing"
) -> "FeedSmearing":
    """Apply ``function`` to each of the three arrays."""
    return type(smearing)(*(function(values) for values in smearing))


def feed_smearing_at(
    smearing: "FeedSmearing | None",
    *,
    backend: "ArrayBackend",
    real_dtype: Any,
    complex_dtype: Any,
) -> "FeedSmearing | None":
    """Return ``smearing`` at the accumulation precision, as both solvers hand it on."""
    if smearing is None:
        return None
    return type(smearing)(
        turns=backend.asarray(smearing.turns, dtype=real_dtype),
        shifts=backend.asarray(smearing.shifts, dtype=real_dtype),
        weights=backend.asarray(smearing.weights, dtype=complex_dtype),
    )


def _rows(start: int, stop: int) -> Callable[[Any], Any]:
    """Return the function taking rows ``start`` to ``stop`` of an array."""
    return lambda values: values[start:stop]


#: The one leaf of each compile scope, kept for the life of the process: a
#: compiling backend reuses its executables only for the same function object.
_SHARED_LEAVES: dict[Hashable, Callable[..., Any]] = {}

_leaf_traces = 0


def kernel_traces() -> int:
    """Return how often this process has traced the kernel for a compiler.

    The Python body of a compiled leaf runs only while it is traced, once per
    new combination of operand shapes and dtypes; a call that reuses an
    executable leaves the count alone. Take the difference of two readings.
    """
    return _leaf_traces


def _contraction_leaf(backend: "ArrayBackend") -> Callable[..., Any]:
    """Return a new private leaf: the function a compiling backend compiles."""
    traced = backend.supports_compilation

    def leaf(
        jones_p: Any,
        jones_q: Any,
        coherency: Any,
        phase: Any,
        envelope: Any,
        stokes_i: Any,
        feed_smearing: Any = None,
    ) -> Any:
        global _leaf_traces
        if traced:
            _leaf_traces += 1
        return baseline_contraction(
            jones_p,
            jones_q,
            coherency,
            phase,
            envelope,
            stokes_i,
            feed_smearing,
            backend=backend,
        )

    return leaf


def _shared_leaf(backend: "ArrayBackend") -> Callable[..., Any]:
    """Return the leaf every solver call in ``backend``'s compile scope uses."""
    scope = backend.compile_scope if backend.supports_compilation else None
    if scope is None:
        return _contraction_leaf(backend)
    shared = _SHARED_LEAVES.get(scope)
    if shared is None:
        # ``setdefault``: two threads may both get here, and one leaf must win.
        shared = _SHARED_LEAVES.setdefault(scope, _contraction_leaf(backend))
    return shared


def _baseline_contraction_for_policy(
    backend: "ArrayBackend",
    *,
    target_kernel_pairs: int | None,
    leaf: Callable[..., Any] | None = None,
) -> Any:
    """Build the contraction scheduler for one explicit pair-count policy.

    ``None`` is the retained unbounded control used by performance comparisons.
    A positive target chunks only the baseline-bearing operands. The source
    axis is never split because doing so would change its accepted floating-
    point reduction order. Without ``leaf`` the scheduler gets a new one, which
    has no executables yet: what a measurement of compilation needs.
    """
    target = _require_target_kernel_pairs(target_kernel_pairs)
    if leaf is None:
        leaf = _contraction_leaf(backend)
    compiled_leaf = backend.compile(leaf) if backend.supports_compilation else leaf

    def kernel(
        jones_p: Any,
        jones_q: Any,
        coherency: Any,
        phase: Any,
        envelope: Any,
        stokes_i: Any,
        feed_smearing: Any = None,
    ) -> Any:
        # Everything between the baseline axis and the 2x2 matrix is one
        # baseline's share of the leaf: cells, if present, times sources.
        extra = () if feed_smearing is None else (feed_smearing,)
        if isinstance(jones_p, GatheredRows):
            # Fused operands: contract_channel_block already sized the chunk.
            return compiled_leaf(
                jones_p, jones_q, coherency, phase, envelope, stokes_i, *extra
            )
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
                *extra,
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
                *extra,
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
                    *(
                        _map_feed_smearing(_rows(start, stop), smearing)
                        for smearing in extra
                    ),
                )
            )
        return backend.xp.concatenate(chunks, axis=0)

    return kernel


def baseline_contraction_for(backend: "ArrayBackend") -> Any:
    """Return the production contraction scheduler for one solver call.

    Every call for one compile scope wraps the same leaf, so a compiling backend
    traces and compiles one signature once per process, however many solver
    calls, ``Simulator`` objects or backend instances use it. The executables
    stay in memory until the process ends or ``jax.clear_caches()`` drops them.

    Returns
    -------
    callable
        ``kernel(jones_p, jones_q, coherency, phase, envelope, stokes_i)``, with
        ``feed_smearing`` as an optional seventh argument. It schedules baseline chunks in Python around exactly one compiled leaf
        when the backend supports compilation, or one plain leaf otherwise.
    """
    return _baseline_contraction_for_policy(
        backend,
        target_kernel_pairs=_TARGET_KERNEL_PAIRS,
        leaf=_shared_leaf(backend),
    )


@dataclass(frozen=True, slots=True)
class ChannelOperands:
    """The operands of one channel of one time step, as the solvers build them.

    ``jones`` holds one ``(S, 2, 2)`` matrix batch per evaluated antenna, in the
    order ``contract_channel_block``'s ``antenna_pairs`` index. ``envelope`` is
    an array for every channel of a run or the scalar ``1.0`` for every one, and
    exactly one of ``coherency`` and ``stokes_i`` is an array likewise.
    ``feed_smearing`` is ``Q``'s per-product channel average, for every channel
    of a run or for none; with it, ``jones`` stops at the native feeds (no
    ``H``).
    """

    jones: tuple[Any, ...]
    coherency: Any
    stokes_i: Any
    uvw_wavelengths: Any
    envelope: Any
    feed_smearing: "FeedSmearing | None" = None


@dataclass(frozen=True, slots=True)
class TimeStep:
    """One time step as a solver prepared it, before anything is contracted.

    ``dir_l``, ``dir_m`` and ``dir_n`` are the ``(S,)`` direction cosines of the
    step's visible sources in the backend's array domain, ``phase_center_enu``
    the tracked centre's three ENU components at this instant (``None`` for the
    fixed zenith), and ``channel_operands(channel)`` builds one channel's kernel
    operands and its ``M`` factor on demand, so a step that waits for its block
    holds no Jones matrices.
    """

    n_sources: int
    dir_l: Any
    dir_m: Any
    dir_n: Any
    phase_center_enu: tuple[float, float, float] | None
    channel_operands: Callable[[int], tuple[ChannelOperands, Any]]


def _leaf_pair_target(backend: "ArrayBackend | None") -> int:
    """Return the baseline-cell-source triples one leaf of ``backend`` aims at.

    ``None`` gives the largest target any backend has.
    """
    if backend is not None and backend.xp is np:
        return _TARGET_NUMPY_KERNEL_PAIRS
    return _TARGET_KERNEL_PAIRS


def _is_lazy(backend: "ArrayBackend | None") -> bool:
    """Whether ``backend`` builds a task graph rather than computing arrays.

    Such a backend takes one cell at a time: batching saves dispatches and
    compilations, and a task graph has neither, only more chunks to merge.
    """
    return (
        backend is not None
        and backend.xp is not np
        and not backend.supports_compilation
    )


def _cells_held(
    *,
    n_antennas: int,
    n_baselines: int,
    n_sources: int,
    has_envelope: bool,
    has_feed_smearing: bool,
) -> int:
    """Return how many cells' kept operands fit the block's matrix target.

    The kept operands are the per-antenna Jones matrices, the ``(B, S)`` real
    envelope when the run has one (eight reals to a matrix), and the ``(B, S)``
    real delays of a per-product smearing likewise.
    """
    matrices = n_antennas * n_sources
    if has_envelope:
        matrices += n_baselines * n_sources // 8
    if has_feed_smearing:
        matrices += n_baselines * n_sources // 8
    return _TARGET_CHANNEL_BLOCK_MATRICES // max(1, matrices)


def channel_blocks(
    n_channels: int,
    *,
    n_antennas: int,
    n_baselines: int,
    n_sources: int,
    has_envelope: bool,
    has_feed_smearing: bool = False,
    backend: "ArrayBackend | None" = None,
) -> list[range]:
    """Split the channel axis into the blocks one contraction batch covers.

    A block holds every channel it can while the operands kept for all of its
    channels at once stay within ``_TARGET_CHANNEL_BLOCK_MATRICES``, and while
    one baseline of it stays within the pair target of ``backend``'s leaf. The
    split never changes a result: channels are independent.

    A lazy backend takes one channel at a time. ``backend=None`` gives the
    largest blocks any backend forms, which is what the memory estimate needs.
    """
    if _is_lazy(backend):
        size = 1
    else:
        size = max(
            1,
            min(
                n_channels,
                _cells_held(
                    n_antennas=n_antennas,
                    n_baselines=n_baselines,
                    n_sources=n_sources,
                    has_envelope=has_envelope,
                    has_feed_smearing=has_feed_smearing,
                ),
                _leaf_pair_target(backend) // max(1, n_sources),
            ),
        )
    return [
        range(start, min(start + size, n_channels))
        for start in range(0, n_channels, size)
    ]


def time_block_limit(
    n_channels: int,
    *,
    n_times: int,
    n_antennas: int,
    n_baselines: int,
    n_sources: int,
    has_envelope: bool,
    has_feed_smearing: bool = False,
    backend: "ArrayBackend | None" = None,
) -> int:
    """Return how many of ``n_times`` steps of ``n_sources`` sources share a block.

    Steps are batched only while all baselines and channels of all of them fit
    **one** leaf call, so a block of several steps is always one call of the
    kernel. A step that fills a leaf by itself gains nothing from a neighbour,
    which would only be held in memory beside it, and stays alone.

    A compiling backend builds one program per new block shape.
    It takes at most ``_MAX_COMPILED_TIME_STEPS`` steps, and the largest such
    number that divides ``n_times``, so that no shorter last block needs a
    program of its own. A lazy backend takes one step at a time.
    ``backend=None`` is the largest block any backend forms.
    """
    if _is_lazy(backend):
        return 1
    triples = max(1, n_baselines * n_channels * n_sources)
    held = _cells_held(
        n_antennas=n_antennas,
        n_baselines=n_baselines,
        n_sources=n_sources,
        has_envelope=has_envelope,
        has_feed_smearing=has_feed_smearing,
    ) // max(1, n_channels)

    def fitting(target: int) -> int:
        return max(1, min(n_times, held, target // triples))

    eager = fitting(_TARGET_NUMPY_KERNEL_PAIRS)
    compiled = min(_MAX_COMPILED_TIME_STEPS, fitting(_TARGET_KERNEL_PAIRS))
    if backend is None:
        return max(eager, compiled)
    if not backend.supports_compilation:
        return eager
    return next(steps for steps in range(compiled, 0, -1) if n_times % steps == 0)


def time_blocks(
    steps: Iterable[TimeStep | None],
    *,
    n_times: int,
    n_channels: int,
    n_antennas: int,
    n_baselines: int,
    has_envelope: bool,
    has_feed_smearing: bool = False,
    backend: "ArrayBackend",
) -> Iterator[list[TimeStep] | None]:
    """Group consecutive time steps into the blocks one leaf call covers.

    ``steps`` holds ``n_times`` entries and is consumed lazily and in order. Only steps with the same source
    count share a block: the source axis is never padded for a batch, because
    the host solvers would then sum a different number of terms. ``None``, a
    step with nothing above the horizon, closes the open block and is passed
    through, so the yielded steps are the given ones in the given order.
    """
    # The job layer's progress and cooperative cancel point: a yielded block
    # is finished once the consumer asks for the next one.  Without an active
    # job ``report_time_steps`` is one context-variable lookup.
    from radiosim.jobs.hooks import report_time_steps

    block: list[TimeStep] = []
    limit = 1
    for step in steps:
        if block and (
            step is None or step.n_sources != block[0].n_sources or len(block) >= limit
        ):
            yield block
            report_time_steps(len(block))
            block = []
        if step is None:
            yield None
            report_time_steps(1)
            continue
        if not block:
            limit = time_block_limit(
                n_channels,
                n_times=n_times,
                n_antennas=n_antennas,
                n_baselines=n_baselines,
                n_sources=step.n_sources,
                has_envelope=has_envelope,
                has_feed_smearing=has_feed_smearing,
                backend=backend,
            )
        block.append(step)
    if block:
        yield block
        report_time_steps(len(block))


def block_phase(
    steps: Sequence[TimeStep],
    n_channels: int,
    *,
    backend: "ArrayBackend",
    dtype: Any,
) -> Callable[[Any], Any]:
    """Return ``contract_channel_block``'s phase for ``steps`` x ``n_channels``.

    The geometric phase ``K`` is applied separately from the chain because it is
    per-baseline. Its argument and exponential are ``float64``; the phasor then
    enters the sum over sources at ``dtype``, the accumulation precision, so a
    ``complex128`` phasor cannot promote a ``single`` sum.
    """
    first = steps[0]
    centre: Any = first.phase_center_enu
    if len(steps) == 1:
        dir_l, dir_m, dir_n = first.dir_l, first.dir_m, first.dir_n
    else:
        cells = [step for step in steps for _ in range(n_channels)]
        dir_l = _stack(backend, [cell.dir_l for cell in cells], 0)
        dir_m = _stack(backend, [cell.dir_m for cell in cells], 0)
        dir_n = _stack(backend, [cell.dir_n for cell in cells], 0)
        if centre is not None:
            centre = np.asarray(
                [cell.phase_center_enu for cell in cells], dtype=np.float64
            )

    cell_centres = None
    if first.phase_center_enu is not None:
        cell_centres = np.asarray(
            [step.phase_center_enu for step in steps for _ in range(n_channels)],
            dtype=np.float64,
        )
    return _BlockPhase(
        dir_l=dir_l,
        dir_m=dir_m,
        dir_n=dir_n,
        centre=centre,
        cell_centres=cell_centres,
        dtype=dtype,
        backend=backend,
    )


@dataclass(frozen=True, slots=True)
class _BlockPhase:
    """The phase of one block: ``phase(uvw_wavelengths)``, as :func:`block_phase` returns.

    It keeps its inputs, so that :func:`contract_channel_block` can instead hand
    them to an elementwise leaf, which forms the phase itself
    (:class:`PhaseOperands`); ``cell_centres`` is the tracked centre once per
    cell for that form.
    """

    dir_l: Any
    dir_m: Any
    dir_n: Any
    centre: Any
    cell_centres: Any
    dtype: Any
    backend: "ArrayBackend"

    def __call__(self, uvw_wavelengths: Any) -> Any:
        return self.backend.asarray(
            geometric_phase(
                uvw_wavelengths=uvw_wavelengths,
                dir_l=self.dir_l,
                dir_m=self.dir_m,
                dir_n=self.dir_n,
                backend=self.backend,
                phase_center_enu=self.centre,
            ),
            dtype=self.dtype,
        )


def _stack(backend: "ArrayBackend", arrays: Sequence[Any], axis: int) -> Any:
    """Stack equal-shaped arrays along a new axis.

    ``xp.stack`` rather than ``ArrayBackend.stack``: that method is the solvers'
    one *accumulation* primitive, and this is input batching for the kernel. A
    compiling backend joins ``_STACK_WIDTH`` arrays at a time, so the programs it
    builds stay small and do not depend on how many arrays a block has.
    """
    xp = backend.xp
    width = _STACK_WIDTH
    if not backend.supports_compilation or len(arrays) <= width:
        return xp.stack(arrays, axis=axis)
    parts = [
        xp.stack(arrays[start : start + width], axis=axis)
        for start in range(0, len(arrays), width)
    ]
    while len(parts) > 1:
        parts = [
            xp.concatenate(parts[start : start + width], axis=axis)
            for start in range(0, len(parts), width)
        ]
    return parts[0]


def _unstack(backend: "ArrayBackend", values: Any) -> list[Any]:
    """Return the entries of ``values`` along its leading axis, in order."""
    size = int(values.shape[0])
    if not backend.supports_compilation or size <= _STACK_WIDTH:
        return list(values)
    return [
        entry
        for start in range(0, size, _STACK_WIDTH)
        for entry in _gather(
            backend, values, np.arange(start, min(start + _STACK_WIDTH, size))
        )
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
    """Contract one block of cells, for all baselines.

    A cell is one channel of one time step. The block is the channels of one
    step, or all channels of each of several steps, step after step.

    Parameters
    ----------
    contraction : callable
        The scheduler from :func:`baseline_contraction_for`, built once per
        solver call.
    channels : sequence of ChannelOperands
        The block's cells, in order.
    antenna_pairs : tuple of two sequences of int
        For every baseline, the position of its first and of its second antenna
        in ``ChannelOperands.jones``.
    phase : callable
        ``phase(uvw_wavelengths)`` returns the ``(N, F, S)`` geometric phase of
        the ``(N, F, 3)`` vectors of ``N`` baselines in the block's ``F`` cells,
        at the accumulation precision. :func:`block_phase` builds it.
    backend : ArrayBackend
        Array backend of every operand.

    Returns
    -------
    list of array
        One ``(B, 2, 2)`` block per cell of the block, in cell order, each in
        selected-baseline order.

    Notes
    -----
    The ``(B, F, S)`` operands are never formed whole: their size is that of
    the leaf's own baseline chunk, so batching the cells does not multiply the
    solver's memory by their number.
    """
    xp = backend.xp
    n_channels = len(channels)
    first = channels[0]

    if backend.supports_compilation:
        # (A, F, S, 2, 2): antenna-major, so a gather copies whole antennas.
        stacked = _stack(
            backend,
            [
                channel.jones[position]
                for position in range(len(first.jones))
                for channel in channels
            ],
            0,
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

    uvw = _stack(backend, [channel.uvw_wavelengths for channel in channels], 1)
    coherency = (
        None
        if first.coherency is None
        else _stack(backend, [channel.coherency for channel in channels], 0)
    )
    stokes_i = (
        None
        if first.stokes_i is None
        else _stack(backend, [channel.stokes_i for channel in channels], 0)
    )
    envelope = (
        first.envelope
        if isinstance(first.envelope, float)
        else _stack(backend, [channel.envelope for channel in channels], 1)
    )

    # The same operand batching as the envelope, array by array.
    feed_smearing = (
        None
        if first.feed_smearing is None
        else type(first.feed_smearing)(
            *(
                _stack(backend, list(cells), 1)
                for cells in zip(
                    *(
                        channel.feed_smearing
                        for channel in channels
                        if channel.feed_smearing is not None
                    ),
                    strict=True,
                )
            )
        )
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
    # An elementwise leaf takes the gathers and the phase inside, fused into
    # its loops, instead of a copy of every chunk's rows and a (N, F, S) phase.
    fused = (
        backend.supports_compilation
        and backend.elementwise_2x2_contraction
        and isinstance(phase, _BlockPhase)
        and np.dtype(phase.dtype) == np.dtype(jones.dtype)
    )
    blocks: list[Any] = []
    for start in range(0, n_baselines, chunk):
        rows = np.arange(start, min(start + chunk, n_baselines), dtype=np.intp)
        if fused:
            assert isinstance(phase, _BlockPhase)
            device_rows = backend.asarray(rows)
            blocks.append(
                contraction(
                    GatheredRows(jones, backend.asarray(position_p[rows])),
                    GatheredRows(jones, backend.asarray(position_q[rows])),
                    coherency,
                    PhaseOperands(
                        uvw=uvw,
                        rows=device_rows,
                        dir_l=phase.dir_l,
                        dir_m=phase.dir_m,
                        dir_n=phase.dir_n,
                        centre=None
                        if phase.cell_centres is None
                        else backend.asarray(phase.cell_centres),
                    ),
                    envelope
                    if isinstance(envelope, float)
                    else GatheredRows(envelope, device_rows),
                    stokes_i,
                    *(
                        ()
                        if feed_smearing is None
                        else (
                            _map_feed_smearing(
                                lambda values, rows=rows: _gather(
                                    backend, values, rows
                                ),
                                feed_smearing,
                            ),
                        )
                    ),
                )
            )
            continue
        blocks.append(
            contraction(
                baseline_jones(position_p[rows]),
                baseline_jones(position_q[rows]),
                coherency,
                phase(_gather(backend, uvw, rows)),
                envelope
                if isinstance(envelope, float)
                else _gather(backend, envelope, rows),
                stokes_i,
                *(
                    ()
                    if feed_smearing is None
                    else (
                        _map_feed_smearing(
                            lambda values, rows=rows: _gather(backend, values, rows),
                            feed_smearing,
                        ),
                    )
                ),
            )
        )
    block = blocks[0] if len(blocks) == 1 else xp.concatenate(blocks, axis=0)
    return _unstack(backend, xp.moveaxis(block, 1, 0))
