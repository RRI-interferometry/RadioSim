"""Seeded, counter-addressed random draws for the direction-independent terms.

``G``, ``B`` and ``Kd`` can carry random errors.  Every draw here is a pure
function of a stable key, never of a stream position, so a value does not
depend on the backend, the worker count, the baseline selection, which other
antennas the run holds, or which other times it samples.

Generator
---------
Philox4x32-10 (Salmon et al. 2011), the same NumPy implementation the
thermal-noise stage uses (:func:`radiosim.core.noise.philox4x32_10`), with its
own key domain so that a gain seed and a noise seed of the same value give
unrelated numbers.  The key is the first 64 bits of::

    SHA-256(b"radiosim.jones.draws.v1" || term || b"\\x00" || seed, 8 bytes big-endian)

with ``term`` the ASCII letter (``G``, ``B`` or ``Kd``).  One draw's counter is
four 32-bit words::

    (2 * stream + feed,  antenna number,  index mod 2**32,  index div 2**32)

``antenna number`` is the instrument's antenna number, not its row, which is
what keeps antenna ``p``'s value when another antenna is removed.  The four
output words become two 53-bit uniforms ``u1, u2`` (the first shifted by half
an ulp so the logarithm never sees zero) and one float64 Box-Muller pair::

    z0 = sqrt(-2 ln u1) cos(2 pi u2),   z1 = sqrt(-2 ln u1) sin(2 pi u2)

``z0`` and ``z1`` are independent standard normals.  Each consumer states which
stream, index and output it uses.

Stochastic time processes
-------------------------
A process ``u(t)`` here is a zero-mean, unit-variance Gaussian process defined
on **absolute** time: its value at a time is a function of that time, the key
and the counters alone, so a run whose time grid is a subset of another's gets
bit-identical values at the shared samples.  It starts from white noise on a
fixed lattice, smoothed by a kernel and normalised at each lattice coordinate::

    v(q) = sum_n w(q - n) xi_n / sqrt( sum_n w(q - n)^2 ),   q = t / h

``t`` is the time in seconds since MJD 0 (``86400 * MJD`` in float64, so the
absolute time enters at the ~1 microsecond resolution of a float64 MJD),
``h = tau / 16`` is the lattice step for a correlation time ``tau``, ``n`` runs
over the integer lattice indices inside the kernel's support, and ``xi_n`` is
the counter draw with ``index = n``.  The normalisation makes the marginal
variance exactly 1 at every coordinate.  Two kernels:

``squared_exponential``
    ``u(t) = v(t / h)`` with ``w(x) = exp(-(x / 16)^2)`` for ``|x| <= 96`` (six
    ``tau`` either side).  This process is stationary: the convolution of two
    such kernels gives ``corr(u(t), u(t + dt)) = exp(-dt^2 / (2 tau^2))`` at any
    time and lag; the lattice and the truncation leave a measured deviation of
    at most 3.3e-16 (41 phases, lags ``tau / 16`` to ``3 tau``).  It takes no
    ``sampling`` choice.
``ornstein_uhlenbeck``
    The kernel is one-sided, ``w(x) = exp(-x / 16)`` for ``0 <= x <= 640`` (40
    ``tau``).  At the lattice nodes ``q = k`` the values ``v(k)`` have the OU
    correlation ``exp(-|k - j| / 16)`` (measured: within 3.3e-16; the truncation
    leaves a relative tail of ``exp(-80)``).  Between nodes every weight of a
    one-sided exponential kernel shrinks by the same factor, which the
    normalisation cancels, so ``v`` does not move inside a cell.  How ``u`` is
    sampled between nodes is a required choice, ``sampling``:

    ``slot_hold``
        ``u(t) = v(t / h)``: a piecewise-constant process, constant on each cell
        ``[k h, (k + 1) h)`` of absolute time counted from MJD 0, up to the
        float64 rounding of the per-time weights (measured: 4.5e-16 relative;
        inside the open cell the sum has 640 terms, at the node one more, of
        weight ``exp(-40)``).  It is **not stationary**: the correlation at a fixed lag
        depends on where the two samples fall in their cells (it is
        cyclostationary with period ``h``).  It equals ``exp(-|dt| / tau)``
        when both samples sit on nodes or the lag is a whole number of cells
        with the same phase; otherwise two samples in one cell are perfectly
        correlated, and the worst-case error is ``1 - exp(-1/16) = 0.0606``
        (a lag just under ``h`` inside one cell).  At ``tau = 15 min`` a cell is
        56.25 s, so a 10 s cadence sees the same value on five or six
        consecutive integrations and then a jump.
    ``exact``
        A stationary OU process sampled exactly at every time.  The node values
        are ``v(k)``, as above; between them ``u`` is the OU bridge, refined
        dyadically.  OU is Markov, so given the values ``x`` and ``y`` at the two
        ends of an interval of half-width ``d`` (seconds), the value at its
        midpoint is Gaussian with mean ``r (x + y) / (1 + r^2)`` and variance
        ``(1 - r^2) / (1 + r^2)``, ``r = exp(-d / tau)``.  For a sample at
        ``q = k + f``, the fraction ``f`` of a float64 is a finite binary
        fraction, ``f = 0.b1 b2 ... bL``, so the refinement walks ``L`` levels
        from ``[k, k + 1]`` and ends exactly on ``q``: level ``l`` draws the
        midpoint ``m`` of the current interval, then keeps the half that holds
        ``q`` (``b_l = 1``: the right half).  The midpoint draw is ``z0`` or
        ``z1`` of the counter with ``index = l * 2**56 + m * 2**l`` (the
        integer numerator of ``m`` at level ``l``, below ``2**53`` because ``q``
        is a float64), on the process's own stream; node draws have ``l = 0``.
        Every value is a function of its own ``q`` alone, so the time-subset
        identity holds, and the joint distribution of any set of samples is the
        OU one: ``corr = exp(-|dt| / tau)`` at every time and lag (measured from
        the exact linear forms of the construction, near MJD 60000: within
        1.0e-15 at 21 phases and 1025 lags in ``[0, 4 tau]``; variance within
        1e-15 of 1, largest measured 6.7e-16 over 60 random pairs near MJD 60000
        at ``tau = 900 s``).  Values at nodes equal ``slot_hold``'s.  Work per
        sample: two 641-term node sums and one draw per fraction bit (about 20
        to 40 levels near MJD 60000), all samples advancing together.  Measured
        on an M1 Max, 50 antennas, 200 samples at a 10 s cadence, ``tau = 900
        s``: 0.53 ms per sample against 0.17 ms for ``slot_hold``.

Neither process is stationary in the frozen-sky sense m-mode needs: its values
change from one integration to the next by construction.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Final, Literal

import numpy as np
import numpy.typing as npt

from radiosim.core.noise import philox4x32_10

__all__ = [
    "JONES_DRAW_GENERATOR",
    "LATTICE_STEPS_PER_CORRELATION_TIME",
    "ProcessKind",
    "ProcessSampling",
    "UnitProcess",
    "draw_key",
    "standard_normal_pair",
]

#: The generator identity, written into every snapshot of a block that draws.
JONES_DRAW_GENERATOR: Final = "radiosim.jones-draws.philox4x32-10.box-muller.v1"
#: The lattice step of a time process is the correlation time over this.
LATTICE_STEPS_PER_CORRELATION_TIME: Final = 16
#: Kernel support in lattice steps: one-sided for OU, either side for SE.
_OU_SUPPORT_STEPS: Final = 40 * LATTICE_STEPS_PER_CORRELATION_TIME
_SE_SUPPORT_STEPS: Final = 6 * LATTICE_STEPS_PER_CORRELATION_TIME
_SECONDS_PER_DAY: Final = 86400.0
_TWO_POW_32: Final = 1 << 32
#: Bridge draws put their dyadic level above this bit of the index.
_BRIDGE_LEVEL_SHIFT: Final = 56
#: Largest lattice span one node evaluation of the exact OU bridge draws.
_NODE_GROUP_LATTICE_POINTS: Final = 1 << 14
#: Levels fit the 7 bits above the shift, so an index stays below ``2**63``.
_MAX_BRIDGE_LEVEL: Final = 127
_ULP53: Final = 1.0 / 9007199254740992.0

ProcessKind = Literal["ornstein_uhlenbeck", "squared_exponential"]
ProcessSampling = Literal["slot_hold", "exact"]


def draw_key(seed: int, term: str) -> tuple[int, int]:
    """Return the two 32-bit Philox key words for ``seed`` and one term letter."""
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("seed must be an integer in [0, 2**63)")
    if term not in ("G", "B", "Kd"):
        raise ValueError(f"no draw domain for term {term!r}")
    digest = hashlib.sha256(
        b"radiosim.jones.draws.v1"
        + term.encode("ascii")
        + b"\x00"
        + seed.to_bytes(8, "big")
    ).digest()
    return (
        int.from_bytes(digest[0:4], "little"),
        int.from_bytes(digest[4:8], "little"),
    )


def _uniform53(high: np.ndarray, low: np.ndarray) -> np.ndarray:
    """Return 53-bit uniforms in ``[0, 1)`` from two 32-bit words.

    The same construction as the noise stage's private helper, repeated here
    rather than imported because it is private there.
    """
    integer = (high >> np.uint64(5)) * np.uint64(1 << 26) + (low >> np.uint64(6))
    return integer.astype(np.float64) * _ULP53


def standard_normal_pair(
    seed: int,
    term: str,
    *,
    stream: int,
    antenna: npt.ArrayLike,
    feed: npt.ArrayLike,
    index: npt.ArrayLike,
) -> tuple[np.ndarray, np.ndarray]:
    """Return two independent standard-normal arrays for each counter.

    ``antenna``, ``feed`` and ``index`` broadcast together.  ``antenna`` is an
    antenna number in ``[0, 2**32)``, ``feed`` is 0 or 1, ``index`` is a
    non-negative integer below ``2**64`` (given as ``int64`` it must be
    non-negative), and ``stream`` is a small non-negative integer naming the
    quantity.  Each output element depends only on its own counter.
    """
    if type(stream) is not int or not 0 <= stream < 2**31:
        raise ValueError("stream must be an integer in [0, 2**31)")
    a, f, i = np.broadcast_arrays(
        np.asarray(antenna, dtype=np.int64),
        np.asarray(feed, dtype=np.int64),
        np.asarray(index, dtype=np.int64),
    )
    if a.size and (a.min() < 0 or a.max() >= _TWO_POW_32 or f.min() < 0 or f.max() > 1):
        raise ValueError("an antenna or feed counter field is out of range")
    if i.size and i.min() < 0:
        raise ValueError("a draw index must be non-negative")
    unsigned = i.astype(np.uint64)
    low = unsigned & np.uint64(0xFFFFFFFF)
    high = unsigned >> np.uint64(32)
    w0, w1, w2, w3 = philox4x32_10(
        (
            (f + 2 * stream).astype(np.uint64),
            a.astype(np.uint64),
            low,
            high,
        ),
        draw_key(seed, term),
    )
    radius = np.sqrt(-2.0 * np.log(_uniform53(w0, w1) + 0.5 * _ULP53))
    angle = 2.0 * math.pi * _uniform53(w2, w3)
    return radius * np.cos(angle), radius * np.sin(angle)


@dataclass(frozen=True, slots=True)
class UnitProcess:
    """A unit-variance Gaussian process on absolute time.

    See the module docstring for the exact definition, and for which kind and
    sampling is stationary.  Two independent processes come out of one
    evaluation: ``z0`` drives the first and ``z1`` the second, from the same
    counters.

    Parameters
    ----------
    kind
        ``"ornstein_uhlenbeck"`` or ``"squared_exponential"``.
    correlation_time_s
        ``tau``, in seconds; positive.
    seed, term, stream
        The draw key and stream of the white-noise lattice.
    sampling
        ``"slot_hold"`` or ``"exact"``; required for ``ornstein_uhlenbeck`` and
        ``None`` for ``squared_exponential``.
    """

    kind: ProcessKind
    correlation_time_s: float
    seed: int
    term: str
    stream: int
    sampling: ProcessSampling | None

    def __post_init__(self) -> None:
        if self.kind not in ("ornstein_uhlenbeck", "squared_exponential"):
            raise ValueError(f"unknown process kind {self.kind!r}")
        if self.kind == "ornstein_uhlenbeck":
            if self.sampling not in ("slot_hold", "exact"):
                raise ValueError(
                    "an ornstein_uhlenbeck process needs sampling 'slot_hold' "
                    "or 'exact'"
                )
        elif self.sampling is not None:
            raise ValueError(
                "a squared_exponential process is exact at every time and takes "
                "no sampling choice"
            )
        if not (
            math.isfinite(self.correlation_time_s) and self.correlation_time_s > 0.0
        ):
            raise ValueError("correlation_time_s must be finite and positive")

    @property
    def lattice_step_s(self) -> float:
        """``h = tau / 16``, in seconds."""
        return self.correlation_time_s / LATTICE_STEPS_PER_CORRELATION_TIME

    def _window(self, q: float) -> tuple[int, int]:
        """Return the inclusive lattice-index window for lattice coordinate ``q``."""
        if self.kind == "ornstein_uhlenbeck":
            return math.ceil(q - _OU_SUPPORT_STEPS), math.floor(q)
        return math.ceil(q - _SE_SUPPORT_STEPS), math.floor(q + _SE_SUPPORT_STEPS)

    def _weights(self, offsets: np.ndarray) -> np.ndarray:
        """Return ``w(x)`` for lattice offsets ``x = q - n``."""
        scaled = offsets / LATTICE_STEPS_PER_CORRELATION_TIME
        if self.kind == "ornstein_uhlenbeck":
            return np.exp(-scaled)
        return np.exp(-(scaled * scaled))

    def evaluate(
        self,
        times_mjd: npt.ArrayLike,
        antenna_numbers: tuple[int, ...],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the two processes as ``(n_antenna, 2, n_time)`` float64 arrays.

        Row ``r`` is antenna ``antenna_numbers[r]``; axis 1 is the feed.
        """
        times = np.asarray(times_mjd, dtype=np.float64).reshape(-1)
        if times.size == 0:
            raise ValueError("times_mjd must be nonempty")
        if not bool(np.isfinite(times).all()):
            raise ValueError("times_mjd must be finite")
        coordinates = times * _SECONDS_PER_DAY / self.lattice_step_s
        if self.sampling != "exact":
            return self._grouped_lattice_values(coordinates, antenna_numbers)
        return self._bridged_values(coordinates, antenna_numbers)

    def _bridged_values(
        self,
        coordinates: np.ndarray,
        antenna_numbers: tuple[int, ...],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the exact OU values at lattice coordinates (module docstring).

        All samples advance together, one dyadic level per pass: the node
        values at every ``k`` and ``k + 1`` come from a few lattice evaluations
        (:meth:`_grouped_lattice_values`), and each level draws the midpoints
        of every sample still refining in one call.  Every value is computed by the same elementwise operations
        on the same draws as a sample-by-sample walk, so the result does not
        depend on which other samples are evaluated with it.
        """
        antennas = np.asarray(antenna_numbers, dtype=np.int64)
        count = coordinates.size
        lefts = np.floor(coordinates)
        fractions = coordinates - lefts  # exact: same exponent as q, or zero
        nodes0, nodes1 = self._grouped_lattice_values(
            np.concatenate([lefts, lefts + 1.0]), antenna_numbers
        )
        x0 = np.array(nodes0[:, :, :count], copy=True)
        x1 = np.array(nodes1[:, :, :count], copy=True)
        y0 = np.array(nodes0[:, :, count:], copy=True)
        y1 = np.array(nodes1[:, :, count:], copy=True)
        numerators = lefts.astype(np.int64)  # left end, as a numerator at ``level``
        feeds = np.arange(2, dtype=np.int64)[None, :, None]
        level = 0
        active = np.flatnonzero(fractions != 0.0)
        while active.size:
            level += 1
            midpoints = 2 * numerators[active] + 1
            overflow = midpoints >= 1 << _BRIDGE_LEVEL_SHIFT
            if level > _MAX_BRIDGE_LEVEL or bool(overflow.any()):
                column = int(active[np.argmax(overflow)])
                raise ValueError(
                    f"lattice coordinate {float(coordinates[column])!r} has too many "
                    "fraction bits for the bridge counter"
                )
            half_width = 2.0**-level / LATTICE_STEPS_PER_CORRELATION_TIME
            r = math.exp(-half_width)
            mean_scale = r / (1.0 + r * r)
            spread = math.sqrt(-math.expm1(-2.0 * half_width) / (1.0 + r * r))
            z0, z1 = standard_normal_pair(
                self.seed,
                self.term,
                stream=self.stream,
                antenna=antennas[:, None, None],
                feed=feeds,
                index=((level << _BRIDGE_LEVEL_SHIFT) | midpoints)[None, None, :],
            )
            m0 = mean_scale * (x0[:, :, active] + y0[:, :, active]) + spread * z0
            m1 = mean_scale * (x1[:, :, active] + y1[:, :, active]) + spread * z1
            doubled = fractions[active] * 2.0
            right = doubled >= 1.0
            fractions[active] = np.where(right, doubled - 1.0, doubled)
            moved_right = active[right]
            moved_left = active[~right]
            numerators[moved_right] = midpoints[right]
            numerators[moved_left] = 2 * numerators[moved_left]
            x0[:, :, moved_right] = m0[:, :, right]
            x1[:, :, moved_right] = m1[:, :, right]
            y0[:, :, moved_left] = m0[:, :, ~right]
            y1[:, :, moved_left] = m1[:, :, ~right]
            active = active[fractions[active] != 0.0]
        return x0, x1

    def _grouped_lattice_values(
        self,
        coordinates: np.ndarray,
        antenna_numbers: tuple[int, ...],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return :meth:`_lattice_values` evaluated in groups of bounded span.

        Used for every sampling.  One call over samples far apart in time would
        draw the whole lattice between them (millions of points for a short
        ``tau`` over days).  The
        sorted coordinates are split wherever a group's lattice would exceed
        :data:`_NODE_GROUP_LATTICE_POINTS`.  Each value is a sum over its own
        window's draws only, so the grouping does not change any value.
        """
        order = np.argsort(coordinates, kind="stable")
        ordered = coordinates[order]
        out0 = np.empty((len(antenna_numbers), 2, coordinates.size), dtype=np.float64)
        out1 = np.empty_like(out0)
        start = 0
        while start < ordered.size:
            low = self._window(float(ordered[start]))[0]
            stop = start + 1
            while (
                stop < ordered.size
                and self._window(float(ordered[stop]))[1] - low
                < _NODE_GROUP_LATTICE_POINTS
            ):
                stop += 1
            values0, values1 = self._lattice_values(
                ordered[start:stop], antenna_numbers
            )
            out0[:, :, order[start:stop]] = values0
            out1[:, :, order[start:stop]] = values1
            start = stop
        return out0, out1

    def _lattice_values(
        self,
        coordinates: np.ndarray,
        antenna_numbers: tuple[int, ...],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``v(q)`` (module docstring) at each lattice coordinate."""
        windows = [self._window(float(q)) for q in coordinates]
        first = min(window[0] for window in windows)
        last = max(window[1] for window in windows)
        if first < 0:
            raise ValueError("a time process needs times after MJD 0")
        lattice = np.arange(first, last + 1, dtype=np.int64)
        antennas = np.asarray(antenna_numbers, dtype=np.int64)
        z0, z1 = standard_normal_pair(
            self.seed,
            self.term,
            stream=self.stream,
            antenna=antennas[:, None, None],
            feed=np.arange(2, dtype=np.int64)[None, :, None],
            index=lattice[None, None, :],
        )
        out0 = np.empty((antennas.size, 2, coordinates.size), dtype=np.float64)
        out1 = np.empty_like(out0)
        for column, (q, (low, high)) in enumerate(
            zip(coordinates, windows, strict=True)
        ):
            indices = np.arange(low, high + 1, dtype=np.int64)
            weights = self._weights(float(q) - indices.astype(np.float64))
            norm = math.sqrt(float(np.dot(weights, weights)))
            start = low - first
            stop = high - first + 1
            # The window is copied to a C-contiguous array before the product,
            # so the sum runs along a contiguous last axis whatever the lattice
            # around it.  A product of the strided slice itself comes out with
            # the last axis strided (measured: strides (16, 8, 48) for a
            # (3, 2, 641) window), and numpy sums a strided axis in a different
            # order, so a value depended on which other samples shared the call.
            window0 = np.ascontiguousarray(z0[:, :, start:stop])
            window1 = np.ascontiguousarray(z1[:, :, start:stop])
            out0[:, :, column] = np.sum(window0 * weights, axis=-1) / norm
            out1[:, :, column] = np.sum(window1 * weights, axis=-1) / norm
        return out0, out1
