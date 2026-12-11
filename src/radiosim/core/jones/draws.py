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
A process ``u(t)`` here is a stationary, zero-mean, unit-variance Gaussian
process defined on **absolute** time, so a run whose time grid is a subset of
another's gets the same values at the shared samples.  It is white noise on a
fixed lattice, smoothed by a kernel and normalised at each time::

    u(t) = sum_n w(q - n) xi_n / sqrt( sum_n w(q - n)^2 ),   q = t / h

``t`` is the time in seconds since MJD 0 (``86400 * MJD`` in float64, so the
absolute time enters at the ~1 microsecond resolution of a float64 MJD),
``h = tau / 16`` is the lattice step for a correlation time ``tau``, ``n`` runs
over the integer lattice indices inside the kernel's support, and ``xi_n`` is
the counter draw with ``index = n``.  The normalisation makes the marginal
variance exactly 1 at every time.  Two kernels:

``ornstein_uhlenbeck``
    ``w(x) = exp(-x / 16)`` for ``0 <= x < 640`` (one-sided, 40 ``tau``), zero
    otherwise.  For any two times whose separation is a multiple of the lattice
    step ``h``, the correlation is ``exp(-|dt| / tau)`` (measured: within
    3.3e-16 at 41 phases and six such lags up to 3 ``tau``).  For a separation that is
    not a multiple of ``h`` it is a shot-noise approximation of OU: measured
    deviation from ``exp(-|dt| / tau)`` up to 0.055 (21 phases, 641 lags in
    ``[0, 4 tau]``), at a lag of about
    ``0.9 h``.  Choose ``tau`` so the integration cadence is a multiple of
    ``tau / 16`` when the exact OU correlation matters.  The truncation leaves
    a relative variance tail of ``exp(-80)``.
``squared_exponential``
    ``w(x) = exp(-(x / 16)^2)`` for ``|x| <= 96`` (six ``tau`` either side).  The
    convolution of two such kernels gives
    ``corr(u(t), u(t + dt)) = exp(-dt^2 / (2 tau^2))``; the lattice and the
    truncation leave a measured deviation of at most 3.3e-16 (41 phases, lags
    ``tau / 16`` to ``3 tau``).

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
_ULP53: Final = 1.0 / 9007199254740992.0

ProcessKind = Literal["ornstein_uhlenbeck", "squared_exponential"]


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
    """A stationary unit-variance Gaussian process on absolute time.

    See the module docstring for the exact definition.  Two independent
    processes come out of one evaluation: ``z0`` drives the first and ``z1``
    the second, from the same counters.

    Parameters
    ----------
    kind
        ``"ornstein_uhlenbeck"`` or ``"squared_exponential"``.
    correlation_time_s
        ``tau``, in seconds; positive.
    seed, term, stream
        The draw key and stream of the white-noise lattice.
    """

    kind: ProcessKind
    correlation_time_s: float
    seed: int
    term: str
    stream: int

    def __post_init__(self) -> None:
        if self.kind not in ("ornstein_uhlenbeck", "squared_exponential"):
            raise ValueError(f"unknown process kind {self.kind!r}")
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
        out0 = np.empty((antennas.size, 2, times.size), dtype=np.float64)
        out1 = np.empty_like(out0)
        for column, (q, (low, high)) in enumerate(
            zip(coordinates, windows, strict=True)
        ):
            indices = np.arange(low, high + 1, dtype=np.int64)
            weights = self._weights(float(q) - indices.astype(np.float64))
            norm = math.sqrt(float(np.dot(weights, weights)))
            start = low - first
            stop = high - first + 1
            # An elementwise product into a fresh array and a sum along its
            # contiguous last axis: no BLAS call, whose rounding could depend on
            # how the slice happens to be aligned in a larger lattice.
            out0[:, :, column] = np.sum(z0[:, :, start:stop] * weights, axis=-1) / norm
            out1[:, :, column] = np.sum(z1[:, :, start:stop] * weights, axis=-1) / norm
        return out0, out1
