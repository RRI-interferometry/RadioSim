"""Additive thermal noise on the finished visibility cube.

Noise is a post-solve stage.  It is not a Jones term and not a
:class:`~radiosim.core.jones.JonesBaselineTerm`: it adds to the cube after the
solve, on the host, in NumPy, for every backend and both simulators.

Physics, in RadioSim's ``sum`` convention (``XX = I/2``)
--------------------------------------------------------
For correlation ``ab`` on baseline ``pq`` the complex noise has

    E|n|^2 = P_pa * P_qb / N,    N = dnu * tau

where ``dnu`` is the noise bandwidth (the channel width, times
``bandwidth_factor`` when given), ``tau`` is the integration time of the
sample, and ``P`` is the noise-plus-signal power of one receptor in the same
convention as the visibilities.  The real and imaginary parts each carry half.
A receptor's receiver power is ``SEFD/2`` here, so every per-correlation sigma
is half the textbook (``avg``) value; Stokes I noise is the same in both.

With ``sky_temperature: run_autocorrelations`` the sky part of ``P`` is the
run's own noiseless parallel-hand autocorrelation, ``P_pa = V_pp,aa + SEFD/2``.
That needs no beam area, and it holds when ``A_e * Omega_A = lambda^2`` for
the beam the run uses.  With ``excluded`` it is ``P_pa = SEFD/2``.

Autocorrelations: a parallel-hand auto gets real noise with variance
``P_pa^2 / N``, its imaginary part stays zero, and the cross-hand auto gets
complex noise with ``E|n|^2 = P_pa P_pb / N`` and ``YX = conj(XY)`` exactly.
Every published parallel-hand auto also gets the receiver-power bias
``SEFD/2``.  ``receiver_bias_only`` adds the bias and no noise.

Models
------
The formula above is the variance of each correlation, and it holds under every
``noise.model``.  The models differ in what is correlated with what.  With ``R``
the total coherence between receptors (the run's noiseless visibilities, plus
the receiver power on each antenna's own 2x2 block), the Gaussian limit of a
correlator's noise has, for correlations ``ij`` and ``kl``,

    E[n_ij n_kl*] = R_ik R_jl* / N,    E[n_ij n_kl] = R_il R_jk* / N.

``independent``
    every correlation is drawn alone, real and imaginary parts alike.
``baseline_covariance``
    both moments hold between the four correlations of one baseline, the
    strong-source term ``E[n_ij^2] = R_ij^2 / N`` included; two different
    baselines are independent, also when they share an antenna.
``array_covariance``
    both moments hold between every two correlations of the array.

The correlated models draw ``n = L W L^H / sqrt(N)`` with ``R = L L^H`` and
``W`` Hermitian, built from the same unit draws the independent model uses.

Generator
---------
Philox4x32-10 (Salmon et al. 2011), implemented here in NumPy integer
arithmetic.  The key is the first 64 bits of
``SHA-256(b"radiosim.noise.v1" || seed as 8 big-endian bytes)``.  The counter
of one complex draw is ``(time index, channel index, antenna p,
4 * antenna q + product)``, with antenna numbers below ``2**30``.  The four
output words become two 53-bit uniforms and one float64 Box-Muller pair, so a
draw depends only on the identity of its cell: not on the backend, the
worker count, the time partition, the chunking, or which other baselines the
selection holds.  ``baseline_covariance`` needs four more real normals per cross
baseline and takes them from counters with bit 30 of the antenna ``p`` word set,
which no other draw uses.

``generator: oskar.philox4x32-10.box-muller.v1`` draws OSKAR's noise instead;
see the section on OSKAR's generator below and :func:`oskar_unit_normals`.
"""

from __future__ import annotations

import csv
import dataclasses
import hashlib
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal, cast

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from radiosim.core.beam.runtime import BeamSystem
    from radiosim.core.instrument import AntennaId
    from radiosim.io.noise_config import (
        FrequencyTableConfig,
        NoiseConfig,
        ReceiverConfig,
        ReceiverQuantityConfig,
        ReceiverValueConfig,
    )

#: The schema of the noise record a result carries.
NOISE_SCHEMA: Final = "radiosim.noise.v1"
#: The formula convention: per-correlation powers in the ``sum`` convention.
NOISE_CONVENTION: Final = "radiosim.noise.sum-convention.v1"
#: The generator implemented here.
NOISE_GENERATOR: Final = "radiosim.philox4x32-10.box-muller.v1"
#: OSKAR's generator for ``pol_mode Full`` visibility noise.
OSKAR_NOISE_GENERATOR: Final = "oskar.philox4x32-10.box-muller.v1"
#: How the correlated models draw, recorded with them.
NOISE_COVARIANCE_SCHEME: Final = "radiosim.noise.receptor-wishart.v1"
#: Boltzmann's constant, exact in SI since 2019.
BOLTZMANN_J_PER_K: Final = 1.380649e-23
#: One jansky in W m^-2 Hz^-1.
JANSKY: Final = 1e-26
#: Antenna numbers enter the counter in 30 bits.
MAX_ANTENNA_NUMBER: Final = 2**30 - 1
#: A frequency table value applies to a channel under ``exact`` when the two
#: frequencies agree to this relative tolerance: floating-point round-off of the
#: same written number, nothing wider.
EXACT_FREQUENCY_RTOL: Final = 1e-12

_MASK32: Final = np.uint64(0xFFFFFFFF)
_PHILOX_M0: Final = np.uint64(0xD2511F53)
_PHILOX_M1: Final = np.uint64(0xCD9E8D57)
_PHILOX_W0: Final = 0x9E3779B9
_PHILOX_W1: Final = 0xBB67AE85
#: Cells drawn per vectorised block; bounds the generator's working memory.
_CELLS_PER_BLOCK: Final = 1 << 20


class NoiseResolutionError(ValueError):
    """A ``noise:`` input cannot be resolved against this run.

    ``path`` names the configuration field and ``code`` the rule.
    """

    def __init__(self, path: str, code: str, message: str) -> None:
        super().__init__(f"{path}: {message}")
        self.path = path
        self.code = code


class NoiseUnsupportedError(NoiseResolutionError):
    """The run asks for a noise configuration this simulator cannot provide."""


# --------------------------------------------------------------------- generator


def noise_key(seed: int) -> tuple[int, int]:
    """Return the two 32-bit Philox key words for ``seed``."""
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("seed must be an integer in [0, 2**63)")
    digest = hashlib.sha256(b"radiosim.noise.v1" + seed.to_bytes(8, "big")).digest()
    return (
        int.from_bytes(digest[0:4], "little"),
        int.from_bytes(digest[4:8], "little"),
    )


def philox4x32_10(
    counter: Sequence[npt.ArrayLike],
    key: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the four Philox4x32-10 output words for each counter.

    ``counter`` holds four equally shaped arrays of 32-bit words; ``key`` holds
    two.  The outputs are ``uint64`` arrays holding 32-bit values.  This is the
    Random123 ``philox4x32`` with 10 rounds, checked against its known-answer
    vectors in the tests.
    """
    if len(counter) != 4:
        raise ValueError("counter must have four words")
    words = [np.asarray(word, dtype=np.uint64) for word in counter]
    if any(np.any(word > _MASK32) for word in words):
        raise ValueError("counter words must fit in 32 bits")
    c0, c1, c2, c3 = np.broadcast_arrays(*words)
    k0 = np.uint64(key[0] & 0xFFFFFFFF)
    k1 = np.uint64(key[1] & 0xFFFFFFFF)
    for round_index in range(10):
        if round_index:
            k0 = np.uint64((int(k0) + _PHILOX_W0) & 0xFFFFFFFF)
            k1 = np.uint64((int(k1) + _PHILOX_W1) & 0xFFFFFFFF)
        product0 = _PHILOX_M0 * c0
        product1 = _PHILOX_M1 * c2
        c0, c1, c2, c3 = (
            (product1 >> np.uint64(32)) ^ c1 ^ k0,
            product1 & _MASK32,
            (product0 >> np.uint64(32)) ^ c3 ^ k1,
            product0 & _MASK32,
        )
    return c0, c1, c2, c3


def _uniform53(high: np.ndarray, low: np.ndarray) -> np.ndarray:
    """Return 53-bit uniforms in ``[0, 1)`` from two 32-bit words."""
    integer = (high >> np.uint64(5)) * np.uint64(1 << 26) + (low >> np.uint64(6))
    return integer.astype(np.float64) * (1.0 / 9007199254740992.0)


def complex_unit_normals(
    seed: int,
    time_index: npt.ArrayLike,
    channel_index: npt.ArrayLike,
    antenna_p: npt.ArrayLike,
    antenna_q: npt.ArrayLike,
    product: npt.ArrayLike,
    *,
    lane: int = 0,
) -> np.ndarray:
    """Return circular complex normals with ``E|z|^2 = 1`` for each cell.

    The inputs broadcast together; each output element depends only on its
    own ``(seed, time index, channel index, p, q, product)`` and the ``lane``.
    Lane 0 holds the noise draws; lane 1 the auxiliary draws of
    ``baseline_covariance``, at counters lane 0 never reaches.  The first
    uniform is shifted by half an ulp so the logarithm never sees zero.
    """
    if lane not in (0, 1):
        raise ValueError("lane must be 0 or 1")
    t, f, p, q, k = np.broadcast_arrays(
        np.asarray(time_index, dtype=np.int64),
        np.asarray(channel_index, dtype=np.int64),
        np.asarray(antenna_p, dtype=np.int64),
        np.asarray(antenna_q, dtype=np.int64),
        np.asarray(product, dtype=np.int64),
    )
    if t.size and (
        t.min() < 0
        or t.max() > 0xFFFFFFFF
        or f.min() < 0
        or f.max() > 0xFFFFFFFF
        or min(p.min(), q.min()) < 0
        or max(p.max(), q.max()) > MAX_ANTENNA_NUMBER
        or k.min() < 0
        or k.max() > 3
    ):
        raise ValueError("a generator counter field is out of range")
    w0, w1, w2, w3 = philox4x32_10(
        (t, f, p + (lane << 30), q * 4 + k),
        noise_key(seed),
    )
    radius_uniform = _uniform53(w0, w1) + 0.5 / 9007199254740992.0
    angle_uniform = _uniform53(w2, w3)
    radius = np.sqrt(-2.0 * np.log(radius_uniform))
    angle = 2.0 * math.pi * angle_uniform
    scale = radius / math.sqrt(2.0)
    return (scale * np.cos(angle)) + 1j * (scale * np.sin(angle))


# ------------------------------------------------------------ OSKAR's generator
#
# What OSKAR does, read in its source at commit a31fa3eb (2.12.3-dev) and
# checked against runs of that build:
#
# * oskar/math/private_random_generators.h:22-35: Random123 philox4x32 (10
#   rounds) with key (seed, 0xCAFEF00D).
# * oskar/vis/src/oskar_vis_block_add_system_noise.c:115-116, 194-195: two
#   calls per baseline, with counters (c, slice, 0, 0) and (c + 1, slice, 0, 0).
#   c runs over the cross baselines (a1 < a2, a1 slowest) and then over the
#   stations' autocorrelations (137-138, 216-217), and starts at zero in every
#   slice.
# * the same file, 278-279: slice = time index * channel count + channel index,
#   over the whole run, so the block sizes do not matter.
# * oskar/math/private_random_helpers.h:52-73, 94-109: the Box-Muller pair is
#   (sin, cos) of pi times a map of the FIRST word, with the radius from the
#   second.  The map's name says "minus 1 to 1", but it casts an unsigned
#   32-bit word through a 64-bit long, so it covers (0, 2).
# * add_system_noise.c:196-204: the eight normals are Re and Im of XX, XY, YX
#   and YY, times sqrt(rms_1 * rms_2).
# * the same file, 218-225: an autocorrelation uses the first six: Re XX, Re XY,
#   Im XY, Re YX, Im YX, Re YY, times sqrt(2) * rms, and adds
#   sqrt(2) * rms * sqrt(2 * bandwidth * time average) to Re XX and Re YY.  Its
#   XY and YX are two separate draws, not conjugates.
# * oskar/apps/src/oskar_settings_to_telescope.cpp:149-153: a drift scan never
#   sets the time average, so its autocorrelations carry no such mean.
#
# The draws and the standard deviation's square root are float64 in OSKAR's
# single and double precision alike.

_OSKAR_KEY_WORD_1: Final = 0xCAFEF00D
#: OSKAR keeps the slice index and the draw counter in C ``int``.
_OSKAR_INT_LIMIT: Final = 2**31


def _libm(function: Callable[[float], float], values: np.ndarray) -> np.ndarray:
    """Apply a ``math`` function elementwise: the platform's C library.

    NumPy's own vectorised ``log``, ``sin`` and ``cos`` may round differently
    from the C library, and differently between processors.
    """
    return np.fromiter(
        map(function, values.ravel().tolist()), dtype=np.float64, count=values.size
    ).reshape(values.shape)


def oskar_unit_normals(
    seed: int,
    draw_index: npt.ArrayLike,
    slice_index: npt.ArrayLike,
) -> np.ndarray:
    """Return OSKAR's eight real unit normals for each draw, on a last axis.

    ``draw_index`` counts cross baselines and then autocorrelations within one
    slice (:func:`oskar_draw_index`); ``slice_index`` is
    ``time index * channel count + channel index``.  The generator's integers
    are OSKAR's exactly.  The normals go through the platform's ``log``, ``sin``
    and ``cos``: against OSKAR built with Apple clang on arm64, 1017 of
    1 000 000 normals differed, by at most 2 units in the last place, all of
    them in the sine, where that build calls a combined sine-cosine routine.
    """
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("an OSKAR seed must be an integer in [0, 2**32)")
    draw, slices = np.broadcast_arrays(
        np.asarray(draw_index, dtype=np.int64),
        np.asarray(slice_index, dtype=np.int64),
    )
    if draw.size and (
        draw.min() < 0
        or 2 * int(draw.max()) + 1 >= _OSKAR_INT_LIMIT
        or slices.min() < 0
        or slices.max() >= _OSKAR_INT_LIMIT
    ):
        raise ValueError("an OSKAR counter is out of range")
    out = np.empty((*draw.shape, 8), dtype=np.float64)
    for call in (0, 1):
        words = philox4x32_10(
            (2 * draw + call, slices, 0, 0), (seed, _OSKAR_KEY_WORD_1)
        )
        for pair in (0, 1):
            # Both maps are exact in float64, so a fused multiply-add in
            # OSKAR's build cannot change them.
            turn = words[2 * pair].astype(np.float64) * 2.0**-31 + 2.0**-32
            uniform = words[2 * pair + 1].astype(np.float64) * 2.0**-32 + 2.0**-33
            angle = math.pi * turn
            radius = np.sqrt(-2.0 * _libm(math.log, uniform))
            first = 4 * call + 2 * pair
            out[..., first] = _libm(math.sin, angle) * radius
            out[..., first + 1] = _libm(math.cos, angle) * radius
    return out


def oskar_draw_index(station_count: int, first: int, second: int) -> int:
    """Return OSKAR's draw index of one baseline within a slice.

    Stations are numbered from zero.  ``first < second`` is a cross baseline and
    ``first == second`` an autocorrelation, which OSKAR draws after all cross
    baselines.  OSKAR 2.12.3-dev refuses noise on a run with autocorrelations
    alone, so there is no other layout.
    """
    if not 0 <= first <= second < station_count:
        raise ValueError("stations must satisfy 0 <= first <= second < count")
    if first == second:
        return station_count * (station_count - 1) // 2 + first
    return first * station_count - first * (first + 1) // 2 + (second - first - 1)


def check_oskar_representable(
    config: NoiseConfig,
    *,
    receiver: ResolvedReceiver,
    frequencies_hz: np.ndarray,
    channel_widths_hz: np.ndarray,
    integration_time_seconds: np.ndarray,
) -> None:
    """Refuse a run whose noise no single OSKAR run can hold.

    OSKAR has linear x and y feeds, one rms per station and channel, channels at
    ``start + k * increment`` with one bandwidth, and one time average.
    """
    from radiosim.io.noise_config import oskar_generator_conflicts

    conflicts = oskar_generator_conflicts(config)
    if conflicts:
        raise NoiseUnsupportedError(*conflicts[0])
    if any(feeds != ("x", "y") for feeds in receiver.receptor_feeds) or not all(
        receiver.native_is_output_basis
    ):
        raise NoiseUnsupportedError(
            "noise.generator",
            "noise_oskar_receptor_basis",
            "OSKAR has linear x and y feeds and reports XX, XY, YX and YY; its "
            "generator needs linear receptors reported in the linear basis",
        )
    values = receiver.sefd_per_receptor_jy
    if values is not None:
        unequal = np.flatnonzero(
            np.any(
                np.abs(values[:, :, 0] - values[:, :, 1])
                > BEAM_AREA_RECEPTOR_RTOL * np.abs(values[:, :, 0]),
                axis=1,
            )
        )
        if unequal.size:
            numbers = [receiver.antenna_numbers[int(row)] for row in unequal.tolist()]
            raise NoiseUnsupportedError(
                "noise.receiver",
                "noise_oskar_receptor_values",
                f"antennas {numbers} have different values for their two receptors; "
                "OSKAR has one rms per station",
            )
    frequencies = np.asarray(frequencies_hz, dtype=np.float64)
    count = frequencies.size
    if count > 1:
        step = (frequencies[-1] - frequencies[0]) / (count - 1)
        uniform = frequencies[0] + step * np.arange(count)
        if np.any(
            np.abs(frequencies - uniform) > EXACT_FREQUENCY_RTOL * np.abs(frequencies)
        ):
            raise NoiseUnsupportedError(
                "obs_frequency",
                "noise_oskar_frequency_grid",
                "OSKAR's channels are start + k * increment; this run's are not "
                "evenly spaced",
            )
    for name, path, array in (
        ("channel width", "obs_frequency", channel_widths_hz),
        ("integration time", "obs_time", integration_time_seconds),
    ):
        steps = np.asarray(array, dtype=np.float64)
        if np.any(np.abs(steps - steps[0]) > EXACT_FREQUENCY_RTOL * steps[0]):
            raise NoiseUnsupportedError(
                path,
                "noise_oskar_sample_size",
                f"OSKAR has one {name} per run; this run has several",
            )
    stations = len(receiver.antenna_numbers)
    slices = count * np.asarray(integration_time_seconds).size
    if slices > _OSKAR_INT_LIMIT or stations * (stations + 1) > _OSKAR_INT_LIMIT:
        raise NoiseUnsupportedError(
            "noise.generator",
            "noise_oskar_counter_range",
            "this run has more time-channel slices or baselines than OSKAR's "
            "31-bit counters hold",
        )


# ------------------------------------------------------------ receiver tables


@dataclass(frozen=True, slots=True)
class _ValueTable:
    """One receptor's value: a constant, or a frequency table."""

    constant: float | None
    frequencies_hz: tuple[float, ...] = ()
    values: tuple[float, ...] = ()


@dataclass(frozen=True, slots=True)
class _AntennaValue:
    """One antenna's value: shared by its receptors, or one per receptor.

    ``feeds`` is ``None`` for a shared value and the two feed letters (in
    receptor order) for a receptor pair; ``tables`` then holds one table per
    receptor.
    """

    tables: tuple[_ValueTable, ...]
    feeds: tuple[str, str] | None = None


def _value_from_config(value: float | FrequencyTableConfig) -> _ValueTable:
    if isinstance(value, (int, float)):
        return _ValueTable(constant=float(value))
    return _ValueTable(
        constant=None,
        frequencies_hz=tuple(float(item) for item in value.frequencies_hz),
        values=tuple(float(item) for item in value.values),
    )


def _antenna_value_from_config(value: ReceiverValueConfig) -> _AntennaValue:
    from radiosim.io.noise_config import PerReceptorValueConfig

    if isinstance(value, PerReceptorValueConfig):
        first, second = value.values()
        return _AntennaValue(
            tables=(_value_from_config(first), _value_from_config(second)),
            feeds=value.feeds,
        )
    return _AntennaValue(tables=(_value_from_config(value),))


def _parse_positive(text: str, *, path: str, line: int, column: str) -> float:
    try:
        number = float(text)
    except ValueError as exc:
        raise NoiseResolutionError(
            path, "noise_table_value", f"line {line}: {column} is not a number"
        ) from exc
    if not math.isfinite(number) or number <= 0.0:
        raise NoiseResolutionError(
            path,
            "noise_table_value",
            f"line {line}: {column} must be finite and positive",
        )
    return number


_FILE_HEADERS: Final = (
    ("antenna_number", "frequency_hz", "value"),
    ("antenna_number", "receptor", "frequency_hz", "value"),
)
_FEED_PAIR_OF: Final = {
    "x": ("x", "y"),
    "y": ("x", "y"),
    "r": ("r", "l"),
    "l": ("r", "l"),
}


def _table_from_rows(entry: dict[float | None, float]) -> _ValueTable:
    if None in entry:
        return _ValueTable(constant=entry[None])
    ordered = sorted(cast(dict[float, float], entry).items())
    return _ValueTable(
        constant=None,
        frequencies_hz=tuple(item[0] for item in ordered),
        values=tuple(item[1] for item in ordered),
    )


def read_receiver_table_file(
    file: Path, *, path: str
) -> tuple[_AntennaValue | None, dict[int, _AntennaValue]]:
    """Read a receiver CSV table into a default and per-antenna values.

    The header is exactly ``antenna_number,frequency_hz,value`` (one value
    shared by each antenna's two receptors) or
    ``antenna_number,receptor,frequency_hz,value``.  ``*`` in the antenna
    column is the default for every antenna not listed; ``*`` in the frequency
    column is a value for every channel; ``*`` in the receptor column is a
    value shared by both receptors, and a feed letter (``x``, ``y``, ``r``,
    ``l``) is a value for that receptor alone.  One antenna (or the default)
    uses either ``*`` receptor rows or rows for both receptors of one feed
    pair, never both forms and never one receptor alone.  One receptor uses
    either one ``*`` frequency row or one or more frequency rows, never both,
    and a frequency appears at most once per receptor.  Lines starting with
    ``#`` and blank lines are skipped.
    """
    try:
        text = file.read_text(encoding="utf-8")
    except OSError as exc:
        raise NoiseResolutionError(
            path, "noise_table_unreadable", f"cannot read {file}: {exc}"
        ) from exc
    rows: list[tuple[int, list[str]]] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        rows.append((line_number, next(csv.reader([stripped]))))
    header = tuple(cell.strip() for cell in rows[0][1]) if rows else ()
    if header not in _FILE_HEADERS:
        raise NoiseResolutionError(
            path,
            "noise_table_header",
            "the first row must be exactly antenna_number,frequency_hz,value or "
            "antenna_number,receptor,frequency_hz,value",
        )
    has_receptor = len(header) == 4
    grouped: dict[int | None, dict[str, dict[float | None, float]]] = {}
    for line_number, cells in rows[1:]:
        if len(cells) != len(header):
            raise NoiseResolutionError(
                path,
                "noise_table_row",
                f"line {line_number}: expected {len(header)} columns",
            )
        stripped_cells = [cell.strip() for cell in cells]
        if has_receptor:
            antenna_text, receptor, frequency_text, value_text = stripped_cells
            if receptor != "*" and receptor not in _FEED_PAIR_OF:
                raise NoiseResolutionError(
                    path,
                    "noise_table_row",
                    f"line {line_number}: receptor must be x, y, r, l or *",
                )
        else:
            antenna_text, frequency_text, value_text = stripped_cells
            receptor = "*"
        if antenna_text == "*":
            antenna: int | None = None
        else:
            try:
                antenna = int(antenna_text)
            except ValueError as exc:
                raise NoiseResolutionError(
                    path,
                    "noise_table_row",
                    f"line {line_number}: antenna_number must be an integer or *",
                ) from exc
            if not 0 <= antenna <= MAX_ANTENNA_NUMBER:
                raise NoiseResolutionError(
                    path,
                    "noise_table_row",
                    f"line {line_number}: antenna_number is out of range",
                )
        frequency = (
            None
            if frequency_text == "*"
            else _parse_positive(
                frequency_text, path=path, line=line_number, column="frequency_hz"
            )
        )
        value = _parse_positive(value_text, path=path, line=line_number, column="value")
        by_receptor = grouped.setdefault(antenna, {})
        named = [key for key in by_receptor if key != "*"]
        if (receptor == "*" and named) or (receptor != "*" and "*" in by_receptor):
            raise NoiseResolutionError(
                path,
                "noise_table_mixed_receptors",
                f"line {line_number}: one antenna mixes a * receptor row with "
                "rows for single receptors",
            )
        if receptor != "*" and any(
            _FEED_PAIR_OF[key] != _FEED_PAIR_OF[receptor] for key in named
        ):
            raise NoiseResolutionError(
                path,
                "noise_table_mixed_receptors",
                f"line {line_number}: one antenna names receptors of two feed pairs",
            )
        entry = by_receptor.setdefault(receptor, {})
        if frequency in entry:
            raise NoiseResolutionError(
                path,
                "noise_table_duplicate",
                f"line {line_number}: a repeated row for one antenna, receptor "
                "and frequency",
            )
        if (frequency is None and entry) or (frequency is not None and None in entry):
            raise NoiseResolutionError(
                path,
                "noise_table_mixed",
                f"line {line_number}: one receptor mixes a * frequency row with "
                "frequency rows",
            )
        entry[frequency] = value
    values: dict[int | None, _AntennaValue] = {}
    for antenna, by_receptor in grouped.items():
        if "*" in by_receptor:
            values[antenna] = _AntennaValue(
                tables=(_table_from_rows(by_receptor["*"]),)
            )
            continue
        pair = _FEED_PAIR_OF[next(iter(by_receptor))]
        if set(by_receptor) != set(pair):
            shown = "*" if antenna is None else str(antenna)
            raise NoiseResolutionError(
                path,
                "noise_table_receptor_missing",
                f"antenna {shown} gives receptor {sorted(by_receptor)} but not "
                f"both of {list(pair)}; give both receptors or one * row",
            )
        values[antenna] = _AntennaValue(
            tables=tuple(_table_from_rows(by_receptor[feed]) for feed in pair),
            feeds=pair,
        )
    default = values.pop(None, None)
    return default, cast(dict[int, _AntennaValue], values)


def _table_on_channels(
    table: _ValueTable,
    frequencies_hz: np.ndarray,
    interpolation: Literal["exact", "linear"] | None,
    *,
    path: str,
) -> np.ndarray:
    if table.constant is not None:
        return np.full(frequencies_hz.shape, table.constant, dtype=np.float64)
    nodes = np.asarray(table.frequencies_hz, dtype=np.float64)
    values = np.asarray(table.values, dtype=np.float64)
    if interpolation == "exact":
        out = np.empty(frequencies_hz.shape, dtype=np.float64)
        for index, frequency in enumerate(frequencies_hz):
            match = np.flatnonzero(
                np.abs(nodes - frequency) <= EXACT_FREQUENCY_RTOL * frequency
            )
            if match.size != 1:
                raise NoiseResolutionError(
                    path,
                    "noise_table_channel_missing",
                    f"no table frequency equals channel {frequency!r} Hz under "
                    "interpolation 'exact'",
                )
            out[index] = values[match[0]]
        return out
    if interpolation == "linear":
        low = nodes[0] * (1.0 - EXACT_FREQUENCY_RTOL)
        high = nodes[-1] * (1.0 + EXACT_FREQUENCY_RTOL)
        outside = (frequencies_hz < low) | (frequencies_hz > high)
        if np.any(outside):
            raise NoiseResolutionError(
                path,
                "noise_table_extrapolation",
                f"channel {float(frequencies_hz[outside][0])!r} Hz lies outside the "
                f"table [{nodes[0]!r}, {nodes[-1]!r}] Hz; tables are never "
                "extrapolated",
            )
        if nodes.size == 1:
            return np.full(frequencies_hz.shape, values[0], dtype=np.float64)
        return np.interp(frequencies_hz, nodes, values)
    raise NoiseResolutionError(
        path,
        "noise_table_interpolation",
        "a frequency table needs interpolation 'exact' or 'linear'",
    )


@dataclass(frozen=True, slots=True)
class ResolvedReceiverQuantity:
    """One receiver quantity on every antenna, channel and receptor.

    ``values`` is ``(antenna, channel, 2)`` float64 in receptor order (the
    order of each antenna's feed letters).  ``per_receptor`` says which
    antennas were given a receptor pair rather than one shared value.
    """

    values: np.ndarray
    per_receptor: tuple[bool, ...]


def resolve_receiver_quantity(
    quantity: ReceiverQuantityConfig,
    *,
    path: str,
    antenna_numbers: Sequence[int],
    receptor_feeds: Sequence[Sequence[str]],
    frequencies_hz: np.ndarray,
) -> ResolvedReceiverQuantity:
    """Return one receiver quantity as an ``(antenna, channel, 2)`` array.

    Rows follow ``antenna_numbers``; ``receptor_feeds`` gives each antenna's
    resolved feed letters in receptor order (``("x", "y")`` or
    ``("r", "l")``, or the one letter of a single-feed antenna, which takes a
    shared value only).  Every antenna needs a value (its own or the default),
    and a per-antenna entry for an antenna the instrument does not have is
    refused.  A receptor pair must name the antenna's own feeds; a shared
    value fills both receptors.
    """
    from radiosim.io.noise_config import PerReceptorValueConfig

    frequencies = np.asarray(frequencies_hz, dtype=np.float64)
    if len(receptor_feeds) != len(antenna_numbers):
        raise ValueError("receptor_feeds must give the feeds of every antenna")
    interpolation: Literal["exact", "linear"] | None = None
    default: _AntennaValue | None
    if isinstance(quantity, (int, float)):
        default = _AntennaValue(tables=(_ValueTable(constant=float(quantity)),))
        per_antenna: dict[int, _AntennaValue] = {}
    elif isinstance(quantity, PerReceptorValueConfig):
        default = _antenna_value_from_config(quantity)
        per_antenna = {}
    elif quantity.file is not None:
        default, per_antenna = read_receiver_table_file(
            Path(quantity.file), path=f"{path}.file"
        )
        interpolation = quantity.interpolation
    else:
        default = (
            None
            if quantity.default is None
            else _antenna_value_from_config(quantity.default)
        )
        per_antenna = {
            int(number): _antenna_value_from_config(value)
            for number, value in quantity.antennas.items()
        }
        interpolation = quantity.interpolation
    unknown = sorted(set(per_antenna) - set(antenna_numbers))
    if unknown:
        raise NoiseResolutionError(
            path,
            "noise_table_unknown_antenna",
            f"antenna numbers {unknown} are not in the instrument",
        )
    rows: list[np.ndarray] = []
    flags: list[bool] = []
    for number, feeds in zip(antenna_numbers, receptor_feeds, strict=True):
        value = per_antenna.get(number, default)
        if value is None:
            raise NoiseResolutionError(
                path,
                "noise_table_antenna_missing",
                f"antenna {number} has no value and the table has no default",
            )
        if value.feeds is not None and value.feeds != tuple(feeds):
            raise NoiseResolutionError(
                path,
                "noise_receptor_feed_mismatch",
                f"antenna {number} has receptors {list(feeds)} but its value "
                f"names receptors {list(value.feeds)}",
            )
        on_channels = [
            _table_on_channels(table, frequencies, interpolation, path=path)
            for table in value.tables
        ]
        if len(on_channels) == 1:
            on_channels = on_channels * 2
        rows.append(np.stack(on_channels, axis=-1))
        flags.append(value.feeds is not None)
    values = np.asarray(rows, dtype=np.float64).reshape(
        len(antenna_numbers), frequencies.size, 2
    )
    return ResolvedReceiverQuantity(values=values, per_receptor=tuple(flags))


#: The quantity the receiver was given as.
ReceiverQuantityName = Literal["sefd_per_receptor_jy", "t_rx_k"]


def _sefd_from_temperature(t_rx_k: np.ndarray, area_m2: np.ndarray) -> np.ndarray:
    return 2.0 * BOLTZMANN_J_PER_K * t_rx_k / area_m2 / JANSKY


@dataclass(frozen=True, slots=True)
class ResolvedReceiver:
    """The receiver of every antenna on every channel, frozen for one run.

    Every array is ``(antenna, channel, 2)``: the last axis is the antenna's
    two receptors in feed order (``receptor_feeds``).  ``per_receptor`` says
    whether any antenna's two receptors were given separate values (a
    receptor pair, or an effective area derived from the beam).  A single-feed
    antenna names its one feed and repeats that receptor's value in both
    entries; the products of the receptor it lacks are never published.

    With ``effective_area_source == "beam_solid_angle"`` the area comes from
    the run's own beam and is set by :meth:`with_beam_area` once the beam is
    loaded; until then ``sefd_per_receptor_jy`` and ``effective_area_m2`` are
    ``None`` and the receiver cannot drive a noise plan.
    """

    quantity: ReceiverQuantityName
    antenna_numbers: tuple[int, ...]
    receptor_feeds: tuple[tuple[str, ...], ...]
    native_is_output_basis: tuple[bool, ...]
    per_receptor: bool
    sefd_per_receptor_jy: np.ndarray | None
    t_rx_k: np.ndarray | None
    effective_area_m2: np.ndarray | None
    effective_area_source: Literal["configured", "beam_solid_angle"] | None
    beam_area_quadrature: Mapping[str, object] | None = None
    #: Each antenna's basis transform ``H`` from its receptors to the reported
    #: correlations, for the correlated models; ``None`` for the independent
    #: model, which then refuses unequal receptors on a transformed antenna.
    output_transforms: tuple[np.ndarray, ...] | None = None

    @property
    def complete(self) -> bool:
        """Whether every receptor of every antenna has its SEFD."""
        return self.sefd_per_receptor_jy is not None

    def with_beam_area(
        self, area_m2: np.ndarray, quadrature: Mapping[str, object]
    ) -> ResolvedReceiver:
        """Return the receiver completed by the beam-derived effective area."""
        if self.effective_area_source != "beam_solid_angle" or self.t_rx_k is None:
            raise ValueError("this receiver does not take its area from the beam")
        area = np.array(area_m2, dtype=np.float64, copy=True)
        if area.shape != self.t_rx_k.shape:
            raise ValueError("the beam area must be (antenna, channel, 2)")
        if not np.all(np.isfinite(area)) or np.any(area <= 0.0):
            raise NoiseResolutionError(
                "noise.receiver.effective_area_m2",
                "noise_beam_area_nonpositive",
                "the beam gives a nonpositive or nonfinite effective area",
            )
        # A beam whose two receptors differ beyond rounding cannot be drawn
        # independently on an antenna reported in another basis; a scalar
        # beam's two receptors agree to rounding and pass.
        if self.output_transforms is None:
            _refuse_unequal_receptors_off_basis(
                self.antenna_numbers,
                self.native_is_output_basis,
                area,
                path="noise.receiver.effective_area_m2",
                relative_tolerance=BEAM_AREA_RECEPTOR_RTOL,
            )
        sefd = _sefd_from_temperature(self.t_rx_k, area)
        area.setflags(write=False)
        sefd.setflags(write=False)
        return dataclasses.replace(
            self,
            per_receptor=True,
            sefd_per_receptor_jy=sefd,
            effective_area_m2=area,
            beam_area_quadrature=MappingProxyType(dict(quadrature)),
        )

    def output_power(self, row: int) -> np.ndarray:
        """Return antenna ``row``'s receiver power ``(F, 2, 2)`` as reported.

        ``H diag(SEFD_a / 2) H^H``: diagonal when the antenna is reported in
        its own basis or its receptors are equal, and otherwise with the
        coherence that mixing two unequal receptors gives.
        """
        if self.sefd_per_receptor_jy is None or self.output_transforms is None:
            raise ValueError("the receiver has no SEFD or no basis transforms")
        power = 0.5 * self.sefd_per_receptor_jy[row]
        out = np.zeros((power.shape[0], 2, 2), dtype=np.complex128)
        if self.native_is_output_basis[row]:
            out[:, 0, 0] = power[:, 0]
            out[:, 1, 1] = power[:, 1]
            return out
        # H is unitary, so the mean stays on the diagonal exactly and only
        # half the difference is transformed.
        transform = self.output_transforms[row]
        mixed = transform @ np.diag([1.0, -1.0]) @ transform.conj().T
        mean = 0.5 * (power[:, 0] + power[:, 1])
        out[:, 0, 0] = mean
        out[:, 1, 1] = mean
        half_difference = 0.5 * (power[:, 0] - power[:, 1])
        return out + half_difference[:, None, None] * mixed[None]

    def to_snapshot(self) -> dict[str, object]:
        """Return the JSON-safe receiver record.

        A receiver whose two receptors share every value records 2-D
        ``(antenna, channel)`` lists, exactly as before separate receptor
        values existed; one with separate values records 3-D
        ``(antenna, channel, receptor)`` lists and names the feeds.
        """
        if self.sefd_per_receptor_jy is None:
            raise ValueError("the receiver's beam-derived area is not resolved yet")

        def shown(array: np.ndarray) -> object:
            return array.tolist() if self.per_receptor else array[:, :, 0].tolist()

        snapshot: dict[str, object] = {
            "quantity": self.quantity,
            "antenna_numbers": list(self.antenna_numbers),
            "sefd_per_receptor_jy": shown(self.sefd_per_receptor_jy),
        }
        if self.per_receptor:
            snapshot["receptor_values"] = "per_receptor"
            snapshot["receptor_feeds"] = [list(feeds) for feeds in self.receptor_feeds]
        if self.t_rx_k is not None and self.effective_area_m2 is not None:
            snapshot["t_rx_k"] = shown(self.t_rx_k)
            snapshot["effective_area_m2"] = shown(self.effective_area_m2)
        if self.effective_area_source == "beam_solid_angle":
            snapshot["effective_area_source"] = "beam_solid_angle"
            snapshot["beam_area_quadrature"] = dict(self.beam_area_quadrature or {})
        return snapshot


def resolve_receiver(
    receiver: ReceiverConfig,
    *,
    antenna_numbers: Sequence[int],
    receptor_feeds: Sequence[Sequence[str]],
    native_is_output_basis: Sequence[bool],
    frequencies_hz: np.ndarray,
    output_transforms: Sequence[np.ndarray] | None = None,
) -> ResolvedReceiver:
    """Resolve the receiver to a per-receptor SEFD in Jy per antenna and channel.

    ``receptor_feeds`` gives each antenna's feed letters and
    ``native_is_output_basis`` whether the run reports that antenna in its own
    receptor basis.  Two receptors with different values are refused on an
    antenna reported in another basis: the reported correlations then mix
    both receptors, and their noise is no longer independent per product.  The
    correlated models draw that noise; they pass each antenna's
    ``output_transforms`` (:func:`~radiosim.core.jones.receptor.basis_transform_matrix`)
    and are not refused.  With ``effective_area_m2: from_beam_solid_angle`` the SEFD is
    left for :meth:`ResolvedReceiver.with_beam_area`.
    """
    numbers = tuple(int(number) for number in antenna_numbers)
    feeds = tuple(tuple(str(feed) for feed in letters) for letters in receptor_feeds)
    native = tuple(bool(flag) for flag in native_is_output_basis)
    if len(feeds) != len(numbers) or len(native) != len(numbers):
        raise ValueError("give one set of feeds and one basis flag per antenna")
    if any(len(letters) not in (1, 2) for letters in feeds):
        raise ValueError("an antenna has one feed or two")
    if output_transforms is not None and len(output_transforms) != len(numbers):
        raise ValueError("give one basis transform per antenna")
    out_of_range = [n for n in numbers if not 0 <= n <= MAX_ANTENNA_NUMBER]
    if out_of_range:
        raise NoiseUnsupportedError(
            "noise",
            "noise_antenna_number_range",
            f"antenna numbers {out_of_range} lie outside [0, 2**30); the noise "
            "generator keys each draw by antenna number in 30 bits",
        )

    def resolve(name: str) -> ResolvedReceiverQuantity:
        return resolve_receiver_quantity(
            getattr(receiver, name),
            path=f"noise.receiver.{name}",
            antenna_numbers=numbers,
            receptor_feeds=feeds,
            frequencies_hz=frequencies_hz,
        )

    area_source: Literal["configured", "beam_solid_angle"] | None = None
    if receiver.sefd_per_receptor_jy is not None:
        sefd_quantity = resolve("sefd_per_receptor_jy")
        sefd: np.ndarray | None = sefd_quantity.values
        flags = sefd_quantity.per_receptor
        t_rx = None
        area = None
        quantity: ReceiverQuantityName = "sefd_per_receptor_jy"
    else:
        t_rx_quantity = resolve("t_rx_k")
        t_rx = t_rx_quantity.values
        flags = t_rx_quantity.per_receptor
        quantity = "t_rx_k"
        if receiver.effective_area_m2 == "from_beam_solid_angle":
            area = None
            sefd = None
            area_source = "beam_solid_angle"
        else:
            area_quantity = resolve("effective_area_m2")
            area = area_quantity.values
            flags = tuple(
                a or b for a, b in zip(flags, area_quantity.per_receptor, strict=True)
            )
            sefd = _sefd_from_temperature(t_rx, area)
            area_source = "configured"
    for array in (sefd, t_rx, area):
        if array is not None:
            array.setflags(write=False)
    if output_transforms is None:
        _refuse_unequal_receptors_off_basis(
            numbers,
            native,
            (sefd if sefd is not None else t_rx),
            path="noise.receiver",
        )
    return ResolvedReceiver(
        quantity=quantity,
        antenna_numbers=numbers,
        receptor_feeds=feeds,
        native_is_output_basis=native,
        per_receptor=any(flags),
        sefd_per_receptor_jy=sefd,
        t_rx_k=t_rx,
        effective_area_m2=area,
        effective_area_source=area_source,
        output_transforms=(
            None
            if output_transforms is None
            else tuple(
                np.array(matrix, dtype=np.complex128, copy=True)
                for matrix in output_transforms
            )
        ),
    )


def _refuse_unequal_receptors_off_basis(
    numbers: Sequence[int],
    native_is_output_basis: Sequence[bool],
    values: np.ndarray | None,
    *,
    path: str,
    relative_tolerance: float = 0.0,
) -> None:
    """Refuse two different receptor values on an antenna reported in another basis.

    Configured values must be equal exactly; a beam-derived area within
    ``relative_tolerance`` counts as equal.
    """
    if values is None:
        return
    for row, (number, native) in enumerate(
        zip(numbers, native_is_output_basis, strict=True)
    ):
        if native:
            continue
        if not np.allclose(
            values[row, :, 0], values[row, :, 1], rtol=relative_tolerance, atol=0.0
        ):
            raise NoiseUnsupportedError(
                path,
                "noise_receptor_values_basis_transform",
                f"antenna {number} is reported in a basis other than its own "
                "receptors, so each reported correlation mixes both receptors; "
                "different values for its two receptors would correlate the "
                "noise between products, which the independent model does not "
                "draw.  Give both receptors one value, report the antenna in "
                "its own basis, or use model 'baseline_covariance' or "
                "'array_covariance'",
            )


# ------------------------------------------------- effective area from the beam

#: The method literal of the beam-derived effective area, recorded with it.
BEAM_AREA_METHOD: Final = "radiosim.noise.beam-solid-angle.v1"
#: The relative accuracy the beam solid-angle quadrature must reach, judged by
#: doubling the azimuth and zenith-angle resolutions separately.
BEAM_AREA_RTOL: Final = 1e-10
#: Two beam-derived receptor areas of one antenna this close count as equal
#: when the antenna is reported in another basis: rounding, nothing wider.
BEAM_AREA_RECEPTOR_RTOL: Final = 1e-12
#: Gauss-Legendre nodes per zenith-angle panel.
_BEAM_AREA_GL_ORDER: Final = 8
#: Directions evaluated per beam call; bounds the working memory.
_BEAM_AREA_CHUNK: Final = 1 << 18
#: Refinement rounds before the quadrature gives up.
_BEAM_AREA_MAX_ROUNDS: Final = 6
_SPEED_OF_LIGHT_M_PER_S: Final = 299_792_458.0


def _hemisphere_rule(
    panels: int, azimuth_factor: int, feature_scale_rad: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(altitude, azimuth, weight)`` of one hemisphere quadrature.

    Zenith angle ``theta`` in ``[0, pi/2]`` is split into ``panels`` equal
    panels with Gauss-Legendre nodes; each ring at ``theta`` has ``M`` equally
    spaced azimuths (the periodic trapezoid rule), ``M`` the power of two that
    gives at least four points per ``feature_scale_rad`` of arc
    ``2 pi sin(theta)`` (at least 8), times ``azimuth_factor``.  The weights
    include ``sin(theta)``, so ``sum(weight * f)`` approximates the integral
    of ``f`` over the solid angle of the visible hemisphere.
    """
    nodes, weights = np.polynomial.legendre.leggauss(_BEAM_AREA_GL_ORDER)
    width = (math.pi / 2.0) / panels
    starts = width * np.arange(panels, dtype=np.float64)
    theta = (starts[:, None] + 0.5 * width * (nodes[None, :] + 1.0)).ravel()
    theta_weight = np.tile(0.5 * width * weights, panels) * np.sin(theta)
    altitudes: list[np.ndarray] = []
    azimuths: list[np.ndarray] = []
    out_weights: list[np.ndarray] = []
    for ring_theta, ring_weight in zip(theta, theta_weight, strict=True):
        needed = max(
            8, math.ceil(4.0 * 2.0 * math.pi * math.sin(ring_theta) / feature_scale_rad)
        )
        count = (1 << (needed - 1).bit_length()) * azimuth_factor
        azimuths.append(2.0 * math.pi * np.arange(count, dtype=np.float64) / count)
        altitudes.append(np.full(count, math.pi / 2.0 - ring_theta))
        out_weights.append(np.full(count, ring_weight * 2.0 * math.pi / count))
    return (
        np.concatenate(altitudes),
        np.concatenate(azimuths),
        np.concatenate(out_weights),
    )


#: Two cut circles closer than this to parallel share their intersections.
_CUT_PARALLEL_TOLERANCE: Final = 1e-12


def _cut_longitudes(zeniths: np.ndarray) -> np.ndarray:
    """Return the azimuths at which the iterated integral has a kink.

    The cuts are the true horizon and the horizon of every sampled frame
    (normal ``zeniths[k]``).  Along a meridian the inner integral is split at
    each cut, so the outer integrand is smooth except where two cuts cross
    in the visible sky (their order along the meridian swaps) or a cut meets
    the true horizon (its crossing leaves the meridian).  Both are pairwise
    intersections of the circles; their azimuths are returned, sorted.
    """
    circles = np.vstack([zeniths, np.array([[0.0, 0.0, 1.0]])])
    longitudes: list[float] = []
    for first in range(circles.shape[0]):
        for second in range(first + 1, circles.shape[0]):
            line = np.cross(circles[first], circles[second])
            length = float(np.linalg.norm(line))
            if length <= _CUT_PARALLEL_TOLERANCE:
                continue
            for point in (line / length, -line / length):
                east, north, up = (float(value) for value in point)
                if up < -_CUT_PARALLEL_TOLERANCE:
                    continue
                if math.hypot(east, north) <= _CUT_PARALLEL_TOLERANCE:
                    continue  # the zenith: every meridian starts there
                longitudes.append(math.atan2(east, north) % (2.0 * math.pi))
    return np.unique(np.asarray(longitudes, dtype=np.float64))


def _cut_hemisphere_rule(
    panels: int,
    azimuth_factor: int,
    feature_scale_rad: float,
    zeniths: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(altitude, azimuth, weight)`` of a hemisphere rule split at cuts.

    The integral is iterated: azimuth outside, zenith angle inside along each
    meridian.  The inner interval ``[0, pi/2]`` is split into ``panels``
    equal panels and, in addition, at the exact zenith angle where the
    meridian crosses each sampled frame's horizon, so every piece carries a
    smooth integrand.  The outer interval ``[0, 2 pi)`` is split into panels
    no wider than half the feature scale (a power of two count, times
    ``azimuth_factor``) and, in addition, at :func:`_cut_longitudes`.  Every
    piece uses ``_BEAM_AREA_GL_ORDER`` Gauss-Legendre nodes, so the rule
    converges spectrally however the cuts lie.
    """
    nodes, node_weights = np.polynomial.legendre.leggauss(_BEAM_AREA_GL_ORDER)

    def gauss(edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        low = edges[:-1, None]
        half = 0.5 * np.diff(edges)[:, None]
        return (
            (low + half * (nodes[None, :] + 1.0)).ravel(),
            (half * node_weights[None, :]).ravel(),
        )

    needed = max(8, math.ceil(2.0 * math.pi / (0.5 * feature_scale_rad)))
    count = (1 << (needed - 1).bit_length()) * azimuth_factor
    outer_edges = np.union1d(
        np.linspace(0.0, 2.0 * math.pi, count + 1), _cut_longitudes(zeniths)
    )
    phi, phi_weight = gauss(outer_edges)
    base_edges = np.linspace(0.0, math.pi / 2.0, panels + 1)
    altitudes: list[np.ndarray] = []
    azimuths: list[np.ndarray] = []
    out_weights: list[np.ndarray] = []
    for meridian, meridian_weight in zip(phi, phi_weight, strict=True):
        # n . s(theta) = a sin(theta) + n_up cos(theta) along the meridian,
        # which changes sign at most once on [0, pi/2].
        along = zeniths[:, 0] * math.sin(meridian) + zeniths[:, 1] * math.cos(meridian)
        crossing = np.arctan2(zeniths[:, 2], -along) % math.pi
        inside = crossing[(crossing > 0.0) & (crossing < math.pi / 2.0)]
        theta, theta_weight = gauss(np.union1d(base_edges, inside))
        altitudes.append(math.pi / 2.0 - theta)
        azimuths.append(np.full(theta.size, meridian))
        out_weights.append(meridian_weight * theta_weight * np.sin(theta))
    return (
        np.concatenate(altitudes),
        np.concatenate(azimuths),
        np.concatenate(out_weights),
    )


def _receptor_solid_angles(
    response: Callable[[np.ndarray, np.ndarray], np.ndarray],
    panels: int,
    azimuth_factor: int,
    feature_scale_rad: float,
    zeniths: np.ndarray | None = None,
) -> np.ndarray:
    """Return ``integral P_a dOmega`` for both receptors under one rule."""
    if zeniths is None or zeniths.shape[0] == 0:
        altitude, azimuth, weight = _hemisphere_rule(
            panels, azimuth_factor, feature_scale_rad
        )
    else:
        altitude, azimuth, weight = _cut_hemisphere_rule(
            panels, azimuth_factor, feature_scale_rad, zeniths
        )
    total = np.zeros(2, dtype=np.float64)
    for start in range(0, altitude.size, _BEAM_AREA_CHUNK):
        stop = min(altitude.size, start + _BEAM_AREA_CHUNK)
        power = response(altitude[start:stop], azimuth[start:stop])
        total += weight[start:stop] @ power
    return total


def beam_receptor_solid_angle(
    response: Callable[[np.ndarray, np.ndarray], np.ndarray],
    *,
    feature_scale_rad: float,
    relative_tolerance: float = BEAM_AREA_RTOL,
    zeniths: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Return ``Omega_a = integral P_a dOmega`` over the visible hemisphere.

    ``response(altitude, azimuth)`` returns the ``(n, 2)`` receptor power
    pattern.  ``zeniths`` are the topocentric zeniths of the frames the
    response is sampled in (:meth:`BeamSystem.sampled_frame_zeniths`); the
    response is cut at each frame's horizon.  Without any the rule is
    :func:`_hemisphere_rule`, otherwise :func:`_cut_hemisphere_rule`, which
    splits at the cuts.  Starting from panels of
    half the feature scale it doubles the azimuth count and, separately, the
    panel count, and accepts when each doubling changes both receptors'
    integrals by at most ``relative_tolerance``.  It returns the integrals of
    the accepted (coarser) rule and the sum of the two observed relative
    changes, which bounds its error when the doubled rules are much closer to
    the integral, as they are for a converging rule.  It refuses after
    ``_BEAM_AREA_MAX_ROUNDS`` rounds.
    """
    if not math.isfinite(feature_scale_rad) or feature_scale_rad <= 0.0:
        raise ValueError("feature_scale_rad must be finite and positive")
    panels = max(4, math.ceil((math.pi / 2.0) / (0.5 * feature_scale_rad)))
    factor = 1
    current = _receptor_solid_angles(
        response, panels, factor, feature_scale_rad, zeniths
    )
    for _ in range(_BEAM_AREA_MAX_ROUNDS):
        finer_azimuth = _receptor_solid_angles(
            response, panels, 2 * factor, feature_scale_rad, zeniths
        )
        finer_theta = _receptor_solid_angles(
            response, 2 * panels, factor, feature_scale_rad, zeniths
        )
        if np.any(current <= 0.0):
            raise NoiseResolutionError(
                "noise.receiver.effective_area_m2",
                "noise_beam_area_nonpositive",
                "a receptor's beam power integrates to zero over the visible sky",
            )
        azimuth_change = float(np.max(np.abs(finer_azimuth - current) / current))
        theta_change = float(np.max(np.abs(finer_theta - current) / current))
        if azimuth_change <= relative_tolerance and theta_change <= relative_tolerance:
            return current, azimuth_change + theta_change
        if azimuth_change > relative_tolerance:
            factor *= 2
        if theta_change > relative_tolerance:
            panels *= 2
        current = _receptor_solid_angles(
            response, panels, factor, feature_scale_rad, zeniths
        )
    raise NoiseResolutionError(
        "noise.receiver.effective_area_m2",
        "noise_beam_area_unconverged",
        f"the beam solid angle did not converge to a relative {relative_tolerance} "
        f"in {_BEAM_AREA_MAX_ROUNDS} refinement rounds",
    )


def beam_effective_area_m2(
    beam_system: BeamSystem,
    *,
    antennas: Sequence[AntennaId],
    receptor_matrices: Sequence[np.ndarray],
    frequencies_hz: np.ndarray,
    time_mjd: float,
    relative_tolerance: float = BEAM_AREA_RTOL,
    aperture_physics: Literal["in_pattern", "divided_out"] | None = None,
) -> tuple[np.ndarray, dict[str, object]]:
    """Return ``A_a = lambda^2 / Omega_a`` per antenna, channel and receptor.

    The beam is the run's own: ``beam_system.evaluate_jones`` for each
    antenna, composed with the antenna's receptor matrix ``C`` exactly as the
    canonical chain composes them, so receptor ``a`` receives
    ``P_a(s) = sum_j |(C E)_aj(s)|^2`` from unit unpolarized brightness (both
    incident polarizations summed).  ``Omega_a`` integrates ``P_a`` over the
    visible hemisphere, the sky the run's autocorrelations integrate, so a
    uniform sky of temperature ``T`` gives the parallel-hand auto
    ``k T / A_a`` (sum convention) and ``P = V + SEFD_rx/2`` stays consistent
    with ``SEFD = 2 k T_rx / A_a``.  A single-feed antenna's ``C`` has one zero
    row, a receptor with no pattern to integrate; both entries then hold the
    area of the receptor it has.

    Aperture blockage, support legs, illumination tapers, squint, pointing
    offsets and full-efield responses all enter through the pattern.  A
    pointing offset or squint cuts the pattern at the horizon of each frame it
    is sampled in (:meth:`BeamSystem.sampled_frame_zeniths`), inside the
    visible sky; the rule then splits at every cut
    (:func:`_cut_hemisphere_rule`), so it converges as fast as for a
    zenith-pointed beam.  The Ruze
    factor does not: RadioSim applies it as a uniform scale ``eta_s`` on the
    power pattern and keeps none of the scattered power, so the run's flux
    scale is that of the smooth surface, and dividing it out gives the
    smooth-surface area that scale implies.  The signal keeps its ``eta_s``,
    so the signal-to-noise ratio carries the Ruze loss once.

    ``Omega_a`` scales with ``P_a``: a pattern scaled by ``g`` gives ``g``
    times the solid angle and ``1 / g`` times the area.  A pattern that peaks
    at 1 gives the textbook ``lambda^2 / Omega_A``; any loss that lowers the
    pattern below the unmodified aperture's raises the area.

    The beam is fixed to the ground for every phase centre RadioSim has, so
    one time (``time_mjd``) serves the whole run.

    ``aperture_physics`` is the choice :func:`aperture_physics_choice`
    returned, recorded and nothing else: under ``divided_out`` the caller
    passes the beam system of the unmodified ideal aperture.
    """
    from radiosim.core.beam.runtime import ruze_power_efficiency

    frequencies = np.asarray(frequencies_hz, dtype=np.float64)
    if len(receptor_matrices) != len(antennas):
        raise ValueError("give one receptor matrix per antenna")
    state = beam_system.state
    handler_of = dict(state.assignment_handler_ids)
    scales_of = {
        handler.handler_id: handler.voltage_feature_scale_by_frequency
        for handler in state.handlers
    }
    surface_of = {
        assignment.antenna_id: assignment.surface_error
        for assignment in state.resolved.assignments
    }
    areas = np.empty((len(antennas), frequencies.size, 2), dtype=np.float64)
    worst = 0.0
    cache: dict[tuple[str, bytes, int], np.ndarray] = {}
    for row, (antenna, matrix) in enumerate(
        zip(antennas, receptor_matrices, strict=True)
    ):
        receptor = np.array(matrix, dtype=np.complex128, copy=True)
        absent = ~np.any(receptor != 0.0, axis=1)
        if np.all(absent):
            raise ValueError(f"antenna {antenna.number} has no receptor response")
        if np.any(absent):
            receptor[absent] = receptor[~absent]
        scale_table = scales_of[handler_of[antenna]]
        surface = surface_of.get(antenna)
        key_base = (beam_system.response_key(antenna), receptor.tobytes())
        for channel, frequency in enumerate(frequencies):
            key = (*key_base, channel)
            if key in cache:
                areas[row, channel] = cache[key]
                continue
            scale = next(
                (
                    value
                    for nominal, value in scale_table
                    if abs(nominal - frequency) <= EXACT_FREQUENCY_RTOL * frequency
                ),
                None,
            )
            if scale is None:
                raise NoiseResolutionError(
                    "noise.receiver.effective_area_m2",
                    "noise_beam_area_frequency",
                    f"the beam has no feature scale at channel {frequency!r} Hz",
                )
            wavelength = _SPEED_OF_LIGHT_M_PER_S / float(frequency)
            ruze = (
                1.0
                if surface is None
                else ruze_power_efficiency(
                    rms_surface_error_m=surface.rms_surface_error_m,
                    wavelength_m=wavelength,
                )
            )
            if ruze <= 0.0:
                raise NoiseResolutionError(
                    "noise.receiver.effective_area_m2",
                    "noise_beam_area_nonpositive",
                    f"antenna {antenna.number}'s Ruze efficiency underflows to "
                    f"zero at {frequency!r} Hz",
                )

            def response(
                altitude: np.ndarray,
                azimuth: np.ndarray,
                antenna: AntennaId = antenna,
                frequency: float = float(frequency),
                receptor: np.ndarray = receptor,
                ruze: float = ruze,
            ) -> np.ndarray:
                jones = np.asarray(
                    beam_system.evaluate_jones(
                        antenna,
                        altitude_rad=altitude,
                        azimuth_rad=azimuth,
                        frequency_hz=frequency,
                        time_mjd=float(time_mjd),
                    ),
                    dtype=np.complex128,
                )
                composed = receptor[None, :, :] @ jones
                return np.sum(np.abs(composed) ** 2, axis=2) / ruze

            solid_angle, change = beam_receptor_solid_angle(
                response,
                feature_scale_rad=float(scale),
                relative_tolerance=relative_tolerance,
                zeniths=beam_system.sampled_frame_zeniths(
                    antenna, frequency_hz=float(frequency)
                ),
            )
            worst = max(worst, change)
            value = wavelength * wavelength / solid_angle
            cache[key] = value
            areas[row, channel] = value
    record: dict[str, object] = {
        "method": BEAM_AREA_METHOD,
        "domain": "visible_hemisphere",
        "ruze": "divided_out",
        "relative_tolerance": relative_tolerance,
        "max_estimated_relative_error": worst,
    }
    if aperture_physics is not None:
        record["aperture_physics"] = aperture_physics
    return areas, record


def aperture_physics_choice(
    *,
    present: bool,
    choice: Literal["in_pattern", "divided_out"] | None,
) -> Literal["in_pattern", "divided_out"] | None:
    """Check ``noise.receiver.aperture_physics`` against the run's beams.

    A ``beams.aperture_physics`` block (blockage, support legs, a Zernike
    surface) changes the pattern while the unmodified ideal aperture stays its
    normalization, and RadioSim keeps none of the power the block removes or
    scatters.  Two areas then follow from the beam, and each is right for one
    thing:

    ``in_pattern``
        ``lambda^2 / Omega`` of the modified pattern.  The run's own
        autocorrelation of a uniform sky and the receiver power stay on one
        scale; a point source's signal-to-noise ratio is off by the factor
        ``Omega_ideal / Omega_modified``: high for a blockage, which removes
        power, and slightly low for a measured Zernike defocus, which spreads
        more of it into the visible hemisphere.
    ``divided_out``
        ``lambda^2 / Omega`` of the unmodified ideal aperture, the scale the
        pattern is normalized to.  A point source's signal-to-noise ratio
        carries the aperture loss once, in the signal, as the Ruze factor
        does; the sky autocorrelation is off against the receiver by the same
        factor.

    The choice is required exactly when the block is present and refused
    otherwise.
    """
    path = "noise.receiver.aperture_physics"
    if present and choice is None:
        raise NoiseResolutionError(
            path,
            "noise_beam_area_aperture_choice_required",
            "the beams carry aperture_physics, which changes the pattern the "
            "effective area integrates; choose in_pattern (the modified "
            "pattern's area) or divided_out (the unmodified aperture's)",
        )
    if not present and choice is not None:
        raise NoiseResolutionError(
            path,
            "noise_beam_area_aperture_choice_unused",
            "noise.receiver.aperture_physics is set, but the beams carry no "
            "aperture_physics block for it to apply to",
        )
    return choice


# ------------------------------------------------------------------- the stage


@dataclass(frozen=True, slots=True)
class NoiseRealisation:
    """One drawn realisation, ready to add to the noiseless cube.

    ``noise`` is ``(T, B, F, 4)`` complex128 and includes the deterministic
    receiver bias on published parallel-hand autocorrelations; ``sigma`` is the
    ``(T, B, F, 4)`` standard deviation of the complex noise, zero where no
    noise was added; ``record`` is the JSON-safe noise record without the
    noiseless digest, which the result builder adds.
    """

    noise: np.ndarray
    sigma: np.ndarray
    record: Mapping[str, object]
    store_noiseless: bool


def autocorrelation_antennas(pairs: Sequence[tuple[int, int]]) -> tuple[int, ...]:
    """Return the antennas whose autocorrelation the published pairs contain."""
    return tuple(sorted({p for p, q in pairs if p == q}))


def needed_power_antennas(pairs: Sequence[tuple[int, int]]) -> tuple[int, ...]:
    """Return every antenna one of the published pairs uses."""
    return tuple(sorted({number for pair in pairs for number in pair}))


def needed_coherence_pairs(
    config: NoiseConfig,
    pairs: Sequence[tuple[int, int]],
    antenna_numbers: Sequence[int],
) -> tuple[tuple[int, int], ...]:
    """Return every pair whose noiseless visibility the noise model uses.

    Nothing with the sky excluded.  ``independent`` uses the autocorrelation of
    each antenna a published pair has; ``baseline_covariance`` those and the
    published pairs; ``array_covariance`` every pair of the instrument's
    antennas, published or not, so that its draws do not depend on the
    selection.
    """
    if config.sky_temperature != "run_autocorrelations":
        return ()
    if config.model == "array_covariance":
        numbers = sorted(antenna_numbers)
        return tuple((p, q) for index, p in enumerate(numbers) for q in numbers[index:])
    needed = {(number, number) for number in needed_power_antennas(pairs)}
    if config.model == "baseline_covariance":
        needed |= set(pairs)
    return tuple(sorted(needed))


# The correlated models use elementwise arithmetic and einsum loops only, never
# BLAS or LAPACK: a threaded library may round differently with its thread
# count, and a noise realisation must not.


def _product(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    return np.einsum("...ij,...jk->...ik", left, right, optimize=False)


def _adjoint(matrix: np.ndarray) -> np.ndarray:
    return np.conj(np.swapaxes(matrix, -1, -2))


def _cholesky_lower(matrix: np.ndarray) -> np.ndarray:
    """Return the lower Cholesky factor of a stack of Hermitian matrices.

    A pivot that does not stand above the rounding of its own diagonal entry is
    refused: the matrix is then not a coherence matrix (a visibility exceeds
    what its two powers allow), or float64 cannot resolve the receiver power
    against the sky.
    """
    work = np.array(matrix, dtype=np.complex128, copy=True)
    size = work.shape[-1]
    floor = 64.0 * size * np.finfo(np.float64).eps
    diagonal = np.einsum("...ii->...i", work).real.copy()
    factor = np.zeros_like(work)
    for column in range(size):
        pivot = work[..., column, column].real
        if not np.all(pivot > floor * diagonal[..., column]):
            raise NoiseResolutionError(
                "noise.model",
                "noise_coherence_not_positive",
                "the receptor coherence matrix (the noiseless visibilities plus "
                "the receiver power) is not positive definite to float64 "
                "precision, so no voltages have it; a visibility is larger than "
                "its two receptor powers allow, or the receiver power is lost in "
                "the rounding of the sky power",
            )
        root = np.sqrt(pivot)
        values = work[..., column:, column] / root[..., None]
        values[..., 0] = root
        factor[..., column:, column] = values
        below = values[..., 1:]
        work[..., column + 1 :, column + 1 :] -= (
            below[..., :, None] * np.conj(below)[..., None, :]
        )
    return factor


def _hermitian_unit(draws: np.ndarray) -> np.ndarray:
    """Return the Hermitian ``W`` of one antenna from its four unit draws.

    Real unit normals on the diagonal and one unit complex normal off it, the
    same use of the draws as the independent model's autocorrelations.
    """
    matrix = np.zeros((*draws.shape[:-1], 2, 2), dtype=np.complex128)
    matrix[..., 0, 0] = math.sqrt(2.0) * np.real(draws[..., 0])
    matrix[..., 1, 1] = math.sqrt(2.0) * np.real(draws[..., 3])
    matrix[..., 0, 1] = draws[..., 1]
    matrix[..., 1, 0] = np.conj(draws[..., 1])
    return matrix


@dataclass(frozen=True, slots=True)
class ThermalNoisePlan:
    """Everything the stage needs except the noiseless cube itself.

    ``internal_autocorrelations`` maps an antenna number to its noiseless
    parallel-hand auto powers ``(T, F, 2)`` from an internal solve, for each
    antenna the published selection uses but whose autocorrelation it does not
    publish.  It is empty when the sky is excluded or the selection already
    publishes every needed autocorrelation.  It serves the independent model;
    the correlated models take ``internal_coherences`` instead, which maps a
    pair to its noiseless ``(T, F, 2, 2)`` visibility from an internal solve
    and, where given, replaces the published one.

    ``frequencies_hz`` is needed by the OSKAR generator alone, whose runs have
    evenly spaced channels.

    Construction refuses a generator this module does not implement, a
    receiver whose beam-derived area is still pending, a missing internal
    autocorrelation, and a run the OSKAR generator cannot represent, so no plan
    that could draw the wrong noise exists.
    """

    config: NoiseConfig
    receiver: ResolvedReceiver
    pairs: tuple[tuple[int, int], ...]
    integration_time_seconds: np.ndarray
    channel_widths_hz: np.ndarray
    internal_autocorrelations: Mapping[int, np.ndarray]
    internal_coherences: Mapping[tuple[int, int], np.ndarray] = field(
        default_factory=dict[tuple[int, int], np.ndarray]
    )
    frequencies_hz: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.config.generator not in (NOISE_GENERATOR, OSKAR_NOISE_GENERATOR):
            raise NoiseUnsupportedError(
                "noise.generator",
                "noise_generator_unknown",
                f"generator {self.config.generator!r} is not implemented; the "
                f"implemented generators are {NOISE_GENERATOR!r} and "
                f"{OSKAR_NOISE_GENERATOR!r}",
            )
        if not self.receiver.complete:
            raise ValueError(
                "the receiver's effective area from the beam is not resolved yet"
            )
        if self.config.generator == OSKAR_NOISE_GENERATOR:
            if self.frequencies_hz is None:
                raise ValueError("the OSKAR generator needs the channel frequencies")
            check_oskar_representable(
                self.config,
                receiver=self.receiver,
                frequencies_hz=self.frequencies_hz,
                channel_widths_hz=self.channel_widths_hz,
                integration_time_seconds=self.integration_time_seconds,
            )
        else:
            from radiosim.io.noise_config import oskar_generator_conflicts

            conflicts = oskar_generator_conflicts(self.config)
            if conflicts:
                raise NoiseUnsupportedError(*conflicts[0])
        correlated = self.config.model != "independent"
        if correlated != (self.receiver.output_transforms is not None):
            raise ValueError(
                "the correlated noise models, and only they, need the receiver "
                "resolved with output_transforms"
            )
        if correlated:
            missing_pairs = (
                set(
                    needed_coherence_pairs(
                        self.config, self.pairs, self.receiver.antenna_numbers
                    )
                )
                - set(self.pairs)
                - set(self.internal_coherences)
            )
            if missing_pairs:
                raise ValueError(
                    f"internal coherences are missing for pairs {sorted(missing_pairs)}"
                )
        elif self.config.sky_temperature == "run_autocorrelations":
            missing = set(needed_power_antennas(self.pairs)) - set(
                autocorrelation_antennas(self.pairs)
            )
            if missing - set(self.internal_autocorrelations):
                raise ValueError(
                    "internal autocorrelations are missing for antennas "
                    f"{sorted(missing - set(self.internal_autocorrelations))}"
                )

    @property
    def _sefd(self) -> np.ndarray:
        return cast(np.ndarray, self.receiver.sefd_per_receptor_jy)

    def record(self) -> dict[str, object]:
        """Return the JSON-safe noise record, without the noiseless digest.

        A correlated model adds ``covariance``: the scheme, what is correlated,
        and how many pairs were solved internally.  The covariance itself is not
        stored; it follows from the noiseless visibilities, the receiver and
        the sample count (see the module docstring).
        """
        record: dict[str, object] = {
            "schema": NOISE_SCHEMA,
            "convention": NOISE_CONVENTION,
            "generator": self.config.generator,
            "seed": self.config.seed,
            "model": self.config.model,
            "receiver": self.receiver.to_snapshot(),
            "sky_temperature": self.config.sky_temperature,
            "autocorrelations": self.config.autocorrelations,
            "bandwidth_factor": self.config.bandwidth_factor,
            "internal_autocorrelation_antennas": sorted(
                set(self.internal_autocorrelations)
                | {p for p, q in self.internal_coherences if p == q}
            ),
        }
        if self.config.model != "independent":
            record["covariance"] = {
                "scheme": NOISE_COVARIANCE_SCHEME,
                "within_baseline": True,
                "between_baselines": self.config.model == "array_covariance",
                "internal_pair_count": len(self.internal_coherences),
            }
        return record

    def _sample_counts(self) -> np.ndarray:
        """Return ``N = dnu * tau`` per time and channel, ``(T, F)``."""
        factor = (
            1.0
            if self.config.bandwidth_factor is None
            else float(self.config.bandwidth_factor)
        )
        return (
            np.asarray(self.integration_time_seconds, dtype=np.float64)[:, None]
            * np.asarray(self.channel_widths_hz, dtype=np.float64)[None, :]
            * factor
        )

    def _receptor_powers(
        self, host_cube: npt.NDArray[np.complexfloating]
    ) -> dict[int, np.ndarray]:
        """Return ``P`` per antenna as ``(T, F, 2)`` float64 in the sum convention."""
        row_of = {
            number: index for index, number in enumerate(self.receiver.antenna_numbers)
        }
        published = {pair: index for index, pair in enumerate(self.pairs)}
        powers: dict[int, np.ndarray] = {}
        for number in needed_power_antennas(self.pairs):
            # (F, 2): each receptor's own receiver power, SEFD_a / 2.
            receiver = 0.5 * self._sefd[row_of[number]]
            power = np.broadcast_to(
                receiver[None, :, :],
                (host_cube.shape[0], host_cube.shape[2], 2),
            ).astype(np.float64)
            if self.config.sky_temperature == "run_autocorrelations":
                index = published.get((number, number))
                if index is not None:
                    auto = host_cube[:, index]
                    sky = np.stack(
                        (auto[:, :, 0, 0].real, auto[:, :, 1, 1].real), axis=-1
                    ).astype(np.float64)
                else:
                    sky = np.asarray(
                        self.internal_autocorrelations[number], dtype=np.float64
                    )
                power = power + sky
            if not np.all(np.isfinite(power)) or np.any(power <= 0.0):
                raise NoiseResolutionError(
                    "noise.sky_temperature",
                    "noise_nonpositive_power",
                    f"antenna {number} has a nonpositive or nonfinite receptor "
                    "power (sky autocorrelation plus receiver); the radiometer "
                    "equation needs a positive power",
                )
            powers[number] = power
        return powers

    def realise(self, host_cube: np.ndarray) -> NoiseRealisation:
        """Draw the noise for the noiseless host cube ``(T, B, F, 2, 2)``."""
        cube = np.asarray(host_cube)
        time_count, baseline_count, channel_count = cube.shape[:3]
        if cube.shape[3:] != (2, 2) or baseline_count != len(self.pairs):
            raise ValueError("host cube does not match the noise plan")
        if self.config.generator == OSKAR_NOISE_GENERATOR:
            return self._realise_oskar(time_count, channel_count)
        if self.config.model != "independent":
            return self._realise_correlated(cube)
        powers = self._receptor_powers(cube)
        samples = self._sample_counts()
        row_of = {
            number: index for index, number in enumerate(self.receiver.antenna_numbers)
        }
        sigma = np.zeros((time_count, baseline_count, channel_count, 4))
        noise = np.zeros(
            (time_count, baseline_count, channel_count, 4), dtype=np.complex128
        )
        auto_mode = self.config.autocorrelations
        time_index = np.arange(time_count, dtype=np.int64)[:, None]
        channel_index = np.arange(channel_count, dtype=np.int64)[None, :]
        products = np.arange(4, dtype=np.int64)
        rows_per_block = max(1, _CELLS_PER_BLOCK // max(1, channel_count * 4))
        for baseline, (p, q) in enumerate(self.pairs):
            power_p = powers[p]
            power_q = powers[q]
            # (T, F, 4): P_pa * P_qb in row-major product order aa, ab, ba, bb.
            variance = (power_p[:, :, :, None] * power_q[:, :, None, :]).reshape(
                time_count, channel_count, 4
            ) / samples[:, :, None]
            cell_sigma = np.sqrt(variance)
            if p == q and auto_mode == "receiver_bias_only":
                draws = np.zeros_like(cell_sigma, dtype=np.complex128)
                cell_sigma = np.zeros_like(cell_sigma)
            else:
                draws = np.empty((time_count, channel_count, 4), dtype=np.complex128)
                for start in range(0, time_count, rows_per_block):
                    stop = min(time_count, start + rows_per_block)
                    draws[start:stop] = complex_unit_normals(
                        self.config.seed,
                        time_index[start:stop, :, None],
                        channel_index[:, :, None],
                        p,
                        q,
                        products[None, None, :],
                    )
                draws = draws * cell_sigma
                if p == q:
                    # Parallel hands: real noise of the same variance.
                    for hand in (0, 3):
                        draws[:, :, hand] = math.sqrt(2.0) * draws[:, :, hand].real
                    draws[:, :, 2] = np.conj(draws[:, :, 1])
            if p == q:
                # Each parallel hand carries its own receptor's bias.
                bias = 0.5 * self._sefd[row_of[p]]
                draws[:, :, 0] += bias[None, :, 0]
                draws[:, :, 3] += bias[None, :, 1]
            noise[:, baseline] = draws
            sigma[:, baseline] = cell_sigma
        noise.setflags(write=False)
        sigma.setflags(write=False)
        return NoiseRealisation(
            noise=noise,
            sigma=sigma,
            record=self.record(),
            store_noiseless=self.config.store_noiseless,
        )

    # ------------------------------------------------------- OSKAR's generator

    def _realise_oskar(self, time_count: int, channel_count: int) -> NoiseRealisation:
        """Draw what OSKAR adds, halved into the ``sum`` convention.

        OSKAR's input is the rms of one real part in the ``avg`` convention,
        ``SEFD / sqrt(2 dnu tau)``.  Everything below is computed as OSKAR
        computes it and multiplied by one half at the end, which is exact.
        OSKAR's station number is the antenna's rank in increasing antenna
        number over the whole instrument, so a baseline's noise does not depend
        on the selection.  ``sigma`` is the sigma of what is drawn: an
        autocorrelation's cross hands have ``sqrt(2)`` times the radiometer
        equation's, because OSKAR gives each of their parts the full variance.
        """
        numbers = sorted(self.receiver.antenna_numbers)
        station = {number: index for index, number in enumerate(numbers)}
        row_of = {
            number: index for index, number in enumerate(self.receiver.antenna_numbers)
        }
        twice_samples = 2.0 * self._sample_counts()
        shape = (time_count, len(self.pairs), channel_count, 4)
        sigma = np.zeros(shape)
        noise = np.zeros(shape, dtype=np.complex128)
        slices = np.arange(time_count * channel_count, dtype=np.int64).reshape(
            time_count, channel_count
        )
        with_bias = self.config.autocorrelations == "oskar_noise_and_bias"
        root_two = math.sqrt(2.0)

        def rms(number: int) -> np.ndarray:
            return self._sefd[row_of[number], :, 0][None, :] / np.sqrt(twice_samples)

        for baseline, (p, q) in enumerate(self.pairs):
            draws = oskar_unit_normals(
                self.config.seed,
                oskar_draw_index(len(numbers), station[p], station[q]),
                slices,
            )
            parts = np.zeros((time_count, channel_count, 8))
            if p == q:
                deviation = rms(p) * root_two
                # Re XX, then XY, then YX, then Re YY; the imaginary parts of
                # the parallel hands stay zero.
                parts[..., (0, 2, 3, 4, 5, 6)] = deviation[..., None] * draws[..., :6]
                if with_bias:
                    mean = deviation * np.sqrt(twice_samples)
                    parts[..., 0] += mean
                    parts[..., 6] += mean
                spread = deviation[..., None] * np.array([1.0, root_two, root_two, 1.0])
            else:
                deviation = np.sqrt(rms(p) * rms(q))
                parts[...] = deviation[..., None] * draws
                spread = np.repeat(root_two * deviation[..., None], 4, axis=-1)
            noise[:, baseline].real = 0.5 * parts[..., 0::2]
            noise[:, baseline].imag = 0.5 * parts[..., 1::2]
            sigma[:, baseline] = 0.5 * spread
        noise.setflags(write=False)
        sigma.setflags(write=False)
        return NoiseRealisation(
            noise=noise,
            sigma=sigma,
            record=self.record(),
            store_noiseless=self.config.store_noiseless,
        )

    # ------------------------------------------------------- correlated models

    def _coherence(
        self, cube: np.ndarray, published: Mapping[tuple[int, int], int], p: int, q: int
    ) -> np.ndarray:
        """Return the total coherence ``R_pq`` as ``(T, F, 2, 2)``."""
        shape = (cube.shape[0], cube.shape[2], 2, 2)
        if self.config.sky_temperature == "excluded":
            sky = np.zeros(shape, dtype=np.complex128)
        elif (p, q) in self.internal_coherences:
            sky = np.asarray(self.internal_coherences[(p, q)], dtype=np.complex128)
        else:
            sky = np.asarray(cube[:, published[(p, q)]], dtype=np.complex128)
        if sky.shape != shape:
            raise ValueError(f"the coherence of pair {(p, q)} must have shape {shape}")
        if p != q:
            return sky
        row = self.receiver.antenna_numbers.index(p)
        total = 0.5 * (sky + _adjoint(sky)) + self.receiver.output_power(row)[None]
        power = np.einsum("...ii->...i", total).real
        if not np.all(np.isfinite(power)) or np.any(power <= 0.0):
            raise NoiseResolutionError(
                "noise.sky_temperature",
                "noise_nonpositive_power",
                f"antenna {p} has a nonpositive or nonfinite receptor power (sky "
                "autocorrelation plus receiver); the radiometer equation needs a "
                "positive power",
            )
        return total

    def _unit_draws(
        self,
        times: np.ndarray,
        channels: np.ndarray,
        p: npt.ArrayLike,
        q: npt.ArrayLike,
        *,
        lane: int = 0,
    ) -> np.ndarray:
        """Return unit draws with the four products on a new last axis."""
        return complex_unit_normals(
            self.config.seed,
            times[..., None],
            channels[..., None],
            np.asarray(p)[..., None],
            np.asarray(q)[..., None],
            np.arange(4, dtype=np.int64),
            lane=lane,
        )

    def _realise_correlated(self, cube: np.ndarray) -> NoiseRealisation:
        """Draw ``L W L^H / sqrt(N)`` for a correlated model."""
        time_count, baseline_count, channel_count = cube.shape[:3]
        published = {pair: index for index, pair in enumerate(self.pairs)}
        autos = {
            number: self._coherence(cube, published, number, number)
            for number in needed_power_antennas(self.pairs)
        }
        powers = {
            number: np.einsum("...ii->...i", auto).real
            for number, auto in autos.items()
        }
        samples = self._sample_counts()
        sigma = np.zeros((time_count, baseline_count, channel_count, 4))
        noise = np.zeros(
            (time_count, baseline_count, channel_count, 4), dtype=np.complex128
        )
        bias_only = self.config.autocorrelations == "receiver_bias_only"
        # Without the sky no two antennas are coherent, and the array's
        # factorisation is the one of each baseline alone.
        if (
            self.config.model == "array_covariance"
            and self.config.sky_temperature == "run_autocorrelations"
        ):
            self._draw_array(cube, published, samples, noise)
        else:
            self._draw_baselines(cube, published, autos, samples, noise)
        for baseline, (p, q) in enumerate(self.pairs):
            if p == q:
                cell = noise[:, baseline]
                if bias_only:
                    cell[...] = 0.0
                else:
                    cell[..., 0] = cell[..., 0].real
                    cell[..., 3] = cell[..., 3].real
                    cell[..., 2] = np.conj(cell[..., 1])
                row = self.receiver.antenna_numbers.index(p)
                cell += self.receiver.output_power(row).reshape(channel_count, 4)
                if bias_only:
                    continue
            sigma[:, baseline] = np.sqrt(
                (powers[p][:, :, :, None] * powers[q][:, :, None, :]).reshape(
                    time_count, channel_count, 4
                )
                / samples[:, :, None]
            )
        noise.setflags(write=False)
        sigma.setflags(write=False)
        return NoiseRealisation(
            noise=noise,
            sigma=sigma,
            record=self.record(),
            store_noiseless=self.config.store_noiseless,
        )

    def _draw_baselines(
        self,
        cube: np.ndarray,
        published: Mapping[tuple[int, int], int],
        autos: Mapping[int, np.ndarray],
        samples: np.ndarray,
        noise: np.ndarray,
    ) -> None:
        """Fill ``noise`` baseline by baseline, each with its own ``W``.

        ``R`` is the 4x4 coherence of the baseline's own receptors.  The
        ``pq`` block of ``L W L^H`` is ``L_pp (W_pp L_qp^H + W_pq L_qq^H)``;
        ``W_pq`` is the baseline's independent draw and ``W_pp`` comes from its
        auxiliary lane, not from antenna ``p``'s autocorrelation, so no two
        baselines share a draw.
        """
        time_count, channel_count = samples.shape
        rows_per_block = max(1, _CELLS_PER_BLOCK // (16 * channel_count))
        for baseline, (p, q) in enumerate(self.pairs):
            auto_p, auto_q = autos[p], autos[q]
            cross = auto_p if p == q else self._coherence(cube, published, p, q)
            for start in range(0, time_count, rows_per_block):
                rows = slice(start, min(time_count, start + rows_per_block))
                times, channels = np.meshgrid(
                    np.arange(time_count, dtype=np.int64)[rows],
                    np.arange(channel_count, dtype=np.int64),
                    indexing="ij",
                )
                draws = self._unit_draws(times, channels, p, q)
                if p == q:
                    factor = _cholesky_lower(auto_p[rows])
                    block = _product(
                        _product(factor, _hermitian_unit(draws)), _adjoint(factor)
                    )
                else:
                    joint = np.empty((*times.shape, 4, 4), dtype=np.complex128)
                    joint[..., :2, :2] = auto_p[rows]
                    joint[..., :2, 2:] = cross[rows]
                    joint[..., 2:, :2] = _adjoint(cross[rows])
                    joint[..., 2:, 2:] = auto_q[rows]
                    factor = _cholesky_lower(joint)
                    auxiliary = self._unit_draws(times, channels, p, q, lane=1)
                    inner = _product(
                        _hermitian_unit(auxiliary), _adjoint(factor[..., 2:, :2])
                    ) + _product(
                        draws.reshape(*times.shape, 2, 2),
                        _adjoint(factor[..., 2:, 2:]),
                    )
                    block = _product(factor[..., :2, :2], inner)
                noise[rows, baseline] = (
                    block.reshape(*times.shape, 4) / np.sqrt(samples[rows])[..., None]
                )

    def _draw_array(
        self,
        cube: np.ndarray,
        published: Mapping[tuple[int, int], int],
        samples: np.ndarray,
        noise: np.ndarray,
    ) -> None:
        """Fill ``noise`` from one ``W`` over every receptor of the array.

        The antennas are the whole instrument's in increasing number, so the
        draw of a baseline does not depend on the selection.  Memory and time
        per cell grow as the square and the cube of the antenna count.
        """
        time_count, channel_count = samples.shape
        numbers = sorted(self.receiver.antenna_numbers)
        position = {number: index for index, number in enumerate(numbers)}
        pairs = needed_coherence_pairs(self.config, self.pairs, numbers)
        first = np.array([position[p] for p, _ in pairs], dtype=np.int64)
        second = np.array([position[q] for _, q in pairs], dtype=np.int64)
        antenna_p = np.array([p for p, _ in pairs], dtype=np.int64)
        antenna_q = np.array([q for _, q in pairs], dtype=np.int64)
        crossed = first != second
        coherences = [self._coherence(cube, published, p, q) for p, q in pairs]
        size = 2 * len(numbers)
        cells = time_count * channel_count
        cells_per_block = max(1, _CELLS_PER_BLOCK // (size * size))

        def hermitian(blocks: np.ndarray) -> np.ndarray:
            """Place the ``(cell, pair, 2, 2)`` blocks and their mirror images."""
            matrix = np.zeros((blocks.shape[0], size, size), dtype=np.complex128)
            for a in range(2):
                for b in range(2):
                    matrix[:, 2 * first + a, 2 * second + b] = blocks[:, :, a, b]
                    matrix[:, 2 * second[crossed] + b, 2 * first[crossed] + a] = (
                        np.conj(blocks[:, crossed, a, b])
                    )
            return matrix

        for start in range(0, cells, cells_per_block):
            times, channels = np.divmod(
                np.arange(start, min(cells, start + cells_per_block), dtype=np.int64),
                channel_count,
            )
            factor = _cholesky_lower(
                hermitian(np.stack([c[times, channels] for c in coherences], axis=1))
            )
            draws = self._unit_draws(
                times[:, None], channels[:, None], antenna_p[None], antenna_q[None]
            )
            unit = draws.reshape(*draws.shape[:2], 2, 2).copy()
            unit[:, ~crossed] = _hermitian_unit(draws[:, ~crossed])
            full = _product(_product(factor, hermitian(unit)), _adjoint(factor))
            full /= np.sqrt(samples[times, channels])[:, None, None]
            for baseline, (p, q) in enumerate(self.pairs):
                row, column = 2 * position[p], 2 * position[q]
                noise[times, baseline, channels] = full[
                    :, row : row + 2, column : column + 2
                ].reshape(-1, 4)


def build_noise_plan(
    config: NoiseConfig,
    *,
    receiver: ResolvedReceiver,
    pairs: Sequence[tuple[int, int]],
    channel_widths_hz: np.ndarray,
    integration_time_seconds: np.ndarray,
    internal_autocorrelations: Mapping[int, np.ndarray] | None = None,
    internal_coherences: Mapping[tuple[int, int], np.ndarray] | None = None,
    frequencies_hz: np.ndarray | None = None,
) -> ThermalNoisePlan:
    """Freeze one plan for this run: the one way ``Simulator.run`` builds it.

    ``receiver`` is the receiver :func:`resolve_receiver` resolved in setup,
    completed by :meth:`ResolvedReceiver.with_beam_area` when its area comes
    from the beam.  ``frequencies_hz`` is required by the OSKAR generator.  The
    plan's own construction checks the generator, the
    receiver and the internal autocorrelations.
    """
    return ThermalNoisePlan(
        config=config,
        receiver=receiver,
        pairs=tuple((int(p), int(q)) for p, q in pairs),
        integration_time_seconds=np.array(
            integration_time_seconds, dtype=np.float64, copy=True
        ),
        channel_widths_hz=np.array(channel_widths_hz, dtype=np.float64, copy=True),
        internal_autocorrelations=dict(internal_autocorrelations or {}),
        internal_coherences=dict(internal_coherences or {}),
        frequencies_hz=(
            None
            if frequencies_hz is None
            else np.array(frequencies_hz, dtype=np.float64, copy=True)
        ),
    )


__all__ = [
    "BEAM_AREA_METHOD",
    "BEAM_AREA_RTOL",
    "BOLTZMANN_J_PER_K",
    "NOISE_CONVENTION",
    "NOISE_COVARIANCE_SCHEME",
    "NOISE_GENERATOR",
    "NOISE_SCHEMA",
    "OSKAR_NOISE_GENERATOR",
    "NoiseRealisation",
    "NoiseResolutionError",
    "NoiseUnsupportedError",
    "ResolvedReceiver",
    "ResolvedReceiverQuantity",
    "ThermalNoisePlan",
    "autocorrelation_antennas",
    "aperture_physics_choice",
    "beam_effective_area_m2",
    "beam_receptor_solid_angle",
    "build_noise_plan",
    "check_oskar_representable",
    "complex_unit_normals",
    "needed_coherence_pairs",
    "needed_power_antennas",
    "noise_key",
    "oskar_draw_index",
    "oskar_unit_normals",
    "philox4x32_10",
    "read_receiver_table_file",
    "resolve_receiver",
    "resolve_receiver_quantity",
]
