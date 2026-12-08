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
selection holds.
"""

from __future__ import annotations

import csv
import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal, cast

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from radiosim.io.noise_config import (
        FrequencyTableConfig,
        NoiseConfig,
        ReceiverConfig,
        ReceiverQuantityConfig,
    )

#: The schema of the noise record a result carries.
NOISE_SCHEMA: Final = "radiosim.noise.v1"
#: The formula convention: per-correlation powers in the ``sum`` convention.
NOISE_CONVENTION: Final = "radiosim.noise.sum-convention.v1"
#: The generator implemented here.
NOISE_GENERATOR: Final = "radiosim.philox4x32-10.box-muller.v1"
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
) -> np.ndarray:
    """Return circular complex normals with ``E|z|^2 = 1`` for each cell.

    The inputs broadcast together; each output element depends only on its
    own ``(seed, time index, channel index, p, q, product)``.  The first
    uniform is shifted by half an ulp so the logarithm never sees zero.
    """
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
        (t, f, p, q * 4 + k),
        noise_key(seed),
    )
    radius_uniform = _uniform53(w0, w1) + 0.5 / 9007199254740992.0
    angle_uniform = _uniform53(w2, w3)
    radius = np.sqrt(-2.0 * np.log(radius_uniform))
    angle = 2.0 * math.pi * angle_uniform
    scale = radius / math.sqrt(2.0)
    return (scale * np.cos(angle)) + 1j * (scale * np.sin(angle))


# ------------------------------------------------------------ receiver tables


@dataclass(frozen=True, slots=True)
class _ValueTable:
    """One antenna's value: a constant, or a frequency table."""

    constant: float | None
    frequencies_hz: tuple[float, ...] = ()
    values: tuple[float, ...] = ()


def _value_from_config(value: float | FrequencyTableConfig) -> _ValueTable:
    if isinstance(value, float):
        return _ValueTable(constant=float(value))
    return _ValueTable(
        constant=None,
        frequencies_hz=tuple(float(item) for item in value.frequencies_hz),
        values=tuple(float(item) for item in value.values),
    )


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


def read_receiver_table_file(
    file: Path, *, path: str
) -> tuple[_ValueTable | None, dict[int, _ValueTable]]:
    """Read a receiver CSV table into a default and per-antenna values.

    The header must be exactly ``antenna_number,frequency_hz,value``.  ``*`` in
    the antenna column is the default for every antenna not listed; ``*`` in
    the frequency column is a value for every channel.  One antenna (or the
    default) uses either one ``*`` row or one or more frequency rows, never
    both, and a frequency appears at most once per antenna.  Lines starting
    with ``#`` and blank lines are skipped.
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
    if not rows or [cell.strip() for cell in rows[0][1]] != [
        "antenna_number",
        "frequency_hz",
        "value",
    ]:
        raise NoiseResolutionError(
            path,
            "noise_table_header",
            "the first row must be exactly antenna_number,frequency_hz,value",
        )
    grouped: dict[int | None, dict[float | None, float]] = {}
    for line_number, cells in rows[1:]:
        if len(cells) != 3:
            raise NoiseResolutionError(
                path, "noise_table_row", f"line {line_number}: expected 3 columns"
            )
        antenna_text, frequency_text, value_text = (cell.strip() for cell in cells)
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
        entry = grouped.setdefault(antenna, {})
        if frequency in entry:
            raise NoiseResolutionError(
                path,
                "noise_table_duplicate",
                f"line {line_number}: a repeated row for one antenna and frequency",
            )
        if (frequency is None and entry) or (frequency is not None and None in entry):
            raise NoiseResolutionError(
                path,
                "noise_table_mixed",
                f"line {line_number}: one antenna mixes a * frequency row with "
                "frequency rows",
            )
        entry[frequency] = value
    tables: dict[int | None, _ValueTable] = {}
    for antenna, entry in grouped.items():
        if None in entry:
            tables[antenna] = _ValueTable(constant=entry[None])
            continue
        ordered = sorted(cast(dict[float, float], entry).items())
        tables[antenna] = _ValueTable(
            constant=None,
            frequencies_hz=tuple(item[0] for item in ordered),
            values=tuple(item[1] for item in ordered),
        )
    default = tables.pop(None, None)
    return default, cast(dict[int, _ValueTable], tables)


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


def resolve_receiver_quantity(
    quantity: ReceiverQuantityConfig,
    *,
    path: str,
    antenna_numbers: Sequence[int],
    frequencies_hz: np.ndarray,
) -> np.ndarray:
    """Return one receiver quantity as an ``(antenna, channel)`` array.

    Rows follow ``antenna_numbers``.  Every antenna needs a value (its own or
    the default), and a per-antenna entry for an antenna the instrument does
    not have is refused.
    """
    frequencies = np.asarray(frequencies_hz, dtype=np.float64)
    if isinstance(quantity, float):
        return np.full((len(antenna_numbers), frequencies.size), float(quantity))
    if quantity.file is not None:
        default, per_antenna = read_receiver_table_file(
            Path(quantity.file), path=f"{path}.file"
        )
    else:
        default = (
            None if quantity.default is None else _value_from_config(quantity.default)
        )
        per_antenna = {
            int(number): _value_from_config(value)
            for number, value in quantity.antennas.items()
        }
    unknown = sorted(set(per_antenna) - set(antenna_numbers))
    if unknown:
        raise NoiseResolutionError(
            path,
            "noise_table_unknown_antenna",
            f"antenna numbers {unknown} are not in the instrument",
        )
    rows = []
    for number in antenna_numbers:
        table = per_antenna.get(number, default)
        if table is None:
            raise NoiseResolutionError(
                path,
                "noise_table_antenna_missing",
                f"antenna {number} has no value and the table has no default",
            )
        rows.append(
            _table_on_channels(table, frequencies, quantity.interpolation, path=path)
        )
    return np.asarray(rows, dtype=np.float64).reshape(
        len(antenna_numbers), frequencies.size
    )


@dataclass(frozen=True, slots=True)
class ResolvedReceiver:
    """The receiver of every antenna on every channel, frozen for one run."""

    quantity: Literal["sefd_per_receptor_jy", "t_rx_k"]
    antenna_numbers: tuple[int, ...]
    sefd_per_receptor_jy: np.ndarray
    t_rx_k: np.ndarray | None
    effective_area_m2: np.ndarray | None

    def to_snapshot(self) -> dict[str, object]:
        snapshot: dict[str, object] = {
            "quantity": self.quantity,
            "antenna_numbers": list(self.antenna_numbers),
            "sefd_per_receptor_jy": self.sefd_per_receptor_jy.tolist(),
        }
        if self.t_rx_k is not None and self.effective_area_m2 is not None:
            snapshot["t_rx_k"] = self.t_rx_k.tolist()
            snapshot["effective_area_m2"] = self.effective_area_m2.tolist()
        return snapshot


def resolve_receiver(
    receiver: ReceiverConfig,
    *,
    antenna_numbers: Sequence[int],
    frequencies_hz: np.ndarray,
) -> ResolvedReceiver:
    """Resolve the receiver to a per-receptor SEFD in Jy per antenna and channel."""
    numbers = tuple(int(number) for number in antenna_numbers)
    out_of_range = [n for n in numbers if not 0 <= n <= MAX_ANTENNA_NUMBER]
    if out_of_range:
        raise NoiseUnsupportedError(
            "noise",
            "noise_antenna_number_range",
            f"antenna numbers {out_of_range} lie outside [0, 2**30); the noise "
            "generator keys each draw by antenna number in 30 bits",
        )

    def resolve(name: str) -> np.ndarray:
        quantity = getattr(receiver, name)
        return resolve_receiver_quantity(
            quantity,
            path=f"noise.receiver.{name}",
            antenna_numbers=numbers,
            frequencies_hz=frequencies_hz,
        )

    if receiver.sefd_per_receptor_jy is not None:
        sefd = resolve("sefd_per_receptor_jy")
        t_rx = None
        area = None
        quantity: Literal["sefd_per_receptor_jy", "t_rx_k"] = "sefd_per_receptor_jy"
    else:
        t_rx = resolve("t_rx_k")
        area = resolve("effective_area_m2")
        sefd = 2.0 * BOLTZMANN_J_PER_K * t_rx / area / JANSKY
        quantity = "t_rx_k"
    for array in (sefd, t_rx, area):
        if array is not None:
            array.setflags(write=False)
    return ResolvedReceiver(
        quantity=quantity,
        antenna_numbers=numbers,
        sefd_per_receptor_jy=sefd,
        t_rx_k=t_rx,
        effective_area_m2=area,
    )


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


@dataclass(frozen=True, slots=True)
class ThermalNoisePlan:
    """Everything the stage needs except the noiseless cube itself.

    ``internal_autocorrelations`` maps an antenna number to its noiseless
    parallel-hand auto powers ``(T, F, 2)`` from an internal solve, for each
    antenna the published selection uses but whose autocorrelation it does not
    publish.  It is empty when the sky is excluded or the selection already
    publishes every needed autocorrelation.
    """

    config: NoiseConfig
    receiver: ResolvedReceiver
    pairs: tuple[tuple[int, int], ...]
    integration_time_seconds: np.ndarray
    channel_widths_hz: np.ndarray
    internal_autocorrelations: Mapping[int, np.ndarray]

    def record(self) -> dict[str, object]:
        """Return the JSON-safe noise record, without the noiseless digest."""
        return {
            "schema": NOISE_SCHEMA,
            "convention": NOISE_CONVENTION,
            "generator": self.config.generator,
            "seed": self.config.seed,
            "model": self.config.model,
            "receiver": self.receiver.to_snapshot(),
            "sky_temperature": self.config.sky_temperature,
            "autocorrelations": self.config.autocorrelations,
            "bandwidth_factor": self.config.bandwidth_factor,
            "internal_autocorrelation_antennas": sorted(self.internal_autocorrelations),
        }

    def _receptor_powers(self, host_cube: np.ndarray) -> dict[int, np.ndarray]:
        """Return ``P`` per antenna as ``(T, F, 2)`` float64 in the sum convention."""
        row_of = {
            number: index for index, number in enumerate(self.receiver.antenna_numbers)
        }
        published = {pair: index for index, pair in enumerate(self.pairs)}
        powers: dict[int, np.ndarray] = {}
        for number in needed_power_antennas(self.pairs):
            receiver = 0.5 * self.receiver.sefd_per_receptor_jy[row_of[number]]
            power = np.broadcast_to(
                receiver[None, :, None],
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
        powers = self._receptor_powers(cube)
        factor = (
            1.0
            if self.config.bandwidth_factor is None
            else float(self.config.bandwidth_factor)
        )
        samples = (
            np.asarray(self.integration_time_seconds, dtype=np.float64)[:, None]
            * np.asarray(self.channel_widths_hz, dtype=np.float64)[None, :]
            * factor
        )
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
                bias = 0.5 * self.receiver.sefd_per_receptor_jy[row_of[p]]
                draws[:, :, 0] += bias[None, :]
                draws[:, :, 3] += bias[None, :]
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


def build_noise_plan(
    config: NoiseConfig,
    *,
    antenna_numbers: Sequence[int],
    pairs: Sequence[tuple[int, int]],
    frequencies_hz: np.ndarray,
    channel_widths_hz: np.ndarray,
    integration_time_seconds: np.ndarray,
    internal_autocorrelations: Mapping[int, np.ndarray] | None = None,
) -> ThermalNoisePlan:
    """Resolve the receiver and freeze one plan for this run."""
    if config.generator != NOISE_GENERATOR:
        raise NoiseUnsupportedError(
            "noise.generator",
            "noise_generator_unknown",
            f"generator {config.generator!r} is not implemented",
        )
    receiver = resolve_receiver(
        config.receiver,
        antenna_numbers=antenna_numbers,
        frequencies_hz=np.asarray(frequencies_hz, dtype=np.float64),
    )
    internal = dict(internal_autocorrelations or {})
    if config.sky_temperature == "run_autocorrelations":
        missing = set(needed_power_antennas(pairs)) - set(
            autocorrelation_antennas(pairs)
        )
        if missing - set(internal):
            raise ValueError(
                "internal autocorrelations are missing for antennas "
                f"{sorted(missing - set(internal))}"
            )
    return ThermalNoisePlan(
        config=config,
        receiver=receiver,
        pairs=tuple((int(p), int(q)) for p, q in pairs),
        integration_time_seconds=np.array(
            integration_time_seconds, dtype=np.float64, copy=True
        ),
        channel_widths_hz=np.array(channel_widths_hz, dtype=np.float64, copy=True),
        internal_autocorrelations=internal,
    )


__all__ = [
    "BOLTZMANN_J_PER_K",
    "NOISE_CONVENTION",
    "NOISE_GENERATOR",
    "NOISE_SCHEMA",
    "NoiseRealisation",
    "NoiseResolutionError",
    "NoiseUnsupportedError",
    "ResolvedReceiver",
    "ThermalNoisePlan",
    "autocorrelation_antennas",
    "build_noise_plan",
    "complex_unit_normals",
    "needed_power_antennas",
    "noise_key",
    "philox4x32_10",
    "read_receiver_table_file",
    "resolve_receiver",
    "resolve_receiver_quantity",
]
