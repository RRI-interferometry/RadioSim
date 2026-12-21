"""Canonical m-mode value types and the digest vocabulary.

One digest vocabulary serves the whole m-mode solver, together with the exact
literals, key orders and derivations every record and every runtime object must
reproduce.  This module owns those primitives so that the runtime
and the strict validators all read them from one place
instead of each spelling a rule that only looks the same.

The primitives are deliberately narrow:

``canonical_rational`` / ``parse_rational``
    The normalized ``p/q`` serialization: positive denominator,
    ``gcd(abs(p), q) == 1``, zero only as ``0/1``, shortest base-10 ASCII with no
    leading ``+``, whitespace or redundant zero.
``f64be``
    The ``F64(x)``, the lowercase 16-hex-character encoding of
    ``struct.pack(">d", x)``.  Scientific binary64 values inside identity
    manifests are ``F64`` strings, never JSON decimals.
``canonical_json``
    The ``J(x)``: UTF-8, lexicographically sorted object keys,
    separators ``(',', ':')``, ``ensure_ascii=true``, no whitespace and no
    trailing newline, with RFC 8785 / ECMAScript shortest-round-trip numbers.
``domain_digest`` / ``array_digest``
    The ``D(d, p) = SHA256(d || NUL || U64(len(p)) || p)`` and the
    numeric-array primitive ``A(d, role, axes, units, array)`` that authenticates
    role, rank, shape, axis names, units, endianness and dtype before hashing.

Nothing here evaluates physics.  The frozen containers below (``MModeDimensions``,
``ScalarPackedTable``, ``ScalarHarmonicCoefficients``, ``ScalarPackedCube``) carry
resolved values whose invariants are stated in their docstrings, so a consumer can
never pair a packed value buffer with a table that does not describe it.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from types import MappingProxyType
from typing import Any, Final, cast

import numpy as np

__all__ = [
    "CONVENTION_IDENTITY",
    "FIELD_ORDER",
    "MMODE_CONVENTION",
    "MMODE_EXECUTION_POLICY",
    "MMODE_FRAME_MODEL",
    "MMODE_HARMONIC_CONVENTION",
    "MMODE_QUADRATURE_POLICY",
    "MMODE_STOKES_BRIDGE",
    "MMODE_TANGENT_FRAME_M1",
    "MMODE_EXPANSION_TANGENT_FRAME",
    "MMODE_TIME_GRID_CONVENTION",
    "MMODE_TRUNCATION_POLICY",
    "SCALAR_BLOCK_TABLE_DOMAIN",
    "SPIN_ORDER",
    "STOKES_COMPONENT_ORDER",
    "TAU",
    "MModeDimensions",
    "PolarizedHarmonicCoefficients",
    "PolarizedPackedCube",
    "PolarizedPackedTable",
    "ScalarHarmonicCoefficients",
    "ScalarPackedCube",
    "ScalarPackedTable",
    "array_digest",
    "canonical_json",
    "canonical_rational",
    "derive_mmode_dimensions",
    "domain_digest",
    "f64be",
    "next_power_of_two",
    "parse_rational",
    "round_to_nearest_turn_radians",
]

# ---------------------------------------------------------------------------
# Exact literals
# ---------------------------------------------------------------------------

#: The exact binary64 turn-to-radian constant, spelled as the hex
#: literal precisely so no decimal transcription perturbs it.
TAU: Final[float] = float.fromhex("0x1.921fb54442d18p+2")

MMODE_CONVENTION: Final = "radiosim.mmode-forward.v1"
MMODE_FRAME_MODEL: Final = "radiosim.frozen-cirs-rigid-era.v2"
MMODE_HARMONIC_CONVENTION: Final = "radiosim.shaw-polarized-harmonics.v2"
MMODE_TIME_GRID_CONVENTION: Final = "radiosim.mmode-era-turn-grid.v1"
MMODE_RADIAN_GRID_CONVENTION: Final = "radiosim.mmode-era-grid.v2"
MMODE_TANGENT_FRAME_V1: Final = "radiosim.sky-tangent-polarization.v1"
MMODE_TANGENT_FRAME_M1: Final = "not_applicable_scalar_m1"
#: The tangent basis the public coefficient functions of
#: :mod:`radiosim.core.mmode.sky` expand ``Q`` and ``U`` in: the North/East
#: pair of the expansion frame itself, the frozen ``CIRS(t0)`` of a production
#: solve.  It is the canonical six-key block with that frame named, and a
#: payload stated in any other basis (``icrs``, ``galactic``) is refused there
#: rather than expanded as if it were in this one.
MMODE_EXPANSION_TANGENT_FRAME: Final[Mapping[str, str]] = MappingProxyType(
    {
        "schema_version": MMODE_TANGENT_FRAME_V1,
        "coordinate_frame": "frozen_cirs_t0",
        "axes": "north_east",
        "position_angle": "north_through_east",
        "linear_complex": "q_plus_i_u",
        "stokes_v": "iau_incoming_r_minus_l",
    }
)
MMODE_STOKES_BRIDGE: Final = "radiosim.stokes-ne-theta-phi.v1"
MMODE_QUADRATURE_POLICY: Final = "iso-gauss-ring-and-horizon-hemisphere-plus-qcheck.v2"
MMODE_TRUNCATION_POLICY: Final = "complete-frozen-direct-plus-local-shells.v2"
MMODE_EXECUTION_POLICY: Final = "host_harmonics_backend_native_dense_v1"

SCALAR_BLOCK_TABLE_DOMAIN: Final = "radiosim.mmode-packed-block-table.v1"

#: The science field order and the spin of the harmonics each field is
#: expanded in.  The fields keep Shaw's names: ``"+2"`` is ``Q_H + i U_H`` and
#: ``"-2"`` its conjugate.  Under this package's harmonics (``spin_ylm``) and
#: the North/East-to-theta/phi bridge, a smooth polarization field
#: ``Q_H + i U_H`` has spin weight ``-2``: it is band-limited in the spin
#: ``-2`` harmonics and converges only as ``1/l`` in the spin ``+2`` ones, and
#: so does the transfer's ``K^Q - i K^U`` with the opposite pairing.  Each
#: field is therefore paired with the harmonics of its own spin
#: (``radiosim.shaw-polarized-harmonics.v2``).  The spin labels are this
#: package's: ``spin_ylm(s)`` equals the Goldberg et al. (1967) harmonic of
#: spin ``-s`` (to 7.3e-16 for ``l = 2..6``), so the package's spin ``-2`` is
#: spin ``+2`` in Goldberg's and the usual CMB labelling, where ``Q + i U`` has
#: spin ``+2``.  The physics is the same; only the label's sign differs.
FIELD_ORDER: Final[tuple[str, ...]] = ("I", "+2", "-2", "V")
SPIN_ORDER: Final[tuple[int, ...]] = (0, -2, 2, 0)

#: The four Stokes brightness components, in the RadioSim IAU order the
#: resolved payload and the bridge both use.  It is *not* the
#: science field order: the kernel is built per Stokes component and the two
#: spin fields are the ``K^Q -+ i K^U`` combinations of two of these.
STOKES_COMPONENT_ORDER: Final[tuple[str, ...]] = ("I", "Q", "U", "V")

#: The ``convention_identity`` object, verbatim.  No listed
#: convention is implementation-selected, so the mapping is a literal.
CONVENTION_IDENTITY: Final[Mapping[str, Any]] = MappingProxyType(
    {
        "schema_version": "radiosim.mmode-conventions.v1",
        "execution": MMODE_CONVENTION,
        "era_turn_grid": MMODE_TIME_GRID_CONVENTION,
        "era_radian_grid": MMODE_RADIAN_GRID_CONVENTION,
        "frozen_frame": MMODE_FRAME_MODEL,
        "harmonics": MMODE_HARMONIC_CONVENTION,
        "tangent_frame": MMODE_TANGENT_FRAME_V1,
        "stokes_bridge": MMODE_STOKES_BRIDGE,
        "transfer_catalog": "radiosim.mmode-transfer-grid-catalog.v1",
        "quadrature_policy": MMODE_QUADRATURE_POLICY,
        "truncation_policy": MMODE_TRUNCATION_POLICY,
        "execution_policy": MMODE_EXECUTION_POLICY,
        "field_order": ["I", "+2", "-2", "V"],
        "spin_order": [0, 2, -2, 0],
        "dft_forward": "bar_v_m=(1/N)*sum_k(bar_V_k*exp(-i*2*pi*m*u_k))",
        "dft_inverse": "bar_V_k=sum_m(bar_v_m*exp(+i*2*pi*m*u_k))",
        "exposure_window": "exact-turn-top-hat-sinc.v1",
        "horizon_predicate": "sin_altitude_strictly_greater_than_zero",
    }
)


# ---------------------------------------------------------------------------
# Exact rational serialization
# ---------------------------------------------------------------------------


def canonical_rational(value: Fraction | int) -> str:
    """Return the normalized ``p/q`` spelling of an exact rational.

    Parameters
    ----------
    value : Fraction or int
        The exact value.  ``Fraction`` already normalizes to a positive
        denominator with ``gcd(abs(p), q) == 1``, which is exactly the required
        form; zero is therefore represented only as ``0/1``.

    Returns
    -------
    str
        Shortest base-10 ASCII numerator, ``/``, shortest base-10 ASCII
        denominator.  No leading ``+``, whitespace, or redundant leading zero.
    """
    exact = Fraction(value)
    return f"{exact.numerator}/{exact.denominator}"


def parse_rational(text: str) -> Fraction:
    """Parse a canonical ``p/q`` string back to its exact value.

    Raises
    ------
    ValueError
        If ``text`` is not the canonical spelling of its own value.  A consumer
        that accepted ``2/4`` or ``+1/2`` would let two spellings of one number
        produce two digests, which is forbidden.
    """
    if not isinstance(text, str) or "/" not in text:
        raise ValueError(f"not a canonical rational: {text!r}")
    numerator_text, _, denominator_text = text.partition("/")
    try:
        value = Fraction(int(numerator_text), int(denominator_text))
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError(f"not a canonical rational: {text!r}") from exc
    if canonical_rational(value) != text:
        raise ValueError(f"not a canonical rational: {text!r}")
    return value


def round_to_nearest_turn_radians(exact_turn: Fraction) -> float:
    """Return ``RN(exact(tau) * u)`` with one final round-to-nearest.

    The derived radian view must be a single correctly
    rounded conversion of ``exact(tau) * <exact rational>`` with **no**
    intermediate binary64 arithmetic.  ``Fraction`` multiplication is exact and
    ``float(Fraction)`` is the unique round-to-nearest-ties-to-even binary64,
    so this expression is the definition rather than an approximation of it.
    """
    return float(Fraction(*TAU.as_integer_ratio()) * Fraction(exact_turn))


# ---------------------------------------------------------------------------
# Canonical JSON and digest vocabulary
# ---------------------------------------------------------------------------


def _ecmascript_number(value: float) -> str:
    """Render a finite binary64 with ECMAScript ``Number::toString`` spelling.

    RFC 8785 / ECMAScript shortest-round-trip numbers are required, so
    ``1.0`` and ``1e0`` are not canonical bytes for the integer one.  Python's
    ``repr`` already produces the shortest round-tripping decimal; only the
    integral-value and exponent spellings differ, and both are corrected here.
    """
    if not math.isfinite(value):
        raise ValueError("canonical JSON forbids NaN and Infinity")
    if value == 0.0:
        return "0"
    text = repr(float(value))
    negative = text.startswith("-")
    if negative:
        text = text[1:]
    mantissa, _, exponent_text = text.partition("e")
    if exponent_text:
        exponent = int(exponent_text)
    else:
        exponent = 0
    integer_part, _, fraction_part = mantissa.partition(".")
    digits = (integer_part + fraction_part).lstrip("0")
    # ``point`` is the decimal exponent of the first retained significant digit.
    point = len(integer_part) - (len(integer_part + fraction_part) - len(digits))
    point += exponent
    digits = digits.rstrip("0") or "0"
    count = len(digits)
    if count <= point <= 21:
        rendered = digits + "0" * (point - count)
    elif 0 < point <= 21:
        rendered = digits[:point] + "." + digits[point:]
    elif -6 < point <= 0:
        rendered = "0." + "0" * (-point) + digits
    else:
        exponent_value = point - 1
        sign = "+" if exponent_value >= 0 else "-"
        head = digits[0] if count == 1 else digits[0] + "." + digits[1:]
        rendered = f"{head}e{sign}{abs(exponent_value)}"
    return "-" + rendered if negative else rendered


def _render(value: Any) -> str:
    """Render one JSON value with the exact serialization.

    ``json.dumps`` is deliberately not used for the numbers: its encoder is
    hard-wired to ``float.__repr__``, which spells the integer one as ``1.0``
    and the exponent of ``1e-7`` as ``1e-07``.  Neither is accepted, so
    the number path is rendered here and only strings are delegated to the
    standard escaper.  Object keys are sorted by code point, which is exactly
    what ``sort_keys`` would have done.
    """
    if value is None:
        return "null"
    if value is True:
        return "true"
    if value is False:
        return "false"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return _ecmascript_number(float(value))
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=True)
    if isinstance(value, Mapping):
        mapping = cast("Mapping[object, object]", value)
        entries = sorted((str(key), item) for key, item in mapping.items())
        return (
            "{"
            + ",".join(
                json.dumps(key, ensure_ascii=True) + ":" + _render(item)
                for key, item in entries
            )
            + "}"
        )
    if isinstance(value, np.ndarray):
        return "[" + ",".join(_render(item) for item in value.tolist()) + "]"
    if isinstance(value, Sequence):
        sequence = cast("Sequence[object]", value)
        return "[" + ",".join(_render(item) for item in sequence) + "]"
    raise TypeError(f"canonical JSON cannot encode {type(value).__name__}")


def canonical_json(value: Any) -> bytes:
    """Return the ``J(x)`` bytes for a JSON-primitive tree."""
    return _render(value).encode("utf-8")


def domain_digest(domain: str, payload: bytes) -> str:
    """Return the ``D(d, p) = SHA256(d || NUL || U64(len(p)) || p)``."""
    if not domain or not domain.isascii() or "\x00" in domain:
        raise ValueError("digest domain must be a non-empty NUL-free ASCII string")
    digest = hashlib.sha256()
    digest.update(domain.encode("ascii"))
    digest.update(b"\x00")
    digest.update(struct.pack(">Q", len(payload)))
    digest.update(payload)
    return digest.hexdigest()


def streamed_domain_digest(domain: str, chunks: Callable[[], Iterator[bytes]]) -> str:
    """Return ``D(domain, payload)`` for a payload that is never materialized.

    The ``D`` prefixes the payload with its own length, so a single
    streaming pass cannot produce it.  ``chunks`` is therefore a factory that
    yields the payload's bytes on demand and is called twice: once to measure
    the length and once to feed the hash.  Nothing but the running length and
    the hash state is retained, which is what is required of
    the ledgers whose expanded arrays are far larger than the artifact.
    """
    if not domain or not domain.isascii() or "\x00" in domain:
        raise ValueError("digest domain must be a non-empty NUL-free ASCII string")
    length = 0
    for chunk in chunks():
        length += len(chunk)
    digest = hashlib.sha256()
    digest.update(domain.encode("ascii"))
    digest.update(b"\x00")
    digest.update(struct.pack(">Q", length))
    written = 0
    for chunk in chunks():
        digest.update(chunk)
        written += len(chunk)
    if written != length:
        raise ValueError("a streamed digest payload was not reproducible")
    return digest.hexdigest()


def object_digest(domain: str, value: Any) -> str:
    """Return ``D(domain, J(value))`` for a canonical JSON object."""
    return domain_digest(domain, canonical_json(value))


_DTYPE_NAMES: Final[Mapping[str, tuple[str, int]]] = MappingProxyType(
    {
        "float32-be": (">f4", 4),
        "float64-be": (">f8", 8),
        "complex64-be": (">c8", 8),
        "complex128-be": (">c16", 16),
        "int64-be": (">i8", 8),
        "uint64-be": (">u8", 8),
        "bool-u8": ("|u1", 1),
    }
)


def array_digest(
    domain: str,
    role: str,
    axes: Sequence[str],
    units: str,
    array: np.ndarray,
    *,
    dtype: str,
) -> str:
    """Return the ``A(d, role, axes, units, array)`` identity.

    Role, rank, shape, axis names, units, endianness and dtype are all
    authenticated before hashing, so two buffers with the same bytes but a
    different declared meaning can never share an identity.
    """
    if dtype not in _DTYPE_NAMES:
        raise ValueError(f"unsupported identity dtype {dtype!r}")
    numpy_dtype, itemsize = _DTYPE_NAMES[dtype]
    for text, label in ((domain, "domain"), (role, "role"), (units, "units")):
        if not text or not text.isascii() or "\x00" in text:
            raise ValueError(f"{label} must be a non-empty NUL-free ASCII string")
    axis_order = [str(axis) for axis in axes]
    if len(set(axis_order)) != len(axis_order):
        raise ValueError("axis names must be unique")
    for axis in axis_order:
        if not axis or not axis.isascii() or "\x00" in axis:
            raise ValueError("axis names must be non-empty NUL-free ASCII strings")
    values = np.asarray(array)
    if len(axis_order) != values.ndim:
        raise ValueError("axis_order length must equal the array rank")
    if not np.all(np.isfinite(values)):
        raise ValueError("identity arrays must be finite")
    shape = [int(extent) for extent in values.shape]
    if any(extent < 0 for extent in shape):
        raise ValueError("array shape entries must be non-negative")
    if dtype == "bool-u8":
        data = np.ascontiguousarray(values.astype(np.uint8)).tobytes(order="C")
    else:
        data = np.ascontiguousarray(values.astype(numpy_dtype)).tobytes(order="C")
    if math.prod(shape) * itemsize != len(data):
        raise ValueError("array payload length does not match its declared shape")
    header = canonical_json(
        {
            "axis_order": axis_order,
            "dtype": dtype,
            "role": role,
            "shape": shape,
            "units": units,
        }
    )
    payload = (
        struct.pack(">Q", len(header)) + header + struct.pack(">Q", len(data)) + data
    )
    return domain_digest(domain, payload)


def f64be(value: float) -> str:
    """Return the ``F64(x)``: 16 lowercase hex characters."""
    return struct.pack(">d", float(value)).hex()


def decode_f64be(text: str) -> float:
    """Return the binary64 a ``F64`` string encodes."""
    if not isinstance(text, str) or len(text) != 16:
        raise ValueError(f"not an F64 string: {text!r}")
    if text != text.lower():
        raise ValueError(f"F64 strings are lowercase: {text!r}")
    return float(struct.unpack(">d", bytes.fromhex(text))[0])


# ---------------------------------------------------------------------------
# Truncation dimensions
# ---------------------------------------------------------------------------


def next_power_of_two(value: int) -> int:
    """Return the least power of two not smaller than a positive integer."""
    if value < 1:
        raise ValueError("next_power_of_two requires a positive integer")
    result = 1
    while result < value:
        result *= 2
    return result


@dataclass(frozen=True, slots=True)
class MModeDimensions:
    """The declared and derived truncation dimensions.

    ``lcheck``, ``mcheck`` and ``qcheck`` have no configuration knobs: every
    production run derives them from the three declared values by the frozen
    formulas, so a validation grid that could not represent the omitted physical
    tail is structurally impossible.
    """

    lmax: int
    mmax: int
    quadrature_nside: int
    lcheck: int
    mcheck: int
    qcheck: int

    @property
    def diagnostic_nsides(self) -> tuple[int, ...]:
        """Return the ``Q_diag``, which the frozen formulas fix."""
        return (self.qcheck,)

    @property
    def production_grid_id(self) -> str:
        """Return the exact ``production:<nside>`` catalogue identifier."""
        return f"production:{self.quadrature_nside}"

    @property
    def diagnostic_grid_ids(self) -> tuple[str, ...]:
        """Return the exact ``diagnostic:<nside>`` catalogue identifiers."""
        return tuple(f"diagnostic:{nside}" for nside in self.diagnostic_nsides)


def derive_mmode_dimensions(
    *, lmax: int, mmax: int, quadrature_nside: int
) -> MModeDimensions:
    """Derive the ``lcheck``, ``mcheck`` and ``qcheck``.

    ``lcheck = min(lmax + max(8, lmax // 8), 4096)``,
    ``mcheck = min(lcheck, mmax + max(8, max(1, mmax // 8)))`` and
    ``qcheck = next_power_of_two(max(2 * quadrature_nside, lcheck // 2 + 1))``.

    A transfer quadrature of ``nside`` has ``4 * nside`` equally spaced
    azimuths, on which ``exp(+2i nside phi)`` and ``exp(-2i nside phi)`` are
    the same function, so it resolves ``abs(m) < 2 * nside`` only.  The
    production level is held to ``mmax < 2 * quadrature_nside`` (raised here,
    and refused at configuration as ``mmode_quadrature_azimuth``), and
    ``qcheck`` is chosen so that ``mcheck <= lcheck < 2 * qcheck``.
    """
    if not 0 <= mmax < 2 * quadrature_nside:
        raise ValueError(
            "mmax must be less than 2 * quadrature_nside: the quadrature's "
            "4 * quadrature_nside azimuths alias m = 2 * quadrature_nside "
            "onto -2 * quadrature_nside"
        )
    lcheck = min(lmax + max(8, lmax // 8), 4096)
    mcheck = min(lcheck, mmax + max(8, max(1, mmax // 8)))
    qcheck = next_power_of_two(max(2 * quadrature_nside, lcheck // 2 + 1))
    return MModeDimensions(
        lmax=lmax,
        mmax=mmax,
        quadrature_nside=quadrature_nside,
        lcheck=lcheck,
        mcheck=mcheck,
        qcheck=qcheck,
    )


# ---------------------------------------------------------------------------
# Packed scalar representation
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ScalarPackedTable:
    """The scalar packed block table.

    Rows are ``(m, l_start, l_stop, value_start, value_stop)``, signed-m-major
    over the inclusive ascending range ``-mmax..mmax`` with ascending ``l``
    inside each row.  ``l_start = max(abs(m), abs(spin))`` -- ``abs(m)`` for the
    scalar spin-zero subset -- and ``l_stop = lmax + 1``; each row
    starts at the preceding row's ``value_stop``, beginning at zero.  Invalid
    ``(l, m, s)`` cells **do not exist**: no padding is allocated, so no padded
    value can enter a digest.
    """

    lmax: int
    mmax: int
    block_rows: tuple[Mapping[str, int], ...]
    packed_value_count: int
    block_table_sha256: str

    @property
    def field_order(self) -> tuple[str, ...]:
        """Return the fixed science field order."""
        return FIELD_ORDER

    @property
    def spin_order(self) -> tuple[int, ...]:
        """Return the spin label of each field, in the same fixed order."""
        return SPIN_ORDER

    @property
    def block_table_domain(self) -> str:
        """Return the domain the table digest is taken under."""
        return SCALAR_BLOCK_TABLE_DOMAIN

    @property
    def invalid_cell_count(self) -> int:
        """Return zero: an unpadded table represents no invalid cell."""
        return 0

    @property
    def block_count(self) -> int:
        """Return the number of signed-``m`` blocks, ``2 * mmax + 1``."""
        return len(self.block_rows)

    def index(self, degree: int, order: int) -> int:
        """Return the packed offset of one ``(l, m)`` cell.

        Raises
        ------
        IndexError
            If the cell is outside the retained ``(lmax, mmax)`` triangle.  An
            absent cell is absent, never silently zero.
        """
        if abs(order) > self.mmax or degree > self.lmax or degree < abs(order):
            raise IndexError(f"cell (l={degree}, m={order}) is not represented")
        row = self.block_rows[order + self.mmax]
        return int(row["value_start"]) + degree - int(row["l_start"])


@dataclass(frozen=True, slots=True)
class ScalarHarmonicCoefficients:
    """A packed scalar coefficient buffer bound to the table describing it.

    The block table and the packed value buffer are inseparable.
    ``__array__`` publishes the values so ordinary NumPy expressions work, while
    the table travels with them so ``scalar_coefficient`` never has to guess a
    layout from a buffer length.
    """

    table: ScalarPackedTable
    values: np.ndarray

    def __post_init__(self) -> None:
        values = np.asarray(self.values, dtype=np.complex128)
        if values.ndim != 1 or values.shape[0] != self.table.packed_value_count:
            raise ValueError("packed values do not match the block table")
        frozen = np.ndarray(
            values.shape, dtype=values.dtype, buffer=values.tobytes(order="C")
        )
        object.__setattr__(self, "values", frozen)

    def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray:
        array = np.array(self.values, copy=True)
        return array if dtype is None else array.astype(dtype)

    def __len__(self) -> int:
        return int(self.values.shape[0])


@dataclass(frozen=True, slots=True)
class ScalarPackedCube:
    """A ``(baseline, frequency, correlation, packed_value)`` transfer cube.

    Indexing with the leading three axes yields a
    :class:`ScalarHarmonicCoefficients` still carrying its table, while
    ``__array__`` publishes the dense complex cube for ordinary comparisons.
    """

    table: ScalarPackedTable
    values: np.ndarray

    def __post_init__(self) -> None:
        values = np.asarray(self.values, dtype=np.complex128)
        if values.ndim != 4 or values.shape[3] != self.table.packed_value_count:
            raise ValueError("packed cube does not match the block table")
        frozen = np.ndarray(
            values.shape, dtype=values.dtype, buffer=values.tobytes(order="C")
        )
        object.__setattr__(self, "values", frozen)

    @property
    def shape(self) -> tuple[int, ...]:
        """Return the dense cube shape ``(B, F, C, packed_value)``."""
        return tuple(int(extent) for extent in self.values.shape)

    def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray:
        array = np.array(self.values, copy=True)
        return array if dtype is None else array.astype(dtype)

    def __getitem__(self, key: tuple[int, int, int]) -> ScalarHarmonicCoefficients:
        baseline, frequency, correlation = key
        return ScalarHarmonicCoefficients(
            table=self.table,
            values=self.values[baseline, frequency, correlation],
        )


# ---------------------------------------------------------------------------
# Packed polarized representation
# ---------------------------------------------------------------------------


#: The exact polarized block-row field order.  The row is the scalar
#: row plus the three field-identifying columns; ``field_index`` is the position
#: in :data:`FIELD_ORDER` and ``spin`` the matching :data:`SPIN_ORDER` entry.
POLARIZED_BLOCK_FIELDS: Final[tuple[str, ...]] = (
    "m",
    "field_index",
    "field_name",
    "spin",
    "l_start",
    "l_stop",
    "value_start",
    "value_stop",
)


@dataclass(frozen=True, slots=True)
class PolarizedPackedTable:
    """The polarized packed block table.

    "For each signed ``m`` in the inclusive ascending range ``-mmax..mmax``, and
    then for each field in that fixed order, one immutable
    ``PackedHarmonicBlock`` row contains exactly these fields in this order:
    ``m, field_index, field_name, spin, l_start, l_stop, value_start,
    value_stop``."  The layout is therefore **signed-m-major, field-minor**, with
    ``l_start = max(abs(m), abs(spin))`` and ``l_stop = lmax + 1``; each row
    starts at the preceding row's ``value_stop``, beginning at zero.

    The ``abs(spin)`` floor is the only structural difference from the scalar
    table, and it is what makes a spin row genuinely shorter: a spin
    ``+-2`` field has no ``l = 0`` or ``l = 1`` cell, and invalid
    ``(l, m, s)`` cells do not exist and are not represented by padding whose
    value could enter a digest.

    The table is serialized under the exact block-table domain -- the
    same ``radiosim.mmode-packed-block-table.v1`` the scalar table uses -- so a
    scalar and a polarized table are distinguished by their rows rather than by
    a second domain literal.
    """

    lmax: int
    mmax: int
    block_rows: tuple[Mapping[str, Any], ...]
    packed_value_count: int
    block_table_sha256: str

    @property
    def field_order(self) -> tuple[str, ...]:
        """Return the fixed science field order."""
        return FIELD_ORDER

    @property
    def spin_order(self) -> tuple[int, ...]:
        """Return the spin label of each field, in the same fixed order."""
        return SPIN_ORDER

    @property
    def block_table_domain(self) -> str:
        """Return the domain the table digest is taken under."""
        return SCALAR_BLOCK_TABLE_DOMAIN

    @property
    def invalid_cell_count(self) -> int:
        """Return zero: an unpadded table represents no invalid cell."""
        return 0

    @property
    def block_count(self) -> int:
        """Return the row count, ``(2 * mmax + 1) * len(FIELD_ORDER)``."""
        return len(self.block_rows)

    def field_index(self, field: str) -> int:
        """Return the fixed position of one science field name."""
        try:
            return FIELD_ORDER.index(str(field))
        except ValueError:  # pragma: no cover - defensive
            raise KeyError(
                f"{field!r} is not one of the fields {FIELD_ORDER}"
            ) from None

    def row(self, field: str, order: int) -> Mapping[str, Any]:
        """Return the block row of one ``(field, signed m)`` pair."""
        if abs(int(order)) > self.mmax:
            raise IndexError(f"signed m={order} is outside the retained band")
        position = (int(order) + self.mmax) * len(FIELD_ORDER) + self.field_index(field)
        return self.block_rows[position]

    def index(self, field: str, degree: int, order: int) -> int:
        """Return the packed offset of one ``(field, l, m)`` cell.

        Raises
        ------
        IndexError
            If the cell is outside the retained band or below the spin floor.
            the absent cell is absent, never silently zero.
        """
        row = self.row(field, int(order))
        start, stop = int(row["l_start"]), int(row["l_stop"])
        if not start <= int(degree) < stop:
            raise IndexError(
                f"cell (field={field!r}, l={degree}, m={order}) is not represented"
            )
        return int(row["value_start"]) + int(degree) - start


def _freeze_packed(values: np.ndarray, expected_last: int, rank: int) -> np.ndarray:
    """Return a read-only complex128 copy with its packed axis checked."""
    array = np.asarray(values, dtype=np.complex128)
    if array.ndim != rank or array.shape[-1] != expected_last:
        raise ValueError("packed values do not match the block table")
    return np.ndarray(array.shape, dtype=array.dtype, buffer=array.tobytes(order="C"))


@dataclass(frozen=True, slots=True)
class PolarizedHarmonicCoefficients:
    """A packed full-Stokes coefficient buffer bound to its table.

    The block table and the packed value buffer are inseparable,
    so the table travels with the values and :meth:`coefficient` never infers a
    layout from a buffer length.
    """

    table: PolarizedPackedTable
    values: np.ndarray
    component_order: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "values",
            _freeze_packed(self.values, self.table.packed_value_count, 1),
        )

    def coefficient(self, field: str, degree: int, order: int) -> complex:
        """Return one ``(field, l, m)`` coefficient."""
        return complex(self.values[self.table.index(field, degree, order)])

    def field_values(self, field: str, order: int) -> np.ndarray:
        """Return the ascending-``l`` slice of one ``(field, signed m)`` block."""
        row = self.table.row(field, int(order))
        return np.array(
            self.values[int(row["value_start"]) : int(row["value_stop"])], copy=True
        )

    def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray:
        array = np.array(self.values, copy=True)
        return array if dtype is None else array.astype(dtype)

    def __len__(self) -> int:
        return int(self.values.shape[0])


@dataclass(frozen=True, slots=True)
class PolarizedPackedCube:
    """A ``(baseline, frequency, correlation, packed_value)`` polarized cube."""

    table: PolarizedPackedTable
    values: np.ndarray

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "values",
            _freeze_packed(self.values, self.table.packed_value_count, 4),
        )

    @property
    def shape(self) -> tuple[int, ...]:
        """Return the dense cube shape ``(B, F, C, packed_value)``."""
        return tuple(int(extent) for extent in self.values.shape)

    def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray:
        array = np.array(self.values, copy=True)
        return array if dtype is None else array.astype(dtype)

    def __getitem__(self, key: tuple[int, int, int]) -> PolarizedHarmonicCoefficients:
        baseline, frequency, correlation = key
        return PolarizedHarmonicCoefficients(
            table=self.table,
            values=self.values[baseline, frequency, correlation],
        )

    def coefficient(
        self,
        baseline: int,
        frequency: int,
        correlation: int,
        field: str,
        degree: int,
        order: int,
    ) -> complex:
        """Return one ``(baseline, frequency, correlation, field, l, m)`` value."""
        return complex(
            self.values[
                baseline, frequency, correlation, self.table.index(field, degree, order)
            ]
        )
