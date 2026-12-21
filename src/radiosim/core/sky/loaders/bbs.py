"""BBS/DP3/WSClean sky model format reader and writer.

Supports both header syntaxes:
  BBS:     ``# (Name, Type, Ra, Dec, I, ...) = format``
  WSClean: ``Format = Name, Type, Ra, Dec, I, ...``

Reference:
  - LOFAR wiki: makesourcedb format string
  - OSKAR sky model format documentation
  - WSClean component list documentation

Point-source ``region`` filtering uses the client-side convention (parse the
file, then trim via
:func:`~radiosim.core.sky.support.region_filter.apply_point_region_filter`).

Spectral convention (``LogarithmicSI``)
---------------------------------------
The ``SpectralIndex`` list is interpreted by the ``LogarithmicSI`` column, read
per row with the format-line default as fallback. ``true`` (also the value
when neither the row nor the format line gives one, as in DP3's
``SkymodelToSourceDB.cc``, ``string2bool(..., LogSINr, true)``) is the log10
polynomial::

    log10 S(nu) = log10 I + sum_k c_k (log10(nu / nu0)) ** (k + 1)

``false`` (the WSClean component-list default) is the ordinary polynomial in
Jy::

    S(nu) = I + sum_k c_k (nu / nu0 - 1) ** (k + 1)

(WSClean ``doc/source/component_list.rst``; DP3 ``base/PointSource.cc``).
The value is read by its first character, in either case, as DP3 and OSKAR
read it: ``t``, ``y`` or ``1`` is true and ``f``, ``n`` or ``0`` false (so
``tru`` is true). Any other first character is refused, as DP3 refuses it
(OSKAR reads it as true).
Ordinary-polynomial rows are stored exactly, marked by
``PointSourceData.ordinary_polynomial_mask``, and evaluated exactly by the
``rime`` solver. Their reference Stokes I may be negative (WSClean CLEAN
components are) and is kept; only a non-finite I is dropped. A logarithmic row
with non-positive Stokes I is still dropped, as before.

Polarization convention (``RotationMeasure``)
---------------------------------------------
In a file with a format line, the polarization fields follow DP3
(``parmdb/SkymodelToSourceDB.cc`` ``process`` and ``calcRMParam``;
``base/PointSource.cc`` ``PointSource::stokes``). A row with a
``RotationMeasure`` has, at every frequency,

    Q(nu) + i U(nu) = I(nu) * p * exp(2i (chi0 + RM * lambda**2)),
    lambda = c / nu,

where ``chi0`` is the polarization angle at ``lambda = 0``, in radians:

* ``PolarizedFraction`` and ``PolarizationAngle`` give ``p`` and ``chi0``
  directly (``PolarizationAngle`` is in radians, at ``lambda = 0``;
  ``ReferenceWavelength`` must be empty or ``0``);
* ``Q`` and ``U`` are the Stokes values at ``ReferenceWavelength`` (default
  ``c / ReferenceFrequency``): ``chi0 = atan2(U, Q) / 2 - RM * lambda_ref**2``
  and ``p = sqrt(Q**2 + U**2) / I(c / lambda_ref)``, with that ``I`` from the
  logarithmic spectral polynomial as in DP3.

The loader converts every such row to the point container's one meaning,
Q and U at the row's ``ReferenceFrequency`` ``nu0`` (``lambda0 = c / nu0``),
``Q0 + i U0 = I(nu0) * p * exp(2i (chi0 + RM * lambda0**2))``, which the
solvers scale by ``I(nu) / I(nu0)`` and rotate by ``RM * (lambda**2 -
lambda0**2)``. Without a ``RotationMeasure``, ``Q``, ``U`` and ``V`` are taken
as given at ``nu0``; on a row with a spectral slope they then keep those values
or follow Stokes I as ``polarization_spectrum`` states. ``V`` on a row with a
``RotationMeasure`` follows Stokes I, as OSKAR reads it (DP3 keeps it fixed).
Combinations DP3 rejects raise :class:`ValueError` naming
the source and the fields. Files without a format line (legacy fixed
columns) keep reading ``Q``/``U`` at ``nu0`` with ``RotationMeasure``.

Format line and rejected rows
-----------------------------
``Name='value'`` in the format line is a default: the column still takes a
field of every row, and the default fills an empty one. ``Name=fixed'value'``
is a fixed value: the column takes no field, and the value applies to every row
(DP3 ``SkymodelToSourceDB.cc`` ``getFormat`` and ``process``). OSKAR does not
know ``fixed`` and reads such a column as an ordinary one whose field is read,
so a format line with a fixed column needs ``empty_field_convention``: ``dp3``
for DP3's reading, ``oskar`` for OSKAR's. Single and
double quotes are equivalent, and ``Name=value`` without quotes is a default,
as OSKAR reads it. An empty column name takes a field that is not read. A
format line whose names are separated by blanks has rows separated by blanks.
In a row, separators inside quotes or square brackets do not split, and one
pair of quotes around a value is removed.

A file without a format line is OSKAR's numeric layout (rows of 3 to 9, 11 or
12 numbers, angles in degrees; 11 numbers are OSKAR's older row without a
rotation measure), or DP3's default layout ``Name, Type, Ra, Dec, I, Q, U, V,
MajorAxis, MinorAxis, Orientation`` (``ReadFormat``). The first data row
decides: a position in its first column is OSKAR's layout, a source type in its
second column is DP3's.

Positions are ``Ra``/``Dec``, or the degree and part columns ``RaD``/``DecD``
(DP3 and OSKAR), ``ra_deg``/``dec_deg`` (OSKAR) and ``RaH``, ``RaM``, ``RaS``,
``DecH``, ``DecM``, ``DecS`` (DP3). A format that gives a coordinate twice, or
not at all, is refused, as both readers refuse it. A position that is not
finite is refused, as DP3 refuses it.

Conventions the file does not fix
---------------------------------
Where DP3 and OSKAR read the same row differently, the caller states which
reading is meant, and the file is refused without the statement. Each
statement is required only when the file needs it, refused when it does not,
and recorded in ``SkyProvenance.reader_conventions``. A row whose Stokes I
``flux_limit`` removes (in every reading) needs none: it is still checked, but
it is not kept, so it does not shape the model.

* ``plain_angle_unit`` (``rad`` or ``deg``): an ``Ra`` or ``Dec`` written as a
  bare number in a file read with DP3's rules (OSKAR reads radians);
* ``empty_field_convention`` (``dp3`` or ``oskar``): an empty or missing
  Stokes I (1 Jy in DP3, 0 Jy in OSKAR and WSClean) or Gaussian shape field,
  and a format column with a fixed value; ``oskar`` also refuses a row with
  fewer fields than its format line, as OSKAR does;
* ``polarization_spectrum`` (``fixed`` or ``follows_stokes_i``): Q, U and V on
  a row with a spectral slope and no ``RotationMeasure`` field, fixed in Jy in
  DP3 and scaled with Stokes I in OSKAR;
* ``gaussian_shape_frame`` (``source`` or ``phase_center``): the tangent plane
  of a Gaussian's axes and orientation on a row that does not state
  ``OrientationIsAbsolute`` true. OSKAR does not read the column and measures
  them at the source; DP3 reads a missing or empty value as false and measures
  them in the (l, m) plane of the observation's phase centre
  (``SkymodelToSourceDB.cc:816``, ``Simulator.cc:312-326``). The file does not
  hold that phase centre, so ``phase_center`` also needs
  ``gaussian_phase_center_deg``. A row that states true is at the source in
  both readers and needs neither.

Under ``phase_center`` the ellipse is converted to the source's own tangent
plane, which is how a point source's shape is stored. With ``M`` the 2 x 2
matrix of dot products between the phase centre's and the source's (east,
north) vectors, an offset ``x`` at the source is ``M x`` in (l, m), so the
ellipse with axis vectors ``A`` becomes ``M^-1 A``, whose singular values and
first left singular vector are the stored axes and position angle. This is the
sky brightness that is that Gaussian in (l, m), to first order in the source
size. DP3's prediction evaluates the Gaussian factor at the phase centre's
(u, v) and leaves out the change of n across the source, so it is the factor of
this sky for a baseline with w = 0 and departs from it as w grows.

An ordinary-polynomial row with Stokes I = 0 in the flux precision that
carries Q, U or V that follow Stokes I, and a position the ``region`` filter
refuses, both refused only after every row is read, are checked per row. A
file that is not UTF-8 text raises :class:`UnicodeDecodeError`, which names
neither the file nor the line.
"""

from __future__ import annotations

import logging
import math
import os
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol

import numpy as np

from ..containers.constants import C_LIGHT
from ..containers.spectral import per_source_reference_frequencies
from ..registry import loader_registry

if TYPE_CHECKING:
    from numpy.typing import DTypeLike

    from radiosim.core.precision import PrecisionConfig

    from ..containers import PointSourceData, SkyProvenance
    from ..containers.model import SkyModel
    from ..operations.region import SkyRegion

logger = logging.getLogger(__name__)

# ============================================================================
# Coordinate parsing helpers
# ============================================================================


def _parse_bbs_ra(ra_str: str) -> float:
    """Parse BBS RA string to degrees.

    Accepts:
      - Sexagesimal with colons: ``08:13:36.06`` (hours)
      - Decimal with suffix: ``123.4deg``, ``2.15rad``
    """
    ra_str = ra_str.strip()
    if ra_str.endswith("deg"):
        return float(ra_str[:-3])
    if ra_str.endswith("rad"):
        return np.degrees(float(ra_str[:-3]))
    if ":" in ra_str:
        parts = ra_str.split(":")
        h = float(parts[0])
        m = float(parts[1]) if len(parts) > 1 else 0.0
        s = float(parts[2]) if len(parts) > 2 else 0.0
        # From the text: float("-00") is -0.0, which is not below zero.
        sign = -1 if ra_str.startswith("-") else 1
        return sign * (abs(h) + m / 60.0 + s / 3600.0) * 15.0
    if "h" in ra_str.lower():
        parts = re.split(r"[hHmMsS]", ra_str)
        parts = [p for p in parts if p.strip()]
        if not parts:
            raise ValueError(f"Ra {ra_str!r} has no number.")
        h = float(parts[0])
        m = float(parts[1]) if len(parts) > 1 else 0.0
        s = float(parts[2]) if len(parts) > 2 else 0.0
        sign = -1 if ra_str.startswith("-") else 1
        return sign * (abs(h) + m / 60.0 + s / 3600.0) * 15.0
    return float(ra_str)


def _classify_dec_format(dec_str: str) -> str:
    """Explicitly classify a BBS Dec string's coordinate format.

    Returns one of ``"deg"``, ``"rad"``, ``"dms"`` (``d``/``m``/``s``
    letter-delimited sexagesimal), ``"dotted"`` (``dd.mm.ss[.sss]``
    dot-delimited sexagesimal), or ``"decimal"`` (plain decimal degrees).

    This replaces the previous dot-counting heuristic with an explicit
    rule set so the decimal-vs-sexagesimal decision is unambiguous:

    * a ``deg``/``rad`` suffix wins;
    * a non-numeric ``d`` letter (e.g. ``+48d13m02``) is ``dms``;
    * a value whose numeric body contains two or more ``.`` separators
      (``dd.mm.ss`` or ``dd.mm.ss.sss``) is dotted sexagesimal;
    * anything else (at most one ``.``) is plain decimal.
    """
    if dec_str.endswith("deg"):
        return "deg"
    if dec_str.endswith("rad"):
        return "rad"
    body = dec_str.lstrip("+-")
    has_letter_d = "d" in dec_str.lower() and not body.replace(".", "").isdigit()
    if has_letter_d:
        return "dms"
    if body.count(".") >= 2:
        return "dotted"
    return "decimal"


def _parse_bbs_dec(dec_str: str) -> float:
    """Parse BBS Dec string to degrees.

    Accepts:
      - Sexagesimal with dots: ``+48.13.02.25`` (degrees)
      - Sexagesimal with d/m/s: ``+48d13m02.25``
      - Decimal with suffix: ``-30.5deg``, ``-0.53rad``
      - Plain decimal degrees: ``-30.25``

    The decimal-vs-sexagesimal decision is made by explicit format
    detection (:func:`_classify_dec_format`), not by counting dots.
    """
    dec_str = dec_str.strip()
    fmt = _classify_dec_format(dec_str)

    if fmt == "deg":
        return float(dec_str[:-3])
    if fmt == "rad":
        return np.degrees(float(dec_str[:-3]))
    if fmt == "dms":
        parts = re.split(r"[dDmMsS]", dec_str)
        parts = [p for p in parts if p.strip()]
        if not parts:
            raise ValueError(f"Dec {dec_str!r} has no number.")
        d = float(parts[0])
        m = float(parts[1]) if len(parts) > 1 else 0.0
        s = float(parts[2]) if len(parts) > 2 else 0.0
        sign = -1 if d < 0 or dec_str.startswith("-") else 1
        return sign * (abs(d) + m / 60.0 + s / 3600.0)
    if fmt == "dotted":
        # Sexagesimal: +48.13.02.25 or -48.13.02
        sign = -1 if dec_str.startswith("-") else 1
        parts = dec_str.lstrip("+-").split(".")
        d = float(parts[0])
        m = float(parts[1]) if len(parts) > 1 else 0.0
        # parts[2:] are seconds (possibly with fractional part)
        if len(parts) > 2:
            sec_str = ".".join(parts[2:])
            s = float(sec_str) if sec_str else 0.0
        else:
            s = 0.0
        return sign * (d + m / 60.0 + s / 3600.0)
    return float(dec_str)


# ============================================================================
# Format header parsing
# ============================================================================

# One ``Name='value'`` (default) or ``Name=fixed'value'`` item of a format line,
# or ``Name=value`` without quotes, which OSKAR reads as a default
# (``parse_header_columns``) and DP3 refuses.
_FORMAT_VALUE_RE = re.compile(
    r"""(\w+)\s*=\s*(?:(fixed)?(?:'([^']*)'|"([^"]*)")|([^,\s'"]+))""",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class _BbsFormat:
    """A parsed format line.

    ``defaults`` and ``fixed`` are keyed by lower-case column name. A default
    fills an empty field; a fixed value replaces the field, which is then not
    present in the rows (DP3 ``SkymodelToSourceDB.cc:760-769``).
    """

    columns: list[str]
    defaults: dict[str, str]
    fixed: dict[str, str]
    # The row separator: "," for a comma-separated format line, " " for one
    # whose columns are separated by blanks (DP3 takes the character after
    # each name; OSKAR splits on either).
    separator: str = ","

    def place_fields(self, fields: list[str]) -> list[str]:
        """Return a row's fields with the fixed values put in their columns."""
        if not self.fixed:
            return fields
        remaining = iter(fields)
        return [
            self.fixed[column.lower()]
            if column.lower() in self.fixed
            else next(remaining, "")
            for column in self.columns
        ]


def _parse_format_header(line: str) -> _BbsFormat:
    """Parse a BBS or WSClean format line."""
    line = line.strip()

    # BBS style: # (col1, col2, ...) = format
    m = re.match(r"#?\s*\((.+)\)\s*=\s*format", line, re.IGNORECASE)
    if not m:
        # WSClean style: Format = col1, col2, ...
        m = re.match(r"format\s*=\s*(.+)", line, re.IGNORECASE)
    if not m:
        raise ValueError(f"Cannot parse format header: {line!r}")

    body = m.group(1).strip()

    # Extract values like ReferenceFrequency='150e6' or Type=fixed'POINT'
    defaults: dict[str, str] = {}
    fixed: dict[str, str] = {}
    for item in _FORMAT_VALUE_RE.finditer(body):
        name, is_fixed, single_quoted, double_quoted, unquoted = item.groups()
        value = next(
            v for v in (single_quoted, double_quoted, unquoted) if v is not None
        )
        (fixed if is_fixed else defaults)[name.lower()] = value

    # Strip the values from the column names
    clean = _FORMAT_VALUE_RE.sub(lambda x: x.group(1), body)

    if "," in clean:
        # An empty name between separators is a column too, one whose field is
        # skipped (DP3 SKIPFIELD, OSKAR an unknown column); a trailing
        # separator adds none in either reader.
        cols = [c.strip() for c in clean.split(",")]
        if cols and not cols[-1]:
            cols = cols[:-1]
        return _BbsFormat(columns=cols, defaults=defaults, fixed=fixed)
    return _BbsFormat(
        columns=clean.split(), defaults=defaults, fixed=fixed, separator=" "
    )


_FIXED_FORMAT_COLUMNS = [
    "Ra",
    "Dec",
    "I",
    "Q",
    "U",
    "V",
    "ReferenceFrequency",
    "SpectralIndex",
    "RotationMeasure",
    "MajorAxis",
    "MinorAxis",
    "Orientation",
]

# OSKAR's older 11-column row, without a rotation measure
# (oskar_sky_set_source_str, "Old format").
_OSKAR_OLD_COLUMNS = [
    "Ra",
    "Dec",
    "I",
    "Q",
    "U",
    "V",
    "ReferenceFrequency",
    "SpectralIndex",
    "MajorAxis",
    "MinorAxis",
    "Orientation",
]

# The format DP3 assumes for a file without one (SkymodelToSourceDB.cc:1097).
_DP3_DEFAULT_COLUMNS = [
    "Name",
    "Type",
    "Ra",
    "Dec",
    "I",
    "Q",
    "U",
    "V",
    "MajorAxis",
    "MinorAxis",
    "Orientation",
]
# The two layouts of a file without a format line, recognised by identity: a
# format line may list the same columns.
_OSKAR_FIXED_LAYOUT = _BbsFormat(columns=_FIXED_FORMAT_COLUMNS, defaults={}, fixed={})
_DP3_DEFAULT_LAYOUT = _BbsFormat(columns=_DP3_DEFAULT_COLUMNS, defaults={}, fixed={})

# DP3's source types; an empty one is POINT (SkymodelToSourceDB.cc:360-372).
_DP3_SOURCE_TYPES = ("", "point", "gaussian", "disk", "shapelet")

# ``# (...)=format`` without a space is a format line to DP3 and OSKAR
# (SkymodelToSourceDB.cc:1066-1068); OSKAR also takes ``# Format = ...``.
_DP3_FORMAT_LINE_RE = re.compile(r"#\s*\(.+\)\s*=\s*format\s*$", re.IGNORECASE)
_FORMAT_COMMENT_RE = re.compile(r"#\s*(?:format\s*=|.*=\s*format\s*$)", re.IGNORECASE)


def _is_format_line(line: str) -> bool:
    low = line.lower()
    if "= format" in low or low.startswith("format"):
        return True
    if not _DP3_FORMAT_LINE_RE.match(line):
        return False
    columns = {column.lower() for column in _parse_format_header(line).columns}
    return all(
        columns & {main, oskar, *parts}
        for main, parts, oskar in _POSITION_COLUMNS.values()
    )


def _parses_as(parse: Callable[[str], float], text: str) -> bool:
    try:
        _ = parse(text)
    except (ValueError, IndexError):
        return False
    return True


def _layout_from_first_row(line: str, format_comment: str | None) -> _BbsFormat:
    """Return the layout of a file without a plain format line.

    OSKAR's numeric layout starts with two positions and DP3's default layout
    with a name and a source type, so the first row decides. ``format_comment``
    is the first comment matching ``_FORMAT_COMMENT_RE``, if any.
    """
    fields = _tokenize_data_line(line)
    second = fields[1] if len(fields) > 1 else ""
    if _parses_as(_parse_bbs_ra, fields[0]) and (
        not second or _parses_as(_parse_bbs_dec, second)
    ):
        return _OSKAR_FIXED_LAYOUT
    if format_comment is not None:
        raise ValueError(
            f"the comment {format_comment!r} looks like a format line but is not "
            "one RadioSim reads. Write it as '# (Name, Type, ...) = format' or "
            "'Format = Name, Type, ...'."
        )
    if len(fields) > 1 and second.lower() in _DP3_SOURCE_TYPES:
        return _DP3_DEFAULT_LAYOUT
    raise ValueError(
        "the file has no format line, and its first row is neither OSKAR's "
        "numeric layout (Ra, Dec, I, ...) nor DP3's default layout "
        f"({', '.join(_DP3_DEFAULT_COLUMNS)})."
    )


def _oskar_numeric_row(fields: list[str]) -> tuple[list[str], list[str], int]:
    """The columns and fields of one row of OSKAR's numeric layout.

    OSKAR's ``oskar_string_to_array_d`` stops at a field that starts with ``#``
    and after 12 numbers, so later fields are not read. Its
    ``oskar_sky_set_source_str`` then reads up to 9 numbers as the first columns
    of the 12-column row, 11 as its older row without a rotation measure and 12
    as the full row, and skips a line of 10. Returns the columns, the fields
    read, and how many fields after the twelfth were not read.
    """
    for index, field in enumerate(fields):
        if field.startswith("#"):
            fields = fields[:index]
            break
    n_unread = max(len(fields) - len(_FIXED_FORMAT_COLUMNS), 0)
    fields = fields[: len(_FIXED_FORMAT_COLUMNS)]
    if len(fields) == 11:
        return _OSKAR_OLD_COLUMNS, fields, n_unread
    if len(fields) == 10:
        raise ValueError(
            "10 fields in OSKAR's numeric layout, which has rows of 3 to 9, 11 "
            "or 12 numbers; OSKAR skips such a line and reads the rest of the "
            "file, RadioSim refuses it."
        )
    return _FIXED_FORMAT_COLUMNS, fields, n_unread


def _check_dp3_default_row(fields: list[str]) -> None:
    """Reject rows that DP3's default layout cannot carry unambiguously."""
    if len(fields) > len(_DP3_DEFAULT_COLUMNS):
        raise ValueError(
            f"{len(fields)} fields, but a file without a format line has the "
            f"{len(_DP3_DEFAULT_COLUMNS)} columns of DP3's default layout "
            f"({', '.join(_DP3_DEFAULT_COLUMNS)})."
        )
    fields = fields + [""] * (len(_DP3_DEFAULT_COLUMNS) - len(fields))
    name, source_type, ra_text, dec_text = fields[:4]
    if not name:
        raise ValueError("the source has no Name.")
    if source_type.lower() not in ("", "point", "gaussian", "shapelet"):
        raise ValueError(
            f"BBS source {name!r}: source type {source_type!r} is not supported."
        )
    for column, text in (("Ra", ra_text), ("Dec", dec_text)):
        if not text:
            raise ValueError(f"BBS source {name!r}: {column} is empty.")


def _oskar_format(layout: _BbsFormat) -> _BbsFormat:
    """A format line as OSKAR reads it: a fixed column is an ordinary column.

    Applied under ``empty_field_convention='oskar'``. OSKAR does not know
    DP3's ``fixed``: ``parse_header_columns`` reads ``Type=fixed'POINT'`` as a
    column ``type`` whose default is the text ``fixed'point'``, so every row
    has a field for it, the field is read like any other, and the fixed value
    is never used (``set_value``; the text reads as 0 for a number). So the
    column takes a field and has no default.
    """
    if not layout.fixed:
        return layout
    return _BbsFormat(
        columns=layout.columns,
        defaults=layout.defaults,
        fixed={},
        separator=layout.separator,
    )


def _read_fixed_columns(layout: _BbsFormat, conventions: _BbsConventions) -> _BbsFormat:
    """Return a format line read as the stated reader reads its fixed columns.

    DP3 gives a ``Name=fixed'value'`` column no field and every row the value;
    OSKAR gives it a field of every row and never uses the value
    (``_oskar_format``). The two readings differ for every row, so a format
    line with a fixed column needs ``empty_field_convention``, which is then
    recorded.
    """
    if not layout.fixed:
        return layout
    names = [column for column in layout.columns if column.lower() in layout.fixed]
    convention = conventions.require(
        "empty_field_convention",
        f"the format line gives {', '.join(names)} a fixed value. DP3 gives such "
        "a column no field of the rows and every row the fixed value; OSKAR "
        "does not know 'fixed', so the column takes a field of every row and "
        "the fixed value is not used.",
    )
    return _oskar_format(layout) if convention == "oskar" else layout


def _check_oskar_row_length(fields: list[str], layout: _BbsFormat) -> None:
    """Refuse a row shorter than its format line, as OSKAR refuses it.

    Applied under ``empty_field_convention='oskar'`` to a file with a format
    line, read by ``_oskar_format``. OSKAR's ``oskar_sky_load_named_columns``
    refuses the whole file when a row's field count is not its format line's
    column count (a file without a format line it reads in its numeric layout).
    Fields are counted as RadioSim splits the row. The caller adds the file and
    line.
    """
    if len(fields) >= len(layout.columns):
        return
    raise ValueError(
        f"the row has {len(fields)} fields and its format line has "
        f"{len(layout.columns)} columns. Under empty_field_convention='oskar' a "
        "row with fewer fields than its format line is refused, as OSKAR refuses "
        "it (oskar_sky_load_named_columns)."
    )


# The conventions a file can need that it does not fix itself, with the values
# each may take. Each is stated by the caller, required only when the file needs
# it, refused when the file does not, and recorded in the model's provenance.
_CONVENTION_CHOICES: dict[str, tuple[str, ...]] = {
    "plain_angle_unit": ("rad", "deg"),
    "empty_field_convention": ("dp3", "oskar"),
    "polarization_spectrum": ("fixed", "follows_stokes_i"),
    "gaussian_shape_frame": ("source", "phase_center"),
}
# What a file holds when it needs each convention, for the refusal of an unused one.
_CONVENTION_NEED: dict[str, str] = {
    "plain_angle_unit": "Ra or Dec given as a bare number",
    "empty_field_convention": (
        "empty or missing Stokes I, no Gaussian with an empty or missing shape "
        "field and no format column with a fixed value"
    ),
    "polarization_spectrum": (
        "row with a spectral slope and a Q, U or V that no rotation measure sets"
    ),
    "gaussian_shape_frame": (
        "Gaussian whose row does not state OrientationIsAbsolute true"
    ),
}


class _BbsConventions:
    """The conventions the caller stated, and which of them the file needed."""

    def __init__(
        self,
        stated: Mapping[str, str | None],
        *,
        gaussian_phase_center_deg: Sequence[float] | None = None,
    ) -> None:
        for name, value in stated.items():
            choices = _CONVENTION_CHOICES[name]
            if value is not None and value not in choices:
                raise ValueError(
                    f"{name} must be one of {', '.join(repr(c) for c in choices)}"
                    f" or None, got {value!r}."
                )
        self.phase_center_deg = _checked_phase_center(
            stated.get("gaussian_shape_frame"), gaussian_phase_center_deg
        )
        self._stated = dict(stated)
        self._used: set[str] = set()
        # Conventions that only rows the flux limit removes would need.
        self._needed_by_removed_rows: set[str] = set()

    def stated(self, name: str) -> str | None:
        """Return the stated value of ``name`` without counting it as needed."""
        return self._stated.get(name)

    def require(self, name: str, why: str, *, row_removed: bool = False) -> str:
        """Return the stated value of ``name``, or refuse the row without it.

        A row the flux limit removes needs no convention: with
        ``row_removed=True`` nothing is refused, the stated value (else the
        first choice) is returned so the rest of the row is still checked, and
        the convention does not count as needed.
        """
        value = self._stated.get(name)
        if row_removed:
            self._needed_by_removed_rows.add(name)
            return value if value is not None else _CONVENTION_CHOICES[name][0]
        if value is None:
            choices = " or ".join(repr(c) for c in _CONVENTION_CHOICES[name])
            raise ValueError(
                f"{why} The file does not say which reading it means, so state "
                f"{name}: {choices}. There is no default."
            )
        self._used.add(name)
        return value

    def check_all_used(self, filename: str) -> None:
        """Refuse a stated convention the file never needed."""
        for name, value in self._stated.items():
            if value is not None and name not in self._used:
                where = (
                    "only rows that flux_limit removes need it"
                    if name in self._needed_by_removed_rows
                    else f"the file has no {_CONVENTION_NEED[name]}"
                )
                raise ValueError(
                    f"{filename}: {name}={value!r} was given, but {where}, so it "
                    "has no meaning here. Remove it."
                )

    def recorded(self, source: str) -> tuple[tuple[str, str, str], ...]:
        """The stated conventions the file needed, as provenance triples."""
        used = tuple(
            (source, name, value)
            for name, value in self._stated.items()
            if value is not None and name in self._used
        )
        if self.phase_center_deg is None:
            return used
        ra_deg, dec_deg = self.phase_center_deg
        return (
            *used,
            (source, "gaussian_phase_center_deg", f"{ra_deg!r}, {dec_deg!r}"),
        )


def _checked_phase_center(
    shape_frame: str | None, center_deg: Sequence[float] | None
) -> tuple[float, float] | None:
    """The phase centre ``gaussian_shape_frame='phase_center'`` measures from."""
    if shape_frame != "phase_center":
        if center_deg is not None:
            raise ValueError(
                "gaussian_phase_center_deg applies only to "
                "gaussian_shape_frame='phase_center'."
            )
        return None
    if center_deg is None:
        raise ValueError(
            "gaussian_shape_frame='phase_center' needs gaussian_phase_center_deg, "
            "the (Ra, Dec) in degrees of the phase centre the Gaussian shapes are "
            "measured from. The file does not hold it and there is no default."
        )
    values = tuple(float(value) for value in center_deg)
    if (
        len(values) != 2
        or not all(math.isfinite(value) for value in values)
        or abs(values[1]) > 90.0
    ):
        raise ValueError(
            "gaussian_phase_center_deg must be two finite numbers (Ra, Dec) in "
            f"degrees with Dec in [-90, 90], got {center_deg!r}."
        )
    return values[0], values[1]


def _tangent_basis(ra_deg: float, dec_deg: float) -> np.ndarray:
    """Rows: the unit vectors to the east, to the north and to the point."""
    ra, dec = math.radians(ra_deg), math.radians(dec_deg)
    sin_ra, cos_ra = math.sin(ra), math.cos(ra)
    sin_dec, cos_dec = math.sin(dec), math.cos(dec)
    return np.array(
        [
            [-sin_ra, cos_ra, 0.0],
            [-sin_dec * cos_ra, -sin_dec * sin_ra, cos_dec],
            [cos_dec * cos_ra, cos_dec * sin_ra, sin_dec],
        ]
    )


def _shape_at_source(
    major: float,
    minor: float,
    pa_deg: float,
    *,
    source_deg: tuple[float, float],
    phase_center_deg: tuple[float, float],
) -> tuple[float, float, float]:
    """The source-plane ellipse of one given in the phase centre's (l, m) plane.

    See the module docstring. A source at the phase centre keeps its numbers.
    """
    center = _tangent_basis(*phase_center_deg)
    source = _tangent_basis(*source_deg)
    if np.array_equal(center, source):
        return major, minor, pa_deg
    n = float(center[2] @ source[2])
    # sqrt(eps): nearer the edge the projection loses half of its digits.
    if n <= math.sqrt(np.finfo(np.float64).eps):
        raise ValueError(
            f"the source is {math.degrees(math.acos(max(n, -1.0))):.6g} deg from "
            f"gaussian_phase_center_deg {phase_center_deg}; a shape in that phase "
            "centre's (l, m) plane needs a source less than 90 deg away."
        )
    pa = math.radians(pa_deg)
    sin_pa, cos_pa = math.sin(pa), math.cos(pa)
    axes = np.array(
        [[major * sin_pa, -minor * cos_pa], [major * cos_pa, minor * sin_pa]]
    )
    projection = center[:2] @ source[:2].T
    left, lengths, _ = np.linalg.svd(np.linalg.solve(projection, axes))
    # A line (one axis 0) stays a line: its second singular value is rounding.
    shorter = float(lengths[1]) if major != 0.0 and minor != 0.0 else 0.0
    angle = math.degrees(math.atan2(left[0, 0], left[1, 0])) % 180.0
    return float(lengths[0]), shorter, angle


def _is_bare_number(text: str) -> bool:
    """True for a position written as a number with no unit or separator."""
    return _parses_as(float, text)


# Position columns. ``Ra``/``Dec`` take any form the reader knows; the others
# are plain numbers: DP3's parts (``SkymodelToSourceDB.cc`` ``fillKnown``,
# ``string2pos``) ``RaH``/``RaD`` hours or degrees, ``RaM`` minutes and ``RaS``
# seconds (``DecH``/``DecD``/``DecM``/``DecS`` the same), and OSKAR's
# ``ra_deg``/``dec_deg`` (``oskar_sky_column_type_from_name``). ``RaD`` and
# ``DecD`` are degrees in both readers. Names are compared in lower case, as
# both readers do.
_POSITION_COLUMNS = {
    "ra": ("ra", ("rah", "rad", "ram", "ras"), "ra_deg"),
    "dec": ("dec", ("dech", "decd", "decm", "decs"), "dec_deg"),
}


def _check_position_columns(columns: list[str], fixed: Mapping[str, str]) -> None:
    """Refuse a format that does not give each coordinate exactly once.

    DP3 refuses ``Ra`` together with any of ``RaH``/``RaD``/``RaM``/``RaS``,
    and ``RaH`` with ``RaD`` (``checkRaDec``); it does not read ``ra_deg``.
    OSKAR refuses a format with more than one right-ascension column ("need
    one RA and one Dec column"), so it also refuses ``RaD`` with ``ra_deg``,
    which DP3 does not, and DP3's ``RaH, RaM, RaS``, which DP3 reads and
    RadioSim reads as DP3 does. Both refuse a format with none. The same
    holds for ``Dec``.
    """
    present = {c.lower() for c in columns} | set(fixed)
    for label, (main, parts, oskar) in _POSITION_COLUMNS.items():
        coordinate = "right ascension" if label == "ra" else "declination"
        whole = [name for name in (main, oskar, *parts[:2]) if name in present]
        minutes_seconds = [name for name in parts[2:] if name in present]
        if len(whole) > 1:
            readers = (
                "DP3 and OSKAR both refuse"
                if len([name for name in whole if name != oskar]) > 1
                else f"OSKAR refuses (DP3 does not read {oskar})"
            )
            raise ValueError(
                f"the format gives the {coordinate} in more than one column "
                f"({', '.join(whole)}). {readers} such a format, so keep one."
            )
        if minutes_seconds and whole and whole[0] in (main, oskar):
            raise ValueError(
                f"the format gives {', '.join(minutes_seconds)} with {whole[0]}. "
                f"DP3 adds minute and second columns only to {parts[0]} or "
                f"{parts[1]}, so remove one."
            )
        if not whole and not minutes_seconds:
            raise ValueError(
                f"the format has no {coordinate} column ({main}, {oskar} or "
                f"{', '.join(parts)}). DP3 and OSKAR both refuse a file without "
                "one."
            )


def _position_part(get: _FieldGetter, name: str) -> float | None:
    """Read one numeric position column, or ``None`` when it is empty."""
    text = get(name, "")
    if not text:
        return None
    if not _is_bare_number(text):
        raise ValueError(
            f"{name}={text} is not a plain number. The degree, hour, minute and "
            "second position columns hold numbers only."
        )
    return float(text)


def _parse_position(
    get: _FieldGetter,
    col_lower: list[str],
    fixed: Mapping[str, str],
    label: str,
    *,
    conventions: _BbsConventions,
    dp3_rules: bool,
    row_removed: bool,
) -> float:
    """Return a row's right ascension or declination in degrees.

    ``label`` is ``"ra"`` or ``"dec"``. A bare number in ``Ra``/``Dec`` is read
    in the stated ``plain_angle_unit`` in a file read with DP3's rules, and in
    degrees in OSKAR's numeric layout. ``row_removed`` marks a row the flux
    limit removes, which needs no ``plain_angle_unit``.
    """
    main, parts, oskar = _POSITION_COLUMNS[label]
    present = set(col_lower) | set(fixed)
    title = label.capitalize()
    if main in present:
        text = get(main, "")
        if not text:
            # An empty field reads as 0, as OSKAR reads it (DP3 takes 1e-9 rad).
            return 0.0
        if dp3_rules and _is_bare_number(text):
            unit = conventions.require(
                "plain_angle_unit",
                f"{title}={text} is a bare number, which readers take in different "
                "units (OSKAR reads radians).",
                row_removed=row_removed,
            )
            value = float(text)
            return float(np.degrees(value)) if unit == "rad" else value
        return _parse_bbs_ra(text) if label == "ra" else _parse_bbs_dec(text)
    if oskar in present:
        value = _position_part(get, oskar)
        if value is None:
            raise ValueError(f"{oskar} is empty.")
        return value
    # DP3 string2pos: hours or degrees, then minutes and seconds added away
    # from zero by the sign of the first part, then hours times 15.
    hours = _position_part(get, parts[0]) if parts[0] in present else None
    degrees = _position_part(get, parts[1]) if parts[1] in present else None
    minutes = _position_part(get, parts[2]) if parts[2] in present else None
    seconds = _position_part(get, parts[3]) if parts[3] in present else None
    if hours is None and degrees is None and minutes is None and seconds is None:
        raise ValueError(
            f"every {title} column ({', '.join(p for p in parts if p in present)}) "
            "is empty."
        )
    value = hours if hours is not None else (degrees if degrees is not None else 0.0)
    fraction = (minutes or 0.0) + (seconds or 0.0) / 60.0
    value = value - fraction / 60.0 if value < 0 else value + fraction / 60.0
    if parts[0] in present:
        value *= 15.0
    return value


def _unquote(value: str) -> str:
    """Remove one pair of matching quotes around a value (DP3 ``unquote``)."""
    if len(value) > 1 and value[0] == value[-1] and value[0] in "'\"":
        return value[1:-1]
    return value


def _tokenize_data_line(line: str, separator: str | None = None) -> list[str]:
    """Split a BBS data line into its column fields.

    ``separator`` is ``","`` or ``" "``; ``None`` takes ``","`` when the line
    has a comma outside quotes, else blanks. Separators inside square brackets
    (arrays such as ``[-0.7,-0.05]``) or inside quotes do not split, and one
    pair of quotes around a field is removed, as DP3 (``nextValue``,
    ``unquote``) and OSKAR (``split_tokens``) read rows.
    """
    if separator is None:
        separator = "," if "," in _outside_quotes(line) else " "
    fields: list[str] = []
    current = ""
    depth = 0
    quote = ""
    for ch in line:
        if quote:
            current += ch
            if ch == quote:
                quote = ""
            continue
        if ch in "'\"":
            quote = ch
        elif ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
        split = (ch == "," if separator == "," else ch.isspace()) and depth == 0
        if split and not quote:
            fields.append(current)
            current = ""
        else:
            current += ch
    if quote:
        raise ValueError(f"the row has an unclosed {quote} quote.")
    fields.append(current)
    if separator == " ":
        fields = [field for field in fields if field.strip()]
    return [_unquote(field.strip()) for field in fields]


def _outside_quotes(line: str) -> str:
    """The line with every quoted part removed."""
    return re.sub(r"'[^']*'|\"[^\"]*\"", "", line)


class _FieldGetter(Protocol):
    """A row's case-insensitive ``get(col_name, default)`` field accessor."""

    def __call__(
        self, col_name: str, default: str = "0", *, strip: bool = True
    ) -> str: ...


def _make_field_getter(
    columns: list[str],
    fields: list[str],
    defaults: dict[str, str],
) -> _FieldGetter:
    """Build a case-insensitive ``get(col_name, default)`` accessor for a row.

    Resolves a value from the row's ``fields`` by column name, falling back to
    the header ``defaults`` and then the supplied literal default.
    """
    col_lower = [c.lower() for c in columns]

    def get(col_name: str, default: str = "0", *, strip: bool = True) -> str:
        # ``strip=False`` returns the field as DP3 reads it: without its outer
        # blanks and one pair of quotes, but with blanks inside the quotes.
        cn = col_name.lower()
        if cn in col_lower:
            idx = col_lower.index(cn)
            field = fields[idx] if idx < len(fields) else ""
            if field and not strip:
                return field
            if field.strip():
                return field.strip()
        return defaults.get(cn, default)

    return get


@dataclass(frozen=True)
class _BbsRow:
    """A single parsed BBS component row."""

    ra_deg: float
    dec_deg: float
    flux: float
    spectral_coeffs: list[float]
    stokes_q: float
    stokes_u: float
    stokes_v: float
    rotation_measure: float
    ref_freq: float
    major_arcsec: float
    minor_arcsec: float
    pa_deg: float
    source_name: str
    logarithmic_si: bool
    # Q, U and V stay fixed in Jy (DP3, on a row without a rotation measure).
    fixed_polarization: bool = False


# Skip-reason sentinels returned by ``_parse_bbs_row`` alongside ``None``.
_SKIP_PATCH = "patch"
_SKIP_SHAPELET = "shapelet"
_SKIP_NONPOSITIVE = "nonpositive"
_SKIP_NONFINITE = "nonfinite"
_SKIP_BELOW_FLUX_LIMIT = "below_flux_limit"


def _parse_orientation_is_absolute(value: str) -> bool:
    """Parse one ``OrientationIsAbsolute`` value as DP3's ``strToBool`` does.

    OSKAR does not read the column. Any first character DP3 refuses is refused.
    """
    first = value[:1].lower()
    if first in ("t", "y", "1"):
        return True
    if first in ("f", "n", "0"):
        return False
    raise ValueError(
        f"OrientationIsAbsolute={value!r} starts with neither a true letter (t, y, "
        "1) nor a false one (f, n, 0), in either case. DP3 refuses such a value."
    )


def _parse_logarithmic_si(value: str) -> bool:
    """Parse one ``LogarithmicSI`` value by its first character.

    DP3 (``strToBool``, ``common/StringTools.cc:77-88``) reads ``t``, ``T``,
    ``1``, ``y``, ``Y`` as true and ``f``, ``F``, ``0``, ``n``, ``N`` as false,
    whatever follows (so ``tru`` is true), and refuses any other first
    character. OSKAR (``oskar_sky_load_named_columns``) reads ``f``, ``n``, ``0``
    in either case as false and anything else as true. Both trim the field and
    remove one pair of quotes first, but not the blanks inside the quotes, so
    ``' t'`` starts with a blank; both read an empty field as the format
    default, else true, and the caller passes that default. Where they differ,
    a first character that is neither (a blank included), DP3's refusal is
    followed.
    """
    first = value[:1].lower()
    if first in ("t", "y", "1"):
        return True
    if first in ("f", "n", "0"):
        return False
    raise ValueError(
        f"LogarithmicSI={value!r} starts with neither a true letter (t, y, 1) nor "
        "a false one (f, n, 0), in either case. DP3 refuses such a value and "
        "OSKAR reads it as true; it is refused."
    )


@dataclass(frozen=True)
class _BbsPolarizationFields:
    """A row's polarization fields as text; ``""`` means the field is not given.

    "Not given" is DP3's notion: the row value is empty and the format line
    supplies no default for it.
    """

    q: str
    u: str
    rotation_measure: str
    polarized_fraction: str
    polarization_angle: str
    reference_wavelength: str


def _read_bbs_polarization_fields(
    get: _FieldGetter,
    *,
    source_name: str,
    ref_freq: float,
    has_spectral_terms: bool,
) -> _BbsPolarizationFields:
    """Read and validate a row's polarization fields with DP3's rules.

    The accepted and rejected combinations are those of DP3's makesourcedb,
    ``parmdb/SkymodelToSourceDB.cc`` ``process`` (lines 820-851) and
    ``calcRMParam`` (lines 720-722), with one exception: a RotationMeasure
    with ``Q = 0`` and ``U = 0`` needs no reference frequency or wavelength,
    which DP3 asks for. Every rejection raises ``ValueError`` naming the
    source and the fields.
    """
    fields = _BbsPolarizationFields(
        q=get("q", ""),
        u=get("u", ""),
        rotation_measure=get("rotationmeasure", ""),
        polarized_fraction=get("polarizedfraction", ""),
        polarization_angle=get("polarizationangle", ""),
        reference_wavelength=get("referencewavelength", ""),
    )
    label = f"BBS source {source_name!r}"
    if not fields.rotation_measure:
        given = [
            name
            for name, value in (
                ("PolarizedFraction", fields.polarized_fraction),
                ("PolarizationAngle", fields.polarization_angle),
                ("ReferenceWavelength", fields.reference_wavelength),
            )
            if value
        ]
        if given:
            raise ValueError(
                f"{label}: {', '.join(given)} given without RotationMeasure. "
                "PolarizedFraction, PolarizationAngle and ReferenceWavelength "
                "are only valid with a RotationMeasure (as in DP3); give Q and U "
                "for a source without one."
            )
        return fields

    if fields.q or fields.u:
        if not fields.q or not fields.u:
            missing = "U" if fields.q else "Q"
            raise ValueError(
                f"{label}: RotationMeasure with only one of Q and U ({missing} is "
                "empty). Give both Q and U, or PolarizedFraction and "
                "PolarizationAngle."
            )
        if fields.polarized_fraction or fields.polarization_angle:
            raise ValueError(
                f"{label}: RotationMeasure with both Q/U and "
                "PolarizedFraction/PolarizationAngle. Give one pair, not both."
            )
        # DP3 refuses this row whatever Q and U hold (SkymodelToSourceDB.cc
        # :826-835). A rotation measure turns only a nonzero Q or U, so a row
        # whose Q and U are 0 needs no reference, as in PointSourceData.
        rotates = float(fields.q) != 0 or float(fields.u) != 0
        if rotates and not fields.reference_wavelength and ref_freq <= 0:
            raise ValueError(
                f"{label}: RotationMeasure with a nonzero Q or U needs a "
                "ReferenceFrequency or a ReferenceWavelength (the wavelength at "
                "which Q and U are given)."
            )
        if (
            fields.reference_wavelength
            and has_spectral_terms
            and float(fields.reference_wavelength) <= 0
        ):
            raise ValueError(
                f"{label}: ReferenceWavelength={fields.reference_wavelength} is not "
                "positive, but a SpectralIndex is given, so Stokes I at the "
                "reference wavelength is undefined."
            )
        return fields

    if not fields.polarized_fraction or not fields.polarization_angle:
        missing = [
            name
            for name, value in (
                ("PolarizedFraction", fields.polarized_fraction),
                ("PolarizationAngle", fields.polarization_angle),
            )
            if not value
        ]
        raise ValueError(
            f"{label}: RotationMeasure without Q/U needs both PolarizedFraction and "
            f"PolarizationAngle; {' and '.join(missing)} "
            f"{'is' if len(missing) == 1 else 'are'} empty."
        )
    if fields.reference_wavelength and float(fields.reference_wavelength) != 0:
        raise ValueError(
            f"{label}: PolarizationAngle with ReferenceWavelength="
            f"{fields.reference_wavelength}. PolarizationAngle is the angle at "
            "wavelength 0, so ReferenceWavelength must be empty or 0; give Q and U "
            "for a polarization referenced to another wavelength."
        )
    return fields


def _bbs_stokes_qu_at_reference(
    fields: _BbsPolarizationFields,
    *,
    source_name: str,
    stokes_i: float,
    spectral_terms: list[float],
    ref_freq: float,
) -> tuple[float, float, float]:
    """Return ``(Q, U, RM)`` with Q and U at ``ref_freq`` for a validated row.

    See the module docstring for the convention. A row without a
    RotationMeasure, and a row with Q/U and no ReferenceWavelength, keep Q and
    U exactly as written: those are already the values at ``ref_freq``.
    """
    if not fields.rotation_measure:
        return float(fields.q or "0"), float(fields.u or "0"), 0.0
    rotation_measure = float(fields.rotation_measure)
    if fields.q and not fields.reference_wavelength:
        return float(fields.q), float(fields.u), rotation_measure

    # A fraction of 0, or Q = U = 0 on a row with a Stokes I, has no angle to
    # reference: Q and U are 0 at every frequency and need no ReferenceFrequency.
    unpolarized = (
        float(fields.q) == 0 and float(fields.u) == 0 and stokes_i != 0
        if fields.q
        else float(fields.polarized_fraction) == 0
    )
    label = f"BBS source {source_name!r}"
    rotates = rotation_measure != 0 and not unpolarized
    if ref_freq <= 0 and (rotates or spectral_terms):
        needs = (
            f"RotationMeasure={fields.rotation_measure}"
            if rotates
            else "SpectralIndex with a RotationMeasure"
        )
        raise ValueError(
            f"{label}: {needs} needs a positive ReferenceFrequency. RadioSim "
            "stores Q and U at the reference frequency and applies the rotation "
            "and spectrum from there; this row has none."
        )

    if unpolarized:
        return 0.0, 0.0, rotation_measure

    c_light = float(C_LIGHT)
    if fields.q:
        # DP3 calcRMParam (SkymodelToSourceDB.cc:710-744): the fraction is taken
        # against I at c / lambda_ref from the logarithmic polynomial, for both
        # LogarithmicSI values, and the angle is moved to lambda = 0.
        q_ref = float(fields.q)
        u_ref = float(fields.u)
        lambda_ref = float(fields.reference_wavelength)
        spectral_factor = 1.0
        if spectral_terms:
            ratio = (c_light / lambda_ref) / ref_freq
            if ratio == 0:
                raise ValueError(
                    f"{label}: ReferenceWavelength={fields.reference_wavelength} "
                    f"with ReferenceFrequency={ref_freq:g} gives a frequency ratio "
                    "c / ReferenceWavelength / ReferenceFrequency that underflows "
                    "to 0, so the SpectralIndex cannot give Stokes I at the "
                    "ReferenceWavelength."
                )
            exponent = 0.0
            power = 1.0
            for coefficient in spectral_terms:
                exponent += power * coefficient
                power *= math.log10(ratio)
            try:
                spectral_factor = math.pow(ratio, exponent)
            except OverflowError:
                raise ValueError(
                    f"{label}: Stokes I at the ReferenceWavelength is beyond the "
                    f"floating-point range: the SpectralIndex {spectral_terms} "
                    f"raises the frequency ratio {ratio:g} (c / "
                    f"ReferenceWavelength={fields.reference_wavelength} / "
                    f"ReferenceFrequency={ref_freq:g}) to the power {exponent:g}."
                ) from None
        stokes_i_ref = stokes_i * spectral_factor
        if stokes_i_ref == 0:
            raise ValueError(
                f"{label}: Stokes I is 0 at the ReferenceWavelength, so the polarized "
                "fraction of the given Q/U is undefined."
            )
        polarized_fraction = math.sqrt(q_ref * q_ref + u_ref * u_ref) / stokes_i_ref
        unwrapped_angle = (
            0.5 * math.atan2(u_ref, q_ref) - lambda_ref * lambda_ref * rotation_measure
        )
        if math.isinf(unwrapped_angle):
            raise ValueError(
                f"{label}: ReferenceWavelength={fields.reference_wavelength} "
                f"squared times RotationMeasure={fields.rotation_measure} is beyond "
                "the floating-point range, so the polarization angle at wavelength "
                "0 is undefined."
            )
        angle_at_zero = math.fmod(unwrapped_angle, math.pi)
        if angle_at_zero < 0:
            angle_at_zero += math.pi
    else:
        polarized_fraction = float(fields.polarized_fraction)
        # Radians at lambda = 0 (DP3 base/PointSource.cc:89-95).
        angle_at_zero = float(fields.polarization_angle)

    if polarized_fraction != 0 and stokes_i == 0:
        raise ValueError(
            f"{label}: polarized source with Stokes I = 0 at ReferenceFrequency. "
            "RadioSim stores Q and U at the reference frequency as a fraction of "
            "I there, so this row cannot be represented."
        )
    angle_at_reference = angle_at_zero
    if rotation_measure != 0:
        lambda0 = c_light / ref_freq
        angle_at_reference = angle_at_zero + rotation_measure * lambda0 * lambda0
    if math.isinf(2.0 * angle_at_reference):
        terms = [
            f"the angle at wavelength 0 ({angle_at_zero:g} rad)"
            if fields.q
            else f"PolarizationAngle={fields.polarization_angle}"
        ]
        if rotation_measure != 0:
            terms.append(
                f"RotationMeasure={fields.rotation_measure} times "
                f"(c / ReferenceFrequency)**2 with ReferenceFrequency={ref_freq:g}"
            )
        raise ValueError(
            f"{label}: the polarization angle at the ReferenceFrequency "
            f"({' plus '.join(terms)}) is beyond the floating-point range, so Q "
            "and U there are undefined."
        )
    polarized_flux = stokes_i * polarized_fraction
    return (
        polarized_flux * math.cos(2.0 * angle_at_reference),
        polarized_flux * math.sin(2.0 * angle_at_reference),
        rotation_measure,
    )


def _stokes_i_gap(col_lower: list[str], fields: list[str]) -> str:
    """Name how a row lacks its Stokes I value: ``column``, ``short`` or ``empty``."""
    if "i" not in col_lower:
        return "column"
    if col_lower.index("i") >= len(fields):
        return "short"
    return "empty"


_STOKES_I_GAP_TEXT = {
    "column": "the format has no Stokes I column and no default for it.",
    "short": "the row ends before its Stokes I field, and there is no default.",
    "empty": "Stokes I is empty.",
}


def _empty_stokes_i_value(
    gap: str,
    source_name: str,
    *,
    conventions: _BbsConventions,
    dp3_default_layout: bool,
    row_removed: bool,
) -> str:
    """Return the Stokes I text a stated convention gives a row without one.

    DP3 reads an empty or absent I as 1 Jy (``SkymodelToSourceDB.cc:797``).
    OSKAR reads an empty one as 0 Jy, and refuses a file without a Stokes I
    column and a row with fewer fields than the format
    (``oskar_sky_load_named_columns``); WSClean reads an empty one as 0 Jy.
    ``row_removed`` marks a row the flux limit removes in every reading, which
    needs no ``empty_field_convention``.
    """
    label = f"BBS source {source_name!r}: {_STOKES_I_GAP_TEXT[gap]}"
    readers = (
        "DP3 reads it as 1 Jy; OSKAR reads a file without a format line in its "
        "numeric layout, and WSClean needs a format line."
        if dp3_default_layout
        else "DP3 reads it as 1 Jy; OSKAR and WSClean read an empty field as 0 Jy, "
        "and OSKAR refuses a file without the column or a row without the field."
    )
    convention = conventions.require(
        "empty_field_convention", f"{label} {readers}", row_removed=row_removed
    )
    if convention == "dp3":
        return "1"
    if gap != "empty":
        why = (
            "OSKAR reads a file without a format line in its numeric layout, so "
            "it has no reading of this row."
            if dp3_default_layout
            else "as OSKAR refuses a file without a Stokes I column and a row "
            "with fewer fields than its format."
        )
        raise ValueError(
            f"{label} Under empty_field_convention='oskar' this is refused; {why}"
        )
    return "0"


def _require_bbs_reference_frequency(
    *,
    source_name: str,
    ref_freq: float,
    spectral_terms: list[float],
    rotation_measure: float,
    stokes_q: float,
    stokes_u: float,
    has_format_line: bool,
) -> None:
    """Refuse a row whose spectrum needs a reference frequency it lacks.

    The same rule as :class:`~..containers.point.PointSourceData`, checked per
    row so the caller can name the file and line: a nonzero spectral term, or
    a nonzero rotation measure on a row with a nonzero Q or U, needs a positive
    finite ReferenceFrequency. A rotation measure on a row whose Q and U are 0
    rotates nothing and needs none. A NaN value counts as nonzero.
    """
    if math.isfinite(ref_freq) and ref_freq > 0:
        return
    needs: list[str] = []
    if any(term != 0 for term in spectral_terms):
        needs.append(f"SpectralIndex {spectral_terms}")
    if rotation_measure != 0 and (stokes_q != 0 or stokes_u != 0):
        needs.append(f"RotationMeasure={rotation_measure:g} with a nonzero Q or U")
    if not needs:
        return
    where = (
        "Give the row a ReferenceFrequency, or the Format line a default one."
        if has_format_line
        else "In the numeric layout of a file without a format line the "
        "seventh column is the ReferenceFrequency."
    )
    raise ValueError(
        f"BBS source {source_name!r}: {' and '.join(needs)} needs a positive "
        f"ReferenceFrequency, and the row has {ref_freq:g} Hz. {where}"
    )


def _polarization_is_fixed(
    *,
    source_name: str,
    spectral_terms: list[float],
    stokes: tuple[float, float, float],
    conventions: _BbsConventions,
    row_removed: bool,
) -> bool:
    """Return whether a row without a rotation measure keeps Q, U and V fixed.

    On a row without a ``RotationMeasure`` field DP3 keeps Q, U and V at their
    reference values in Jy (``base/PointSource.cc`` ``PointSource::stokes``);
    OSKAR scales them by ``I(nu) / I(nu0)``
    (``define_sky_scale_flux_with_frequency.h``). The two readings differ only
    on a row with a spectral slope and a nonzero Q, U or V, so only that row
    needs ``polarization_spectrum``, unless the flux limit removes it
    (``row_removed``).
    """
    if not any(term != 0 for term in spectral_terms):
        return False
    if not any(value != 0 for value in stokes):
        return False
    convention = conventions.require(
        "polarization_spectrum",
        f"BBS source {source_name!r}: a spectral slope with Q, U or V and no "
        "RotationMeasure. DP3 keeps Q, U and V fixed in Jy "
        "(PointSource::stokes); OSKAR scales them with Stokes I.",
        row_removed=row_removed,
    )
    return convention == "fixed"


def _below_flux_limit(flux: float, flux_limit: float) -> bool:
    """True for a Stokes I the flux limit removes.

    The same test as the mask in ``_build_bbs_sky``, on the same float64
    values: a positive ``flux_limit`` keeps ``flux >= flux_limit``.
    """
    return flux_limit > 0 and not flux >= flux_limit


def _parse_bbs_row(
    columns: list[str],
    fields: list[str],
    defaults: dict[str, str],
    *,
    ref_freq_from_header: float,
    has_format_line: bool,
    dp3_default_layout: bool,
    fixed: Mapping[str, str],
    conventions: _BbsConventions,
    flux_limit: float,
) -> tuple[_BbsRow | None, str | None]:
    """Parse one tokenized BBS data row.

    ``has_format_line`` selects DP3's polarization rules (see the module
    docstring); ``False`` is the legacy fixed-column layout, whose Q/U are
    read at ``nu0``. ``fixed`` holds the format line's fixed values, already
    placed in ``fields``.

    Returns ``(row, None)`` for a kept component, or ``(None, reason)`` for a
    skipped one, where *reason* is one of ``_SKIP_PATCH`` (patch definition
    with empty Name and Type), ``_SKIP_SHAPELET`` (unsupported SHAPELET),
    ``_SKIP_NONPOSITIVE`` (non-positive / non-finite Stokes I on a
    logarithmic row), ``_SKIP_NONFINITE`` (non-finite Stokes I on an
    ordinary-polynomial row, whose negative or zero reference flux is kept) or
    ``_SKIP_BELOW_FLUX_LIMIT`` (a Stokes I that ``flux_limit`` removes). A row
    the flux limit removes is checked like any other, but needs no stated
    convention.
    """
    get = _make_field_getter(columns, fields, defaults)
    col_lower = [c.lower() for c in columns]

    # Patch definition (empty Name and Type) -> skip.
    if "name" in col_lower and "type" in col_lower:
        name_idx = col_lower.index("name")
        type_idx = col_lower.index("type")
        name_val = fields[name_idx] if name_idx < len(fields) else ""
        type_val = fields[type_idx] if type_idx < len(fields) else ""
        if "type" in fixed:
            # A fixed Type says nothing about one row: as in DP3, a row without
            # a Name is a patch definition and must name its patch
            # (SkymodelToSourceDB.cc:895-898).
            type_val = ""
            if not name_val.strip() and not get("patch", ""):
                raise ValueError("the row has neither a Name nor a Patch.")
        if not name_val.strip() and not type_val.strip():
            return None, _SKIP_PATCH

    source_name = get("name", "").strip()
    src_ref_freq = float(
        get(
            "referencefrequency",
            str(ref_freq_from_header) if ref_freq_from_header > 0 else "0",
        )
    )
    # Spectral index (bracket array or single value), as written in the file.
    si_str = get("spectralindex", "[]").strip("[]")
    si_coeffs = [float(x) for x in si_str.split(",") if x.strip()] if si_str else []
    # DP3 rejects a bad polarization combination whatever else the source row
    # holds, so the fields are checked before any source is skipped.
    polarization_fields = (
        _read_bbs_polarization_fields(
            get,
            source_name=source_name,
            ref_freq=src_ref_freq,
            has_spectral_terms=bool(si_coeffs),
        )
        if has_format_line
        else None
    )

    src_type = get("type", "POINT").upper()
    if src_type == "SHAPELET":
        logger.warning("Skipping SHAPELET source (not supported)")
        return None, _SKIP_SHAPELET

    # A row without a LogarithmicSI value takes the format default, and with
    # neither the makesourcedb/DP3 default ``true``.
    logarithmic_si = _parse_logarithmic_si(get("logarithmicsi", "true", strip=False))

    stokes_i_text = get("i", "")
    if not stokes_i_text:
        if not has_format_line:
            raise ValueError(
                "the row has no Stokes I value, the third column of OSKAR's "
                "numeric layout."
            )
        gap = _stokes_i_gap(col_lower, fields)
        # An empty field is 1 Jy in DP3 and 0 Jy in OSKAR; a limit above both
        # removes the row in either reading. OSKAR refuses the other gaps, so
        # they still need the convention.
        stokes_i_text = _empty_stokes_i_value(
            gap,
            source_name,
            conventions=conventions,
            dp3_default_layout=dp3_default_layout,
            row_removed=gap == "empty"
            and _below_flux_limit(1.0, flux_limit)
            and _below_flux_limit(0.0, flux_limit),
        )
    stokes_i = float(stokes_i_text)
    if logarithmic_si:
        if not np.isfinite(stokes_i) or stokes_i <= 0:
            # Non-positive / non-finite Stokes I on a log10-polynomial row is
            # dropped (log10 S is undefined for S <= 0); the caller counts and
            # reports these.
            return None, _SKIP_NONPOSITIVE
    elif not np.isfinite(stokes_i):
        # An ordinary polynomial is linear in Jy: a negative or zero reference
        # flux (a CLEAN component) is a valid model and is kept. Only a
        # non-finite value is dropped.
        return None, _SKIP_NONFINITE
    # The flux limit removes the row before any convention is required; the
    # rest of the row is still checked.
    row_removed = _below_flux_limit(stokes_i, flux_limit)

    ra_deg = _parse_position(
        get,
        col_lower,
        fixed,
        "ra",
        conventions=conventions,
        dp3_rules=has_format_line,
        row_removed=row_removed,
    )
    dec_deg = _parse_position(
        get,
        col_lower,
        fixed,
        "dec",
        conventions=conventions,
        dp3_rules=has_format_line,
        row_removed=row_removed,
    )
    for coordinate, value in (("Ra", ra_deg), ("Dec", dec_deg)):
        if not math.isfinite(value):
            raise ValueError(
                f"BBS source {source_name!r}: {coordinate} is {value} deg, which is "
                "not a position. DP3 refuses it (SkymodelToSourceDB.cc, the RA and "
                "DEC bounds check)."
            )

    stokes_v = float(get("v", "0"))
    if polarization_fields is None:
        stokes_q = float(get("q", "0"))
        stokes_u = float(get("u", "0"))
        rm = float(get("rotationmeasure", "0"))
    else:
        stokes_q, stokes_u, rm = _bbs_stokes_qu_at_reference(
            polarization_fields,
            source_name=source_name,
            stokes_i=stokes_i,
            spectral_terms=si_coeffs,
            ref_freq=src_ref_freq,
        )

    if not si_coeffs:
        # An empty or missing SpectralIndex has no spectral terms, so the
        # spectrum is flat on every row, logarithmic or not, as DP3, OSKAR and
        # WSClean read it (DP3 PointSource::hasSpectralTerms).
        si_coeffs = [0.0]
    _require_bbs_reference_frequency(
        source_name=source_name,
        ref_freq=src_ref_freq,
        spectral_terms=si_coeffs,
        rotation_measure=rm,
        stokes_q=stokes_q,
        stokes_u=stokes_u,
        has_format_line=has_format_line,
    )
    fixed_polarization = (
        polarization_fields is not None
        and not polarization_fields.rotation_measure
        and _polarization_is_fixed(
            source_name=source_name,
            spectral_terms=si_coeffs,
            stokes=(stokes_q, stokes_u, stokes_v),
            conventions=conventions,
            row_removed=row_removed,
        )
    )

    # Gaussian morphology (with OSKAR-style aliases).
    major = float(get("majoraxis", "0"))
    minor = float(get("minoraxis", "0"))
    orientation = float(get("orientation", "0"))
    if major == 0:
        major = float(get("major_ax", "0"))
    if minor == 0:
        minor = float(get("minor_ax", "0"))
    if orientation == 0:
        orientation = float(get("positionangle", "0"))
    if src_type == "GAUSSIAN":
        missing = [
            label
            for label, names in (
                ("MajorAxis", ("majoraxis", "major_ax")),
                ("MinorAxis", ("minoraxis", "minor_ax")),
                ("Orientation", ("orientation", "positionangle")),
            )
            if not any(get(name, "") for name in names)
        ]
        # The orientation of a circular Gaussian has no effect.
        if missing == ["Orientation"] and major == minor:
            missing = []
        if missing:
            convention = conventions.require(
                "empty_field_convention",
                f"BBS source {source_name!r}: GAUSSIAN with empty or missing "
                f"{', '.join(missing)}. DP3 reads an empty or missing axis as "
                "1 arcsec and orientation as 1 deg (SkymodelToSourceDB.cc:887-889); "
                "OSKAR and WSClean read an empty one as 0.",
                row_removed=row_removed,
            )
            if convention == "dp3":
                major = 1.0 if "MajorAxis" in missing else major
                minor = 1.0 if "MinorAxis" in missing else minor
                orientation = 1.0 if "Orientation" in missing else orientation

    orientation_is_absolute = has_format_line and _parse_orientation_is_absolute(
        get("orientationisabsolute", "false", strip=False)
    )
    if has_format_line and not orientation_is_absolute and (major != 0 or minor != 0):
        shape_frame = conventions.require(
            "gaussian_shape_frame",
            f"BBS source {source_name!r}: a Gaussian shape without "
            "OrientationIsAbsolute true. DP3 measures it in the (l, m) plane of "
            "the phase centre (Simulator.cc:312-326); OSKAR does not read the "
            "column and measures it at the source.",
            row_removed=row_removed,
        )
        if shape_frame == "phase_center" and not row_removed:
            assert conventions.phase_center_deg is not None
            try:
                major, minor, orientation = _shape_at_source(
                    major,
                    minor,
                    orientation,
                    source_deg=(ra_deg, dec_deg),
                    phase_center_deg=conventions.phase_center_deg,
                )
            except ValueError as error:
                raise ValueError(f"BBS source {source_name!r}: {error}") from error

    if row_removed:
        return None, _SKIP_BELOW_FLUX_LIMIT
    row = _BbsRow(
        ra_deg=ra_deg,
        dec_deg=dec_deg,
        flux=stokes_i,
        spectral_coeffs=si_coeffs,
        stokes_q=stokes_q,
        stokes_u=stokes_u,
        stokes_v=stokes_v,
        rotation_measure=rm,
        ref_freq=src_ref_freq,
        major_arcsec=major,
        minor_arcsec=minor,
        pa_deg=orientation,
        source_name=source_name,
        logarithmic_si=logarithmic_si,
        fixed_polarization=fixed_polarization,
    )
    return row, None


@dataclass(frozen=True)
class _BbsParsedSources:
    ref_freq_from_header: float
    ra_deg: np.ndarray
    dec_deg: np.ndarray
    flux: np.ndarray
    spectral_index: np.ndarray
    stokes_q: np.ndarray
    stokes_u: np.ndarray
    stokes_v: np.ndarray
    rotation_measure: np.ndarray
    ref_freq: np.ndarray
    major_arcsec: np.ndarray
    minor_arcsec: np.ndarray
    pa_deg: np.ndarray
    spectral_coeffs: list[list[float]]
    source_name: np.ndarray | None
    has_gaussian: bool
    has_spectral_coeffs: bool
    # True where the row's SpectralIndex is an ordinary polynomial
    # (LogarithmicSI=false).
    ordinary_polynomial: np.ndarray
    # True where the row's Q, U and V stay fixed in Jy (DP3, no rotation measure).
    fixed_polarization: np.ndarray
    # The file line of each kept row, for messages raised after the row loop.
    line_number: np.ndarray
    # The stated conventions the file needed, by name.
    conventions: _BbsConventions


# ============================================================================
# BBS Loader and Writer (standalone functions)
# ============================================================================


def _header_reference_frequency(layout: _BbsFormat) -> float:
    """Return the format line's ``ReferenceFrequency`` value, or 0."""
    name = "referencefrequency"
    return float(layout.fixed.get(name, layout.defaults.get(name, "0")))


def _check_zero_reference_polarization(
    row: _BbsRow, *, flux_limit: float, flux_dtype: DTypeLike
) -> None:
    """Reject a kept ordinary-polynomial row whose stored Stokes I is 0 under Q/U/V.

    ``PointSourceData`` refuses such a source, but only once the model is
    built, after every row is read. Checking here names the row. A row the
    flux limit removes is not checked, and the values are compared as stored,
    in ``flux_dtype``, so the check refuses exactly the rows the model would.
    """
    if row.logarithmic_si or (flux_limit > 0 and not row.flux >= flux_limit):
        return
    # Fixed polarization does not depend on Stokes I (PointSourceData's rule).
    if row.fixed_polarization:
        return
    with np.errstate(over="ignore", under="ignore"):
        stored = np.asarray(
            [row.flux, row.stokes_q, row.stokes_u, row.stokes_v], dtype=np.float64
        ).astype(flux_dtype)
    if stored[0] != 0 or not np.any(stored[1:] != 0):
        return
    stokes_i = (
        "Stokes I = 0"
        if row.flux == 0
        else f"Stokes I = {row.flux:g}, which is 0 in the {np.dtype(flux_dtype)} "
        "flux precision,"
    )
    raise ValueError(
        f"BBS source {row.source_name!r}: an ordinary-polynomial row "
        f"(LogarithmicSI=false) with {stokes_i} cannot carry Q, U or V (Q = "
        f"{row.stokes_q:g}, U = {row.stokes_u:g}, V = {row.stokes_v:g}): RadioSim "
        "scales polarization by S(nu) / I, which is undefined when I = 0."
    )


def _parse_bbs_lines(
    lines: Iterable[str],
    *,
    filename: str,
    flux_limit: float = 0.0,
    flux_dtype: DTypeLike = np.float64,
    conventions: _BbsConventions | None = None,
) -> _BbsParsedSources:
    if conventions is None:
        conventions = _BbsConventions(dict.fromkeys(_CONVENTION_CHOICES))
    layout: _BbsFormat | None = None
    format_comment: str | None = None
    ref_freq_from_header: float = 0.0
    has_format_line = False
    # A format line was read (not a layout taken from the first row).
    format_line_read = False

    ra_deg_list: list[float] = []
    dec_deg_list: list[float] = []
    flux_list: list[float] = []
    alpha_list: list[float] = []
    sq_list: list[float] = []
    su_list: list[float] = []
    sv_list: list[float] = []
    rm_list: list[float] = []
    ref_freq_list: list[float] = []
    major_list: list[float] = []
    minor_list: list[float] = []
    pa_list: list[float] = []
    sp_coeffs_list: list[list[float]] = []
    name_list: list[str] = []
    line_number_list: list[int] = []
    ordinary_list: list[bool] = []
    fixed_list: list[bool] = []
    has_gaussian = False
    has_spectral_coeffs = False
    n_dropped_nonpositive = 0
    n_dropped_nonfinite = 0
    # Rows the flux limit removes; they are not kept, so they shape nothing.
    n_below_flux_limit = 0
    # OSKAR numeric rows with fields after the twelfth, which OSKAR does not read.
    n_rows_past_twelve = 0

    for line_number, line in enumerate(lines, start=1):
        line = line.strip()
        if not line:
            continue

        try:
            # Detect format header
            if layout is None:
                if _is_format_line(line):
                    layout = _parse_format_header(line)
                    _check_position_columns(layout.columns, layout.fixed)
                    layout = _read_fixed_columns(layout, conventions)
                    ref_freq_from_header = _header_reference_frequency(layout)
                    has_format_line = True
                    format_line_read = True
                    continue
                if line.startswith("#"):
                    if format_comment is None and _FORMAT_COMMENT_RE.match(line):
                        format_comment = line
                    continue
                layout = _layout_from_first_row(line, format_comment)
                # DP3's default layout follows DP3's rules for its fields.
                has_format_line = layout is not _OSKAR_FIXED_LAYOUT

            if line.startswith("#"):
                continue

            fields = _tokenize_data_line(
                line, layout.separator if format_line_read else None
            )
            if layout is _DP3_DEFAULT_LAYOUT:
                _check_dp3_default_row(fields)
            if (
                format_line_read
                and conventions.stated("empty_field_convention") == "oskar"
            ):
                _check_oskar_row_length(fields, layout)
            columns = layout.columns
            if layout is _OSKAR_FIXED_LAYOUT:
                columns, fields, n_unread = _oskar_numeric_row(fields)
                if n_unread:
                    n_rows_past_twelve += 1
            row, skip_reason = _parse_bbs_row(
                columns,
                layout.place_fields(fields),
                layout.defaults,
                ref_freq_from_header=ref_freq_from_header,
                has_format_line=has_format_line,
                dp3_default_layout=layout is _DP3_DEFAULT_LAYOUT,
                fixed=layout.fixed,
                conventions=conventions,
                flux_limit=flux_limit,
            )
            if row is not None:
                _check_zero_reference_polarization(
                    row, flux_limit=flux_limit, flux_dtype=flux_dtype
                )
        except ValueError as error:
            raise ValueError(f"{filename}, line {line_number}: {error}") from error
        if row is None:
            if skip_reason == _SKIP_NONPOSITIVE:
                n_dropped_nonpositive += 1
            elif skip_reason == _SKIP_NONFINITE:
                n_dropped_nonfinite += 1
            elif skip_reason == _SKIP_BELOW_FLUX_LIMIT:
                n_below_flux_limit += 1
            continue

        ra_deg_list.append(row.ra_deg)
        dec_deg_list.append(row.dec_deg)
        flux_list.append(row.flux)
        if row.logarithmic_si:
            alpha_list.append(row.spectral_coeffs[0])
        else:
            # Display-only local slope d ln S / d ln nu = c_0 / I at nu0; the
            # ordinary polynomial itself drives every evaluation.
            alpha_list.append(
                row.spectral_coeffs[0] / row.flux if row.flux != 0 else 0.0
            )
        ordinary_list.append(not row.logarithmic_si)
        fixed_list.append(row.fixed_polarization)
        sq_list.append(row.stokes_q)
        su_list.append(row.stokes_u)
        sv_list.append(row.stokes_v)
        rm_list.append(row.rotation_measure)
        ref_freq_list.append(row.ref_freq)
        major_list.append(row.major_arcsec)
        minor_list.append(row.minor_arcsec)
        pa_list.append(row.pa_deg)
        name_list.append(row.source_name)
        line_number_list.append(line_number)

        if row.major_arcsec > 0:
            has_gaussian = True
        if len(row.spectral_coeffs) > 1 or not row.logarithmic_si:
            has_spectral_coeffs = True
        sp_coeffs_list.append(row.spectral_coeffs)

    if n_dropped_nonpositive:
        logger.warning(
            "%s: dropped %d LogarithmicSI=true component(s) with non-positive "
            "or non-finite Stokes I (log10 S is undefined for S <= 0).",
            filename,
            n_dropped_nonpositive,
        )
    if n_dropped_nonfinite:
        logger.warning(
            "%s: dropped %d LogarithmicSI=false component(s) with non-finite Stokes I.",
            filename,
            n_dropped_nonfinite,
        )
    if n_rows_past_twelve:
        logger.warning(
            "%s: %d row(s) of OSKAR's numeric layout have fields after the "
            "twelfth; they are not read, as OSKAR does not read them.",
            filename,
            n_rows_past_twelve,
        )
    if not flux_list and not n_below_flux_limit:
        logger.warning(f"No sources found in {filename}")
    conventions.check_all_used(filename)

    return _BbsParsedSources(
        ref_freq_from_header=ref_freq_from_header,
        ra_deg=np.array(ra_deg_list, dtype=np.float64),
        dec_deg=np.array(dec_deg_list, dtype=np.float64),
        flux=np.array(flux_list, dtype=np.float64),
        spectral_index=np.array(alpha_list, dtype=np.float64),
        stokes_q=np.array(sq_list, dtype=np.float64),
        stokes_u=np.array(su_list, dtype=np.float64),
        stokes_v=np.array(sv_list, dtype=np.float64),
        rotation_measure=np.array(rm_list, dtype=np.float64),
        ref_freq=np.array(ref_freq_list, dtype=np.float64),
        major_arcsec=np.array(major_list, dtype=np.float64),
        minor_arcsec=np.array(minor_list, dtype=np.float64),
        pa_deg=np.array(pa_list, dtype=np.float64),
        spectral_coeffs=sp_coeffs_list,
        source_name=np.array(name_list, dtype=str) if name_list else None,
        has_gaussian=has_gaussian,
        has_spectral_coeffs=has_spectral_coeffs,
        ordinary_polynomial=np.array(ordinary_list, dtype=bool),
        fixed_polarization=np.array(fixed_list, dtype=bool),
        line_number=np.array(line_number_list, dtype=np.int64),
        conventions=conventions,
    )


def _region_row_error(
    sky: SkyModel,
    region: SkyRegion,
    *,
    filename: str,
    line_numbers: np.ndarray,
) -> ValueError | None:
    """Name the first row whose stored position the region filter refuses.

    ``region.contains`` is called on one stored row at a time, so the row is
    found by the same check, in the same precision, as the one that failed.
    Returns ``None`` when no single row fails.
    """
    point = sky.point
    assert point is not None
    for index in range(point.n_sources):
        try:
            _ = region.contains(
                point.ra_rad[index : index + 1], point.dec_rad[index : index + 1]
            )
        except ValueError as row_error:
            names = None if point.metadata is None else point.metadata.source_name
            label = "" if names is None else f"BBS source {str(names[index])!r}: "
            return ValueError(
                f"{filename}, line {int(line_numbers[index])}: {label}the region "
                f"filter refuses the position Ra = "
                f"{float(np.rad2deg(point.ra_rad[index])):g} deg, Dec = "
                f"{float(np.rad2deg(point.dec_rad[index])):g} deg ({row_error})"
            )
    return None


def _build_bbs_sky(
    *,
    parsed: _BbsParsedSources,
    filename: str,
    flux_limit: float,
    region: SkyRegion | None,
    precision: PrecisionConfig,
    brightness_conversion: str,
    provenance: SkyProvenance | None,
) -> SkyModel:
    n_parsed = len(parsed.flux)
    ra_deg_arr = parsed.ra_deg
    dec_deg_arr = parsed.dec_deg
    flux_arr = parsed.flux
    alpha_arr = parsed.spectral_index
    sq_arr = parsed.stokes_q
    su_arr = parsed.stokes_u
    sv_arr = parsed.stokes_v
    rm_arr = parsed.rotation_measure
    ref_freq_arr = parsed.ref_freq
    major_arr = parsed.major_arcsec
    minor_arr = parsed.minor_arcsec
    pa_arr = parsed.pa_deg
    sp_coeffs_list = parsed.spectral_coeffs
    source_name_arr = parsed.source_name
    has_gaussian = parsed.has_gaussian
    has_spectral_coeffs = parsed.has_spectral_coeffs
    ordinary_arr = parsed.ordinary_polynomial
    fixed_arr = parsed.fixed_polarization
    line_number_arr = parsed.line_number

    # Apply flux limit as a vectorized mask
    if flux_limit > 0 and n_parsed > 0:
        mask = flux_arr >= flux_limit
        ra_deg_arr = ra_deg_arr[mask]
        dec_deg_arr = dec_deg_arr[mask]
        flux_arr = flux_arr[mask]
        alpha_arr = alpha_arr[mask]
        sq_arr = sq_arr[mask]
        su_arr = su_arr[mask]
        sv_arr = sv_arr[mask]
        rm_arr = rm_arr[mask]
        ref_freq_arr = ref_freq_arr[mask]
        major_arr = major_arr[mask]
        minor_arr = minor_arr[mask]
        pa_arr = pa_arr[mask]
        sp_coeffs_list = [sp_coeffs_list[int(i)] for i in np.flatnonzero(mask)]
        ordinary_arr = ordinary_arr[mask]
        fixed_arr = fixed_arr[mask]
        line_number_arr = line_number_arr[mask]
        if source_name_arr is not None:
            source_name_arr = source_name_arr[mask]

    # Build optional array fields (set to None if all zeros / not needed)
    rm_arr = rm_arr if np.any(rm_arr != 0) else None
    ref_freq_arr = ref_freq_arr if np.any(ref_freq_arr > 0) else None
    major_arr = major_arr if has_gaussian else None
    minor_arr = minor_arr if has_gaussian else None
    pa_arr = pa_arr if has_gaussian else None

    ordinary_mask = ordinary_arr if np.any(ordinary_arr) else None
    sp_coeffs_arr = None
    if has_spectral_coeffs and sp_coeffs_list:
        max_terms = max(len(c) for c in sp_coeffs_list)
        if ordinary_mask is not None:
            # Ordinary-polynomial payloads always carry >= 2 columns (zero
            # padding leaves every polynomial unchanged), so no power-law-only
            # consumer can mistake a one-term ordinary row for a power law.
            max_terms = max(max_terms, 2)
        if max_terms > 0:
            n = len(sp_coeffs_list)
            sp_coeffs_arr = np.zeros((n, max_terms), dtype=np.float64)
            for i, coeffs in enumerate(sp_coeffs_list):
                sp_coeffs_arr[i, : len(coeffs)] = coeffs

    from ..operations.factories import create_from_arrays

    sky = create_from_arrays(
        ra_rad=np.deg2rad(ra_deg_arr),
        dec_rad=np.deg2rad(dec_deg_arr),
        flux=flux_arr,
        spectral_index=alpha_arr,
        stokes_q=sq_arr,
        stokes_u=su_arr,
        stokes_v=sv_arr,
        rotation_measure=rm_arr,
        major_arcsec=major_arr,
        minor_arcsec=minor_arr,
        pa_deg=pa_arr,
        spectral_coeffs=sp_coeffs_arr,
        ordinary_polynomial_mask=ordinary_mask,
        fixed_polarization_mask=fixed_arr if np.any(fixed_arr) else None,
        ref_freq=ref_freq_arr,
        source_name=(
            source_name_arr
            if source_name_arr is not None and np.any(source_name_arr != "")
            else None
        ),
        source_id=(
            source_name_arr
            if source_name_arr is not None and np.any(source_name_arr != "")
            else None
        ),
        model_name=f"bbs:{os.path.basename(filename)}",
        brightness_conversion=brightness_conversion,
        precision=precision,
    )

    if parsed.ref_freq_from_header > 0:
        # The BBS fluxes are already defined at the header reference frequency;
        # record it as metadata rather than re-anchoring the flux.
        sky = sky.replace(reference_frequency=parsed.ref_freq_from_header)

    if region is not None:
        try:
            sky = sky.filter_region(region)
        except ValueError as error:
            row_error = _region_row_error(
                sky, region, filename=filename, line_numbers=line_number_arr
            )
            if row_error is None:
                raise
            raise row_error from error

    logger.info(f"Loaded {sky.n_point_sources} sources from BBS file {filename}")
    if provenance is not None:
        sky = sky.replace(provenance=provenance)
    stated = parsed.conventions.recorded(sky.model_name or f"bbs:{filename}")
    if stated:
        sky = sky.replace(
            provenance=sky.provenance.replace(
                reader_conventions=sky.provenance.reader_conventions + stated
            )
        )
    return sky


@loader_registry.register_loader(
    "bbs",
    config_section="bbs",
    use_flag="use_bbs",
    category="file",
    requires_file=True,
    network_services=(),
    config_fields=[
        "filename",
        "flux_limit",
        "plain_angle_unit",
        "empty_field_convention",
        "polarization_spectrum",
        "gaussian_shape_frame",
        "gaussian_phase_center_deg",
    ],
)
def load_bbs(
    filename: str | os.PathLike[str],
    *,
    flux_limit: float = 0.0,
    region: SkyRegion | None = None,
    precision: PrecisionConfig,
    brightness_conversion: str = "rayleigh-jeans",
    provenance: SkyProvenance | None = None,
    plain_angle_unit: Literal["rad", "deg"] | None = None,
    empty_field_convention: Literal["dp3", "oskar"] | None = None,
    polarization_spectrum: Literal["fixed", "follows_stokes_i"] | None = None,
    gaussian_shape_frame: Literal["source", "phase_center"] | None = None,
    gaussian_phase_center_deg: tuple[float, float] | None = None,
) -> SkyModel:
    """Load a sky model from BBS/DP3/WSClean format.

    Supports both BBS ``# (...) = format`` and WSClean ``Format = ...``
    header syntax.  POINT and GAUSSIAN source types are supported;
    SHAPELET sources are skipped with a warning.

    ``SpectralIndex`` is read according to ``LogarithmicSI`` (per row, else
    the format-line default, else ``true``): a log10 polynomial for ``true``
    and an ordinary polynomial in Jy for ``false``. See the module docstring.

    Parameters
    ----------
    filename : str or os.PathLike
        Path to the sky model file.
    flux_limit : float, default 0.0
        Minimum reference-frequency Stokes I in Jy. Any positive limit also
        removes negative ordinary-polynomial (CLEAN) components. A row it
        removes is still checked, but needs none of the options below.
    region : SkyRegion, optional
        Spatial filter.
    precision : PrecisionConfig
        Precision configuration.
    brightness_conversion : str, default ``"rayleigh-jeans"``
        Brightness conversion method: ``"planck"`` or ``"rayleigh-jeans"``.
    plain_angle_unit : {"rad", "deg"}, optional
        The unit of an ``Ra`` or ``Dec`` written as a bare number (no unit,
        no sexagesimal separators) in a file read with DP3's rules: one with
        a format line, or DP3's default layout. Required when the file has
        such a position, refused when it has none, and recorded in
        ``provenance.reader_conventions``. OSKAR's numeric layout is in
        degrees and does not use it.
    empty_field_convention : {"dp3", "oskar"}, optional
        How to read an empty or missing Stokes I, and an empty or missing
        Gaussian axis or orientation, in a file read with DP3's rules.
        ``"dp3"``: 1 Jy, 1 arcsec and 1 deg (DP3 ``SkymodelToSourceDB.cc``).
        ``"oskar"``: 0 (OSKAR and WSClean), and a format without a Stokes I
        column or a row with fewer fields than its format line is refused, as
        OSKAR refuses them, and a column with a fixed value takes a field of
        every row and has no default, as OSKAR reads it. Required when the
        file has such a field or a format column with a fixed value, refused
        when it has none, and recorded in ``provenance.reader_conventions``.
    polarization_spectrum : {"fixed", "follows_stokes_i"}, optional
        How Q, U and V follow frequency on a row with a spectral slope and no
        ``RotationMeasure`` field, in a file read with DP3's rules.
        ``"fixed"``: they keep their reference values in Jy (DP3
        ``PointSource::stokes``).
        ``"follows_stokes_i"``: they scale by ``I(nu) / I(nu0)`` (OSKAR, and
        RadioSim before this option). Required when a row needs it, refused
        when none does, and recorded in ``provenance.reader_conventions``.
        OSKAR's numeric layout follows Stokes I and does not use it.
    gaussian_shape_frame : {"source", "phase_center"}, optional
        Where the axes and orientation of a Gaussian are measured on a row
        that does not state ``OrientationIsAbsolute`` true, in a file read
        with DP3's rules. ``"source"``: in the tangent plane at the source
        (OSKAR, and RadioSim before this option). ``"phase_center"``: in the
        (l, m) plane of ``gaussian_phase_center_deg`` (DP3), converted to the
        source's plane at load. Required when a row needs it, refused when
        none does, and recorded in ``provenance.reader_conventions``.
    gaussian_phase_center_deg : (float, float), optional
        Right ascension and declination in degrees of the phase centre, in the
        frame of the file's positions. Required with
        ``gaussian_shape_frame="phase_center"`` and refused without it.
    """
    filename = os.fspath(filename)
    conventions = _BbsConventions(
        {
            "plain_angle_unit": plain_angle_unit,
            "empty_field_convention": empty_field_convention,
            "polarization_spectrum": polarization_spectrum,
            "gaussian_shape_frame": gaussian_shape_frame,
        },
        gaussian_phase_center_deg=gaussian_phase_center_deg,
    )
    try:
        source_file = open(filename)
    except OSError as e:
        raise OSError(f"Could not open BBS sky model file {filename!r}: {e}") from e

    with source_file as f:
        parsed = _parse_bbs_lines(
            f,
            filename=filename,
            flux_limit=flux_limit,
            flux_dtype=precision.sky_model.get_dtype("flux"),
            conventions=conventions,
        )

    return _build_bbs_sky(
        parsed=parsed,
        filename=filename,
        flux_limit=flux_limit,
        region=region,
        brightness_conversion=brightness_conversion,
        precision=precision,
        provenance=provenance,
    )


# Characters a name cannot hold: the reader splits a row on commas outside
# square brackets, and DP3 also gives quotes a meaning.
_NAME_FORBIDDEN = frozenset(",[]'\"\r\n")


def _is_writable_name(name: str) -> bool:
    """True when ``name`` reads back unchanged as a row's first field."""
    return (
        bool(name)
        and name == name.strip()
        and not name.startswith("#")
        # DP3 skips a row that looks like a format line.
        and re.match(r"format\s*=", name, re.IGNORECASE) is None
        and len(name.splitlines()) == 1
        and _NAME_FORBIDDEN.isdisjoint(name)
    )


def _number_text(value: float | np.floating, *, label: str) -> str:
    """Return the shortest text that reads back as exactly ``value``."""
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"write_bbs: {label} is {number}, which is not a number.")
    if number != value:
        raise ValueError(
            f"write_bbs: {label}={value!r} has no exact float64 value, and the text "
            "is read as float64."
        )
    return repr(number)


def _angle_text(angle_rad: float | np.floating, *, label: str) -> str:
    """Return ``<degrees>deg`` whose loaded radians are nearest ``angle_rad``.

    The loader converts the degrees with ``np.deg2rad``. Where some float64
    degree value converts to exactly ``angle_rad``, that one is written;
    otherwise the loaded angle differs by one unit in the last place.
    """
    target = float(angle_rad)
    if not math.isfinite(target):
        raise ValueError(f"write_bbs: {label} is {target}, which is not a number.")
    if target != angle_rad:
        raise ValueError(
            f"write_bbs: {label}={angle_rad!r} has no exact float64 value, and the "
            "text is read as float64."
        )
    start = float(np.rad2deg(target))
    candidates = [
        start,
        math.nextafter(start, math.inf),
        math.nextafter(start, -math.inf),
    ]
    best = min(candidates, key=lambda degrees: abs(float(np.deg2rad(degrees)) - target))
    return f"{best!r}deg"


def _bbs_names(sky_model: SkyModel, point: PointSourceData) -> list[str]:
    """Return one writable name per source, or raise for lossy metadata."""
    metadata = point.metadata
    source_name = metadata.source_name if metadata is not None else None
    source_id = metadata.source_id if metadata is not None else None
    if metadata is not None and metadata.extra_columns:
        raise ValueError(
            "write_bbs: the BBS format has no place for the extra columns "
            f"{sorted(metadata.extra_columns)}. Remove them from point.metadata first."
        )
    prefix = sky_model.model_name or "src"
    if not _is_writable_name(f"{prefix}_0"):
        prefix = "src"

    names: list[str] = []
    for i in range(point.n_sources):
        name = ""
        if source_name is not None and source_name[i]:
            name = str(source_name[i])
        identifier = ""
        if source_id is not None and source_id[i] is not None:
            identifier = str(source_id[i])
        if name and identifier and name != identifier:
            raise ValueError(
                f"write_bbs: source {i} has the name {name!r} and the different id "
                f"{identifier!r}, and a BBS row holds one Name. Remove source_name or "
                "source_id from point.metadata first."
            )
        # An unnamed source gets a generated name: the Name column is required.
        name = name or identifier or f"{prefix}_{i}"
        if not _is_writable_name(name):
            raise ValueError(
                f"write_bbs: source {i} has the name {name!r}, which a BBS row cannot "
                "hold (no commas, quotes, square brackets, line breaks, leading "
                "'#' or surrounding blanks)."
            )
        names.append(name)
    return names


def _bbs_reference_frequencies(
    sky_model: SkyModel,
    point: PointSourceData,
    reference_frequency_hz: float | None,
    names: list[str],
) -> tuple[float | None, list[float]]:
    """Return the format-line frequency (or None) and one frequency per source.

    A source takes its own reference frequency, else the format-line value
    (``reference_frequency_hz``, else the model's ``reference_frequency``). A
    source with neither is refused: DP3 rejects a SpectralIndex without a
    ReferenceFrequency.
    """
    header = reference_frequency_hz
    if header is None:
        header = sky_model.reference_frequency
    if header is not None:
        header = float(header)
        if not (math.isfinite(header) and header > 0):
            raise ValueError(
                f"write_bbs: the reference frequency must be positive, got {header} Hz."
            )
    effective = per_source_reference_frequencies(point)
    frequencies: list[float] = []
    for i, (name, value) in enumerate(zip(names, effective.tolist(), strict=True)):
        _ = _number_text(point.ref_freq[i], label=f"source {name!r}: ref_freq")
        if value == 0 and header is not None:
            value = header
        if not (math.isfinite(value) and value > 0):
            raise ValueError(
                f"write_bbs: source {name!r} has the reference frequency {value} Hz, "
                "and a BBS spectrum needs a positive one. Pass "
                "reference_frequency_hz= to give one to the sources without it."
            )
        frequencies.append(value)
    return header, frequencies


def _bbs_spectral_terms(point: PointSourceData, i: int, name: str) -> str:
    """Return source ``i``'s ``SpectralIndex`` list, every term written."""
    mask = point.ordinary_polynomial_mask
    is_ordinary = mask is not None and bool(mask[i])
    index_text = _number_text(
        point.spectral_index[i], label=f"source {name!r}: spectral_index"
    )
    coefficients = point.spectral_coeffs
    if coefficients is None or coefficients.shape[1] == 0:
        return f"[{index_text}]"
    terms = [
        _number_text(value, label=f"source {name!r}: spectral_coeffs")
        for value in coefficients[i]
    ]
    # The reader takes the spectral index of a logarithmic row from the first
    # term; on an ordinary row it is the derived display slope c_0 / I.
    if not is_ordinary and coefficients[i, 0] != point.spectral_index[i]:
        raise ValueError(
            f"write_bbs: source {name!r} has spectral_index {index_text} but first "
            f"spectral coefficient {terms[0]}, and a BBS row holds one of them."
        )
    return "[" + ",".join(terms) + "]"


def _bbs_needs_polarization_spectrum(point: PointSourceData) -> np.ndarray:
    """Rows a written file leaves without a rotation measure that need the choice.

    Those are the rows with a spectral slope, a nonzero Q, U or V and no
    ``RotationMeasure`` field: every row when the file has no such column, and
    the fixed rows when it has one (the others carry ``0`` there).
    """
    slope = point.spectral_index != 0
    if point.spectral_coeffs is not None:
        slope = slope | np.any(point.spectral_coeffs != 0, axis=1)
    carries = (point.stokes_q != 0) | (point.stokes_u != 0) | (point.stokes_v != 0)
    needs = slope & carries
    rotation = point.polarization
    if rotation is not None and np.any(rotation.rotation_measure != 0):
        fixed = point.fixed_polarization_mask
        needs = needs & (fixed if fixed is not None else False)
    return needs


def _bbs_single_polarization_spectrum(point: PointSourceData) -> None:
    """Refuse a model whose rows need different ``polarization_spectrum`` values.

    One file states one value, and only rows without a ``RotationMeasure``
    field that have a spectral slope and a Q, U or V read differently under
    the two values.
    """
    if point.fixed_polarization_mask is None:
        return
    needs = _bbs_needs_polarization_spectrum(point)
    fixed = point.fixed_polarization_mask
    if np.any(needs & fixed) and np.any(needs & ~fixed):
        raise ValueError(
            "write_bbs: the model has sources whose Q, U or V stays fixed in Jy "
            f"({int(np.sum(needs & fixed))}) and sources whose Q, U or V follows "
            f"Stokes I ({int(np.sum(needs & ~fixed))}) on a spectral slope, with "
            "no rotation measure to tell them apart. A BBS file is read with one "
            "polarization_spectrum, so it cannot hold both."
        )


def write_bbs(
    sky_model: SkyModel,
    filename: str,
    *,
    reference_frequency_hz: float | None = None,
) -> None:
    """Write a point-source SkyModel to BBS/DP3 format.

    :func:`load_bbs` reads the file back to the same sources: every number is
    written with the digits that identify its float64 value, and the position in
    degrees such that the loaded radians are the same, or one unit in the last
    place away where no degree value gives them.

    Every row carries its ``LogarithmicSI`` value: ``true`` for power-law and
    log10-polynomial sources, ``false`` for ordinary-polynomial sources
    (``PointSourceData.ordinary_polynomial_mask``), whose coefficients are
    written unchanged. A source whose own ``ref_freq`` differs from the format
    line's reference frequency has it written on its row, because both
    polynomial forms are anchored at ``nu0``. Stokes Q, U and V are written when
    any source has one, or a rotation measure (DP3 rejects a
    ``RotationMeasure`` without ``Q`` and ``U``). Gaussian sources carry
    ``OrientationIsAbsolute=true``: RadioSim's position angle is measured from
    the north at the source, and DP3 without that column measures it from the
    north at the phase centre.

    A model the format cannot hold raises :class:`ValueError` before the file is
    opened: a HEALPix payload, a per-channel spectrum, a piecewise power-law
    spectrum or validity bounds, an independent polarization table, extra
    metadata columns,
    a name that is not the source id, a name with a separator in it, a source
    without a reference frequency, a logarithmic source with non-positive
    Stokes I (the loader drops it), a spectral index that is not the first
    spectral coefficient, a Gaussian without a positive major axis, or a value
    that is not finite. What is not kept: the load-time settings (precision,
    brightness conversion, provenance, model name), an all-zero rotation
    measure or morphology block and a one-column ``spectral_coeffs`` (loaded as
    None), the missing name of an unnamed source (it gets
    ``<model name>_<index>``), a source ``ref_freq`` of 0 in a model with a
    reference frequency (loaded as that frequency), and the ``spectral_index``
    of an ordinary-polynomial source, which the file has no place for (loaded
    as ``c_0 / I``). The last four do not change an evaluated spectrum.

    A file cannot say whether Q, U and V stay fixed in Jy or follow Stokes I
    (``fixed_polarization_mask``); the reader is told with
    ``polarization_spectrum`` on the rows whose spectrum depends on it (a
    spectral slope with Q, U or V and no ``RotationMeasure`` field). A fixed
    row is written with an empty ``RotationMeasure`` when the file has that
    column, and the others with ``0``, which DP3 also reads as Q and U that
    follow Stokes I. A model whose such rows differ, in a file without that
    column, is refused. On a row without a spectral slope or polarization the
    mask is not kept, which changes no evaluated spectrum.

    Parameters
    ----------
    sky_model : SkyModel
        The sky model to write.
    filename : str
        Output file path (typically ``*.skymodel``).
    reference_frequency_hz : float, optional
        Reference frequency of the format line, and of the sources that have
        none. Defaults to ``sky_model.reference_frequency``.
    """
    point = sky_model.point
    if point is None or point.is_empty:
        raise ValueError("Cannot write an empty SkyModel to BBS format.")
    if sky_model.healpix is not None:
        raise ValueError(
            "write_bbs: the model also has a HEALPix payload, which BBS cannot hold."
        )
    if point.spectrum is not None:
        raise ValueError(
            "write_bbs: the model has a per-channel spectrum, which BBS cannot hold."
        )
    point.reject_piecewise_spectrum("write_bbs (BBS has one power law per row)")
    point.reject_polarization_table("write_bbs")

    _bbs_single_polarization_spectrum(point)
    n = point.n_sources
    names = _bbs_names(sky_model, point)
    ref_freq, source_ref_freqs = _bbs_reference_frequencies(
        sky_model, point, reference_frequency_hz, names
    )

    rotation_measure = (
        point.polarization.rotation_measure if point.polarization is not None else None
    )
    morphology = point.morphology
    ordinary_mask = point.ordinary_polynomial_mask

    has_rm = rotation_measure is not None and bool(np.any(rotation_measure != 0))
    has_gauss = morphology is not None and bool(np.any(morphology.major_arcsec > 0))
    # DP3 needs Q and U beside a RotationMeasure. A negative zero is written too.
    has_pol = has_rm or any(
        bool(np.any((stokes != 0) | np.signbit(stokes)))
        for stokes in (point.stokes_q, point.stokes_u, point.stokes_v)
    )

    # Build format header
    cols = ["Name", "Type", "Ra", "Dec", "I"]
    if has_pol:
        cols.extend(["Q", "U", "V"])
    cols.extend(
        [
            "ReferenceFrequency"
            if ref_freq is None
            else f"ReferenceFrequency='{ref_freq!r}'",
            "SpectralIndex='[]'",
            "LogarithmicSI='true'",
        ]
    )
    if has_gauss:
        # OSKAR reads every column whose name starts with "Ori" as the position
        # angle, the last one winning, so Orientation comes after
        # OrientationIsAbsolute.
        cols.extend(
            ["MajorAxis", "MinorAxis", "OrientationIsAbsolute='true'", "Orientation"]
        )
    if has_rm:
        cols.append("RotationMeasure")

    rows = [f"# ({', '.join(cols)}) = format\n"]
    for i, name in enumerate(names):
        label = f"source {name!r}"

        def number(value: float | np.floating, field: str, where: str = label) -> str:
            return _number_text(value, label=f"{where}: {field}")

        is_ordinary = ordinary_mask is not None and bool(ordinary_mask[i])
        flux_text = number(point.flux[i], "Stokes I")
        if not is_ordinary and point.flux[i] <= 0:
            raise ValueError(
                f"write_bbs: {label} has Stokes I = {flux_text} Jy on a logarithmic "
                "spectrum, which is undefined there; load_bbs drops such a row."
            )
        major = minor = pa = 0.0
        if morphology is not None:
            major = float(morphology.major_arcsec[i])
            minor = float(morphology.minor_arcsec[i])
            pa = float(morphology.pa_deg[i])
            if not major >= 0 or not minor >= 0 or (major == 0 and minor != 0):
                raise ValueError(
                    f"write_bbs: {label} has Gaussian axes {major} x {minor} arcsec; "
                    "the major axis must be positive, or both axes 0."
                )

        parts = [
            name,
            "GAUSSIAN" if major > 0 else "POINT",
            _angle_text(point.ra_rad[i], label=f"{label}: ra_rad"),
            _angle_text(point.dec_rad[i], label=f"{label}: dec_rad"),
            flux_text,
        ]
        if has_pol:
            parts.extend(
                [
                    number(point.stokes_q[i], "Stokes Q"),
                    number(point.stokes_u[i], "Stokes U"),
                    number(point.stokes_v[i], "Stokes V"),
                ]
            )
        parts.extend(
            [
                "" if source_ref_freqs[i] == ref_freq else repr(source_ref_freqs[i]),
                _bbs_spectral_terms(point, i, name),
                "false" if is_ordinary else "true",
            ]
        )
        if has_gauss:
            parts.extend(
                [
                    number(major, "major axis"),
                    number(minor, "minor axis"),
                    "",
                    number(pa, "position angle"),
                ]
            )
        if has_rm:
            assert rotation_measure is not None
            # A fixed row has no rotation measure: an empty field keeps it so.
            fixed_row = point.fixed_polarization_mask is not None and bool(
                point.fixed_polarization_mask[i]
            )
            parts.append(
                "" if fixed_row else number(rotation_measure[i], "rotation measure")
            )
        rows.append(", ".join(parts) + "\n")

    with open(filename, "w") as f:
        f.writelines(rows)

    logger.info(f"SkyModel written to BBS format: {filename} ({n} sources)")
