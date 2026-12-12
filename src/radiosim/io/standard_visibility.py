"""Immutable projected standard-visibility models and shared projection."""

from __future__ import annotations

import hashlib
import json
import math
import re
import warnings
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, fields
from importlib import import_module
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, Literal, cast

import numpy as np
from typing_extensions import override

from radiosim.core.iers import runs_under_pinned_earth_orientation
from radiosim.core.phase_center import (
    TrackedPhaseCenter,
    phase_center_from_snapshot,
    phase_center_uvw_axes,
)
from radiosim.core.polarization_basis import (
    AIPS_CODES_CANONICAL,
    AIPS_CODES_FILE_ORDER,
    CORRELATION_LABELS,
    POLARIZATION_BASES,
    PYUVDATA_FEEDS,
    PYUVDATA_POLARIZATIONS,
    PolarizationBasis,
)
from radiosim.core.polarization_basis import (
    parallel_hand_indices as _parallel_hand_indices,
)
from radiosim.core.result import SimulationResult
from radiosim.core.runtime_config import FrozenMapping, json_safe_mapping
from radiosim.io.result_errors import (
    FormatRepresentationError,
    UnsafeResultInputError,
    UnsupportedPolarizationBasisError,
)

if TYPE_CHECKING:
    from radiosim.core.instrument import ResolvedInstrument
    from radiosim.core.receptor import ResolvedReceptorSet

STANDARD_SCHEMA: Final = "radiosim.standard-visibility.v1"
PROJECTED_PHASE_SCHEMA: Final = "radiosim.projected-phase-center.v1"
# The exported-data transformation, in order: RadioSim's internal zenith-referenced
# ``exp(-2*pi*i*(u*l + v*m + w*(n - 1)))`` cube is mapped onto pyuvdata's phased
# ``exp(+2*pi*i*b.(s - s0)/lambda)`` convention by
# ``conj(V) * exp(+2*pi*i*(b_up - w)*nu/c)`` (see
# :func:`to_pyuvdata_unprojected_convention`), with ``w = b.s0(t)`` and ``s0(t)``
# the Astropy ICRS zenith of the first time sample carried to each sample's
# two-part UTC instant.  ``v`` is the exact image of the frame's north
# (:func:`radiosim.core.phase_center.phase_center_uvw_axes`).
PROJECTION_TRANSFORMATION: Final = (
    "radiosim-conj-times-exp-plus-2pi-i-b_up-minus-w"
    "+astropy-zenith-icrs+exact-frame-north-uvw+two-part-utc.v3"
)
# The same mapping for a tracked RadioSim cube.  The file's centre is the
# solver's own ``s0(t)``, so ``b.s0 - w`` is zero and the file holds ``conj(V)``.
TRACKED_PROJECTION_TRANSFORMATION: Final = (
    "radiosim-conj+radiosim-tracked-centre+exact-frame-north-uvw+two-part-utc.v2"
)
TRACKED_EXPORT_VISIBILITY_CONVENTION: Final = (
    "pyuvdata-phased:V_12=sum_s(J_1 B J_2^H)*exp(+2j*pi*(x2-x1).(s-s0)/lambda);"
    "from_radiosim=conj(V_radiosim)"
)
# The one plain HISTORY line stating the stored data convention.
EXPORT_VISIBILITY_CONVENTION: Final = (
    "pyuvdata-phased:V_12=sum_s(J_1 B J_2^H)*exp(+2j*pi*(x2-x1).(s-s0)/lambda);"
    "from_radiosim=conj(V_radiosim)*exp(+2j*pi*(w_up-w)*nu/c)"
)
_SPEED_OF_LIGHT_M_PER_S: Final = 299792458.0
PROJECTION_HISTORY_PREFIX: Final = "RADIOSIM_PROJECTION_JSON="

#: How a Measurement Set or UVFITS file relates its correlations to Stokes I,
#: in pyuvdata's ``pol_convention`` terms.  ``sum`` stores the visibilities as
#: computed, so ``I = XX + YY`` (RadioSim's coherency carries the factor 1/2);
#: ``avg`` stores every correlation multiplied by exactly 2, so
#: ``I = (XX + YY) / 2``.  The choice is required for both formats and is
#: written through pyuvdata (UVFITS ``POLCONV``, Measurement Set
#: ``pyuvdata_polconv``).
ExportPolConvention = Literal["sum", "avg"]
EXPORT_POL_CONVENTION_CHOICES: Final = ("sum", "avg")
# The factor each convention applies to every stored correlation.  Both are
# powers of two, so scaling and unscaling are exact in binary floating point.
_EXPORT_POL_CONVENTION_SCALE: Final[Mapping[str, float]] = MappingProxyType(
    {"sum": 1.0, "avg": 2.0}
)
_EXPORT_POL_CONVENTION_LINES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "sum": "export_pol_convention=sum;stokes_i=XX+YY;stored=as_computed",
        "avg": "export_pol_convention=avg;stokes_i=(XX+YY)/2;stored=2*as_computed",
    }
)

#: The label order a Measurement Set or UVFITS export gives linear feeds (owner
#: decision D07).  ``x_east`` writes the feed RadioSim calls ``X`` (at feed
#: angle ``pi/2 + r``, east when unrotated) as the file's ``x``: the order of
#: RadioSim's results, pyuvdata and pyuvsim.  ``x_north`` writes the feed
#: RadioSim calls ``Y`` (at ``r``, north when unrotated) as the file's ``x``,
#: swapping ``XX`` with ``YY`` and ``XY`` with ``YX``: the IAU order CASA uses.
#: Required for linear feeds, refused for circular ones.
ExportFeedLabelOrder = Literal["x_east", "x_north"]
EXPORT_FEED_LABEL_ORDER_CHOICES: Final = ("x_east", "x_north")
_EXPORT_FEED_LABEL_ORDER_LINES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "x_east": "export_feed_label_order=x_east;file_x=radiosim_x;stored=as_computed",
        "x_north": (
            "export_feed_label_order=x_north;file_x=radiosim_y;"
            "stored=XX<->YY,XY<->YX,feed_angles_swapped"
        ),
    }
)
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
# RadioSim's own readers refuse a HISTORY longer than this (a bound on what an
# untrusted file can make them parse); FITS, pyuvdata, casacore and CASA impose
# no such limit.  The writer shortens the record to fit it.
_PROJECTION_HISTORY_LIMIT = 16_000
# RadioSim's UVFITS reader scans at most this many primary-header bytes for
# END, so a written primary header must end within its first
# ``262_144 // 2880 == 91`` blocks: 3,276 card images of 80 bytes, END included.
UVFITS_MAX_PRIMARY_HEADER_BYTES: Final = 262_144
_FITS_BLOCK_BYTES: Final = 2880
_FITS_CARD_BYTES: Final = 80
UVFITS_MAX_PRIMARY_HEADER_CARDS: Final = (
    UVFITS_MAX_PRIMARY_HEADER_BYTES // _FITS_BLOCK_BYTES
) * (_FITS_BLOCK_BYTES // _FITS_CARD_BYTES)
# The primary-header cards pyuvdata 3.2 ``UVData.write_uvfits`` writes, with
# the defaults RadioSim's writer keeps (``write_lst``, ``uvw_double``, no
# MIRIAD convention) and one phase centre, other than its string-valued cards
# and the PTYPE/PSCAL/PZERO triples: SIMPLE, BITPIX, NAXIS, NAXIS1..7, EXTEND,
# GROUPS, PCOUNT, GCOUNT (14); DATE-OBS; CTYPE/CRVAL/CRPIX/CDELT 2..5 (16);
# CTYPE6, CRVAL6, CTYPE7, CRVAL7; BSCALE, BZERO; LAT, LON, ALT, EPOCH.  Each
# is one card image (``pyuvdata/uvdata/uvfits.py``, ``write_uvfits``).
_PYUVDATA_UVFITS_SINGLE_CARDS: Final = 41
# Random-group parameters: UU, VV, WW, DATE, SOURCE, ANTENNA1, ANTENNA2,
# SUBARRAY, INTTIM and LST; single precision adds DATE2, UU2, VV2, WW2 and
# LST2; BASELINE is added when every antenna number is below 255.
_PYUVDATA_UVFITS_PARAMETERS: Final = 10
_PYUVDATA_UVFITS_SINGLE_EXTRA_PARAMETERS: Final = 5
_PYUVDATA_UVFITS_BASELINE_LIMIT: Final = 255
# The Measurement Set reader refuses a HISTORY table of more rows than this.
MS_HISTORY_ROWS_LIMIT: Final = 1024
# What pyuvdata's Measurement Set reader puts around the messages of a HISTORY
# table that pyuvdata wrote (``pyuvdata.utils.io.ms.read_ms_history``).
_PYUVDATA_MS_HISTORY_FRAME: Final = (
    "Begin measurement set history\n"
    "APP_PARAMS;CLI_COMMAND;"
    "APPLICATION;MESSAGE;OBJECT_ID;OBSERVATION_ID;ORIGIN;PRIORITY;TIME\n"
    "End measurement set history.\n"
)
_MAX_PROJECTION_JSON_DEPTH = 64
_PYUVDATA_HISTORY_TRAILING = re.compile(
    r"Read/written with pyuvdata version: [0-9A-Za-z][0-9A-Za-z.+-]*\.\Z"
)
_OPTIONAL_PROJECTION_RECORD_FIELDS = frozenset(
    {
        "provenance_omitted",
        "antenna_number_offset",
        "uvfits_precision",
        "export_feed_label_order",
        "noise_weights_export",
        "smearing",
    }
)
#: What the weights of a UVFITS or MS export mean (``noise.weights_export``).
#: A noiseless result always writes ``sample_count``.
WEIGHTS_MEANING_CHOICES: Final = ("sample_count", "inverse_variance")
_PROJECTION_RECORD_FIELDS = {
    "schema",
    "export_pol_convention",
    "projected_phase",
    "source_scientific_sha256",
    "source_provenance_sha256",
    "input_visibility_dtype",
    "stored_visibility_dtype",
    "input_weight_dtype",
    "stored_weight_dtype",
    "polarization_basis",
    "receptor_sha256",
    "instrument",
    "beam",
    "solver",
}


def _accepted_correlation_sets() -> str:
    """Return the shared rejection text naming both accepted label tuples."""
    return " or ".join(
        ",".join(CORRELATION_LABELS[basis]) for basis in POLARIZATION_BASES
    )


def require_polarization_basis(correlations: object) -> PolarizationBasis:
    """Return the output basis named by one accepted correlation label tuple.

    Standard formats accept exactly the two canonical correlation coordinate
    sets, each only in its canonical row-major order.  A reordering is rejected:
    the correlation axis order is part of the contract.

    Parameters
    ----------
    correlations
        A sequence of correlation labels.

    Returns
    -------
    PolarizationBasis
        ``"linear_xy"`` or ``"circular_rl"``.

    Raises
    ------
    UnsupportedPolarizationBasisError
        The labels are not exactly one accepted tuple in its canonical order.
    """
    if isinstance(correlations, (str, bytes)) or not isinstance(correlations, Sequence):
        raise UnsupportedPolarizationBasisError(
            "correlations must be a sequence of correlation labels; expected "
            f"exactly {_accepted_correlation_sets()} in that order"
        )
    labels = tuple(cast(Sequence[object], correlations))
    for basis in POLARIZATION_BASES:
        if labels == CORRELATION_LABELS[basis]:
            return basis
    raise UnsupportedPolarizationBasisError(
        f"correlations={labels!r} is not an accepted correlation coordinate set; "
        f"expected exactly {_accepted_correlation_sets()} in that order"
    )


def basis_for_file_codes(codes: object) -> PolarizationBasis:
    """Return the output basis carried by one on-disk AIPS polarization axis.

    Both accepted code sets are matched as sets, because a Measurement Set
    stores the in-memory order in ``CORR_TYPE`` while UVFITS stores the
    descending order.

    Parameters
    ----------
    codes
        The AIPS polarization codes read from a file.

    Returns
    -------
    PolarizationBasis
        The basis whose code set the axis matches exactly.

    Raises
    ------
    FormatRepresentationError
        The axis is not four codes drawn from exactly one accepted set.
    """
    values = np.asarray(codes, dtype=np.int64)
    if values.shape == (4,):
        observed = set(values.tolist())
        for basis in POLARIZATION_BASES:
            if observed == set(AIPS_CODES_FILE_ORDER[basis]):
                return basis
    raise FormatRepresentationError(
        "standard input has an unsupported polarization layout"
    )


def require_feed_polarization_coupling(
    uvdata: Any,
    basis: PolarizationBasis,
) -> None:
    """Require the receptor feeds and the polarization axis to name one basis.

    pyuvdata 3.2.1 does not cross-validate ``Telescope.feed_array`` against
    ``UVData.polarization_array``, so RadioSim enforces the
    coupling itself: a reader that trusted mismatched metadata would
    misinterpret every visibility.  Inputs that carry no feed metadata at all
    are left to the format-specific readers.

    Parameters
    ----------
    uvdata
        A ``UVData``-shaped object, or any metadata view exposing ``telescope``.
    basis
        The basis already established from the polarization axis.

    Raises
    ------
    FormatRepresentationError
        The declared feeds do not belong to ``basis``.
    """
    telescope = getattr(uvdata, "telescope", None)
    feed_array = getattr(telescope, "feed_array", None)
    if feed_array is None:
        return
    observed = {str(feed).lower() for feed in np.asarray(feed_array).reshape(-1)}
    if observed != set(PYUVDATA_FEEDS[basis]):
        raise FormatRepresentationError(
            "standard input receptor feeds "
            f"{sorted(observed)!r} disagree with its "
            f"{','.join(CORRELATION_LABELS[basis])} polarization axis"
        )


def _exact_text(value: object, *, field_name: str) -> str:
    if type(value) is not str:
        raise TypeError(f"{field_name} must be an exact built-in string")
    normalized = value.strip()
    if not normalized:
        raise ValueError(f"{field_name} must be nonblank")
    try:
        _ = normalized.encode("utf-8", errors="strict")
    except UnicodeEncodeError as exc:
        raise ValueError(f"{field_name} must be strict UTF-8") from exc
    if "\x00" in normalized:
        raise ValueError(f"{field_name} must not contain NUL")
    return normalized


def _exact_finite_float(value: object, *, field_name: str) -> float:
    if type(value) is not float:
        raise TypeError(f"{field_name} must be an exact built-in float")
    if not math.isfinite(value):
        raise ValueError(f"{field_name} must be finite")
    return value


def _json_tree(value: object) -> object:
    if isinstance(value, Mapping):
        return {
            str(key): _json_tree(item)
            for key, item in cast(Mapping[object, object], value).items()
        }
    if isinstance(value, (tuple, list)):
        return [_json_tree(item) for item in cast(Sequence[object], value)]
    if isinstance(value, np.generic):
        return cast(object, value.item())
    return value


#: The registry key of the m-mode arm of the tagged solver union.
MMODE_SOLVER_KEY = "mmode"


def _sorted_tree(value: object) -> object:
    """Return ``value`` with every nested mapping in sorted key order.

    This is exactly what ``json.dumps(..., sort_keys=True)`` does, extracted so
    that one named subtree can opt out of it.
    """
    if isinstance(value, Mapping):
        mapping = cast(Mapping[str, object], value)
        return {key: _sorted_tree(mapping[key]) for key in sorted(mapping)}
    if isinstance(value, list):
        return [_sorted_tree(item) for item in cast(Sequence[object], value)]
    return value


def _fits_card_images(keyword: str, value: object) -> int:
    """Return how many 80-byte card images Astropy writes for one card.

    A string value longer than one card continues on ``CONTINUE`` cards, and
    a ``HISTORY`` value longer than 72 characters on further ``HISTORY``
    cards; Astropy's own ``Card`` does the splitting here.
    """
    fits = import_module("astropy.io.fits")
    return len(fits.Card(keyword, value).image) // _FITS_CARD_BYTES


def uvfits_history_header_images(lines: Sequence[str]) -> int:
    """Return the card images of the given HISTORY lines in a UVFITS header."""
    return sum(_fits_card_images("HISTORY", line) for line in lines)


def uvfits_other_header_images(
    *,
    telescope_name: str,
    instrument: str,
    object_name: str,
    vis_units: str,
    frame: str,
    pol_convention: str,
    single_precision: bool,
    baseline_parameter: bool,
) -> int:
    """Return the card images, END included, of a UVFITS primary header
    other than its HISTORY, as pyuvdata 3.2 writes it for a RadioSim export.

    The count is exact for pyuvdata 3.2's ``write_uvfits`` (see
    ``_PYUVDATA_UVFITS_SINGLE_CARDS``); a test compares it with written files.
    """
    parameters = (
        _PYUVDATA_UVFITS_PARAMETERS
        + (_PYUVDATA_UVFITS_SINGLE_EXTRA_PARAMETERS if single_precision else 0)
        + (1 if baseline_parameter else 0)
    )
    strings = (
        _fits_card_images("BUNIT", vis_units)
        + _fits_card_images("OBJECT", object_name)
        + _fits_card_images("TELESCOP", telescope_name)
        + _fits_card_images("INSTRUME", instrument)
        + _fits_card_images("RADESYS", frame)
        + _fits_card_images("POLCONV", pol_convention)
    )
    return _PYUVDATA_UVFITS_SINGLE_CARDS + 3 * parameters + strings + 1


def _encode_projection_record(
    record: Mapping[str, object],
    *,
    ordered_solver: bool,
) -> str:
    """Serialize the projection record, keeping the m-mode arm in key order.

    The complete tagged solver snapshot must survive the round trip, and its
    m-mode arm's key set is ordered: ``core/result.py``'s
    ``MMODE_SOLVER_SNAPSHOT_KEYS`` is the exact m-mode snapshot key set, in
    order, and the HDF5 reader
    rejects any other order outright.  Alphabetical serialization would destroy
    that, so the one subtree opts out while every other object is sorted exactly
    as before -- a ``rime`` record is therefore byte-identical to what this
    function produced before the union existed.
    """
    normalized = {key: _sorted_tree(record[key]) for key in sorted(record)}
    if ordered_solver:
        normalized["solver"] = dict(cast(Mapping[str, object], record["solver"]))
    return json.dumps(
        normalized,
        sort_keys=False,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def _phase_snapshot(value: object) -> FrozenMapping:
    if type(value) is not dict:
        raise TypeError("original_phase_snapshot must be an exact built-in dict")
    snapshot = cast(dict[str, object], value)
    try:
        phase = phase_center_from_snapshot(snapshot)
    except Exception as exc:
        raise ValueError(
            "original_phase_snapshot must contain one canonical PhaseCenter "
            "or TrackedPhaseCenter"
        ) from exc
    return phase.to_snapshot()


@dataclass(frozen=True, slots=True)
class ProjectedPhaseCenter:
    """The fixed sidereal phase reference a standard file is phased to.

    For a zenith-drift result it is the ICRS position of the first sample's
    zenith (``transformation`` :data:`PROJECTION_TRANSFORMATION`).  For a
    tracked result it is the tracked centre itself, in its own declared frame
    (``icrs`` or ``fk5``; ``transformation``
    :data:`TRACKED_PROJECTION_TRANSFORMATION`), and
    ``original_phase_snapshot`` is that centre's identity.
    """

    longitude_rad: float
    latitude_rad: float
    reference_utc_jd1: float
    reference_utc_jd2: float
    original_phase_snapshot: FrozenMapping | dict[str, object]
    transformation: str
    schema_version: Literal["radiosim.projected-phase-center.v1"] = (
        PROJECTED_PHASE_SCHEMA
    )
    kind: Literal["sidereal"] = "sidereal"
    frame: Literal["icrs", "fk5"] = "icrs"

    def __init_subclass__(cls, **kwargs: object) -> None:
        raise TypeError("ProjectedPhaseCenter cannot be subclassed")

    def __post_init__(self) -> None:
        if (
            type(self.schema_version) is not str
            or self.schema_version != PROJECTED_PHASE_SCHEMA
            or type(self.kind) is not str
            or self.kind != "sidereal"
            or type(self.frame) is not str
            or self.frame not in ("icrs", "fk5")
        ):
            raise ValueError("projected phase identity is invalid")
        longitude = _exact_finite_float(
            self.longitude_rad,
            field_name="longitude_rad",
        )
        latitude = _exact_finite_float(
            self.latitude_rad,
            field_name="latitude_rad",
        )
        reference_jd1 = _exact_finite_float(
            self.reference_utc_jd1,
            field_name="reference_utc_jd1",
        )
        reference_jd2 = _exact_finite_float(
            self.reference_utc_jd2,
            field_name="reference_utc_jd2",
        )
        if not 0.0 <= longitude < 2.0 * math.pi:
            raise ValueError("longitude_rad must be in [0, 2*pi)")
        if not -math.pi / 2.0 <= latitude <= math.pi / 2.0:
            raise ValueError("latitude_rad must be in [-pi/2, pi/2]")
        snapshot_value = self.original_phase_snapshot
        if isinstance(snapshot_value, FrozenMapping):
            snapshot_value = dict(snapshot_value)
        snapshot = _phase_snapshot(snapshot_value)
        transformation = _exact_text(
            self.transformation,
            field_name="transformation",
        )
        original_kind = snapshot["kind"]
        if original_kind == "tracked":
            if (
                transformation != TRACKED_PROJECTION_TRANSFORMATION
                or self.frame != snapshot["frame"]
            ):
                raise ValueError("transformation has an unsupported identity")
        elif transformation != PROJECTION_TRANSFORMATION or self.frame != "icrs":
            raise ValueError("transformation has an unsupported identity")
        if (
            reference_jd1 != float(round(reference_jd1))
            or abs(reference_jd2) > 0.5
            or reference_jd1 + reference_jd2 <= 0.0
        ):
            raise ValueError(
                "reference UTC JD must use a coherent canonical two-part value"
            )
        object.__setattr__(self, "longitude_rad", longitude)
        object.__setattr__(self, "latitude_rad", latitude)
        object.__setattr__(self, "reference_utc_jd1", reference_jd1)
        object.__setattr__(self, "reference_utc_jd2", reference_jd2)
        object.__setattr__(self, "original_phase_snapshot", snapshot)
        object.__setattr__(self, "transformation", transformation)

    def to_snapshot(self) -> FrozenMapping:
        """Return a detached immutable JSON-safe projection record."""
        return json_safe_mapping(
            {
                "schema_version": self.schema_version,
                "kind": self.kind,
                "frame": self.frame,
                "longitude_rad": self.longitude_rad,
                "latitude_rad": self.latitude_rad,
                "reference_utc_jd1": self.reference_utc_jd1,
                "reference_utc_jd2": self.reference_utc_jd2,
                "original_phase_snapshot": self.original_phase_snapshot,
                "transformation": self.transformation,
            }
        )


@dataclass(frozen=True, slots=True)
class StandardReadLimits:
    """Pre-allocation limits for hostile standard visibility inputs."""

    max_times: int = 10_000_000
    max_baselines: int = 10_000_000
    max_frequencies: int = 1_000_000
    max_antennas: int = 1_000_000
    max_visibility_elements: int = 100_000_000
    max_data_bytes: int = 2_147_483_648

    def __init_subclass__(cls, **kwargs: object) -> None:
        raise TypeError("StandardReadLimits cannot be subclassed")

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if type(value) is not int:
                raise TypeError(f"{field.name} must be an exact built-in integer")
            if value <= 0:
                raise ValueError(f"{field.name} must be positive")

    @override
    def __repr__(self) -> str:
        """Keep public signatures compact while retaining explicit fields."""
        if self == StandardReadLimits():
            return "StandardReadLimits()"
        values = ", ".join(
            f"{field.name}={getattr(self, field.name)!r}" for field in fields(self)
        )
        return f"StandardReadLimits({values})"


def _immutable_array(
    value: object,
    *,
    dtype: np.dtype[Any],
    field_name: str,
) -> np.ndarray:
    try:
        source = np.asarray(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise TypeError(f"{field_name} must be a numeric array") from exc
    if source.dtype != dtype:
        raise TypeError(f"{field_name} must use exact {dtype.name} dtype")
    if source.dtype.hasobject:
        raise TypeError(f"{field_name} must not use object dtype")
    array = np.array(source, dtype=dtype, order="C", copy=True, subok=False)
    return np.ndarray(array.shape, dtype=dtype, buffer=array.tobytes(order="C"))


def _immutable_visibility(value: object) -> np.ndarray:
    try:
        source = np.asarray(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise TypeError("visibilities must be a numeric array") from exc
    if source.dtype not in {np.dtype("complex64"), np.dtype("complex128")}:
        raise TypeError("visibilities must use exact complex64 or complex128 dtype")
    array = np.array(
        source,
        dtype=source.dtype,
        order="C",
        copy=True,
        subok=False,
    )
    return np.ndarray(
        array.shape,
        dtype=array.dtype,
        buffer=array.tobytes(order="C"),
    )


def _history_tuple(value: object) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError("history must be a sequence of strings")
    return tuple(
        _exact_text(item, field_name=f"history[{index}]")
        for index, item in enumerate(cast(Sequence[object], value))
    )


def _optional_sha(value: object, *, field_name: str) -> str | None:
    if value is None:
        return None
    if type(value) is not str or _SHA256.fullmatch(value) is None:
        raise ValueError(f"{field_name} must be a lower-case SHA-256 or None")
    return value


def _telescope_snapshot(value: object) -> FrozenMapping:
    if type(value) is not dict:
        raise TypeError("telescope_snapshot must be an exact built-in dict")
    snapshot = cast(dict[str, object], value)
    expected = {
        "name",
        "instrument",
        "location_itrs_xyz_m",
        "antennas",
    }
    if set(snapshot) != expected:
        raise ValueError("telescope_snapshot has unexpected fields")
    name = _exact_text(snapshot["name"], field_name="telescope_snapshot.name")
    instrument = _exact_text(
        snapshot["instrument"],
        field_name="telescope_snapshot.instrument",
    )
    location = snapshot["location_itrs_xyz_m"]
    if not isinstance(location, (tuple, list)):
        raise ValueError("telescope_snapshot location must contain three values")
    location_sequence = cast(Sequence[object], location)
    if len(location_sequence) != 3:
        raise ValueError("telescope_snapshot location must contain three values")
    normalized_location: list[float] = []
    for _index, item in enumerate(location_sequence):
        if type(item) is not float or not math.isfinite(item):
            raise TypeError(
                "telescope_snapshot location values must be exact finite floats"
            )
        normalized_location.append(item)
    antennas_value = snapshot["antennas"]
    if not isinstance(antennas_value, list) or not antennas_value:
        raise ValueError("telescope_snapshot antennas must be a nonempty list")
    normalized_antennas: list[dict[str, object]] = []
    numbers: set[int] = set()
    names: set[str] = set()
    for index, item in enumerate(cast(list[object], antennas_value)):
        if type(item) is not dict:
            raise TypeError(f"telescope_snapshot.antennas[{index}] must be a dict")
        antenna = cast(dict[str, object], item)
        if set(antenna) != {
            "number",
            "name",
            "position_enu_m",
            "diameter_m",
        }:
            raise ValueError("telescope_snapshot antenna has unexpected fields")
        number = antenna["number"]
        if type(number) is not int:
            raise TypeError("telescope_snapshot antenna number must be an exact int")
        antenna_name = _exact_text(
            antenna["name"],
            field_name=f"telescope_snapshot.antennas[{index}].name",
        )
        position = antenna["position_enu_m"]
        if not isinstance(position, (tuple, list)):
            raise ValueError("telescope_snapshot antenna position must have length 3")
        position_sequence = cast(Sequence[object], position)
        if len(position_sequence) != 3:
            raise ValueError("telescope_snapshot antenna position must have length 3")
        normalized_position: list[float] = []
        for coordinate in position_sequence:
            if type(coordinate) is not float or not math.isfinite(coordinate):
                raise TypeError(
                    "telescope_snapshot antenna positions must be exact finite floats"
                )
            normalized_position.append(coordinate)
        diameter = antenna["diameter_m"]
        if (
            type(diameter) is not float
            or not math.isfinite(diameter)
            or diameter <= 0.0
        ):
            raise TypeError(
                "telescope_snapshot antenna diameters must be exact positive floats"
            )
        if number in numbers or antenna_name in names:
            raise ValueError("telescope_snapshot antenna identity must be unique")
        numbers.add(number)
        names.add(antenna_name)
        normalized_antennas.append(
            {
                "number": number,
                "name": antenna_name,
                "position_enu_m": normalized_position,
                "diameter_m": diameter,
            }
        )
    return json_safe_mapping(
        {
            "name": name,
            "instrument": instrument,
            "location_itrs_xyz_m": normalized_location,
            "antennas": normalized_antennas,
        }
    )


@dataclass(frozen=True, slots=True, init=False, eq=False)
class StandardVisibilityData:
    """Immutable canonical view returned by MS and UVFITS readers.

    ``visibilities`` are always in the ``sum`` convention (``I = XX + YY``),
    the convention RadioSim computes in; ``export_pol_convention`` names the
    convention the file declares and stores, which a reader has undone.
    Linear ``visibilities`` are always in RadioSim's ``x_east`` label order;
    ``export_feed_label_order`` names the order the file stores (``x_east`` or
    ``x_north``), which a reader has undone, and is ``None`` for circular feeds.

    ``weights_meaning`` says what ``weights`` hold: ``sample_count`` (the
    result's sample counts) or ``inverse_variance`` (``1 / sigma_part**2``,
    with ``sigma_part`` the noise sigma of one real or imaginary part, in the
    ``sum`` convention of ``visibilities``; a reader has undone the factor
    ``1/4`` an ``avg`` file stores).
    """

    schema_version: str
    format: str
    export_pol_convention: str
    export_feed_label_order: str | None
    weights_meaning: str
    visibilities: np.ndarray
    flags: np.ndarray
    weights: np.ndarray
    utc_jd1: np.ndarray
    utc_jd2: np.ndarray
    exposure_seconds: np.ndarray
    frequencies_hz: np.ndarray
    channel_widths_hz: np.ndarray
    correlations: tuple[str, ...]
    antenna1_numbers: np.ndarray
    antenna2_numbers: np.ndarray
    uvw_m: np.ndarray
    telescope_snapshot: FrozenMapping
    phase_center: ProjectedPhaseCenter
    history: tuple[str, ...]
    source_scientific_sha256: str | None
    source_provenance_sha256: str | None

    def __init__(self) -> None:
        raise TypeError(
            "StandardVisibilityData must be built by build_standard_visibility_data"
        )

    def __init_subclass__(cls, **kwargs: object) -> None:
        raise TypeError("StandardVisibilityData cannot be subclassed")

    @override
    def __eq__(self, other: object) -> bool:
        if type(other) is not StandardVisibilityData:
            return False
        typed = other
        return bool(
            self.schema_version == typed.schema_version
            and self.format == typed.format
            and self.export_pol_convention == typed.export_pol_convention
            and self.export_feed_label_order == typed.export_feed_label_order
            and self.weights_meaning == typed.weights_meaning
            and self.correlations == typed.correlations
            and self.telescope_snapshot == typed.telescope_snapshot
            and self.phase_center == typed.phase_center
            and self.history == typed.history
            and self.source_scientific_sha256 == typed.source_scientific_sha256
            and self.source_provenance_sha256 == typed.source_provenance_sha256
            and all(
                np.array_equal(left, right)
                for left, right in (
                    (self.visibilities, typed.visibilities),
                    (self.flags, typed.flags),
                    (self.weights, typed.weights),
                    (self.utc_jd1, typed.utc_jd1),
                    (self.utc_jd2, typed.utc_jd2),
                    (self.exposure_seconds, typed.exposure_seconds),
                    (self.frequencies_hz, typed.frequencies_hz),
                    (self.channel_widths_hz, typed.channel_widths_hz),
                    (self.antenna1_numbers, typed.antenna1_numbers),
                    (self.antenna2_numbers, typed.antenna2_numbers),
                    (self.uvw_m, typed.uvw_m),
                )
            )
        )

    @override
    def __hash__(self) -> int:
        raise TypeError("StandardVisibilityData is unhashable")


def build_standard_visibility_data(
    *,
    format: object,
    export_pol_convention: object,
    visibilities: object,
    flags: object,
    weights: object,
    utc_jd1: object,
    utc_jd2: object,
    exposure_seconds: object,
    frequencies_hz: object,
    channel_widths_hz: object,
    correlations: object,
    antenna1_numbers: object,
    antenna2_numbers: object,
    uvw_m: object,
    telescope_snapshot: object,
    phase_center: object,
    history: object,
    source_scientific_sha256: object = None,
    source_provenance_sha256: object = None,
    export_feed_label_order: object = None,
    weights_meaning: object = "sample_count",
) -> StandardVisibilityData:
    """Validate and copy-harden one projected standard-format view.

    ``export_feed_label_order`` is required (``x_east`` or ``x_north``) when
    ``correlations`` are linear and must be ``None`` when they are circular.
    ``weights_meaning`` is ``sample_count`` or ``inverse_variance``.
    """
    if type(format) is not str or format not in {"ms", "uvfits"}:
        raise ValueError("format must be exactly 'ms' or 'uvfits'")
    format_value = cast(Literal["ms", "uvfits"], format)
    if (
        type(export_pol_convention) is not str
        or export_pol_convention not in EXPORT_POL_CONVENTION_CHOICES
    ):
        raise ValueError("export_pol_convention must be exactly 'sum' or 'avg'")
    if type(phase_center) is not ProjectedPhaseCenter:
        raise TypeError("phase_center must be an exact ProjectedPhaseCenter")
    phase_value = phase_center
    correlation_basis = require_polarization_basis(correlations)
    correlation_labels = CORRELATION_LABELS[correlation_basis]
    label_order_failures = export_feed_label_order_failures(
        export_feed_label_order, polarization_basis=correlation_basis
    )
    if label_order_failures:
        raise ValueError("; ".join(label_order_failures))
    if type(weights_meaning) is not str or weights_meaning not in (
        WEIGHTS_MEANING_CHOICES
    ):
        raise ValueError(
            "weights_meaning must be exactly 'sample_count' or 'inverse_variance'"
        )

    visibility_array = _immutable_visibility(visibilities)
    flag_array = _immutable_array(
        flags,
        dtype=np.dtype("bool"),
        field_name="flags",
    )
    weight_array = _immutable_array(
        weights,
        dtype=np.dtype("float32"),
        field_name="weights",
    )
    jd1_array = _immutable_array(
        utc_jd1,
        dtype=np.dtype("float64"),
        field_name="utc_jd1",
    )
    jd2_array = _immutable_array(
        utc_jd2,
        dtype=np.dtype("float64"),
        field_name="utc_jd2",
    )
    exposure_array = _immutable_array(
        exposure_seconds,
        dtype=np.dtype("float64"),
        field_name="exposure_seconds",
    )
    frequency_array = _immutable_array(
        frequencies_hz,
        dtype=np.dtype("float64"),
        field_name="frequencies_hz",
    )
    width_array = _immutable_array(
        channel_widths_hz,
        dtype=np.dtype("float64"),
        field_name="channel_widths_hz",
    )
    antenna1_array = _immutable_array(
        antenna1_numbers,
        dtype=np.dtype("int64"),
        field_name="antenna1_numbers",
    )
    antenna2_array = _immutable_array(
        antenna2_numbers,
        dtype=np.dtype("int64"),
        field_name="antenna2_numbers",
    )
    uvw_array = _immutable_array(
        uvw_m,
        dtype=np.dtype("float64"),
        field_name="uvw_m",
    )
    snapshot = _telescope_snapshot(telescope_snapshot)
    frozen_history = _history_tuple(history)
    scientific = _optional_sha(
        source_scientific_sha256,
        field_name="source_scientific_sha256",
    )
    provenance = _optional_sha(
        source_provenance_sha256,
        field_name="source_provenance_sha256",
    )

    if visibility_array.ndim != 4 or visibility_array.shape[-1] != 4:
        raise ValueError("visibilities must have nonempty shape (T,B,F,4)")
    time_count, baseline_count, frequency_count, _ = visibility_array.shape
    if min(time_count, baseline_count, frequency_count) <= 0:
        raise ValueError("standard visibility axes must be nonempty")
    if flag_array.shape != visibility_array.shape:
        raise ValueError("flags shape must match visibility shape")
    if weight_array.shape != visibility_array.shape:
        raise ValueError("weights shape must match visibility shape")
    if (
        jd1_array.shape != (time_count,)
        or jd2_array.shape != (time_count,)
        or exposure_array.shape != (time_count,)
    ):
        raise ValueError("time coordinate shapes must match the visibility time axis")
    if frequency_array.shape != (frequency_count,) or width_array.shape != (
        frequency_count,
    ):
        raise ValueError(
            "frequency coordinate shapes must match the visibility frequency axis"
        )
    if (
        antenna1_array.shape != (baseline_count,)
        or antenna2_array.shape != (baseline_count,)
        or uvw_array.shape != (time_count, baseline_count, 3)
    ):
        raise ValueError(
            "baseline identity and UVW shapes must match the visibility axes"
        )
    for name, array in (
        ("visibilities", visibility_array),
        ("weights", weight_array),
        ("utc_jd1", jd1_array),
        ("utc_jd2", jd2_array),
        ("exposure_seconds", exposure_array),
        ("frequencies_hz", frequency_array),
        ("channel_widths_hz", width_array),
        ("uvw_m", uvw_array),
    ):
        if not np.all(np.isfinite(array)):
            raise ValueError(f"{name} must contain only finite values")
    if (
        not np.all(exposure_array > 0.0)
        or not np.all(frequency_array > 0.0)
        or not np.all(width_array > 0.0)
    ):
        raise ValueError("frequencies, channel widths, and exposures must be positive")
    if time_count > 1 and not np.all(np.diff(jd1_array + jd2_array) > 0.0):
        raise ValueError("time coordinates must be strictly increasing")
    if frequency_count > 1 and not np.all(np.diff(frequency_array) > 0.0):
        raise ValueError("frequency centers must be strictly increasing")
    pairs = list(zip(antenna1_array.tolist(), antenna2_array.tolist(), strict=True))
    if len(set(pairs)) != baseline_count:
        raise ValueError("baseline identity must be unique and rectangular")
    antenna_numbers = {
        cast(int, antenna["number"])
        for antenna in cast(tuple[FrozenMapping, ...], snapshot["antennas"])
    }
    if any(
        first not in antenna_numbers or second not in antenna_numbers
        for first, second in pairs
    ):
        raise ValueError("baseline identity references an unknown antenna")
    for baseline_index, (first, second) in enumerate(pairs):
        if first == second and not np.array_equal(
            uvw_array[:, baseline_index],
            np.zeros((time_count, 3), dtype=np.float64),
        ):
            raise ValueError("autocorrelation UVW coordinates must be exact zero")

    result = object.__new__(StandardVisibilityData)
    for name, value in {
        "schema_version": STANDARD_SCHEMA,
        "format": format_value,
        "export_pol_convention": export_pol_convention,
        "export_feed_label_order": export_feed_label_order,
        "weights_meaning": weights_meaning,
        "visibilities": visibility_array,
        "flags": flag_array,
        "weights": weight_array,
        "utc_jd1": jd1_array,
        "utc_jd2": jd2_array,
        "exposure_seconds": exposure_array,
        "frequencies_hz": frequency_array,
        "channel_widths_hz": width_array,
        "correlations": correlation_labels,
        "antenna1_numbers": antenna1_array,
        "antenna2_numbers": antenna2_array,
        "uvw_m": uvw_array,
        "telescope_snapshot": snapshot,
        "phase_center": phase_value,
        "history": frozen_history,
        "source_scientific_sha256": scientific,
        "source_provenance_sha256": provenance,
    }.items():
        object.__setattr__(result, name, value)
    return result


@dataclass(frozen=True, slots=True)
class _ProjectedVisibility:
    uvdata: Any
    data: StandardVisibilityData


def _canonical_telescope_snapshot(result: SimulationResult) -> dict[str, object]:
    return {
        "name": result.instrument.name,
        "instrument": result.instrument.name,
        "location_itrs_xyz_m": [
            float(value) for value in result.instrument.location.itrs_xyz_m
        ],
        "antennas": [
            {
                "number": antenna.id.number,
                "name": antenna.id.name,
                "position_enu_m": [float(value) for value in antenna.position_enu_m],
                "diameter_m": float(antenna.diameter_m),
            }
            for antenna in result.instrument.antennas
        ],
    }


def _refuse_single_feed_export(receptors: ResolvedReceptorSet) -> None:
    """Refuse a single-feed antenna before any other export check."""
    for antenna_id, receptor in receptors.receptor_by_antenna.items():
        if receptor.single_feed is not None:
            from radiosim.core.receptor import UnsupportedFeedGeometryError

            raise UnsupportedFeedGeometryError(
                f"antenna {antenna_id.name!r} has a single feed "
                "(receptors.*.single_feed). The UVData, UVFITS and Measurement "
                "Set projections publish four correlations and two feeds per "
                "antenna, so this export would give the antenna a feed it does "
                "not have; write the result as HDF5, which keeps the absent "
                "products flagged."
            )


def validate_projection_result(
    result: object,
    *,
    format_name: str,
) -> SimulationResult:
    if type(result) is not SimulationResult:
        raise TypeError("result must be an exact SimulationResult")
    if type(format_name) is not str or format_name not in {"ms", "uvfits"}:
        raise ValueError("format must be exactly 'ms' or 'uvfits'")
    typed = result
    if typed.schema_version != "radiosim.result.v1":
        raise FormatRepresentationError("unsupported canonical result schema")
    _ = require_polarization_basis(typed.correlations)
    _refuse_single_feed_export(typed.receptors)
    if typed.visibilities.dtype not in {
        np.dtype("complex64"),
        np.dtype("complex128"),
    }:
        raise FormatRepresentationError(
            f"{format_name} cannot represent {typed.visibilities.dtype.name}"
        )
    if (
        not np.all(np.isfinite(typed.visibilities))
        or not np.all(np.isfinite(typed.weights))
        or not np.all(np.isfinite(typed.frequencies_hz))
        or not np.all(np.isfinite(typed.channel_widths_hz))
    ):
        raise FormatRepresentationError("standard visibility inputs must be finite")
    return typed


def normalize_autocorrelations(
    result: SimulationResult,
) -> tuple[np.ndarray, int]:
    """Force the parallel-hand autocorrelations of either basis onto the reals.

    The parallel hands are ``XX``/``YY`` in a linear basis and ``RR``/``LL`` in a
    circular one, so their indices are derived from the published correlation
    labels rather than assumed to be ``(0, 3)``.
    """
    parallel_hands = _parallel_hand_indices(result.correlations)
    data = np.array(
        result.visibilities,
        dtype=result.visibilities.dtype,
        order="C",
        copy=True,
        subok=False,
    )
    if data.dtype == np.dtype("complex64"):
        epsilon = float(np.finfo(np.float32).eps)
        real_dtype = np.dtype("float32")
    else:
        epsilon = float(np.finfo(np.float64).eps)
        real_dtype = np.dtype("float64")
    normalized = 0
    for baseline_index, baseline in enumerate(result.selection.baselines):
        if baseline.ant1 != baseline.ant2:
            continue
        for correlation_index in parallel_hands:
            values = np.asarray(data[:, baseline_index, :, correlation_index])
            real_values = np.asarray(np.real(values), dtype=real_dtype)
            imaginary_values = np.asarray(np.imag(values), dtype=real_dtype)
            tolerance = (
                64.0
                * epsilon
                * np.maximum(
                    1.0,
                    np.abs(real_values),
                )
            )
            if np.any(np.abs(imaginary_values) > tolerance):
                raise FormatRepresentationError(
                    "parallel-hand autocorrelation imaginary component exceeds "
                    "the representable tolerance"
                )
            mask = imaginary_values != 0.0
            normalized += int(np.count_nonzero(mask))
            data[:, baseline_index, :, correlation_index] = real_values
    return data, normalized


def to_pyuvdata_unprojected_convention(
    visibilities: np.ndarray,
    *,
    baseline_vectors_enu_m: np.ndarray,
    frequencies_hz: np.ndarray,
    dtype: np.dtype[Any],
    reference_projection_m: np.ndarray | None = None,
) -> np.ndarray:
    """Map a RadioSim cube onto pyuvdata's unprojected visibility convention.

    RadioSim evaluates, in memory and in HDF5 / summary output,

    ``V_pq = sum_s J_p B_s J_q^H exp(-2*pi*i*(u*l + v*m + w*(n - 1)))``

    with ``(u, v, w) = (x_q - x_p) / lambda`` in local ENU and ``(l, m, n)`` the
    ENU direction cosines: an ``exp(+i*omega*t)`` time convention, referenced to
    the fixed local zenith.  pyuvdata (and pyuvsim, matvis and CASA through the
    pyuvdata writers) define *unprojected* data as

    ``V_12 = sum_s J_1 B_s J_2^H exp(+2*pi*i*(u*l + v*m + w*n))``

    with ``uvw = x_2 - x_1`` in ENU and the full ``w*n`` term.  Flipping the time
    convention conjugates every field phasor, so every correlation maps by plain
    conjugation with no label swap (RadioSim's coherency
    ``(1/2)[[I+Q, U+iV], [U-iV, I-Q]]`` is the conjugate of pyradiosky's), and
    restoring the ``w*n`` term multiplies by ``exp(+2*pi*i*w)``::

        V_file = conj(V_radiosim) * exp(+2 * pi * i * b_up * nu / c)

    The factor is evaluated in ``float64`` / ``complex128`` from the exact
    channel-centre frequencies and ENU baseline vectors, and the result is cast
    to ``dtype`` at most once, on return: a ``complex128`` ``dtype`` adds no
    rounding.  An autocorrelation has ``b_up == 0`` exactly, so
    its factor is exactly ``1`` and an exactly real parallel-hand auto stays
    exactly real.

    Parameters
    ----------
    visibilities
        ``(n_time, n_baseline, n_frequency, 4)`` RadioSim-convention cube.
    baseline_vectors_enu_m
        ``(n_baseline, 3)`` ``x_ant2 - x_ant1`` in local ENU metres.
    frequencies_hz
        ``(n_frequency,)`` channel-centre frequencies.
    dtype
        The complex dtype of the returned cube.  This is not necessarily the
        dtype a file stores: the projection asks for ``complex128`` here, phases
        the returned cube in ``complex128``, and rounds to the stored dtype only
        after phasing.
    reference_projection_m
        ``None`` for a zenith-drift cube, whose phase reference is the Up
        component ``b_up``.  For a tracked cube, the ``(n_time, n_baseline)``
        projections ``b . s0(t)`` in metres of each baseline on the solver's
        own tracked direction; the factor becomes ``exp(+2*pi*i*b.s0*nu/c)``,
        which undoes the tracked phase exactly as ``b_up`` undoes the zenith.
        Subtracting the file's ``w`` from these projections gives the cube
        phased to the file's centre with one exponential, which is how
        :func:`project_simulation_result` calls it.

    Returns
    -------
    numpy.ndarray
        A new C-contiguous ``dtype`` cube in pyuvdata's unprojected convention.
    """
    cube = np.asarray(visibilities)
    vectors = np.asarray(baseline_vectors_enu_m, dtype=np.float64)
    frequencies = np.asarray(frequencies_hz, dtype=np.float64)
    if (
        cube.ndim != 4
        or cube.shape[3] != 4
        or vectors.shape != (cube.shape[1], 3)
        or frequencies.shape != (cube.shape[2],)
    ):
        raise ValueError(
            "visibilities, baseline vectors, and frequencies disagree in shape"
        )
    if reference_projection_m is None:
        w_wavelengths = (
            vectors[:, 2][:, np.newaxis]
            * frequencies[np.newaxis, :]
            / _SPEED_OF_LIGHT_M_PER_S
        )
        factor = np.exp(2j * np.pi * w_wavelengths)
        converted = (
            np.conj(np.asarray(cube, dtype=np.complex128))
            * factor[np.newaxis, :, :, np.newaxis]
        )
    else:
        reference = np.asarray(reference_projection_m, dtype=np.float64)
        if reference.shape != cube.shape[:2]:
            raise ValueError("reference_projection_m must be (n_time, n_baseline)")
        reference_wavelengths = (
            reference[:, :, np.newaxis]
            * frequencies[np.newaxis, np.newaxis, :]
            / _SPEED_OF_LIGHT_M_PER_S
        )
        tracked_factor = np.exp(2j * np.pi * reference_wavelengths)
        converted = (
            np.conj(np.asarray(cube, dtype=np.complex128))
            * tracked_factor[:, :, :, np.newaxis]
        )
    return np.array(converted, dtype=dtype, order="C", copy=True, subok=False)


#: What the correlator of a smeared run compensated, by phase-centre kind:
#: the delay reference of ``jones.Q`` and its residual delay in pyuvdata's
#: ``b = x_2 - x_1``.  ``z`` is the fixed local zenith and ``s0(t)`` the tracked
#: centre.
_SMEARING_DELAY_REFERENCES: Final[Mapping[str, tuple[str, str]]] = MappingProxyType(
    {
        "zenith_drift": ("local_zenith_at_each_sample", "b.(s-z)/c"),
        "tracked": ("tracked_phase_center", "b.(s-s0(t))/c"),
    }
)


def smearing_convention(result: SimulationResult) -> dict[str, object] | None:
    """Return the correlator-delay convention behind a run's smearing, or ``None``.

    ``jones.Q`` averages each visibility over the channel and the integration
    of a correlator that removed the delay of the run's own phase centre, so
    the visibility is reduced by the residual delay and fringe rate about that
    centre.  A standard file is phased to one sidereal centre whatever the
    correlator did: for a zenith-drift run that is the first sample's zenith,
    and unprojecting the file restores ``exp(2 pi i w)`` at the channel centre
    but not a smearing about zero delay.  The stored samples do not show which
    it was, so the files and the JSON summary state it.

    ``kinds`` lists the averages taken (``bandwidth``, ``time``),
    ``correlator_delay_reference`` the direction compensated and
    ``residual_delay`` the delay that smears.  ``bandwidth_delay_terms`` repeats
    the term list of the same name in the ``Q`` snapshot when the run states
    one.  A run without ``Q`` is not smeared and gives ``None``.
    """
    terms = cast(Mapping[str, object], dict(result.jones).get("term_snapshots", {}))
    snapshot = cast(Mapping[str, object] | None, terms.get("Q"))
    if snapshot is None:
        return None
    reference, residual = _SMEARING_DELAY_REFERENCES[result.phase_center.kind]
    convention: dict[str, object] = {
        "kinds": [
            kind for kind in ("bandwidth", "time") if snapshot.get(f"{kind}_smearing")
        ],
        "correlator_delay_reference": reference,
        "residual_delay": residual,
    }
    delay_terms = snapshot.get("bandwidth_delay_terms")
    if delay_terms is not None:
        convention["bandwidth_delay_terms"] = [
            str(letter) for letter in cast(Sequence[object], delay_terms)
        ]
    return convention


def _smearing_line(convention: Mapping[str, object]) -> str:
    """Return the plain HISTORY line of :func:`smearing_convention`."""
    line = (
        f"smearing={'+'.join(cast(list[str], convention['kinds']))};"
        f"correlator_delay_reference={convention['correlator_delay_reference']};"
        f"residual_delay={convention['residual_delay']}"
    )
    if "bandwidth_delay_terms" in convention:
        listed = cast(list[str], convention["bandwidth_delay_terms"])
        line += f";bandwidth_delay_terms={'+'.join(listed) or 'none'}"
    return line


def _original_phase_lines(result: SimulationResult) -> tuple[str, str]:
    """The two plain HISTORY lines naming the source phase model."""
    phase = result.phase_center
    if type(phase) is TrackedPhaseCenter:
        return (
            f"original_phase_model=tracked-{phase.frame}-time_dependent",
            f"visibility_convention={TRACKED_EXPORT_VISIBILITY_CONVENTION}",
        )
    return (
        "original_phase_model=zenith_drift-altaz-time_dependent",
        f"visibility_convention={EXPORT_VISIBILITY_CONVENTION}",
    )


def _projection_history(
    result: SimulationResult,
    phase_center: ProjectedPhaseCenter,
    *,
    format_name: str,
    export_pol_convention: str,
    stored_visibility_dtype: str,
    export_feed_label_order: str | None = None,
    normalized_autos: int,
    reader_version_line: str,
    antenna_number_offset: int | None = None,
    uvfits_precision: str | None = None,
    uvfits_other_images: int | None = None,
) -> tuple[tuple[str, ...], str]:
    input_dtype = result.visibilities.dtype.name
    lossy = input_dtype == "complex128" and stored_visibility_dtype == "complex64"
    # Present only when the UVFITS antenna-number choice was made and matters,
    # so every other file keeps its lines and its record.
    antenna_number_lines: tuple[str, ...] = ()
    if antenna_number_offset is not None:
        antenna_number_lines = (
            "uvfits_antenna_numbers="
            + ("add_one" if antenna_number_offset else "keep"),
            f"antenna_number_offset={antenna_number_offset}"
            + (
                ";file_number=resolved_number+1;resolved_number=file_number-1"
                if antenna_number_offset
                else ""
            ),
        )
    # Present only when a UVFITS data precision was stated (always, for a
    # double-precision result, where it is required), so a file that stated
    # none keeps its lines and its record.
    precision_lines: tuple[str, ...] = ()
    if uvfits_precision is not None:
        precision_lines = (f"uvfits_precision={uvfits_precision}",)
    # Neither format has a place for component provenance, and
    # a summed hybrid visibility is not reconstructible from the file, so the
    # component list is stated in plain HISTORY text as well as inside the
    # projection record.  Both sequences are bounded by the two-component
    # limit and by the validated ``SolverResultProvenance``.
    # Present only for linear feeds, where the label order is a stated choice.
    feed_label_lines: tuple[str, ...] = ()
    if export_feed_label_order is not None:
        feed_label_lines = (_EXPORT_FEED_LABEL_ORDER_LINES[export_feed_label_order],)
    # Present only for a smeared run, so every other file keeps its bytes.
    smearing = smearing_convention(result)
    smearing_lines = () if smearing is None else (_smearing_line(smearing),)
    solver = result.solver
    components = ",".join(solver.components)
    element_counts = ",".join(str(count) for count in solver.component_element_counts)
    # UVFITS and MS keep history lines naming the m-mode/frame/harmonic
    # conventions.  They are plain lines rather than only fields of the
    # projection record so a reader of the history alone sees them.  A ``rime`` result
    # emits none of them, which is what keeps its serialization byte-identical.
    solver_convention_lines: tuple[str, ...] = ()
    if solver.solver == MMODE_SOLVER_KEY:
        snapshot = solver.as_mapping()
        solver_convention_lines = (
            f"mmode_convention={snapshot['convention']}",
            f"mmode_time_grid_convention={snapshot['time_grid_convention']}",
            f"mmode_frame_model={snapshot['frame_model']}",
            f"mmode_harmonic_convention={snapshot['harmonic_convention']}",
            f"mmode_stokes_v_basis_bridge={snapshot['stokes_v_basis_bridge']}",
        )
    history = (
        tuple(result.history)
        + (
            f"radiosim_version={result.radiosim_version}",
            f"standard_format={format_name}",
            f"sky_representation={solver.sky_representation}",
        )
        + solver_convention_lines
        + (
            f"solver_components={components}",
            f"solver_component_element_counts={element_counts}",
            f"input_visibility_dtype={input_dtype}",
            f"stored_visibility_dtype={stored_visibility_dtype}",
            f"lossy_visibility_conversion={'true' if lossy else 'false'}",
            *precision_lines,
            *antenna_number_lines,
            f"input_weight_dtype={result.weights.dtype.name}",
            "stored_weight_dtype=float32",
            f"normalized_parallel_auto_samples={normalized_autos}",
            f"source_scientific_sha256={result.scientific_sha256}",
            f"source_provenance_sha256={result.provenance_sha256}",
            *_original_phase_lines(result),
            *smearing_lines,
            _EXPORT_POL_CONVENTION_LINES[export_pol_convention],
            *feed_label_lines,
            f"receptor_frame={result.receptors.frame or 'not_named'}",
            _FEED_METADATA_LINE,
            "full_provenance=available-in-hdf5-or-summary-metadata",
        )
    )
    record: dict[str, object] = {
        "schema": PROJECTED_PHASE_SCHEMA,
        "export_pol_convention": export_pol_convention,
        "projected_phase": _json_tree(phase_center.to_snapshot()),
        "source_scientific_sha256": result.scientific_sha256,
        "source_provenance_sha256": result.provenance_sha256,
        "input_visibility_dtype": input_dtype,
        "stored_visibility_dtype": stored_visibility_dtype,
        "input_weight_dtype": result.weights.dtype.name,
        "stored_weight_dtype": "float32",
        "polarization_basis": result.polarization_basis,
        "receptor_sha256": result.receptors.provenance.receptor_sha256,
        "instrument": _json_tree(result.instrument.to_snapshot()),
        "beam": _json_tree(result.beam_state.to_snapshot()),
        "solver": _json_tree(result.solver.to_snapshot()),
    }
    if antenna_number_offset is not None:
        record["antenna_number_offset"] = antenna_number_offset
    if export_feed_label_order is not None:
        record["export_feed_label_order"] = export_feed_label_order
    if uvfits_precision is not None:
        record["uvfits_precision"] = uvfits_precision
    if smearing is not None:
        record["smearing"] = smearing
    # Present only for a noisy result, so every noiseless file keeps its
    # record.  The reader needs it to undo the ``avg`` factor on the weights.
    weights_choice = noise_weights_export(result)
    if weights_choice is not None:
        record["noise_weights_export"] = weights_choice
    ordered_solver = solver.solver == MMODE_SOLVER_KEY
    # The readers bound the HISTORY they accept (see ``_PROJECTION_HISTORY_LIMIT``),
    # so the record is shortened, in this fixed order, until every reader's own
    # count of what it will read fits; each later stage keeps the previous one's
    # omissions.  1: the instrument and beam snapshots become stubs (the only
    # shortening there was before, so a file it produced keeps its bytes);
    # 2: the instrument stub drops the telescope name; 3: the earlier history
    # lines become one line giving their count and SHA-256.  Every omitted item
    # is in the HDF5 result and the summary metadata.  What is left after stage
    # 3 is fixed text, digests and the bounded solver and phase snapshots.
    # A UVFITS file is also bounded by the reader's primary-header scan (see
    # ``UVFITS_MAX_PRIMARY_HEADER_CARDS``): its HISTORY card images and the
    # header's other cards (``uvfits_other_images``) are counted at each stage
    # too, so many short history lines are collapsed by stage 3 as well.
    if format_name == "uvfits" and uvfits_other_images is None:
        raise ValueError("a UVFITS projection needs its other header card count")
    header_images = 0
    stages = (
        (record, history),
        (_omit_instrument_and_beam(record, result), history),
        (_omit_instrument_name(record, result), history),
        (
            _omit_instrument_name(record, result),
            _omit_result_history(result) + history[len(result.history) :],
        ),
    )
    for stage_record, stage_lines in stages:
        encoded = _encode_projection_record(stage_record, ordered_solver=ordered_solver)
        stage_history = stage_lines
        if format_name == "uvfits":
            # A FITS header card holds printable ASCII only.  The record is
            # JSON, whose ``\uXXXX`` escapes decode to the same strings; a
            # plain line that needs escaping becomes one JSON string line.
            encoded = _escape_outside_printable_ascii(encoded)
            stage_history = tuple(_uvfits_history_line(line) for line in stage_lines)
        projection_line = PROJECTION_HISTORY_PREFIX + encoded
        complete_history = "\n".join(stage_history + (projection_line,))
        try:
            _ = complete_history.encode("utf-8", errors="strict")
        except UnicodeEncodeError as exc:
            raise FormatRepresentationError(
                "standard projection HISTORY must be strict UTF-8"
            ) from exc
        if "\x00" in complete_history:
            raise FormatRepresentationError(
                "standard projection HISTORY must not contain NUL"
            )
        if uvfits_other_images is not None:
            header_images = uvfits_other_images + uvfits_history_header_images(
                stage_history + (projection_line,)
            )
        if (
            (
                _reader_history_bytes(
                    complete_history,
                    format_name=format_name,
                    reader_version_line=reader_version_line,
                )
                <= _PROJECTION_HISTORY_LIMIT
            )
            and (
                uvfits_other_images is None
                or header_images <= UVFITS_MAX_PRIMARY_HEADER_CARDS
            )
            and (
                # pyuvdata writes one Measurement Set HISTORY row per line, and the
                # reader refuses more than MS_HISTORY_ROWS_LIMIT rows.
                format_name != "ms"
                or len(complete_history.splitlines()) <= MS_HISTORY_ROWS_LIMIT
            )
        ):
            return stage_history, projection_line
    if uvfits_other_images is not None and (
        header_images > UVFITS_MAX_PRIMARY_HEADER_CARDS
    ):
        raise FormatRepresentationError(
            "UVFITS primary header would hold "
            f"{header_images} card images even with every omittable item "
            f"omitted ({uvfits_other_images} of them not HISTORY), more than the "
            f"{UVFITS_MAX_PRIMARY_HEADER_CARDS} that fit in the "
            f"{UVFITS_MAX_PRIMARY_HEADER_BYTES} bytes the UVFITS reader scans"
        )
    raise FormatRepresentationError(
        "standard projection HISTORY exceeds 16000 UTF-8 bytes "
        "even with every omittable item omitted"
    )


_OMITTED_PROVENANCE: Final = "available in HDF5 or summary metadata"
# A UVFITS HISTORY line holding a character outside printable ASCII is written
# as this prefix and the line as a JSON string literal, in which the backslash,
# the quote, the space and every character outside printable ASCII are escaped.
# ``json.loads`` of the rest of such a line (its 72-character cards joined)
# gives the original line back exactly; a line of printable ASCII that does not
# start with the prefix is written as it is.
UVFITS_ESCAPED_HISTORY_PREFIX: Final = "RADIOSIM_HISTORY_LINE_JSON="


def _is_printable_ascii(text: str) -> bool:
    return all(" " <= character <= "~" for character in text)


def _uvfits_history_line(line: str) -> str:
    """Return ``line`` as one UVFITS HISTORY line that reads back unambiguously."""
    if _is_printable_ascii(line) and not line.startswith(UVFITS_ESCAPED_HISTORY_PREFIX):
        return line
    literal = json.dumps(line, ensure_ascii=True)
    # ``json.dumps`` leaves DEL and the space as they are.  The space is escaped
    # so that no reader's stripping of a card's trailing blanks can change it.
    return UVFITS_ESCAPED_HISTORY_PREFIX + literal.replace("\x7f", "\\u007f").replace(
        " ", "\\u0020"
    )


def _escape_outside_printable_ascii(text: str) -> str:
    """Write each character outside printable ASCII as a JSON ``\\uXXXX`` escape.

    Used on the projection record, which is JSON: a character outside
    printable ASCII can stand only inside one of its strings there.  A
    character above U+FFFF becomes its UTF-16 surrogate pair, as JSON writes
    it.
    """
    if _is_printable_ascii(text):
        return text
    pieces: list[str] = []
    for character in text:
        if " " <= character <= "~":
            pieces.append(character)
            continue
        code = ord(character)
        if code > 0xFFFF:
            code -= 0x10000
            pieces.append(f"\\u{0xD800 | (code >> 10):04x}")
            pieces.append(f"\\u{0xDC00 | (code & 0x3FF):04x}")
        else:
            pieces.append(f"\\u{code:04x}")
    return "".join(pieces)


def _omit_instrument_and_beam(
    record: Mapping[str, object],
    result: SimulationResult,
) -> dict[str, object]:
    shortened = dict(record)
    shortened["instrument"] = {
        "name": result.instrument.name,
        "instrument_sha256": result.instrument.provenance.instrument_sha256,
    }
    shortened["beam"] = {
        "provenance_omitted": True,
        "full_provenance": _OMITTED_PROVENANCE,
    }
    shortened["provenance_omitted"] = True
    return shortened


def _omit_instrument_name(
    record: Mapping[str, object],
    result: SimulationResult,
) -> dict[str, object]:
    shortened = _omit_instrument_and_beam(record, result)
    shortened["instrument"] = {
        "instrument_sha256": result.instrument.provenance.instrument_sha256,
        "name_omitted": True,
        "full_provenance": _OMITTED_PROVENANCE,
    }
    return shortened


def _omit_result_history(result: SimulationResult) -> tuple[str, ...]:
    if not result.history:
        return ()
    digest = hashlib.sha256("\n".join(result.history).encode("utf-8")).hexdigest()
    return (
        f"result_history_omitted=lines:{len(result.history)};sha256:{digest};"
        "full_history=available-in-hdf5-or-summary-metadata",
    )


def _reader_history_bytes(
    history: str,
    *,
    format_name: str,
    reader_version_line: str,
) -> int:
    """Return the largest HISTORY byte count a RadioSim reader will measure.

    Each reader compares its own count with ``_PROJECTION_HISTORY_LIMIT``, and
    none of them counts the text this module joins:

    * UVFITS: pyuvdata writes one ``add_history`` per line, which Astropy cuts
      into 72-character cards.  The header screen joins the right-stripped card
      values with newlines; pyuvdata's reader joins the card values and appends
      its version line.
    * Measurement Set: pyuvdata writes one ``HISTORY`` row per line.  The table
      screen counts the messages and one newline between rows; pyuvdata's
      reader adds its measurement-set framing, one newline per row and its
      version line.
    """
    lines = history.splitlines()
    if format_name == "uvfits":
        fits = import_module("astropy.io.fits")
        header = fits.Header()
        for line in lines:
            header.add_history(line)
        cards = [card for card in header.cards if card.keyword == "HISTORY"]
        screened = "\n".join(card.image[8:].rstrip(" ") for card in cards)
        loaded = str(header["HISTORY"]) + reader_version_line
        return max(len(screened.encode()), len(loaded.encode()))
    screened_ms = "\n".join(lines)
    loaded_ms = (
        _PYUVDATA_MS_HISTORY_FRAME
        + "".join(f"{line}\n" for line in lines)
        + reader_version_line
    )
    return max(len(screened_ms.encode()), len(loaded_ms.encode()))


def _stored_visibility_dtype(
    result: SimulationResult,
    *,
    format_name: Literal["ms", "uvfits"],
    uvfits_precision: str | None = None,
) -> np.dtype[Any]:
    """Return the complex dtype the file stores.

    The Measurement Set ``DATA`` column pyuvdata writes is single-precision
    ``Complex``, so an MS stores ``complex64`` whatever the result precision.
    UVFITS stores the stated ``uvfits_precision``, or the result dtype of a
    ``complex64`` result that states none.
    """
    if format_name == "ms":
        return np.dtype("complex64")
    if uvfits_precision is not None:
        return _UVFITS_PRECISION_DTYPES[uvfits_precision]
    return result.visibilities.dtype


# The dtype the convention mapping and the phasing run in, for either format and
# either result precision.  A cube cast to ``complex64`` before phasing would be
# rounded twice: once by that cast and once more by pyuvdata's in-place phase
# multiply.
_PHASING_VISIBILITY_DTYPE: Final = np.dtype("complex128")

#: How a UVFITS export writes the antenna numbers: as they are, or each plus 1.
UvfitsAntennaNumbers = Literal["keep", "add_one"]
#: The floating-point width a UVFITS export stores the visibilities in.
UvfitsPrecision = Literal["float32", "float64"]
UVFITS_ANTENNA_NUMBER_CHOICES: Final = ("keep", "add_one")
UVFITS_PRECISION_CHOICES: Final = ("float32", "float64")
# pyuvdata stores UVFITS antenna numbers in float32 random-group parameters,
# which hold every integer up to 2**24 exactly (see ``radiosim.io.uvfits``).
UVFITS_MAX_ANTENNA_NUMBER: Final = 16_777_216
_UVFITS_PRECISION_DTYPES: Final[Mapping[str, np.dtype[Any]]] = MappingProxyType(
    {"float32": np.dtype("complex64"), "float64": np.dtype("complex128")}
)
_ANTENNA_NUMBERS_REQUIRED: Final = (
    "uvfits_antenna_numbers is required because the antenna numbers include 0, "
    "on which CASA 6.7.6 importuvfits failed in every case measured: state "
    "'keep' to write the numbers as they are, or 'add_one' to write every "
    "number plus 1, which CASA 6.7.6 importuvfits imported in every case "
    "measured (the file records the choice; CLI --uvfits-antenna-numbers)"
)
_PRECISION_REQUIRED: Final = (
    "uvfits_precision is required because the result is double precision "
    "(complex128): state 'float64' to store it as it is (CASA 6.7.6 "
    "importuvfits refuses such a file) or 'float32' to round each real and "
    "imaginary part once to single precision (CLI --uvfits-precision)"
)


_EXPORT_POL_CONVENTION_REQUIRED: Final = (
    "export_pol_convention is required for a Measurement Set or UVFITS result: "
    "state 'sum' to store the visibilities as computed (Stokes I = XX + YY, "
    "the convention of RadioSim's own results, pyuvdata and pyuvsim) or 'avg' "
    "to store every correlation multiplied by exactly 2 (Stokes I = "
    "(XX + YY) / 2, the convention CASA forms Stokes I with); the file declares "
    "the choice through pyuvdata's pol_convention (CLI --export-pol-convention)"
)


def export_pol_convention_failures(export_pol_convention: object) -> list[str]:
    """Return what the Measurement Set and UVFITS convention choice leaves open.

    The choice has no default: ``None`` is refused, and so is any value other
    than ``"sum"`` or ``"avg"``.
    """
    if export_pol_convention is None:
        return [_EXPORT_POL_CONVENTION_REQUIRED]
    if (
        type(export_pol_convention) is not str
        or export_pol_convention not in EXPORT_POL_CONVENTION_CHOICES
    ):
        return [
            "export_pol_convention must be 'sum' or 'avg', not "
            f"{export_pol_convention!r}"
        ]
    return []


def apply_export_pol_convention(
    uvdata: Any,
    export_pol_convention: ExportPolConvention,
    *,
    weights_meaning: str,
) -> None:
    """Scale and declare a projected ``UVData`` for the file, in place.

    The projection holds the ``sum`` convention and declares it; this is the
    one step that applies the chosen file convention, run by each writer just
    before pyuvdata writes the file.  ``avg`` multiplies every correlation by
    exactly 2; ``sum`` leaves the data unchanged.  Either way the convention
    is set as pyuvdata's ``pol_convention``, which pyuvdata writes as UVFITS
    ``POLCONV`` and Measurement Set ``pyuvdata_polconv``.

    ``weights_meaning`` is what the projection's ``nsample_array`` holds.
    Inverse-variance weights belong to the visibilities they weight, so under
    ``avg`` they are multiplied by exactly ``1/4``; sample counts are left
    alone.  The reader multiplies by 4 again.
    """
    failures = export_pol_convention_failures(export_pol_convention)
    if failures:
        raise FormatRepresentationError("; ".join(failures))
    if weights_meaning not in WEIGHTS_MEANING_CHOICES:
        raise FormatRepresentationError(
            f"weights_meaning must be 'sample_count' or 'inverse_variance', not "
            f"{weights_meaning!r}"
        )
    if uvdata.pol_convention != "sum":
        raise FormatRepresentationError(
            "the projected UVData must hold the sum convention before export"
        )
    scale = _EXPORT_POL_CONVENTION_SCALE[export_pol_convention]
    if scale != 1.0:
        data = np.asarray(uvdata.data_array)
        if not np.all(np.isfinite(data * scale)):
            raise FormatRepresentationError(
                f"export_pol_convention {export_pol_convention!r} overflows the "
                f"stored {data.dtype.name} visibilities"
            )
        uvdata.data_array = scale_by_power_of_two(data, scale)
        if weights_meaning == "inverse_variance":
            uvdata.nsample_array = _scale_weights_by_power_of_two(
                np.asarray(uvdata.nsample_array), 1.0 / (scale * scale)
            )
    uvdata.pol_convention = export_pol_convention


def _scale_weights_by_power_of_two(weights: np.ndarray, factor: float) -> np.ndarray:
    """Return real ``weights`` times a power of two, refusing any inexact result.

    ``factor`` is ``1/4`` on export and ``4`` on read, so the product is exact
    unless it leaves the normal range of the weight dtype.
    """
    scaled = weights * weights.dtype.type(factor)
    tiny = np.finfo(weights.dtype).tiny
    nonzero = weights != 0.0
    if not np.all(np.isfinite(scaled)) or np.any(np.abs(scaled[nonzero]) < tiny):
        raise FormatRepresentationError(
            "inverse-variance weights leave the normal float range when the avg "
            "convention is applied or undone"
        )
    return scaled


def noise_weights_export(result: SimulationResult) -> str | None:
    """Return the ``noise.weights_export`` choice of a noisy result, or ``None``."""
    if not result.noise:
        return None
    noise = result.resolved_config.get("noise")
    if not isinstance(noise, Mapping):
        raise FormatRepresentationError(
            "a noisy result must record noise.weights_export in its configuration"
        )
    choice = cast(Mapping[str, object], noise).get("weights_export")
    if choice not in WEIGHTS_MEANING_CHOICES:
        raise FormatRepresentationError(
            f"noise.weights_export {choice!r} is not 'sample_count' or "
            "'inverse_variance'"
        )
    return cast(str, choice)


def weights_meaning(result: SimulationResult) -> str:
    """Return what the UVFITS and MS weights of ``result`` mean.

    ``sample_count`` without noise; otherwise the ``noise.weights_export``
    choice.
    """
    return noise_weights_export(result) or "sample_count"


def noise_sigma_per_part(result: SimulationResult) -> np.ndarray | None:
    """Return the noise sigma of one real or imaginary part, ``sum`` convention.

    ``result.noise_sigma`` is the sigma of the complex noise,
    ``sqrt(E|n|^2)``.  Where the noise is complex (every correlation of a
    cross baseline and the cross-hand correlations of an autocorrelation) it
    is split evenly between the two parts, so each part has
    ``noise_sigma / sqrt(2)``.  A parallel-hand autocorrelation is real: its
    noise sits in the real part alone, which therefore keeps
    ``noise_sigma``.  This per-part sigma is what the Measurement Set
    ``SIGMA`` columns hold (CASA's convention, where a cross-correlation has
    ``SIGMA = 1/sqrt(2 dnu dt)`` and an autocorrelation ``1/sqrt(dnu dt)``).
    Under a correlated ``noise.model`` the strong-source term splits the two
    parts unevenly; ``noise_sigma / sqrt(2)`` is then their root mean square.

    The array is ``(T, B, F, 4)`` float64 in canonical correlation order, or
    ``None`` for a result without noise.
    """
    if not result.noise or result.noise_sigma is None:
        return None
    sigma = np.array(result.noise_sigma, dtype=np.float64, copy=True)
    divisor = np.full(sigma.shape[1:], math.sqrt(2.0))
    for index, baseline in enumerate(result.selection.baselines):
        if baseline.ant1 == baseline.ant2:
            # Parallel hands (canonical positions 0 and 3) are real.
            divisor[index, :, 0] = 1.0
            divisor[index, :, 3] = 1.0
    return sigma / divisor[None]


def exported_noise_sigma(
    result: SimulationResult, export_pol_convention: ExportPolConvention
) -> np.ndarray | None:
    """Return the per-part noise sigma in the file convention, canonical order.

    :func:`noise_sigma_per_part` scaled by the file convention: ``avg``
    doubles every correlation, so it doubles every sigma too.  ``None`` for a
    result without noise.
    """
    sigma = noise_sigma_per_part(result)
    if sigma is None:
        return None
    return sigma * _EXPORT_POL_CONVENTION_SCALE[export_pol_convention]


def export_weights(result: SimulationResult) -> np.ndarray:
    """Return the ``(T, B, F, 4)`` float32 projection weights, ``sum`` convention.

    Without noise, and with ``noise.weights_export: sample_count``, they are the
    result's sample counts.  With ``inverse_variance`` they are
    ``1 / sigma_part**2`` (:func:`noise_sigma_per_part`) of the ``sum``
    visibilities.  :func:`apply_export_pol_convention` quarters them in an
    ``avg`` file and the reader restores them.
    """
    if weights_meaning(result) != "inverse_variance":
        return np.array(
            result.weights, dtype=np.float32, order="C", copy=True, subok=False
        )
    sigma = cast(np.ndarray, noise_sigma_per_part(result))
    if np.any(sigma <= 0.0):
        raise FormatRepresentationError(
            "inverse_variance weights need a nonzero noise sigma on every visibility"
        )
    weights = 1.0 / np.square(sigma)
    if not np.all(np.isfinite(weights.astype(np.float32))):
        raise FormatRepresentationError(
            "inverse_variance weights overflow float32 for this noise sigma"
        )
    return np.ascontiguousarray(weights, dtype=np.float32)


def scale_by_power_of_two(data: np.ndarray, factor: float) -> np.ndarray:
    """Return complex ``data`` times a power of two, part by part.

    The real and imaginary parts are scaled separately (``ldexp`` on the
    interleaved parts), so the result is exact (barring overflow) and keeps
    the sign of every zero part, which a complex-by-complex product does not
    (``(a + ib)(2 + 0i)`` has real part ``2a - 0b``).  The dtype is kept.
    """
    if not math.isfinite(factor) or factor <= 0.0 or math.frexp(factor)[0] != 0.5:
        raise ValueError("factor must be a positive power of two")
    exponent = np.int32(math.frexp(factor)[1] - 1)
    complex_dtype = np.dtype(data.dtype)
    part_dtype = np.finfo(complex_dtype).dtype
    parts = np.ascontiguousarray(data).view(part_dtype)
    scaled = np.ldexp(parts, exponent)
    if scaled.dtype != part_dtype:
        raise TypeError("power-of-two scaling changed the visibility dtype")
    return scaled.view(complex_dtype).reshape(data.shape)


#: The plain HISTORY line stating how the per-antenna feed metadata were chosen.
_FEED_METADATA_LINE: Final = (
    "feed_metadata=per_antenna;feed_angle=output_basis_feeds_north_through_east;"
    "mount_type=pyuvdata_convention_of_the_simulated_receptor_frame;"
    "celestial=equatorial;az_za=alt-az_or_nasmyth;ludwig3=fixed;"
    "unspecified_mount=other"
)

_EXPORT_FEED_LABEL_ORDER_REQUIRED: Final = (
    "export_feed_label_order is required for a Measurement Set or UVFITS "
    "result with linear feeds: state 'x_east' to write the feed RadioSim calls "
    "X (east at zero feed rotation) as the file's x feed, the order of "
    "RadioSim's own results, pyuvdata and pyuvsim, or 'x_north' to write the "
    "feed RadioSim calls Y (north) as the file's x feed, swapping XX with YY "
    "and XY with YX, the IAU order CASA uses (CLI --export-feed-label-order)"
)


def export_feed_label_order_failures(
    export_feed_label_order: object, *, polarization_basis: object
) -> list[str]:
    """Return what the linear-feed label order choice leaves open.

    The choice is required, with no default, when ``polarization_basis`` is
    ``linear_xy`` and refused for ``circular_rl``, whose ``R``/``L`` labels
    it cannot change.  A ``polarization_basis`` of ``None`` (not yet known)
    checks only a stated value.
    """
    if polarization_basis == "circular_rl":
        if export_feed_label_order is not None:
            return [
                "export_feed_label_order applies to linear feeds only; this "
                "result reports circular_rl, whose R and L labels it cannot change"
            ]
        return []
    if export_feed_label_order is None:
        return [] if polarization_basis is None else [_EXPORT_FEED_LABEL_ORDER_REQUIRED]
    if (
        type(export_feed_label_order) is not str
        or export_feed_label_order not in EXPORT_FEED_LABEL_ORDER_CHOICES
    ):
        return [
            "export_feed_label_order must be 'x_east' or 'x_north', not "
            f"{export_feed_label_order!r}"
        ]
    return []


@dataclass(frozen=True, slots=True)
class ExportedFeed:
    """One antenna's feed metadata as an export writes it.

    ``mount_type`` is a pyuvdata ``Telescope.mount_type`` value and
    ``feed_angle_rad`` the angles of the output-basis feeds in RadioSim's own
    order (``x``, ``y`` or ``r``, ``l``), both chosen so that a reader that
    applies pyuvdata's documented convention for ``mount_type`` recovers the
    receptor orientation the solver simulated.  ``resolved_mount_type`` is the
    instrument's own mount (``None`` when unspecified).
    """

    antenna_number: int
    antenna_name: str
    resolved_mount_type: str | None
    mount_type: str
    feed_angle_rad: tuple[float, float]


#: The pyuvdata mount label for an antenna whose mount is unspecified:
#: pyuvdata's own value for unknown optics (UVFITS ``MNTSTA`` 8, which CASA
#: 6.7.6 ``importuvfits`` reads as ``BIZARRE``).  pyuvdata stores feed angles
#: only together with a mount type, so the field cannot be left empty while the
#: feed angles are written.
UNSPECIFIED_MOUNT_LABEL: Final = "other"


def exported_feeds(result: SimulationResult) -> tuple[ExportedFeed, ...]:
    """Return each antenna's exported mount label and feed angles.

    This is :func:`planned_exported_feeds` applied to the result's own
    instrument, receptors, beam state and output basis.

    The label follows the receptor frame the solver simulated, not only the
    instrument's mount, because ``receptors.frame`` decides how each antenna's
    feeds sit on the sky (owner decisions D01 and D07):

    * an unspecified mount: ``other`` (no claim about the optics);
    * an ``equatorial`` mount, never rotated by the frame: ``equatorial``;
    * a full-efield beam (fixed mount), never rotated by the frame: ``fixed``;
    * no frame named (the result cannot depend on it): the instrument's mount;
    * ``celestial``: ``equatorial``, feeds fixed to apparent celestial north;
    * ``az_za``: ``alt-az`` (``fixed`` and ``alt-az`` mounts) or the Nasmyth
      mount itself, feeds on each direction's vertical circle, plus or minus
      its elevation;
    * ``ludwig3``: ``fixed``, Ludwig-3 about the zenith.  An ``alt-az`` or
      Nasmyth dish parked at the zenith is fixed for the run; its ground feed
      angle adds the parked feed angle and ``+/- pi/2`` (the Nasmyth term at
      elevation ``pi/2``).  A boresight moved by a pointing offset has no
      pyuvdata label and is refused.

    The feed angles are those of the output-basis feeds (``H C = M_out
    R(chi)``, so the native basis does not change them): ``(pi/2 + r, r)`` for
    ``linear_xy`` and ``(r, r)`` for ``circular_rl``, with ``r`` the feed
    rotation plus the offset above.

    Raises
    ------
    FormatRepresentationError
        A ``ludwig3`` antenna whose boresight a pointing offset moves.
    """
    rows, refused = _exported_feed_rows(
        instrument=result.instrument,
        receptors=result.receptors,
        beam_assignments=result.beam_state.resolved,
        polarization_basis=result.polarization_basis,
    )
    if refused:
        raise FormatRepresentationError(_moved_boresight_failure(refused))
    return rows


def _moved_boresight_failure(refused: Sequence[str]) -> str:
    return (
        "receptors.frame 'ludwig3' with a pointing offset has no pyuvdata "
        f"mount label: antenna(s) {', '.join(refused)} have feeds "
        "co-polar about a boresight other than the zenith, which neither "
        "'fixed' (about the zenith) nor 'alt-az' (each direction's vertical "
        "circle) describes, so the export is refused rather than written "
        "with feed metadata a reader would apply wrongly"
    )


class UvfitsFixedMountWarning(UserWarning):
    """A UVFITS file records an antenna's mount as ``fixed`` (``MNTSTA`` 7).

    pyuvdata reads ``MNTSTA`` 7 back as ``fixed`` with the written feed
    angles; CASA 6.7.6 ``importuvfits`` reads it as ``ALT-AZ+BWG-L`` (a
    beam-waveguide alt-az dish), and AIPS defines no such code.
    """


#: How many antenna names the fixed-mount warning lists before it counts.
_FIXED_MOUNT_NAMES_SHOWN: Final = 5


def warn_uvfits_fixed_mounts(antenna_names: Sequence[str]) -> None:
    """Caution that a UVFITS file will record mount ``fixed``.

    An antenna is written ``fixed`` under ``receptors.frame`` ``ludwig3``
    (an alt-az, Nasmyth or fixed mount), with a full-efield beam (a fixed
    mount), or with a fixed mount and no frame named.  pyuvdata
    writes such a mount as ``MNTSTA`` 7 and reads it back as ``fixed``; CASA's
    importer reads that code as another mount and would apply the feed angles
    against the wrong frame.  Nothing is warned about when ``antenna_names``
    is empty.

    :meth:`radiosim.Simulator.save` silences the writer's call when
    :meth:`radiosim.Simulator.check_result_format` already warned for the run.
    """
    if not antenna_names:
        return
    shown = ", ".join(repr(name) for name in antenna_names[:_FIXED_MOUNT_NAMES_SHOWN])
    more = len(antenna_names) - _FIXED_MOUNT_NAMES_SHOWN
    if more > 0:
        shown += f" and {more} more"
    warnings.warn(
        f"UVFITS records {len(antenna_names)} antenna(s) ({shown}) with mount "
        "'fixed', which pyuvdata writes as MNTSTA 7 and reads back as 'fixed' "
        "with the written feed angles. CASA 6.7.6 importuvfits reads MNTSTA 7 "
        "as ALT-AZ+BWG-L (a beam-waveguide alt-az dish) and AIPS defines no "
        "such code, so CASA would apply the feed angles against the wrong "
        "frame. For CASA, save a Measurement Set, which records 'fixed'.",
        UvfitsFixedMountWarning,
        stacklevel=2,
    )


def export_feed_failures(
    *,
    instrument: ResolvedInstrument,
    receptors: ResolvedReceptorSet,
    beam_assignments: object,
) -> list[str]:
    """Return the feed-metadata rules a Measurement Set or UVFITS export breaks.

    The rule is decided by the instrument, the resolved receptors and the
    beam assignments alone, so :meth:`radiosim.Simulator.check_result_format`
    applies it before a run and the writer again after it: a
    ``receptors.frame`` ``ludwig3`` antenna whose boresight a pointing offset
    moves.  Both formats apply the same rule.
    """
    _, refused = _exported_feed_rows(
        instrument=instrument,
        receptors=receptors,
        beam_assignments=beam_assignments,
        polarization_basis=receptors.output_basis,
    )
    return [_moved_boresight_failure(refused)] if refused else []


def uvfits_fixed_mount_antennas(
    *,
    instrument: ResolvedInstrument,
    receptors: ResolvedReceptorSet,
    beam_assignments: object,
) -> list[str]:
    """Return the antennas an export will write with mount ``fixed``.

    The input of :func:`warn_uvfits_fixed_mounts` before a run, decided from
    the same instrument, receptors and beam assignments as
    :func:`export_feed_failures`.  An antenna that rule refuses is not listed.
    """
    rows, _ = _exported_feed_rows(
        instrument=instrument,
        receptors=receptors,
        beam_assignments=beam_assignments,
        polarization_basis=receptors.output_basis,
    )
    return [feed.antenna_name for feed in rows if feed.mount_type == "fixed"]


def _exported_feed_rows(
    *,
    instrument: ResolvedInstrument,
    receptors: ResolvedReceptorSet,
    beam_assignments: object,
    polarization_basis: str,
) -> tuple[tuple[ExportedFeed, ...], list[str]]:
    """Return the exported feeds and the antennas no mount label describes."""
    from radiosim.core.receptor import AntennaId as ReceptorAntennaId
    from radiosim.core.receptor import check_parked_feed_angles, receptor_frame_plan

    frame = receptors.frame
    plan = {
        entry.antenna_id: entry
        for entry in receptor_frame_plan(receptors, beam_assignments)
    }
    rows: list[ExportedFeed] = []
    refused: list[str] = []
    for antenna in instrument.antennas:
        antenna_id = ReceptorAntennaId(antenna.id.number, antenna.id.name)
        receptor = receptors.receptor_by_antenna[antenna_id]
        if receptor.single_feed is not None:
            from radiosim.core.receptor import UnsupportedFeedGeometryError

            raise UnsupportedFeedGeometryError(
                f"antenna {antenna.id.name!r} has a single feed "
                "(receptors.*.single_feed). The UVData, UVFITS and Measurement Set "
                "projections publish four correlations and two feeds per antenna, "
                "so this export would give the antenna a feed it does not have; "
                "write the result as HDF5, which keeps the absent products "
                "flagged."
            )
        if receptor.feed_pair is not None:
            from radiosim.core.receptor import UnsupportedFeedGeometryError

            raise UnsupportedFeedGeometryError(
                f"antenna {antenna.id.name!r} has a general feed pair "
                "(receptors.*.feeds). pyuvdata feed metadata records only an "
                "ideal feed at an angle, so this export would label elliptical "
                "or non-orthogonal feeds as ideal ones; write the result as "
                "HDF5 instead."
            )
        entry = plan[antenna_id]
        mount = receptor.mount_type
        offset = 0.0
        if mount is None:
            label = UNSPECIFIED_MOUNT_LABEL
        elif mount == "equatorial":
            label = "equatorial"
        elif not entry.rotated:
            # A full-efield beam: fixed or unspecified mount only (setup
            # refuses any other), never rotated by the frame.
            label = "fixed"
        elif frame is None:
            label = mount
        elif frame == "celestial":
            label = "equatorial"
        elif frame == "az_za":
            label = "alt-az" if mount in ("fixed", "alt-az") else mount
        else:
            if entry.pointing is not None and (
                float(entry.pointing.elevation_offset_rad) != 0.0
                or float(entry.pointing.azimuth_offset_rad) != 0.0
            ):
                refused.append(repr(antenna.id.name))
                continue
            label = "fixed"
            if mount != "fixed":
                parked = receptor.parked_feed_angle_rad
                if parked is None:
                    # Setup's own rule, with its remedy; it raises here, as
                    # setup would, since this antenna needs the angle.
                    check_parked_feed_angles(receptors, beam_assignments)
                    raise FormatRepresentationError(
                        f"antenna {antenna.id.name!r} is parked at the zenith "
                        "under receptors.frame 'ludwig3' and has no parked feed "
                        "angle"
                    )
                nasmyth = {"alt-az": 0.0, "alt-az+nasmyth-r": 1.0}.get(mount, -1.0)
                offset = parked + nasmyth * (math.pi / 2.0)
        rotation = receptor.feed_rotation_rad + offset
        angles = (
            (math.pi / 2.0 + rotation, rotation)
            if polarization_basis == "linear_xy"
            else (rotation, rotation)
        )
        rows.append(
            ExportedFeed(
                antenna_number=antenna.id.number,
                antenna_name=antenna.id.name,
                resolved_mount_type=mount,
                mount_type=label,
                feed_angle_rad=angles,
            )
        )
    return tuple(rows), refused


#: The polarization-axis permutation of the ``x_north`` relabel in pyuvdata's
#: canonical order ``XX, XY, YX, YY``: the file's ``XX`` is RadioSim's ``YY``,
#: its ``XY`` RadioSim's ``YX``, and so on.  It is its own inverse.
_X_NORTH_PERMUTATION: Final = (3, 2, 1, 0)


def apply_export_feed_label_order(
    uvdata: Any, export_feed_label_order: ExportFeedLabelOrder | None
) -> None:
    """Relabel a projected linear ``UVData`` for the file, in place.

    The projection holds RadioSim's ``x_east`` order; this is the one step that
    applies the chosen file order, run by each writer just before pyuvdata
    writes the file.  ``x_north`` swaps the ``XX``/``YY`` and ``XY``/``YX``
    data, flags and sample counts and the two feed angles of every antenna,
    so the file's ``x`` feed is the one RadioSim calls ``Y``; ``x_east``
    changes nothing.  A circular projection takes ``None``.
    """
    basis = basis_for_file_codes(uvdata.polarization_array)
    failures = export_feed_label_order_failures(
        export_feed_label_order, polarization_basis=basis
    )
    if failures:
        raise FormatRepresentationError("; ".join(failures))
    if export_feed_label_order != "x_north":
        return
    codes = [int(code) for code in np.asarray(uvdata.polarization_array)]
    if codes != list(AIPS_CODES_CANONICAL["linear_xy"]):
        raise FormatRepresentationError(
            "the projected UVData must hold the canonical linear correlation order"
        )
    order = list(_X_NORTH_PERMUTATION)
    uvdata.data_array = np.ascontiguousarray(np.asarray(uvdata.data_array)[..., order])
    uvdata.flag_array = np.ascontiguousarray(np.asarray(uvdata.flag_array)[..., order])
    uvdata.nsample_array = np.ascontiguousarray(
        np.asarray(uvdata.nsample_array)[..., order]
    )
    telescope = uvdata.telescope
    if [list(row) for row in np.asarray(telescope.feed_array)] != [["x", "y"]] * int(
        telescope.Nants
    ):
        raise FormatRepresentationError(
            "the projected UVData must hold the feeds ('x', 'y') for every antenna"
        )
    telescope.feed_angle = np.ascontiguousarray(
        np.asarray(telescope.feed_angle, dtype=np.float64)[:, ::-1]
    )


def uvfits_choice_failures(
    antenna_numbers: Sequence[int] | None,
    *,
    result_dtype: str | None,
    uvfits_antenna_numbers: object,
    uvfits_precision: object,
) -> list[str]:
    """Return what a UVFITS export's two stated choices leave unsettled.

    ``uvfits_antenna_numbers`` is required when the numbers include 0 and
    ``uvfits_precision`` when the result is ``complex128``; each may be given
    otherwise.  ``antenna_numbers`` or ``result_dtype`` is ``None`` while it is
    not yet known, and its rule is then left for later.
    """
    failures: list[str] = []
    if uvfits_antenna_numbers is not None and (
        uvfits_antenna_numbers not in UVFITS_ANTENNA_NUMBER_CHOICES
    ):
        failures.append(
            "uvfits_antenna_numbers must be 'keep' or 'add_one', not "
            f"{uvfits_antenna_numbers!r}"
        )
    if uvfits_precision is not None and uvfits_precision not in (
        UVFITS_PRECISION_CHOICES
    ):
        failures.append(
            f"uvfits_precision must be 'float32' or 'float64', not {uvfits_precision!r}"
        )
    if antenna_numbers is not None and len(antenna_numbers) > 0:
        if uvfits_antenna_numbers is None and min(antenna_numbers) == 0:
            failures.append(_ANTENNA_NUMBERS_REQUIRED)
        if (
            uvfits_antenna_numbers == "add_one"
            and max(antenna_numbers) + 1 > UVFITS_MAX_ANTENNA_NUMBER
        ):
            failures.append(
                "uvfits_antenna_numbers 'add_one' would write antenna number "
                f"{max(antenna_numbers) + 1}, above the UVFITS limit "
                f"{UVFITS_MAX_ANTENNA_NUMBER}"
            )
    if result_dtype == "complex128" and uvfits_precision is None:
        failures.append(_PRECISION_REQUIRED)
    return failures


def _enu_to_itrs_rotation(location: Any) -> np.ndarray:
    """Return the matrix whose columns are the site's East, North, Up in ITRS.

    The axes are those of the geodetic latitude and longitude, the ones
    Astropy's ``AltAz`` and pyuvdata's ``ECEF_from_ENU`` use.  Rotating an
    offset directly keeps its own precision; adding the site's geocentric
    vector and subtracting it again rounds the offset to the spacing of
    doubles near 5e6 m, 9.3e-10 m.
    """
    longitude = float(location.lon.rad)
    latitude = float(location.lat.rad)
    sin_lon, cos_lon = math.sin(longitude), math.cos(longitude)
    sin_lat, cos_lat = math.sin(latitude), math.cos(latitude)
    return np.array(
        [
            [-sin_lon, -sin_lat * cos_lon, cos_lat * cos_lon],
            [cos_lon, -sin_lat * sin_lon, cos_lat * sin_lon],
            [0.0, cos_lat, sin_lat],
        ],
        dtype=np.float64,
    )


@dataclass(frozen=True, slots=True)
class _ProjectedGeometry:
    """The file's phase-centre geometry at every sample's two-part UTC instant."""

    #: ``(n_time, n_baseline, 3)`` metres, ``x_ant2 - x_ant1`` on (u, v, w).
    uvw_m: np.ndarray
    #: ``(n_time,)`` local apparent sidereal time, radians.
    lst_rad: np.ndarray
    #: ``(n_time,)`` apparent place and frame position angle, radians, in
    #: pyuvdata's ``phase_center_app_ra`` / ``app_dec`` / ``frame_pa`` sense.
    app_ra_rad: np.ndarray
    app_dec_rad: np.ndarray
    frame_pa_rad: np.ndarray


def _projected_geometry(
    centre: TrackedPhaseCenter,
    *,
    times: Any,
    location: Any,
    baseline_vectors_enu_m: np.ndarray,
) -> _ProjectedGeometry:
    """Evaluate the phased geometry without pyuvdata's one-part Julian dates.

    ``w`` is the solver's own ``s0(t)`` and ``v`` the exact derivative of the
    frame's north (:func:`~radiosim.core.phase_center.phase_center_uvw_axes`).
    pyuvdata instead measures the frame position angle along a 1 degree chord,
    which turns ``u`` and ``v`` about ``w`` by an amount growing like the
    tangent of the declination, and evaluates it at the time rounded to one
    float64 Julian date.
    """
    axes = np.stack(
        [
            phase_center_uvw_axes(centre, times[index], location)
            for index in range(len(times))
        ]
    )
    # ``+ 0.0`` turns a negative zero of an autocorrelation into zero.
    uvw = np.einsum("bj,tkj->tbk", baseline_vectors_enu_m, axes) + 0.0
    v_hat, w_hat = axes[:, 1], axes[:, 2]
    latitude = float(location.lat.rad)
    pole = np.array([0.0, math.cos(latitude), math.sin(latitude)])
    toward_meridian = np.array([0.0, -math.sin(latitude), math.cos(latitude)])
    hour_angle = np.arctan2(-w_hat[:, 0], w_hat @ toward_meridian)
    lst = np.asarray(
        times.sidereal_time("apparent", longitude=location.lon).rad, dtype=np.float64
    )
    return _ProjectedGeometry(
        uvw_m=uvw,
        lst_rad=lst,
        app_ra_rad=np.mod(lst - hour_angle, 2.0 * math.pi),
        app_dec_rad=np.arcsin(np.clip(w_hat @ pole, -1.0, 1.0)),
        # The angle of the frame's north from the apparent north, positive
        # through the apparent east ``pole x w``.
        frame_pa_rad=np.arctan2(
            np.sum(v_hat * np.cross(pole, w_hat), axis=1), v_hat @ pole
        ),
    )


@runs_under_pinned_earth_orientation
def project_simulation_result(
    result: SimulationResult,
    *,
    format: Literal["ms", "uvfits"],
    export_pol_convention: ExportPolConvention | None = None,
    export_feed_label_order: ExportFeedLabelOrder | None = None,
    uvfits_antenna_numbers: UvfitsAntennaNumbers | None = None,
    uvfits_precision: UvfitsPrecision | None = None,
) -> _ProjectedVisibility:
    """Build, explicitly phase, check, and snapshot one standard UVData view.

    ``export_pol_convention`` (``"sum"`` or ``"avg"``, required) is the
    convention the file will store and declare.  The returned ``UVData``
    holds the ``sum`` convention, the one RadioSim computes in, and declares
    it as ``pol_convention="sum"``; a writer applies the file convention with
    :func:`apply_export_pol_convention` just before writing.  The HISTORY and
    the projection record name the file convention, and the returned
    :class:`StandardVisibilityData` (the view a reader returns) holds the
    ``sum`` data.

    The stored data follow pyuvdata's phased convention, not RadioSim's
    internal one: ``conj(V) * exp(+2*pi*i*(b_up - w)*nu/c)``
    (:func:`to_pyuvdata_unprojected_convention`), phased to the Astropy ICRS
    zenith of the first time sample, or to the tracked centre, for which the
    factor is 1.  The ``uvw``, the sidereal times and the phasing are
    evaluated here at the two-part UTC instants of the time grid
    (:func:`_projected_geometry`); ``UVData`` itself keeps one float64 Julian
    date per row, which rounds a time by up to 2.0e-5 s, and the writers put
    the two-part instants back into the file.

    The mapping and the phasing run in ``complex128`` for both formats and both
    result precisions.  A cube the file stores as ``complex64`` (every
    Measurement Set, and a UVFITS file at ``uvfits_precision`` ``float32`` or
    of a ``complex64`` result that states none) is rounded to ``complex64``
    once, after phasing; a UVFITS file at ``float64`` stores the phased cube
    as it is.

    ``uvfits_antenna_numbers`` (required when the numbers include 0) and
    ``uvfits_precision`` (required for a ``complex128`` result) apply to UVFITS
    only; see :func:`uvfits_choice_failures`.  ``add_one`` writes every antenna
    number plus 1 into the pyuvdata object (positions, names and baselines go
    with their antennas); the HISTORY records the offset, and RadioSim's
    reader subtracts it again.

    pyuvdata's LSTs, the first-time zenith and the phasing all depend on
    UT1-UTC and polar motion, so the projection runs under the same pinned
    offline IERS table as the solvers
    (:func:`radiosim.core.iers.pinned_earth_orientation`) and never downloads.
    """
    typed = validate_projection_result(result, format_name=format)
    convention_failures = export_pol_convention_failures(
        export_pol_convention
    ) + export_feed_label_order_failures(
        export_feed_label_order, polarization_basis=typed.polarization_basis
    )
    if convention_failures:
        raise FormatRepresentationError("; ".join(convention_failures))
    file_convention = cast(ExportPolConvention, export_pol_convention)
    feeds = exported_feeds(typed)
    if format == "uvfits":
        warn_uvfits_fixed_mounts(
            [feed.antenna_name for feed in feeds if feed.mount_type == "fixed"]
        )
    resolved_numbers = [antenna.id.number for antenna in typed.instrument.antennas]
    if format == "ms":
        if uvfits_antenna_numbers is not None or uvfits_precision is not None:
            raise ValueError(
                "uvfits_antenna_numbers and uvfits_precision apply to UVFITS only"
            )
    else:
        choice_failures = uvfits_choice_failures(
            resolved_numbers,
            result_dtype=typed.visibilities.dtype.name,
            uvfits_antenna_numbers=uvfits_antenna_numbers,
            uvfits_precision=uvfits_precision,
        )
        if choice_failures:
            raise FormatRepresentationError("; ".join(choice_failures))
    # The offset is recorded whenever the choice changed the numbers or was
    # required; a file that needed no choice and shifted nothing records none.
    antenna_number_offset: int | None = None
    if uvfits_antenna_numbers == "add_one" or (
        uvfits_antenna_numbers == "keep" and min(resolved_numbers) == 0
    ):
        antenna_number_offset = 1 if uvfits_antenna_numbers == "add_one" else 0
    file_offset = antenna_number_offset or 0
    basis = require_polarization_basis(typed.correlations)
    # Normalization runs on the internal cube first; the convention mapping
    # leaves every autocorrelation's factor exactly 1, so it cannot reintroduce
    # an imaginary part into a normalized parallel-hand auto.
    data, normalized_autos = normalize_autocorrelations(typed)
    stored_dtype = _stored_visibility_dtype(
        typed, format_name=format, uvfits_precision=uvfits_precision
    )
    baseline_vectors_enu_m = np.asarray(
        [baseline.vector_enu_m for baseline in typed.selection.baselines],
        dtype=np.float64,
    )
    tracked_centre = (
        typed.phase_center if type(typed.phase_center) is TrackedPhaseCenter else None
    )
    flags = np.array(typed.flags, dtype=np.bool_, order="C", copy=True, subok=False)
    weights = export_weights(typed)

    pyuvdata = import_module("pyuvdata")
    coordinates = import_module("astropy.coordinates")
    units = import_module("astropy.units")
    time_module = import_module("astropy.time")
    earth_location = coordinates.EarthLocation.from_geocentric(
        *typed.instrument.location.itrs_xyz_m,
        unit="m",
    )
    enu = np.asarray(
        [antenna.position_enu_m for antenna in typed.instrument.antennas],
        dtype=np.float64,
    )
    relative_ecef = enu @ _enu_to_itrs_rotation(earth_location).T
    antenna_numbers = [number + file_offset for number in resolved_numbers]
    telescope = pyuvdata.Telescope.new(
        name=typed.instrument.name,
        instrument=typed.instrument.name,
        location=earth_location,
        antenna_positions={
            number: relative_ecef[index] for index, number in enumerate(antenna_numbers)
        },
        antenna_names=[antenna.id.name for antenna in typed.instrument.antennas],
        antenna_numbers=antenna_numbers,
        antenna_diameters=[antenna.diameter_m for antenna in typed.instrument.antennas],
        feed_array=np.tile(
            np.asarray(PYUVDATA_FEEDS[basis], dtype="<U1"),
            (len(antenna_numbers), 1),
        ),
        feed_angle=np.asarray(
            [feed.feed_angle_rad for feed in feeds], dtype=np.float64
        ),
        mount_type=[feed.mount_type for feed in feeds],
        update_from_known=False,
    )
    pairs = [
        (baseline.ant1.number, baseline.ant2.number)
        for baseline in typed.selection.baselines
    ]
    file_pairs = [
        (first + file_offset, second + file_offset) for first, second in pairs
    ]
    time_count, baseline_count, frequency_count, _ = data.shape
    uvdata = pyuvdata.UVData.new(
        freq_array=np.array(typed.frequencies_hz, dtype=np.float64, copy=True),
        polarization_array=list(PYUVDATA_POLARIZATIONS[basis]),
        times=typed.time_grid.to_jd(),
        antpairs=file_pairs,
        telescope=telescope,
        do_blt_outer=True,
        time_axis_faster_than_bls=False,
        update_telescope_from_known=False,
        integration_time=np.array(
            typed.time_grid.integration_time_seconds,
            dtype=np.float64,
            copy=True,
        ),
        channel_width=np.array(
            typed.channel_widths_hz,
            dtype=np.float64,
            copy=True,
        ),
        history="",
        vis_units="Jy",
    )
    uvdata.polarization_array = np.asarray(
        uvdata.polarization_array,
        dtype=np.int64,
    )
    if not np.array_equal(
        uvdata.polarization_array,
        np.asarray(AIPS_CODES_CANONICAL[basis], dtype=np.int64),
    ):
        raise FormatRepresentationError(
            "pyuvdata did not preserve canonical polarization order"
        )
    require_feed_polarization_coupling(uvdata, basis)
    expected_unprojected_uvw = np.tile(
        np.asarray(
            [baseline.vector_enu_m for baseline in typed.selection.baselines],
            dtype=np.float64,
        ),
        (time_count, 1),
    )
    if not np.allclose(
        uvdata.uvw_array,
        expected_unprojected_uvw,
        rtol=0.0,
        atol=1e-6,
    ):
        raise FormatRepresentationError(
            "pyuvdata unprojected UVW disagrees with canonical ant2-ant1 geometry"
        )

    first_time = time_module.Time(
        float(typed.time_grid.utc_jd1[0]),
        float(typed.time_grid.utc_jd2[0]),
        format="jd",
        scale="utc",
    )
    zenith = coordinates.SkyCoord(
        az=0.0 * units.rad,
        alt=(math.pi / 2.0) * units.rad,
        frame=coordinates.AltAz(
            obstime=first_time,
            location=earth_location,
        ),
    ).transform_to(coordinates.ICRS())
    if tracked_centre is None:
        uvdata.phase_to_time(first_time)
    else:
        uvdata.phase(
            lon=math.radians(tracked_centre.ra_deg),
            lat=math.radians(tracked_centre.dec_deg),
            epoch=(
                "J2000"
                if tracked_centre.equinox is None
                else time_module.Time(tracked_centre.equinox)
            ),
            phase_frame=tracked_centre.frame,
            cat_type="sidereal",
            cat_name=tracked_centre.name,
        )
    if len(uvdata.phase_center_catalog) != 1:
        raise FormatRepresentationError(
            "standard projection did not produce exactly one phase catalog"
        )
    catalog = next(iter(uvdata.phase_center_catalog.values()))
    expected_frame = "icrs" if tracked_centre is None else tracked_centre.frame
    if (
        catalog.get("cat_type") != "sidereal"
        or catalog.get("cat_frame") != expected_frame
    ):
        raise FormatRepresentationError(
            f"standard projection did not produce one {expected_frame.upper()} "
            "sidereal catalog"
        )
    longitude = float(catalog["cat_lon"]) % (2.0 * math.pi)
    latitude = float(catalog["cat_lat"])
    expected_lon_lat = (
        [float(zenith.ra.rad) % (2.0 * math.pi), float(zenith.dec.rad)]
        if tracked_centre is None
        else [
            math.radians(tracked_centre.ra_deg) % (2.0 * math.pi),
            math.radians(tracked_centre.dec_deg),
        ]
    )
    if not np.allclose(
        [longitude, latitude],
        expected_lon_lat,
        rtol=0.0,
        atol=1e-12,
    ):
        raise FormatRepresentationError(
            "pyuvdata projected catalog disagrees with the declared phase centre"
        )
    sample_times = typed.time_grid.as_astropy()
    file_centre = (
        TrackedPhaseCenter(
            frame="icrs",
            ra_deg=math.degrees(longitude) % 360.0,
            dec_deg=math.degrees(latitude),
            name=str(catalog["cat_name"]),
        )
        if tracked_centre is None
        else tracked_centre
    )
    geometry = _projected_geometry(
        file_centre,
        times=sample_times,
        location=earth_location,
        baseline_vectors_enu_m=baseline_vectors_enu_m,
    )
    w_m = geometry.uvw_m[:, :, 2]
    # The solver's phase reference: the fixed zenith, or the same ``s0(t)`` the
    # file is phased to, whose difference from ``w`` is zero.
    reference_m = baseline_vectors_enu_m[:, 2] if tracked_centre is None else w_m
    phased = to_pyuvdata_unprojected_convention(
        data,
        baseline_vectors_enu_m=baseline_vectors_enu_m,
        frequencies_hz=np.asarray(typed.frequencies_hz, dtype=np.float64),
        dtype=_PHASING_VISIBILITY_DTYPE,
        reference_projection_m=reference_m - w_m,
    )
    row_shape = (time_count * baseline_count, frequency_count, 4)
    # The one rounding to the file's storage precision, taken after the
    # convention mapping and the phasing have run in ``complex128``.  NumPy
    # rounds the real and imaginary parts to nearest, ties to even.
    uvdata.data_array = np.array(
        phased.reshape(row_shape), dtype=stored_dtype, order="C", copy=True
    )
    uvdata.flag_array = flags.reshape(row_shape)
    uvdata.nsample_array = weights.reshape(row_shape)
    uvdata.uvw_array = geometry.uvw_m.reshape(-1, 3)
    uvdata.lst_array = np.repeat(geometry.lst_rad, baseline_count)
    uvdata.phase_center_app_ra = np.repeat(geometry.app_ra_rad, baseline_count)
    uvdata.phase_center_app_dec = np.repeat(geometry.app_dec_rad, baseline_count)
    uvdata.phase_center_frame_pa = np.repeat(geometry.frame_pa_rad, baseline_count)
    projected_phase = ProjectedPhaseCenter(
        longitude_rad=longitude,
        latitude_rad=latitude,
        reference_utc_jd1=float(typed.time_grid.utc_jd1[0]),
        reference_utc_jd2=float(typed.time_grid.utc_jd2[0]),
        original_phase_snapshot=dict(typed.phase_center.to_snapshot()),
        transformation=(
            PROJECTION_TRANSFORMATION
            if tracked_centre is None
            else TRACKED_PROJECTION_TRANSFORMATION
        ),
        frame=expected_frame,
    )
    if format == "uvfits" and (uvdata.blt_order is not None or uvdata.extra_keywords):
        # Either would add primary-header cards the budget does not count.
        raise FormatRepresentationError(
            "standard projection must not set blt_order or extra_keywords"
        )
    history, projection_line = _projection_history(
        typed,
        projected_phase,
        format_name=format,
        export_pol_convention=file_convention,
        export_feed_label_order=export_feed_label_order,
        stored_visibility_dtype=stored_dtype.name,
        normalized_autos=normalized_autos,
        reader_version_line=str(uvdata.pyuvdata_version_str),
        antenna_number_offset=antenna_number_offset,
        uvfits_precision=uvfits_precision if format == "uvfits" else None,
        uvfits_other_images=(
            uvfits_other_header_images(
                telescope_name=str(uvdata.telescope.name),
                instrument=str(uvdata.telescope.instrument),
                object_name=str(catalog["cat_name"]),
                vis_units=str(uvdata.vis_units),
                frame=str(catalog["cat_frame"]),
                pol_convention=file_convention,
                single_precision=stored_dtype == np.dtype("complex64"),
                baseline_parameter=max(
                    int(np.max(uvdata.ant_1_array)), int(np.max(uvdata.ant_2_array))
                )
                < _PYUVDATA_UVFITS_BASELINE_LIMIT,
            )
            if format == "uvfits"
            else None
        ),
    )
    uvdata.history = "\n".join(history + (projection_line,))
    # The projection is the public in-memory view: it keeps the convention
    # RadioSim computes in and declares it.  Only the file is scaled.
    uvdata.pol_convention = "sum"
    if uvdata.check() is not True:
        raise FormatRepresentationError("UVData.check() did not return success")
    standard = build_standard_visibility_data(
        format=format,
        export_pol_convention=file_convention,
        visibilities=np.asarray(uvdata.data_array).reshape(
            time_count,
            baseline_count,
            frequency_count,
            4,
        ),
        flags=np.asarray(uvdata.flag_array).reshape(
            time_count,
            baseline_count,
            frequency_count,
            4,
        ),
        weights=np.asarray(uvdata.nsample_array, dtype=np.float32).reshape(
            time_count,
            baseline_count,
            frequency_count,
            4,
        ),
        utc_jd1=np.array(typed.time_grid.utc_jd1, dtype=np.float64, copy=True),
        utc_jd2=np.array(typed.time_grid.utc_jd2, dtype=np.float64, copy=True),
        exposure_seconds=np.array(
            typed.time_grid.integration_time_seconds,
            dtype=np.float64,
            copy=True,
        ),
        frequencies_hz=np.array(
            typed.frequencies_hz,
            dtype=np.float64,
            copy=True,
        ),
        channel_widths_hz=np.array(
            typed.channel_widths_hz,
            dtype=np.float64,
            copy=True,
        ),
        correlations=CORRELATION_LABELS[basis],
        antenna1_numbers=np.array(
            [first for first, _second in pairs],
            dtype=np.int64,
        ),
        antenna2_numbers=np.array(
            [second for _first, second in pairs],
            dtype=np.int64,
        ),
        uvw_m=np.asarray(uvdata.uvw_array, dtype=np.float64).reshape(
            time_count,
            baseline_count,
            3,
        ),
        telescope_snapshot=_canonical_telescope_snapshot(typed),
        phase_center=projected_phase,
        history=history + (projection_line,),
        source_scientific_sha256=typed.scientific_sha256,
        source_provenance_sha256=typed.provenance_sha256,
        export_feed_label_order=export_feed_label_order,
        weights_meaning=weights_meaning(typed),
    )
    return _ProjectedVisibility(uvdata=uvdata, data=standard)


def canonical_two_part_jd(
    jd1: np.ndarray, jd2: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return the same instants as a whole ``jd1`` and ``|jd2| <= 0.5``."""
    first = np.asarray(jd1, dtype=np.float64)
    whole = np.rint(first)
    rest = (first - whole) + np.asarray(jd2, dtype=np.float64)
    carry = np.rint(rest)
    return whole + carry, rest - carry


def two_part_difference_seconds(
    observed: StandardVisibilityData, expected: StandardVisibilityData
) -> np.ndarray:
    """Return ``observed - expected`` sample times in seconds.

    The whole-day parts are subtracted first, so the difference does not pass
    through one float64 Julian date.
    """
    return 86400.0 * (
        (observed.utc_jd1 - expected.utc_jd1) + (observed.utc_jd2 - expected.utc_jd2)
    )


@contextmanager
def without_chord_uvw_warning() -> Iterator[None]:
    """Silence pyuvdata's ``uvw`` comparison while it reads a file.

    A file does not hold the frame position angle, so pyuvdata recomputes it
    along a 1 degree chord and warns when the stored ``uvw`` differ from that
    prediction by more than 1 m: 67 m on a 1.8 km baseline 1 degree from the
    pole, for exact ``uvw``.  :func:`warn_uvw_disagreement` then makes the
    comparison without the angle.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="The uvw_array does not match the expected values",
            category=UserWarning,
        )
        yield


def warn_uvw_disagreement(uvdata: Any) -> None:
    """Warn when a loaded ``uvw`` disagrees with the antenna positions.

    Compares ``w`` and the length of ``(u, v)``, which a turn of the axes about
    ``w`` leaves alone, with pyuvdata's 1 m limit.
    """
    expected = uvdata.copy(metadata_only=True)
    expected.set_uvws_from_antenna_positions()
    stored = np.asarray(uvdata.uvw_array, dtype=np.float64)
    wanted = np.asarray(expected.uvw_array, dtype=np.float64)
    worst = max(
        float(np.max(np.abs(stored[:, 2] - wanted[:, 2]))),
        float(
            np.max(
                np.abs(
                    np.hypot(stored[:, 0], stored[:, 1])
                    - np.hypot(wanted[:, 0], wanted[:, 1])
                )
            )
        ),
    )
    if worst > 1.0:
        warnings.warn(
            "standard input uvw disagree with its antenna positions and phase "
            f"centre by {worst:.3g} m in w or in the length of (u, v)",
            UserWarning,
            stacklevel=2,
        )


def enforce_standard_read_limits(
    uvdata: Any,
    limits: StandardReadLimits,
) -> None:
    """Enforce standard visibility limits using metadata-only UVData state."""
    if type(limits) is not StandardReadLimits:
        raise TypeError("limits must be an exact StandardReadLimits")
    counts = {
        "max_times": int(uvdata.Ntimes),
        "max_baselines": int(uvdata.Nbls),
        "max_frequencies": int(uvdata.Nfreqs),
        "max_antennas": int(uvdata.telescope.Nants),
    }
    for field_name, count in counts.items():
        if count <= 0:
            raise UnsafeResultInputError(
                f"standard input has a nonpositive {field_name} axis"
            )
        if count > getattr(limits, field_name):
            raise UnsafeResultInputError(f"standard input exceeds {field_name}")
    if int(uvdata.Npols) != 4:
        raise FormatRepresentationError(
            "standard input must contain exactly four polarizations"
        )
    elements = (
        counts["max_times"] * counts["max_baselines"] * counts["max_frequencies"] * 4
    )
    if elements > limits.max_visibility_elements:
        raise UnsafeResultInputError("standard input exceeds max_visibility_elements")
    worst_case_bytes = elements * (
        np.dtype("complex128").itemsize
        + np.dtype("bool").itemsize
        + np.dtype("float32").itemsize
    )
    if worst_case_bytes > limits.max_data_bytes:
        raise UnsafeResultInputError("standard input exceeds max_data_bytes")


def validate_standard_metadata(uvdata: Any) -> PolarizationBasis:
    """Validate format-independent metadata before science allocation.

    Returns
    -------
    PolarizationBasis
        The output basis the input declares on its polarization axis.
    """
    if int(getattr(uvdata, "Nspws", 0)) != 1:
        raise FormatRepresentationError(
            "standard input must contain exactly one spectral window"
        )
    if int(uvdata.Nblts) != int(uvdata.Ntimes) * int(uvdata.Nbls):
        raise FormatRepresentationError(
            "standard input is not rectangular time-by-baseline data"
        )
    basis = basis_for_file_codes(uvdata.polarization_array)
    require_feed_polarization_coupling(uvdata, basis)
    if np.asarray(uvdata.freq_array).reshape(-1).shape != (
        int(uvdata.Nfreqs),
    ) or np.asarray(uvdata.channel_width).shape != (int(uvdata.Nfreqs),):
        raise FormatRepresentationError(
            "standard input has an unsupported spectral layout"
        )
    if len(uvdata.phase_center_catalog) != 1:
        raise FormatRepresentationError(
            "standard input must contain exactly one phase catalog"
        )
    catalog = next(iter(uvdata.phase_center_catalog.values()))
    if (
        catalog.get("cat_type") != "sidereal"
        or catalog.get("cat_frame") not in ("icrs", "fk5")
        or not math.isfinite(float(catalog.get("cat_lon", math.nan)))
        or not math.isfinite(float(catalog.get("cat_lat", math.nan)))
    ):
        raise FormatRepresentationError(
            "standard input phase catalog must be finite ICRS or FK5 sidereal metadata"
        )
    antenna_numbers = np.asarray(uvdata.telescope.antenna_numbers)
    antenna_names = np.asarray(uvdata.telescope.antenna_names)
    if (
        antenna_numbers.ndim != 1
        or antenna_names.ndim != 1
        or antenna_numbers.size != antenna_names.size
        or len({int(item) for item in antenna_numbers}) != antenna_numbers.size
        or len({str(item) for item in antenna_names}) != antenna_names.size
    ):
        raise FormatRepresentationError(
            "standard input antenna identity must be unique"
        )
    for name, values in (
        ("time", uvdata.time_array),
        ("frequency", uvdata.freq_array),
        ("channel width", uvdata.channel_width),
        ("exposure", uvdata.integration_time),
        ("UVW", uvdata.uvw_array),
        ("antenna position", uvdata.telescope.antenna_positions),
    ):
        if values is None or not np.all(np.isfinite(np.asarray(values))):
            raise FormatRepresentationError(
                f"standard input {name} metadata must be finite"
            )
    if (
        not np.all(np.asarray(uvdata.freq_array) > 0.0)
        or not np.all(np.asarray(uvdata.channel_width) > 0.0)
        or not np.all(np.asarray(uvdata.integration_time) > 0.0)
    ):
        raise FormatRepresentationError(
            "standard input frequencies, widths, and exposures must be positive"
        )
    return basis


class _DuplicateProjectionKey(ValueError):
    """Internal sentinel for duplicate JSON object names."""


def _reject_json_constant(value: str) -> object:
    raise ValueError(f"non-finite JSON constant {value}")


def _projection_object(
    pairs: list[tuple[str, object]],
) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise _DuplicateProjectionKey(key)
        result[key] = value
    return result


def _validate_json_depth(
    value: object,
    *,
    depth: int = 1,
) -> None:
    if depth > _MAX_PROJECTION_JSON_DEPTH:
        raise UnsafeResultInputError(
            "standard input projection HISTORY exceeds maximum JSON nesting"
        )
    if type(value) is dict:
        for child in cast(dict[str, object], value).values():
            _validate_json_depth(child, depth=depth + 1)
    elif type(value) is list:
        for child in cast(list[object], value):
            _validate_json_depth(child, depth=depth + 1)


def _validate_projection_record(record: dict[str, object]) -> None:
    fields = set(record)
    if (
        "export_pol_convention" not in fields
        and _PROJECTION_RECORD_FIELDS - {"export_pol_convention"} <= fields
    ):
        raise FormatRepresentationError(
            "standard input projection HISTORY records no export_pol_convention, "
            "so the relation of its correlations to Stokes I is unknown (a file "
            "written before the convention was required); write it again with "
            "export_pol_convention 'sum' or 'avg'"
        )
    if not (
        _PROJECTION_RECORD_FIELDS
        <= fields
        <= _PROJECTION_RECORD_FIELDS | _OPTIONAL_PROJECTION_RECORD_FIELDS
    ):
        raise UnsafeResultInputError(
            "standard input projection HISTORY has unexpected record fields"
        )
    if "antenna_number_offset" in record and (
        type(record["antenna_number_offset"]) is not int
        or record["antenna_number_offset"] not in (0, 1)
    ):
        raise UnsafeResultInputError(
            "standard input projection HISTORY antenna_number_offset must be 0 or 1"
        )
    if record.get("schema") != PROJECTED_PHASE_SCHEMA:
        raise UnsafeResultInputError(
            "standard input projection HISTORY has the wrong schema"
        )
    if record["export_pol_convention"] not in EXPORT_POL_CONVENTION_CHOICES:
        raise UnsafeResultInputError(
            "standard input projection HISTORY export_pol_convention must be "
            "'sum' or 'avg'"
        )
    if "noise_weights_export" in record and (
        type(record["noise_weights_export"]) is not str
        or record["noise_weights_export"] not in WEIGHTS_MEANING_CHOICES
    ):
        raise UnsafeResultInputError(
            "standard input projection HISTORY noise_weights_export must be "
            "'sample_count' or 'inverse_variance'"
        )
    if "provenance_omitted" in record and record["provenance_omitted"] is not True:
        raise UnsafeResultInputError(
            "standard input projection HISTORY has invalid omission metadata"
        )
    if "smearing" in record and type(record["smearing"]) is not dict:
        raise UnsafeResultInputError(
            "standard input projection HISTORY smearing must be an object"
        )
    for name in ("instrument", "beam", "solver"):
        if type(record[name]) is not dict:
            raise UnsafeResultInputError(
                f"standard input projection HISTORY {name} must be an object"
            )
    for name in (
        "source_scientific_sha256",
        "source_provenance_sha256",
        "receptor_sha256",
    ):
        value = record[name]
        if type(value) is not str or _SHA256.fullmatch(value) is None:
            raise UnsafeResultInputError(
                f"standard input projection HISTORY {name} is invalid"
            )
    if record["polarization_basis"] not in POLARIZATION_BASES:
        raise UnsafeResultInputError(
            "standard input projection HISTORY polarization_basis is not one of "
            f"{POLARIZATION_BASES!r}"
        )
    label_order = record.get("export_feed_label_order")
    if record["polarization_basis"] == "linear_xy" and label_order is None:
        raise FormatRepresentationError(
            "standard input projection HISTORY records no export_feed_label_order, "
            "so which feed its x is (RadioSim's X or its Y) is unknown (a file "
            "written before the label order was required); write it again with "
            "export_feed_label_order 'x_east' or 'x_north'"
        )
    if "export_feed_label_order" in record and export_feed_label_order_failures(
        label_order, polarization_basis=record["polarization_basis"]
    ):
        raise UnsafeResultInputError(
            "standard input projection HISTORY export_feed_label_order must be "
            "'x_east' or 'x_north', and present for linear feeds only"
        )
    input_visibility_dtype = record["input_visibility_dtype"]
    stored_visibility_dtype = record["stored_visibility_dtype"]
    if input_visibility_dtype not in {"complex64", "complex128"} or (
        stored_visibility_dtype not in {"complex64", "complex128"}
    ):
        raise UnsafeResultInputError(
            "standard input projection HISTORY has invalid visibility dtypes"
        )
    if "uvfits_precision" in record and (
        type(record["uvfits_precision"]) is not str
        or record["uvfits_precision"] not in UVFITS_PRECISION_CHOICES
        or _UVFITS_PRECISION_DTYPES[record["uvfits_precision"]].name
        != stored_visibility_dtype
    ):
        raise UnsafeResultInputError(
            "standard input projection HISTORY uvfits_precision must be "
            "'float32' or 'float64' and name the stored visibility dtype"
        )
    if record["input_weight_dtype"] not in {"float32", "float64"} or (
        record["stored_weight_dtype"] != "float32"
    ):
        raise UnsafeResultInputError(
            "standard input projection HISTORY has invalid weight dtypes"
        )
    projected = record["projected_phase"]
    if type(projected) is not dict:
        raise UnsafeResultInputError(
            "standard input projection HISTORY lacks projected_phase"
        )
    try:
        _ = ProjectedPhaseCenter(**cast(dict[str, Any], projected))
    except Exception as exc:
        raise UnsafeResultInputError(
            "standard input projected phase record is invalid"
        ) from exc


def projection_record_from_history(
    history: object,
) -> tuple[dict[str, object], tuple[str, ...]]:
    if type(history) is not str:
        raise FormatRepresentationError(
            "standard input must contain RadioSim projection HISTORY"
        )
    if "\x00" in history:
        raise UnsafeResultInputError("standard input projection HISTORY contains NUL")
    try:
        encoded_history = history.encode("utf-8", errors="strict")
    except UnicodeEncodeError as exc:
        raise UnsafeResultInputError(
            "standard input projection HISTORY is not strict UTF-8"
        ) from exc
    if len(encoded_history) > _PROJECTION_HISTORY_LIMIT:
        raise UnsafeResultInputError(
            "standard input projection HISTORY exceeds 16000 UTF-8 bytes"
        )
    lines = tuple(line.strip() for line in history.splitlines() if line.strip())
    record_indices = [
        index
        for index, line in enumerate(lines)
        if line.startswith(PROJECTION_HISTORY_PREFIX)
    ]
    if len(record_indices) != 1:
        raise FormatRepresentationError(
            "standard input must contain exactly one RadioSim projection record"
        )
    record_index = record_indices[0]
    encoded = "".join(
        (
            lines[record_index][len(PROJECTION_HISTORY_PREFIX) :],
            *lines[record_index + 1 :],
        )
    )
    try:
        decoded, end = json.JSONDecoder(
            parse_constant=_reject_json_constant,
            object_pairs_hook=_projection_object,
        ).raw_decode(encoded)
    except _DuplicateProjectionKey as exc:
        raise UnsafeResultInputError(
            "standard input projection HISTORY contains a duplicate JSON key"
        ) from exc
    except (json.JSONDecodeError, RecursionError) as exc:
        raise UnsafeResultInputError(
            "standard input projection HISTORY is invalid JSON"
        ) from exc
    except ValueError as exc:
        message = (
            "standard input projection HISTORY contains a non-finite JSON constant"
            if "non-finite JSON constant" in str(exc)
            else "standard input projection HISTORY is invalid JSON"
        )
        raise UnsafeResultInputError(message) from exc
    trailing = encoded[end:].strip()
    if trailing and _PYUVDATA_HISTORY_TRAILING.fullmatch(trailing) is None:
        raise UnsafeResultInputError(
            "standard input projection HISTORY has unexpected trailing content"
        )
    if type(decoded) is not dict:
        raise UnsafeResultInputError(
            "standard input projection HISTORY must be a JSON object"
        )
    record = cast(dict[str, object], decoded)
    _validate_json_depth(record)
    _validate_projection_record(record)
    return record, lines


def projected_phase_from_uvdata(
    uvdata: Any,
    record: Mapping[str, object],
) -> ProjectedPhaseCenter:
    projected = record.get("projected_phase")
    if type(projected) is not dict:
        raise UnsafeResultInputError(
            "standard input projection HISTORY lacks projected_phase"
        )
    values = cast(dict[str, object], projected)
    try:
        phase = ProjectedPhaseCenter(**cast(dict[str, Any], values))
    except Exception as exc:
        raise UnsafeResultInputError(
            "standard input projected phase record is invalid"
        ) from exc
    catalog = next(iter(uvdata.phase_center_catalog.values()))
    if catalog.get("cat_frame") != phase.frame or not np.allclose(
        [phase.longitude_rad, phase.latitude_rad],
        [float(catalog["cat_lon"]) % (2.0 * math.pi), float(catalog["cat_lat"])],
        rtol=0.0,
        atol=1e-12,
    ):
        raise UnsafeResultInputError(
            "standard input phase catalog disagrees with projection HISTORY"
        )
    return phase


def _snapshot_from_uvdata(uvdata: Any) -> dict[str, object]:
    telescope = uvdata.telescope
    numbers = np.asarray(telescope.antenna_numbers, dtype=np.int64)
    names = np.asarray(telescope.antenna_names)
    relative_ecef = np.asarray(telescope.antenna_positions, dtype=np.float64)
    center = np.asarray(
        [value.to_value("m") for value in telescope.location.geocentric],
        dtype=np.float64,
    )
    positions_enu = relative_ecef @ _enu_to_itrs_rotation(telescope.location)
    diameters = np.asarray(telescope.antenna_diameters, dtype=np.float64)
    if (
        positions_enu.shape != (numbers.size, 3)
        or diameters.shape != (numbers.size,)
        or not np.all(np.isfinite(positions_enu))
        or not np.all(np.isfinite(diameters))
        or not np.all(diameters > 0.0)
    ):
        raise FormatRepresentationError(
            "standard input telescope metadata is incomplete or invalid"
        )
    name = str(telescope.name)
    instrument = str(telescope.instrument or telescope.name)
    return {
        "name": name,
        "instrument": instrument,
        "location_itrs_xyz_m": [float(item) for item in center],
        "antennas": [
            {
                "number": int(numbers[index]),
                "name": str(names[index]),
                "position_enu_m": [float(item) for item in positions_enu[index]],
                "diameter_m": float(diameters[index]),
            }
            for index in range(numbers.size)
        ],
    }


#: The tolerance on a file's feed angles: UVFITS stores them as single-precision
#: degrees (``POLAA``/``POLAB``), about 4e-6 degrees of rounding at 360.
_FEED_ANGLE_TOLERANCE_RAD: Final = 1e-6


def require_feed_label_order_geometry(uvdata: Any, label_order: str) -> None:
    """Require every antenna's linear feeds to sit in the recorded label order.

    RadioSim writes the ``x`` feed ``pi/2`` east of the ``y`` feed under
    ``x_east`` and ``pi/2`` west of it under ``x_north``; a file whose feed
    angles say otherwise contradicts its own record and is refused, since the
    reader would relabel its correlations wrongly.
    """
    telescope = uvdata.telescope
    feed_array = getattr(telescope, "feed_array", None)
    feed_angle = getattr(telescope, "feed_angle", None)
    if feed_array is None or feed_angle is None:
        raise UnsafeResultInputError(
            "standard input records export_feed_label_order but carries no feed angles"
        )
    feeds = [[str(item).lower() for item in row] for row in np.asarray(feed_array)]
    angles = np.asarray(feed_angle, dtype=np.float64)
    expected = math.pi / 2.0 if label_order == "x_east" else -math.pi / 2.0
    for row, (names, pair) in enumerate(zip(feeds, angles, strict=True)):
        if sorted(names) != ["x", "y"]:
            raise UnsafeResultInputError(
                f"standard input antenna row {row} has feeds {names!r}, not x and y"
            )
        separation = float(pair[names.index("x")] - pair[names.index("y")])
        wrapped = math.remainder(separation - expected, 2.0 * math.pi)
        if not abs(wrapped) <= _FEED_ANGLE_TOLERANCE_RAD:
            raise UnsafeResultInputError(
                f"standard input antenna row {row} has its x feed "
                f"{math.degrees(separation):.6f} deg from its y feed, which "
                f"contradicts the recorded export_feed_label_order {label_order!r}"
            )


def require_file_pol_convention(
    value: object, record: Mapping[str, object], *, keyword: str
) -> ExportPolConvention:
    """Check a file's raw convention keyword before pyuvdata reads the file.

    ``keyword`` names where the value was read (UVFITS ``POLCONV`` or the
    Measurement Set main-table keyword ``pyuvdata_polconv``).  A missing
    value, one other than ``sum`` or ``avg``, or one that differs from the
    projection record is refused here with its own message; pyuvdata's reader
    would refuse an unknown value only with a general one.
    """
    if value is None:
        raise FormatRepresentationError(
            f"standard input declares no pol_convention ({keyword} is missing), "
            "so its relation to Stokes I is unknown"
        )
    if type(value) is not str or value not in EXPORT_POL_CONVENTION_CHOICES:
        shown = repr(value)[:64]
        raise FormatRepresentationError(
            f"standard input {keyword} must be 'sum' or 'avg', not {shown}"
        )
    if record.get("export_pol_convention") != value:
        raise UnsafeResultInputError(
            f"standard input declares {keyword}={value!r} but its projection "
            "HISTORY records export_pol_convention="
            f"{record.get('export_pol_convention')!r}"
        )
    return value


def require_declared_pol_convention(
    uvdata: Any, record: Mapping[str, object]
) -> ExportPolConvention:
    """Return the file's declared convention, refusing a missing or odd one.

    The file must declare ``sum`` or ``avg`` through pyuvdata's
    ``pol_convention`` (UVFITS ``POLCONV``, Measurement Set
    ``pyuvdata_polconv``), and the RadioSim projection record must name the
    same one.
    """
    declared = getattr(uvdata, "pol_convention", None)
    if declared is None:
        raise FormatRepresentationError(
            "standard input declares no pol_convention (UVFITS POLCONV or "
            "Measurement Set pyuvdata_polconv), so its relation to Stokes I is "
            "unknown"
        )
    if declared not in EXPORT_POL_CONVENTION_CHOICES:
        raise FormatRepresentationError(
            f"standard input pol_convention must be 'sum' or 'avg', not {declared!r}"
        )
    if record.get("export_pol_convention") != declared:
        raise UnsafeResultInputError(
            f"standard input declares pol_convention={declared!r} but its "
            "projection HISTORY records export_pol_convention="
            f"{record.get('export_pol_convention')!r}"
        )
    return declared


def standard_visibility_from_uvdata(
    uvdata: Any,
    *,
    format: Literal["ms", "uvfits"],
    expected_projection_record: Mapping[str, object] | None = None,
    utc_two_part: tuple[np.ndarray, np.ndarray] | None = None,
    antenna_numbers_by_row: np.ndarray | None = None,
) -> StandardVisibilityData:
    """Canonicalize fully loaded rectangular UVData into immutable axes.

    ``utc_two_part`` holds the file's distinct times as increasing two-part
    UTC Julian dates, read from the file itself.  ``UVData.time_array`` keeps
    one float64 per row and rounds them by up to 2.0e-5 s; it is used for the
    row order only when ``utc_two_part`` is given.

    ``antenna_numbers_by_row`` holds the instrument's antenna number of every
    ``ANTENNA`` row of a Measurement Set, whose own identifiers are the rows.
    """
    basis = validate_standard_metadata(uvdata)
    record, history = projection_record_from_history(uvdata.history)
    if expected_projection_record is not None and record != dict(
        expected_projection_record
    ):
        raise UnsafeResultInputError(
            "loaded projection HISTORY disagrees with the bounded preflight record"
        )
    file_convention = require_declared_pol_convention(uvdata, record)
    offset = cast(int, record.get("antenna_number_offset", 0))
    if offset:
        # The file holds every number plus the recorded offset (UVFITS
        # ``add_one``); return the numbers the result was resolved with.
        telescope = uvdata.telescope
        file_numbers = np.asarray(telescope.antenna_numbers, dtype=np.int64)
        if np.any(file_numbers < offset):
            raise UnsafeResultInputError(
                "standard input antenna numbers disagree with the recorded "
                "antenna_number_offset"
            )
        telescope.antenna_numbers = file_numbers - offset
        uvdata.ant_1_array = np.asarray(uvdata.ant_1_array, dtype=np.int64) - offset
        uvdata.ant_2_array = np.asarray(uvdata.ant_2_array, dtype=np.int64) - offset
        uvdata.baseline_array = uvdata.antnums_to_baseline(
            uvdata.ant_1_array, uvdata.ant_2_array
        )
    if antenna_numbers_by_row is not None:
        telescope = uvdata.telescope
        telescope.antenna_numbers = antenna_numbers_by_row[
            np.asarray(telescope.antenna_numbers, dtype=np.int64)
        ]
        uvdata.ant_1_array = antenna_numbers_by_row[
            np.asarray(uvdata.ant_1_array, dtype=np.int64)
        ]
        uvdata.ant_2_array = antenna_numbers_by_row[
            np.asarray(uvdata.ant_2_array, dtype=np.int64)
        ]
    if record["polarization_basis"] != basis:
        raise UnsafeResultInputError(
            "standard input projection HISTORY declares "
            f"polarization_basis={record['polarization_basis']!r} but its "
            f"polarization axis carries {basis!r}"
        )
    phase = projected_phase_from_uvdata(uvdata, record)
    if uvdata.data_array is None:
        raise UnsafeResultInputError("standard input science data were not loaded")
    times = np.asarray(uvdata.time_array, dtype=np.float64)
    unique_times = np.unique(times)
    pairs = list(
        zip(
            np.asarray(uvdata.ant_1_array, dtype=np.int64).tolist(),
            np.asarray(uvdata.ant_2_array, dtype=np.int64).tolist(),
            strict=True,
        )
    )
    first_time_rows = np.flatnonzero(times == unique_times[0])
    pair_order = [pairs[int(index)] for index in first_time_rows]
    if len(pair_order) != int(uvdata.Nbls) or len(set(pair_order)) != len(pair_order):
        raise FormatRepresentationError(
            "standard input first time does not contain one unique baseline set"
        )
    row_by_time_pair: dict[tuple[float, tuple[int, int]], int] = {}
    for row, (time_value, pair) in enumerate(zip(times, pairs, strict=True)):
        key = (float(time_value), pair)
        if key in row_by_time_pair:
            raise FormatRepresentationError(
                "standard input contains a duplicate time-baseline row"
            )
        row_by_time_pair[key] = row
    expected_keys = {
        (float(time_value), pair) for time_value in unique_times for pair in pair_order
    }
    if set(row_by_time_pair) != expected_keys:
        raise FormatRepresentationError(
            "standard input is not rectangular time-by-baseline data"
        )
    row_order = [
        row_by_time_pair[(float(time_value), pair)]
        for time_value in unique_times
        for pair in pair_order
    ]
    codes = np.asarray(uvdata.polarization_array, dtype=np.int64)
    canonical_indices = [
        int(np.flatnonzero(codes == code)[0]) for code in AIPS_CODES_CANONICAL[basis]
    ]
    label_order = cast(str | None, record.get("export_feed_label_order"))
    if label_order is not None:
        require_feed_label_order_geometry(uvdata, label_order)
    if label_order == "x_north":
        # Undo the file order: the view holds RadioSim's x_east labels.
        canonical_indices = [canonical_indices[index] for index in _X_NORTH_PERMUTATION]
    data = np.asarray(uvdata.data_array)[row_order][:, :, canonical_indices]
    scale = _EXPORT_POL_CONVENTION_SCALE[file_convention]
    if scale != 1.0:
        # Undo the file convention: the view holds the sum convention.
        data = scale_by_power_of_two(np.asarray(data), 1.0 / scale)
    flags = np.asarray(uvdata.flag_array)[row_order][:, :, canonical_indices]
    weights = np.asarray(uvdata.nsample_array)[row_order][:, :, canonical_indices]
    meaning = cast(str, record.get("noise_weights_export", "sample_count"))
    if meaning == "inverse_variance" and scale != 1.0:
        # Inverse-variance weights belong to the file's visibilities, so an
        # ``avg`` file stores them quartered; return the ``sum`` weights.
        weights = _scale_weights_by_power_of_two(
            np.asarray(weights, dtype=np.float32), scale * scale
        )
    time_count = unique_times.size
    baseline_count = len(pair_order)
    frequency_count = int(uvdata.Nfreqs)
    data = data.reshape(time_count, baseline_count, frequency_count, 4)
    flags = flags.reshape(time_count, baseline_count, frequency_count, 4)
    weights = np.asarray(weights, dtype=np.float32).reshape(
        time_count,
        baseline_count,
        frequency_count,
        4,
    )
    exposures_by_row = np.asarray(uvdata.integration_time, dtype=np.float64)[
        row_order
    ].reshape(time_count, baseline_count)
    if not np.all(exposures_by_row == exposures_by_row[:, :1]):
        raise FormatRepresentationError(
            "standard input exposures differ within one canonical time"
        )
    uvw = np.asarray(uvdata.uvw_array, dtype=np.float64)[row_order].reshape(
        time_count,
        baseline_count,
        3,
    )
    if utc_two_part is None:
        utc_jd1, utc_jd2 = canonical_two_part_jd(unique_times, np.zeros(time_count))
    else:
        utc_jd1, utc_jd2 = canonical_two_part_jd(*utc_two_part)
        if utc_jd1.shape != unique_times.shape or not np.allclose(
            utc_jd1 + utc_jd2, unique_times, rtol=0.0, atol=1e-9
        ):
            raise UnsafeResultInputError(
                "standard input times disagree with the loaded time axis"
            )
    scientific = cast(str, record["source_scientific_sha256"])
    provenance = cast(str, record["source_provenance_sha256"])
    return build_standard_visibility_data(
        format=format,
        export_pol_convention=file_convention,
        visibilities=np.asarray(data),
        flags=np.asarray(flags, dtype=np.bool_),
        weights=weights,
        utc_jd1=utc_jd1,
        utc_jd2=utc_jd2,
        exposure_seconds=exposures_by_row[:, 0],
        frequencies_hz=np.asarray(uvdata.freq_array, dtype=np.float64).reshape(-1),
        channel_widths_hz=np.asarray(
            uvdata.channel_width,
            dtype=np.float64,
        ),
        correlations=CORRELATION_LABELS[basis],
        antenna1_numbers=np.array(
            [pair[0] for pair in pair_order],
            dtype=np.int64,
        ),
        antenna2_numbers=np.array(
            [pair[1] for pair in pair_order],
            dtype=np.int64,
        ),
        uvw_m=uvw,
        telescope_snapshot=_snapshot_from_uvdata(uvdata),
        phase_center=phase,
        history=history,
        source_scientific_sha256=scientific,
        source_provenance_sha256=provenance,
        export_feed_label_order=label_order,
        weights_meaning=meaning,
    )


__all__ = [
    "ProjectedPhaseCenter",
    "StandardReadLimits",
    "StandardVisibilityData",
]
