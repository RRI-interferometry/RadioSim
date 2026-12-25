"""Immutable canonical simulation-result models and fingerprints."""

from __future__ import annotations

import hashlib
import json
import math
import re
import struct
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from fractions import Fraction
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, Literal, cast

import numpy as np
from numpy.typing import DTypeLike, NDArray
from typing_extensions import override

from radiosim.__about__ import __distribution__
from radiosim.core.long_double import canonical_long_double
from radiosim.core.polarization_basis import (
    CORRELATION_LABELS,
    POLARIZATION_BASES,
    PolarizationBasis,
    basis_for_correlations,
    parallel_hand_indices,
)
from radiosim.core.runtime_config import FrozenMapping, json_safe_mapping

if TYPE_CHECKING:
    from radiosim.backends.base import ArrayBackend
    from radiosim.core.beam.models import LoadedBeamState
    from radiosim.core.instrument import (
        ResolvedBaselineSelection,
        ResolvedInstrument,
    )
    from radiosim.core.jones_terms import ResolvedJonesTerms
    from radiosim.core.noise import NoiseRealisation
    from radiosim.core.phase_center import PhaseCenter, TrackedPhaseCenter
    from radiosim.core.receptor import ResolvedReceptorSet
    from radiosim.core.time_grid import ObservationTimeGrid

from radiosim.core.jones_terms import EMPTY_JONES_TERMS  # noqa: E402

_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
# Must equal ``radiosim.core.receptor``'s resolved receptor schema version; the
# equality is asserted by ``tests/unit/test_core/test_result.py`` so the two
# never drift silently.
_RECEPTOR_SCHEMA_VERSION = "1.0.0"
_RECEPTOR_ROW_KEYS = (
    "antenna_number",
    "antenna_name",
    "basis",
    "feed_rotation_rad",
    "feed_angle_rad",
)
_RECEPTOR_BASES = ("linear", "circular")
#: Optional per-antenna receptor geometry: a general pair (row 26) or a single
#: feed (row 27).  Each is a key of a projected row only when present.
_RECEPTOR_GEOMETRY_KEYS = ("feed_pair", "single_feed")
_FEED_ELLIPSE_KEYS = ("orientation_rad", "ellipticity_rad")
_HANDEDNESS_VALUES = ("ieee", "iau", "optics")
_SINGLE_FEED_LABELS = ("x", "y", "r", "l")
_FEED_TABLE_INTERPOLATIONS = ("exact", "linear_angles", "linear_response")
_FEED_TABLE_OUTSIDE_RULES = ("refuse", "hold_edge_value")


def _ellipse_payload(value: object, *, where: str) -> dict[str, float]:
    if not isinstance(value, Mapping):
        raise InvalidResultError(f"{where} must be a mapping")
    typed = cast(Mapping[str, object], value)
    payload: dict[str, float] = {}
    for key in _FEED_ELLIPSE_KEYS:
        number = typed.get(key)
        if type(number) is not float or not math.isfinite(number):
            raise InvalidResultError(f"{where}.{key} must be a finite float")
        payload[key] = number
    return payload


def _is_tabulated_receptor(row: Mapping[str, object]) -> bool:
    """Return whether one receptor row's geometry carries a frequency table."""
    for key in _RECEPTOR_GEOMETRY_KEYS:
        geometry = row.get(key)
        if isinstance(geometry, Mapping) and "frequency_table" in geometry:
            return True
    return False


def _float_list(value: object, *, where: str, count: int | None = None) -> list[float]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise InvalidResultError(f"{where} must be a sequence")
    items = list(cast(Sequence[object], value))
    numbers = [item for item in items if type(item) is float and math.isfinite(item)]
    if not numbers or len(numbers) != len(items) or count not in (None, len(numbers)):
        raise InvalidResultError(f"{where} must hold one finite float per frequency")
    return numbers


def _tabulated_geometry_payload(
    typed: Mapping[str, object], *, key: str, where: str, handedness: object
) -> dict[str, object]:
    """Validate and copy a tabulated geometry: its axis, its rule, its angles."""
    table = typed.get("frequency_table")
    if not isinstance(table, Mapping):
        raise InvalidResultError(f"{where}.frequency_table must be a mapping")
    axis = cast(Mapping[str, object], table)
    nodes = _float_list(axis.get("frequencies_hz"), where=f"{where}.frequencies_hz")
    if nodes[0] <= 0.0 or any(
        later <= earlier for earlier, later in zip(nodes, nodes[1:], strict=False)
    ):
        raise InvalidResultError(f"{where}.frequencies_hz must increase from above 0")
    if axis.get("interpolation") not in _FEED_TABLE_INTERPOLATIONS:
        raise InvalidResultError(f"{where}.interpolation is invalid")
    if axis.get("outside_table") not in _FEED_TABLE_OUTSIDE_RULES:
        raise InvalidResultError(f"{where}.outside_table is invalid")

    def track(value: object, *, at: str) -> dict[str, object]:
        if not isinstance(value, Mapping):
            raise InvalidResultError(f"{at} must be a mapping")
        feed = cast(Mapping[str, object], value)
        return {
            name: _float_list(feed.get(name), where=f"{at}.{name}", count=len(nodes))
            for name in ("orientation_deg", "ellipticity_deg")
        }

    payload: dict[str, object] = {
        "handedness": handedness,
        "frequency_table": {
            "frequencies_hz": nodes,
            "interpolation": axis["interpolation"],
            "outside_table": axis["outside_table"],
        },
    }
    if key == "single_feed":
        label = typed.get("label")
        if label not in _SINGLE_FEED_LABELS:
            raise InvalidResultError(f"{where}.label is invalid")
        return {**payload, "label": label, **track(typed, at=where)}
    labels = typed.get("labels")
    if labels not in _RECEPTOR_BASES:
        raise InvalidResultError(f"{where}.labels is invalid")
    return {
        **payload,
        "labels": labels,
        "first": track(typed.get("first"), at=f"{where}.first"),
        "second": track(typed.get("second"), at=f"{where}.second"),
    }


def _receptor_geometry_payload(value: object, *, key: str, index: int) -> object:
    """Validate and copy one row's ``feed_pair`` or ``single_feed`` payload."""
    where = f"receptor snapshot receptors[{index}].{key}"
    if not isinstance(value, Mapping):
        raise InvalidResultError(f"{where} must be a mapping")
    typed = cast(Mapping[str, object], value)
    handedness = typed.get("handedness")
    if handedness not in _HANDEDNESS_VALUES:
        raise InvalidResultError(f"{where}.handedness is invalid")
    if "frequency_table" in typed:
        return _tabulated_geometry_payload(
            typed, key=key, where=where, handedness=handedness
        )
    if key == "single_feed":
        label = typed.get("label")
        if label not in _SINGLE_FEED_LABELS:
            raise InvalidResultError(f"{where}.label is invalid")
        return {
            "label": label,
            "handedness": handedness,
            **_ellipse_payload(typed, where=where),
        }
    labels = typed.get("labels")
    if labels not in _RECEPTOR_BASES:
        raise InvalidResultError(f"{where}.labels is invalid")
    return {
        "labels": labels,
        "handedness": handedness,
        "first": _ellipse_payload(typed.get("first"), where=f"{where}.first"),
        "second": _ellipse_payload(typed.get("second"), where=f"{where}.second"),
    }


def _absent_product_mask(receptors: object, baselines: object, shape: Any) -> Any:
    """Return the ``(T, B, F, 4)`` mask of products that do not exist, or ``None``.

    ``None`` when every antenna has two receptors, so a pair-only result is
    built by exactly the instructions it always was.
    """
    has_single = getattr(receptors, "has_single_feed", False)
    if not has_single:
        return None
    presence = np.asarray(
        cast(Any, receptors).correlation_presence(baselines), dtype=np.bool_
    )
    return np.broadcast_to(~presence[None, :, None, :], shape)


def _accepted_correlations_text() -> str:
    """Return the rejection text naming both accepted correlation tuples."""
    return " or ".join(repr(CORRELATION_LABELS[basis]) for basis in POLARIZATION_BASES)


class ResultError(RuntimeError):
    """Base class for canonical result failures."""


class ResultUnavailableError(ResultError):
    """A requested canonical result does not exist."""


class InvalidResultError(ResultError):
    """A result violates the canonical model contract."""


class ResultShapeError(InvalidResultError):
    """A result array shape is incoherent."""


class ResultCoordinateError(InvalidResultError):
    """A result coordinate is invalid."""


class InvalidPhaseCenterError(InvalidResultError):
    """A phase center is invalid or scientifically unsupported."""


class InvalidTimeGridError(InvalidResultError):
    """An observation time grid is invalid."""


class TimeGridLimitError(InvalidTimeGridError):
    """The requested time grid exceeds its allocation limit."""

    def __init__(self, *, requested_count: int, limit: int) -> None:
        self.requested_count = int(requested_count)
        self.limit = int(limit)
        super().__init__(
            f"requested {self.requested_count} time samples; limit is {self.limit}"
        )


def _reject_subclass(name: str) -> None:
    raise TypeError(f"{name} cannot be subclassed")


def _nonblank(value: object, *, field_name: str) -> str:
    if type(value) is not str:
        raise TypeError(f"{field_name} must be a string")
    normalized = value.strip()
    if not normalized:
        raise ValueError(f"{field_name} must be nonblank")
    try:
        _ = normalized.encode("utf-8", errors="strict")
    except UnicodeEncodeError as exc:
        raise ValueError(f"{field_name} must contain valid UTF-8 text") from exc
    return normalized


@dataclass(frozen=True, slots=True)
class BackendResultProvenance:
    """Backend request, realization, precision, and output dtype identity."""

    requested_backend: str
    actual_backend: str
    requested_precision: FrozenMapping | Mapping[str, object]
    actual_precision: FrozenMapping | Mapping[str, object]
    result_dtype: str
    #: Device the run actually executed on: ``"cpu"``, ``"gpu"``, or ``"tpu"``.
    #: An execution fact, not a capability claim
    device_kind: str = "cpu"
    #: Whether a compiled solver leaf ran for this run: the direct-sum
    #: contraction (``core/contraction.py``) or an m-mode dense leaf
    #: (``core/mmode/solver.py``)
    compilation_used: bool = False

    def __init_subclass__(cls, **kwargs: object) -> None:
        _reject_subclass("BackendResultProvenance")

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "requested_backend",
            _nonblank(self.requested_backend, field_name="requested_backend"),
        )
        object.__setattr__(
            self,
            "actual_backend",
            _nonblank(self.actual_backend, field_name="actual_backend"),
        )
        object.__setattr__(
            self,
            "requested_precision",
            json_safe_mapping(self.requested_precision),
        )
        object.__setattr__(
            self,
            "actual_precision",
            json_safe_mapping(self.actual_precision),
        )
        try:
            dtype = np.dtype(self.result_dtype)
        except TypeError as exc:
            raise InvalidResultError("result_dtype is not a NumPy dtype") from exc
        if dtype.kind != "c" or dtype.itemsize not in {8, 16, 32}:
            raise InvalidResultError(
                "result_dtype must be complex64, complex128, or complex256"
            )
        object.__setattr__(self, "result_dtype", dtype.name)
        if self.device_kind not in {"cpu", "gpu", "tpu"}:
            raise InvalidResultError("device_kind must be 'cpu', 'gpu', or 'tpu'")
        if type(self.compilation_used) is not bool:
            raise InvalidResultError("compilation_used must be a bool")

    def to_snapshot(self) -> FrozenMapping:
        return json_safe_mapping(
            {
                "requested_backend": self.requested_backend,
                "actual_backend": self.actual_backend,
                "requested_precision": self.requested_precision,
                "actual_precision": self.actual_precision,
                "result_dtype": self.result_dtype,
                "device_kind": self.device_kind,
                "compilation_used": self.compilation_used,
            }
        )


def _component_names(value: object) -> tuple[str, ...]:
    """Return a validated tuple of component names from a field or snapshot."""
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise InvalidResultError("components must be a sequence of names")
    names = tuple(cast(Sequence[object], value))
    if any(type(name) is not str for name in names):
        raise InvalidResultError("components must be a sequence of names")
    return cast(tuple[str, ...], names)


def _component_counts(value: object) -> tuple[int, ...]:
    """Return a validated tuple of nonnegative component element counts."""
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise InvalidResultError(
            "component_element_counts must be a sequence of integers"
        )
    counts: list[int] = []
    for item in cast(Sequence[object], value):
        if isinstance(item, (bool, np.bool_)) or type(item) is not int:
            raise InvalidResultError(
                "component_element_counts must be a sequence of integers"
            )
        if item < 0:
            raise InvalidResultError("component_element_counts must be nonnegative")
        counts.append(item)
    return tuple(counts)


#: The two direct-sum phase conventions, keyed by phase-centre kind.
RIME_CONVENTIONS: dict[str, str] = {
    "zenith_drift": "radiosim.rime-zenith-drift.v1",
    "tracked": "radiosim.rime-tracked-phase-center.v1",
}


@dataclass(frozen=True, slots=True)
class SolverResultProvenance:
    """Solver identity and scientific execution convention."""

    solver: Literal["rime"]
    sky_representation: Literal["point_sources", "healpix_map", "hybrid"]
    #: ``radiosim.rime-zenith-drift.v1`` for the fixed zenith drift,
    #: ``radiosim.rime-tracked-phase-center.v1`` for a tracked RA/Dec centre.
    convention: Literal[
        "radiosim.rime-zenith-drift.v1", "radiosim.rime-tracked-phase-center.v1"
    ]
    execution_path: Literal["scalar", "polarized"]
    #: The solved components, in the fixed ``("point", "healpix")`` order.
    #: Deterministic, so it enters
    #: ``scientific_sha256`` and a hybrid result can never collide with a
    #: single-component result over the same instrument and sky numbers.
    components: tuple[str, ...]
    #: Each component's true element count, in the same order.
    component_element_counts: tuple[int, ...]
    #: SHA-256 of the pinned offline Earth-orientation table
    #: (``astropy_iers_data/data/finals2000A.all``) the solve ran under.  It
    #: changes the numbers -- UT1-UTC and polar motion enter every ``AltAz``
    #: transform and sidereal time -- so it enters ``scientific_sha256``,
    #: exactly as the m-mode arm's field of the same name does.
    iers_table_sha256: str
    #: The installed ``astropy-iers-data`` version that shipped the table.  A
    #: library version, so it is provenance: it is bound by
    #: ``provenance_sha256`` and projected out of ``scientific_sha256``.
    iers_package_version: str

    def __init_subclass__(cls, **kwargs: object) -> None:
        _reject_subclass("SolverResultProvenance")

    def __post_init__(self) -> None:
        from radiosim.core.hybrid import component_names_for_representation

        if self.solver != "rime":
            raise InvalidResultError("solver must be 'rime'")
        if self.sky_representation not in {"point_sources", "healpix_map", "hybrid"}:
            raise InvalidResultError("sky_representation is unsupported")
        if self.convention not in RIME_CONVENTIONS.values():
            raise InvalidResultError("convention is unsupported")
        if self.execution_path not in {"scalar", "polarized"}:
            raise InvalidResultError("execution_path is unsupported")
        components = _component_names(self.components)
        if components != component_names_for_representation(self.sky_representation):
            raise InvalidResultError("components do not match sky_representation")
        counts = _component_counts(self.component_element_counts)
        if len(counts) != len(components):
            raise InvalidResultError(
                "component_element_counts must cover every component"
            )
        if (
            type(self.iers_table_sha256) is not str
            or _SHA256.fullmatch(self.iers_table_sha256) is None
        ):
            raise InvalidResultError("iers_table_sha256 must be a lowercase SHA-256")
        if (
            type(self.iers_package_version) is not str
            or not self.iers_package_version.strip()
            or self.iers_package_version != self.iers_package_version.strip()
        ):
            raise InvalidResultError(
                "iers_package_version must be a nonblank version string"
            )
        object.__setattr__(self, "components", components)
        object.__setattr__(self, "component_element_counts", counts)

    def to_snapshot(self) -> FrozenMapping:
        return json_safe_mapping(
            {
                "solver": self.solver,
                "sky_representation": self.sky_representation,
                "convention": self.convention,
                "execution_path": self.execution_path,
                "components": self.components,
                "component_element_counts": self.component_element_counts,
                "iers_table_sha256": self.iers_table_sha256,
                "iers_package_version": self.iers_package_version,
            }
        )


@dataclass(frozen=True, slots=True)
class MModeSolverResultProvenance:
    """The m-mode arm of the strict tagged solver record.

    The solver record is a tagged union in which the current ``rime`` snapshot stays
    exactly as it is -- ``RIMESimulator`` serialization must be byte-identical
    after the union is introduced -- and an m-mode snapshot carries the exact
    common fields ``solver``, ``sky_representation``, ``convention``,
    ``execution_path``, ``components`` and ``component_element_counts``,
    followed by the exact m-mode block.

    Neither ``tangent_polarization_frame`` nor ``stokes_v_basis_bridge`` is
    nullable.  The first is the exact literal ``not_applicable_scalar_m1`` for a
    scalar run, because it carries no polarized payload at all, and the six-key
    tangent-polarization object otherwise.  The second is always ``radiosim.stokes-ne-theta-phi.v1``.

    The scientific snapshot excludes worker count and memory budget but
    includes every scientific convention and truncation dimension; backend,
    device, worker, chunk, library-version, IERS-path and timing details remain
    provenance.
    """

    snapshot: Any

    def __init_subclass__(cls, **kwargs: object) -> None:
        _reject_subclass("MModeSolverResultProvenance")

    @property
    def solver(self) -> str:
        """Return the registry key this arm of the union records."""
        return "mmode"

    @property
    def sky_representation(self) -> str:
        """Return the solved representation, which stays solver provenance."""
        return str(self.snapshot.sky_representation)

    @property
    def convention(self) -> str:
        """Return the m-mode execution convention literal."""
        return str(self.snapshot.convention)

    @property
    def execution_path(self) -> str:
        """Return the solved execution path, a common field."""
        return str(self.snapshot.execution_path)

    @property
    def components(self) -> tuple[str, ...]:
        """Return the solved components, a common field.

        The m-mode arm carries the exact common fields ``solver``,
        ``sky_representation``, ``convention``, ``execution_path``,
        ``components`` and ``component_element_counts``, so the two arms of the tagged union
        present the same attribute surface for them.  Every consumer that reads
        a solved component list -- the standard projection's HISTORY lines, most
        of all -- then works on either arm without asking which one it holds.
        """
        return tuple(str(name) for name in self.snapshot.components)

    @property
    def component_element_counts(self) -> tuple[int, ...]:
        """Return each solved component's element count, likewise."""
        return tuple(int(count) for count in self.snapshot.component_element_counts)

    @property
    def input_identity_sha256(self) -> str:
        """Return the valid phase input identity owned by the live solve.

        Serialized snapshots do not retain this runtime field. A loaded result
        therefore cannot supply the ownership anchor for characterization.
        """
        from radiosim.core.mmode.solver import MModeSolverSnapshot

        if type(self.snapshot) is not MModeSolverSnapshot:
            raise InvalidResultError("input identity requires a live m-mode snapshot")
        identity: object = self.snapshot.input_identity_sha256
        if type(identity) is not str or _SHA256.fullmatch(identity) is None:
            raise InvalidResultError("live m-mode input identity is not a SHA-256")
        return identity

    @property
    def direct_gate(self) -> Any:
        """Return the every-run complete frozen-direct comparison."""
        return self.snapshot.direct_gate

    @property
    def frozen_gauss128_cube_sha256(self) -> str:
        """Return the certificate's retained final frozen direct-cube identity."""
        return str(self.snapshot.frozen_gauss128_cube_sha256)

    @property
    def frozen_enclosure_error_cube_sha256(self) -> str:
        """Return the certificate's retained frozen enclosure-error identity."""
        return str(self.snapshot.frozen_enclosure_error_cube_sha256)

    def as_mapping(self) -> dict[str, Any]:
        """Return the exact tagged m-mode snapshot, in key order."""
        return dict(self.snapshot.as_mapping())

    def to_snapshot(self) -> FrozenMapping:
        """Return the JSON-safe scientific snapshot the fingerprint hashes."""
        return json_safe_mapping(self.as_mapping())


def _json_shaped(value: Any) -> Any:
    """Return one frozen snapshot value in the JSON shape it was written in."""
    if isinstance(value, Mapping):
        mapping = cast("Mapping[object, object]", value)
        return {str(key): _json_shaped(item) for key, item in mapping.items()}
    if isinstance(value, (tuple, list)):
        items = cast("tuple[object, ...] | list[object]", value)
        return [_json_shaped(item) for item in items]
    return value


@dataclass(frozen=True, slots=True)
class LoadedMModeSolverSnapshot:
    """A deserialized m-mode snapshot, replayed from stored bytes.

    Reader round trips must reconstruct and authenticate the m-mode solver
    snapshot; a reader that silently labels it ``rime`` is wrong.
    Reconstruction needs an
    object with the snapshot's own surface, and the *solver's*
    ``MModeSolverSnapshot`` is not it: that class also carries the
    identities of the frozen certificate cubes, which are deliberately kept
    out of the serialized key set.  This is the reader's arm --
    exactly the stored keys, in the stored order, and an explicit refusal for
    the run-time-only fields rather than a plausible-looking zero.
    """

    stored: Mapping[str, Any]

    def __init_subclass__(cls, **kwargs: object) -> None:
        _reject_subclass("LoadedMModeSolverSnapshot")

    def __post_init__(self) -> None:
        mapping = dict(self.stored)
        if tuple(mapping) != MMODE_SOLVER_SNAPSHOT_KEYS:
            raise InvalidResultError(
                "a stored m-mode solver snapshot must carry the exact key set, in order"
            )
        object.__setattr__(self, "stored", MappingProxyType(mapping))

    @property
    def solver(self) -> str:
        """Return the registry key the stored snapshot records."""
        return str(self.stored["solver"])

    @property
    def sky_representation(self) -> str:
        return str(self.stored["sky_representation"])

    @property
    def convention(self) -> str:
        return str(self.stored["convention"])

    @property
    def execution_path(self) -> str:
        return str(self.stored["execution_path"])

    @property
    def components(self) -> tuple[str, ...]:
        return tuple(str(name) for name in self.stored["components"])

    @property
    def component_element_counts(self) -> tuple[int, ...]:
        return tuple(int(count) for count in self.stored["component_element_counts"])

    @property
    def direct_gate(self) -> Any:
        """Return the stored every-run gate record."""
        from radiosim.core.mmode.solver import (
            DirectGateRecord,
            SupersededGateRecordError,
        )

        stored = cast(Mapping[str, Any], _json_shaped(self.stored["direct_gate"]))
        try:
            return DirectGateRecord.from_stored_mapping(stored)
        except SupersededGateRecordError as exc:
            raise InvalidResultError(str(exc)) from exc
        except (TypeError, ValueError) as exc:
            raise InvalidResultError("the stored m-mode gate is invalid") from exc

    def as_mapping(self) -> dict[str, Any]:
        """Return the stored snapshot, in its stored key order.

        The values come back in their JSON shape.  A frozen snapshot stores an
        array as a tuple, but the written document held a JSON array and the
        in-memory arm's ``as_mapping`` produces a list, so a round trip that
        handed back tuples would compare unequal to the record it replays for
        no reason a reader could act on.
        """
        return {key: _json_shaped(value) for key, value in self.stored.items()}

    def to_snapshot(self) -> dict[str, Any]:
        return self.as_mapping()


#: The characterized m-mode families.  The set names exactly the capability the
#: public solve path supports.  HEALPix, hybrid and east-X families are absent:
#: two published identically zero cubes, one silently dropped its diffuse half,
#: and the last reproduced ``mmode_point_full_stokes`` byte for byte.
MMODE_CHARACTERIZATION_FAMILIES: Final[tuple[str, ...]] = (
    "mmode_single_scalar_mode",
    "mmode_point_stokes_i",
    "mmode_point_full_stokes",
    "mmode_circular_receptor",
)

#: The result-derived time identity is retained; the v2 input
#: identity retains the complete phase preimage and joins it to the live solve.
#: Runtime ownership is additional to every closed-schema and result join.
MMODE_CHARACTERIZATION_TIME_DOMAIN: Final = "radiosim.sci004.characterization-time.v1"
MMODE_CHARACTERIZATION_INPUT_DOMAIN: Final = "radiosim.sci004.characterization-input.v2"

#: The family record key set, in the order the record is built.
MMODE_CHARACTERIZATION_RECORD_KEYS: Final[tuple[str, ...]] = (
    "family_id",
    "raw_cube_sha256",
    "scientific_sha256",
    "solver_snapshot",
    "characterization_time_manifest",
    "era_utc_grid_sha256",
    "harmonic_index_table_sha256",
    "characterization_input_manifest",
    "input_identity_sha256",
)

_MMODE_PHASE_INPUT_DOMAIN: Final = "radiosim.mmode-input-identity.v1"
_CHARACTERIZATION_INSTRUMENT_DOMAIN: Final = (
    "radiosim.sci004.characterization-instrument.v1"
)
_CHARACTERIZATION_RECEPTOR_DOMAIN: Final = (
    "radiosim.sci004.characterization-receptors.v1"
)
_CHARACTERIZATION_BEAM_DOMAIN: Final = "radiosim.sci004.characterization-loaded-beam.v1"
_MMODE_PHASE_INPUT_KEYS: Final[tuple[str, ...]] = (
    "schema_version",
    "site_manifest",
    "site_sha256",
    "iers_table_sha256",
    "canonical_era_turn_grid",
    "canonical_era_turn_grid_sha256",
    "canonical_era_grid",
    "canonical_era_grid_sha256",
    "utc_manifest",
    "utc_sha256",
    "ut1_manifest",
    "ut1_sha256",
    "mmode_dimensions",
    "antenna_rows",
    "baseline_rows",
    "frequency_rows",
    "receptor_rows",
    "correlation_rows",
    "beam_rows",
    "sky_component_rows",
    "direction_input_rows",
    "jones_term_rows",
    "transfer_grid_catalog",
    "precision",
    "result_dtype",
    "convention_identity_sha256",
)
_CHARACTERIZATION_INPUT_KEYS: Final[tuple[str, ...]] = (
    "schema_version",
    "family_id",
    "fixture_id",
    "phase_input_identity_manifest",
    "phase_input_identity_sha256",
    "instrument_manifest",
    "instrument_sha256",
    "receptor_manifest",
    "receptor_sha256",
    "loaded_beam_manifest",
    "beam_loaded_fingerprint",
    "correlations",
    "polarization_basis",
    "frequencies_hz_f64be",
)


def _characterization_json(value: object, *, field_name: str) -> object:
    """Detach JSON input without coercing keys, arrays or scalar types."""
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float and math.isfinite(value):
        return value
    if isinstance(value, Mapping):
        mapping = cast(Mapping[object, object], value)
        if any(type(key) is not str for key in mapping):
            raise InvalidResultError(f"{field_name} contains a non-string key")
        return {
            cast(str, key): _characterization_json(child, field_name=field_name)
            for key, child in mapping.items()
        }
    if type(value) is list:
        return [
            _characterization_json(child, field_name=field_name)
            for child in cast(list[object], value)
        ]
    raise InvalidResultError(f"{field_name} contains a non-JSON value")


def _characterization_mapping(
    value: object, keys: tuple[str, ...], *, field_name: str
) -> dict[str, object]:
    """Return a detached closed mapping in the prescribed field order."""
    try:
        shaped = _characterization_json(value, field_name=field_name)
    except RecursionError as error:
        raise InvalidResultError(f"{field_name} is not a finite JSON tree") from error
    if type(shaped) is not dict:
        raise InvalidResultError(f"{field_name} has unexpected fields")
    mapping = cast(dict[str, object], shaped)
    if set(mapping) != set(keys):
        raise InvalidResultError(f"{field_name} has unexpected fields")
    return {key: mapping[key] for key in keys}


def _characterization_array(
    value: object, *, field_name: str, length: int | None = None
) -> list[object]:
    """Require an actual JSON array and its declared cardinality."""
    if type(value) is not list:
        raise InvalidResultError(f"{field_name} must be a JSON array")
    rows = cast(list[object], value)
    if length is not None and len(rows) != length:
        raise InvalidResultError(f"{field_name} has an invalid length")
    return rows


def _characterization_rows(
    value: object, keys: tuple[str, ...], *, field_name: str
) -> list[dict[str, object]]:
    """Detach a closed row array without accepting tuples or string stand-ins."""
    return [
        _characterization_mapping(row, keys, field_name=f"{field_name}[{index}]")
        for index, row in enumerate(
            _characterization_array(value, field_name=field_name)
        )
    ]


def _characterization_integer(
    value: object, *, field_name: str, minimum: int = 0
) -> int:
    """Require a topology integer, excluding booleans and numeric coercion."""
    if type(value) is not int or value < minimum:
        raise InvalidResultError(f"{field_name} must be an integer >= {minimum}")
    return value


def _characterization_f64(value: object, *, field_name: str) -> float:
    """Decode one canonical finite binary64 string, preserving signed zero."""
    if type(value) is not str or re.fullmatch(r"[0-9a-f]{16}", value) is None:
        raise InvalidResultError(f"{field_name} must be a lowercase F64 string")
    decoded = float(struct.unpack(">d", bytes.fromhex(value))[0])
    if not math.isfinite(decoded):
        raise InvalidResultError(f"{field_name} must encode a finite binary64")
    return decoded


def _characterization_ratio(value: object, *, field_name: str) -> Fraction:
    """Require the unique reduced p/q spelling with positive denominator."""
    if type(value) is not str or re.fullmatch(r"-?[0-9]+/[0-9]+", value) is None:
        raise InvalidResultError(f"{field_name} must be a normalized p/q string")
    numerator, denominator = value.split("/")
    try:
        ratio = Fraction(int(numerator), int(denominator))
    except (ValueError, ZeroDivisionError) as error:
        raise InvalidResultError(f"{field_name} has an invalid rational") from error
    if value != f"{ratio.numerator}/{ratio.denominator}":
        raise InvalidResultError(f"{field_name} is not a normalized rational")
    return ratio


def _require_characterization_digest(
    manifest: Mapping[str, object],
    digest: object,
    *,
    domain: str,
    field_name: str,
) -> None:
    """Rebuild an adjacent hash under the caller's fixed schema domain."""
    from radiosim.core.mmode.types import object_digest

    if manifest.get("schema_version") != domain:
        raise InvalidResultError(f"{field_name} has an unexpected schema_version")
    if type(digest) is not str or _SHA256.fullmatch(digest) is None:
        raise InvalidResultError(f"{field_name} digest is not a lowercase SHA-256")
    if object_digest(domain, dict(manifest)) != digest:
        raise InvalidResultError(f"{field_name} digest does not rebuild")


#: The initial harvest binds exactly the platform/Python cells observed; every
#: other cell and every newly observed NumPy/OpenBLAS dispatch class is admitted
#: afterwards.
#:
#: The ``scientific_sha256`` values below were measured on 2026-12-13 from the
#: live family fixtures, two polarized ones naming ``receptors.frame: ludwig3``,
#: at the gate dimensions -- ``49`` sidereal samples, ``lmax = 16``,
#: ``mmax = 15``, ``quadrature_nside = 8``, one 50 MHz channel, the qualified
#: two-antenna compact geometry.  The characterization test compares every family
#: run with them.  The cubes of the two cells are identical byte for byte; the
#: digests differ through the Earth-orientation table they record (the two
#: environments bundle different ones).  Each family passed the
#: every-run gate on real numbers rather than through its exact-zero corner:
#:
#: ===========================  ===================  ===================  ====================  ======
#: family                       tier-1a max / limit  tier-1c resid / tail  deficit q>h>f         factor
#: ===========================  ===================  ===================  ====================  ======
#: ``mmode_single_scalar_mode``  1.212e-13/2.327e-08  1.028e-08 / 1.41e5    0.577>6.9e-3>1.0e-8  5.6e7
#: ``mmode_point_stokes_i``      3.437e-13/6.627e-08  2.121e-08 / 8.12e4    1.112>1.5e-2>2.1e-8  5.2e7
#: ``mmode_point_full_stokes``   6.614e-09/7.175e-08  5.090e-05 / 492.9     1.347>6.7e-2>5.1e-5  2.6e4
#: ``mmode_circular_receptor``   7.136e-09/7.289e-08  5.089e-05 / 455.3     1.207>4.2e-2>5.1e-5  2.4e4
#: ===========================  ===================  ===================  ====================  ======
#:
#: The tier-1c floor at these dimensions is ``(24/16)**6 = 11.39``.  The two
#: polarized families named ``celestial`` until tier 1c, which refuses them
#: there (residual 0.167 and 0.181 Jy, tail factors 3.56 and 2.78): their
#: sources lie 15 deg from the celestial pole, inside the beam.
#:
#: History: the 2026-11-05 values (``3bb674a9...``, ``aa1fb642...``,
#: ``e10c8bb8...``, ``1e68c61d...``) were reproduced on the parent commit
#: ``1bd0ae4`` before the change; stage A moved them to ``31a97308...``,
#: ``e6ac69ea...``, ``7e15be5f...`` and ``c9a6058a...``; stage B to
#: ``15f0fa9d...``, ``0b91f414...``, ``b2413b0a...`` and ``d5cb1c37...``
#: through the solver's source bytes alone.  Tier 1c moved the two scalar
#: families through the source bytes alone (their cubes are bit-identical to
#: stage B and their tier-1a and tier-2 statistics unchanged) and the two
#: polarized families through their receptor frame as well, to
#: ``cac928d1...``, ``acc25eb8...``, ``5a286324...`` and ``33134c4d...``.  Its
#: residual bound (round 4) moved all four through the source bytes alone, to
#: ``e6bca812...``, ``8e8ea8ed...``, ``807bf5a5...`` and ``37745784...``: every
#: cube is bit-identical to round 3's, and each family's residual is far inside
#: the tail-residual limit of ``1e-3`` of its largest visibility.  Making both
#: tier-1c limits relative (round 5) moved them through the source bytes
#: alone again: every cube is bit-identical to round 4's, and every family's
#: largest visibility is above 1 Jy, so no limit it is judged by changed; that
#: gave ``307c24d4...``, ``ce7a1339...``, ``93899bad...`` and ``211373de...``,
#: the values stored here until 2026-12-12.  Nothing compared a run with them, and
#: they went stale as queue rows 31 and 64 (``mmax`` 16 to 15 and the governed
#: sources), 62 (the analytic beam's ``sin(theta)``) and 27 and 69 (the receptor
#: record) were merged.  The merge of those rows gave ``993413a8...``,
#: ``c6ee34d6...``, ``e0bc75dc...`` and ``e76e6bef...``; queue rows 32 to 34
#: (Jones terms, squint, pointing) moved them to ``57bb7cc6...``,
#: ``171690a6...``, ``7157fdff...`` and ``e001fea2...`` through the governed
#: source bytes alone.  Rows 35 to 37 and 65 moved them again, and
#: the cubes with them: every family's sources stay above the horizon all day, so
#: their cubes no longer carry its unresolved step (the deficits were 0.124,
#: 0.317, 0.362 and 0.348 Jy), the frame is frozen at mid-cycle with diurnal
#: aberration, and the snapshot holds the gate record.  They were
#: ``c0427b1d...``, ``939c9433...``, ``431f0567...`` and ``c6071098...`` (Python
#: 3.11) until a static turbulent screen and a continued troposphere entered the
#: solver (owner rows A5 and A6): the governed source bytes alone, every cube
#: byte-identical.
#: At checkpoint 2 (2026-12-16) they moved once more, measured on the merged
#: tree: row 69 and owner item A7 took each receptor's rule out of
#: ``receptor_sha256`` and the gate record out of the digest, and the governed
#: sources changed (a docstring and the low-elevation advice).  The osx-arm64
#: cells (Python 3.11) were ``8cb4d1c2...`` (point Stokes I), ``93bb92f5...`` (point full Stokes), ``adf185f7...`` (circular receptor) and
#: ``4277f7f4...`` (single scalar mode) before.  The linux-64 cells were measured then
#: for the first time, on ``compute04`` under the test session's CPU pin.
#: The checkpoint 2 repair (``Q``'s per-feed smearing in the m-mode kernel, its
#: ``T`` and ``Z`` delays continued) changed the governed ``solver.py`` and
#: ``transfer.py``, which the frame certificate hashes, and moved every cell
#: through those bytes alone: each family cube is bit-identical to the
#: checkpoint's on osx-arm64 and linux-64, Python 3.11 and 3.12.  The osx-arm64
#: Python 3.11 cells were ``92286dd6...``, ``7ec4cb21...``, ``d0c39bb6...`` and
#: ``fc09aaf0...`` before (same order as above).
#: Queue rows F07, N1 and N2 changed ``solver.py`` again (``Q``'s listed
#: ionosphere delay takes a turbulent screen's background column, and the
#: direct oracle's integrand ceiling became a function) and moved every cell
#: through those bytes alone: each family cube is bit-identical to ``f4e26a4f``'s
#: on osx-arm64 and linux-64, Python 3.11 and 3.12.  The osx-arm64 Python 3.11
#: cells were ``16a23d8c...``, ``f8e1f424...``, ``0acb07bc...`` and
#: ``baceb85c...`` before (same order as above).
#: Queue row M1 (2026-12-24: gate ``v6``, compiled dense leaves, ``Q`` read at
#: the chain's instant in the certificate) changed ``solver.py`` and moved every
#: cell through those bytes alone; no item of the row changes a published cube
#: (16 fixtures bit-identical before and after).  The osx-arm64 Python 3.11 cells
#: were ``77378e20...``, ``519ecfad...``, ``dc544122...`` and ``06afcfa9...``
#: before (same order as above); osx-arm64 was measured on an M1 Pro, linux-64
#: on ``compute04``.  Its repair 1 (2026-12-25: the stored-predicate check, the
#: all-zero reference in the refusal text and the troposphere advice) changed
#: ``solver.py`` again and moved every cell through those bytes alone; the
#: osx-arm64 Python 3.11 cells were ``4640bedb...``, ``df35343d...``,
#: ``4343bd14...`` and ``3023f8b4...`` before.  The osx-64 cells still hold
#: their earlier values and fail until they are harvested again.
#:
#: The osx-64 cells were harvested (queue row 10) from the failure logs of
#: GitHub-hosted CI run 50844355261 at ``5af78083``, jobs
#: ``osx-64 / Python 3.11`` and ``osx-64 / Python 3.12`` (``macos-15-intel``, an
#: Intel Core i7-8700B, under the test session's CPU pin).  The log gives only
#: the digest, so no osx-64 cube was compared.  Admitted by owner decision of
#: 2026-12-22 as the review this table asks for.  CI run 50926576904 at
#: ``1da1506e``, a second run on the same runner class and pin, printed the same
#: eight values.
#:
#: No other environment cell is claimed; a run in one fails the characterization
#: test rather than skipping it.  A further cell is admitted only after
#: review, never by appending a digest a CI run printed.
_MMODE_CHARACTERIZATION_OBSERVATIONS: Final[
    Mapping[str, Mapping[str, tuple[str, ...]]]
] = MappingProxyType(
    {
        "mmode_single_scalar_mode": MappingProxyType(
            {
                "linux-64-py311": (
                    "cfd8dfd9ae260a5a8757e7c026ed93656f0a9cb6f11925062af5c28420e2bded",
                ),
                "linux-64-py312": (
                    "8471d06dd5612c0ac1620b815d474f4622d9298dd5e4ff2fd021e70b72f7ddce",
                ),
                "osx-64-py311": (
                    "41e99ef050829b35c73976ce80ee9cc2348efad34d57ed9e15874b09d60d5774",
                ),
                "osx-64-py312": (
                    "4d8865b4d4bc379cec92198587c3d5b79450b176a75600b6573ccfd4d5a1427f",
                ),
                "osx-arm64-py311": (
                    "38f7e33b195a616093c42832a5254b688d73b1932b52999c955e241c75703946",
                ),
                "osx-arm64-py312": (
                    "f96f7939a64c29c835856c3d35e1c3126e71561336f2a0bc316017ac791ec3e3",
                ),
            }
        ),
        "mmode_point_stokes_i": MappingProxyType(
            {
                "linux-64-py311": (
                    "df8515e39bda513c55c1f10da2d4a14f777e480c7aa060950ebb8fdbf52f6b40",
                ),
                "linux-64-py312": (
                    "d018f7bf4a07133045ea974833a2d72cce6fa26f3f38c39e6aa88c628540867c",
                ),
                "osx-64-py311": (
                    "be9ed69bb57b73b24c4ef759a810eaba93564546c409b65fac1a1623609ae44b",
                ),
                "osx-64-py312": (
                    "a02d83bea159890e89fc5ac01f3ca03f72ebbe051c0d45ceeef24aa70d56922c",
                ),
                "osx-arm64-py311": (
                    "1d863d599e5535fe32e889d39abe35053c995ffaef4091bcb8c5a58a3859517e",
                ),
                "osx-arm64-py312": (
                    "a9c822a2f368090c39248cead72eecd0b3ad5e01147803c06821fa8ee6bb1372",
                ),
            }
        ),
        "mmode_point_full_stokes": MappingProxyType(
            {
                "linux-64-py311": (
                    "60fa0ab29672718144d908c7823853d78c13def994d3392f29db64830515591b",
                ),
                "linux-64-py312": (
                    "b1ed268cc305a4b17b7d358a195a9b28f5ef05f238af2f5a12754aa049d6857c",
                ),
                "osx-64-py311": (
                    "b2ff21861b491bddbc02542037d1d3f5bc4171659f33b33f14ff38a14540ab5f",
                ),
                "osx-64-py312": (
                    "7ccec9890b5ee69dc949f1fa13bba59798c2deaba920e8092dd6c805003ba3a0",
                ),
                "osx-arm64-py311": (
                    "b2641047a99d92cd5ee19facc364b9c2c95a27edde594829978f1c2af9c51e00",
                ),
                "osx-arm64-py312": (
                    "32391cf75f71c75cf8620ac77a14668a2862644c469388b2fc97692564cfd04c",
                ),
            }
        ),
        "mmode_circular_receptor": MappingProxyType(
            {
                "linux-64-py311": (
                    "bbc8f5770dd550a0273091d05d4affb3cf7339d3db84a4bf603b2ff8f96d52e1",
                ),
                "linux-64-py312": (
                    "25470ad67c7513e02a5c28f0353cb34e0bc79bf86dfdf3e16f959f27a17b9bab",
                ),
                "osx-64-py311": (
                    "2e5531483f006da29a419ea8b6206ae10388c967476763aa9bbab8b797d22de4",
                ),
                "osx-64-py312": (
                    "e2efa92a66899c14f9d716aca76f93e30d02edbe0a83974e55c3d1e0d383b2b2",
                ),
                "osx-arm64-py311": (
                    "b65b975ded437a98202e74e53eac2d3b58ee9bf6f43090c1915499b837a33d18",
                ),
                "osx-arm64-py312": (
                    "bea369cdc5f421f13649910d2443ae9bc6bd737f32415e2bba14119d7ffa0f84",
                ),
            }
        ),
    }
)


def mmode_characterization_observation_set(
    family_id: str,
) -> dict[str, tuple[str, ...]]:
    """Return one family's observation set.

    The value is a mapping from environment cell to the admitted
    ``scientific_sha256`` values for that cell -- never a bare digest, because a
    single-machine digest is not a pin.  A cell absent from the mapping has not
    been harvested; adding one is a deliberate admission step, not
    this function's.
    """
    if family_id not in MMODE_CHARACTERIZATION_FAMILIES:
        raise InvalidResultError(f"unknown characterization family {family_id!r}")
    return {
        cell: tuple(digests)
        for cell, digests in _MMODE_CHARACTERIZATION_OBSERVATIONS[family_id].items()
    }


def _characterization_time_manifest(grid: Any) -> dict[str, Any]:
    """Return the result-derived UTC-grid manifest the time domain covers."""
    from radiosim.core.mmode.types import f64be

    jd1 = np.asarray(grid.utc_jd1, dtype=np.float64)
    jd2 = np.asarray(grid.utc_jd2, dtype=np.float64)
    widths = np.asarray(grid.integration_time_seconds, dtype=np.float64)
    return {
        "schema_version": MMODE_CHARACTERIZATION_TIME_DOMAIN,
        "axis_order": ["sample"],
        "shape": [int(jd1.shape[0])],
        "interval_semantics": str(grid.interval_semantics),
        "start_time_iso": str(grid.start_time_iso),
        "center_jd1_f64be": [f64be(value) for value in jd1.tolist()],
        "center_jd2_f64be": [f64be(value) for value in jd2.tolist()],
        "integration_time_seconds_f64be": [f64be(value) for value in widths.tolist()],
    }


def _characterization_require(condition: bool, field_name: str) -> None:
    if not condition:
        raise InvalidResultError(f"invalid characterization {field_name}")


def _characterization_equal(actual: object, expected: object, field_name: str) -> None:
    """Compare JSON values without Python's bool/int or int/float equality."""
    left = _characterization_json(actual, field_name=field_name)
    right = _characterization_json(expected, field_name=field_name)
    _characterization_require(
        json.dumps(left, sort_keys=True, separators=(",", ":"), allow_nan=False)
        == json.dumps(right, sort_keys=True, separators=(",", ":"), allow_nan=False),
        field_name,
    )


def _characterization_f64_array(
    value: object, *, field_name: str, length: int
) -> list[float]:
    return [
        _characterization_f64(item, field_name=field_name)
        for item in _characterization_array(value, field_name=field_name, length=length)
    ]


def _characterization_solver(result: SimulationResult) -> MModeSolverResultProvenance:
    if (
        type(result) is not SimulationResult
        or type(result.solver) is not MModeSolverResultProvenance
    ):
        raise InvalidResultError("characterization requires a live m-mode result")
    return result.solver


def _characterization_temporal(
    phase: Mapping[str, object], result: SimulationResult
) -> None:
    """Rebuild exact turns and their locked-IERS time mapping from center zero."""
    from radiosim.core.mmode.time import installed_iers_context, utc_times_are_covered
    from radiosim.core.mmode.types import array_digest, f64be, object_digest

    # Astropy exposes dynamically generated quantities without complete stubs.
    time_type: Any = import_module("astropy.time").Time
    n = len(result.time_grid.utc_jd1)
    _characterization_require(n > 0, "time grid cardinality")
    turn_keys = tuple(
        "schema_version sidereal_samples integration_fraction_f64be "
        "integration_fraction_ratio exposure_width_turn horizon_lo_turn "
        "horizon_hi_turn center_turns lower_edge_turns upper_edge_turns".split()
    )
    turn = _characterization_mapping(
        phase["canonical_era_turn_grid"], turn_keys, field_name="turn grid"
    )
    _require_characterization_digest(
        turn,
        phase["canonical_era_turn_grid_sha256"],
        domain="radiosim.mmode-era-turn-grid.v1",
        field_name="turn grid",
    )
    _characterization_equal(turn["sidereal_samples"], n, "turn grid sample count")
    fraction = _characterization_f64(
        turn["integration_fraction_f64be"], field_name="integration fraction"
    )
    _characterization_require(0.0 < fraction <= 1.0, "integration fraction range")
    exact_fraction = Fraction(fraction)
    _characterization_require(
        _characterization_ratio(
            turn["integration_fraction_ratio"], field_name="integration fraction ratio"
        )
        == exact_fraction,
        "integration fraction ratio",
    )
    centers = [Fraction(k, n) for k in range(n)]
    lower = [(Fraction(2 * k) - exact_fraction) / (2 * n) for k in range(n)]
    upper = [(Fraction(2 * k) + exact_fraction) / (2 * n) for k in range(n)]
    horizon = [Fraction(-1, 2 * n), Fraction(2 * n - 1, 2 * n)]
    sequences = {"center": centers, "lower_edge": lower, "upper_edge": upper}
    for name, exact in sequences.items():
        expected = [f"{item.numerator}/{item.denominator}" for item in exact]
        _characterization_equal(turn[f"{name}_turns"], expected, f"{name} turns")
    for name, ratio in (
        ("exposure_width_turn", exact_fraction / n),
        ("horizon_lo_turn", horizon[0]),
        ("horizon_hi_turn", horizon[1]),
    ):
        _characterization_require(
            _characterization_ratio(turn[name], field_name=name) == ratio, name
        )
    radian_keys = tuple(
        "schema_version canonical_era_turn_grid_sha256 "
        "era_center_turn_sha256 era_lower_edge_turn_sha256 "
        "era_upper_edge_turn_sha256 tau_f64be delta_alpha_rad_f64be "
        "horizon_lo_rad_f64be horizon_hi_rad_f64be era_center_rad_sha256 "
        "era_lower_edge_rad_sha256 era_upper_edge_rad_sha256".split()
    )
    radian = _characterization_mapping(
        phase["canonical_era_grid"], radian_keys, field_name="radian grid"
    )
    tau = float.fromhex("0x1.921fb54442d18p+2")
    expected_radian: dict[str, object] = {
        "schema_version": "radiosim.mmode-era-grid.v2",
        "canonical_era_turn_grid_sha256": phase["canonical_era_turn_grid_sha256"],
        "tau_f64be": f64be(tau),
        "delta_alpha_rad_f64be": f64be(float(Fraction(tau) * exact_fraction / n)),
        "horizon_lo_rad_f64be": f64be(float(Fraction(tau) * horizon[0])),
        "horizon_hi_rad_f64be": f64be(float(Fraction(tau) * horizon[1])),
    }
    for name, exact in sequences.items():
        expected_radian[f"era_{name}_turn_sha256"] = object_digest(
            f"radiosim.mmode-era-{name.replace('_', '-')}-turns.v1",
            turn[f"{name}_turns"],
        )
        expected_radian[f"era_{name}_rad_sha256"] = array_digest(
            "radiosim.mmode-era-radian-array.v1",
            name,
            ["sample"],
            "rad",
            np.asarray(
                [float(Fraction(tau) * item) for item in exact], dtype=np.float64
            ),
            dtype="float64-be",
        )
    _characterization_equal(radian, expected_radian, "radian grid")
    _require_characterization_digest(
        radian,
        phase["canonical_era_grid_sha256"],
        domain="radiosim.mmode-era-grid.v2",
        field_name="radian grid",
    )

    time_keys = tuple(
        "schema_version scale axis_order shape center_jd1_f64be "
        "center_jd2_f64be lower_jd1_f64be lower_jd2_f64be upper_jd1_f64be "
        "upper_jd2_f64be".split()
    )
    times = {
        scale: _characterization_mapping(
            phase[f"{scale}_manifest"], time_keys, field_name=scale
        )
        for scale in ("utc", "ut1")
    }
    decoded: dict[str, dict[str, list[float]]] = {}
    for scale, manifest in times.items():
        _require_characterization_digest(
            manifest,
            phase[f"{scale}_sha256"],
            domain=f"radiosim.mmode-{scale}-grid.v1",
            field_name=scale,
        )
        _characterization_equal(manifest["scale"], scale, f"{scale} scale")
        _characterization_equal(manifest["axis_order"], ["sample"], f"{scale} axis")
        _characterization_equal(manifest["shape"], [n], f"{scale} shape")
        decoded[scale] = {
            f"{position}_jd{part}": _characterization_f64_array(
                manifest[f"{position}_jd{part}_f64be"],
                field_name=f"{scale} {position} jd{part}",
                length=n,
            )
            for position in ("center", "lower", "upper")
            for part in (1, 2)
        }
    anchor1 = decoded["ut1"]["center_jd1"][0]
    anchor2 = decoded["ut1"]["center_jd2"][0]
    rate = Fraction("1.00273781191135448")
    ut1_pairs: dict[str, tuple[Any, Any]] = {}
    for name, exact in {
        "center": centers,
        "lower": lower,
        "upper": upper,
        "horizon": horizon,
    }.items():
        ut1_pairs[name] = (
            np.full(len(exact), anchor1, dtype=np.float64),
            np.asarray(
                [float(Fraction(anchor2) + item / rate) for item in exact],
                dtype=np.float64,
            ),
        )
    with installed_iers_context() as installed:
        _characterization_equal(
            phase["iers_table_sha256"],
            installed.table_sha256,
            "installed IERS identity",
        )
        utc_values: dict[str, Any] = {}
        for name, pair in ut1_pairs.items():
            utc_values[name] = time_type(pair[0], pair[1], format="jd", scale="ut1").utc
            _characterization_require(
                utc_times_are_covered(utc_values[name]), f"{name} IERS coverage"
            )
        anchor_utc = time_type(anchor1, anchor2, format="jd", scale="ut1").utc
        _characterization_equal(
            str(anchor_utc.isot), str(result.time_grid.start_time_iso), "anchor ISO"
        )
        for scale in ("utc", "ut1"):
            for name in ("center", "lower", "upper"):
                # The UT1 manifest states the exact-turn UT1 exposure edges,
                # never the UTC edges under a UT1 label.
                pair = (
                    ut1_pairs[name]
                    if scale == "ut1"
                    else (utc_values[name].jd1, utc_values[name].jd2)
                )
                for part in (1, 2):
                    _characterization_equal(
                        times[scale][f"{name}_jd{part}_f64be"],
                        [f64be(float(item)) for item in pair[part - 1]],
                        f"{scale} {name} jd{part}",
                    )
        _characterization_equal(
            times["utc"]["center_jd1_f64be"],
            [f64be(float(item)) for item in result.time_grid.utc_jd1],
            "result UTC jd1",
        )
        _characterization_equal(
            times["utc"]["center_jd2_f64be"],
            [f64be(float(item)) for item in result.time_grid.utc_jd2],
            "result UTC jd2",
        )
        widths = np.asarray(
            (utc_values["upper"] - utc_values["lower"]).to_value("s"), dtype=np.float64
        )
        _characterization_equal(
            [f64be(float(item)) for item in widths],
            [f64be(float(item)) for item in result.time_grid.integration_time_seconds],
            "result exposure widths",
        )


def _characterization_geometry(
    phase: Mapping[str, object], result: SimulationResult
) -> tuple[
    dict[str, object],
    list[dict[str, object]],
    list[dict[str, object]],
    list[dict[str, object]],
    list[dict[str, object]],
]:
    """Join retained geometry and receptor rows to the immutable result."""
    from radiosim.core.mmode.types import f64be

    units: Any = import_module("astropy.units")
    earth_location: Any = import_module("astropy.coordinates").EarthLocation
    site = _characterization_mapping(
        phase["site_manifest"],
        (
            "schema_version",
            "longitude_deg_f64be",
            "latitude_deg_f64be",
            "height_m_f64be",
            "itrs_xyz_m_f64be",
        ),
        field_name="site",
    )
    location = result.instrument.location
    earth = earth_location.from_geodetic(
        location.longitude_deg * units.deg,
        location.latitude_deg * units.deg,
        location.height_m * units.m,
    )
    longitude = float(earth.lon.to_value(units.deg))
    latitude = float(earth.lat.to_value(units.deg))
    height = float(earth.height.to_value(units.m))
    rebuilt = earth_location.from_geodetic(
        longitude * units.deg, latitude * units.deg, height * units.m
    )
    expected_site = {
        "schema_version": "radiosim.mmode-site.v1",
        "longitude_deg_f64be": f64be(longitude),
        "latitude_deg_f64be": f64be(latitude),
        "height_m_f64be": f64be(height),
        "itrs_xyz_m_f64be": [
            f64be(float(item.to_value(units.m)))
            for item in (rebuilt.x, rebuilt.y, rebuilt.z)
        ],
    }
    _characterization_equal(site, expected_site, "result site")
    _require_characterization_digest(
        site, phase["site_sha256"], domain="radiosim.mmode-site.v1", field_name="site"
    )
    lon, lat = math.radians(longitude), math.radians(latitude)
    triad = np.asarray(
        (
            (-math.sin(lon), math.cos(lon), 0.0),
            (
                -math.sin(lat) * math.cos(lon),
                -math.sin(lat) * math.sin(lon),
                math.cos(lat),
            ),
            (
                math.cos(lat) * math.cos(lon),
                math.cos(lat) * math.sin(lon),
                math.sin(lat),
            ),
        ),
        dtype=np.float64,
    )
    antennas = _characterization_rows(
        phase["antenna_rows"],
        ("antenna_index", "name", "itrs_xyz_m_f64be"),
        field_name="antennas",
    )
    positions_itrs = (
        np.asarray(
            [antenna.position_enu_m for antenna in result.instrument.antennas],
            dtype=np.float64,
        )
        @ triad
    )
    expected_antennas = [
        {
            "antenna_index": index,
            "name": antenna.id.name,
            "itrs_xyz_m_f64be": [
                f64be(float(value)) for value in positions_itrs[index]
            ],
        }
        for index, antenna in enumerate(result.instrument.antennas)
    ]
    _characterization_equal(antennas, expected_antennas, "result antennas")
    baselines = _characterization_rows(
        phase["baseline_rows"],
        ("baseline_index", "antenna1_index", "antenna2_index", "itrs_vector_m_f64be"),
        field_name="baselines",
    )
    by_number = {
        antenna.id.number: index
        for index, antenna in enumerate(result.instrument.antennas)
    }
    vectors_itrs = (
        np.asarray(
            [row.vector_enu_m for row in result.selection.baselines], dtype=np.float64
        )
        @ triad
    )
    expected_baselines = [
        {
            "baseline_index": index,
            "antenna1_index": by_number[row.ant1.number],
            "antenna2_index": by_number[row.ant2.number],
            "itrs_vector_m_f64be": [
                f64be(float(value)) for value in vectors_itrs[index]
            ],
        }
        for index, row in enumerate(result.selection.baselines)
    ]
    _characterization_equal(baselines, expected_baselines, "result baselines")
    frequencies = _characterization_rows(
        phase["frequency_rows"],
        ("frequency_index", "center_hz_f64be", "width_hz_f64be"),
        field_name="frequencies",
    )
    _characterization_require(
        len(frequencies) == len(result.frequencies_hz), "frequency count"
    )
    for index, row in enumerate(frequencies):
        _characterization_equal(row["frequency_index"], index, "frequency index")
        _characterization_equal(
            row["center_hz_f64be"],
            f64be(float(result.frequencies_hz[index])),
            "frequency center",
        )
        _characterization_require(
            _characterization_f64(row["width_hz_f64be"], field_name="frequency width")
            >= 0.0,
            "frequency width",
        )
    receptors = _characterization_rows(
        phase["receptor_rows"],
        (
            "antenna_index",
            "basis",
            "labels",
            "feed_rotation_rad_f64be",
            "feed_angle_rad_f64be",
            "receptor_frame",
            "mount_type",
            "full_efield",
            "parked_feed_angle_rad_f64be",
        ),
        field_name="receptors",
    )
    from radiosim.core.receptor import is_full_efield_definition

    definitions = {
        assignment.antenna_id.number: assignment.definition
        for assignment in result.beam_state.resolved.assignments
    }
    frame = result.receptors.frame
    expected_receptors: list[dict[str, object]] = []
    for index, antenna in enumerate(result.instrument.antennas):
        resolved = result.receptors.receptor_by_antenna[antenna.id]
        parked = resolved.parked_feed_angle_rad
        expected_receptors.append(
            {
                "antenna_index": index,
                "basis": resolved.basis,
                "labels": list(resolved.feed_array),
                "feed_rotation_rad_f64be": f64be(resolved.feed_rotation_rad),
                "feed_angle_rad_f64be": [
                    f64be(value) for value in resolved.feed_angle_rad
                ],
                "receptor_frame": "omitted" if frame is None else frame,
                "mount_type": antenna.mount_type or "unspecified",
                "full_efield": bool(
                    is_full_efield_definition(definitions[antenna.id.number])
                ),
                "parked_feed_angle_rad_f64be": (
                    None if parked is None else f64be(parked)
                ),
            }
        )
    _characterization_equal(receptors, expected_receptors, "result receptors")
    expected_correlations = [
        {"correlation_index": index, "p_label": name[0], "q_label": name[1]}
        for index, name in enumerate(result.correlations)
    ]
    _characterization_equal(
        phase["correlation_rows"], expected_correlations, "result correlations"
    )
    return site, antennas, baselines, frequencies, receptors


def _characterization_identity(
    value: object,
    digest: object,
    *,
    domain: str,
    kind: str,
    scalars: list[tuple[str, str, object]],
    field_name: str,
) -> None:
    """Authenticate the complete typed projection emitted by this producer."""
    manifest = _characterization_mapping(
        value,
        ("schema_version", "identity_kind", "scalar_rows", "array_rows"),
        field_name=field_name,
    )
    expected = {
        "schema_version": domain,
        "identity_kind": kind,
        "scalar_rows": [
            {"name": name, "type": scalar_type, "value": scalar}
            for name, scalar_type, scalar in sorted(scalars)
        ],
        "array_rows": [],
    }
    _characterization_equal(manifest, expected, field_name)
    _require_characterization_digest(
        manifest, digest, domain=domain, field_name=field_name
    )


def _characterization_response_key(
    handler_id: str, assignment: Any, result: SimulationResult
) -> str:
    """Return the producer's response key for one mispointed or rough antenna.

    The m-mode solver groups its beam rows by ``BeamSystem.response_key``,
    which keys a pointing offset by the antenna's resolved body frame and a
    surface error by its RMS.  The record is accepted only if it re-derives the
    same partition and the same ``response_key`` literal, so the key is rebuilt
    here from the retained assignment and the site latitude exactly as
    :func:`radiosim.core.beam.runtime.load_beam_system` builds it, for either
    pointing form.  Squint and full-efield antennas are outside the record's
    scope and refused before this point, so their halves of the key are absent.
    """
    from radiosim.core.beam.body_frame import resolve_body_frame
    from radiosim.core.beam.runtime import (
        _frame_site_latitude,  # pyright: ignore[reportPrivateUsage]
        _response_key,  # pyright: ignore[reportPrivateUsage]
    )

    latitude_rad = math.radians(result.instrument.location.latitude_deg)
    try:
        frame = resolve_body_frame(
            assignment.mount_type,
            assignment.pointing,
            _frame_site_latitude(latitude_rad, assignment),
        )
    except (TypeError, ValueError) as error:
        raise InvalidResultError(
            "characterization beam pointing does not resolve to a body frame"
        ) from error
    return _response_key(handler_id, frame, assignment.surface_error)


def _characterization_beams(
    phase: Mapping[str, object], result: SimulationResult
) -> list[dict[str, object]]:
    """Rebuild scalar response groups from retained loaded beam assignments."""
    rows = _characterization_rows(
        phase["beam_rows"],
        (
            "beam_index",
            "assigned_antenna_indices",
            "class_qualname",
            "electric_field_basis",
            "normalization",
            "parameter_identity_manifest",
            "parameter_identity_sha256",
        ),
        field_name="beams",
    )
    handlers = {handler.handler_id: handler for handler in result.beam_state.handlers}
    assignments = {
        assignment.antenna_id: assignment
        for assignment in result.beam_state.resolved.assignments
    }
    assigned_handlers = dict(result.beam_state.assignment_handler_ids)
    groups: dict[str, list[int]] = {}
    handler_ids: dict[str, str] = {}
    for index, antenna in enumerate(result.instrument.antennas):
        assignment = assignments[antenna.id]
        _characterization_require(
            assignment.squint is None
            and getattr(assignment.definition, "accepted_subset_version", None)
            != "sci005-stage3-full-efield-v1",
            "public scalar beam scope",
        )
        handler_id = assigned_handlers[antenna.id]
        key = handler_id
        if assignment.pointing is not None or assignment.surface_error is not None:
            key = _characterization_response_key(handler_id, assignment, result)
        groups.setdefault(key, []).append(index)
        handler_ids[key] = handler_id
    _characterization_require(len(rows) == len(groups), "beam group count")
    for index, ((response_key, indices), row) in enumerate(
        zip(groups.items(), rows, strict=True)
    ):
        handler = handlers[handler_ids[response_key]]
        _characterization_equal(row["beam_index"], index, "beam index")
        _characterization_equal(
            row["assigned_antenna_indices"], indices, "beam assignments"
        )
        _characterization_equal(row["class_qualname"], "BeamSystem", "beam owner")
        _characterization_equal(
            row["electric_field_basis"], "native_feed", "beam basis"
        )
        _characterization_equal(
            row["normalization"],
            "uvbeam_peak_common_v1"
            if handler.kind == "fits"
            else "unmodified_ideal_aperture_v1",
            "beam normalization",
        )
        _characterization_identity(
            row["parameter_identity_manifest"],
            row["parameter_identity_sha256"],
            domain="radiosim.mmode-parameter-identity.v1",
            kind=handler.kind,
            scalars=[
                ("definition_fingerprint", "literal", handler.definition_fingerprint),
                ("handler_kind", "literal", handler.kind),
                ("response_key", "literal", response_key),
                ("scientific_fingerprint", "literal", handler.scientific_fingerprint),
            ],
            field_name="beam parameter identity",
        )
    # Characterized families have no configured Jones chain. Do not admit the
    # producer's unrelated terms/chain_terms mismatch through characterization.
    _characterization_equal(phase["jones_term_rows"], [], "m-mode Jones rows")
    _characterization_equal(
        list(result.jones.get("enabled_terms", ())), [], "m-mode Jones inventory"
    )
    return rows


def _characterization_dimensions(
    phase: Mapping[str, object], result: SimulationResult
) -> dict[str, int]:
    from radiosim.core.mmode.types import (
        CONVENTION_IDENTITY,
        derive_mmode_dimensions,
        object_digest,
    )

    keys = (
        "sidereal_samples",
        "lmax",
        "mmax",
        "quadrature_nside",
        "lcheck",
        "mcheck",
        "qcheck",
    )
    raw = _characterization_mapping(
        phase["mmode_dimensions"], keys, field_name="dimensions"
    )
    dimensions = {
        key: _characterization_integer(value, field_name=key)
        for key, value in raw.items()
    }
    _characterization_require(
        0 <= dimensions["mmax"] <= dimensions["lmax"] <= 4096, "harmonic bounds"
    )
    q = dimensions["quadrature_nside"]
    _characterization_require(q > 0 and q & (q - 1) == 0, "quadrature power of two")
    expected = derive_mmode_dimensions(
        lmax=dimensions["lmax"], mmax=dimensions["mmax"], quadrature_nside=q
    )
    for name in ("lcheck", "mcheck", "qcheck"):
        _characterization_equal(dimensions[name], getattr(expected, name), name)
    snapshot = _characterization_solver(result).as_mapping()
    _characterization_equal(
        dimensions["sidereal_samples"],
        len(result.time_grid.utc_jd1),
        "solver sample count",
    )
    for name in ("sidereal_samples", "lmax", "mmax", "quadrature_nside"):
        value = _characterization_integer(snapshot[name], field_name=f"solver {name}")
        _characterization_equal(dimensions[name], value, f"solver {name}")
    _characterization_equal(
        phase["convention_identity_sha256"],
        object_digest("radiosim.mmode-conventions.v1", dict(CONVENTION_IDENTITY)),
        "convention identity",
    )
    for name, convention in (
        ("convention", "execution"),
        ("time_grid_convention", "era_turn_grid"),
        ("frame_model", "frozen_frame"),
        ("harmonic_convention", "harmonics"),
        ("transform_execution_policy", "execution_policy"),
    ):
        _characterization_equal(
            snapshot[name], CONVENTION_IDENTITY[convention], f"solver {name}"
        )
    _characterization_equal(
        snapshot["iers_table_sha256"],
        phase["iers_table_sha256"],
        "solver IERS identity",
    )
    _characterization_equal(
        snapshot["stokes_v_basis_bridge"],
        "radiosim.stokes-ne-theta-phi.v1",
        "Stokes convention",
    )
    _characterization_equal(
        snapshot["quadrature_policy"],
        "iso-gauss-ring-and-horizon-hemisphere-plus-qcheck.v2",
        "quadrature policy",
    )
    _characterization_equal(
        snapshot["truncation_policy"],
        "complete-frozen-direct-plus-local-shells.v2",
        "truncation policy",
    )
    _characterization_equal(phase["precision"], "standard", "phase precision")
    _characterization_equal(phase["result_dtype"], "complex128", "phase result dtype")
    _characterization_equal(
        str(result.visibilities.dtype), "complex128", "result dtype"
    )
    return dimensions


def _characterization_sky(
    phase: Mapping[str, object],
    result: SimulationResult,
    dimensions: Mapping[str, int],
    frequencies: list[dict[str, object]],
) -> None:
    """Validate every source and transfer direction, including all joins."""
    from radiosim.core.mmode.transfer import quadrature_grid
    from radiosim.core.mmode.types import f64be, object_digest
    from radiosim.core.sky.containers import TangentPolarizationFrame

    snapshot = _characterization_solver(result).as_mapping()
    _characterization_equal(
        snapshot["components"], ["point"], "public m-mode components"
    )
    _characterization_equal(
        snapshot["sky_representation"], "point_sources", "public m-mode representation"
    )
    component_keys = tuple(
        "component_index representation coordinate_frame polarization_frame "
        "polarization_frame_sha256 morphology_identity_manifest "
        "morphology_identity_sha256 direction_input_sha256s".split()
    )
    components = _characterization_rows(
        phase["sky_component_rows"], component_keys, field_name="sky components"
    )
    _characterization_require(len(components) == 1, "point component count")
    component = components[0]
    _characterization_equal(component["component_index"], 0, "point component index")
    _characterization_equal(
        component["representation"], "point_sources", "point representation"
    )
    _characterization_equal(
        component["coordinate_frame"], "icrs", "point coordinate frame"
    )
    counts = _characterization_array(
        snapshot["component_element_counts"],
        field_name="component element counts",
        length=1,
    )
    count = _characterization_integer(counts[0], field_name="point count", minimum=1)
    _characterization_identity(
        component["morphology_identity_manifest"],
        component["morphology_identity_sha256"],
        domain="radiosim.mmode-morphology-identity.v1",
        kind="point",
        scalars=[
            ("element_count", "integer", str(count)),
            ("representation", "literal", "point"),
        ],
        field_name="point morphology",
    )
    rows = _characterization_rows(
        phase["direction_input_rows"],
        ("direction_input_manifest", "direction_input_sha256"),
        field_name="direction rows",
    )
    catalog = _characterization_rows(
        phase["transfer_grid_catalog"],
        (
            "transfer_grid_id",
            "transfer_role",
            "transfer_nside",
            "expected_direction_count",
            "evaluated_direction_count",
            "direction_id_ledger_sha256",
        ),
        field_name="transfer catalog",
    )
    grids = (
        ("production", dimensions["quadrature_nside"]),
        ("diagnostic", dimensions["qcheck"]),
    )
    _characterization_require(
        len(rows) == count + sum(12 * nside**2 for _, nside in grids), "direction count"
    )
    _characterization_require(len(catalog) == len(grids), "transfer grid count")
    n_frequencies = len(frequencies)
    frequency_values = [row["center_hz_f64be"] for row in frequencies]
    direction_keys = tuple(
        "schema_version direction_id source_kind component_index "
        "source_index transfer_role transfer_nside cirs_direction_f64be "
        "run_frequency_hz_f64be active_frequency_mask "
        "resolved_stokes_iau_f64be integration_weight_f64be".split()
    )
    point_digests: list[object] = []
    has_linear = False
    has_polarization = False
    position = 0
    groups = [
        ("point", "none", 0, count),
        *[("transfer_quadrature", role, nside, 12 * nside**2) for role, nside in grids],
    ]
    for kind, role, nside, cardinality in groups:
        grid_nodes: Any = None
        grid_weights: Any = None
        if kind == "transfer_quadrature":
            grid_nodes, grid_weights = quadrature_grid(nside)
        identifiers: list[str] = []
        for source_index in range(cardinality):
            row = rows[position]
            position += 1
            manifest = _characterization_mapping(
                row["direction_input_manifest"],
                direction_keys,
                field_name="direction input",
            )
            _require_characterization_digest(
                manifest,
                row["direction_input_sha256"],
                domain="radiosim.mmode-direction-input.v1",
                field_name="direction input",
            )
            identifier = (
                f"point:0:{source_index}"
                if kind == "point"
                else f"transfer_quadrature:{role}:{nside}:{source_index}"
            )
            identifiers.append(identifier)
            for name, expected_value in (
                ("direction_id", identifier),
                ("source_kind", kind),
                ("component_index", 0),
                ("source_index", source_index),
                ("transfer_role", role),
                ("transfer_nside", nside),
                ("run_frequency_hz_f64be", frequency_values),
            ):
                _characterization_equal(
                    manifest[name], expected_value, f"direction {name}"
                )
            vector = _characterization_f64_array(
                manifest["cirs_direction_f64be"], field_name="CIRS vector", length=3
            )
            _characterization_require(
                abs(sum(value * value for value in vector) - 1.0) <= 1e-12,
                "CIRS unit vector",
            )
            mask = _characterization_array(
                manifest["active_frequency_mask"],
                field_name="active frequency mask",
                length=n_frequencies,
            )
            _characterization_require(
                all(type(value) is bool for value in mask), "boolean frequency mask"
            )
            weight = _characterization_f64(
                manifest["integration_weight_f64be"], field_name="direction weight"
            )
            if kind == "point":
                point_digests.append(row["direction_input_sha256"])
                stokes = _characterization_f64_array(
                    manifest["resolved_stokes_iau_f64be"],
                    field_name="point Stokes",
                    length=4 * n_frequencies,
                )
                expected_mask = [
                    any(value != 0.0 for value in stokes[4 * index : 4 * index + 4])
                    for index in range(n_frequencies)
                ]
                # The producer retains zero-valued source rows. Validate the
                # exact mask; do not introduce a new source-row count rule.
                _characterization_equal(mask, expected_mask, "point frequency mask")
                _characterization_equal(
                    manifest["integration_weight_f64be"],
                    f64be(1.0),
                    "point integration weight",
                )
                has_linear |= any(
                    stokes[index] != 0.0
                    for index in range(len(stokes))
                    if index % 4 in (1, 2)
                )
                has_polarization |= any(
                    stokes[index] != 0.0
                    for index in range(len(stokes))
                    if index % 4 != 0
                )
            else:
                _characterization_equal(
                    mask, [True] * n_frequencies, "transfer frequency mask"
                )
                _characterization_equal(
                    manifest["resolved_stokes_iau_f64be"], [], "transfer Stokes"
                )
                _characterization_require(weight > 0.0, "transfer weight positivity")
                _characterization_equal(
                    manifest["cirs_direction_f64be"],
                    [f64be(float(item)) for item in grid_nodes[source_index]],
                    "transfer grid node",
                )
                _characterization_equal(
                    manifest["integration_weight_f64be"],
                    f64be(float(grid_weights[source_index])),
                    "transfer grid weight",
                )
        if kind == "transfer_quadrature":
            expected_catalog = {
                "transfer_grid_id": f"{role}:{nside}",
                "transfer_role": role,
                "transfer_nside": nside,
                "expected_direction_count": cardinality,
                "evaluated_direction_count": cardinality,
                "direction_id_ledger_sha256": object_digest(
                    "radiosim.mmode-transfer-grid-direction-ids.v1", identifiers
                ),
            }
            _characterization_equal(
                catalog[0 if role == "production" else 1],
                expected_catalog,
                "transfer catalog entry",
            )
    _characterization_equal(
        component["direction_input_sha256s"],
        point_digests,
        "component direction references",
    )
    frame: object = (
        TangentPolarizationFrame.canonical("icrs").as_mapping()
        if has_linear
        else "not_applicable_no_linear_polarization"
    )
    _characterization_equal(
        component["polarization_frame"], frame, "component polarization frame"
    )
    _characterization_equal(
        component["polarization_frame_sha256"],
        object_digest("radiosim.sky-tangent-polarization.v1", frame),
        "component polarization digest",
    )
    _characterization_equal(
        snapshot["tangent_polarization_frame"],
        frame if has_linear else "not_applicable_scalar_m1",
        "solver tangent frame",
    )
    _characterization_equal(
        snapshot["execution_path"],
        "polarized" if has_polarization else "scalar",
        "solver Stokes execution path",
    )


def _characterization_input_manifest(
    result: SimulationResult,
    family_id: str,
    phase_input_identity_manifest: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate and retain the complete path-independent v2 input preimage."""
    from radiosim.core.mmode.types import object_digest

    phase = _characterization_mapping(
        phase_input_identity_manifest,
        _MMODE_PHASE_INPUT_KEYS,
        field_name="phase_input_identity_manifest",
    )
    if phase["schema_version"] != _MMODE_PHASE_INPUT_DOMAIN:
        raise InvalidResultError("phase input has an unexpected schema_version")
    solver = _characterization_solver(result)
    _ = solver.input_identity_sha256
    dimensions = _characterization_dimensions(phase, result)
    try:
        _characterization_temporal(phase, result)
    except (ValueError, TypeError, OverflowError, IndexError) as error:
        raise InvalidResultError("phase time mapping is not valid") from error
    site, antenna_rows, baseline_rows, frequency_rows, receptor_rows = (
        _characterization_geometry(phase, result)
    )
    beam_rows = _characterization_beams(phase, result)
    _characterization_sky(phase, result, dimensions, frequency_rows)
    phase_digest = object_digest(_MMODE_PHASE_INPUT_DOMAIN, phase)
    if phase_digest != solver.input_identity_sha256:
        raise InvalidResultError("phase input identity does not match the live solve")
    instrument = {
        "schema_version": _CHARACTERIZATION_INSTRUMENT_DOMAIN,
        "site_manifest": site,
        "antenna_rows": antenna_rows,
        "baseline_rows": baseline_rows,
    }
    receptors = {
        "schema_version": _CHARACTERIZATION_RECEPTOR_DOMAIN,
        "receptor_rows": receptor_rows,
    }
    loaded_beam = {
        "schema_version": _CHARACTERIZATION_BEAM_DOMAIN,
        "beam_rows": beam_rows,
    }
    manifest = {
        "schema_version": MMODE_CHARACTERIZATION_INPUT_DOMAIN,
        "family_id": family_id,
        "fixture_id": family_id,
        "phase_input_identity_manifest": phase,
        "phase_input_identity_sha256": phase_digest,
        "instrument_manifest": instrument,
        "instrument_sha256": object_digest(
            _CHARACTERIZATION_INSTRUMENT_DOMAIN, instrument
        ),
        "receptor_manifest": receptors,
        "receptor_sha256": object_digest(_CHARACTERIZATION_RECEPTOR_DOMAIN, receptors),
        "loaded_beam_manifest": loaded_beam,
        "beam_loaded_fingerprint": object_digest(
            _CHARACTERIZATION_BEAM_DOMAIN, loaded_beam
        ),
        "correlations": list(result.correlations),
        "polarization_basis": str(result.polarization_basis),
        "frequencies_hz_f64be": [row["center_hz_f64be"] for row in frequency_rows],
    }
    if tuple(manifest) != _CHARACTERIZATION_INPUT_KEYS:
        raise InvalidResultError("characterization input manifest construction drifted")
    return manifest


def mmode_characterization_record(
    result: SimulationResult,
    *,
    family_id: str,
    phase_input_identity_manifest: Mapping[str, Any],
) -> dict[str, Any]:
    """Return the characterization record for one m-mode family.

    Each family records the raw cube, ``scientific_sha256``, solver snapshot,
    ERA/UTC grid, harmonic index table, and input identity.  Every part is
    derived from the retained result, deterministically, so two calls on one
    result are equal and the strict validator re-derives each digest from the
    same preimage.

    The raw cube uses the generic visibility-cube digest domain; the harmonic
    index table is the packed block table the solver itself builds for the run's
    ``(lmax, mmax)``, under its own domain; the two remaining digests use
    namespaced characterization domains.
    """
    from radiosim.core.mmode.harmonics import scalar_packed_block_table
    from radiosim.core.mmode.types import array_digest, object_digest

    if type(family_id) is not str or family_id not in MMODE_CHARACTERIZATION_FAMILIES:
        raise InvalidResultError(f"unknown characterization family {family_id!r}")
    if (
        type(result) is not SimulationResult
        or type(result.solver) is not MModeSolverResultProvenance
    ):
        raise InvalidResultError(
            "a characterization family record requires an m-mode result"
        )
    characterization_input = _characterization_input_manifest(
        result,
        family_id,
        phase_input_identity_manifest,
    )
    snapshot = result.solver.as_mapping()
    cube = np.asarray(result.visibilities)
    dtype = "complex64-be" if cube.dtype.itemsize == 8 else "complex128-be"
    table = scalar_packed_block_table(
        lmax=int(snapshot["lmax"]), mmax=int(snapshot["mmax"])
    )
    characterization_time = _characterization_time_manifest(result.time_grid)
    record = {
        "family_id": family_id,
        "raw_cube_sha256": array_digest(
            "radiosim.mmode-visibility-cube.v1",
            "visibility_cube",
            ["time", "baseline", "frequency", "correlation"],
            "Jy",
            cube,
            dtype=dtype,
        ),
        "scientific_sha256": result.scientific_sha256,
        "solver_snapshot": snapshot,
        "characterization_time_manifest": characterization_time,
        "era_utc_grid_sha256": object_digest(
            MMODE_CHARACTERIZATION_TIME_DOMAIN,
            characterization_time,
        ),
        "harmonic_index_table_sha256": table.block_table_sha256,
        "characterization_input_manifest": characterization_input,
        "input_identity_sha256": object_digest(
            MMODE_CHARACTERIZATION_INPUT_DOMAIN,
            characterization_input,
        ),
    }
    if tuple(record) != MMODE_CHARACTERIZATION_RECORD_KEYS:
        raise InvalidResultError("characterization record construction drifted")
    return record


#: The tagged solver union.  ``rime`` results keep the unchanged
#: ``SolverResultProvenance`` arm, byte for byte.
SolverProvenanceUnion = SolverResultProvenance | MModeSolverResultProvenance

#: The exact m-mode snapshot key set, in order.  Unknown or missing
#: keys reject on both the written and the read side.
MMODE_SOLVER_SNAPSHOT_KEYS: tuple[str, ...] = (
    "solver",
    "sky_representation",
    "convention",
    "execution_path",
    "components",
    "component_element_counts",
    "time_grid_convention",
    "frame_model",
    "harmonic_convention",
    "sidereal_samples",
    "lmax",
    "mmax",
    "quadrature_nside",
    "quadrature_policy",
    "truncation_policy",
    "tangent_polarization_frame",
    "stokes_v_basis_bridge",
    "iers_table_sha256",
    "frame_certificate_sha256",
    "transform_execution_policy",
    "direct_gate",
)


@dataclass(frozen=True, slots=True)
class ResultPerformance:
    """Finite nonnegative timings for one result construction."""

    setup_seconds: float
    solver_seconds: float
    #: Wall time of the ``point`` component; ``0.0`` when it did not run.
    #: Component timings are nondeterministic and therefore stay out of both
    #: fingerprints.
    solver_point_seconds: float
    #: Wall time of the ``healpix`` component; ``0.0`` when it did not run.
    solver_healpix_seconds: float
    result_construction_seconds: float
    host_transfer_seconds: float
    total_seconds: float

    def __init_subclass__(cls, **kwargs: object) -> None:
        _reject_subclass("ResultPerformance")

    def __post_init__(self) -> None:
        normalized: dict[str, float] = {}
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, (bool, np.bool_)):
                raise InvalidResultError(f"{field.name} must be finite and nonnegative")
            try:
                number = float(value)
            except (TypeError, ValueError, OverflowError) as exc:
                raise InvalidResultError(
                    f"{field.name} must be finite and nonnegative"
                ) from exc
            if not math.isfinite(number) or number < 0.0:
                raise InvalidResultError(f"{field.name} must be finite and nonnegative")
            normalized[field.name] = number
            object.__setattr__(self, field.name, number)
        minimum_total = (
            normalized["setup_seconds"]
            + normalized["solver_seconds"]
            + normalized["result_construction_seconds"]
            + normalized["host_transfer_seconds"]
        )
        allowance = 32.0 * np.finfo(np.float64).eps * max(1.0, minimum_total)
        if normalized["total_seconds"] + allowance < minimum_total:
            raise InvalidResultError(
                "total_seconds is not coherent with component times"
            )
        component_total = (
            normalized["solver_point_seconds"] + normalized["solver_healpix_seconds"]
        )
        component_allowance = (
            32.0 * np.finfo(np.float64).eps * max(1.0, component_total)
        )
        if component_total > normalized["solver_seconds"] + component_allowance:
            raise InvalidResultError(
                "solver component times are not coherent with solver_seconds"
            )

    def to_snapshot(self) -> FrozenMapping:
        return json_safe_mapping(
            {field.name: getattr(self, field.name) for field in fields(self)}
        )


def _immutable_array(
    value: object,
    *,
    dtype: DTypeLike | None = None,
) -> NDArray[np.generic]:
    try:
        array = np.array(
            value,
            dtype=dtype,
            order="C",
            copy=True,
            subok=False,
        )
    except (TypeError, ValueError, OverflowError) as exc:
        raise InvalidResultError("result array could not be normalized") from exc
    if array.dtype.hasobject:
        raise InvalidResultError("object arrays are not supported")
    # A long-double array is stored with its padding bytes zeroed, so equal
    # values give equal bytes in the result, its fingerprints and its files.
    array = canonical_long_double(array)
    return np.ndarray(array.shape, dtype=array.dtype, buffer=array.tobytes(order="C"))


def _coordinates(
    frequencies_hz: object,
    channel_widths_hz: object,
) -> tuple[np.ndarray, np.ndarray]:
    frequencies = cast(
        NDArray[np.float64],
        _immutable_array(frequencies_hz, dtype=np.float64),
    )
    widths = cast(
        NDArray[np.float64],
        _immutable_array(channel_widths_hz, dtype=np.float64),
    )
    if frequencies.ndim != 1 or not frequencies.size:
        raise ResultCoordinateError("frequencies_hz must be nonempty and 1-dimensional")
    if widths.shape != frequencies.shape:
        raise ResultCoordinateError("channel_widths_hz must match frequencies_hz shape")
    if (
        not np.all(np.isfinite(frequencies))
        or not np.all(frequencies > 0.0)
        or not np.all(np.diff(frequencies) > 0.0)
    ):
        raise ResultCoordinateError(
            "frequencies_hz must be finite, positive, and strictly increasing"
        )
    if not np.all(np.isfinite(widths)) or not np.all(widths > 0.0):
        raise ResultCoordinateError("channel_widths_hz must be finite and positive")
    return frequencies, widths


def _history(value: Sequence[str]) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)):
        raise InvalidResultError("history must be a sequence of strings")
    return tuple(
        _nonblank(item, field_name=f"history[{index}]")
        for index, item in enumerate(value)
    )


def _runtime_snapshot(value: object) -> FrozenMapping:
    if not isinstance(value, Mapping):
        raise TypeError("resolved_config must be a mapping")
    mapping = cast(Mapping[str, object], value)
    return json_safe_mapping(
        {key: item for key, item in mapping.items() if key != "workflow"}
    )


def _optional_snapshot(
    value: object,
) -> FrozenMapping | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise TypeError("configuration_provenance must be a mapping or None")
    mapping = cast(Mapping[str, object], value)
    snapshot = {key: item for key, item in mapping.items() if key != "workflow"}
    input_snapshot = snapshot.get("input_snapshot")
    if isinstance(input_snapshot, Mapping):
        snapshot["input_snapshot"] = {
            key: item
            for key, item in cast(Mapping[str, object], input_snapshot).items()
            if key != "workflow"
        }
    for field_name in ("override_origins", "path_resolutions"):
        provenance_values = snapshot.get(field_name)
        if isinstance(provenance_values, Mapping):
            snapshot[field_name] = {
                key: item
                for key, item in cast(
                    Mapping[str, object],
                    provenance_values,
                ).items()
                if not key.startswith("workflow.")
            }
    return json_safe_mapping(snapshot)


def _json_tree(value: object) -> object:
    if isinstance(value, Mapping):
        mapping = cast(Mapping[object, object], value)
        return {str(key): _json_tree(item) for key, item in mapping.items()}
    if isinstance(value, tuple):
        sequence = cast(Sequence[object], value)
        return [_json_tree(item) for item in sequence]
    if isinstance(value, list):
        sequence = cast(Sequence[object], value)
        return [_json_tree(item) for item in sequence]
    if isinstance(value, np.generic):
        return cast(object, value.item())
    return value


def _tagged_update(digest: Any, tag: str, payload: bytes) -> None:
    tag_bytes = tag.encode("utf-8")
    digest.update(len(tag_bytes).to_bytes(8, "little"))
    digest.update(tag_bytes)
    digest.update(len(payload).to_bytes(8, "little"))
    digest.update(payload)


def _hash_json(digest: Any, tag: str, value: object) -> None:
    try:
        encoded = json.dumps(
            _json_tree(value),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError, UnicodeEncodeError) as exc:
        raise InvalidResultError(f"{tag} is not compact finite JSON") from exc
    _tagged_update(digest, tag, encoded)


def _hash_array(digest: Any, tag: str, value: np.ndarray) -> None:
    dtype = value.dtype.newbyteorder("<")
    canonical = canonical_long_double(
        np.array(value, dtype=dtype, order="C", copy=True, subok=False)
    )
    _hash_json(
        digest,
        f"{tag}.metadata",
        {"dtype": dtype.str, "shape": list(value.shape)},
    )
    _tagged_update(digest, f"{tag}.data", canonical.tobytes(order="C"))


#: The character set a recorded producer version may use.  It admits every
#: PEP 440 public and local version (``0.4.0``, ``1.0.0rc1``, ``1!2.0.post1``,
#: ``0.4.1.dev3+g1a2b3c``) and the ``unknown`` placeholder written when the
#: distribution metadata is absent, and nothing that could carry control
#: characters, whitespace, or path syntax out of an untrusted file.
_RADIOSIM_VERSION = re.compile(r"[0-9A-Za-z][0-9A-Za-z.+!_-]{0,127}\Z")


def installed_radiosim_version() -> str:
    """Return the version of the RadioSim distribution installed right now.

    This is what a *new* result records as its producer version.  It is never
    what a *loaded* result is verified against: a saved file verifies against
    the producer version it records, so it stays readable after an upgrade.
    """
    try:
        return version(__distribution__)
    except PackageNotFoundError:
        return "unknown"


def _validated_radiosim_version(value: object) -> str:
    """Return a producer version string, or refuse it as an invalid result."""
    if type(value) is not str or _RADIOSIM_VERSION.fullmatch(value) is None:
        raise InvalidResultError(
            "radiosim_version must be a version string of at most 128 characters "
            "from [0-9A-Za-z.+!_-]"
        )
    return value


def _receptor_result_snapshot(snapshot: object) -> dict[str, object]:
    """Return the exact result-bearing projection of a receptor snapshot.

    The projection is the same set of values the HDF5 ``receptors/`` group
    stores, so an in-memory result and a deserialized one produce
    byte-identical fingerprint input.  Configuration-only fields of
    :meth:`~radiosim.core.receptor.ResolvedReceptorSet.to_snapshot` -- the
    requested basis, the resolution rule, the override applications, and the
    per-antenna ``source`` and derived ``feed_array`` -- are excluded: they
    explain how the receptor set was chosen, not what it is.
    """
    if not isinstance(snapshot, Mapping):
        raise InvalidResultError("receptor snapshot must be a mapping")
    typed = cast(Mapping[str, object], snapshot)
    schema_version = typed.get("schema_version", _RECEPTOR_SCHEMA_VERSION)
    if schema_version != _RECEPTOR_SCHEMA_VERSION:
        raise InvalidResultError(
            f"receptor snapshot schema_version must be {_RECEPTOR_SCHEMA_VERSION!r}"
        )
    output_basis = typed.get("output_basis")
    if output_basis not in CORRELATION_LABELS:
        raise InvalidResultError(
            f"receptor snapshot output_basis must be one of {POLARIZATION_BASES!r}"
        )
    receptor_sha256 = typed.get("receptor_sha256")
    if type(receptor_sha256) is not str or _SHA256.fullmatch(receptor_sha256) is None:
        raise InvalidResultError(
            "receptor snapshot receptor_sha256 must be a lower-case SHA-256"
        )
    rows_value = typed.get("receptors")
    if isinstance(rows_value, (str, bytes)) or not isinstance(rows_value, Sequence):
        raise InvalidResultError("receptor snapshot receptors must be a sequence")
    rows: list[dict[str, object]] = []
    seen_numbers: set[int] = set()
    for index, row in enumerate(cast(Sequence[object], rows_value)):
        if not isinstance(row, Mapping):
            raise InvalidResultError(f"receptor snapshot receptors[{index}] is invalid")
        typed_row = cast(Mapping[str, object], row)
        missing = [key for key in _RECEPTOR_ROW_KEYS if key not in typed_row]
        if missing:
            raise InvalidResultError(
                f"receptor snapshot receptors[{index}] is missing {missing[0]}"
            )
        number = typed_row["antenna_number"]
        name = typed_row["antenna_name"]
        basis = typed_row["basis"]
        rotation = typed_row["feed_rotation_rad"]
        angles = typed_row["feed_angle_rad"]
        if type(number) is not int or number in seen_numbers:
            raise InvalidResultError(
                f"receptor snapshot receptors[{index}] antenna_number is invalid"
            )
        seen_numbers.add(number)
        if type(name) is not str or not name:
            raise InvalidResultError(
                f"receptor snapshot receptors[{index}] antenna_name is invalid"
            )
        if basis not in _RECEPTOR_BASES:
            raise InvalidResultError(
                f"receptor snapshot receptors[{index}] basis must be "
                f"one of {_RECEPTOR_BASES!r}"
            )
        # A receptor tabulated against frequency has no one orientation: its
        # rotation and angles are ``None``, and its table carries the values.
        tabulated = _is_tabulated_receptor(typed_row)
        if (
            rotation is not None
            if tabulated
            else type(rotation) is not float or not math.isfinite(rotation)
        ):
            raise InvalidResultError(
                f"receptor snapshot receptors[{index}] feed_rotation_rad is invalid"
            )
        if isinstance(angles, (str, bytes)) or not isinstance(angles, Sequence):
            raise InvalidResultError(
                f"receptor snapshot receptors[{index}] feed_angle_rad is invalid"
            )
        angle_values: list[float | None] = [
            value
            for value in cast(Sequence[float | None], angles)
            if (
                value is None
                if tabulated
                else type(value) is float and math.isfinite(value)
            )
        ]
        # A single feed has one angle; every pair has two.
        angle_count = 1 if "single_feed" in typed_row else 2
        if (
            len(angle_values) != angle_count
            or len(cast(Sequence[object], angles)) != angle_count
        ):
            raise InvalidResultError(
                f"receptor snapshot receptors[{index}] feed_angle_rad is invalid"
            )
        projected: dict[str, object] = {
            "antenna_number": number,
            "antenna_name": name,
            "basis": basis,
            "feed_rotation_rad": rotation,
            "feed_angle_rad": angle_values,
        }
        # The feed geometry beyond an ideal pair is part of what the receptor
        # set is, so it is projected when present (and only then, so every
        # ideal-pair result keeps its fingerprint input).
        for key in _RECEPTOR_GEOMETRY_KEYS:
            if key in typed_row:
                projected[key] = _receptor_geometry_payload(
                    typed_row[key], key=key, index=index
                )
        if "single_feed" in projected and "feed_pair" in projected:
            raise InvalidResultError(
                f"receptor snapshot receptors[{index}] has both a feed pair and "
                "a single feed"
            )
        rows.append(projected)
    if not rows:
        raise InvalidResultError("receptor snapshot must contain at least one antenna")
    return {
        "schema_version": _RECEPTOR_SCHEMA_VERSION,
        "output_basis": output_basis,
        "receptor_sha256": receptor_sha256,
        "receptors": rows,
    }


def _result_receptor_snapshot(
    result: SimulationResult | LoadedSimulationResult,
) -> dict[str, object]:
    receptors = result.receptors
    if isinstance(receptors, Mapping):
        return _receptor_result_snapshot(receptors)
    return _receptor_result_snapshot(receptors.to_snapshot())


def _mapping_or_empty(value: object) -> Mapping[str, object]:
    if isinstance(value, Mapping):
        return cast(Mapping[str, object], value)
    return {}


_INSTRUMENT_LOCATION_SCIENTIFIC_KEYS = (
    "longitude_deg",
    "latitude_deg",
    "height_m",
    "itrs_xyz_m",
    "source",
    "location_source",
)
_INSTRUMENT_ANTENNA_SCIENTIFIC_KEYS = (
    "number",
    "name",
    "position_enu_m",
    "diameter_m",
    "mount_type",
    "beam_id",
)
_INSTRUMENT_ANTENNA_SOURCE_KEYS = (
    "identity_source",
    "position_source",
    "diameter_source",
    "mount_source",
    "beam_id_source",
)


def _scientific_instrument_projection(
    snapshot: Mapping[str, object],
) -> dict[str, object]:
    """Project an instrument snapshot onto its transport-free scientific facts.

    The scientific fingerprint must depend only on the resolved science, never
    on where a source file happened to live on disk, so equal science hashes
    equally in every checkout.  This projection keeps exactly the facts that
    :func:`radiosim.core.instrument._canonical_instrument_fingerprint_payload`
    declares scientific -- the resolved values plus the field-source labels
    that explain them, bound by ``instrument_sha256`` -- and drops the
    transport facts that snapshot alongside them: the source path and locator,
    the raw source hash, dependency versions, the registry policy, pre-override
    source diameters, per-antenna source-record locators, and location
    transport diagnostics.  The full snapshot, transport facts included,
    remains stored on the result and inside ``provenance_sha256``.
    """
    source = _mapping_or_empty(snapshot.get("source"))
    location = _mapping_or_empty(snapshot.get("location"))
    antennas_value = snapshot.get("antennas")
    antennas: Sequence[object]
    if isinstance(antennas_value, (str, bytes)) or not isinstance(
        antennas_value, Sequence
    ):
        antennas = ()
    else:
        antennas = cast(Sequence[object], antennas_value)
    projected_antennas: list[dict[str, object]] = []
    for antenna_value in antennas:
        antenna = _mapping_or_empty(antenna_value)
        provenance = _mapping_or_empty(antenna.get("provenance"))
        projected: dict[str, object] = {
            key: antenna.get(key) for key in _INSTRUMENT_ANTENNA_SCIENTIFIC_KEYS
        }
        projected["provenance"] = {
            key: provenance.get(key) for key in _INSTRUMENT_ANTENNA_SOURCE_KEYS
        }
        projected_antennas.append(projected)
    return {
        "schema_version": snapshot.get("schema_version"),
        "instrument_sha256": snapshot.get("instrument_sha256"),
        "name": snapshot.get("name"),
        "source": {
            "telescope_name_source": source.get("telescope_name_source"),
        },
        "location": {
            key: location.get(key) for key in _INSTRUMENT_LOCATION_SCIENTIFIC_KEYS
        },
        "antennas": projected_antennas,
    }


# Beam snapshot keys excluded from the scientific hash.  The FITS source
# paths and the config locator that authored them are filesystem transport,
# not science.  The four beam fingerprints no longer hash any path (a FITS
# ``definition_fingerprint`` binds only the load settings; content binds at
# load time through the handler ``scientific_fingerprint``), but they remain
# excluded as redundant digests: every fact they bind survives the projection
# directly as sibling keys (analytic model parameters, FITS handler content
# hashes and validated metadata, and the antenna-to-definition mapping), so
# hashing them would only couple ``scientific_sha256`` to fingerprint-payload
# evolution.
_BEAM_TRANSPORT_KEYS = frozenset(
    {
        "path",
        "resolved_path",
        "path_provenance_key",
        "definition_fingerprint",
        "assignment_fingerprint",
        "state_fingerprint",
        "loaded_fingerprint",
    }
)


def _scientific_beam_projection(value: object) -> object:
    """Recursively drop filesystem-transport keys from a beam snapshot."""
    if isinstance(value, Mapping):
        mapping = cast(Mapping[str, object], value)
        return {
            key: _scientific_beam_projection(item)
            for key, item in mapping.items()
            if key not in _BEAM_TRANSPORT_KEYS
        }
    if isinstance(value, (str, bytes)):
        return value
    if isinstance(value, Sequence):
        sequence = cast(Sequence[object], value)
        return [_scientific_beam_projection(item) for item in sequence]
    return value


#: The exact keys a Jones snapshot carries.  Checked rather than assumed, for
#: the same reason the receptor snapshot is: a loaded file is untrusted input,
#: and a snapshot that silently gained or lost a key would change the
#: fingerprint without changing the science.
_JONES_SNAPSHOT_KEYS = (
    "schema_version",
    "enabled_terms",
    "chain_order",
    "term_snapshots",
    "mount_types",
    "jones_sha256",
)


def _jones_result_snapshot(jones_terms: object) -> Mapping[str, object]:
    """Return the JSON-safe Jones snapshot for a live resolved inventory.

    Returns an empty mapping when no optional term was configured, so equivalent
    current runs with an empty optional-term inventory add no Jones snapshot to
    the scientific fingerprint (I1).  Always-present factors are fingerprinted
    independently.
    """
    from radiosim.core.jones_terms import ResolvedJonesTerms

    if type(jones_terms) is not ResolvedJonesTerms:
        raise TypeError("jones_terms must be an exact ResolvedJonesTerms")
    return jones_terms.to_snapshot()


def _loaded_jones_snapshot(
    snapshot: Mapping[str, object] | None,
) -> Mapping[str, object]:
    """Validate a Jones snapshot read back from a file.

    ``None`` and an empty mapping both mean "no optional Jones or baseline term
    was enabled", which is how a file written without a ``jones/`` group is read.
    Anything else must carry exactly the six recorded keys and
    a well-formed digest.
    """
    if snapshot is None:
        return MappingProxyType({})
    # The checks run on an unnarrowed view so the checker keeps them for
    # data read from a file.
    subject = cast(object, snapshot)
    if not isinstance(subject, Mapping):
        raise InvalidResultError("jones snapshot must be a mapping")
    mapping = snapshot
    if not mapping:
        return MappingProxyType({})
    if set(mapping) != set(_JONES_SNAPSHOT_KEYS):
        raise InvalidResultError("jones snapshot has unexpected fields")
    digest = mapping["jones_sha256"]
    if type(digest) is not str or _SHA256.fullmatch(digest) is None:
        raise InvalidResultError("jones_sha256 must be a lower-case SHA-256")
    enabled = mapping["enabled_terms"]
    if isinstance(enabled, (str, bytes)) or not isinstance(enabled, Sequence):
        raise InvalidResultError("jones enabled_terms must be a sequence")
    if not enabled:
        raise InvalidResultError(
            "a jones snapshot with no enabled term must be absent, not empty"
        )
    return json_safe_mapping(mapping)


def _jones_summary_block(snapshot: Mapping[str, object]) -> dict[str, object]:
    """Return the bounded summary view of one Jones snapshot.

    Bounded on purpose: the per-term parameters can be arbitrarily large (a
    tabulated bandpass carries every node), and the summary is a metadata
    document.  The full record lives in the HDF5 ``jones/`` group.
    """
    if not snapshot:
        return {"enabled_terms": [], "chain_order": [], "jones_sha256": None}
    return {
        "enabled_terms": list(cast(Sequence[str], snapshot["enabled_terms"])),
        "chain_order": list(cast(Sequence[str], snapshot["chain_order"])),
        "jones_sha256": snapshot["jones_sha256"],
    }


#: Keys of a noise record, exactly.  ``noiseless_scientific_sha256`` is the
#: digest the same run has without noise: the named parent of a noisy result.
_NOISE_SNAPSHOT_KEYS: Final = frozenset(
    {
        "schema",
        "convention",
        "generator",
        "seed",
        "model",
        "receiver",
        "sky_temperature",
        "autocorrelations",
        "bandwidth_factor",
        "internal_autocorrelation_antennas",
        "noiseless_scientific_sha256",
    }
)


def _loaded_noise_snapshot(
    snapshot: Mapping[str, object] | None,
) -> Mapping[str, object]:
    """Validate a noise record read back from a file.

    ``None`` and an empty mapping both mean "no noise", which is how a file
    written without a ``noise/`` group is read.
    """
    if snapshot is None:
        return MappingProxyType({})
    # The checks run on an unnarrowed view so the checker keeps them for
    # data read from a file.
    subject = cast(object, snapshot)
    if not isinstance(subject, Mapping):
        raise InvalidResultError("noise snapshot must be a mapping")
    mapping = snapshot
    if not mapping:
        return MappingProxyType({})
    # A correlated model also records its ``covariance``; the independent one
    # never does.
    correlated = mapping.get("model") != "independent"
    if frozenset(mapping) - {"covariance"} != _NOISE_SNAPSHOT_KEYS or (
        ("covariance" in mapping) != correlated
    ):
        raise InvalidResultError("noise snapshot has unexpected fields")
    digest = mapping["noiseless_scientific_sha256"]
    if type(digest) is not str or _SHA256.fullmatch(digest) is None:
        raise InvalidResultError(
            "noiseless_scientific_sha256 must be a lower-case SHA-256"
        )
    return json_safe_mapping(mapping)


def noise_summary_block(
    snapshot: Mapping[str, object], sigma: np.ndarray | None
) -> dict[str, object]:
    """Return the bounded summary view of a noise record, or nothing.

    A result without noise adds no key, so its summary is unchanged.
    """
    if not snapshot or sigma is None:
        return {}
    # A product a single-feed antenna cannot form has a NaN sigma and is left
    # out of both bounds.
    present = sigma[~np.isnan(sigma)]
    nonzero = present[present > 0.0]
    return {
        "noise": {
            "generator": snapshot["generator"],
            "seed": snapshot["seed"],
            "model": snapshot["model"],
            "sky_temperature": snapshot["sky_temperature"],
            "autocorrelations": snapshot["autocorrelations"],
            "bandwidth_factor": snapshot["bandwidth_factor"],
            "noiseless_scientific_sha256": snapshot["noiseless_scientific_sha256"],
            "sigma_minimum_jy": float(nonzero.min()) if nonzero.size else 0.0,
            "sigma_maximum_jy": float(present.max()) if present.size else 0.0,
        }
    }


#: Solver-record keys that are provenance, not science: the installed
#: ``astropy-iers-data`` version is a library version, while the table bytes it
#: shipped (``iers_table_sha256``) are what change the numbers.
_SOLVER_PROVENANCE_ONLY_KEYS: Final[frozenset[str]] = frozenset(
    # ``direct_gate`` is the m-mode run's gate record: the document's
    # ``deficit_tolerance`` and the measured residuals that decided whether the
    # cube was published.  It says how the cube was checked, not what it is, so
    # equal cubes under two tolerances share one ``scientific_sha256`` (owner
    # decision of 2026-12-14); the provenance fingerprint binds the record.
    {"iers_package_version", "direct_gate"}
)


def _scientific_solver_projection(
    snapshot: Mapping[str, object],
) -> Mapping[str, object]:
    """Drop the provenance-only keys of a solver record before hashing science."""
    if not any(key in snapshot for key in _SOLVER_PROVENANCE_ONLY_KEYS):
        return snapshot
    return {
        key: value
        for key, value in snapshot.items()
        if key not in _SOLVER_PROVENANCE_ONLY_KEYS
    }


def _solver_provenance_projection(
    snapshot: Mapping[str, object],
) -> dict[str, object]:
    """Return the provenance-only keys of a solver record, possibly empty."""
    return {
        key: snapshot[key]
        for key in sorted(_SOLVER_PROVENANCE_ONLY_KEYS)
        if key in snapshot
    }


def _scientific_hash(
    *,
    visibilities: np.ndarray,
    flags: np.ndarray,
    weights: np.ndarray,
    time_grid: ObservationTimeGrid,
    frequencies: np.ndarray,
    widths: np.ndarray,
    correlations: tuple[str, ...],
    polarization_basis: PolarizationBasis,
    receptor_snapshot: Mapping[str, object],
    phase_snapshot: Mapping[str, object],
    instrument_snapshot: Mapping[str, object],
    selection_snapshot: Mapping[str, object],
    beam_snapshot: Mapping[str, object],
    solver_snapshot: Mapping[str, object],
    jones_snapshot: Mapping[str, object] = MappingProxyType({}),
    noise_snapshot: Mapping[str, object] = MappingProxyType({}),
    noise_sigma: np.ndarray | None = None,
) -> str:
    digest = hashlib.sha256()
    _hash_json(digest, "schema", "radiosim.result.v1")
    for tag, array in (
        ("visibilities", visibilities),
        ("flags", flags),
        ("weights", weights),
        ("time.utc_jd1", time_grid.utc_jd1),
        ("time.utc_jd2", time_grid.utc_jd2),
        ("time.integration_time_seconds", time_grid.integration_time_seconds),
        ("frequency_hz", frequencies),
        ("channel_width_hz", widths),
    ):
        _hash_array(digest, tag, array)
    _hash_json(digest, "correlations", correlations)
    _hash_json(digest, "polarization_basis", polarization_basis)
    _hash_json(digest, "receptor", receptor_snapshot)
    _hash_json(
        digest,
        "instrument",
        _scientific_instrument_projection(instrument_snapshot),
    )
    _hash_json(digest, "selection", selection_snapshot)
    _hash_json(digest, "beam", _scientific_beam_projection(beam_snapshot))
    _hash_json(digest, "phase_center", phase_snapshot)
    _hash_json(digest, "solver", _scientific_solver_projection(solver_snapshot))
    # The Jones record is hashed only when a term was actually configured.  An
    # empty snapshot contributes *nothing* -- not an empty object, not a null --
    # so the empty optional-term inventory adds no Jones component.  Other
    # scientific inputs, including the always-present receptor convention,
    # remain part of the digest.  Hashing an empty placeholder would add a
    # scientifically meaningless distinction between otherwise equivalent
    # current runs.
    if jones_snapshot:
        _hash_json(digest, "jones", jones_snapshot)
    # The noise record and the noise sigma follow the same rule: a run with no
    # ``noise:`` section adds nothing, so every noiseless digest is unchanged.
    # A noisy run hashes the noisy cube above, then the record (which names
    # the noiseless digest as its parent) and the sigma.
    if noise_snapshot:
        if noise_sigma is None:
            raise InvalidResultError("a noise record needs its noise sigma")
        _hash_json(digest, "noise", noise_snapshot)
        _hash_array(digest, "noise.sigma", noise_sigma)
    elif noise_sigma is not None:
        raise InvalidResultError("a noise sigma needs its noise record")
    return digest.hexdigest()


def _provenance_hash(
    *,
    scientific_sha256: str,
    backend_snapshot: Mapping[str, object],
    resolved_config: Mapping[str, object],
    configuration_provenance: Mapping[str, object] | None,
    history: tuple[str, ...],
    solver_snapshot: Mapping[str, object],
    radiosim_version: str,
    earth_orientation: Mapping[str, object],
) -> str:
    digest = hashlib.sha256()
    _hash_json(digest, "scientific_sha256", scientific_sha256)
    _hash_json(digest, "backend", backend_snapshot)
    _hash_json(digest, "resolved_config", resolved_config)
    _hash_json(digest, "configuration_provenance", configuration_provenance)
    # The *producer* version: the RadioSim that built the result.  A live result
    # passes the installed version it was built under; a loaded result passes
    # the version its file records, never the reader's installed version, so a
    # file stays verifiable after an upgrade while an edit to the recorded
    # version still breaks the digest.
    _hash_json(digest, "package_version", radiosim_version)
    _hash_json(digest, "history", history)
    # The solver record's provenance-only keys (the ``rime`` arm's
    # ``iers_package_version``, the m-mode arm's ``direct_gate``) are projected
    # out of ``scientific_sha256`` and bound here instead.
    solver_provenance = _solver_provenance_projection(solver_snapshot)
    if solver_provenance:
        _hash_json(digest, "solver_provenance", solver_provenance)
    # Which kinds of Earth-orientation row the solve read.  A function of the
    # table (``iers_table_sha256``) and of the sample instants, both already in
    # ``scientific_sha256``, so two results equal in science carry the same
    # record and hashing it there would add nothing; it is bound here.
    _hash_json(digest, "earth_orientation", earth_orientation)
    return digest.hexdigest()


#: How a result's correlations relate to Stokes I, in pyuvdata's words.  A
#: RadioSim result is always ``sum``: the coherency carries the factor 1/2, so
#: ``I = XX + YY`` (``= RR + LL``).  Only a Measurement Set or UVFITS export may
#: store ``avg``; the native HDF5 file and the ``UVData`` projection declare
#: ``sum`` too.  The declaration is in neither fingerprint.
RESULT_POL_CONVENTION: Final = "sum"


class _ResultMethods:
    schema_version: str
    visibilities: np.ndarray
    flags: np.ndarray
    weights: np.ndarray
    time_grid: ObservationTimeGrid
    frequencies_hz: np.ndarray
    channel_widths_hz: np.ndarray
    correlations: tuple[str, str, str, str]
    polarization_basis: PolarizationBasis
    receptors: ResolvedReceptorSet | FrozenMapping
    jones: FrozenMapping
    phase_center: PhaseCenter | TrackedPhaseCenter
    radiosim_version: str
    scientific_sha256: str
    provenance_sha256: str
    noise: FrozenMapping
    noise_sigma: np.ndarray | None
    noiseless_visibilities: np.ndarray | None
    earth_orientation: FrozenMapping
    run_id: str

    @override
    def __hash__(self) -> int:
        raise TypeError("canonical results are unhashable")

    @property
    def pol_convention(self) -> str:
        """Return ``"sum"``: the Stokes normalisation of :attr:`visibilities`.

        In pyuvdata's words, ``I = XX + YY`` (``= RR + LL``), because the
        coherency carries the factor 1/2.  The native HDF5 file
        (``pol_convention`` root attribute) and the ``UVData`` projection
        declare the same value; an ``avg`` Measurement Set or UVFITS export is
        scaled on write and does not change it.  It enters neither fingerprint.
        """
        return RESULT_POL_CONVENTION

    def scientifically_equal(
        self,
        other: SimulationResult | LoadedSimulationResult,
        *,
        rtol: float = 0.0,
        atol: float = 0.0,
    ) -> bool:
        if type(other) not in {SimulationResult, LoadedSimulationResult}:
            return False
        if not math.isfinite(rtol) or not math.isfinite(atol) or rtol < 0 or atol < 0:
            raise ValueError("rtol and atol must be finite and nonnegative")
        if (
            self.schema_version != other.schema_version
            or self.visibilities.dtype != other.visibilities.dtype
            or self.visibilities.shape != other.visibilities.shape
            or self.flags.shape != other.flags.shape
            or self.weights.dtype != other.weights.dtype
            or self.correlations != other.correlations
            or self.polarization_basis != other.polarization_basis
            or _json_tree(self.phase_center.to_snapshot())
            != _json_tree(other.phase_center.to_snapshot())
            or _json_tree(
                _identity_snapshots(
                    cast(SimulationResult | LoadedSimulationResult, self)
                )
            )
            != _json_tree(_identity_snapshots(other))
        ):
            return False
        exact_pairs = (
            (self.flags, other.flags),
            (self.time_grid.utc_jd1, other.time_grid.utc_jd1),
            (self.time_grid.utc_jd2, other.time_grid.utc_jd2),
            (
                self.time_grid.integration_time_seconds,
                other.time_grid.integration_time_seconds,
            ),
            (self.frequencies_hz, other.frequencies_hz),
            (self.channel_widths_hz, other.channel_widths_hz),
        )
        if any(not np.array_equal(left, right) for left, right in exact_pairs):
            return False
        if (self.noise_sigma is None) != (other.noise_sigma is None):
            return False
        # NaN marks a product a single-feed antenna cannot form; the flags
        # above are already equal, so NaN may only meet NaN there.
        if self.noise_sigma is not None and not np.allclose(
            self.noise_sigma,
            cast(np.ndarray, other.noise_sigma),
            rtol=rtol,
            atol=atol,
            equal_nan=True,
        ):
            return False
        return bool(
            np.allclose(
                self.visibilities,
                other.visibilities,
                rtol=rtol,
                atol=atol,
                equal_nan=True,
            )
            and np.allclose(
                self.weights,
                other.weights,
                rtol=rtol,
                atol=atol,
                equal_nan=False,
            )
        )

    def stokes_i(self) -> np.ndarray:
        """Return a newly owned parallel-hand sum for the published basis.

        The two indices are derived from :attr:`correlations` through
        :func:`~radiosim.core.polarization_basis.parallel_hand_indices`, so the
        sum is ``XX + YY`` in ``linear_xy`` and ``RR + LL`` in ``circular_rl``
        without either literal appearing here.
        """
        first, second = parallel_hand_indices(self.correlations)
        if self.visibilities.shape[-1] != len(self.correlations):
            raise InvalidResultError(
                "the correlation axis does not match the correlation labels"
            )
        return np.array(
            self.visibilities[..., first] + self.visibilities[..., second],
            copy=True,
            order="C",
            subok=False,
        )

    def to_summary_snapshot(self) -> dict[str, object]:
        """Return bounded JSON-safe metadata without embedding science arrays."""
        receptor_snapshot = _result_receptor_snapshot(
            cast("SimulationResult | LoadedSimulationResult", self)
        )
        receptor_rows = cast(
            list[Mapping[str, object]],
            receptor_snapshot["receptors"],
        )
        native_counts: dict[str, int] = dict.fromkeys(_RECEPTOR_BASES, 0)
        for row in receptor_rows:
            native_counts[cast(str, row["basis"])] += 1
        return {
            "schema_version": self.schema_version,
            "shape": list(self.visibilities.shape),
            "dtype": self.visibilities.dtype.name,
            "correlations": list(self.correlations),
            "polarization_basis": self.polarization_basis,
            "receptor": {
                "output_basis": receptor_snapshot["output_basis"],
                "receptor_sha256": receptor_snapshot["receptor_sha256"],
                "native_basis_counts": native_counts,
                "antenna_count": len(receptor_rows),
            },
            "time": {
                "start_time_iso": self.time_grid.start_time_iso,
                "duration_seconds": self.time_grid.duration_seconds,
                "cadence_seconds": self.time_grid.cadence_seconds,
                "sample_count": len(self.time_grid),
            },
            "frequency": {
                "channel_count": int(self.frequencies_hz.size),
                "minimum_hz": float(self.frequencies_hz[0]),
                "maximum_hz": float(self.frequencies_hz[-1]),
            },
            "array_summaries": {
                "visibilities": {
                    "shape": list(self.visibilities.shape),
                    "dtype": self.visibilities.dtype.name,
                },
                "flags": {
                    "shape": list(self.flags.shape),
                    "dtype": self.flags.dtype.name,
                },
                "weights": {
                    "shape": list(self.weights.shape),
                    "dtype": self.weights.dtype.name,
                },
            },
            "jones": _jones_summary_block(self.jones),
            **noise_summary_block(self.noise, self.noise_sigma),
            "earth_orientation": earth_orientation_summary_block(
                self.earth_orientation
            ),
            "radiosim_version": self.radiosim_version,
            "scientific_sha256": self.scientific_sha256,
            "provenance_sha256": self.provenance_sha256,
            # In neither fingerprint (see ``SimulationResult.run_id``).
            "run_id": self.run_id,
        }


@dataclass(frozen=True, slots=True, init=False, eq=False)
class SimulationResult(_ResultMethods):
    """A canonical result retaining exact live runtime identity objects."""

    schema_version: str
    visibilities: np.ndarray
    flags: np.ndarray
    weights: np.ndarray
    time_grid: ObservationTimeGrid
    frequencies_hz: np.ndarray
    channel_widths_hz: np.ndarray
    correlations: tuple[str, str, str, str]
    polarization_basis: PolarizationBasis
    instrument: ResolvedInstrument
    selection: ResolvedBaselineSelection
    beam_state: LoadedBeamState
    receptors: ResolvedReceptorSet
    jones: FrozenMapping
    phase_center: PhaseCenter | TrackedPhaseCenter
    backend: BackendResultProvenance
    solver: SolverProvenanceUnion
    resolved_config: FrozenMapping
    configuration_provenance: FrozenMapping | None
    performance: ResultPerformance
    history: tuple[str, ...]
    #: The installed RadioSim version this result was built under (the producer
    #: version), bound into ``provenance_sha256``.
    radiosim_version: str
    scientific_sha256: str
    provenance_sha256: str
    #: The noise record, empty when the run added no noise.
    noise: FrozenMapping
    #: The ``(T, B, F, 4)`` standard deviation of the complex noise in Jy, in
    #: the weight dtype, or ``None`` without noise.  Weights stay a sample count.
    noise_sigma: np.ndarray | None
    #: The noiseless cube, kept only when ``noise.store_noiseless`` is true.
    noiseless_visibilities: np.ndarray | None
    #: Which kinds of row of the pinned Earth-orientation table the run read,
    #: per quantity (``ut1_utc``, ``polar_motion``), observed on the table
    #: itself (:class:`radiosim.core.iers.EarthOrientationReads`): whether any
    #: read gave a Bulletin A prediction a nonzero weight.  Bound by
    #: ``provenance_sha256``, not by ``scientific_sha256``.
    earth_orientation: FrozenMapping
    #: The run id (:mod:`radiosim.jobs.ids`): which run made this result.  In
    #: *neither* fingerprint -- it differs on every run, and two runs of one
    #: document from one directory keep one ``provenance_sha256``.  An
    #: identifier, not evidence: editing it in a file is not detected.
    run_id: str

    def __init_subclass__(cls, **kwargs: object) -> None:
        _reject_subclass("SimulationResult")

    def __init__(self) -> None:
        raise TypeError("SimulationResult must be built by build_simulation_result")


@dataclass(frozen=True, slots=True, init=False, eq=False)
class LoadedSimulationResult(_ResultMethods):
    """A canonical deserialized result containing frozen identity snapshots."""

    schema_version: str
    visibilities: np.ndarray
    flags: np.ndarray
    weights: np.ndarray
    time_grid: ObservationTimeGrid
    frequencies_hz: np.ndarray
    channel_widths_hz: np.ndarray
    correlations: tuple[str, str, str, str]
    polarization_basis: PolarizationBasis
    phase_center: PhaseCenter | TrackedPhaseCenter
    instrument_snapshot: FrozenMapping
    selection_snapshot: FrozenMapping
    beam_snapshot: FrozenMapping
    receptors: FrozenMapping
    jones: FrozenMapping
    backend_snapshot: FrozenMapping
    solver_snapshot: FrozenMapping
    resolved_config_snapshot: FrozenMapping
    configuration_provenance_snapshot: FrozenMapping | None
    performance: ResultPerformance
    history: tuple[str, ...]
    #: The RadioSim version that *wrote* the file (the producer version), as
    #: recorded in it and verified through ``provenance_sha256``.  It is not
    #: the version installed when the file was read.
    radiosim_version: str
    scientific_sha256: str
    provenance_sha256: str
    noise: FrozenMapping
    noise_sigma: np.ndarray | None
    noiseless_visibilities: np.ndarray | None
    earth_orientation: FrozenMapping
    run_id: str

    def __init_subclass__(cls, **kwargs: object) -> None:
        _reject_subclass("LoadedSimulationResult")

    def __init__(self) -> None:
        raise TypeError(
            "LoadedSimulationResult must be built by build_loaded_simulation_result"
        )

    @property
    def solver(self) -> SolverProvenanceUnion:
        """Return the stored solver record as the arm of the union it names.

        Reader round trips must reconstruct and authenticate the m-mode solver
        snapshot; a reader that silently labels it ``rime`` is wrong.  The stored
        mapping stays exactly where it was -- ``solver_snapshot`` is unchanged --
        and this reconstructs the typed arm from it, so a caller holding a
        deserialized result reads the same attribute surface it would have read
        on the in-memory one.  The arm is chosen by the stored ``solver`` key
        alone, and an unknown key is refused rather than defaulted.
        """
        stored = dict(self.solver_snapshot)
        key = stored.get("solver")
        if key == "mmode":
            return MModeSolverResultProvenance(
                snapshot=LoadedMModeSolverSnapshot(stored=stored)
            )
        if key == "rime":
            try:
                return SolverResultProvenance(**stored)
            except (TypeError, ValueError) as exc:
                raise InvalidResultError(
                    "the stored rime solver snapshot is invalid"
                ) from exc
        raise InvalidResultError(f"unknown stored solver arm {key!r}")


def _identity_snapshots(
    result: SimulationResult | LoadedSimulationResult,
) -> tuple[object, ...]:
    """Return the scientific identity snapshots used by ``scientifically_equal``.

    The instrument and beam snapshots pass through the same transport-free
    scientific projections as ``scientific_sha256``, so equal science compares
    equal regardless of which checkout resolved the source files.  The backend
    is left out, as it is of ``scientific_sha256``: bit-identical cubes from two
    backends are scientifically equal.
    """
    receptor_snapshot = _result_receptor_snapshot(result)
    if isinstance(result, SimulationResult):
        instrument_snapshot: Mapping[str, object] = result.instrument.to_snapshot()
        selection_snapshot: Mapping[str, object] = result.selection.to_snapshot()
        beam_snapshot: Mapping[str, object] = result.beam_state.to_snapshot()
        solver_snapshot: Mapping[str, object] = result.solver.to_snapshot()
    else:
        instrument_snapshot = result.instrument_snapshot
        selection_snapshot = result.selection_snapshot
        beam_snapshot = result.beam_snapshot
        solver_snapshot = result.solver_snapshot
    return (
        _scientific_instrument_projection(instrument_snapshot),
        selection_snapshot,
        _scientific_beam_projection(beam_snapshot),
        receptor_snapshot,
        _scientific_solver_projection(solver_snapshot),
        dict(result.jones),
        dict(result.noise),
    )


def _require_exact(value: object, expected: type[Any], field_name: str) -> None:
    if type(value) is not expected:
        raise TypeError(f"{field_name} must be an exact {expected.__name__}")


def _require_phase_center_matches_solver(
    phase_center: object, solver_snapshot: Mapping[str, object]
) -> None:
    """Require an exact phase-centre identity that the solver record names.

    A ``rime`` record's ``convention`` names the phase-centre kind, so a
    tracked cube can never be published under the zenith-drift literal or the
    other way round.  The m-mode arm runs only under zenith drift.
    """
    from radiosim.core.phase_center import PhaseCenter, TrackedPhaseCenter

    if type(phase_center) not in (PhaseCenter, TrackedPhaseCenter):
        raise TypeError(
            "phase_center must be an exact PhaseCenter or TrackedPhaseCenter"
        )
    kind = cast(PhaseCenter | TrackedPhaseCenter, phase_center).kind
    if solver_snapshot.get("solver") == "rime":
        if solver_snapshot.get("convention") != RIME_CONVENTIONS[kind]:
            raise InvalidPhaseCenterError(
                f"a {kind} phase centre requires the solver convention "
                f"{RIME_CONVENTIONS[kind]!r}"
            )
    elif kind != "zenith_drift":
        raise InvalidPhaseCenterError(
            "the m-mode solver runs only under the zenith-drift phase centre"
        )


def _require_backend(value: object) -> ArrayBackend:
    from radiosim.backends.base import ArrayBackend

    if not isinstance(value, ArrayBackend):
        raise TypeError("backend must be an ArrayBackend")
    return value


def _required_snapshot(value: object, *, field_name: str) -> FrozenMapping:
    if not isinstance(value, Mapping):
        raise TypeError(f"{field_name} must be a mapping")
    return json_safe_mapping(cast(Mapping[str, object], value))


def _snapshot_mapping(
    snapshot: Mapping[str, object],
    key: str,
    *,
    field_name: str,
) -> Mapping[str, object]:
    value = snapshot.get(key)
    if not isinstance(value, Mapping):
        raise InvalidResultError(f"{field_name}.{key} must be a mapping")
    return cast(Mapping[str, object], value)


def _snapshot_sequence(
    snapshot: Mapping[str, object],
    key: str,
    *,
    field_name: str,
) -> Sequence[object]:
    value = snapshot.get(key)
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise InvalidResultError(f"{field_name}.{key} must be a sequence")
    return cast(Sequence[object], value)


def _validate_loaded_identity_snapshots(
    *,
    instrument: FrozenMapping,
    selection: FrozenMapping,
    beam: FrozenMapping,
    receptor: Mapping[str, object],
    backend: FrozenMapping,
    solver: FrozenMapping,
    visibility_dtype: np.dtype[Any],
    baseline_count: int,
) -> None:
    if instrument.get("schema_version") != "radiosim.instrument.v1":
        raise InvalidResultError("instrument_snapshot has an invalid schema")
    instrument_sha256 = instrument.get("instrument_sha256")
    if (
        type(instrument_sha256) is not str
        or _SHA256.fullmatch(instrument_sha256) is None
    ):
        raise InvalidResultError("instrument_snapshot has an invalid fingerprint")
    antennas = _snapshot_sequence(
        instrument,
        "antennas",
        field_name="instrument_snapshot",
    )
    if not antennas:
        raise InvalidResultError("instrument_snapshot.antennas must be nonempty")
    antenna_numbers: set[int] = set()
    antenna_identity: list[tuple[object, object]] = []
    for index, antenna in enumerate(antennas):
        if not isinstance(antenna, Mapping):
            raise InvalidResultError(
                f"instrument_snapshot.antennas[{index}] must be a mapping"
            )
        typed_antenna = cast(Mapping[str, object], antenna)
        number = typed_antenna.get("number")
        if type(number) is not int:
            raise InvalidResultError(
                "instrument_snapshot antenna numbers must be unique integers"
            )
        if number in antenna_numbers:
            raise InvalidResultError(
                "instrument_snapshot antenna numbers must be unique integers"
            )
        antenna_numbers.add(number)
        antenna_identity.append((number, typed_antenna.get("name")))

    receptor_rows = cast(Sequence[Mapping[str, object]], receptor["receptors"])
    if [
        (row["antenna_number"], row["antenna_name"]) for row in receptor_rows
    ] != antenna_identity:
        raise InvalidResultError(
            "the receptor snapshot does not cover instrument_snapshot in "
            "canonical antenna order"
        )

    if selection.get("schema_version") != "radiosim.baseline-selection.v1":
        raise InvalidResultError("selection_snapshot has an invalid schema")
    selected_ids = _snapshot_sequence(
        selection,
        "selected_ids",
        field_name="selection_snapshot",
    )
    if len(selected_ids) != baseline_count:
        raise ResultShapeError(
            "selection_snapshot baseline count does not match visibilities"
        )
    seen_pairs: set[tuple[int, int]] = set()
    for index, pair_value in enumerate(selected_ids):
        if isinstance(pair_value, (str, bytes)) or not isinstance(pair_value, Sequence):
            raise InvalidResultError(
                f"selection_snapshot.selected_ids[{index}] must contain two integers"
            )
        pair_items = cast(Sequence[object], pair_value)
        if len(pair_items) != 2:
            raise InvalidResultError(
                f"selection_snapshot.selected_ids[{index}] must contain two integers"
            )
        ant1, ant2 = pair_items[0], pair_items[1]
        if type(ant1) is not int or type(ant2) is not int:
            raise InvalidResultError(
                f"selection_snapshot.selected_ids[{index}] must contain two integers"
            )
        pair = (ant1, ant2)
        if ant1 not in antenna_numbers or ant2 not in antenna_numbers:
            raise InvalidResultError(
                "selection_snapshot contains an antenna outside instrument_snapshot"
            )
        if pair in seen_pairs:
            raise InvalidResultError(
                "selection_snapshot contains duplicate selected baselines"
            )
        seen_pairs.add(pair)

    resolved_beam = _snapshot_mapping(
        beam,
        "resolved",
        field_name="beam_snapshot",
    )
    if resolved_beam.get("instrument_fingerprint") != instrument_sha256:
        raise InvalidResultError("beam_snapshot does not belong to instrument_snapshot")

    backend_fields = {
        "requested_backend",
        "actual_backend",
        "requested_precision",
        "actual_precision",
        "result_dtype",
        # Execution facts, not scientific ones.
        "device_kind",
        "compilation_used",
    }
    if set(backend) != backend_fields:
        raise InvalidResultError("backend_snapshot has unexpected fields")
    try:
        backend_identity = BackendResultProvenance(**dict(backend))
    except (TypeError, ValueError, InvalidResultError) as exc:
        raise InvalidResultError("backend_snapshot is invalid") from exc
    if np.dtype(backend_identity.result_dtype) != visibility_dtype:
        raise InvalidResultError(
            "backend_snapshot result dtype does not match visibilities"
        )

    if solver.get("solver") == "mmode":
        # The m-mode arm of the tagged union.  Unknown or missing keys
        # reject, and written and read solver records use the same rule, so a
        # reader can never silently relabel an m-mode record as ``rime``.
        if tuple(solver) != MMODE_SOLVER_SNAPSHOT_KEYS:
            raise InvalidResultError("solver_snapshot has unexpected fields")
        for key in (
            "tangent_polarization_frame",
            "stokes_v_basis_bridge",
            "frame_certificate_sha256",
            "iers_table_sha256",
        ):
            if solver.get(key) in (None, ""):
                raise InvalidResultError("solver_snapshot is invalid")
        return

    solver_fields = {field.name for field in fields(SolverResultProvenance)}
    if set(solver) != solver_fields:
        raise InvalidResultError("solver_snapshot has unexpected fields")
    try:
        _ = SolverResultProvenance(**dict(solver))
    except (TypeError, ValueError, InvalidResultError) as exc:
        raise InvalidResultError("solver_snapshot is invalid") from exc


def _assign(target: object, **values: object) -> None:
    for key, value in values.items():
        object.__setattr__(target, key, value)


def _validate_common_shapes(
    *,
    visibilities: np.ndarray,
    flags: np.ndarray,
    weights: np.ndarray,
    time_grid: ObservationTimeGrid,
    frequencies: np.ndarray,
    baseline_count: int | None,
) -> None:
    if visibilities.ndim != 4 or any(size <= 0 for size in visibilities.shape):
        raise ResultShapeError("visibilities must have nonempty shape (T,B,F,4)")
    if visibilities.shape[-1] != 4:
        raise ResultShapeError("the correlation axis must contain exactly four values")
    if flags.shape != visibilities.shape or weights.shape != visibilities.shape:
        raise ResultShapeError("flags and weights must match visibility shape")
    if visibilities.shape[0] != len(time_grid):
        raise ResultShapeError("visibility time axis does not match time_grid")
    if visibilities.shape[2] != frequencies.size:
        raise ResultShapeError("visibility frequency axis does not match coordinates")
    if baseline_count is not None and visibilities.shape[1] != baseline_count:
        raise ResultShapeError("visibility baseline axis does not match selection")
    # A flagged product of a single-feed antenna has no value (NaN); every
    # unflagged value must be finite, and every weight.
    if not np.all(np.isfinite(visibilities[~flags])) or not np.all(
        np.isfinite(weights)
    ):
        raise InvalidResultError("result arrays must contain only finite values")


def _earth_orientation_record(record: object) -> FrozenMapping:
    """Validate and freeze an Earth-orientation use record."""
    from radiosim.core.iers import validate_earth_orientation_use

    if not isinstance(record, Mapping):
        raise InvalidResultError("earth_orientation must be a mapping")
    plain = _json_shaped(dict(cast(Mapping[str, object], record)))
    try:
        validate_earth_orientation_use(plain)
    except ValueError as exc:
        raise InvalidResultError(f"earth_orientation is invalid: {exc}") from exc
    return json_safe_mapping(cast(Mapping[str, Any], plain))


def earth_orientation_summary_block(
    record: Mapping[str, object],
) -> dict[str, object]:
    """Return the summary of an Earth-orientation use record.

    Each quantity says whether any read used a predicted value, the date of
    the last row read, and the date of the table's last measured row.
    """
    block: dict[str, object] = {}
    for quantity in ("ut1_utc", "polar_motion"):
        entry = cast(Mapping[str, object], record[quantity])
        block[quantity] = {
            "predicted": entry["predicted"],
            "last_row_mjd": entry["last_row_mjd"],
            "last_unpredicted_row_mjd": entry["last_unpredicted_row_mjd"],
        }
    return block


def _run_id(value: object) -> str:
    """A validated run id; it enters neither fingerprint."""
    from radiosim.jobs.ids import InvalidRunIdError, validate_run_id

    try:
        return validate_run_id(value)
    except InvalidRunIdError as exc:
        raise InvalidResultError(str(exc)) from exc


def build_simulation_result(
    *,
    receptor_visibilities: object,
    backend: ArrayBackend,
    time_grid: ObservationTimeGrid,
    frequencies_hz: Sequence[float],
    channel_widths_hz: Sequence[float],
    instrument: ResolvedInstrument,
    selection: ResolvedBaselineSelection,
    beam_state: LoadedBeamState,
    receptors: ResolvedReceptorSet,
    jones_terms: ResolvedJonesTerms = EMPTY_JONES_TERMS,
    phase_center: PhaseCenter | TrackedPhaseCenter,
    backend_provenance: BackendResultProvenance,
    solver_provenance: SolverProvenanceUnion,
    resolved_config: Mapping[str, object],
    configuration_provenance: Mapping[str, object] | None,
    performance: ResultPerformance,
    history: Sequence[str] = (),
    noise: Any = None,
    earth_orientation: Mapping[str, object],
    run_id: str,
) -> SimulationResult:
    """Validate, transfer once, flatten, harden, and fingerprint a result.

    ``noise`` is ``None`` or an object with ``realise(host_cube)`` returning a
    :class:`~radiosim.core.noise.NoiseRealisation`.  It runs on the single
    host copy of the noiseless cube.  The noise is added in complex128 and the
    sum is cast to the result dtype once.  The noiseless digest is computed
    first and recorded in the noise record as its parent.

    ``earth_orientation`` is the record of the run's observed reads of the
    pinned table (:meth:`radiosim.core.iers.EarthOrientationReads.record`).

    ``run_id`` names the run (:func:`radiosim.jobs.ids.new_run_id`); it is
    stored on the result and hashed into neither fingerprint.
    """
    from radiosim.core.beam.models import LoadedBeamState
    from radiosim.core.instrument import ResolvedBaselineSelection, ResolvedInstrument
    from radiosim.core.receptor import ResolvedReceptorSet
    from radiosim.core.time_grid import ObservationTimeGrid

    construction_started = time.perf_counter()
    checked_backend = _require_backend(backend)
    for value, expected, field_name in (
        (time_grid, ObservationTimeGrid, "time_grid"),
        (instrument, ResolvedInstrument, "instrument"),
        (selection, ResolvedBaselineSelection, "selection"),
        (beam_state, LoadedBeamState, "beam_state"),
        (receptors, ResolvedReceptorSet, "receptors"),
        (backend_provenance, BackendResultProvenance, "backend_provenance"),
        (performance, ResultPerformance, "performance"),
    ):
        _require_exact(value, expected, field_name)
    # The tagged union: either arm is accepted, and neither is a
    # subclass of the other, so the check stays an exact-type check.
    if type(solver_provenance) not in (
        SolverResultProvenance,
        MModeSolverResultProvenance,
    ):
        raise TypeError(
            "solver_provenance must be an exact SolverResultProvenance or "
            "MModeSolverResultProvenance"
        )
    _require_phase_center_matches_solver(phase_center, solver_provenance.to_snapshot())
    if (
        selection.provenance.instrument_sha256
        != instrument.provenance.instrument_sha256
    ):
        raise InvalidResultError("selection does not belong to instrument")
    antenna_ids = {antenna.id for antenna in instrument.antennas}
    if any(
        baseline.ant1 not in antenna_ids or baseline.ant2 not in antenna_ids
        for baseline in selection.baselines
    ):
        raise InvalidResultError("selection contains a baseline outside instrument")
    if set(receptors.receptor_by_antenna) != antenna_ids:
        raise InvalidResultError("receptors do not belong to instrument")
    polarization_basis = receptors.output_basis
    if polarization_basis not in CORRELATION_LABELS:
        raise InvalidResultError(
            f"polarization_basis must be one of {POLARIZATION_BASES!r}"
        )
    receptor_snapshot = _receptor_result_snapshot(receptors.to_snapshot())
    jones_snapshot = _jones_result_snapshot(jones_terms)

    frequencies, widths = _coordinates(frequencies_hz, channel_widths_hz)
    transfer_started = time.perf_counter()
    try:
        host = checked_backend.to_numpy(receptor_visibilities)
    except Exception as exc:
        raise InvalidResultError("backend host transfer failed") from exc
    host_transfer_seconds = time.perf_counter() - transfer_started
    if type(host) is not np.ndarray:
        host = np.asarray(host)
    expected_shape = (
        len(time_grid),
        len(selection.baselines),
        frequencies.size,
        2,
        2,
    )
    if host.shape != expected_shape:
        raise ResultShapeError(
            f"receptor_visibilities must have shape {expected_shape}, got {host.shape}"
        )
    dtype = np.dtype(backend_provenance.result_dtype)
    if dtype.kind != "c":
        raise InvalidResultError("result dtype must be complex")
    try:
        cast_host = np.array(host, dtype=dtype, order="C", copy=True, subok=False)
    except (TypeError, ValueError, OverflowError) as exc:
        raise InvalidResultError(
            "receptor visibilities cannot use result dtype"
        ) from exc
    if not np.all(np.isfinite(cast_host)):
        raise InvalidResultError("receptor visibilities must be finite")
    realisation: NoiseRealisation | None = None
    if noise is not None:
        realisation = noise.realise(host)
    flattened = cast_host.reshape(expected_shape[:3] + (4,))
    weight_dtype = np.float32 if dtype.itemsize == 8 else np.float64
    absent = _absent_product_mask(receptors, selection.baselines, flattened.shape)
    if absent is None:
        visibilities = _immutable_array(flattened, dtype=dtype)
        flags = _immutable_array(np.zeros(visibilities.shape, dtype=np.bool_))
        weights = _immutable_array(
            np.ones(visibilities.shape, dtype=weight_dtype),
            dtype=weight_dtype,
        )
    else:
        # Products a single-feed antenna cannot form: no value, flagged, and
        # zero samples.
        masked = np.array(flattened, dtype=dtype, copy=True, order="C")
        masked[absent] = complex(math.nan, math.nan)
        visibilities = _immutable_array(masked, dtype=dtype)
        flags = _immutable_array(np.array(absent, dtype=np.bool_, copy=True))
        weights = _immutable_array(
            np.where(absent, 0.0, 1.0).astype(weight_dtype),
            dtype=weight_dtype,
        )
    _validate_common_shapes(
        visibilities=visibilities,
        flags=flags,
        weights=weights,
        time_grid=time_grid,
        frequencies=frequencies,
        baseline_count=len(selection.baselines),
    )
    frozen_config = _runtime_snapshot(resolved_config)
    frozen_provenance = _optional_snapshot(configuration_provenance)
    frozen_history = _history(history)
    instrument_snapshot = instrument.to_snapshot()
    selection_snapshot = selection.to_snapshot()
    beam_snapshot = beam_state.to_snapshot()
    backend_snapshot = backend_provenance.to_snapshot()
    solver_snapshot = solver_provenance.to_snapshot()
    scientific = _scientific_hash(
        visibilities=visibilities,
        flags=flags,
        weights=weights,
        time_grid=time_grid,
        frequencies=frequencies,
        widths=widths,
        correlations=CORRELATION_LABELS[polarization_basis],
        polarization_basis=polarization_basis,
        receptor_snapshot=receptor_snapshot,
        phase_snapshot=phase_center.to_snapshot(),
        instrument_snapshot=instrument_snapshot,
        selection_snapshot=selection_snapshot,
        beam_snapshot=beam_snapshot,
        solver_snapshot=solver_snapshot,
        jones_snapshot=jones_snapshot,
    )
    noise_snapshot: Mapping[str, object] = MappingProxyType({})
    noise_sigma: np.ndarray | None = None
    noiseless_visibilities: np.ndarray | None = None
    if realisation is not None:
        noiseless_digest = scientific
        noise_array = np.asarray(realisation.noise)
        if noise_array.shape != visibilities.shape:
            raise ResultShapeError("the noise realisation does not match the cube")
        noisy = np.array(
            np.asarray(host, dtype=np.complex128).reshape(visibilities.shape)
            + noise_array,
            dtype=dtype,
            order="C",
            copy=True,
            subok=False,
        )
        sigma_values = np.asarray(realisation.sigma, dtype=weight_dtype)
        if absent is not None:
            # No receptor, no noise: the absent product keeps no value.
            noisy[absent] = complex(math.nan, math.nan)
            sigma_values = np.array(sigma_values, copy=True)
            sigma_values[absent] = math.nan
        if not np.all(np.isfinite(noisy[np.logical_not(flags)])):
            raise InvalidResultError("noisy visibilities must be finite")
        if realisation.store_noiseless:
            noiseless_visibilities = visibilities
        visibilities = _immutable_array(noisy, dtype=dtype)
        noise_sigma = _immutable_array(sigma_values, dtype=weight_dtype)
        noise_snapshot = _loaded_noise_snapshot(
            {
                **dict(realisation.record),
                "noiseless_scientific_sha256": noiseless_digest,
            }
        )
        scientific = _scientific_hash(
            visibilities=visibilities,
            flags=flags,
            weights=weights,
            time_grid=time_grid,
            frequencies=frequencies,
            widths=widths,
            correlations=CORRELATION_LABELS[polarization_basis],
            polarization_basis=polarization_basis,
            receptor_snapshot=receptor_snapshot,
            phase_snapshot=phase_center.to_snapshot(),
            instrument_snapshot=instrument_snapshot,
            selection_snapshot=selection_snapshot,
            beam_snapshot=beam_snapshot,
            solver_snapshot=solver_snapshot,
            jones_snapshot=jones_snapshot,
            noise_snapshot=noise_snapshot,
            noise_sigma=noise_sigma,
        )
    producer_version = _validated_radiosim_version(installed_radiosim_version())
    frozen_earth_orientation = _earth_orientation_record(earth_orientation)
    provenance_hash = _provenance_hash(
        scientific_sha256=scientific,
        backend_snapshot=backend_snapshot,
        resolved_config=frozen_config,
        configuration_provenance=frozen_provenance,
        history=frozen_history,
        solver_snapshot=solver_snapshot,
        radiosim_version=producer_version,
        earth_orientation=frozen_earth_orientation,
    )
    construction_elapsed = time.perf_counter() - construction_started
    result_construction_seconds = max(
        0.0,
        construction_elapsed - host_transfer_seconds,
    )
    measured_performance = ResultPerformance(
        setup_seconds=performance.setup_seconds,
        solver_seconds=performance.solver_seconds,
        solver_point_seconds=performance.solver_point_seconds,
        solver_healpix_seconds=performance.solver_healpix_seconds,
        result_construction_seconds=result_construction_seconds,
        host_transfer_seconds=host_transfer_seconds,
        total_seconds=performance.total_seconds + construction_elapsed,
    )
    result = object.__new__(SimulationResult)
    _assign(
        result,
        schema_version="radiosim.result.v1",
        visibilities=visibilities,
        flags=flags,
        weights=weights,
        time_grid=time_grid,
        frequencies_hz=frequencies,
        channel_widths_hz=widths,
        correlations=CORRELATION_LABELS[polarization_basis],
        polarization_basis=polarization_basis,
        instrument=instrument,
        selection=selection,
        beam_state=beam_state,
        receptors=receptors,
        jones=json_safe_mapping(jones_snapshot),
        phase_center=phase_center,
        backend=backend_provenance,
        solver=solver_provenance,
        resolved_config=frozen_config,
        configuration_provenance=frozen_provenance,
        performance=measured_performance,
        history=frozen_history,
        radiosim_version=producer_version,
        scientific_sha256=scientific,
        provenance_sha256=provenance_hash,
        noise=json_safe_mapping(noise_snapshot),
        noise_sigma=noise_sigma,
        noiseless_visibilities=noiseless_visibilities,
        earth_orientation=frozen_earth_orientation,
        run_id=_run_id(run_id),
    )
    return result


def _performance_from_snapshot(snapshot: object) -> ResultPerformance:
    if not isinstance(snapshot, Mapping):
        raise TypeError("performance_snapshot must be a mapping")
    typed_snapshot = cast(Mapping[str, object], snapshot)
    expected = {field.name for field in fields(ResultPerformance)}
    if set(typed_snapshot) != expected:
        raise InvalidResultError("performance_snapshot has unexpected fields")
    return ResultPerformance(**cast(dict[str, Any], dict(typed_snapshot)))


def build_loaded_simulation_result(
    *,
    visibilities: object,
    flags: object,
    weights: object,
    time_grid: ObservationTimeGrid,
    frequencies_hz: object,
    channel_widths_hz: object,
    correlations: Sequence[str],
    phase_center: PhaseCenter | TrackedPhaseCenter,
    instrument_snapshot: Mapping[str, object],
    selection_snapshot: Mapping[str, object],
    beam_snapshot: Mapping[str, object],
    receptors_snapshot: Mapping[str, object],
    backend_snapshot: Mapping[str, object],
    solver_snapshot: Mapping[str, object],
    resolved_config_snapshot: Mapping[str, object],
    configuration_provenance_snapshot: Mapping[str, object] | None,
    performance_snapshot: Mapping[str, object],
    history: Sequence[str],
    jones_snapshot: Mapping[str, object] | None = None,
    noise_snapshot: Mapping[str, object] | None = None,
    noise_sigma: object = None,
    noiseless_visibilities: object = None,
    earth_orientation: Mapping[str, object],
    run_id: str,
    radiosim_version: str,
    expected_scientific_sha256: str,
    expected_provenance_sha256: str,
) -> LoadedSimulationResult:
    """Build and independently verify an immutable deserialized result.

    ``radiosim_version`` is the producer version the stored record names.  The
    provenance digest is recomputed from it, not from the RadioSim installed
    now, so a file written by one release verifies under another while any
    edit to the recorded version (or to any other recorded field) still fails
    verification.
    """
    from radiosim.core.time_grid import ObservationTimeGrid

    _require_exact(time_grid, ObservationTimeGrid, "time_grid")
    _require_phase_center_matches_solver(phase_center, solver_snapshot)
    # The checks run on an unnarrowed view so the checker keeps them for
    # data read from a file.
    subject = cast(object, correlations)
    if isinstance(subject, (str, bytes)) or not isinstance(subject, Sequence):
        raise InvalidResultError("correlations must be a sequence of labels")
    correlation_labels = tuple(
        label for label in cast(Sequence[object], correlations) if type(label) is str
    )
    try:
        polarization_basis = basis_for_correlations(correlation_labels)
    except (TypeError, ValueError) as exc:
        raise InvalidResultError(
            f"correlations must be exactly {_accepted_correlations_text()}"
        ) from exc
    loaded_jones = _loaded_jones_snapshot(jones_snapshot)
    loaded_noise = _loaded_noise_snapshot(noise_snapshot)
    receptor_snapshot = _receptor_result_snapshot(receptors_snapshot)
    if receptor_snapshot["output_basis"] != polarization_basis:
        raise InvalidResultError(
            "the receptor output basis does not match the correlation labels"
        )
    frequency_array, width_array = _coordinates(frequencies_hz, channel_widths_hz)
    visibility_array = _immutable_array(visibilities)
    if visibility_array.dtype.kind != "c" or visibility_array.dtype.itemsize not in {
        8,
        16,
        32,
    }:
        raise InvalidResultError("visibilities must use a supported complex dtype")
    try:
        flag_input = np.asarray(flags)
    except (TypeError, ValueError, OverflowError) as exc:
        raise InvalidResultError("flags could not be normalized") from exc
    if flag_input.dtype != np.dtype("bool"):
        raise InvalidResultError("flags must use bool dtype")
    flag_array = _immutable_array(flag_input, dtype=np.bool_)
    if flag_array.shape != visibility_array.shape:
        raise ResultShapeError("flags and weights must match visibility shape")
    expected_weight_dtype = (
        np.dtype("float32")
        if visibility_array.dtype.itemsize == 8
        else np.dtype("float64")
    )
    weight_input = np.asarray(weights)
    if weight_input.dtype != expected_weight_dtype:
        raise InvalidResultError("weights dtype does not match visibility dtype")
    weight_array = _immutable_array(weight_input, dtype=expected_weight_dtype)
    sigma_array: np.ndarray | None = None
    noiseless_array: np.ndarray | None = None
    if loaded_noise:
        if noise_sigma is None:
            raise InvalidResultError("a noise record needs its noise sigma")
        sigma_input = np.asarray(noise_sigma)
        if sigma_input.dtype != expected_weight_dtype:
            raise InvalidResultError("noise sigma dtype does not match weights")
        if sigma_input.shape != visibility_array.shape:
            raise ResultShapeError("noise sigma must match the visibility shape")
        present_sigma = sigma_input[np.logical_not(flag_array)]
        if not np.all(np.isfinite(present_sigma)) or np.any(present_sigma < 0.0):
            raise InvalidResultError("noise sigma must be finite and nonnegative")
        sigma_array = _immutable_array(sigma_input, dtype=expected_weight_dtype)
        if noiseless_visibilities is not None:
            noiseless_array = _immutable_array(noiseless_visibilities)
            if (
                noiseless_array.dtype != visibility_array.dtype
                or noiseless_array.shape != visibility_array.shape
            ):
                raise InvalidResultError(
                    "the noiseless cube must match the visibility dtype and shape"
                )
            if not np.all(np.isfinite(noiseless_array[np.logical_not(flag_array)])):
                raise InvalidResultError("the noiseless cube must be finite")
    elif noise_sigma is not None or noiseless_visibilities is not None:
        raise InvalidResultError("a noise sigma or noiseless cube needs a noise record")
    _validate_common_shapes(
        visibilities=visibility_array,
        flags=flag_array,
        weights=weight_array,
        time_grid=time_grid,
        frequencies=frequency_array,
        baseline_count=None,
    )
    snapshots: list[FrozenMapping] = []
    for field_name, snapshot in (
        ("instrument_snapshot", instrument_snapshot),
        ("selection_snapshot", selection_snapshot),
        ("beam_snapshot", beam_snapshot),
        ("backend_snapshot", backend_snapshot),
        ("solver_snapshot", solver_snapshot),
    ):
        snapshots.append(_required_snapshot(snapshot, field_name=field_name))
    frozen_instrument, frozen_selection, frozen_beam, frozen_backend, frozen_solver = (
        snapshots
    )
    _validate_loaded_identity_snapshots(
        instrument=frozen_instrument,
        selection=frozen_selection,
        beam=frozen_beam,
        receptor=receptor_snapshot,
        backend=frozen_backend,
        solver=frozen_solver,
        visibility_dtype=visibility_array.dtype,
        baseline_count=visibility_array.shape[1],
    )
    frozen_config = _runtime_snapshot(resolved_config_snapshot)
    frozen_configuration_provenance = _optional_snapshot(
        configuration_provenance_snapshot
    )
    performance = _performance_from_snapshot(performance_snapshot)
    frozen_history = _history(history)
    producer_version = _validated_radiosim_version(radiosim_version)
    for field_name, expected in (
        ("expected_scientific_sha256", expected_scientific_sha256),
        ("expected_provenance_sha256", expected_provenance_sha256),
    ):
        if type(expected) is not str or _SHA256.fullmatch(expected) is None:
            raise InvalidResultError(f"{field_name} must be a lower-case SHA-256")
    scientific = _scientific_hash(
        visibilities=visibility_array,
        flags=flag_array,
        weights=weight_array,
        time_grid=time_grid,
        frequencies=frequency_array,
        widths=width_array,
        correlations=correlation_labels,
        polarization_basis=polarization_basis,
        receptor_snapshot=receptor_snapshot,
        phase_snapshot=phase_center.to_snapshot(),
        instrument_snapshot=frozen_instrument,
        selection_snapshot=frozen_selection,
        beam_snapshot=frozen_beam,
        solver_snapshot=frozen_solver,
        jones_snapshot=loaded_jones,
        noise_snapshot=loaded_noise,
        noise_sigma=sigma_array,
    )
    if noiseless_array is not None:
        # The stored noiseless cube must reproduce the parent digest the noise
        # record names, so a noiseless cube cannot be swapped for another.
        noiseless_digest = _scientific_hash(
            visibilities=noiseless_array,
            flags=flag_array,
            weights=weight_array,
            time_grid=time_grid,
            frequencies=frequency_array,
            widths=width_array,
            correlations=correlation_labels,
            polarization_basis=polarization_basis,
            receptor_snapshot=receptor_snapshot,
            phase_snapshot=phase_center.to_snapshot(),
            instrument_snapshot=frozen_instrument,
            selection_snapshot=frozen_selection,
            beam_snapshot=frozen_beam,
            solver_snapshot=frozen_solver,
            jones_snapshot=loaded_jones,
        )
        if noiseless_digest != loaded_noise["noiseless_scientific_sha256"]:
            raise InvalidResultError("noiseless fingerprint mismatch")
    frozen_earth_orientation = _earth_orientation_record(earth_orientation)
    provenance_hash = _provenance_hash(
        scientific_sha256=scientific,
        backend_snapshot=frozen_backend,
        resolved_config=frozen_config,
        configuration_provenance=frozen_configuration_provenance,
        history=frozen_history,
        solver_snapshot=frozen_solver,
        radiosim_version=producer_version,
        earth_orientation=frozen_earth_orientation,
    )
    if scientific != expected_scientific_sha256:
        raise InvalidResultError("scientific fingerprint mismatch")
    if provenance_hash != expected_provenance_sha256:
        raise InvalidResultError("provenance fingerprint mismatch")
    result = object.__new__(LoadedSimulationResult)
    _assign(
        result,
        schema_version="radiosim.result.v1",
        visibilities=visibility_array,
        flags=flag_array,
        weights=weight_array,
        time_grid=time_grid,
        frequencies_hz=frequency_array,
        channel_widths_hz=width_array,
        correlations=correlation_labels,
        polarization_basis=polarization_basis,
        phase_center=phase_center,
        instrument_snapshot=frozen_instrument,
        selection_snapshot=frozen_selection,
        beam_snapshot=frozen_beam,
        receptors=json_safe_mapping(receptor_snapshot),
        jones=json_safe_mapping(loaded_jones),
        backend_snapshot=frozen_backend,
        solver_snapshot=frozen_solver,
        resolved_config_snapshot=frozen_config,
        configuration_provenance_snapshot=frozen_configuration_provenance,
        performance=performance,
        history=frozen_history,
        radiosim_version=producer_version,
        scientific_sha256=scientific,
        provenance_sha256=provenance_hash,
        noise=json_safe_mapping(loaded_noise),
        noise_sigma=sigma_array,
        noiseless_visibilities=noiseless_array,
        earth_orientation=frozen_earth_orientation,
        run_id=_run_id(run_id),
    )
    return result


__all__ = [
    "BackendResultProvenance",
    "InvalidPhaseCenterError",
    "InvalidResultError",
    "InvalidTimeGridError",
    "LoadedSimulationResult",
    "ResultCoordinateError",
    "ResultError",
    "ResultPerformance",
    "ResultShapeError",
    "ResultUnavailableError",
    "SimulationResult",
    "MModeSolverResultProvenance",
    "SolverProvenanceUnion",
    "SolverResultProvenance",
    "TimeGridLimitError",
    "build_loaded_simulation_result",
    "build_simulation_result",
    "installed_radiosim_version",
]
