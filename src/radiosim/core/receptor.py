"""Canonical resolved receptor state and its single precedence authority.

Receptor state is a **sibling** of the resolved instrument, not a part of it:
receptor orientation is not an instrument geometry property, so it must not
enter ``instrument_sha256``.  The models here are keyed by
:class:`~radiosim.core.instrument.AntennaId`, exactly as the beam subsystem
keys loaded beams.

:func:`resolve_receptors` is the only place receptor precedence is decided.  It
is pure: it performs no filesystem, network, backend, or device work, and it
runs before any beam file is opened.

Cross-basis reporting
---------------------
Expressing a circular-native antenna in a linear output basis (or the reverse)
is always an exact unitary coordinate change applied after the antenna's
native-feed effects.  Feed leakage or asymmetric electronics generally do not
commute with that change, so the reported result is not equivalent to a
hypothetical antenna whose same component matrices acted natively in the output
basis.  ``docs/user_guide/jones_matrices`` states that interpretation boundary.

Receptor frame
--------------
A scalar beam ``E = e I2`` carries no feed orientation, so *which way* the
receptors point on the sky is a choice, made once for the array by
``receptors.frame`` (owner decisions D01 and D02).  The choice is applied by
the solver-owned ``P`` term (:mod:`radiosim.core.jones.parallactic`) as one
real rotation ``P_p(s) = R(beta_p(s))`` per antenna and direction, sky-side of
``C`` and ``E``, so ``C_p P_p = M(basis) R(chi_p + beta_p(s))``:

* ``celestial`` -- ``beta = 0``.
* ``az_za`` -- ``beta = psi(s) + nasmyth_p el(s)``, the per-direction
  parallactic angle.
* ``ludwig3`` -- ``beta = psi_b(s) + pi - A_b(s) + gamma_p + nasmyth_p el_b``,
  Ludwig's third definition about the antenna's boresight, where ``psi_b`` is
  the position angle of the boresight seen from ``s``, ``A_b`` the azimuth of
  ``s`` about the boresight, ``gamma_p`` the parked feed angle of a rotating
  dish parked at the zenith, and ``el_b`` the boresight elevation.

A resolved receptor's ``feed_rotation_rad`` is the **static** part of the
orientation.  The mount type is copied from the resolved instrument (it is
already bound by ``instrument_sha256``) because the frame rules depend on it.
The frame and every parked feed angle enter ``receptor_sha256`` only when they
are set, so a run that sets neither keeps the fingerprint it had before the
frame existed.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal

from radiosim.core.instrument import (
    AntennaFieldSource,
    AntennaId,
    ResolvedInstrument,
)
from radiosim.core.polarization_basis import PolarizationBasis

if TYPE_CHECKING:
    from radiosim.io.receptor_config import ReceptorsConfig

ReceptorBasis = Literal["linear", "circular"]
OutputBasisRule = Literal[
    "auto_homogeneous_linear",
    "auto_homogeneous_circular",
    "explicit_linear",
    "explicit_circular",
]

_RECEPTOR_SCHEMA_VERSION = "1.0.0"
_NOMINAL_FEED_ARRAY: dict[str, tuple[str, str]] = {
    "linear": ("x", "y"),
    "circular": ("r", "l"),
}
_SUPPORTED_BASES = frozenset(_NOMINAL_FEED_ARRAY)
_SUPPORTED_OUTPUT_REQUESTS = frozenset({"auto", "linear", "circular"})
_OUTPUT_BASIS_BY_NATIVE: dict[str, PolarizationBasis] = {
    "linear": "linear_xy",
    "circular": "circular_rl",
}


class ReceptorError(RuntimeError):
    """Base class for every typed receptor failure."""


class InvalidReceptorConfigError(ReceptorError):
    """The receptor configuration cannot produce a resolved receptor set."""


class UnsupportedReceptorBasisError(InvalidReceptorConfigError):
    """A requested receptor basis is outside the two supported bases."""


class UnsupportedFeedGeometryError(InvalidReceptorConfigError):
    """A feed geometry that is explicitly not supported.

    A rotating mount is not a deferral but a configuration question, answered by
    :class:`~radiosim.core.jones_errors.UnsupportedMountTypeError` (rejections
    R12 and R15) at Jones resolution.  The remaining unsupported geometries --
    single-feed and multi-feed antennas, elliptical and non-orthogonal feed
    pairs, independent per-feed angles -- have no field in the strict
    ``receptors:`` schema at all and are rejected by Pydantic before resolution,
    so this class currently has no raiser.  It is kept because it is a public
    exported name, and because the next receptor geometry RadioSim declines will
    need exactly it.
    """


class AmbiguousOutputBasisError(InvalidReceptorConfigError):
    """A mixed array cannot resolve a common output basis under ``auto``."""


class ReceptorAssignmentError(InvalidReceptorConfigError):
    """An override does not name exactly one unclaimed canonical antenna."""


class UnsupportedBasisTransformError(ReceptorError):
    """A requested basis transform is not implemented."""


class ReceptorFrameRequiredError(InvalidReceptorConfigError):
    """``receptors.frame`` is omitted where the frame changes the result."""


class ParkedFeedAngleError(InvalidReceptorConfigError):
    """A parked feed angle is missing where required or set where unread."""


class ReceptorFrameDomainError(ReceptorError):
    """A direction lies where the named receptor frame is undefined.

    Raised by the ``az_za`` frame for a source exactly at the zenith, where
    the per-direction parallactic angle is ``atan2(0, 0)`` and round-off,
    not physics, would decide the feed orientation.
    """


#: The three receptor-frame values ``receptors.frame`` accepts.
RECEPTOR_FRAMES: tuple[str, ...] = ("celestial", "az_za", "ludwig3")

#: Mounts whose dish turns in azimuth, so a zenith-parked dish has no azimuth.
_ROTATING_MOUNTS = frozenset({"alt-az", "alt-az+nasmyth-l", "alt-az+nasmyth-r"})


def _normalize_rotation_deg(value: object, *, field_name: str) -> float:
    if type(value) is not float:
        raise TypeError(f"{field_name} must be a float")
    if not math.isfinite(value):
        raise ValueError(f"{field_name} must be finite")
    wrapped = math.remainder(value, 360.0)
    if wrapped == -180.0:
        wrapped = 180.0
    return wrapped + 0.0


def _require_basis(value: object, *, field_name: str) -> ReceptorBasis:
    if not isinstance(value, str) or value not in _SUPPORTED_BASES:
        raise UnsupportedReceptorBasisError(
            f"{field_name}={value!r} is not a supported receptor basis; "
            "only 'linear' and 'circular' are supported."
        )
    return value  # type: ignore[return-value]


@dataclass(frozen=True, slots=True)
class ResolvedReceptor:
    """One antenna's canonical receptor pair in the topocentric frame.

    Parameters
    ----------
    basis
        ``linear`` or ``circular``.
    feed_rotation_rad
        The resolved rotation offset, normalized into ``(-pi, pi]``.
    feed_array
        The pyuvdata feed identifiers, ``("x", "y")`` or ``("r", "l")``.
    feed_angle_rad
        The absolute pyuvdata feed angles, measured from North toward East.
    source
        Whether the values came from the default block or an override.
    mount_type
        The antenna's resolved ``mount_type`` from the instrument (``None`` is
        an unspecified mount).  Not part of ``receptor_sha256``: the
        instrument fingerprint already binds it.
    parked_feed_angle_rad
        The parked feed angle of a rotating dish parked at the zenith, in
        ``(-pi, pi]``, or ``None``.  Set only on ``alt-az`` and Nasmyth
        antennas.
    """

    basis: ReceptorBasis
    feed_rotation_rad: float
    feed_array: tuple[str, str]
    feed_angle_rad: tuple[float, float]
    source: AntennaFieldSource
    mount_type: str | None = None
    parked_feed_angle_rad: float | None = None

    def __post_init__(self) -> None:
        basis = _require_basis(self.basis, field_name="basis")
        rotation = self.feed_rotation_rad
        if type(rotation) is not float or not math.isfinite(rotation):
            raise ValueError("feed_rotation_rad must be a finite float")
        if not -math.pi < rotation <= math.pi:
            raise ValueError("feed_rotation_rad must lie in (-pi, pi]")
        feed_array = tuple(self.feed_array)
        if feed_array != _NOMINAL_FEED_ARRAY[basis]:
            raise ValueError(
                f"feed_array must be exactly {_NOMINAL_FEED_ARRAY[basis]!r} for a "
                f"{basis!r} receptor"
            )
        angles = tuple(self.feed_angle_rad)
        if len(angles) != 2 or any(
            type(angle) is not float or not math.isfinite(angle) for angle in angles
        ):
            raise ValueError("feed_angle_rad must be two finite floats")
        if not isinstance(self.source, AntennaFieldSource):
            raise TypeError("source must be an AntennaFieldSource")
        if self.mount_type is not None and type(self.mount_type) is not str:
            raise TypeError("mount_type must be a string or None")
        parked = self.parked_feed_angle_rad
        if parked is not None:
            if type(parked) is not float or not math.isfinite(parked):
                raise ValueError("parked_feed_angle_rad must be a finite float")
            if not -math.pi < parked <= math.pi:
                raise ValueError("parked_feed_angle_rad must lie in (-pi, pi]")
            if self.mount_type not in _ROTATING_MOUNTS:
                raise ValueError(
                    "parked_feed_angle_rad is defined only for an alt-az or "
                    "Nasmyth mount"
                )
        object.__setattr__(self, "basis", basis)
        object.__setattr__(self, "feed_array", feed_array)
        object.__setattr__(self, "feed_angle_rad", angles)


@dataclass(frozen=True, slots=True)
class ReceptorOverrideApplication:
    """One recorded application of a configured override, in declared order."""

    index: int
    antenna: AntennaId
    basis_applied: bool
    feed_rotation_applied: bool
    parked_feed_angle_applied: bool = False

    def __post_init__(self) -> None:
        if type(self.index) is not int or self.index < 0:
            raise ValueError("index must be a nonnegative integer")
        if type(self.antenna) is not AntennaId:
            raise TypeError("antenna must be an AntennaId")
        if type(self.basis_applied) is not bool:
            raise TypeError("basis_applied must be a bool")
        if type(self.feed_rotation_applied) is not bool:
            raise TypeError("feed_rotation_applied must be a bool")
        if type(self.parked_feed_angle_applied) is not bool:
            raise TypeError("parked_feed_angle_applied must be a bool")


@dataclass(frozen=True, slots=True)
class ReceptorProvenance:
    """Versioned explanation and fingerprint of one resolved receptor set."""

    schema_version: str
    requested_output_basis: Literal["auto", "linear", "circular"]
    output_basis_rule: OutputBasisRule
    override_applications: tuple[ReceptorOverrideApplication, ...]
    receptor_sha256: str

    def __post_init__(self) -> None:
        if self.schema_version != _RECEPTOR_SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {_RECEPTOR_SCHEMA_VERSION!r}")
        if self.requested_output_basis not in _SUPPORTED_OUTPUT_REQUESTS:
            raise InvalidReceptorConfigError(
                f"receptors.output_basis={self.requested_output_basis!r} is not a "
                "supported request; use 'auto', 'linear', or 'circular'."
            )
        applications = tuple(self.override_applications)
        if any(type(item) is not ReceptorOverrideApplication for item in applications):
            raise TypeError(
                "override_applications must contain only "
                "ReceptorOverrideApplication values"
            )
        if not isinstance(self.receptor_sha256, str) or len(self.receptor_sha256) != 64:
            raise ValueError(
                "receptor_sha256 must be a 64-character hexadecimal SHA-256"
            )
        object.__setattr__(self, "override_applications", applications)


def _receptor_row_payload(
    antenna_id: AntennaId, receptor: ResolvedReceptor
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "antenna_number": antenna_id.number,
        "antenna_name": antenna_id.name,
        "basis": receptor.basis,
        "feed_rotation_rad": receptor.feed_rotation_rad,
        "feed_array": list(receptor.feed_array),
        "feed_angle_rad": list(receptor.feed_angle_rad),
        "source": receptor.source.value,
    }
    # Present only when set, so a run without a parked feed angle keeps the
    # receptor fingerprint it had before the field existed.
    if receptor.parked_feed_angle_rad is not None:
        row["parked_feed_angle_rad"] = receptor.parked_feed_angle_rad
    return row


def _canonical_receptor_fingerprint_payload(
    output_basis: PolarizationBasis,
    receptor_by_antenna: Mapping[AntennaId, ResolvedReceptor],
    frame: str | None = None,
) -> dict[str, Any]:
    """Return the exact canonical receptor hash payload in antenna order.

    ``frame`` is a key of the payload only when it is set, for the same reason
    the parked feed angle is a key of a row only when it is set.
    """
    payload: dict[str, Any] = {
        "schema_version": _RECEPTOR_SCHEMA_VERSION,
        "output_basis": output_basis,
        "receptors": [
            _receptor_row_payload(antenna_id, receptor)
            for antenna_id, receptor in receptor_by_antenna.items()
        ],
    }
    if frame is not None:
        payload["frame"] = frame
    return payload


def _compute_receptor_sha256(
    output_basis: PolarizationBasis,
    receptor_by_antenna: Mapping[AntennaId, ResolvedReceptor],
    frame: str | None = None,
) -> str:
    """Compute SHA-256 over the canonical UTF-8 JSON receptor payload."""
    encoded = json.dumps(
        _canonical_receptor_fingerprint_payload(
            output_basis, receptor_by_antenna, frame
        ),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True, slots=True)
class ResolvedReceptorSet:
    """One array-wide receptor inventory and its single common output basis.

    Every antenna carries exactly two ideal orthogonal feeds sharing one basis.
    The whole array is reported in exactly one ``output_basis``.

    Basis semantics
    ---------------
    The reporting-basis transform is an exact unitary change of coordinates
    applied after native-feed effects. Leakage, gains, delays, and bandpass
    remain defined in the physical native-feed basis; they need not be equal
    between feeds for the output-basis conversion to remain exact.

    Parameters
    ----------
    output_basis
        ``linear_xy`` or ``circular_rl``, resolved once before any solver work.
    receptor_by_antenna
        Read-only mapping in canonical instrument antenna order.
    provenance
        Requested basis, resolution rule, override applications, and fingerprint.
    frame
        ``receptors.frame``: ``celestial``, ``az_za``, ``ludwig3``, or ``None``
        when the document does not name one.
    """

    output_basis: PolarizationBasis
    receptor_by_antenna: Mapping[AntennaId, ResolvedReceptor]
    provenance: ReceptorProvenance
    frame: str | None = None

    def __post_init__(self) -> None:
        if self.output_basis not in _OUTPUT_BASIS_BY_NATIVE.values():
            raise InvalidReceptorConfigError(
                f"output_basis={self.output_basis!r} must be 'linear_xy' or "
                "'circular_rl'"
            )
        if not isinstance(self.receptor_by_antenna, Mapping):
            raise TypeError("receptor_by_antenna must be a mapping")
        canonical: dict[AntennaId, ResolvedReceptor] = {}
        for antenna_id, receptor in self.receptor_by_antenna.items():
            if type(antenna_id) is not AntennaId:
                raise TypeError("receptor_by_antenna keys must be AntennaId values")
            if type(receptor) is not ResolvedReceptor:
                raise TypeError(
                    "receptor_by_antenna values must be ResolvedReceptor values"
                )
            canonical[antenna_id] = receptor
        if not canonical:
            raise ValueError("receptor_by_antenna must contain at least one antenna")
        if type(self.provenance) is not ReceptorProvenance:
            raise TypeError("provenance must be a ReceptorProvenance")
        if self.frame is not None and self.frame not in RECEPTOR_FRAMES:
            raise InvalidReceptorConfigError(
                f"receptors.frame={self.frame!r} is not one of "
                f"{', '.join(RECEPTOR_FRAMES)}."
            )

        expected = _compute_receptor_sha256(self.output_basis, canonical, self.frame)
        if self.provenance.receptor_sha256 != expected:
            raise ValueError(
                "provenance.receptor_sha256 does not match canonical receptor content"
            )
        object.__setattr__(
            self,
            "receptor_by_antenna",
            MappingProxyType(canonical),
        )

    @property
    def native_basis_counts(self) -> dict[str, int]:
        """Return a fresh count of native receptor bases present in the array."""
        counts = {"linear": 0, "circular": 0}
        for receptor in self.receptor_by_antenna.values():
            counts[receptor.basis] += 1
        return counts

    def to_snapshot(self) -> dict[str, Any]:
        """Return a fresh deterministic JSON-safe receptor snapshot."""
        payload = _canonical_receptor_fingerprint_payload(
            self.output_basis,
            self.receptor_by_antenna,
            self.frame,
        )
        payload["receptor_sha256"] = self.provenance.receptor_sha256
        payload["requested_output_basis"] = self.provenance.requested_output_basis
        payload["output_basis_rule"] = self.provenance.output_basis_rule
        payload["native_basis_counts"] = self.native_basis_counts
        payload["override_applications"] = [
            _override_application_snapshot(item)
            for item in self.provenance.override_applications
        ]
        return payload


def _override_application_snapshot(
    item: ReceptorOverrideApplication,
) -> dict[str, Any]:
    snapshot: dict[str, Any] = {
        "index": item.index,
        "antenna_number": item.antenna.number,
        "antenna_name": item.antenna.name,
        "basis_applied": item.basis_applied,
        "feed_rotation_applied": item.feed_rotation_applied,
    }
    if item.parked_feed_angle_applied:
        snapshot["parked_feed_angle_applied"] = True
    return snapshot


def _feed_angles(basis: ReceptorBasis, rotation_rad: float) -> tuple[float, float]:
    """Return the absolute pyuvdata feed angles for one resolved receptor."""
    if basis == "linear":
        return (math.pi / 2.0 + rotation_rad, rotation_rad)
    return (rotation_rad, rotation_rad)


def _shown_reference(reference: object) -> str:
    from radiosim.io.instrument_config import (
        AntennaNameReference,
        AntennaNumberReference,
    )

    if type(reference) is AntennaNumberReference:
        return f"number {reference.number}"
    if type(reference) is AntennaNameReference:
        return f"name {reference.name!r}"
    raise TypeError("override antenna must be an exact AntennaReference")


def resolve_receptors(
    config: ReceptorsConfig,
    instrument: ResolvedInstrument,
) -> ResolvedReceptorSet:
    """Resolve one canonical receptor set from configuration and an instrument.

    Precedence, in order: the default definition for every antenna in canonical
    instrument order; then each override in declared order, replacing only the
    fields it declares; then the derived feed identifiers and angles; then the
    common output basis; then the deferred-geometry rejections; then the
    fingerprint.

    Parameters
    ----------
    config
        The strict ``receptors:`` input section.
    instrument
        The already-resolved canonical instrument.

    Returns
    -------
    ResolvedReceptorSet
        The complete receptor inventory and its provenance.

    Raises
    ------
    UnsupportedReceptorBasisError
        A basis outside ``linear``/``circular`` reached resolution.
    AmbiguousOutputBasisError
        A mixed array was requested under ``output_basis: auto``.
    ReceptorAssignmentError
        An override names an absent or already-overridden antenna.
    """
    from radiosim.io.receptor_config import ReceptorsConfig as _ReceptorsConfig

    if type(config) is not _ReceptorsConfig:
        raise TypeError("config must be a ReceptorsConfig")
    if type(instrument) is not ResolvedInstrument:
        raise TypeError("instrument must be a ResolvedInstrument")

    requested_output = config.output_basis
    if requested_output not in _SUPPORTED_OUTPUT_REQUESTS:
        raise InvalidReceptorConfigError(
            f"receptors.output_basis={requested_output!r} is not a supported "
            "request; use 'auto', 'linear', or 'circular'."
        )

    default_basis = _require_basis(
        config.default.basis,
        field_name="receptors.default.basis",
    )
    default_rotation_deg = _normalize_rotation_deg(
        config.default.feed_rotation_deg,
        field_name="receptors.default.feed_rotation_deg",
    )

    frame = config.frame
    if frame is not None and frame not in RECEPTOR_FRAMES:
        raise InvalidReceptorConfigError(
            f"receptors.frame={frame!r} is not one of {', '.join(RECEPTOR_FRAMES)}."
        )
    default_parked_deg = (
        None
        if config.default.parked_feed_angle_deg is None
        else _normalize_rotation_deg(
            config.default.parked_feed_angle_deg,
            field_name="receptors.default.parked_feed_angle_deg",
        )
    )
    mount_by_antenna = {
        AntennaId(antenna.id.number, antenna.id.name): antenna.mount_type
        for antenna in instrument.antennas
    }

    staged: dict[AntennaId, tuple[ReceptorBasis, float, AntennaFieldSource]] = {}
    parked_override_deg: dict[AntennaId, float] = {}
    for antenna in instrument.antennas:
        antenna_id = AntennaId(antenna.id.number, antenna.id.name)
        staged[antenna_id] = (
            default_basis,
            default_rotation_deg,
            AntennaFieldSource.CONFIG_DEFAULT,
        )

    by_number = {antenna.id.number: antenna.id for antenna in instrument.antennas}
    by_name = {antenna.id.name: antenna.id for antenna in instrument.antennas}
    claimed_by: dict[AntennaId, int] = {}
    applications: list[ReceptorOverrideApplication] = []

    for index, override in enumerate(config.overrides):
        from radiosim.io.instrument_config import AntennaNumberReference

        reference = override.antenna
        if type(reference) is AntennaNumberReference:
            matched = by_number.get(reference.number)
        else:
            matched = by_name.get(getattr(reference, "name", None))
        if matched is None:
            raise ReceptorAssignmentError(
                f"receptors.overrides[{index}] references antenna "
                f"{_shown_reference(reference)}, which is absent from the "
                "resolved instrument."
            )
        antenna_id = AntennaId(matched.number, matched.name)
        previous = claimed_by.get(antenna_id)
        if previous is not None:
            raise ReceptorAssignmentError(
                f"receptors.overrides[{index}] duplicates antenna "
                f"{antenna_id.name!r}, already set by "
                f"receptors.overrides[{previous}]."
            )
        claimed_by[antenna_id] = index

        basis, rotation_deg, _source = staged[antenna_id]
        if override.basis is not None:
            basis = _require_basis(
                override.basis,
                field_name=f"receptors.overrides[{index}].basis",
            )
        if override.feed_rotation_deg is not None:
            rotation_deg = _normalize_rotation_deg(
                override.feed_rotation_deg,
                field_name=f"receptors.overrides[{index}].feed_rotation_deg",
            )
        if override.parked_feed_angle_deg is not None:
            field = f"receptors.overrides[{index}].parked_feed_angle_deg"
            if mount_by_antenna[antenna_id] not in _ROTATING_MOUNTS:
                raise ParkedFeedAngleError(
                    f"{field} is set for antenna {antenna_id.name!r}, whose "
                    f"mount_type is {mount_by_antenna[antenna_id]!r}. A parked "
                    "feed angle belongs to an alt-az or Nasmyth dish parked at "
                    "the zenith and is not read for any other mount; remove it."
                )
            parked_override_deg[antenna_id] = _normalize_rotation_deg(
                override.parked_feed_angle_deg, field_name=field
            )
        staged[antenna_id] = (
            basis,
            rotation_deg,
            AntennaFieldSource.EXPLICIT_OVERRIDE,
        )
        applications.append(
            ReceptorOverrideApplication(
                index=index,
                antenna=antenna_id,
                basis_applied=override.basis is not None,
                feed_rotation_applied=override.feed_rotation_deg is not None,
                parked_feed_angle_applied=override.parked_feed_angle_deg is not None,
            )
        )

    if default_parked_deg is not None and not any(
        mount_by_antenna[antenna_id] in _ROTATING_MOUNTS
        and antenna_id not in parked_override_deg
        for antenna_id in staged
    ):
        raise ParkedFeedAngleError(
            "receptors.default.parked_feed_angle_deg is set, but no antenna "
            "without its own override is on an alt-az or Nasmyth mount, so the "
            "value would never be read; remove it."
        )

    receptor_by_antenna: dict[AntennaId, ResolvedReceptor] = {}
    for antenna_id, (basis, rotation_deg, source) in staged.items():
        rotation_rad = math.radians(rotation_deg)
        mount_type = mount_by_antenna[antenna_id]
        parked_deg = parked_override_deg.get(antenna_id)
        if parked_deg is None and mount_type in _ROTATING_MOUNTS:
            parked_deg = default_parked_deg
        receptor_by_antenna[antenna_id] = ResolvedReceptor(
            basis=basis,
            feed_rotation_rad=rotation_rad,
            feed_array=_NOMINAL_FEED_ARRAY[basis],
            feed_angle_rad=_feed_angles(basis, rotation_rad),
            source=source,
            mount_type=mount_type,
            parked_feed_angle_rad=(
                None if parked_deg is None else math.radians(parked_deg)
            ),
        )

    counts = {"linear": 0, "circular": 0}
    for receptor in receptor_by_antenna.values():
        counts[receptor.basis] += 1

    if requested_output == "auto":
        if counts["linear"] and counts["circular"]:
            raise AmbiguousOutputBasisError(
                "receptors.output_basis='auto' cannot resolve a mixed array "
                f"(linear antennas: {counts['linear']}, circular antennas: "
                f"{counts['circular']}); set receptors.output_basis to 'linear' "
                "or 'circular'."
            )
        native = "linear" if counts["linear"] else "circular"
        output_basis = _OUTPUT_BASIS_BY_NATIVE[native]
        rule: OutputBasisRule = f"auto_homogeneous_{native}"  # type: ignore[assignment]
    else:
        output_basis = _OUTPUT_BASIS_BY_NATIVE[requested_output]
        rule = f"explicit_{requested_output}"  # type: ignore[assignment]

    provenance = ReceptorProvenance(
        schema_version=_RECEPTOR_SCHEMA_VERSION,
        requested_output_basis=requested_output,
        output_basis_rule=rule,
        override_applications=tuple(applications),
        receptor_sha256=_compute_receptor_sha256(
            output_basis, receptor_by_antenna, frame
        ),
    )
    return ResolvedReceptorSet(
        output_basis=output_basis,
        receptor_by_antenna=receptor_by_antenna,
        provenance=provenance,
        frame=frame,
    )


@dataclass(frozen=True, slots=True)
class ReceptorFrameAntenna:
    """How ``receptors.frame`` acts on one antenna, resolved against its beam.

    Parameters
    ----------
    antenna_id
        The canonical antenna.
    rotated
        Whether the frame rotation applies.  It does not for an ``equatorial``
        mount, whose feeds track the sky (the celestial frame is its physics),
        nor for a full-efield beam (a ``uvbeam_peak_common_v1`` file or the
        analytic ``short_dipole``), whose ``E`` already carries the rotation
        from the sky's ``(North, East)`` pair into its own feed frame.
    mount_type
        The resolved mount type, ``None`` for an unspecified mount.
    pointing
        The antenna's resolved pointing offset, or ``None`` (boresight at the
        zenith).
    parked_feed_angle_rad
        The resolved parked feed angle, or ``None``.
    zenith_boresight
        Whether the boresight is exactly the zenith: no pointing offset, or an
        ``azimuth_tilt`` one whose tilt is exactly zero.
    """

    antenna_id: AntennaId
    rotated: bool
    mount_type: str | None
    pointing: Any
    parked_feed_angle_rad: float | None
    zenith_boresight: bool

    @property
    def parked_at_zenith(self) -> bool:
        """A rotating dish whose boresight is exactly the zenith."""
        return (
            self.rotated
            and self.mount_type in _ROTATING_MOUNTS
            and self.zenith_boresight
        )


def is_full_efield_definition(definition: object) -> bool:
    """Return whether a resolved beam definition carries its own feed frame.

    That is a BeamFITS definition under the ``uvbeam_peak_common_v1``
    normalization or the analytic ``short_dipole`` model.
    """
    if getattr(definition, "kind", None) == "fits":
        return getattr(definition, "normalization", None) == "uvbeam_peak_common_v1"
    model = getattr(definition, "model", None)
    return getattr(model, "kind", None) == "short_dipole"


def receptor_frame_plan(
    receptors: ResolvedReceptorSet,
    beam_assignments: Any,
) -> tuple[ReceptorFrameAntenna, ...]:
    """Return how the receptor frame acts on each assigned antenna.

    Parameters
    ----------
    receptors
        The resolved receptor set.
    beam_assignments
        The resolved beam state (``ResolvedBeamState``) or its assignments;
        read for each antenna's definition and pointing offset.
    """
    assignments = getattr(beam_assignments, "assignments", beam_assignments)
    plan: list[ReceptorFrameAntenna] = []
    for assignment in assignments:
        antenna_id = AntennaId(assignment.antenna_id.number, assignment.antenna_id.name)
        receptor = receptors.receptor_by_antenna.get(antenna_id)
        if receptor is None:
            raise ReceptorAssignmentError(
                f"antenna {antenna_id.name!r} has a beam assignment but no "
                "resolved receptor; receptor and beam resolution disagree."
            )
        pointing = assignment.pointing
        plan.append(
            ReceptorFrameAntenna(
                antenna_id=antenna_id,
                rotated=(
                    receptor.mount_type != "equatorial"
                    and not is_full_efield_definition(assignment.definition)
                ),
                mount_type=receptor.mount_type,
                pointing=pointing,
                parked_feed_angle_rad=receptor.parked_feed_angle_rad,
                zenith_boresight=(
                    pointing is None
                    or (
                        pointing.form == "azimuth_tilt"
                        and float(pointing.elevation_offset_rad) == 0.0
                    )
                ),
            )
        )
    return tuple(plan)


def check_parked_feed_angles(
    receptors: ResolvedReceptorSet,
    beam_assignments: Any,
) -> None:
    """Require a parked feed angle exactly where ``ludwig3`` reads one.

    Under ``receptors.frame: ludwig3`` an ``alt-az`` or Nasmyth dish whose
    boresight is exactly the zenith has no azimuth, so its feed frame is fixed
    only by ``parked_feed_angle_deg``; it is required for every such antenna
    and rejected on any other.  The schema already rejects the field under any
    other frame.

    Raises
    ------
    ParkedFeedAngleError
        A required angle is missing, or a set one would not be read.
    """
    if receptors.frame != "ludwig3":
        return
    overridden = {
        item.antenna
        for item in receptors.provenance.override_applications
        if item.parked_feed_angle_applied
    }
    plan = receptor_frame_plan(receptors, beam_assignments)
    missing = [
        entry.antenna_id
        for entry in plan
        if entry.parked_at_zenith and entry.parked_feed_angle_rad is None
    ]
    if missing:
        names = ", ".join(repr(antenna.name) for antenna in missing)
        raise ParkedFeedAngleError(
            "receptors.frame is 'ludwig3' and antenna(s) "
            f"{names} are on an alt-az or Nasmyth mount whose boresight is "
            "exactly the zenith, where the dish has no azimuth. Set "
            "receptors.default.parked_feed_angle_deg (or a per-antenna "
            "receptors.overrides[].parked_feed_angle_deg): the rotation of the "
            "parked dish's feed frame about the zenith, North through East."
        )
    unread = [
        entry.antenna_id
        for entry in plan
        if entry.parked_feed_angle_rad is not None and not entry.parked_at_zenith
    ]
    unread_override = [antenna for antenna in unread if antenna in overridden]
    if unread_override:
        antenna = unread_override[0]
        raise ParkedFeedAngleError(
            f"a receptors.overrides[] parked_feed_angle_deg is set for antenna "
            f"{antenna.name!r}, whose boresight is not exactly the zenith (or "
            "whose beam carries its own feed frame), so the value would never "
            "be read; remove it."
        )
    if unread and not any(
        entry.parked_at_zenith and entry.antenna_id not in overridden for entry in plan
    ):
        raise ParkedFeedAngleError(
            "receptors.default.parked_feed_angle_deg is set, but no antenna "
            "inheriting it is an alt-az or Nasmyth dish whose boresight is "
            "exactly the zenith, so the value would never be read; remove it."
        )


def sky_carries_linear_polarization(sky_model: Any) -> bool:
    """Return whether any component of a sky carries a nonzero Stokes Q or U.

    Reads the point payload's reference Q and U, its sampled per-channel Q and
    U, and the HEALPix ``q_maps`` and ``u_maps``.  Both signed zeros are zero.
    """

    def _nonzero(values: Any) -> bool:
        if values is None:
            return False
        import numpy as np

        array = np.asarray(values)
        return bool(array.size) and bool(np.any(array != 0))

    point = getattr(sky_model, "point", None)
    if point is not None:
        if _nonzero(getattr(point, "stokes_q", None)) or _nonzero(
            getattr(point, "stokes_u", None)
        ):
            return True
        spectrum = getattr(point, "spectrum", None)
        if spectrum is not None and (
            _nonzero(getattr(spectrum, "stokes_q", None))
            or _nonzero(getattr(spectrum, "stokes_u", None))
        ):
            return True
    healpix = getattr(sky_model, "healpix", None)
    if healpix is not None and (
        _nonzero(getattr(healpix, "q_maps", None))
        or _nonzero(getattr(healpix, "u_maps", None))
    ):
        return True
    return False


def check_receptor_frame_named(
    receptors: ResolvedReceptorSet,
    beam_assignments: Any,
    sky_model: Any,
) -> None:
    """Reject a run that omits ``receptors.frame`` where the frame matters.

    The frame rotates the receptors of every antenna it applies to.  It cannot
    change a result when the sky has no Stokes ``Q`` or ``U`` *and* every
    antenna would be rotated alike under every frame: a common real rotation
    on both sides of a baseline commutes with an unpolarized (and a Stokes
    ``V``) coherency.  Everywhere else it can, and then it must be named.

    Raises
    ------
    ReceptorFrameRequiredError
        The frame is omitted and the run's result depends on it.
    """
    if receptors.frame is not None:
        return
    plan = receptor_frame_plan(receptors, beam_assignments)
    rotated = [entry for entry in plan if entry.rotated]
    if not rotated:
        return
    if sky_carries_linear_polarization(sky_model):
        reason = "the sky carries Stokes Q or U"
    else:
        keys = {
            (
                "fixed" if entry.mount_type is None else entry.mount_type,
                entry.pointing,
            )
            for entry in rotated
        }
        if len(keys) == 1 and len(rotated) == len(plan):
            return
        reason = (
            "the antennas would not all be rotated alike (they differ in mount "
            "type, pointing offset, or whether their beam carries its own feed "
            "frame), so the frame changes even an unpolarized result"
        )
    raise ReceptorFrameRequiredError(
        f"receptors.frame is required because {reason}, and the receptors of "
        f"{len(rotated)} antenna(s) have no feed orientation of their own (a "
        "scalar or squinted beam on a fixed, unspecified, alt-az or Nasmyth "
        "mount). There is no default; name one of: 'celestial' (receptors "
        "follow celestial North/East at every direction, RadioSim's behaviour "
        "before this setting existed), 'az_za' (each direction's own vertical "
        "circle: the pyuvsim, matvis, WODEN and OSKAR convention), or "
        "'ludwig3' (the ground-fixed frame: Ludwig's third definition about "
        "the antenna's boresight)."
    )


__all__ = [
    "AmbiguousOutputBasisError",
    "InvalidReceptorConfigError",
    "ReceptorFrameAntenna",
    "check_parked_feed_angles",
    "check_receptor_frame_named",
    "is_full_efield_definition",
    "receptor_frame_plan",
    "sky_carries_linear_polarization",
    "OutputBasisRule",
    "ParkedFeedAngleError",
    "RECEPTOR_FRAMES",
    "ReceptorAssignmentError",
    "ReceptorBasis",
    "ReceptorError",
    "ReceptorFrameDomainError",
    "ReceptorFrameRequiredError",
    "ReceptorOverrideApplication",
    "ReceptorProvenance",
    "ResolvedReceptor",
    "ResolvedReceptorSet",
    "UnsupportedBasisTransformError",
    "UnsupportedFeedGeometryError",
    "UnsupportedReceptorBasisError",
    "resolve_receptors",
]
