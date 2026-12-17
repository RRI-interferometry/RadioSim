"""The one canonical, frozen Jones-term inventory for a run.

:func:`resolve_jones_terms` runs
**once**, in ``Simulator.setup()``, before any beam load, any sky load, any
network access, and any solver work, and it is the only place a configured
:class:`~radiosim.core.jones.base.JonesTerm` is constructed.  Solvers receive
:class:`ResolvedJonesTerms` and never see raw configuration, which is what makes
"where did this gain come from?" a question with exactly one answer.

Precedence
----------
Within a term, an explicit ``per_antenna`` entry beats the array-wide default.
There is no third source: no environment variable, no CLI flag, and no
per-antenna file override for a Jones parameter.

Failure ordering
----------------
The order failures are raised in is part of the contract, because a user fixing
a configuration must not be sent around a loop.  This module
implements stages 3-6 of that order, in this sequence and across *all* terms at
each stage before moving to the next:

3. structural validation -- ``per_antenna`` antenna existence (R4), duplicate
   ``(antenna, feed)`` pairs (R5), feed index range (R6), and ``M``'s
   ``per_baseline`` existence (R14) and duplication (R5, in its baseline-keyed
   form);
4. physical-range validation -- R8 for ``Rc``, R9 for ``Z``, R10 for ``T``,
   R16 for ``Q``, R17 for ``M``, R18 for ``D`` (an antenna whose two feeds do
   not share one ``ixr`` specification, which could not realize the configured
   intrinsic cross-polarization ratio);
5. cross-object consistency -- bandpass frequency coverage (R11) and mount types
   (R12), and which non-geometric delays ``Q``'s bandwidth envelope includes
   (R19);
6. the identity check (R7), **last**, because it needs fully resolved values.

R13, the low-elevation guard on ``T`` and ``Z``, is deliberately *not* here.
Its condition is "a direction survives the horizon mask below
``minimum_elevation_deg``", and no direction exists until a solver resolves one
for a ``(time, frequency)`` step -- so the two terms raise it themselves, from
``compute_jones_batch``.  What *is* checked here is everything about those two
blocks that is decidable without a sky.

Stages 1 and 2 -- the strict Pydantic parse and the removed-field guidance --
have already happened by the time this function is called.

What is here and what is not
----------------------------
``chain_terms`` carries the per-antenna terms this run's ``jones:`` section
configured, in canonical chain order, and ``baseline_terms`` carries the two
Hadamard terms (``M``, ``Q``), which have no chain position at all.
``chain_terms`` does **not** carry ``H``, ``C`` and ``E``: those
three are always present and are built by the solver, ``E`` necessarily so,
because the beam adapter closes over the direction, frequency and time of the
step it is evaluated at and cannot exist before the time loop.  The full
composed order, including all three, is recorded in
``provenance.chain_order``, which is what a reader of the record needs; the
solver splices ``chain_terms`` into their canonical slots around them.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from radiosim.core.jones.antenna_geometry import (
    AntennaLocalFrames,
    SharedArrayGeometry,
)
from radiosim.core.jones.bandpass import (
    BandpassJones,
    BandpassResponse,
    PolynomialBandpassResponse,
    ScatteredBandpassResponse,
    TabulatedBandpassResponse,
)
from radiosim.core.jones.base import JonesTerm
from radiosim.core.jones.baseline_errors import (
    BaselineMultiplicativeJones,
    JonesBaselineTerm,
    NonGeometricDelays,
    SmearingFactorJones,
)
from radiosim.core.jones.crosshand import CrosshandJones
from radiosim.core.jones.delay import CableReflectionJones, DelayJones
from radiosim.core.jones.draws import (
    JONES_DRAW_GENERATOR,
    UnitProcess,
    standard_normal_pair,
)
from radiosim.core.jones.gain import (
    GainJones,
    ResolvedGainFluctuation,
    ResolvedGainTimeModel,
)
from radiosim.core.jones.gain_table import GainTableError, read_gain_table
from radiosim.core.jones.geomagnetic import (
    ResolvedGeomagneticFaraday,
    decimal_year,
    igrf14,
)
from radiosim.core.jones.ionex import (
    IonexFormatError,
    ResolvedIonexTecModel,
    geocentric_antenna_coordinates,
    read_ionex,
)
from radiosim.core.jones.ionosphere import (
    EARTH_RADIUS_M,
    IonosphereJones,
    ResolvedTecModel,
    antenna_sphere_height_m,
)
from radiosim.core.jones.ionosphere_screens import (
    ResolvedFrozenFlow,
    ResolvedTurbulentTecModel,
    TurbulentScreen,
    screen_velocity_east_north,
    tec_structure_amplitude,
)
from radiosim.core.jones.parallactic import SUPPORTED_MOUNT_TYPES
from radiosim.core.jones.polarization_leakage import (
    LeakageCoefficient,
    PolarizationLeakageJones,
    leakage_pair_from_ixr_db,
)
from radiosim.core.jones.troposphere import (
    TroposphereJones,
    ZenithOpacityTable,
    antenna_surface_meteorology,
    itu_r_p676_zenith_opacity_table,
    saastamoinen_zenith_hydrostatic_delay_m,
    saastamoinen_zenith_wet_delay_m,
    wgs84_ellipsoidal_height_m,
)
from radiosim.core.jones_errors import (
    IdentityJonesTermError,
    InvalidJonesConfigError,
    JonesAssignmentError,
    UnsupportedMountTypeError,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from radiosim.core.instrument import ResolvedBaselineSelection, ResolvedInstrument
    from radiosim.core.precision import PrecisionConfig
    from radiosim.core.time_grid import ObservationTimeGrid
    from radiosim.io.jones_config import (
        BandpassTermConfig,
        BaselineErrorTermConfig,
        CableReflectionTermConfig,
        CrosshandTermConfig,
        DelayTermConfig,
        GainTermConfig,
        IonosphereTermConfig,
        JonesConfig,
        LeakageTermConfig,
        SmearingTermConfig,
        TroposphereTermConfig,
    )

__all__ = [
    "BASELINE_TERM_ORDER",
    "CANONICAL_CHAIN_ORDER",
    "EMPTY_JONES_TERMS",
    "JONES_SCHEMA_VERSION",
    "JonesProvenance",
    "ResolvedJonesDtypes",
    "ResolvedJonesTerms",
    "SOLVER_OWNED_TERMS",
    "VALUE_CONVENTION_SNAPSHOT_KEY",
    "resolve_jones_terms",
]

JONES_SCHEMA_VERSION = "1.0.0"

#: The canonical chain order, correlator-side first::
#:
#:     J = H @ G @ B @ Rc @ Kd @ X @ D @ C @ E @ P @ T @ Z
#:
#: Every canonical letter is implemented.  The complete order lives in exactly
#: one place so configuration key order cannot change the matrix product.
#:
#: ``P`` sits **sky-side** of ``C``.  Placing it correlator-side would be wrong
#: for a circular receptor: the physical composite is ``M(circular) R(chi_p + beta_p) = C R(beta_p)``,
#: where ``beta_p`` is the receptor-frame angle, so the field rotation must be the
#: right-hand factor.  The native linear matrix is ``P`` rather than ``I2``; neither ``P`` nor the circular ``S`` may be commuted across a general
#: field rotation.
CANONICAL_CHAIN_ORDER: tuple[str, ...] = (
    "H",
    "G",
    "B",
    "Rc",
    "Kd",
    "X",
    "D",
    "C",
    "E",
    "P",
    "T",
    "Z",
)

#: The three terms the solver always builds itself and this module never
#: constructs: the reporting-basis transform, the receptor configuration, and
#: the beam adapter.  The receptor-frame rotation ``P`` is also built by the
#: solver, but only under ``receptors.frame: az_za`` or ``ludwig3``, and it is
#: recorded by the receptor provenance (``receptors.frame``,
#: ``receptor_sha256``) rather than here, so it is not in this tuple and not in
#: a Jones record's ``chain_order``.
SOLVER_OWNED_TERMS: tuple[str, ...] = ("H", "C", "E")

#: The two baseline-dependent Hadamard terms, in the order they are applied and
#: recorded.  They are deliberately **not** in :data:`CANONICAL_CHAIN_ORDER`:
#: neither is a factor of any antenna's Jones matrix, and putting them in a
#: chain order would be the category error ``JonesBaselineTerm`` exists to
#: prevent.
BASELINE_TERM_ORDER: tuple[str, ...] = ("M", "Q")

#: The key under which a governed term's snapshot records the
#: ``jones.value_convention`` its complex values were written in.
VALUE_CONVENTION_SNAPSHOT_KEY = "value_convention"

#: The key under which a ``G``, ``B`` or ``Kd`` snapshot whose block draws
#: random numbers records the generator that drew them.  Present only when a
#: ``scatter`` or ``fluctuation`` block is configured, so a block without one
#: keeps its digest.
DRAW_GENERATOR_SNAPSHOT_KEY = "draw_generator"

#: Seconds per hour, for the fluctuation correlation time.
_SECONDS_PER_HOUR = 3600.0

# --------------------------------------------------------------- resolved model


@dataclass(frozen=True, slots=True)
class ResolvedJonesDtypes:
    """The resolved Jones-chain precision for one run.

    Parameters
    ----------
    accumulation_complex
        The dtype the chain product is composed in, and the one handed to
        every term's ``compute_jones_batch``: the ``accumulation`` precision.

    Notes
    -----
    The whole chain is composed in one dtype, because a chain whose factors
    carried different precisions would have to pick one at every matrix product
    anyway.  There are no per-term precision keys: of the removed ``jones.*``
    precision fields only ``beam`` was read, and the beam is now evaluated at
    the ``default`` precision.  The geometric phase ``K`` is applied outside the
    chain and is always ``complex128``.
    """

    accumulation_complex: Any


def _recorded_value_conventions(term_snapshots: Mapping[str, Any]) -> set[str]:
    """Return the ``value_convention`` labels the term snapshots carry."""
    conventions: set[str] = set()
    for snapshot in term_snapshots.values():
        if not isinstance(snapshot, Mapping):
            continue
        value = cast(Mapping[str, object], snapshot).get(VALUE_CONVENTION_SNAPSHOT_KEY)
        if value is not None:
            conventions.add(str(value))
    return conventions


@dataclass(frozen=True, slots=True)
class JonesProvenance:
    """Versioned explanation and fingerprint of one resolved Jones inventory.

    Parameters
    ----------
    enabled_terms
        For a non-empty optional-term record, everything that was actually
        applied: the composed chain in canonical order, including the three the
        solver always adds (``H``, ``C``, ``E``), followed by the
        baseline-dependent Hadamard terms.  The current empty optional-term
        inventory deliberately carries ``()`` and emits no Jones snapshot;
        always-present factors are fingerprinted by their owning receptor and
        beam records instead.  In a non-empty record, omitting ``M`` or ``Q``
        would falsely describe a smeared run as unsmeared.
    chain_order
        The composed **chain** only.  The two tuples differ exactly by the
        baseline terms: neither ``M``
        nor ``Q`` is a factor of any antenna's Jones matrix, so neither has a
        chain position, and recording one would be the category error the
        separate ABC exists to prevent.
    term_snapshots
        Term letter to its frozen, JSON-safe configuration snapshot, with the
        values as written.  Pure configuration: nothing filesystem-path-derived
        enters it, which is the ``RUN-005``/``RUN-006`` lesson applied to a new
        section.  A ``G``, ``B``, ``X``, ``D`` or ``M`` snapshot whose block
        carries a complex value also holds ``value_convention`` (see
        :attr:`value_convention`).
    mount_types
        Antenna number to resolved mount type, recorded because ``P``'s validity
        depends on it and because a record that explains a field rotation must
        say what the feeds were mounted on.
    jones_sha256
        SHA-256 over the canonical payload of the three fields above.
    """

    schema_version: str
    enabled_terms: tuple[str, ...]
    chain_order: tuple[str, ...]
    term_snapshots: Mapping[str, Any]
    mount_types: Mapping[int, str | None]
    jones_sha256: str

    def __post_init__(self) -> None:
        if self.schema_version != JONES_SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {JONES_SCHEMA_VERSION!r}")
        if not isinstance(self.jones_sha256, str) or len(self.jones_sha256) != 64:
            raise ValueError("jones_sha256 must be a 64-character hexadecimal SHA-256")
        object.__setattr__(
            self, "term_snapshots", MappingProxyType(dict(self.term_snapshots))
        )
        object.__setattr__(
            self, "mount_types", MappingProxyType(dict(self.mount_types))
        )
        expected = _compute_jones_sha256(
            enabled_terms=self.enabled_terms,
            chain_order=self.chain_order,
            term_snapshots=self.term_snapshots,
            mount_types=self.mount_types,
        )
        if self.jones_sha256 != expected:
            raise ValueError(
                "jones_sha256 does not match canonical Jones configuration content"
            )
        conventions = _recorded_value_conventions(self.term_snapshots)
        if len(conventions) > 1:
            raise ValueError(
                "term_snapshots record more than one value_convention: "
                f"{sorted(conventions)}"
            )

    @property
    def value_convention(self) -> str | None:
        """Return the ``jones.value_convention`` of this run's complex values.

        ``None`` when no governed term carried a complex value, which is also
        when the document could not set the field.  Derived from the term
        snapshots, which are what ``jones_sha256`` covers, so the record has one
        source for it.
        """
        return next(iter(_recorded_value_conventions(self.term_snapshots)), None)


@dataclass(frozen=True, slots=True)
class ResolvedJonesTerms:
    """The one canonical, frozen Jones-term inventory for a run.

    Parameters
    ----------
    chain_terms
        The configured per-antenna terms, in canonical chain order.  The three
        solver-owned terms (``H``, ``C``, ``E``) are deliberately not here; see
        the module docstring.
    baseline_terms
        The configured baseline-dependent Hadamard terms (``M``, ``Q``), in
        :data:`BASELINE_TERM_ORDER`.  They never enter ``chain_terms``: the
        solver evaluates them through
        :func:`~radiosim.core.jones.baseline_errors.evaluate_baseline_factors`
        and multiplies the results into the kernel's ``envelope`` argument and
        its ``(B, 2, 2)`` output.
    dtypes
        The resolved precisions.
    provenance
        The record and the fingerprint.
    """

    chain_terms: tuple[JonesTerm, ...] = ()
    baseline_terms: tuple[JonesBaselineTerm, ...] = ()
    dtypes: ResolvedJonesDtypes = field(
        default_factory=lambda: ResolvedJonesDtypes(accumulation_complex=np.complex128)
    )
    provenance: JonesProvenance = field(
        default_factory=lambda: _empty_jones_provenance()
    )

    def __post_init__(self) -> None:
        chain = tuple(self.chain_terms)
        if any(not isinstance(term, JonesTerm) for term in chain):
            raise TypeError("chain_terms must contain only JonesTerm values")
        if any(isinstance(term, JonesBaselineTerm) for term in chain):
            raise TypeError(
                "a JonesBaselineTerm cannot be a chain term; baseline-dependent "
                "effects multiply finished visibilities elementwise"
            )
        names = [term.name for term in chain]
        if len(set(names)) != len(names):
            raise ValueError("chain_terms must not repeat a term letter")
        expected = [letter for letter in CANONICAL_CHAIN_ORDER if letter in set(names)]
        if names != expected:
            raise ValueError(
                f"chain_terms must be in canonical order {tuple(expected)}, got "
                f"{tuple(names)}"
            )
        baseline = tuple(self.baseline_terms)
        if any(not isinstance(term, JonesBaselineTerm) for term in baseline):
            raise TypeError("baseline_terms must contain only JonesBaselineTerm values")
        baseline_names = [term.name for term in baseline]
        if len(set(baseline_names)) != len(baseline_names):
            raise ValueError("baseline_terms must not repeat a term letter")
        expected_baseline = [
            letter for letter in BASELINE_TERM_ORDER if letter in set(baseline_names)
        ]
        if baseline_names != expected_baseline:
            raise ValueError(
                f"baseline_terms must be in canonical order "
                f"{tuple(expected_baseline)}, got {tuple(baseline_names)}"
            )
        if type(self.dtypes) is not ResolvedJonesDtypes:
            raise TypeError("dtypes must be a ResolvedJonesDtypes")
        if type(self.provenance) is not JonesProvenance:
            raise TypeError("provenance must be a JonesProvenance")
        object.__setattr__(self, "chain_terms", chain)
        object.__setattr__(self, "baseline_terms", baseline)

    @property
    def is_empty(self) -> bool:
        """``True`` when this run configured no optional Jones or baseline term."""
        return not self.chain_terms and not self.baseline_terms

    @property
    def value_convention(self) -> str | None:
        """Return the recorded ``jones.value_convention``, or ``None``."""
        return self.provenance.value_convention

    @property
    def configured_letters(self) -> tuple[str, ...]:
        """Return the configured **chain** term letters, in canonical order.

        The baseline-dependent letters are not here, because they are not chain
        terms; they are :attr:`baseline_letters`.
        """
        return tuple(term.name for term in self.chain_terms)

    @property
    def baseline_letters(self) -> tuple[str, ...]:
        """Return the configured baseline-dependent letters, ``M`` before ``Q``."""
        return tuple(term.name for term in self.baseline_terms)

    def term(self, letter: str) -> JonesTerm | None:
        """Return the configured term with this letter, or ``None``."""
        for candidate in self.chain_terms:
            if candidate.name == letter:
                return candidate
        return None

    def to_snapshot(self) -> dict[str, Any]:
        """Return a fresh deterministic JSON-safe snapshot, or ``{}`` if empty.

        The empty return is load-bearing.  A run with no ``jones:`` section
        contributes **nothing** to ``scientific_sha256`` -- not an empty object,
        not a null, nothing -- so equivalent current runs with the empty
        optional-term inventory have no Jones snapshot distinction (invariant
        I1).  Always-present factors, including the canonical receptor
        convention, are fingerprinted elsewhere.  A section that is present
        but configures no term never reaches here: it is rejected as R2.
        """
        if not self.provenance.enabled_terms:
            return {}
        return {
            "schema_version": self.provenance.schema_version,
            "enabled_terms": list(self.provenance.enabled_terms),
            "chain_order": list(self.provenance.chain_order),
            "term_snapshots": json.loads(
                json.dumps(dict(self.provenance.term_snapshots))
            ),
            "mount_types": {
                str(number): value
                for number, value in sorted(self.provenance.mount_types.items())
            },
            "jones_sha256": self.provenance.jones_sha256,
        }


# ----------------------------------------------------------------- fingerprint


def _canonical_jones_fingerprint_payload(
    *,
    enabled_terms: Sequence[str],
    chain_order: Sequence[str],
    term_snapshots: Mapping[str, Any],
    mount_types: Mapping[int, str | None],
) -> dict[str, Any]:
    """Return the exact canonical Jones hash payload."""
    return {
        "schema_version": JONES_SCHEMA_VERSION,
        "enabled_terms": list(enabled_terms),
        "chain_order": list(chain_order),
        "term_snapshots": dict(term_snapshots),
        "mount_types": {
            str(number): value for number, value in sorted(mount_types.items())
        },
    }


def _compute_jones_sha256(
    *,
    enabled_terms: Sequence[str],
    chain_order: Sequence[str],
    term_snapshots: Mapping[str, Any],
    mount_types: Mapping[int, str | None],
) -> str:
    """Compute SHA-256 over the canonical UTF-8 JSON Jones payload.

    The same canonical-JSON convention used for ``receptor_sha256``:
    sorted keys, no whitespace, no NaN, UTF-8.  Two runs differing only in a
    Jones parameter produce different digests; two runs with ``jones:`` absent
    never reach a digest at all, because the snapshot is empty and nothing is
    hashed.
    """
    encoded = json.dumps(
        _canonical_jones_fingerprint_payload(
            enabled_terms=enabled_terms,
            chain_order=chain_order,
            term_snapshots=term_snapshots,
            mount_types=mount_types,
        ),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _empty_jones_provenance() -> JonesProvenance:
    """Return provenance for the current empty optional Jones/baseline inventory."""
    return JonesProvenance(
        schema_version=JONES_SCHEMA_VERSION,
        enabled_terms=(),
        chain_order=(),
        term_snapshots={},
        mount_types={},
        jones_sha256=_compute_jones_sha256(
            enabled_terms=(),
            chain_order=(),
            term_snapshots={},
            mount_types={},
        ),
    )


#: The empty optional-term inventory used when no ``jones:`` section exists.
#: Always-present beam/receptor/basis/geometric factors are outside this value.
EMPTY_JONES_TERMS: ResolvedJonesTerms = ResolvedJonesTerms()


# ---------------------------------------------------------- structural checking


def _validate_overrides(
    letter: str,
    entries: Sequence[Any],
    known_numbers: Sequence[int],
) -> dict[tuple[int, int], Any]:
    """Return the ``(antenna, feed)`` override map after stage-3 validation.

    Implements R4, R5 and R6 in that order for one term, so that a user with
    three mistakes in one block is told about the first one in reading order
    rather than in whatever order a dictionary happened to iterate.
    """
    known = set(known_numbers)
    shown = ", ".join(str(number) for number in sorted(known))
    resolved: dict[tuple[int, int], Any] = {}
    for entry in entries:
        number = int(entry.antenna)
        if number not in known:
            raise JonesAssignmentError(
                f"jones.{letter}.per_antenna references antenna number {number}, "
                f"which is not in the resolved instrument; known numbers are "
                f"{shown}."
            )
        feed = int(entry.feed)
        if feed not in (0, 1):
            raise InvalidJonesConfigError(
                f"jones.{letter}.per_antenna feed={feed} is invalid; feeds are "
                "indexed 0 and 1 in the antenna's own receptor basis."
            )
        if (number, feed) in resolved:
            raise InvalidJonesConfigError(
                f"jones.{letter}.per_antenna contains a duplicate entry for "
                f"antenna {number} feed {feed}; each (antenna, feed) may appear "
                "once."
            )
        resolved[(number, feed)] = entry
    return resolved


def _validate_antenna_overrides(
    letter: str,
    entries: Sequence[Any],
    known_numbers: Sequence[int],
) -> dict[int, Any]:
    """Return the per-antenna override map for a term with no feed index.

    ``X`` is the only such term: its parameter is the *relative* phase between
    an antenna's two feeds, so there is one entry per antenna and no feed to
    key on.  R4 is raised verbatim; the duplicate message is R5's
    sentence with the pair reduced to the key that exists, because naming a feed
    the configuration never wrote would be worse than adapting the wording.
    """
    known = set(known_numbers)
    shown = ", ".join(str(number) for number in sorted(known))
    resolved: dict[int, Any] = {}
    for entry in entries:
        number = int(entry.antenna)
        if number not in known:
            raise JonesAssignmentError(
                f"jones.{letter}.per_antenna references antenna number {number}, "
                f"which is not in the resolved instrument; known numbers are "
                f"{shown}."
            )
        if number in resolved:
            raise InvalidJonesConfigError(
                f"jones.{letter}.per_antenna contains a duplicate entry for "
                f"antenna {number}; each antenna may appear once."
            )
        resolved[number] = entry
    return resolved


def _reject_unsupported_mounts(mount_types: Mapping[int, str | None]) -> None:
    """Raise R12: an antenna's ``mount_type`` is outside the five modelled mounts.

    In canonical antenna order, so the first mistake a reader sees is the first
    one in the instrument, and whether or not a ``jones:`` section exists,
    because a ``phased`` mount must never become a silent ``fixed``.  An
    unspecified mount (``None``) is the ``fixed`` case and is never rejected.

    There is no longer an R15: a rotating mount needs no Jones term, because
    the receptor frame (``receptors.frame``, applied by the solver-owned ``P``)
    now decides how every scalar-beam antenna's feeds point on the sky.
    """
    for number in sorted(mount_types):
        mount = mount_types[number]
        if mount is None:
            continue
        if mount not in SUPPORTED_MOUNT_TYPES:
            raise UnsupportedMountTypeError(
                f"antenna {number} has mount_type={mount}, which the receptor "
                "frame does not model; supported mounts are "
                f"{', '.join(SUPPORTED_MOUNT_TYPES)}."
            )


def _reject_identity(letter: str) -> None:
    """Raise R7 for a term whose resolved parameters make it exactly ``I2``."""
    raise IdentityJonesTermError(
        f"jones.{letter} is configured with parameters that make it exactly the "
        "identity; a term that cannot change the visibilities must be removed "
        "rather than configured."
    )


# --------------------------------------------------------------------- G and B


def _resolve_gain_time_model(config: Any) -> ResolvedGainTimeModel:
    """Return the resolved ``s(t)`` for one ``jones.G`` block."""
    kind = config.kind
    if kind == "constant":
        return ResolvedGainTimeModel(kind="constant")
    if kind == "linear_drift":
        return ResolvedGainTimeModel(
            kind="linear_drift", rate_per_hour=float(config.rate_per_hour)
        )
    return ResolvedGainTimeModel(
        kind="sinusoidal",
        depth=float(config.depth),
        period_hours=float(config.period_hours),
        phase_rad=float(config.phase_rad),
    )


def _scatter_normals(
    seed: int, term: str, antenna_numbers: Sequence[int]
) -> tuple[np.ndarray, np.ndarray]:
    """Return the ``(n_antenna_rows, 2)`` static draws ``z0, z1`` of one term.

    Stream 0, index 0, addressed by antenna number and feed: the value of one
    antenna does not depend on which other antennas the run holds.
    """
    return standard_normal_pair(
        seed,
        term,
        stream=0,
        antenna=np.asarray(antenna_numbers, dtype=np.int64)[:, None],
        feed=np.arange(2, dtype=np.int64)[None, :],
        index=0,
    )


def _two_part_elapsed_hours(time_grid: ObservationTimeGrid) -> np.ndarray:
    """Return ``t - t0`` in hours at every grid sample, from the two-part UTC JD.

    ``(jd1 - jd1_0) + (jd2 - jd2_0)``: both differences are of numbers held to
    full float64 precision, so the result keeps the grid's own resolution
    instead of the 0.6 microsecond spacing of a one-part MJD near 60000.  Read
    from ``utc_jd1``/``utc_jd2`` directly, so a grid built from correctly
    rounded two-part dates passes them through unchanged.
    """
    first = np.asarray(time_grid.utc_jd1, dtype=np.float64).reshape(-1)
    second = np.asarray(time_grid.utc_jd2, dtype=np.float64).reshape(-1)
    return ((first - first[0]) + (second - second[0])) * 24.0


def _resolve_gain_term(
    config: GainTermConfig,
    *,
    antenna_numbers: Sequence[int],
    overrides: Mapping[tuple[int, int], Any],
    reference_time_mjd: float,
    pointing_elevation_deg: float,
    times_mjd: np.ndarray | None = None,
    frequencies_hz: np.ndarray | None = None,
    elapsed_hours: np.ndarray | None = None,
) -> GainJones:
    """Build the ``G`` term from a validated ``jones.G`` block."""
    amplitude_draws = phase_draws = None
    if config.scatter is not None:
        amplitude_draws, phase_draws = _scatter_normals(
            config.scatter.seed, "G", antenna_numbers
        )
    base = np.empty((len(antenna_numbers), 2), dtype=np.complex128)
    amplitudes = np.empty((len(antenna_numbers), 2), dtype=np.float64)
    feed_time_models: dict[tuple[int, int], ResolvedGainTimeModel] = {}
    for row, number in enumerate(antenna_numbers):
        for feed in (0, 1):
            override = overrides.get((number, feed))
            amplitude = config.amplitude_error
            phase = config.phase_error_rad
            if override is not None:
                if override.amplitude_error is not None:
                    amplitude = override.amplitude_error
                if override.phase_error_rad is not None:
                    phase = override.phase_error_rad
                if override.time_model is not None:
                    feed_time_models[(row, feed)] = _resolve_gain_time_model(
                        override.time_model
                    )
            if config.scatter is not None:
                assert amplitude_draws is not None and phase_draws is not None
                amplitude = float(amplitude) + config.scatter.amplitude_sigma * float(
                    amplitude_draws[row, feed]
                )
                phase = float(phase) + config.scatter.phase_sigma_rad * float(
                    phase_draws[row, feed]
                )
            amplitudes[row, feed] = 1.0 + float(amplitude)
            base[row, feed] = (1.0 + float(amplitude)) * np.exp(1j * float(phase))

    elevation_gain = 1.0
    if config.elevation_curve is not None:
        elevation_gain = 0.0
        for order, coefficient in enumerate(config.elevation_curve):
            elevation_gain += float(coefficient) * pointing_elevation_deg**order
        if not math.isfinite(elevation_gain):
            raise InvalidJonesConfigError(
                "jones.G.elevation_curve evaluates to a non-finite gain at the "
                f"pointing elevation {pointing_elevation_deg} deg; reduce the "
                "polynomial order or rescale the coefficients."
            )

    fluctuation = None
    if config.fluctuation is not None:
        block = config.fluctuation
        fluctuation = ResolvedGainFluctuation(
            process=UnitProcess(
                kind=block.kind,
                correlation_time_s=float(block.correlation_time_hours)
                * _SECONDS_PER_HOUR,
                seed=block.seed,
                term="G",
                stream=1,
                sampling=block.sampling,
            ),
            amplitude_sigma=float(block.amplitude_sigma),
            phase_sigma_rad=float(block.phase_sigma_rad),
            antenna_numbers=tuple(int(number) for number in antenna_numbers),
        )

    table = None
    if config.table is not None:
        block = config.table
        try:
            table = read_gain_table(
                file_format=block.format,
                path=block.path,
                value_convention=block.value_convention,
                feed_jones=block.feed_jones,
                time_interpolation=block.time_interpolation,
                frequency_interpolation=block.frequency_interpolation,
                complex_interpolation=block.complex_interpolation,
                unused_antennas=block.unused_antennas,
                antenna_numbers=antenna_numbers,
                run_times_mjd=np.asarray(
                    [reference_time_mjd] if times_mjd is None else times_mjd
                ),
            )
        except GainTableError as exc:
            if exc.code == "gain_table_identity":
                raise IdentityJonesTermError(str(exc)) from exc
            raise InvalidJonesConfigError(str(exc)) from exc

    time_model = _resolve_gain_time_model(config.time_model)
    try:
        term = GainJones(
            base_gains=base,
            time_model=time_model,
            reference_time_mjd=reference_time_mjd,
            elevation_gain=elevation_gain,
            feed_time_models=feed_time_models or None,
            fluctuation=fluctuation,
            table=table,
            times_mjd=times_mjd,
            frequencies_hz=frequencies_hz,
            elapsed_hours=elapsed_hours,
        )
    except GainTableError as exc:
        raise InvalidJonesConfigError(str(exc)) from exc
    _reject_gain_sign_crossing(
        term,
        amplitudes=amplitudes,
        time_model=time_model,
        feed_time_models=feed_time_models,
        elevation_gain=elevation_gain,
        antenna_numbers=antenna_numbers,
        elapsed_hours=elapsed_hours,
        times_mjd=times_mjd,
        scattered=config.scatter is not None,
    )
    return term


def _reject_gain_sign_crossing(
    term: GainJones,
    *,
    amplitudes: np.ndarray,
    time_model: ResolvedGainTimeModel,
    feed_time_models: Mapping[tuple[int, int], ResolvedGainTimeModel],
    elevation_gain: float,
    antenna_numbers: Sequence[int],
    elapsed_hours: np.ndarray | None,
    times_mjd: np.ndarray | None,
    scattered: bool,
) -> None:
    """Refuse a real ``G`` amplitude factor at or below zero.

    Every real factor of ``g_pf`` is an amplitude: ``1 + a_pf`` (after any
    scatter draw), ``s_pf(t)`` over the whole run span, ``g_el``, and the
    fluctuation's ``1 + sigma_a u_a(t)`` at every run sample.  A factor that is
    zero is a dead antenna, and one below zero is a phase of ``pi`` written as an
    amplitude: on a cross baseline it flips the visibility's sign while the
    autocorrelation, which sees ``|g|^2``, shows nothing.  A phase belongs in
    ``phase_error_rad``.  The time models are checked on the continuous
    interval from the first to the last sample, because a gain that passes
    through zero between two integrations crosses zero all the same.
    """
    for row, feed in zip(*np.nonzero(amplitudes <= 0.0), strict=True):
        number = int(antenna_numbers[int(row)])
        cause = (
            "after its jones.G.scatter draw; lower amplitude_sigma or change the seed"
            if scattered
            else "write a sign as phase_error_rad = pi"
        )
        raise InvalidJonesConfigError(
            f"jones.G gives antenna {number} feed {int(feed)} the amplitude "
            f"factor 1 + amplitude_error = {float(amplitudes[row, feed])!r} <= 0 "
            f"{cause}; a gain amplitude must be positive."
        )
    if elevation_gain <= 0.0:
        raise InvalidJonesConfigError(
            f"jones.G.elevation_curve evaluates to {elevation_gain!r} <= 0 at the "
            "pointing elevation; a gain amplitude must be positive."
        )
    last = 0.0 if elapsed_hours is None else float(np.max(elapsed_hours))
    models: list[tuple[str, ResolvedGainTimeModel]] = []
    every_feed_overridden = len(feed_time_models) == amplitudes.size
    if not every_feed_overridden:
        models.append(("jones.G.time_model", time_model))
    for (row, feed), model in sorted(feed_time_models.items()):
        number = int(antenna_numbers[row])
        models.append((f"the time_model of antenna {number} feed {feed}", model))
    for label, model in models:
        lowest = model.minimum(0.0, last)
        if lowest <= 0.0:
            raise InvalidJonesConfigError(
                f"{label} ({model.kind}) reaches s(t) = {lowest!r} <= 0 between "
                f"the first sample and {last!r} h after it; the gain would pass "
                "through zero and change sign. Bound the drift or the depth so "
                "s(t) stays positive over the run."
            )
    grid = term.fluctuation_amplitude_grid
    if grid is not None and bool(np.any(grid <= 0.0)):
        row, feed, index = (int(value) for value in np.argwhere(grid <= 0.0)[0])
        when = "" if times_mjd is None else f" at MJD {float(times_mjd[index])!r}"
        raise InvalidJonesConfigError(
            f"jones.G.fluctuation gives antenna {int(antenna_numbers[row])} feed "
            f"{feed} the amplitude factor 1 + amplitude_sigma * u = "
            f"{float(grid[row, feed, index])!r} <= 0{when}; lower amplitude_sigma "
            "or change the seed."
        )


def _resolve_bandpass_response(
    model: Any,
    *,
    frequencies_hz: np.ndarray,
) -> BandpassResponse:
    """Return one resolved feed response, applying the derived defaults."""
    from radiosim.io.jones_config import as_complex

    if model.kind == "polynomial":
        low = float(frequencies_hz[0])
        high = float(frequencies_hz[-1])
        reference = model.reference_frequency_hz
        if reference is None:
            reference = 0.5 * (low + high)
        scale = model.scale_frequency_hz
        if scale is None:
            scale = 0.5 * (high - low)
            if scale <= 0.0:
                raise InvalidJonesConfigError(
                    "jones.B polynomial scale_frequency_hz defaults to the "
                    "half-bandwidth, which is zero for a single-channel "
                    "observation; set jones.B.model.scale_frequency_hz "
                    "explicitly."
                )
        return PolynomialBandpassResponse(
            coefficients=tuple(as_complex(value) for value in model.coefficients),
            reference_frequency_hz=float(reference),
            scale_frequency_hz=float(scale),
        )
    return TabulatedBandpassResponse(
        node_frequencies_hz=tuple(float(node) for node in model.node_frequencies_hz),
        gains=tuple(as_complex(value) for value in model.gains),
    )


def _reject_uncovered_bandpass(model: Any, frequencies_hz: np.ndarray) -> None:
    """Raise R11 when a tabulated model does not span every observed channel."""
    if model.kind != "tabulated":
        return
    low = float(model.node_frequencies_hz[0])
    high = float(model.node_frequencies_hz[-1])
    observed_low = float(frequencies_hz[0])
    observed_high = float(frequencies_hz[-1])
    if low <= observed_low and observed_high <= high:
        return
    raise InvalidJonesConfigError(
        f"jones.B tabulated nodes span {low}-{high} Hz but the observation "
        f"covers {observed_low}-{observed_high} Hz; RadioSim does not "
        "extrapolate a bandpass."
    )


def _resolve_bandpass_term(
    config: BandpassTermConfig,
    *,
    antenna_numbers: Sequence[int],
    overrides: Mapping[tuple[int, int], Any],
    frequencies_hz: np.ndarray,
) -> BandpassJones:
    """Build the ``B`` term from a validated ``jones.B`` block."""
    default_response = _resolve_bandpass_response(
        config.model, frequencies_hz=frequencies_hz
    )
    responses: list[tuple[BandpassResponse, BandpassResponse]] = []
    for number in antenna_numbers:
        pair: list[BandpassResponse] = []
        for feed in (0, 1):
            override = overrides.get((number, feed))
            if override is None:
                pair.append(default_response)
            else:
                pair.append(
                    _resolve_bandpass_response(
                        override.model, frequencies_hz=frequencies_hz
                    )
                )
        responses.append((pair[0], pair[1]))
    if config.scatter is not None:
        responses = _scattered_bandpass_responses(
            config.scatter, responses, antenna_numbers=antenna_numbers
        )
    return BandpassJones(responses=tuple(responses), frequencies_hz=frequencies_hz)


def _scattered_bandpass_responses(
    scatter: Any,
    responses: Sequence[tuple[BandpassResponse, BandpassResponse]],
    *,
    antenna_numbers: Sequence[int],
) -> list[tuple[BandpassResponse, BandpassResponse]]:
    """Wrap every feed's response in its drawn perturbation polynomial.

    Coefficient ``k`` of antenna ``p`` feed ``f`` is drawn at stream 0, index
    ``k``: ``complex`` uses ``sigma_k (z0 + i z1) / sqrt(2)``, ``real`` uses
    ``sigma_k z0``.
    """
    sigmas = np.asarray(scatter.coefficient_sigmas, dtype=np.float64)
    z0, z1 = standard_normal_pair(
        scatter.seed,
        "B",
        stream=0,
        antenna=np.asarray(antenna_numbers, dtype=np.int64)[:, None, None],
        feed=np.arange(2, dtype=np.int64)[None, :, None],
        index=np.arange(sigmas.size, dtype=np.int64)[None, None, :],
    )
    if scatter.draw == "complex":
        coefficients = sigmas * (z0 + 1j * z1) / math.sqrt(2.0)
    else:
        coefficients = sigmas * z0 + 0.0j
    out: list[tuple[BandpassResponse, BandpassResponse]] = []
    for row, pair in enumerate(responses):
        wrapped = tuple(
            ScatteredBandpassResponse(
                base=pair[feed],
                coefficients=tuple(complex(value) for value in coefficients[row, feed]),
                reference_frequency_hz=float(scatter.reference_frequency_hz),
                scale_frequency_hz=float(scatter.scale_frequency_hz),
            )
            for feed in (0, 1)
        )
        out.append((wrapped[0], wrapped[1]))
    return out


# --------------------------------------------------------------- Rc, Kd, X, D


def _reject_reflection_amplitude(amplitude: float) -> None:
    """Raise R8 for a reflection amplitude outside ``0 < |A| < 1``.

    Zero is rejected here rather than left to the identity check, because
    the physical range is ``0 < |A| < 1``: a reflection of zero
    amplitude is not a reflection, and a message that says so is more useful
    than the generic identity one.
    """
    if 0.0 < abs(amplitude) < 1.0:
        return
    raise InvalidJonesConfigError(
        f"jones.Rc.amplitude={amplitude} must satisfy 0 < |A| < 1; a reflection "
        "cannot return more power than it receives."
    )


def _resolve_cable_reflection_term(
    config: CableReflectionTermConfig,
    *,
    antenna_numbers: Sequence[int],
    overrides: Mapping[tuple[int, int], Any],
) -> CableReflectionJones:
    """Build the ``Rc`` term from a validated ``jones.Rc`` block."""
    rows = len(antenna_numbers)
    amplitudes = np.empty((rows, 2), dtype=np.float64)
    delays = np.empty((rows, 2), dtype=np.float64)
    phases = np.empty((rows, 2), dtype=np.float64)
    for row, number in enumerate(antenna_numbers):
        for feed in (0, 1):
            override = overrides.get((number, feed))
            amplitude = config.amplitude
            delay = config.cable_delay_s
            phase = config.phase_rad
            if override is not None:
                if override.amplitude is not None:
                    amplitude = override.amplitude
                if override.cable_delay_s is not None:
                    delay = override.cable_delay_s
                if override.phase_rad is not None:
                    phase = override.phase_rad
            amplitudes[row, feed] = float(amplitude)
            delays[row, feed] = float(delay)
            phases[row, feed] = float(phase)
    return CableReflectionJones(
        amplitudes=amplitudes, cable_delays_s=delays, phases_rad=phases
    )


def _resolve_delay_term(
    config: DelayTermConfig,
    *,
    antenna_numbers: Sequence[int],
    overrides: Mapping[tuple[int, int], Any],
) -> DelayJones:
    """Build the ``Kd`` term from a validated ``jones.Kd`` block."""
    delays = np.empty((len(antenna_numbers), 2), dtype=np.float64)
    for row, number in enumerate(antenna_numbers):
        for feed in (0, 1):
            override = overrides.get((number, feed))
            delay = config.delay_s if override is None else override.delay_s
            delays[row, feed] = float(delay)
    if config.scatter is not None:
        # Stream 0, index 0, ``z0``: tau -> tau + sigma * z0, per antenna number.
        draws, _ = _scatter_normals(config.scatter.seed, "Kd", antenna_numbers)
        delays = delays + float(config.scatter.delay_sigma_s) * draws
    return DelayJones(
        delays_s=delays,
        reference_frequency_hz=float(config.reference_frequency_hz),
    )


def _resolve_crosshand_term(
    config: CrosshandTermConfig,
    *,
    antenna_numbers: Sequence[int],
    overrides: Mapping[int, Any],
) -> CrosshandJones:
    """Build the ``X`` term from a validated ``jones.X`` block."""
    rows = len(antenna_numbers)
    phases = np.empty(rows, dtype=np.float64)
    delays = np.empty(rows, dtype=np.float64)
    for row, number in enumerate(antenna_numbers):
        override = overrides.get(number)
        phase = config.phase_rad
        delay = config.delay_s
        if override is not None:
            if override.phase_rad is not None:
                phase = override.phase_rad
            if override.delay_s is not None:
                delay = override.delay_s
        phases[row] = float(phase)
        delays[row] = float(delay)
    return CrosshandJones(
        phases_rad=phases,
        delays_s=delays,
        reference_frequency_hz=float(config.reference_frequency_hz),
    )


def _leakage_normalization(
    model: Any,
    *,
    frequencies_hz: np.ndarray,
) -> tuple[float, float]:
    """Return the resolved ``(nu_ref, nu_scale)`` for a polynomial leakage.

    The same band-centre and half-bandwidth defaults ``B`` uses, and the same
    refusal to invent a scale a single-channel observation does not have: a
    normalization silently substituted would make one document mean different
    things at different bandwidths.
    """
    low = float(frequencies_hz[0])
    high = float(frequencies_hz[-1])
    reference = model.reference_frequency_hz
    if reference is None:
        reference = 0.5 * (low + high)
    scale = model.scale_frequency_hz
    if scale is None:
        scale = 0.5 * (high - low)
        if scale <= 0.0:
            raise InvalidJonesConfigError(
                "jones.D frequency_polynomial scale_frequency_hz defaults to the "
                "half-bandwidth, which is zero for a single-channel observation; "
                "set jones.D.d_terms.scale_frequency_hz explicitly."
            )
    return float(reference), float(scale)


def _resolve_leakage_coefficient(
    model: Any,
    *,
    feed: int,
    frequencies_hz: np.ndarray,
) -> LeakageCoefficient:
    """Return one feed's resolved ``d(nu)`` from either leakage model shape.

    ``model`` is either the array-wide two-feed block -- which names ``d0``/``d1``
    or ``coefficients0``/``coefficients1`` -- or a per-feed override block, which
    names ``d`` or ``coefficients``.  The two shapes differ only in whether the
    feed is chosen here or was chosen by the override's key, so one function
    resolves both and there is exactly one place a leakage number is made.
    """
    from radiosim.io.jones_config import as_complex

    if model.kind == "explicit":
        if hasattr(model, "d"):
            value = as_complex(model.d)
        else:
            value = as_complex(model.d0 if feed == 0 else model.d1)
        return LeakageCoefficient(coefficients=(value,))
    if model.kind == "ixr":
        # Feed 0 carries ``|d| e^{i phi}`` and feed 1 its conjugate, so that an
        # antenna whose two feeds share one ``ixr`` specification has the
        # Hermitian ``D = [[1, d], [d^*, 1]]`` and therefore *realizes* the
        # configured Carozzi & Woan IXR.  The same rule applies to a per-feed
        # override, keyed by the feed it names; R18 rejects an antenna whose
        # two feeds do not share one specification.
        return LeakageCoefficient(
            coefficients=(
                leakage_pair_from_ixr_db(model.ixr_db, model.phase_rad)[feed],
            )
        )
    if hasattr(model, "coefficients"):
        written = model.coefficients
    else:
        written = model.coefficients0 if feed == 0 else model.coefficients1
    reference, scale = _leakage_normalization(model, frequencies_hz=frequencies_hz)
    return LeakageCoefficient(
        coefficients=tuple(as_complex(value) for value in written),
        reference_frequency_hz=reference,
        scale_frequency_hz=scale,
    )


def _ixr_specification(model: Any) -> tuple[float, float] | None:
    """Return ``(ixr_db, phase_rad)`` for an ``ixr`` leakage model, else ``None``."""
    if model.kind != "ixr":
        return None
    return float(model.ixr_db), float(model.phase_rad)


def _reject_split_ixr_leakage(
    config: LeakageTermConfig,
    *,
    antenna_numbers: Sequence[int],
    overrides: Mapping[tuple[int, int], Any],
) -> None:
    """Raise R18 when an antenna's two feeds do not share one ``ixr`` model.

    The intrinsic cross-polarization ratio is a property of an antenna's whole
    ``2x2`` ``D`` (Carozzi & Woan 2011: it is read from the matrix's singular
    values), not of one feed.  ``kind: ixr`` realizes the configured value
    exactly only when *both* feeds of the antenna come from the same
    ``(ixr_db, phase_rad)``, which makes ``D`` Hermitian.  An antenna that
    mixed an ``ixr`` feed with an explicit, polynomial, or differently
    configured ``ixr`` feed would silently realize some other IXR, so it is
    refused instead; ``kind: explicit`` is the way to write arbitrary
    per-feed leakages.
    """
    default = _ixr_specification(config.d_terms)
    for number in antenna_numbers:
        specifications: list[tuple[float, float] | None] = []
        for feed in (0, 1):
            override = overrides.get((number, feed))
            if override is None:
                specifications.append(default)
            else:
                specifications.append(_ixr_specification(override.d_term))
        if all(item is None for item in specifications):
            continue
        if specifications[0] == specifications[1]:
            continue
        raise InvalidJonesConfigError(
            f"jones.D gives antenna {number} an 'ixr' leakage on one feed but a "
            "different leakage on the other; the intrinsic cross-polarization "
            "ratio is a property of the antenna's whole D matrix, so both feeds "
            "must come from the same ixr_db and phase_rad. Override both feeds "
            "with the same 'ixr' block, or use kind: explicit for per-feed "
            "leakages."
        )


def _resolve_leakage_term(
    config: LeakageTermConfig,
    *,
    antenna_numbers: Sequence[int],
    overrides: Mapping[tuple[int, int], Any],
    frequencies_hz: np.ndarray,
) -> PolarizationLeakageJones:
    """Build the ``D`` term from a validated ``jones.D`` block."""
    defaults = tuple(
        _resolve_leakage_coefficient(
            config.d_terms, feed=feed, frequencies_hz=frequencies_hz
        )
        for feed in (0, 1)
    )
    resolved: list[tuple[LeakageCoefficient, LeakageCoefficient]] = []
    for number in antenna_numbers:
        pair: list[LeakageCoefficient] = []
        for feed in (0, 1):
            override = overrides.get((number, feed))
            if override is None:
                pair.append(defaults[feed])
            else:
                pair.append(
                    _resolve_leakage_coefficient(
                        override.d_term, feed=feed, frequencies_hz=frequencies_hz
                    )
                )
        resolved.append((pair[0], pair[1]))
    return PolarizationLeakageJones(d_terms=tuple(resolved))


# ------------------------------------------------------------------- T and Z


def _reject_negative_opacity(opacity: float) -> None:
    """Raise R10 for a negative zenith opacity.

    Zero is accepted: a transparent atmosphere with a real excess path is a
    perfectly good ``T``, and it is the case in which the term is unitary.  What
    is refused is the value that would *amplify*, and the message says so.
    """
    if opacity >= 0.0:
        return
    raise InvalidJonesConfigError(
        f"jones.T.opacity.zenith_opacity={opacity} must be non-negative; a "
        "negative opacity would amplify."
    )


def _reject_negative_tec(vertical_tec_tecu: float) -> None:
    """Raise R9 for a negative vertical electron column."""
    if vertical_tec_tecu >= 0.0:
        return
    raise InvalidJonesConfigError(
        f"jones.Z.tec.vertical_tec_tecu={vertical_tec_tecu} must be non-negative."
    )


def _antenna_ellipsoidal_heights_m(instrument: ResolvedInstrument) -> np.ndarray:
    """Return each antenna's own WGS84 ellipsoidal height, in metres.

    The antenna's ENU offset is carried to geocentric coordinates through the
    reference position's WGS84 East-North-Up frame (the frame the resolved
    offsets are expressed in), and the height read back by the closed-form WGS84
    conversion.  The site height plus the Up offset is not this: the
    tangent plane leaves the ellipsoid by ``d^2 / (2 R)``, 7.8 m at 10 km.
    """
    location = instrument.location
    latitude = math.radians(float(location.latitude_deg))
    longitude = math.radians(float(location.longitude_deg))
    east = np.array([-math.sin(longitude), math.cos(longitude), 0.0])
    north = np.array(
        [
            -math.sin(latitude) * math.cos(longitude),
            -math.sin(latitude) * math.sin(longitude),
            math.cos(latitude),
        ]
    )
    up = np.array(
        [
            math.cos(latitude) * math.cos(longitude),
            math.cos(latitude) * math.sin(longitude),
            math.sin(latitude),
        ]
    )
    reference = np.asarray(location.itrs_xyz_m, dtype=np.float64)
    offsets = np.array(
        [antenna.position_enu_m for antenna in instrument.antennas], dtype=np.float64
    )
    geocentric = reference + offsets @ np.vstack((east, north, up))
    return wgs84_ellipsoidal_height_m(geocentric)


def _resolve_antenna_geometry(
    letter: str,
    config: TroposphereTermConfig | IonosphereTermConfig,
    instrument: ResolvedInstrument,
) -> tuple[AntennaLocalFrames | None, SharedArrayGeometry | None]:
    """Return ``(local_frames, shared_geometry)`` of a propagation block.

    One of the two is set: the antennas' own frames for ``per_antenna``, or the
    shared geometry with the error the document accepts for ``array_reference``.
    """
    location = instrument.location
    site: dict[str, Any] = {
        "latitude_deg": float(location.latitude_deg),
        "longitude_deg": float(location.longitude_deg),
        "height_m": float(location.height_m),
        "positions_enu_m": [antenna.position_enu_m for antenna in instrument.antennas],
    }
    if config.antenna_geometry == "per_antenna":
        return AntennaLocalFrames.from_site(**site), None
    assert config.array_reference_tolerance is not None
    return None, SharedArrayGeometry.from_site(
        document_path=f"jones.{letter}",
        antenna_names=[str(antenna.id.name) for antenna in instrument.antennas],
        tolerances=config.array_reference_tolerance.model_dump(exclude_none=True),
        **site,
    )


def _resolve_troposphere_term(
    config: TroposphereTermConfig,
    *,
    instrument: ResolvedInstrument,
    frequencies_hz: np.ndarray,
) -> TroposphereJones:
    """Build the ``T`` term from a validated ``jones.T`` block.

    Heights: each antenna's own ellipsoidal height (not the site height plus
    its Up offset), and, where a height above mean sea level is read, that
    height minus the configured geoid undulation.  Meteorology: the configured
    surface values hold at the reference position and are carried to each
    antenna by the lapse rate and the barometric formula, so an antenna 100 m
    above the reference sees about 12 hPa less pressure and a zenith
    hydrostatic delay about 27 mm shorter.
    """
    latitude_deg = float(instrument.location.latitude_deg)
    local_frames, shared_geometry = _resolve_antenna_geometry("T", config, instrument)
    own_frames = local_frames
    if shared_geometry is not None:
        own_frames = shared_geometry.frames
    assert own_frames is not None
    own_latitudes_deg = [
        math.degrees(float(value)) for value in own_frames.latitudes_rad
    ]
    ellipsoidal_m = _antenna_ellipsoidal_heights_m(instrument)
    rises_m = ellipsoidal_m - float(instrument.location.height_m)
    orthometric_m = (
        None
        if config.geoid_undulation_m is None
        else ellipsoidal_m - float(config.geoid_undulation_m)
    )
    meteorology = None
    if config.surface_meteorology is not None:
        weather = config.surface_meteorology
        try:
            meteorology = antenna_surface_meteorology(
                pressure_hpa=float(weather.pressure_hpa),
                temperature_k=float(weather.temperature_k),
                relative_humidity_percent=float(weather.relative_humidity_percent),
                saturation_vapour_pressure=weather.saturation_vapour_pressure,
                temperature_lapse_rate_k_per_km=float(
                    weather.temperature_lapse_rate_k_per_km
                ),
                heights_above_reference_m=rises_m,
            )
        except ValueError as error:
            raise InvalidJonesConfigError(
                f"jones.T.surface_meteorology: {error}"
            ) from error
    delay_config = config.zenith_delay
    if delay_config.kind == "explicit":
        hydrostatic = np.full(
            ellipsoidal_m.shape,
            float(delay_config.zenith_hydrostatic_delay_m),
            dtype=np.float64,
        )
        own_hydrostatic = hydrostatic
        wet = np.full(
            ellipsoidal_m.shape,
            float(delay_config.zenith_wet_delay_m),
            dtype=np.float64,
        )
    else:
        assert meteorology is not None and orthometric_m is not None

        def saastamoinen(latitudes_deg: Sequence[float]) -> np.ndarray:
            return np.array(
                [
                    saastamoinen_zenith_hydrostatic_delay_m(
                        surface_pressure_hpa=float(pressure),
                        latitude_deg=antenna_latitude,
                        height_m=float(height),
                    )
                    for pressure, height, antenna_latitude in zip(
                        meteorology.total_pressure_hpa,
                        orthometric_m,
                        latitudes_deg,
                        strict=True,
                    )
                ],
                dtype=np.float64,
            )

        own_hydrostatic = saastamoinen(own_latitudes_deg)
        hydrostatic = (
            own_hydrostatic
            if shared_geometry is None
            else saastamoinen([latitude_deg] * len(instrument.antennas))
        )
        if delay_config.wet_model == "explicit":
            assert delay_config.zenith_wet_delay_m is not None
            wet = np.full(
                ellipsoidal_m.shape,
                float(delay_config.zenith_wet_delay_m),
                dtype=np.float64,
            )
        else:
            wet = np.array(
                [
                    saastamoinen_zenith_wet_delay_m(
                        temperature_k=float(temperature),
                        vapour_pressure_hpa=float(vapour),
                    )
                    for temperature, vapour in zip(
                        meteorology.temperature_k,
                        meteorology.vapour_pressure_hpa,
                        strict=True,
                    )
                ],
                dtype=np.float64,
            )
    opacity: ZenithOpacityTable | None = None
    opacity_config = config.opacity
    if opacity_config is not None and opacity_config.model == "per_channel":
        values = np.asarray(opacity_config.zenith_opacity, dtype=np.float64)
        if values.size != frequencies_hz.size:
            raise InvalidJonesConfigError(
                f"jones.T.opacity.zenith_opacity has {values.size} values for "
                f"{frequencies_hz.size} channels; give one per channel."
            )
        zeros = np.zeros((ellipsoidal_m.size, frequencies_hz.size), dtype=np.float64)
        repeated = np.broadcast_to(values, zeros.shape)
        is_hydrostatic = opacity_config.mapping_component == "hydrostatic"
        opacity = ZenithOpacityTable(
            model="per_channel",
            frequencies_hz=frequencies_hz,
            hydrostatic=repeated if is_hydrostatic else zeros,
            wet=zeros if is_hydrostatic else repeated,
        )
    elif opacity_config is not None:
        assert meteorology is not None and orthometric_m is not None
        try:
            opacity = itu_r_p676_zenith_opacity_table(
                meteorology=meteorology,
                orthometric_heights_m=orthometric_m,
                frequencies_hz=frequencies_hz,
                water_vapour=opacity_config.water_vapour,
                integrated_water_vapour_kg_per_m2=(
                    opacity_config.integrated_water_vapour_kg_per_m2
                ),
            )
        except ValueError as error:
            raise InvalidJonesConfigError(str(error)) from error
    return TroposphereJones(
        zenith_hydrostatic_delay_m=hydrostatic,
        zenith_wet_delay_m=wet,
        mapping_function=config.mapping_function,
        latitude_deg=latitude_deg,
        orthometric_heights_m=orthometric_m,
        opacity=opacity,
        minimum_elevation_deg=float(config.minimum_elevation_deg),
        local_frames=local_frames,
        shared_geometry=shared_geometry,
        own_zenith_hydrostatic_delay_m=own_hydrostatic,
    )


def _resolve_screen_drift(config: Any) -> ResolvedFrozenFlow | None:
    """Return the resolved frozen-flow drift of a ``jones.Z`` screen, or ``None``."""
    if config is None:
        return None
    velocity = config.velocity
    if velocity.kind == "east_north":
        east, north = float(velocity.east_m_per_s), float(velocity.north_m_per_s)
    else:
        east, north = screen_velocity_east_north(
            speed_m_per_s=float(velocity.speed_m_per_s),
            azimuth_deg=float(velocity.azimuth_deg),
            azimuth_names=velocity.azimuth_names,
        )
    return ResolvedFrozenFlow(
        velocity_east_m_per_s=east,
        velocity_north_m_per_s=north,
        reference_epoch_utc=str(config.reference_epoch_utc),
    )


def _resolve_turbulent_tec_model(config: Any) -> ResolvedTurbulentTecModel:
    """Return the resolved ``turbulent`` screen of a ``jones.Z`` block."""
    strength = config.strength
    if strength.kind == "r0":
        amplitude = tec_structure_amplitude(
            "r0",
            length_m=float(strength.r0_m),
            reference_frequency_hz=float(strength.reference_frequency_hz),
        )
    elif strength.kind == "diffractive_scale":
        amplitude = tec_structure_amplitude(
            "diffractive_scale",
            length_m=float(strength.diffractive_scale_m),
            reference_frequency_hz=float(strength.reference_frequency_hz),
        )
    else:
        amplitude = tec_structure_amplitude(
            "differential_tec_rms",
            length_m=float(strength.separation_m),
            rms_tecu=float(strength.rms_tecu),
        )
    outer = config.outer_scale
    length_m = float(
        outer.outer_scale_m if outer.kind == "von_karman" else outer.largest_scale_m
    )
    try:
        screen = TurbulentScreen(
            amplitude=amplitude,
            outer_scale=outer.kind,
            length_m=length_m,
            seed=int(config.seed),
        )
    except ValueError as exc:
        raise InvalidJonesConfigError(f"jones.Z.tec.outer_scale: {exc}") from exc
    return ResolvedTurbulentTecModel(
        vertical_tec_tecu=float(config.vertical_tec_tecu),
        screen=screen,
        screen_plane=config.screen_plane,
        drift=_resolve_screen_drift(config.drift),
        strength=strength.model_dump(mode="json"),
    )


def _resolve_ionex_tec_model(
    config: Any,
    *,
    instrument: ResolvedInstrument,
    run_times_mjd: np.ndarray,
) -> ResolvedIonexTecModel:
    """Return the resolved ``ionex`` maps of a ``jones.Z`` block.

    Refuses a file this reader cannot use, a map with a negative column (R9),
    and a run that reaches outside the file's epochs.
    """
    try:
        ionex = read_ionex(config.file)
    except (OSError, IonexFormatError) as exc:
        raise InvalidJonesConfigError(f"jones.Z.tec.file: {exc}") from exc
    finite = ionex.tec_tecu[np.isfinite(ionex.tec_tecu)]
    if finite.size and float(np.min(finite)) < 0.0:
        raise InvalidJonesConfigError(
            f"jones.Z.tec.file: the IONEX maps hold a negative column "
            f"({float(np.min(finite))} TECU); a vertical electron column must be "
            "non-negative."
        )
    first, last = float(ionex.epochs_mjd[0]), float(ionex.epochs_mjd[-1])
    tolerance_days = 1e-6 / 86400.0
    if (
        float(np.min(run_times_mjd)) < first - tolerance_days
        or float(np.max(run_times_mjd)) > last + tolerance_days
    ):
        raise InvalidJonesConfigError(
            f"jones.Z.tec.file: the run's times, MJD {float(np.min(run_times_mjd))} "
            f"to {float(np.max(run_times_mjd))}, reach outside the IONEX maps, MJD "
            f"{first} to {last}; the maps are not extrapolated."
        )
    location = instrument.location
    # Row 0 is the reference position itself, then the antennas.
    latitudes, longitudes = geocentric_antenna_coordinates(
        latitude_deg=float(location.latitude_deg),
        longitude_deg=float(location.longitude_deg),
        height_m=float(location.height_m),
        positions_enu_m=[
            (0.0, 0.0, 0.0),
            *(antenna.position_enu_m for antenna in instrument.antennas),
        ],
    )
    return ResolvedIonexTecModel(
        ionex=ionex,
        time_interpolation=config.time_interpolation,
        spatial_interpolation=config.spatial_interpolation,
        antenna_latitudes_rad=latitudes[1:],
        antenna_longitudes_rad=longitudes[1:],
        reference_latitude_rad=float(latitudes[0]),
        reference_longitude_rad=float(longitudes[0]),
        mslm_height_m=(
            None
            if config.slant_mapping.kind == "thin_shell"
            else 1000.0 * float(config.slant_mapping.height_km)
        ),
        mslm_alpha=(
            None
            if config.slant_mapping.kind == "thin_shell"
            else float(config.slant_mapping.alpha)
        ),
    )


def _resolve_geomagnetic_faraday(
    config: Any,
    *,
    tec_model: ResolvedTecModel | ResolvedTurbulentTecModel | ResolvedIonexTecModel,
    shell_height_m: float,
    instrument: ResolvedInstrument,
    run_times_mjd: np.ndarray,
) -> ResolvedGeomagneticFaraday | None:
    """Return the resolved ``jones.Z.faraday_from_tec`` block, or ``None``.

    Refuses a run or a fixed epoch outside the field model's years.
    """
    if config is None:
        return None
    coefficients = igrf14()
    fixed = (
        float(config.field_epoch.decimal_year)
        if config.field_epoch.kind == "fixed"
        else None
    )
    years = (
        [fixed]
        if fixed is not None
        else [decimal_year(float(np.min(run_times_mjd)))]
        + [decimal_year(float(np.max(run_times_mjd)))]
    )
    location = instrument.location
    try:
        for year in years:
            _ = coefficients.at(year)
    except ValueError as exc:
        raise InvalidJonesConfigError(
            f"jones.Z.faraday_from_tec.field_epoch: {exc}"
        ) from exc
    return ResolvedGeomagneticFaraday(
        coefficients=coefficients,
        field_model=str(config.field_model),
        fixed_decimal_year=fixed,
        pierce_coordinates=config.pierce_point_coordinates,
        field_height_m=(
            1000.0 * float(config.field_height.height_km)
            if config.field_height.kind == "explicit"
            else shell_height_m
        ),
        base_radius_m=(
            tec_model.ionex.base_radius_m
            if isinstance(tec_model, ResolvedIonexTecModel)
            else EARTH_RADIUS_M
        ),
        slant_tec=config.slant_tec or "screen_slant_mapping",
        latitude_deg=float(location.latitude_deg),
        longitude_deg=float(location.longitude_deg),
        height_m=float(location.height_m),
        antenna_positions_enu_m=[
            antenna.position_enu_m for antenna in instrument.antennas
        ],
    )


def _refuse_antennas_on_or_above_shell(
    instrument: ResolvedInstrument,
    positions_enu_m: np.ndarray,
    shell_height_m: float,
) -> None:
    """Refuse a ``per_antenna`` ``Z`` with an antenna on or above the shell.

    The thin-shell column is the one crossing of a ray that starts below the
    shell; a ray from such an antenna crosses it twice, not at all, or where it
    starts, so the antenna has no column of its own.  An IONEX map puts every antenna on
    the file's sphere and never reaches this.
    """
    heights = antenna_sphere_height_m(positions_enu_m)
    above = [row for row, height in enumerate(heights) if height >= shell_height_m]
    if not above:
        return
    named = ", ".join(
        f"{instrument.antennas[row].id.name!r} at {float(heights[row]):.10g} m"
        for row in above
    )
    raise InvalidJonesConfigError(
        "jones.Z.antenna_geometry: 'per_antenna' takes the slant column along each "
        "antenna's own ray, but antennas on or above the ionosphere's shell "
        f"({shell_height_m:.10g} m) have no ray that starts below it and crosses it "
        f"once: {named} above the "
        f"sphere of radius {EARTH_RADIUS_M:.7g} m the shell is on (the height of "
        "the East, North, Up offset from the array reference, whose Up must follow "
        "the Earth's curvature for an antenna on the ground). Correct those "
        "antennas' positions, or raise the shell above them."
    )


def _resolve_ionosphere_term(
    config: IonosphereTermConfig,
    *,
    instrument: ResolvedInstrument,
    antenna_numbers: Sequence[int],
    overrides: Mapping[int, Any],
    run_times_mjd: np.ndarray,
) -> IonosphereJones:
    """Build the ``Z`` term from a validated ``jones.Z`` block."""
    tec_config = config.tec
    tec_model: ResolvedTecModel | ResolvedTurbulentTecModel | ResolvedIonexTecModel
    shell_height_m = 1000.0 * float(config.shell_height_km)
    if tec_config.kind == "ionex":
        tec_model = _resolve_ionex_tec_model(
            tec_config, instrument=instrument, run_times_mjd=run_times_mjd
        )
        shell_height_m = tec_model.shell_height_m
    elif tec_config.kind == "turbulent":
        tec_model = _resolve_turbulent_tec_model(tec_config)
    else:
        tec_model = ResolvedTecModel(
            vertical_tec_tecu=float(tec_config.vertical_tec_tecu),
            gradient_east_tecu_per_km=float(
                getattr(tec_config, "gradient_east_tecu_per_km", 0.0)
            ),
            gradient_north_tecu_per_km=float(
                getattr(tec_config, "gradient_north_tecu_per_km", 0.0)
            ),
            evaluated_at=getattr(tec_config, "evaluated_at", None),
            drift=_resolve_screen_drift(getattr(tec_config, "drift", None)),
        )
    default_rotation_measure = (
        0.0 if config.faraday is None else float(config.faraday.rotation_measure_rad_m2)
    )
    rotation_measures = np.empty(len(antenna_numbers), dtype=np.float64)
    for row, number in enumerate(antenna_numbers):
        override = overrides.get(number)
        rotation_measures[row] = (
            default_rotation_measure
            if override is None
            else float(override.rotation_measure_rad_m2)
        )
    positions = np.array(
        [antenna.position_enu_m for antenna in instrument.antennas], dtype=np.float64
    )
    local_frames, shared_geometry = _resolve_antenna_geometry("Z", config, instrument)
    if local_frames is not None and tec_config.kind != "ionex":
        _refuse_antennas_on_or_above_shell(instrument, positions, shell_height_m)
    return IonosphereJones(
        tec_model=tec_model,
        antenna_positions_enu_m=positions,
        shell_height_m=shell_height_m,
        rotation_measures_rad_m2=rotation_measures,
        minimum_elevation_deg=float(config.minimum_elevation_deg),
        local_frames=local_frames,
        shared_geometry=shared_geometry,
        geomagnetic_faraday=_resolve_geomagnetic_faraday(
            config.faraday_from_tec,
            tec_model=tec_model,
            shell_height_m=shell_height_m,
            instrument=instrument,
            run_times_mjd=run_times_mjd,
        ),
    )


# --------------------------------------------------- the two baseline terms


def _validate_baseline_overrides(
    entries: Sequence[Any],
    selected_pairs: Sequence[tuple[int, int]],
) -> dict[tuple[int, int], Any]:
    """Return the per-baseline override map after stage-3 validation.

    Implements R14 and the baseline-keyed form of R5, in reading order, so a
    document with two mistakes is told about the first one.

    The comparison is against the run's *resolved baseline selection* and not
    against its antenna list: a pair of antennas that both exist but whose
    baseline the selection filtered out is still a pair this run will never
    compute, and silently keeping an error for it would leave the user with a
    configured effect and no effect.
    """
    selected = set(selected_pairs)
    resolved: dict[tuple[int, int], Any] = {}
    for entry in entries:
        pair = (int(entry.antennas[0]), int(entry.antennas[1]))
        if pair not in selected:
            raise JonesAssignmentError(
                f"jones.M.per_baseline references baseline {pair}, which is not "
                "in the resolved baseline selection."
            )
        if pair in resolved:
            raise InvalidJonesConfigError(
                f"jones.M.per_baseline contains a duplicate entry for baseline "
                f"{pair}; each baseline may appear once."
            )
        resolved[pair] = entry
    return resolved


def _reject_complex_autocorrelation_error(
    pair: tuple[int, int],
    matrix: np.ndarray,
) -> None:
    """Raise R17 for a complex parallel-hand factor on an autocorrelation.

    An autocorrelation's parallel hands are ``|E|^2``: real, non-negative, and
    with no phase for a baseline-dependent error to corrupt.  A complex factor
    there describes no instrument, and RadioSim's own Measurement Set and UVFITS
    writers reject the resulting cube as unrepresentable -- which would make this
    a failure at *save* time, after the whole simulation had run, rather than
    before the first side effect.  The cross-hand entries of an
    autocorrelation are unconstrained, because ``<E_x E_y^*>`` of one antenna is
    genuinely complex.
    """
    if pair[0] != pair[1]:
        return
    for feed in (0, 1):
        if matrix[feed, feed].imag != 0.0:
            raise InvalidJonesConfigError(
                f"jones.M assigns a parallel-hand factor with a non-zero "
                f"imaginary part to autocorrelation baseline {pair}; an "
                "autocorrelation's parallel hands are real by construction."
            )


#: Relative slack on ``|m01|^2 <= m00 m11``: four float64 ulps, so a rank-one
#: matrix written in decimal (for example ``[[0.01, 0.1], [0.1, 1.0]]``, whose
#: ``|m01|^2`` rounds to ``0.010000000000000002`` against ``m00 m11 = 0.01``)
#: is not refused for rounding.
_AUTOCORRELATION_PSD_SLACK = 4.0 * float(np.finfo(np.float64).eps)


def _reject_unphysical_autocorrelation_error(
    pair: tuple[int, int],
    matrix: np.ndarray,
    *,
    receptor_slots: tuple[bool, bool] = (True, True),
) -> None:
    """Raise R17 when ``M`` on an autocorrelation is not Hermitian positive semidefinite.

    An autocorrelation is ``V_pp = <e_p e_p^H>``: Hermitian and positive
    semidefinite for every instrument and every sky, because it is the
    covariance of one antenna's two voltages.  ``M`` acts by the Hadamard
    product, and ``M o V`` is Hermitian PSD for *every* Hermitian PSD ``V``
    exactly when ``M`` itself is (Schur's product theorem; for the converse,
    take ``V`` the all-ones coherency of a fully polarized ``Stokes U``
    source, for which ``M o V = M``).  So three conditions, in this order:

    * Hermitian: ``m10 == conj(m01)`` exactly (the parallel hands are already
      required real by :func:`_reject_complex_autocorrelation_error`);
    * non-negative parallel hands: ``m00 >= 0`` and ``m11 >= 0``;
    * ``|m01|^2 <= m00 m11``, with :data:`_AUTOCORRELATION_PSD_SLACK`.

    A cross-baseline ``M`` is unconstrained: ``V_pq`` for ``p != q`` is not
    Hermitian, and a non-Hermitian baseline-based error there is the ordinary
    closure error this term exists for.  No non-Hermitian multiplicative error
    on an autocorrelation exists to support as a choice: whatever the
    correlator does, a product it reports as ``<e_p e_p^H>`` is Hermitian.

    ``receptor_slots`` says which of the antenna's two receptors exist.  A
    single-feed antenna has one voltage, so its covariance is one power and
    the condition is that this one factor is not negative; the other three
    entries belong to products it does not form, which
    :func:`radiosim.core.receptor.check_single_feed_jones` requires to be 1.
    """
    if pair[0] != pair[1]:
        return
    if receptor_slots != (True, True):
        for slot in (0, 1):
            factor = float(matrix[slot, slot].real)
            if receptor_slots[slot] and factor < 0.0:
                raise InvalidJonesConfigError(
                    f"jones.M assigns a negative parallel-hand factor ({factor!r}) "
                    f"to autocorrelation baseline {pair} of a single-feed antenna; "
                    "its one product is a power and cannot change sign."
                )
        return
    m00 = float(matrix[0, 0].real)
    m11 = float(matrix[1, 1].real)
    m01 = complex(matrix[0, 1])
    m10 = complex(matrix[1, 0])
    if m10 != m01.conjugate():
        raise InvalidJonesConfigError(
            f"jones.M assigns a non-Hermitian factor to autocorrelation baseline "
            f"{pair}: entry [1][0] is {m10!r} but the conjugate of entry [0][1] "
            f"is {m01.conjugate()!r}. An autocorrelation <e e^H> is Hermitian, "
            "so its error must be too; give the autocorrelations a Hermitian "
            "jones.M.per_baseline matrix or leave them out of the baseline "
            "selection."
        )
    if m00 < 0.0 or m11 < 0.0:
        raise InvalidJonesConfigError(
            f"jones.M assigns a negative parallel-hand factor ({m00!r}, {m11!r}) "
            f"to autocorrelation baseline {pair}; an autocorrelation's parallel "
            "hands are powers and cannot change sign."
        )
    power = m01.real * m01.real + m01.imag * m01.imag
    if power > m00 * m11 * (1.0 + _AUTOCORRELATION_PSD_SLACK):
        raise InvalidJonesConfigError(
            f"jones.M on autocorrelation baseline {pair} is not positive "
            f"semidefinite: |m01|^2 = {power!r} exceeds m00 * m11 = "
            f"{m00 * m11!r}, so a fully polarized source would get a negative "
            "power in one polarization."
        )


def _closure_matrix(value: Any) -> np.ndarray:
    """Return one configured ``2x2`` as a complex array."""
    from radiosim.io.jones_config import as_complex

    return np.array(
        [[as_complex(entry) for entry in row] for row in value],
        dtype=np.complex128,
    )


def _resolved_closure_matrices(
    config: BaselineErrorTermConfig,
    *,
    selected_pairs: Sequence[tuple[int, int]],
    overrides: Mapping[tuple[int, int], Any],
) -> tuple[tuple[tuple[int, int], ...], np.ndarray]:
    """Return the selected pairs and their resolved ``(B, 2, 2)`` errors."""
    # Ones, not ``I2``: the neutral element of a Hadamard product is the
    # all-ones matrix, and a baseline this block does not mention must come
    # through untouched rather than have its cross-hands nulled.
    default = (
        np.ones((2, 2), dtype=np.complex128)
        if config.matrix is None
        else _closure_matrix(config.matrix)
    )
    pairs = tuple((int(first), int(second)) for first, second in selected_pairs)
    matrices = np.empty((len(pairs), 2, 2), dtype=np.complex128)
    for row, pair in enumerate(pairs):
        override = overrides.get(pair)
        matrices[row] = (
            default if override is None else _closure_matrix(override.matrix)
        )
    return pairs, matrices


def _reject_closure_error_values(
    config: BaselineErrorTermConfig,
    *,
    selected_pairs: Sequence[tuple[int, int]],
    overrides: Mapping[tuple[int, int], Any],
    receptor_slots: Mapping[int, tuple[bool, bool]] | None = None,
) -> None:
    """Stage-4 physical validation of ``M``: R17, per selected baseline."""
    pairs, matrices = _resolved_closure_matrices(
        config, selected_pairs=selected_pairs, overrides=overrides
    )
    for pair, matrix in zip(pairs, matrices, strict=True):
        _reject_complex_autocorrelation_error(pair, matrix)
        _reject_unphysical_autocorrelation_error(
            pair,
            matrix,
            receptor_slots=(
                (True, True) if receptor_slots is None else receptor_slots[pair[0]]
            ),
        )


def _resolve_closure_error_term(
    config: BaselineErrorTermConfig,
    *,
    selected_pairs: Sequence[tuple[int, int]],
    overrides: Mapping[tuple[int, int], Any],
) -> BaselineMultiplicativeJones:
    """Resolve ``M`` into one ``(B, 2, 2)`` array in selected-baseline order."""
    pairs, matrices = _resolved_closure_matrices(
        config, selected_pairs=selected_pairs, overrides=overrides
    )
    return BaselineMultiplicativeJones(baseline_pairs=pairs, matrices=matrices)


def _reject_inert_smearing(config: SmearingTermConfig) -> None:
    """Raise R16 when neither smearing kind is enabled."""
    if config.bandwidth_smearing or config.time_smearing:
        return
    raise InvalidJonesConfigError(
        "jones.Q is enabled with both smearing kinds disabled; remove the "
        "section instead."
    )


def _delay_carrying_terms(built: Mapping[str, JonesTerm]) -> tuple[str, ...]:
    """Return the resolved terms that delay the signal, in chain order."""
    carrying: list[str] = [
        letter
        for letter in ("Rc", "Kd", "X")
        if letter in built and built[letter].is_frequency_dependent
    ]
    troposphere = built.get("T")
    if isinstance(troposphere, TroposphereJones) and (
        bool(np.any(troposphere.zenith_hydrostatic_delay_m != 0.0))
        or bool(np.any(troposphere.zenith_wet_delay_m != 0.0))
    ):
        carrying.append("T")
    ionosphere = built.get("Z")
    if isinstance(ionosphere, IonosphereJones) and not ionosphere.tec_model.is_zero:
        carrying.append("Z")
    return tuple(carrying)


def _common_feed_delays(
    term: DelayJones,
    *,
    antenna_numbers: Sequence[int],
    receptor_slots: Mapping[int, tuple[bool, bool]] | None,
) -> np.ndarray | None:
    """Return ``Kd``'s one delay per antenna, or ``None`` if some feeds differ.

    An absent feed forms no product, so its row does not count.
    """
    common = np.empty(len(antenna_numbers), dtype=np.float64)
    for row, number in enumerate(antenna_numbers):
        slots = (True, True) if receptor_slots is None else receptor_slots[number]
        delays = [float(term.delays_s[row, feed]) for feed in (0, 1) if slots[feed]]
        if any(delay != delays[0] for delay in delays):
            return None
        common[row] = delays[0]
    return common


def _resolve_non_geometric_delays(
    config: SmearingTermConfig,
    *,
    built: Mapping[str, JonesTerm],
    antenna_numbers: Sequence[int],
    receptor_slots: Mapping[int, tuple[bool, bool]] | None,
) -> NonGeometricDelays | None:
    """Resolve ``jones.Q.bandwidth_delay_terms`` (R19).

    Required exactly when it can change the run: the bandwidth envelope is on
    and some other configured term delays the signal.
    """
    listed = config.bandwidth_delay_terms
    if not config.bandwidth_smearing:
        if listed is not None:
            raise InvalidJonesConfigError(
                "jones.Q.bandwidth_delay_terms is set but bandwidth_smearing is "
                "false, so nothing reads it; remove it."
            )
        return None
    carrying = _delay_carrying_terms(built)
    if not carrying:
        if listed is not None:
            raise InvalidJonesConfigError(
                "jones.Q.bandwidth_delay_terms is set but no configured Jones term "
                "carries a delay, so nothing reads it; remove it."
            )
        return None
    if listed is None:
        raise InvalidJonesConfigError(
            "jones.Q.bandwidth_delay_terms is required because bandwidth_smearing "
            f"is on and these terms carry a delay: {', '.join(carrying)}. List the "
            "ones (Rc, Kd, X, T, Z) whose delay acts on the signal before it is "
            "channelized, so that it decorrelates the channel. A term left out is "
            "applied as a phase at the channel centre only; write [] to leave out "
            "all of them."
        )
    for letter in listed:
        if letter not in carrying:
            raise InvalidJonesConfigError(
                f"jones.Q.bandwidth_delay_terms lists {letter!r}, but jones.{letter} "
                "is not configured or carries no delay."
            )
    if not listed:
        return None
    # A delay both feeds share keeps ``Q`` one real factor per baseline. Feeds
    # that differ make it one factor per product of two feeds.
    instrumental: np.ndarray | None = None
    feed_delay = built["Kd"] if "Kd" in listed else None
    assert feed_delay is None or isinstance(feed_delay, DelayJones)
    if feed_delay is not None:
        instrumental = _common_feed_delays(
            feed_delay, antenna_numbers=antenna_numbers, receptor_slots=receptor_slots
        )
        if instrumental is not None:
            feed_delay = None
    crosshand = built["X"] if "X" in listed else None
    reflection = built["Rc"] if "Rc" in listed else None
    assert crosshand is None or isinstance(crosshand, CrosshandJones)
    assert reflection is None or isinstance(reflection, CableReflectionJones)
    troposphere = built["T"] if "T" in listed else None
    ionosphere = built["Z"] if "Z" in listed else None
    assert troposphere is None or isinstance(troposphere, TroposphereJones)
    assert ionosphere is None or isinstance(ionosphere, IonosphereJones)
    return NonGeometricDelays(
        antenna_numbers=tuple(antenna_numbers),
        instrumental_delay_s=instrumental,
        troposphere=troposphere,
        ionosphere=ionosphere,
        feed_delay=feed_delay,
        crosshand=crosshand,
        reflection=reflection,
    )


def _resolve_smearing_term(
    config: SmearingTermConfig,
    *,
    non_geometric_delays: NonGeometricDelays | None,
    instrument: ResolvedInstrument,
    frequencies_hz: np.ndarray,
    channel_widths_hz: np.ndarray,
    time_grid: ObservationTimeGrid,
) -> SmearingFactorJones:
    """Resolve ``Q`` against the run's own frequency and time grids.

    Neither grid comes from the ``jones.Q`` block: a smearing bandwidth or
    integration time that could disagree
    with the ones the run publishes in its own result would be a fabrication.
    """
    return SmearingFactorJones(
        bandwidth_smearing=bool(config.bandwidth_smearing),
        time_smearing=bool(config.time_smearing),
        channel_frequencies_hz=frequencies_hz,
        channel_widths_hz=channel_widths_hz,
        integration_time_s=np.asarray(
            time_grid.integration_time_seconds, dtype=np.float64
        ),
        sample_times_mjd=np.asarray(time_grid.to_mjd(), dtype=np.float64),
        longitude_rad=math.radians(instrument.location.longitude_deg),
        latitude_rad=math.radians(instrument.location.latitude_deg),
        height_m=float(instrument.location.height_m),
        non_geometric_delays=non_geometric_delays,
    )


# ------------------------------------------------------------------ resolution


def _resolved_dtypes(precision: PrecisionConfig | None) -> ResolvedJonesDtypes:
    """Return the Jones-chain accumulation dtype for one run."""
    from radiosim.core.precision import PrecisionConfig as _PrecisionConfig
    from radiosim.core.precision import get_complex_dtype

    resolved = precision if precision is not None else _PrecisionConfig.double()
    return ResolvedJonesDtypes(
        accumulation_complex=get_complex_dtype(resolved.accumulation),
    )


def _draw_and_table_records(
    written: JonesConfig, built: Mapping[str, JonesTerm]
) -> dict[str, dict[str, Any]]:
    """Return the extra snapshot keys of ``G``, ``B`` and ``Kd``.

    A block that draws records :data:`JONES_DRAW_GENERATOR` beside its seed (the
    seed is already in the written block).  A ``G`` table records the SHA-256
    of the file's bytes and drops the path, so the fingerprint follows the
    content and not where the file happens to be.  Nothing is added for a block
    without these fields, so its digest is unchanged.
    """
    extras: dict[str, dict[str, Any]] = {}
    gain = written.G
    if gain is not None and (gain.scatter is not None or gain.fluctuation is not None):
        extras.setdefault("G", {})[DRAW_GENERATOR_SNAPSHOT_KEY] = JONES_DRAW_GENERATOR
    if gain is not None and gain.table is not None:
        term = built.get("G")
        assert isinstance(term, GainJones) and term.table is not None
        extras.setdefault("G", {})["table_file_sha256"] = term.table.file_sha256
    for letter in ("B", "Kd"):
        block = getattr(written, letter)
        if block is not None and block.scatter is not None:
            extras.setdefault(letter, {})[DRAW_GENERATOR_SNAPSHOT_KEY] = (
                JONES_DRAW_GENERATOR
            )
    return extras


def _term_snapshots(
    written: JonesConfig, extras: Mapping[str, Mapping[str, Any]] | None = None
) -> dict[str, Any]:
    """Return each configured term's snapshot, values exactly as written.

    A governed term whose block carries a complex value also records the
    ``value_convention`` those values were written in, under
    :data:`VALUE_CONVENTION_SNAPSHOT_KEY`.  The convention therefore enters
    ``jones_sha256`` (and through it ``scientific_sha256``) exactly when it can
    change the run, and a snapshot of a block it cannot change is the bare
    ``model_dump`` it always was, so such a run keeps its digest.  The key lives
    inside the term snapshot because the top-level Jones snapshot has a fixed
    key set that loaded files are checked against.
    """
    complex_terms = set(written.complex_valued_terms)
    snapshots: dict[str, Any] = {}
    for letter in written.configured_terms:
        snapshot = getattr(written, letter).model_dump(mode="json")
        if letter in complex_terms:
            snapshot[VALUE_CONVENTION_SNAPSHOT_KEY] = written.value_convention
        if extras is not None and letter in extras:
            if letter == "G" and isinstance(snapshot.get("table"), dict):
                cast(dict[str, Any], snapshot["table"]).pop("path", None)
            snapshot.update(extras[letter])
        snapshots[letter] = snapshot
    return snapshots


def resolve_jones_terms(
    config: JonesConfig | None,
    instrument: ResolvedInstrument,
    *,
    frequencies_hz: Any,
    channel_widths_hz: Any,
    time_grid: ObservationTimeGrid,
    baseline_selection: ResolvedBaselineSelection,
    precision: PrecisionConfig | None = None,
    pointing_elevation_deg: float | None = None,
    receptor_slots: Mapping[int, tuple[bool, bool]] | None = None,
) -> ResolvedJonesTerms:
    """Resolve one canonical Jones inventory from configuration and a run.

    Parameters
    ----------
    config
        The strict ``jones:`` input section, or ``None`` when the document has
        none.  ``None`` returns :data:`EMPTY_JONES_TERMS` without adding an
        optional Jones factor or snapshot.
    instrument
        The already-resolved canonical instrument.  Supplies the antenna numbers
        every ``per_antenna`` entry is validated against, the antenna *order*
        every term is indexed in, and the mount types the record carries.
    frequencies_hz
        The observation channel centres, strictly increasing.  Used for the
        bandpass's derived reference and scale frequencies and for R11.
    channel_widths_hz
        The declared width of each of those channels, one per centre.  Required
        rather than derived: an explicit nonuniform frequency array carries its
        own widths, the result cube reports them, and ``Q`` must smear
        by the same numbers rather than by a spacing it invented.
    time_grid
        The resolved observation time grid.  Its first sample is ``t0`` for
        every gain time model, and its per-sample integration time is ``dt`` for
        ``Q``.
    baseline_selection
        The run's resolved baseline selection.  Required for the same structural
        reason ``instrument`` is: ``M`` is keyed by baseline, so a resolver that
        could not see the selection could not raise R14 at all, and a
        per-baseline error configured for a pair this run never computes would
        be a configured effect with no effect.
    precision
        The run's precision configuration; ``None`` resolves the ``double``
        preset.
    pointing_elevation_deg
        The elevation of the pointing centre, in degrees.  ``None`` reads it
        from :class:`~radiosim.core.phase_center.PhaseCenter`, which under
        RadioSim's zenith-drift convention is exactly 90.

    Returns
    -------
    ResolvedJonesTerms
        The complete inventory, its resolved precisions, and its fingerprint.

    Raises
    ------
    InvalidJonesConfigError
        R2, R5, R6, R8, R9, R10, R11, R16, R17, R18, R19, or a derived default that
        cannot be computed.  **Not** R13: its condition is about directions, so ``T`` and
        ``Z`` raise it themselves at evaluation.
    JonesAssignmentError
        R4: a ``per_antenna`` entry names an antenna the instrument does not
        have; R14: a ``per_baseline`` entry names a baseline the selection does
        not contain.
    UnsupportedMountTypeError
        R12: an antenna's mount type is outside the five modelled mounts.
    IdentityJonesTermError
        R7: a configured term resolves to exactly the identity.
    """
    from radiosim.core.instrument import (
        ResolvedBaselineSelection as _ResolvedBaselineSelection,
    )
    from radiosim.core.instrument import ResolvedInstrument as _ResolvedInstrument
    from radiosim.core.time_grid import ObservationTimeGrid as _ObservationTimeGrid
    from radiosim.io.jones_config import JonesConfig as _JonesConfig

    if config is not None and type(config) is not _JonesConfig:
        raise TypeError("config must be a JonesConfig or None")
    if type(instrument) is not _ResolvedInstrument:
        raise TypeError("instrument must be a ResolvedInstrument")
    if type(baseline_selection) is not _ResolvedBaselineSelection:
        raise TypeError("baseline_selection must be a ResolvedBaselineSelection")

    mount_types = {
        antenna.id.number: antenna.mount_type for antenna in instrument.antennas
    }

    if config is None:
        # R12 runs even here: the mount rejection applies to *every* document,
        # not only to documents which happen to configure something.  With a
        # section present the same check runs at stage 5.
        _reject_unsupported_mounts(mount_types)
        return EMPTY_JONES_TERMS
    if type(time_grid) is not _ObservationTimeGrid:
        raise TypeError("time_grid must be an ObservationTimeGrid")

    frequencies = np.asarray(frequencies_hz, dtype=np.float64)
    if frequencies.ndim != 1 or frequencies.size == 0:
        raise ValueError("frequencies_hz must be a nonempty one-dimensional array")
    widths = np.asarray(channel_widths_hz, dtype=np.float64)
    if widths.shape != frequencies.shape:
        raise ValueError("channel_widths_hz must have one entry per channel frequency")

    configured = config.configured_terms
    if not configured:
        # R2.  An empty section is a statement of intent the file does not carry
        # out; accepting it silently would hide a deleted term or a mis-indented
        # key, which is exactly the class of quiet nothing this tier removes.
        raise InvalidJonesConfigError(
            "jones: is present but configures no term; remove the section or "
            "configure at least one term."
        )

    # The value convention is applied here, once, before any check reads a
    # value: every term below is built from ``config`` in RadioSim's internal
    # convention, while the record keeps the values as written.
    written = config
    config = written.in_internal_convention()

    antenna_numbers = tuple(antenna.id.number for antenna in instrument.antennas)
    selected_pairs = tuple(
        (baseline.ant1.number, baseline.ant2.number)
        for baseline in baseline_selection.baselines
    )
    chain_letters = tuple(
        letter for letter in configured if letter not in BASELINE_TERM_ORDER
    )

    # Stage 3 -- structural validation, every term before any physical check.
    # ``X`` is the one term whose overrides are keyed by antenna alone, because
    # its parameter is the relative phase *between* an antenna's two feeds, and
    # ``M`` is the one term whose overrides are keyed by a *baseline*, because
    # its error belongs to the correlator pair rather than to either antenna.
    overrides_by_term: dict[str, dict[tuple[int, int], Any]] = {}
    crosshand_overrides: dict[int, Any] = {}
    ionosphere_overrides: dict[int, Any] = {}
    baseline_overrides: dict[tuple[int, int], Any] = {}
    if "M" in configured:
        closure_config = config.M
        assert closure_config is not None
        baseline_overrides = _validate_baseline_overrides(
            closure_config.per_baseline, selected_pairs
        )
    for letter in chain_letters:
        block = getattr(config, letter)
        if letter == "T":
            # ``T`` has no per-antenna block: its only per-antenna quantity is
            # the antenna height, which comes from the resolved instrument
            # rather than from the document.
            continue
        if letter == "X":
            crosshand_overrides = _validate_antenna_overrides(
                letter, block.per_antenna, antenna_numbers
            )
            continue
        if letter == "Z":
            # ``Z``'s only per-antenna quantity is the line-of-sight rotation
            # measure, which is one number per antenna and carries no feed
            # index, so its overrides validate through the antenna-keyed path.
            if block.faraday is not None:
                ionosphere_overrides = _validate_antenna_overrides(
                    letter, block.faraday.per_antenna, antenna_numbers
                )
            continue
        overrides_by_term[letter] = _validate_overrides(
            letter, block.per_antenna, antenna_numbers
        )

    # Stage 4 -- physical-range validation.  No range rejection belongs to G,
    # B, Kd or X: their parameters are unbounded by physics (a gain may be
    # any complex number and a delay any real one), which is why R8-R10 name
    # Rc, Z and T instead.  D's one stage-4 rule, R18, is not a range but a
    # realizability check: an ``ixr`` antenna must be able to realize its IXR.
    if "Rc" in configured:
        reflection_config = config.Rc
        assert reflection_config is not None
        _reject_reflection_amplitude(float(reflection_config.amplitude))
        for entry in reflection_config.per_antenna:
            if entry.amplitude is not None:
                _reject_reflection_amplitude(float(entry.amplitude))
    if "T" in configured:
        troposphere_config = config.T
        assert troposphere_config is not None
        opacity_config = troposphere_config.opacity
        if opacity_config is not None and opacity_config.model == "per_channel":
            for value in opacity_config.zenith_opacity:
                _reject_negative_opacity(float(value))
    if "Z" in configured:
        ionosphere_config = config.Z
        assert ionosphere_config is not None
        if ionosphere_config.tec.kind != "ionex":
            _reject_negative_tec(float(ionosphere_config.tec.vertical_tec_tecu))
    if "Q" in configured:
        smearing_config = config.Q
        assert smearing_config is not None
        _reject_inert_smearing(smearing_config)
    if "D" in configured:
        leakage_config = config.D
        assert leakage_config is not None
        _reject_split_ixr_leakage(
            leakage_config,
            antenna_numbers=antenna_numbers,
            overrides=overrides_by_term["D"],
        )
    if "M" in configured:
        closure_config = config.M
        assert closure_config is not None
        _reject_closure_error_values(
            closure_config,
            selected_pairs=selected_pairs,
            overrides=baseline_overrides,
            receptor_slots=receptor_slots,
        )

    # Stage 5 -- cross-object consistency.
    if "B" in configured:
        bandpass_config = config.B
        assert bandpass_config is not None
        _reject_uncovered_bandpass(bandpass_config.model, frequencies)
        for entry in bandpass_config.per_antenna:
            _reject_uncovered_bandpass(entry.model, frequencies)
    _reject_unsupported_mounts(mount_types)

    if pointing_elevation_deg is None:
        from radiosim.core.phase_center import PhaseCenter

        pointing_elevation_deg = math.degrees(PhaseCenter().altitude_rad)
    run_times_mjd = np.asarray(time_grid.as_astropy().mjd, dtype=np.float64).reshape(-1)
    reference_time_mjd = float(run_times_mjd[0])
    run_elapsed_hours = _two_part_elapsed_hours(time_grid)

    built: dict[str, JonesTerm] = {}
    if "G" in configured:
        gain_config = config.G
        assert gain_config is not None
        built["G"] = _resolve_gain_term(
            gain_config,
            antenna_numbers=antenna_numbers,
            overrides=overrides_by_term["G"],
            reference_time_mjd=reference_time_mjd,
            pointing_elevation_deg=float(pointing_elevation_deg),
            times_mjd=run_times_mjd,
            frequencies_hz=frequencies,
            elapsed_hours=run_elapsed_hours,
        )
    if "B" in configured:
        bandpass_config = config.B
        assert bandpass_config is not None
        built["B"] = _resolve_bandpass_term(
            bandpass_config,
            antenna_numbers=antenna_numbers,
            overrides=overrides_by_term["B"],
            frequencies_hz=frequencies,
        )
    if "Rc" in configured:
        reflection_config = config.Rc
        assert reflection_config is not None
        built["Rc"] = _resolve_cable_reflection_term(
            reflection_config,
            antenna_numbers=antenna_numbers,
            overrides=overrides_by_term["Rc"],
        )
    if "Kd" in configured:
        delay_config = config.Kd
        assert delay_config is not None
        built["Kd"] = _resolve_delay_term(
            delay_config,
            antenna_numbers=antenna_numbers,
            overrides=overrides_by_term["Kd"],
        )
    if "X" in configured:
        crosshand_config = config.X
        assert crosshand_config is not None
        built["X"] = _resolve_crosshand_term(
            crosshand_config,
            antenna_numbers=antenna_numbers,
            overrides=crosshand_overrides,
        )
    if "D" in configured:
        leakage_config = config.D
        assert leakage_config is not None
        built["D"] = _resolve_leakage_term(
            leakage_config,
            antenna_numbers=antenna_numbers,
            overrides=overrides_by_term["D"],
            frequencies_hz=frequencies,
        )
    if "T" in configured:
        troposphere_config = config.T
        assert troposphere_config is not None
        built["T"] = _resolve_troposphere_term(
            troposphere_config, instrument=instrument, frequencies_hz=frequencies
        )
    if "Z" in configured:
        ionosphere_config = config.Z
        assert ionosphere_config is not None
        built["Z"] = _resolve_ionosphere_term(
            ionosphere_config,
            instrument=instrument,
            antenna_numbers=antenna_numbers,
            overrides=ionosphere_overrides,
            run_times_mjd=np.asarray(
                time_grid.as_astropy().mjd, dtype=np.float64
            ).reshape(-1),
        )

    built_baseline: dict[str, JonesBaselineTerm] = {}
    if "M" in configured:
        closure_config = config.M
        assert closure_config is not None
        built_baseline["M"] = _resolve_closure_error_term(
            closure_config,
            selected_pairs=selected_pairs,
            overrides=baseline_overrides,
        )
    if "Q" in configured:
        smearing_config = config.Q
        assert smearing_config is not None
        built_baseline["Q"] = _resolve_smearing_term(
            smearing_config,
            non_geometric_delays=_resolve_non_geometric_delays(
                smearing_config,
                built=built,
                antenna_numbers=antenna_numbers,
                receptor_slots=receptor_slots,
            ),
            instrument=instrument,
            frequencies_hz=frequencies,
            channel_widths_hz=widths,
            time_grid=time_grid,
        )

    # Stage 6 -- the identity check, last, because it needs resolved values.
    for letter in configured:
        # ``Q`` has no ``is_identity``: an enabled envelope is never exactly one
        # everywhere, and R16 -- raised at stage 4 -- is what covers the block
        # that would be.
        term: JonesTerm | JonesBaselineTerm = (
            built_baseline[letter] if letter in built_baseline else built[letter]
        )
        is_identity = getattr(term, "is_identity", None)
        if is_identity is not None and is_identity():
            _reject_identity(letter)

    chain_terms = tuple(
        built[letter] for letter in CANONICAL_CHAIN_ORDER if letter in built
    )
    baseline_terms = tuple(
        built_baseline[letter]
        for letter in BASELINE_TERM_ORDER
        if letter in built_baseline
    )
    chain_order = tuple(
        letter
        for letter in CANONICAL_CHAIN_ORDER
        if letter in built or letter in SOLVER_OWNED_TERMS
    )
    # What was applied is the chain plus the Hadamard terms; what has a chain
    # position is the chain alone.  The two tuples differ exactly
    # by ``M`` and ``Q``.
    enabled_terms = chain_order + tuple(
        letter for letter in BASELINE_TERM_ORDER if letter in built_baseline
    )
    term_snapshots = _term_snapshots(written, _draw_and_table_records(written, built))
    ionosphere_term = built.get("Z")
    if (
        isinstance(ionosphere_term, IonosphereJones)
        and type(ionosphere_term.tec_model) is ResolvedIonexTecModel
    ):
        # The IONEX file enters the fingerprint by its content, not its path.
        z_snapshot = dict(term_snapshots["Z"])
        tec_snapshot = dict(z_snapshot["tec"])
        tec_snapshot.pop("file")
        tec_snapshot["file_sha256"] = ionosphere_term.tec_model.ionex.sha256
        z_snapshot["tec"] = tec_snapshot
        term_snapshots["Z"] = z_snapshot
    provenance = JonesProvenance(
        schema_version=JONES_SCHEMA_VERSION,
        enabled_terms=enabled_terms,
        chain_order=chain_order,
        term_snapshots=term_snapshots,
        mount_types=mount_types,
        jones_sha256=_compute_jones_sha256(
            enabled_terms=enabled_terms,
            chain_order=chain_order,
            term_snapshots=term_snapshots,
            mount_types=mount_types,
        ),
    )
    return ResolvedJonesTerms(
        chain_terms=chain_terms,
        baseline_terms=baseline_terms,
        dtypes=_resolved_dtypes(precision),
        provenance=provenance,
    )
