"""The m-mode forward simulator (full Stokes).

The bounded science driver is a HERA-like, fixed-zenith drift-scan survey
requiring repeated full-sidereal visibility evaluation, with direct-RIME agreement on small
polarized skies and controlled spherical-harmonic truncation error.  The
production name is ``execution.simulator: mmode``, and it is a **second complete
forward model**, not a Jones term, a point-source optimization, a map maker, or a
new name for the existing direct sum.

``supports_polarization`` is explicitly overridden, because a new simulator
registry entry may not inherit the base class's permissive default; it is
``True`` because the point, HEALPix and hybrid full-Stokes direct oracles pass.
``supports_gpu`` stays ``False`` because no end-to-end accelerator run of this
solver has been measured; NumPy is the scientific reference and the recorded
execution policy is ``host_harmonics_backend_native_dense_v1``, which is
explicitly *not* an accelerator claim.  A polarized capability is not a speed
claim.

Both flags are plain class attributes rather than properties, so that
``MModeSimulator.supports_polarization`` beside the unchanged
``RIMESimulator.supports_polarization is True`` can be read from the classes
themselves, including the own-attribute check that proves the
override is declared rather than inherited.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Final, cast

import numpy as np

from radiosim.core.jones_terms import EMPTY_JONES_TERMS
from radiosim.core.mmode.types import MMODE_EXECUTION_POLICY
from radiosim.simulator.base import (
    SkySolveOutcome,
    SkySolveRequest,
    VisibilitySimulator,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from radiosim.backends.base import ArrayBackend
    from radiosim.core.beam import BeamSystem, ResolvedBeamState
    from radiosim.core.instrument_adapters import SolverInstrumentView
    from radiosim.core.jones_terms import ResolvedJonesTerms
    from radiosim.core.receptor import ResolvedReceptorSet
    from radiosim.core.sky.containers.model import SourceArrays
    from radiosim.core.time_grid import ObservationTimeGrid
    from radiosim.io.config import ConfigIssue

__all__ = [
    "MMODE_APERTURE_PHYSICS_CODE",
    "MMODE_APERTURE_PHYSICS_MESSAGE",
    "MMODE_FIXED_POLARIZATION_CODE",
    "MMODE_FIXED_POLARIZATION_MESSAGE",
    "MMODE_PIECEWISE_SPECTRUM_CODE",
    "MMODE_PIECEWISE_SPECTRUM_MESSAGE",
    "MMODE_POLARIZATION_TABLE_CODE",
    "MMODE_POLARIZATION_TABLE_MESSAGE",
    "MMODE_M1_SCALAR_ONLY_CODE",
    "MMODE_M1_SCALAR_ONLY_MESSAGE",
    "MMODE_POINT_MORPHOLOGY_CODE",
    "MMODE_POINT_MORPHOLOGY_MALFORMED_CODE",
    "MMODE_POINT_MORPHOLOGY_MALFORMED_MESSAGE",
    "MMODE_POINT_MORPHOLOGY_MESSAGE",
    "MModeSimulator",
    "aperture_physics_issues",
    "point_morphology_issues",
    "static_public_capability_issues",
]

#: The exact ``mmode_m1_scalar_only`` code and message.
MMODE_M1_SCALAR_ONLY_CODE: Final = "mmode_m1_scalar_only"
MMODE_M1_SCALAR_ONLY_MESSAGE: Final = (
    "The m-mode scalar solver accepts Stokes I only; non-zero Q, U, or V "
    "requires full-Stokes support."
)

#: The exact ``mmode_point_morphology`` code and message.
MMODE_POINT_MORPHOLOGY_CODE: Final = "mmode_point_morphology"
MMODE_POINT_MORPHOLOGY_MESSAGE: Final = (
    "execution.simulator='mmode' does not yet support Gaussian point-source "
    "morphology; use rime or remove the morphology."
)

#: The exact ``mmode_point_morphology_malformed`` code and message.
MMODE_POINT_MORPHOLOGY_MALFORMED_CODE: Final = "mmode_point_morphology_malformed"
MMODE_POINT_MORPHOLOGY_MALFORMED_MESSAGE: Final = (
    "execution.simulator='mmode' refuses a malformed point-source shape: a "
    "positive minor axis with a zero major axis, a negative axis, or a "
    "non-finite axis is neither a point nor a Gaussian; correct the shape."
)

#: The exact ``mmode_aperture_physics`` code and message.
MMODE_APERTURE_PHYSICS_CODE: Final = "mmode_aperture_physics"
MMODE_APERTURE_PHYSICS_MESSAGE: Final = (
    "execution.simulator='mmode' does not yet support beams.aperture_physics "
    "support legs or a Zernike surface; use rime or remove them. A central "
    "blockage alone is supported."
)

#: The exact ``mmode_fixed_polarization`` code and message.
MMODE_FIXED_POLARIZATION_CODE: Final = "mmode_fixed_polarization"
MMODE_FIXED_POLARIZATION_MESSAGE: Final = (
    "execution.simulator='mmode' scales Q, U and V with Stokes I; a point "
    "source whose polarization stays fixed in Jy (fixed_polarization_mask, as "
    "a BBS file read with polarization_spectrum='fixed') requires rime."
)

#: The exact ``mmode_receptor_frame`` code and message.
MMODE_RECEPTOR_FRAME_CODE: Final = "mmode_receptor_frame"
MMODE_RECEPTOR_FRAME_MESSAGE: Final = (
    "execution.simulator='mmode' models its receptors in the celestial frame "
    "only in this release; receptors.frame 'az_za' and 'ludwig3' require rime. "
    "Use rime, or set receptors.frame to 'celestial'."
)

#: The exact ``mmode_short_dipole`` code and message.
MMODE_SHORT_DIPOLE_CODE: Final = "mmode_short_dipole"
MMODE_SHORT_DIPOLE_MESSAGE: Final = (
    "execution.simulator='mmode' supports the scalar beam response only; the "
    "analytic full-efield 'short_dipole' beam requires rime."
)

#: The exact ``mmode_piecewise_spectrum`` code and message.
MMODE_PIECEWISE_SPECTRUM_CODE: Final = "mmode_piecewise_spectrum"
MMODE_PIECEWISE_SPECTRUM_MESSAGE: Final = (
    "execution.simulator='mmode' does not yet support a piecewise power-law "
    "point-source spectrum or spectral validity bounds; use rime."
)

#: The exact ``mmode_polarization_table`` code and message.
MMODE_POLARIZATION_TABLE_CODE: Final = "mmode_polarization_table"
MMODE_POLARIZATION_TABLE_MESSAGE: Final = (
    "execution.simulator='mmode' does not yet support an independent "
    "point-source polarization table; use rime."
)

#: How many offending rows a morphology hint names before it only counts.
_NAMED_ROWS: Final = 5

_POLARIZED_STOKES: Final[tuple[str, ...]] = ("Q", "U", "V")


class MModeSimulator(VisibilitySimulator):
    """The m-mode forward simulator, in its full-Stokes scope.

    Examples
    --------
    >>> from radiosim.simulator import get_simulator
    >>> sim = get_simulator("mmode")
    >>> print(sim.name, sim.supports_polarization, sim.supports_gpu)
    mmode True False
    """

    #: Explicitly overridden, never inherited from the permissive
    #: base default.  It is ``True`` because the point, HEALPix and hybrid full-Stokes direct
    #: oracles passed; a polarized capability is a statement about which sky the solver integrates and is
    #: never a speed or device claim.
    supports_polarization = True

    #: No end-to-end accelerator run of this solver has been measured, so the
    #: flag stays ``False``.
    supports_gpu = False

    @property
    def name(self) -> str:
        """Simulator identifier, and the accepted ``execution.simulator`` value."""
        return "mmode"

    @property
    def description(self) -> str:
        """Human-readable description.

        This string is strictly derivative of the capability flags: a
        description contradicting ``supports_polarization`` would itself be a
        defect.
        """
        return "m-mode full-sidereal harmonic forward model (full Stokes)"

    @property
    def complexity(self) -> str:
        """Algorithm complexity of the per-``m`` forward products."""
        return "O(N_m × N_bl × N_freq × N_lm)"

    @property
    def transform_execution_policy(self) -> str:
        """Return the recorded transform execution policy.

        Astropy frame work, IERS mapping, beam sampling, HEALPix geometry and
        the harmonic transforms are host-side NumPy work for every backend;
        only the dense per-``m`` contractions and time synthesis may execute on
        a backend.  This literal records that split and is **not** an
        end-to-end accelerator claim.
        """
        return MMODE_EXECUTION_POLICY

    # -- typed payload rejections --------------------------------

    def validate_scalar_sky_payload(self, stokes: Mapping[str, float] | Any) -> None:
        """Reject any sky carrying non-zero ``Q``, ``U`` or ``V``.

        Parameters
        ----------
        stokes : mapping
            Resolved Stokes values keyed by ``"I"``, ``"Q"``, ``"U"`` and
            ``"V"``.  Each value may be a scalar or an array; a payload is
            polarized when any finite element compares unequal to zero, and
            both signed zeros are inactive.

        Raises
        ------
        radiosim.io.config_resolution.UnsupportedConfigError
            With issue ``mmode_m1_scalar_only`` and the exact message.
        """
        from radiosim.io.config import ConfigIssue
        from radiosim.io.config_resolution import UnsupportedConfigError

        offenders = [
            field
            for field in _POLARIZED_STOKES
            if _has_nonzero(stokes.get(field) if isinstance(stokes, Mapping) else None)
        ]
        if not offenders:
            return
        raise UnsupportedConfigError(
            [
                ConfigIssue(
                    "sky_model",
                    MMODE_M1_SCALAR_ONLY_CODE,
                    MMODE_M1_SCALAR_ONLY_MESSAGE,
                    stage="unsupported",
                )
            ]
        )

    def validate_point_morphology(
        self,
        *,
        major_arcsec: Any = None,
        minor_arcsec: Any = None,
        pa_deg: Any = None,
        source_names: Any = None,
        source_ids: Any = None,
    ) -> None:
        """Reject Gaussian and malformed point-source shapes.

        The m-mode solver has no Gaussian envelope: a baseline-dependent
        envelope is not one common sky field, so adding analytic
        extended-source harmonics requires a design successor rather than a
        runtime approximation.  Until then this is the stopgap that keeps a
        Gaussian source from running as a point (owner decision D14).

        Each row is classified from its two axes alone:

        * **malformed** -- an axis is not finite, an axis is negative, or the
          minor axis is positive while the major axis is zero;
        * **Gaussian** -- otherwise, a major axis above zero, which is rime's
          own rule for a Gaussian (``major_arcsec > 0``);
        * **point** -- both axes zero (either sign of zero).

        The position angle is never read: on a zero-size source it changes
        nothing, so a nonzero ``pa_deg`` alone is not a trigger.  The
        parameter is accepted so callers can pass a whole morphology block.

        Parameters
        ----------
        major_arcsec, minor_arcsec : array_like or None
            Per-row FWHM axes in arcseconds; ``None`` means zero.
        pa_deg : array_like or None
            Per-row position angles; ignored.
        source_names, source_ids : array_like or None
            Optional per-row labels used to name offending rows.

        Raises
        ------
        radiosim.io.config_resolution.UnsupportedConfigError
            With issue ``mmode_point_morphology`` for Gaussian rows and
            ``mmode_point_morphology_malformed`` for malformed rows, each
            with its exact message and a hint naming the rows.
        """
        from radiosim.io.config_resolution import UnsupportedConfigError

        del pa_deg  # never a trigger; see the docstring
        issues = point_morphology_issues(
            major_arcsec,
            minor_arcsec,
            source_names=source_names,
            source_ids=source_ids,
        )
        if issues:
            raise UnsupportedConfigError(issues)

    # -- memory estimate -------------------------------------------

    def get_memory_estimate(  # type: ignore[override]
        self,
        *,
        n_baselines: int,
        n_frequencies: int,
        lmax: int,
        mmax: int,
        quadrature_nside: int,
        working_memory_bytes: int,
        n_antennas: int = 2,
        sidereal_samples: int | None = None,
    ) -> Any:
        """Return the seven-component m-mode memory estimate.

        The base ``VisibilitySimulator.get_memory_estimate`` reports a
        direct-RIME shape keyed by ``output_bytes``/``working_bytes``; the m-mode
        estimate must report seven named components
        separately, together with the logical and scheduled dimensions and a
        one-block minimum, so inheriting the permissive base default would
        misreport the scheduler entirely -- the same failure mode avoided for
        ``supports_polarization``.

        Raises
        ------
        ValueError
            If ``working_memory_bytes`` is below the one-block minimum, which
            This is rejected before allocation.
        """
        from radiosim.core.mmode.solver import estimate_mmode_memory

        return estimate_mmode_memory(
            n_baselines=n_baselines,
            n_frequencies=n_frequencies,
            lmax=lmax,
            mmax=mmax,
            quadrature_nside=quadrature_nside,
            working_memory_bytes=working_memory_bytes,
            n_antennas=n_antennas,
            sidereal_samples=sidereal_samples,
        )

    # -- strategy boundary -----------------------------------------

    def calculate_visibilities(
        self,
        instrument: SolverInstrumentView,
        beam_system: BeamSystem,
        source_arrays: SourceArrays,
        frequencies: np.ndarray,
        backend: ArrayBackend,
        *,
        location: Any,
        time_grid: ObservationTimeGrid,
        receptors: ResolvedReceptorSet,
        jones_terms: ResolvedJonesTerms = EMPTY_JONES_TERMS,
    ) -> Any:
        """Reject the point-only interface.

        Adding
        ``MModeSimulator.calculate_visibilities(SourceArrays, ...)`` to the
        registry would be false architecture, because HEALPix and hybrid runs
        would still bypass it.  The m-mode strategy consumes the whole
        ``SkySolveRequest`` instead, so this inherited entry point is closed
        rather than quietly delegating to a direct kernel.
        """
        raise NotImplementedError(
            "MModeSimulator consumes the whole-SkyModel SkySolveRequest through "
            "solve(request); the point-only calculate_visibilities interface is "
            "not an m-mode entry point"
        )

    def solve(self, request: SkySolveRequest) -> SkySolveOutcome:
        """Solve one full-sidereal m-mode run from the whole-sky request.

        The request's resolved ``SkyModel`` drives the harmonic sky
        coefficients, the frozen frame drives the transfer, and the exact-turn
        grid drives the synthesis; the direct point and HEALPix production
        kernels are never called.

        The ``FrameApplicabilityCertificate`` is computed in memory
        first, before any harmonic work, with both censuses over the complete
        direction ledger; the authoritative complete frozen-direct
        gate then runs before any result exists.

        Before ``solve_mmode`` is called, two stopgaps are checked here: the
        point-source shapes (the D14 stopgap, :func:`point_morphology_issues`)
        and the aperture-physics beams (:func:`aperture_physics_issues`).  A
        refused input raises ``UnsupportedConfigError`` together with every
        public-scope issue ``solve_mmode`` would itself raise, so all refusals
        are reported at once.  The checks live in this strategy, not in the
        governed solver, so they guard ``Simulator.run()`` only: a direct call
        to ``solve_mmode`` bypasses them.

        Raises
        ------
        radiosim.io.config_resolution.UnsupportedConfigError
            If a point source is Gaussian or malformed
            (``mmode_point_morphology``, ``mmode_point_morphology_malformed``),
            if a beam carries aperture-physics support legs or a Zernike
            surface (``mmode_aperture_physics``), or for any
            ``mmode_public_*`` issue.
        radiosim.core.mmode.frame.MModeHorizonUnresolved
            If either horizon census cannot be certified.
        radiosim.core.mmode.solver.MModeTruncationGateFailed
            If the every-run complete frozen-direct comparison exceeds its fixed
            limits.  Those limits are fixed bounds and are
            never widened to admit a run.
        """
        from radiosim.core.mmode import solver
        from radiosim.io.config_resolution import UnsupportedConfigError

        stopgap = (
            *_request_morphology_issues(request),
            *aperture_physics_issues(request.beam_system.state.resolved.assignments),
            *_request_fixed_polarization_issues(request),
            *receptor_frame_issues(request.receptors),
            *short_dipole_issues(request.beam_system.state.resolved.assignments),
            *_request_spectrum_block_issues(request),
        )
        if stopgap:
            public = solver._rejects_public_capability(  # pyright: ignore[reportPrivateUsage]
                request
            )
            raise UnsupportedConfigError([*cast("list[ConfigIssue]", public), *stopgap])
        return solver.solve_mmode(request)


def _has_nonzero(value: Any) -> bool:
    """Return whether a resolved Stokes payload has any non-zero element."""
    if value is None:
        return False
    array = np.atleast_1d(np.asarray(value, dtype=np.float64))
    if array.size == 0:
        return False
    finite = array[np.isfinite(array)]
    return bool(np.any(finite != 0.0))


def _axis(value: Any, n: int) -> np.ndarray:
    """Return one morphology axis as a float64 row vector; ``None`` is zero."""
    if value is None:
        return np.zeros(n, dtype=np.float64)
    return np.atleast_1d(np.asarray(value, dtype=np.float64))


def _labels(values: Any, n: int) -> list[str] | None:
    """Return per-row labels, or ``None`` when absent or not one per row."""
    if values is None:
        return None
    array = np.atleast_1d(np.asarray(values))
    if array.shape != (n,):
        return None
    return [str(value) for value in array.tolist()]


def _row_hint(
    rows: np.ndarray,
    what: str,
    names: list[str] | None,
    ids: list[str] | None,
) -> str:
    """Name the first offending rows and count the rest."""
    named: list[str] = []
    for row in rows[:_NAMED_ROWS].tolist():
        labels = [
            f"{kind} {column[row]!r}"
            for kind, column in (("name", names), ("id", ids))
            if column is not None
        ]
        named.append(f"row {row}" + (f" ({', '.join(labels)})" if labels else ""))
    count = int(rows.size)
    rest = count - len(named)
    listing = ", ".join(named) + (f", and {rest} more" if rest else "")
    noun = "point source" if count == 1 else "point sources"
    return f"{count} {noun} with {what}: {listing}."


def point_morphology_issues(
    major_arcsec: Any,
    minor_arcsec: Any,
    *,
    source_names: Any = None,
    source_ids: Any = None,
) -> tuple[ConfigIssue, ...]:
    """Return the D14 stopgap issues for one set of point-source shapes.

    See :meth:`MModeSimulator.validate_point_morphology` for the row rules.
    Row numbers are positions in the resolved point-source payload the solver
    receives, which may differ from line numbers in a catalogue file.

    Returns
    -------
    tuple of ConfigIssue
        At most one ``mmode_point_morphology`` and one
        ``mmode_point_morphology_malformed`` issue, empty when every row is a
        point.
    """
    from radiosim.io.config import ConfigIssue

    if major_arcsec is None and minor_arcsec is None:
        return ()
    n = int(np.size(major_arcsec if major_arcsec is not None else minor_arcsec))
    major = _axis(major_arcsec, n)
    minor = _axis(minor_arcsec, n)
    if major.shape != minor.shape:
        raise ValueError(
            "point morphology axes must have one value per row: "
            f"major {major.shape}, minor {minor.shape}"
        )
    finite = np.isfinite(major) & np.isfinite(minor)
    with np.errstate(invalid="ignore"):
        malformed = (
            ~finite | (major < 0.0) | (minor < 0.0) | ((major == 0.0) & (minor > 0.0))
        )
        gaussian = ~malformed & (major > 0.0)
    names = _labels(source_names, major.size)
    ids = _labels(source_ids, major.size)
    issues: list[ConfigIssue] = []
    for mask, code, message, what in (
        (
            gaussian,
            MMODE_POINT_MORPHOLOGY_CODE,
            MMODE_POINT_MORPHOLOGY_MESSAGE,
            "major axis > 0",
        ),
        (
            malformed,
            MMODE_POINT_MORPHOLOGY_MALFORMED_CODE,
            MMODE_POINT_MORPHOLOGY_MALFORMED_MESSAGE,
            "a malformed shape",
        ),
    ):
        rows = np.flatnonzero(mask)
        if rows.size:
            issues.append(
                ConfigIssue(
                    "sky_model",
                    code,
                    message,
                    _row_hint(rows, what, names, ids),
                    stage="unsupported",
                )
            )
    return tuple(issues)


def _request_morphology_issues(request: SkySolveRequest) -> tuple[ConfigIssue, ...]:
    """Apply :func:`point_morphology_issues` to the request's point payload.

    The shapes are read from ``request.source_arrays``, the payload the solver
    integrates; names and ids come from the resolved sky model's point
    metadata when it has one label per row.
    """
    arrays = request.source_arrays
    if arrays is None:
        return ()
    point = getattr(request.sky_model, "point", None)
    metadata = getattr(point, "metadata", None)
    return point_morphology_issues(
        arrays.get("major_arcsec"),
        arrays.get("minor_arcsec"),
        source_names=getattr(metadata, "source_name", None),
        source_ids=getattr(metadata, "source_id", None),
    )


def receptor_frame_issues(receptors: Any) -> tuple[ConfigIssue, ...]:
    """Return the receptor-frame stopgap issue for a resolved receptor set.

    The m-mode kernel's receptor matrix is constant in each direction's
    celestial basis, which is the ``celestial`` frame.  ``az_za`` and
    ``ludwig3`` need a per-direction rotation in the governed kernel (queue
    row 103), so they are refused here until it lands.  An omitted frame keeps
    the m-mode solver's celestial receptors, as before the setting existed.
    """
    from radiosim.io.config import ConfigIssue

    frame = getattr(receptors, "frame", None)
    if frame is None or frame == "celestial":
        return ()
    return (
        ConfigIssue(
            "receptors.frame",
            MMODE_RECEPTOR_FRAME_CODE,
            MMODE_RECEPTOR_FRAME_MESSAGE,
            stage="unsupported",
            hint=f"receptors.frame is {frame!r}.",
        ),
    )


def short_dipole_issues(assignments: Sequence[Any]) -> tuple[ConfigIssue, ...]:
    """Return the stopgap issue for antennas assigned the analytic short dipole.

    The governed public-beam rule names the full-efield FITS subset and squint;
    the analytic ``short_dipole`` is a full-efield beam the same way, so it is
    refused here until the governed m-mode change gives m-mode 2x2 beams.
    """
    from radiosim.io.config import ConfigIssue

    affected = [
        assignment.antenna_id
        for assignment in assignments
        if getattr(getattr(assignment.definition, "model", None), "kind", None)
        == "short_dipole"
    ]
    if not affected:
        return ()
    shown = ", ".join(repr(antenna.name) for antenna in affected[:_NAMED_ROWS])
    if len(affected) > _NAMED_ROWS:
        shown += f" and {len(affected) - _NAMED_ROWS} more"
    return (
        ConfigIssue(
            "beams",
            MMODE_SHORT_DIPOLE_CODE,
            MMODE_SHORT_DIPOLE_MESSAGE,
            stage="unsupported",
            hint=f"Antennas assigned the short dipole: {shown}.",
        ),
    )


def aperture_physics_issues(assignments: Sequence[Any]) -> tuple[ConfigIssue, ...]:
    """Return the aperture-physics stopgap issue for resolved beam assignments.

    No test checks the m-mode solver against an aperture-physics beam with
    support legs or a Zernike surface, which make the beam depend on azimuth
    (legs, modes with ``m != 0``) or complex (modes with even ``m``, including
    ``m = 0``), so such a beam is refused under m-mode until the governed
    m-mode change lifts it with a test.  A blockage with a central shadow and no
    support legs is accepted: it is real and axisymmetric, and its m-mode
    result was measured against the closed-form annular-pupil beam.

    Parameters
    ----------
    assignments : sequence of ResolvedBeamAssignment
        The resolved per-antenna beam assignments.

    Returns
    -------
    tuple of ConfigIssue
        One ``mmode_aperture_physics`` issue on ``beams.aperture_physics``
        whose hint names the affected antennas (the first five, then a count)
        and the refused children, or an empty tuple.
    """
    from radiosim.io.config import ConfigIssue

    affected: list[Any] = []
    legs: set[float] = set()
    modes: set[tuple[int, int]] = set()
    for assignment in assignments:
        aperture = getattr(assignment, "aperture_physics", None)
        if aperture is None:
            continue
        blockage = aperture.blockage
        assignment_legs = () if blockage is None else blockage.support_legs
        surface = aperture.zernike_surface
        if not assignment_legs and surface is None:
            continue
        affected.append(assignment.antenna_id)
        legs.update(leg.position_angle_deg for leg in assignment_legs)
        if surface is not None:
            modes.update((mode.n, mode.m) for mode in surface.modes)
    if not affected:
        return ()
    named = [
        f"number {antenna.number} ({antenna.name!r})"
        for antenna in affected[:_NAMED_ROWS]
    ]
    rest = len(affected) - len(named)
    listing = ", ".join(named) + (f", and {rest} more" if rest else "")
    noun = "antenna" if len(affected) == 1 else "antennas"
    children: list[str] = []
    if legs:
        angles = ", ".join(format(angle, "g") for angle in sorted(legs))
        children.append(f"support legs at {angles} deg")
    if modes:
        pairs = ", ".join(f"({n}, {m})" for n, m in sorted(modes))
        children.append(f"Zernike modes (n, m) {pairs}")
    hint = (
        f"{len(affected)} {noun} carry it: {listing}; refused: "
        f"{' and '.join(children)}."
    )
    return (
        ConfigIssue(
            "beams.aperture_physics",
            MMODE_APERTURE_PHYSICS_CODE,
            MMODE_APERTURE_PHYSICS_MESSAGE,
            hint,
            stage="unsupported",
        ),
    )


def _request_fixed_polarization_issues(
    request: SkySolveRequest,
) -> tuple[ConfigIssue, ...]:
    """Refuse point sources whose polarization stays fixed in Jy.

    The m-mode kernel scales every Stokes parameter of a power-law source with
    Stokes I, so a row marked by ``fixed_polarization_mask`` would be solved
    with a polarization spectrum it does not have.
    """
    from radiosim.io.config import ConfigIssue

    arrays = request.source_arrays
    if arrays is None:
        return ()
    mask = arrays.get("fixed_polarization_mask")
    if mask is None or not bool(np.any(mask)):
        return ()
    return (
        ConfigIssue(
            "sky_model",
            MMODE_FIXED_POLARIZATION_CODE,
            MMODE_FIXED_POLARIZATION_MESSAGE,
            f"{int(np.sum(mask))} source(s) carry it.",
            stage="unsupported",
        ),
    )


def _request_spectrum_block_issues(
    request: SkySolveRequest,
) -> tuple[ConfigIssue, ...]:
    """Refuse a piecewise spectrum, validity bounds or a polarization table.

    The m-mode kernel evaluates one power law per source from
    ``spectral_index``; a piecewise row carries the index of its reference
    segment there, so it would be solved as that single power law. Support
    belongs to the combined governed m-mode change (queue row 103).
    """
    from radiosim.io.config import ConfigIssue

    arrays = request.source_arrays
    if arrays is None:
        return ()
    issues: list[ConfigIssue] = []
    piecewise = arrays.get("piecewise")
    if piecewise is not None:
        issues.append(
            ConfigIssue(
                "sky_model",
                MMODE_PIECEWISE_SPECTRUM_CODE,
                MMODE_PIECEWISE_SPECTRUM_MESSAGE,
                f"{int(np.sum(piecewise.piecewise_rows))} piecewise and "
                f"{int(np.sum(piecewise.bounded_rows))} bounded source(s).",
                stage="unsupported",
            )
        )
    table = arrays.get("polarization_table")
    if table is not None:
        issues.append(
            ConfigIssue(
                "sky_model",
                MMODE_POLARIZATION_TABLE_CODE,
                MMODE_POLARIZATION_TABLE_MESSAGE,
                f"{int(np.sum(table.table_rows))} source(s) carry one.",
                stage="unsupported",
            )
        )
    return tuple(issues)


def static_public_capability_issues(
    *,
    sky_representation: str,
    jones: ResolvedJonesTerms | None,
    beam_assignments: ResolvedBeamState | None,
    receptors: Any = None,
) -> tuple[ConfigIssue, ...]:
    """Return the m-mode public-scope rejections the document alone decides.

    This calls the solver's own rule set, the one ``solve_mmode`` applies at
    ``run()``, so there is one implementation of the m-mode public scope.  It
    hands that rule set a view of the solve request that holds only what is
    known before any data is read: the requested sky representation, the
    resolved Jones inventory, and the resolved beam assignments.

    The view holds no sky payload and no source arrays.  The components rule
    therefore decides on the requested representation alone, which is
    complete: under ``point_sources`` setup refuses any sky that would still
    carry a HEALPix payload.  The spectrum rule reads the loaded point-source
    columns, so it cannot fire here and is applied at ``run()``.  The
    aperture-physics stopgap (:func:`aperture_physics_issues`) needs only the
    resolved beam assignments, so it is applied here as well.

    Parameters
    ----------
    sky_representation : str
        The resolved ``visibility.sky_representation``.
    jones : ResolvedJonesTerms or None
        The resolved optional Jones inventory, or ``None`` when it did not
        resolve; the Jones rule is then not applied (the view carries the
        empty inventory) and the caller must say so.
    beam_assignments : ResolvedBeamState or None
        The resolved per-antenna beam assignments (no beam file opened), or
        ``None`` when they did not resolve; the beam rule is then not applied.
    receptors : ResolvedReceptorSet or None
        The resolved receptor set, or ``None`` when it did not resolve; the
        receptor-frame rule is then not applied.

    Returns
    -------
    tuple of ConfigIssue
        The ``mmode_public_*`` issues and any ``mmode_aperture_physics``,
        ``mmode_short_dipole`` or ``mmode_receptor_frame`` issue, empty when
        none applies.
    """
    from types import SimpleNamespace

    from radiosim.core.mmode import solver

    resolved_beams: object = (
        SimpleNamespace(assignments=())
        if beam_assignments is None
        else beam_assignments
    )
    view = SimpleNamespace(
        sky_representation=sky_representation,
        sky_model=None,
        source_arrays=None,
        jones=EMPTY_JONES_TERMS if jones is None else jones,
        beam_system=SimpleNamespace(state=SimpleNamespace(resolved=resolved_beams)),
    )
    issues = solver._rejects_public_capability(  # pyright: ignore[reportPrivateUsage]
        cast("SkySolveRequest", view)
    )
    aperture = (
        ()
        if beam_assignments is None
        else (
            *aperture_physics_issues(beam_assignments.assignments),
            *short_dipole_issues(beam_assignments.assignments),
        )
    )
    return (
        *cast("list[ConfigIssue]", issues),
        *aperture,
        *receptor_frame_issues(receptors),
    )
