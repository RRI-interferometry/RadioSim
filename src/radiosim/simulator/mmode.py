"""The m-mode forward simulator (full Stokes).

The bounded science driver is a HERA-like, fixed-zenith drift-scan survey
requiring repeated full-sidereal visibility evaluation, with direct-RIME agreement on small
polarized skies and controlled spherical-harmonic truncation error.  The
production name is ``execution.simulator: mmode``, and it is a **second complete
forward model**, not a Jones term, a point-source optimization, a map maker, or a
new name for the existing direct sum.

``supports_polarization`` is explicitly overridden, because a new simulator
registry entry may not inherit the base class's permissive default; it is
``True`` because the full-Stokes harmonic cubes of point, Gaussian, HEALPix and
hybrid skies agree with independent horizon-free direct sums
(``tests/unit/test_core/test_mmode_*.py``).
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

from typing import TYPE_CHECKING, Any, Final, cast

import numpy as np

from radiosim.core.iers import runs_under_pinned_earth_orientation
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
    "MMODE_GAUSSIAN_EXTENT_CODE",
    "MMODE_GAUSSIAN_EXTENT_MESSAGE",
    "MMODE_OFFSET_DUAL_REFLECTOR_CODE",
    "MMODE_OFFSET_DUAL_REFLECTOR_MESSAGE",
    "MMODE_OFFSET_REFLECTOR_CODE",
    "MMODE_OFFSET_REFLECTOR_MESSAGE",
    "MMODE_POINT_MORPHOLOGY_MALFORMED_CODE",
    "MMODE_POINT_MORPHOLOGY_MALFORMED_MESSAGE",
    "MModeSimulator",
    "point_morphology_issues",
    "static_public_capability_issues",
]

#: The exact ``mmode_point_morphology_malformed`` code and message.
MMODE_POINT_MORPHOLOGY_MALFORMED_CODE: Final = "mmode_point_morphology_malformed"
MMODE_POINT_MORPHOLOGY_MALFORMED_MESSAGE: Final = (
    "execution.simulator='mmode' refuses a malformed point-source shape: a "
    "positive minor axis with a zero major axis, a negative axis, or a "
    "non-finite axis is neither a point nor a Gaussian; correct the shape."
)

#: The exact ``mmode_gaussian_extent`` code and message.
MMODE_GAUSSIAN_EXTENT_CODE: Final = "mmode_gaussian_extent"
MMODE_GAUSSIAN_EXTENT_MESSAGE: Final = (
    "execution.simulator='mmode' integrates a Gaussian source on its "
    "orthographic tangent plane, and this source is too extended for it: its "
    "quadrature reaches beyond the plane's hemisphere or needs more nodes than "
    "the solver allows; use rime or a smaller source."
)

#: The exact ``mmode_offset_reflector`` code and message (D18 L3).
MMODE_OFFSET_REFLECTOR_CODE: Final = "mmode_offset_reflector"
MMODE_OFFSET_REFLECTOR_MESSAGE: Final = (
    "execution.simulator='mmode' does not support beams.model.offset_reflector: "
    "its two displaced circular hands have not been checked against the direct "
    "solver under m-mode; use rime or remove the block."
)

#: The exact ``mmode_offset_dual_reflector`` code and message (row 30).
MMODE_OFFSET_DUAL_REFLECTOR_CODE: Final = "mmode_offset_dual_reflector"
MMODE_OFFSET_DUAL_REFLECTOR_MESSAGE: Final = (
    "execution.simulator='mmode' does not support beams.model.kind="
    "'offset_dual_reflector': its response is a full matrix outside the scalar and "
    "full-efield beams the m-mode solver was verified with; use rime."
)


#: How many offending rows a morphology hint names before it only counts.
_NAMED_ROWS: Final = 5


class MModeSimulator(VisibilitySimulator):
    """The m-mode forward simulator, in its full-Stokes scope.

    Examples
    --------
    >>> from radiosim.simulator import get_simulator
    >>> sim = get_simulator("mmode")
    >>> print(sim.name, sim.supports_polarization, sim.supports_gpu)
    mmode True False
    """

    #: Explicitly overridden, never inherited from the permissive base default.
    #: It is ``True`` because the full-Stokes harmonic cubes of point, Gaussian,
    #: HEALPix and hybrid skies agree with independent horizon-free direct sums;
    #: a polarized capability is a statement about which sky the solver
    #: integrates and is never a speed or device claim.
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

    def validate_point_morphology(
        self,
        *,
        major_arcsec: Any = None,
        minor_arcsec: Any = None,
        pa_deg: Any = None,
        source_names: Any = None,
        source_ids: Any = None,
    ) -> None:
        """Reject malformed point-source shapes.

        Gaussian sources are integrated by the solver as the quadrature cloud
        of :func:`radiosim.core.mmode.solver.gaussian_cloud`.  A shape that is
        neither a point nor a Gaussian is refused.  Each row is classified from
        its two axes alone:

        * **malformed** -- an axis is not finite, an axis is negative, or the
          minor axis is positive while the major axis is zero;
        * **Gaussian** -- otherwise, a major axis above zero, which is rime's
          own rule for a Gaussian (``major_arcsec > 0``);
        * **point** -- both axes zero (either sign of zero).

        The position angle is never read here: on a zero-size source it changes
        nothing.  The parameter is accepted so callers can pass a whole
        morphology block.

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
            With issue ``mmode_point_morphology_malformed`` for malformed rows,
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

        Before ``solve_mmode`` is called, malformed point-source shapes
        (:func:`point_morphology_issues`) and Gaussian sources too extended for
        the solver's quadrature cloud (``mmode_gaussian_extent``) are refused,
        together with every
        public-scope issue ``solve_mmode`` would itself raise, so all refusals
        are reported at once.  An ``array_reference`` receptor geometry whose
        largest feed-angle error at the sources exceeds its stated tolerance is
        refused next (:func:`_refuse_shared_geometry`), and so is an
        ``array_reference`` ``Z`` with an antenna on or above the ionosphere's
        shell (:func:`_refuse_antennas_above_shell`).  These checks live in this
        strategy, not in the governed solver, so they guard ``Simulator.run()``
        only: a direct call to ``solve_mmode`` bypasses them.

        Raises
        ------
        radiosim.io.config_resolution.UnsupportedConfigError
            If a point source has a malformed shape
            (``mmode_point_morphology_malformed``), a Gaussian is too extended
            (``mmode_gaussian_extent``), or a Jones term is not stationary in
            the frozen frame.
        radiosim.core.receptor.InvalidReceptorConfigError
            If ``receptors.array_reference_tolerance`` does not cover the run.
        radiosim.core.jones_errors.InvalidJonesConfigError
            If an ``array_reference`` ``Z`` has an antenna on or above its shell.
        radiosim.core.mmode.frame.MModeHorizonUnresolved
            If either horizon census cannot be certified.
        radiosim.core.mmode.solver.MModeTruncationGateFailed
            If the every-run complete frozen-direct comparison exceeds its fixed
            limits.  Those limits are fixed bounds and are
            never widened to admit a run.
        """
        from radiosim.core.mmode import solver
        from radiosim.io.config_resolution import UnsupportedConfigError

        _refuse_tabulated_receptors(request.receptors)
        _refuse_single_feeds(request.receptors)
        _refuse_general_feed_pairs(request.receptors)
        shapes = _request_morphology_issues(request)
        if not shapes:
            shapes = _request_gaussian_extent_issues(request)
        shapes = (
            *shapes,
            *_offset_reflector_issues(request.beam_system.state.resolved),
        )
        public = solver._rejects_public_capability(  # pyright: ignore[reportPrivateUsage]
            request
        )
        if public or shapes:
            raise UnsupportedConfigError([*cast("list[ConfigIssue]", public), *shapes])
        _refuse_shared_geometry(request)
        _refuse_antennas_above_shell(request)
        return solver.solve_mmode(request)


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
    """Return the malformed-shape issue for one set of point-source shapes.

    See :meth:`MModeSimulator.validate_point_morphology` for the row rules.
    Row numbers are positions in the resolved point-source payload the solver
    receives, which may differ from line numbers in a catalogue file.

    Returns
    -------
    tuple of ConfigIssue
        At most one ``mmode_point_morphology_malformed`` issue, empty when
        every row is a point or a Gaussian.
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
    rows = np.flatnonzero(malformed)
    if not rows.size:
        return ()
    return (
        ConfigIssue(
            "sky_model",
            MMODE_POINT_MORPHOLOGY_MALFORMED_CODE,
            MMODE_POINT_MORPHOLOGY_MALFORMED_MESSAGE,
            _row_hint(
                rows,
                "a malformed shape",
                _labels(source_names, major.size),
                _labels(source_ids, major.size),
            ),
            stage="unsupported",
        ),
    )


def _request_gaussian_extent_issues(
    request: SkySolveRequest,
) -> tuple[ConfigIssue, ...]:
    """Refuse Gaussian sources the solver's quadrature cloud cannot integrate.

    Each Gaussian is built exactly as the solver builds it
    (:func:`radiosim.core.mmode.solver.gaussian_cloud`, at the run's
    wavenumber); a source whose cloud cannot be built is named.
    """
    from radiosim.core.mmode import solver
    from radiosim.io.config import ConfigIssue

    arrays = request.source_arrays
    if arrays is None or arrays.get("major_arcsec") is None or request.mmode is None:
        return ()
    major = np.deg2rad(np.asarray(arrays["major_arcsec"], dtype=np.float64) / 3600.0)
    rows = np.flatnonzero(major > 0.0)
    if not rows.size:
        return ()
    minor_values = arrays.get("minor_arcsec")
    minor = (
        np.zeros_like(major)
        if minor_values is None
        else np.deg2rad(np.asarray(minor_values, dtype=np.float64) / 3600.0)
    )
    wavenumber = solver.gaussian_cloud_wavenumber(
        lmax=int(request.mmode.lmax),
        baseline_vectors_enu_m=np.asarray(request.instrument.baseline_vectors_enu_m),
        diameters_m=np.asarray(request.instrument.diameters_m),
        frequencies_hz=np.asarray(request.frequencies, dtype=np.float64),
    )
    ra = np.asarray(arrays["ra_rad"], dtype=np.float64)
    dec = np.asarray(arrays["dec_rad"], dtype=np.float64)
    failed: list[int] = []
    for row in rows.tolist():
        try:
            _ = solver.gaussian_cloud(
                ra_rad=float(ra[row]),
                dec_rad=float(dec[row]),
                major_fwhm_rad=float(major[row]),
                minor_fwhm_rad=float(minor[row]),
                position_angle_rad=0.0,
                wavenumber_rad=wavenumber,
            )
        except ValueError:
            failed.append(int(row))
    if not failed:
        return ()
    point = getattr(request.sky_model, "point", None)
    metadata = getattr(point, "metadata", None)
    return (
        ConfigIssue(
            "sky_model",
            MMODE_GAUSSIAN_EXTENT_CODE,
            MMODE_GAUSSIAN_EXTENT_MESSAGE,
            _row_hint(
                np.asarray(failed),
                "a Gaussian too extended for m-mode",
                _labels(getattr(metadata, "source_name", None), ra.size),
                _labels(getattr(metadata, "source_id", None), ra.size),
            ),
            stage="unsupported",
        ),
    )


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


#: The refusal code of a single-feed antenna under the m-mode strategy.
MMODE_SINGLE_FEED_CODE = "mmode_single_feed"
MMODE_SINGLE_FEED_MESSAGE = (
    "execution.simulator 'mmode' cannot carry a single-feed antenna "
    "(receptors.*.single_feed): its receptor cells build a two-feed C and "
    "publish all four products. Use execution.simulator 'rime'."
)


#: The refusal code of a receptor tabulated against frequency.
MMODE_RECEPTOR_TABLE_CODE = "mmode_receptor_frequency_table"
MMODE_RECEPTOR_TABLE_MESSAGE = (
    "execution.simulator 'mmode' cannot carry a receptor tabulated against "
    "frequency (receptors.*.feeds.frequency_table or "
    "receptors.*.single_feed.frequency_table): its receptor cells build one C per "
    "antenna for the whole band. Use execution.simulator 'rime'."
)


def _refuse_tabulated_receptors(receptors: ResolvedReceptorSet) -> None:
    """Refuse a frequency-tabulated receptor before any m-mode work.

    The governed receptor cells (``core/mmode/transfer.py``) build each
    antenna's ``C`` once, from a basis and one feed rotation, and apply it to
    every channel.

    Raises
    ------
    radiosim.io.config_resolution.UnsupportedConfigError
        Code :data:`MMODE_RECEPTOR_TABLE_CODE`.
    """
    from radiosim.io.config import ConfigIssue
    from radiosim.io.config_resolution import UnsupportedConfigError

    if any(
        receptor.feed_table is not None
        for receptor in receptors.receptor_by_antenna.values()
    ):
        raise UnsupportedConfigError(
            [
                ConfigIssue(
                    "receptors",
                    MMODE_RECEPTOR_TABLE_CODE,
                    MMODE_RECEPTOR_TABLE_MESSAGE,
                    stage="unsupported",
                )
            ]
        )


def _refuse_single_feeds(receptors: ResolvedReceptorSet) -> None:
    """Refuse any single-feed antenna before the m-mode solver does any work.

    The governed receptor cells (``core/mmode/transfer.py``) build a 2x2 ``C``
    from each antenna's basis and feed rotation and publish all four products;
    a one-receptor antenna would be given a second feed it does not have.

    Raises
    ------
    radiosim.io.config_resolution.UnsupportedConfigError
        Code :data:`MMODE_SINGLE_FEED_CODE`, when any antenna has one receptor.
    """
    from radiosim.io.config import ConfigIssue
    from radiosim.io.config_resolution import UnsupportedConfigError

    if receptors.has_single_feed:
        raise UnsupportedConfigError(
            [
                ConfigIssue(
                    "receptors",
                    MMODE_SINGLE_FEED_CODE,
                    MMODE_SINGLE_FEED_MESSAGE,
                    stage="unsupported",
                )
            ]
        )


def _refuse_general_feed_pairs(receptors: ResolvedReceptorSet) -> None:
    """Refuse a general feed pair before any m-mode work.

    The governed receptor cells (``core/mmode/transfer.py``) rebuild each
    antenna's ``C`` from its basis and feed rotation alone, so a general
    pair's ellipses would be dropped without notice.

    Raises
    ------
    radiosim.core.receptor.UnsupportedFeedGeometryError
        Any antenna carries a general feed pair.
    """
    from radiosim.core.receptor import UnsupportedFeedGeometryError

    general = [
        antenna.name
        for antenna, receptor in receptors.receptor_by_antenna.items()
        if receptor.feed_pair is not None
    ]
    if general:
        raise UnsupportedFeedGeometryError(
            "execution.simulator 'mmode' cannot carry a general feed pair "
            "(receptors.*.feeds), set for antenna(s) "
            f"{', '.join(repr(name) for name in general)}: its receptor cells "
            "rebuild an ideal C from the basis and feed rotation alone. Use "
            "execution.simulator 'rime', or the ideal basis/feed_rotation_deg form."
        )


def _refuse_antennas_above_shell(request: SkySolveRequest) -> None:
    """Refuse an ``array_reference`` ``Z`` with an antenna on or above its shell.

    Under ``rime`` such an antenna keeps a finite slant-column bound for the
    directions whose ray from it meets the shell's sphere.  The harmonic solver
    evaluates ``Z`` on its own quadrature directions, through the same bound, and
    has not been cleared for that: it refused every such antenna before the bound
    became one per direction, and still does, here rather than inside the solve.
    (``per_antenna`` refuses such an antenna at setup, under either solver.)

    Raises
    ------
    radiosim.core.jones_errors.InvalidJonesConfigError
        An antenna row of an ``array_reference`` ``Z`` is on or above the shell.
    """
    from radiosim.core.jones.ionosphere import (
        IonosphereJones,
        antenna_sphere_height_m,
    )
    from radiosim.core.jones_errors import InvalidJonesConfigError

    for term in request.jones.chain_terms:
        if type(term) is not IonosphereJones or term.antenna_geometry != (
            "array_reference"
        ):
            continue
        above = term.antennas_on_or_above_shell
        if not above:
            continue
        heights = antenna_sphere_height_m(request.instrument.positions_enu_m)
        named = ", ".join(
            f"{request.instrument.antenna_names[row]!r} at {float(heights[row]):.6g} m"
            for row in above
        )
        raise InvalidJonesConfigError(
            "jones.Z.antenna_geometry: execution.simulator 'mmode' refuses an "
            "'array_reference' ionosphere with an antenna on or above its shell "
            f"({term.shell_height_m:.6g} m): {named}. Use execution.simulator "
            "'rime', which bounds the error per direction, or correct those "
            "antennas' positions."
        )


@runs_under_pinned_earth_orientation
def _refuse_shared_geometry(request: SkySolveRequest) -> None:
    """Apply ``receptors.array_reference_tolerance`` to the run's point sources.

    The harmonic solver evaluates the receptor frame over the whole sphere, where
    the ``az_za`` bound has no limit, while the error in the result is the one at
    the sources.  The bound is therefore taken as the direct solver takes it: at
    each source above the horizon, at each time sample, in Astropy's ``AltAz``.  A
    Gaussian counts at its centre.

    Raises
    ------
    radiosim.core.receptor.InvalidReceptorConfigError
        The largest possible feed-angle error exceeds the stated one.
    """
    arrays = request.source_arrays
    if arrays is None or request.receptors.array_reference_tolerance_rad is None:
        return
    from importlib import import_module

    from radiosim.core.jones.directions import DirectionBatch
    from radiosim.core.visibility import (
        _host_direction_cosines,  # pyright: ignore[reportPrivateUsage]
        _host_preprocess_time_step,  # pyright: ignore[reportPrivateUsage]
        build_receptor_frame_term,
    )

    term = build_receptor_frame_term(
        instrument=request.instrument,
        receptors=request.receptors,
        beam_system=request.beam_system,
        location=request.location,
    )
    if term is None:
        return
    # An untyped library, held as ``Any`` (the repository's pattern for them).
    coordinates: Any = import_module("astropy.coordinates")
    sources: Any = coordinates.SkyCoord(
        ra=np.asarray(arrays["ra_rad"], dtype=np.float64),
        dec=np.asarray(arrays["dec_rad"], dtype=np.float64),
        unit="rad",
        frame="icrs",
    )
    selected = sorted(
        {
            request.instrument.row_for_number(number)
            for pair in request.instrument.selected_pairs
            for number in pair
        }
    )
    times: Any = request.time_grid.as_astropy()
    for time_idx, time in enumerate(times):
        _, altitude, azimuth = _host_preprocess_time_step(
            sources, time, request.location
        )
        east, north, up = _host_direction_cosines(altitude, azimuth)
        directions = DirectionBatch.from_horizontal(
            alt_rad=altitude,
            az_rad=azimuth,
            dir_l=east,
            dir_m=north,
            dir_n=up,
            latitude_rad=float(request.location.lat.rad),
            local_sidereal_time_rad=0.0,
        )
        for row in selected:
            term.reject_shared_geometry(row, directions, time_idx)


def static_public_capability_issues(
    *,
    sky_representation: str,
    jones: ResolvedJonesTerms | None,
    beam_assignments: ResolvedBeamState | None,
) -> tuple[ConfigIssue, ...]:
    """Return the m-mode public-scope rejections the document alone decides.

    This calls the solver's own rule set, the one ``solve_mmode`` applies at
    ``run()``, so there is one implementation of the m-mode public scope.  It
    hands that rule set a view of the solve request that holds only what is
    known before any data is read: the requested sky representation, the
    resolved Jones inventory, and the resolved beam assignments.

    The view holds no sky payload and no source arrays; the rules need
    neither: they read the resolved Jones inventory and the beam assignments.
    The elevation conditions of ``T`` and ``Z`` need the sky and are applied by
    the solver.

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

    Returns
    -------
    tuple of ConfigIssue
        The stationarity and beam issues, empty when none applies.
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
    return (
        *cast("list[ConfigIssue]", issues),
        *_offset_reflector_issues(resolved_beams),
    )


def _offset_reflector_issues(resolved_beams: object) -> tuple[ConfigIssue, ...]:
    """Return the offset-optics issue of the first antenna that carries one.

    The refusal lives in this strategy because the governed solver's public
    rule set cannot change here; it joins that rule set's issues in both the
    ``run()`` check and the document-level check.
    """
    from radiosim.io.config import ConfigIssue

    for assignment in getattr(resolved_beams, "assignments", ()):
        model = getattr(getattr(assignment, "definition", None), "model", None)
        if getattr(model, "offset_reflector", None) is not None:
            return (
                ConfigIssue(
                    "beams",
                    MMODE_OFFSET_REFLECTOR_CODE,
                    MMODE_OFFSET_REFLECTOR_MESSAGE,
                    stage="unsupported",
                ),
            )
        if getattr(model, "kind", None) == "offset_dual_reflector":
            return (
                ConfigIssue(
                    "beams",
                    MMODE_OFFSET_DUAL_REFLECTOR_CODE,
                    MMODE_OFFSET_DUAL_REFLECTOR_MESSAGE,
                    stage="unsupported",
                ),
            )
    return ()
