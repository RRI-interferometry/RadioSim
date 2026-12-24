# radiosim/core/visibility.py
"""
Visibility calculation using the Radio Interferometer Measurement Equation (RIME).

Implements the direct-sum Jones/coherency calculation used by the high-level
analytic-beam path. Backend selection is explicit, but this module does not
claim complete accelerator coverage for the full simulation workflow.
"""

import enum
import logging
from collections.abc import Callable, Sequence
from importlib import import_module
from typing import TYPE_CHECKING, Any, Final

if TYPE_CHECKING:
    from radiosim.core.instrument_adapters import SolverInstrumentView
    from radiosim.core.sky.containers.model import SourceArrays
    from radiosim.core.time_grid import ObservationTimeGrid

import numpy as np
from typing_extensions import override

# Import backend abstraction
from radiosim.backends import ArrayBackend
from radiosim.core.beam import BeamSystem
from radiosim.core.contraction import (
    ChannelOperands,
    TimeStep,
    baseline_contraction_for,
    block_phase,
    channel_blocks,
    contract_channel_block,
    feed_smearing_at,
    time_blocks,
)
from radiosim.core.gaussian_morphology import icrs_tangent_axes_enu, source_tangent_uv
from radiosim.core.gaussian_sphere import (
    GAUSSIAN_SOURCE_MODELS,
    carries_gaussians,
    expand_gaussian_sources,
    run_wavenumber,
)
from radiosim.core.iers import (
    require_iers_coverage,
    runs_under_pinned_earth_orientation,
)
from radiosim.core.instrument import AntennaId
from radiosim.core.instrument_adapters import InstrumentAdapterInvariantError

# Import Jones matrix framework
from radiosim.core.jones import (
    JonesChain,
    JonesTerm,
)
from radiosim.core.jones.antenna_geometry import apparent_celestial_pole
from radiosim.core.jones.baseline_errors import (
    BaselineFactors,
    evaluate_baseline_factors,
    smears_feed_products,
)
from radiosim.core.jones.directions import (
    DirectionBatch,
)
from radiosim.core.jones.evaluate import JonesTermMemo, evaluate_antenna_jones
from radiosim.core.jones.geometric import uvw_in_wavelengths
from radiosim.core.jones.parallactic import (
    ParallacticAngleJones,
)
from radiosim.core.jones.receptor import BasisTransformJones, ReceptorConfigJones
from radiosim.core.jones_terms import (
    CANONICAL_CHAIN_ORDER,
    EMPTY_JONES_TERMS,
    ResolvedJonesTerms,
)
from radiosim.core.phase_center import TrackedPhaseCenter
from radiosim.core.phase_center import (
    phase_center_enu as tracked_phase_center_enu,
)
from radiosim.core.phase_center import (
    require_tracked_phase_center as _require_tracked_phase_center,
)

# Import polarization utilities
from radiosim.core.polarization import (
    stokes_to_coherency,
)
from radiosim.core.polarization_transport import (
    icrs_tangent_basis_angle,
    transport_linear_stokes,
)
from radiosim.core.precision import PHASE_PATH_REAL_DTYPE
from radiosim.core.receptor import (
    ReceptorFrameAntenna,
    ResolvedReceptorSet,
    receptor_frame_plan,
    receptor_local_frames,
    receptor_shared_geometry,
)
from radiosim.core.runtime_config import ResolvedSolverExecutionConfig
from radiosim.core.sky.containers.constants import C_LIGHT
from radiosim.core.solver_partition import (
    SERIAL_SOLVER_EXECUTION,
    execute_time_blocks,
    require_solver_execution,
)
from radiosim.core.source_bucketing import (
    PRODUCTION_SOURCE_BUCKET_POLICY,
    _pad_host_repeated,
    _pad_host_zeros,
    _pad_reference_frequencies,
    _require_source_bucket_policy,
    _resolve_source_bucket,
)
from radiosim.jobs.hooks import checkpoint_share

# astropy ships no type information; the same objects, taken as ``Any``.
u: Any = import_module("astropy.units")
AltAz: Any = import_module("astropy.coordinates").AltAz
SkyCoord: Any = import_module("astropy.coordinates").SkyCoord

logger = logging.getLogger(__name__)

#: The factors of a run that configured no baseline-dependent term: both
#: ``None``, so every ``is not None`` guard below is false and no optional
#: baseline-factor multiplication is executed.
EMPTY_BASELINE_FACTORS = BaselineFactors()


def _require_backend(backend: object) -> ArrayBackend:
    if not isinstance(backend, ArrayBackend):
        raise TypeError("backend must be an ArrayBackend")
    return backend


def _require_receptors(receptors: object) -> ResolvedReceptorSet:
    if type(receptors) is not ResolvedReceptorSet:
        raise TypeError(
            "receptors must be an exact ResolvedReceptorSet from resolve_receptors()"
        )
    return receptors


def _require_jones_terms(jones_terms: object) -> ResolvedJonesTerms:
    """Accept only the exact resolved inventory, never raw configuration.

    The type check is structural: a solver that accepted an untyped ``dict``
    would have no way to know whether a term had been validated.  A ``ResolvedJonesTerms`` can only come from
    :func:`~radiosim.core.jones_terms.resolve_jones_terms`.
    """
    if type(jones_terms) is not ResolvedJonesTerms:
        raise TypeError(
            "jones_terms must be an exact ResolvedJonesTerms from resolve_jones_terms()"
        )
    return jones_terms


def _require_gaussian_source_model(value: object, source_arrays: Any) -> bool:
    """Whether this run integrates its Gaussian sources on the sphere.

    The model has two legitimate readings, so a catalogue with a Gaussian row
    and no stated model raises; without one the model changes nothing.
    """
    if value is not None and (
        type(value) is not str or value not in GAUSSIAN_SOURCE_MODELS
    ):
        raise ValueError(
            "gaussian_source_model must be one of "
            f"{', '.join(repr(name) for name in GAUSSIAN_SOURCE_MODELS)}"
        )
    if not carries_gaussians(source_arrays):
        return False
    if value is None:
        raise ValueError(
            "gaussian_source_model is required when the sky has Gaussian sources: "
            "'flat_envelope' or 'sphere_exact'"
        )
    return value == "sphere_exact"


def _require_frequencies(frequencies: object) -> np.ndarray:
    if type(frequencies) is not np.ndarray:
        raise TypeError("frequencies must be an exact numpy.ndarray")
    if (
        frequencies.dtype != np.dtype("float64")
        or frequencies.ndim != 1
        or frequencies.size == 0
        or not np.all(np.isfinite(frequencies))
        or not np.all(frequencies > 0.0)
        or not np.all(np.diff(frequencies) > 0.0)
    ):
        raise ValueError(
            "frequencies must be a nonempty, finite, positive, strictly "
            "increasing float64 array"
        )
    return frequencies


def _host_preprocess_time_step(
    source_coords: Any,
    obstime: Any,
    location: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Named host-preprocessing stage for one time step.

    This stage is named
    rather than left implicit: it is the boundary below which the solver runs on
    the host regardless of the selected backend, because it calls into astropy's
    ``ICRS`` -> ``AltAz`` machinery, which has no backend-agnostic form. Its
    outputs -- the horizon mask and the two visible-direction angle arrays --
    are host ``float64`` arrays that the caller hands to ``backend.asarray``
    exactly once per time step.
    The transform depends on UT1-UTC and polar motion, so it is only ever
    reached inside the solver entry point's pinned Earth-orientation context
    (:func:`radiosim.core.iers.pinned_earth_orientation`).

    Returns
    -------
    tuple of ndarray
        ``(above_horizon, altitude_rad_visible, azimuth_rad_visible)``.
    """
    altaz = source_coords.transform_to(AltAz(obstime=obstime, location=location))
    az_rad = altaz.az.rad
    alt_rad = altaz.alt.rad
    above_horizon = alt_rad > 0
    return above_horizon, alt_rad[above_horizon], az_rad[above_horizon]


#: At most this many (time, source) pairs go through one astropy transform.
#: Large enough that a run of up to about 500 steps of 1000 sources is one
#: transform, small enough that astropy's intermediates stay near 100 MB.
_HORIZONTAL_CHUNK_PAIRS: Final = 1 << 19


class _HostHorizontalRange:
    """:func:`_host_preprocess_time_step` for consecutive time steps at once.

    A solver worker asks for its time indices in increasing order.  The
    ``ICRS`` -> ``AltAz`` transform is made for several of them in one astropy
    call (the steps x sources grid, at most :data:`_HORIZONTAL_CHUNK_PAIRS`
    pairs), which costs about as much as one step's call.  Each value is the
    same ERFA arithmetic on the same inputs as the one-step call, element by
    element, so the result is the same to the bit; the solver tests compare the
    cubes byte for byte.  Same Earth-orientation rule as the one-step stage: it
    runs only inside the solver's pinned context.
    """

    __slots__ = (
        "_alt",
        "_az",
        "_chunk",
        "_coords",
        "_lo",
        "_location",
        "_stop",
        "_times",
    )

    def __init__(
        self,
        coords: Any,
        sample_times: Any,
        location: Any,
        *,
        stop: int,
        n_sources: int,
    ) -> None:
        self._coords = coords
        self._times = sample_times
        self._location = location
        self._stop = stop
        self._chunk = max(1, _HORIZONTAL_CHUNK_PAIRS // max(1, n_sources))
        self._lo = 0
        self._alt: np.ndarray | None = None
        self._az: np.ndarray | None = None

    def at(self, time_idx: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(above_horizon, altitude_rad_visible, azimuth_rad_visible)``."""
        if self._alt is None or not (
            self._lo <= time_idx < self._lo + self._alt.shape[0]
        ):
            stop = min(self._stop, time_idx + self._chunk)
            # A (steps, 1) obstime broadcasts against the (sources,) coordinates.
            altaz = self._coords.transform_to(
                AltAz(obstime=self._times[time_idx:stop, None], location=self._location)
            )
            steps = stop - time_idx
            alt = np.asarray(altaz.alt.rad)
            az = np.asarray(altaz.az.rad)
            # A one-dimensional answer is the same for every step (a coordinate
            # object that does not broadcast over obstime).
            self._lo = time_idx
            self._alt = (
                alt if alt.ndim == 2 else np.broadcast_to(alt, (steps, alt.size))
            )
            self._az = az if az.ndim == 2 else np.broadcast_to(az, (steps, az.size))
        assert self._az is not None
        alt_rad = self._alt[time_idx - self._lo]
        az_rad = self._az[time_idx - self._lo]
        above_horizon = alt_rad > 0
        return above_horizon, alt_rad[above_horizon], az_rad[above_horizon]


def _host_direction_cosines(
    altitude_rad: np.ndarray,
    azimuth_rad: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Direction cosines ``(l, m, n)`` in the local ENU frame, on the host.

    The second half of the host-preprocessing stage: a fixed-cost
    trigonometric transform of the astropy output, evaluated once per time step
    and then transferred once.
    """
    return (
        np.cos(altitude_rad) * np.sin(azimuth_rad),
        np.cos(altitude_rad) * np.cos(azimuth_rad),
        np.sin(altitude_rad),
    )


class _BuildFrameTerm(enum.Enum):
    """``_build_jones_chain``'s "build the frame term here" default.

    Distinct from ``None`` (no frame rotation), so a caller that already built
    the term once per solve never rebuilds it per step.
    """

    BUILD = "build"


_BUILD_FRAME_TERM: Final = _BuildFrameTerm.BUILD


class _ResolvedBeamJones(JonesTerm):
    """Private E-Jones adapter over one canonical :class:`BeamSystem`.

    One adapter per ``(time, frequency)`` step, shared by both solvers, holding
    the per-handler evaluation cache that the HEALPix path used to keep in the
    solver: a beam handler is evaluated once per direction batch no matter how
    many antennas are assigned to it, and the per-antenna receptor factors are
    applied afterwards by the ``C`` and ``H`` chain terms rather than folded in
    here.  Keeping the cache inside the adapter -- whose lifetime is exactly one
    ``(time, frequency)`` step -- is also what keeps it thread-safe under
    ``execution.workers > 1``: solver workers own disjoint time ranges and
    therefore disjoint adapters.

    The adapter also owns the boresight computation: once per
    antenna and step it derives the antenna's resolved boresight, its apparent
    hour angle and declination through the same accepted inverse horizontal
    transform ``DirectionBatch`` uses, and the accepted parallactic angle, and
    hands both values to the beam runtime.  Because each adapter's lifetime is
    exactly one step, the time dependence of a rotating mount's ``beta_feed``
    never crosses a cache boundary.
    """

    def __init__(
        self,
        *,
        beam_system: BeamSystem,
        instrument: "SolverInstrumentView",
        altitude_rad: np.ndarray,
        azimuth_rad: np.ndarray,
        frequency_hz: float,
        time_mjd: float,
        location: Any = None,
    ) -> None:
        from radiosim.core.instrument_adapters import SolverInstrumentView

        if type(beam_system) is not BeamSystem:
            raise TypeError("beam_system must be an exact BeamSystem")
        if type(instrument) is not SolverInstrumentView:
            raise TypeError("instrument must be a SolverInstrumentView")
        altitude = np.array(altitude_rad, dtype=np.float64, copy=True, order="C")
        azimuth = np.array(azimuth_rad, dtype=np.float64, copy=True, order="C")
        if altitude.ndim != 1 or azimuth.ndim != 1 or altitude.shape != azimuth.shape:
            raise ValueError(
                "altitude_rad and azimuth_rad must be equal-shape one-dimensional "
                "arrays"
            )
        altitude.setflags(write=False)
        azimuth.setflags(write=False)
        self._beam_system = beam_system
        self._instrument = instrument
        self._altitude_rad = altitude
        self._azimuth_rad = azimuth
        self._frequency_hz = float(frequency_hz)
        self._time_mjd = float(time_mjd)
        self._handler_by_antenna = dict(beam_system.state.assignment_handler_ids)
        self._handler_cache: dict[str, Any] = {}
        self._device_cache: dict[tuple[str, str], Any] = {}
        self._location = location

    @property
    @override
    def name(self) -> str:
        return "E"

    @property
    @override
    def is_direction_dependent(self) -> bool:
        return True

    @property
    @override
    def term_status(self) -> str:
        """``"implemented"``: E is the canonical ``BeamSystem``, evaluated.

        The adapter is private rather than exported: the beam is
        owned by ``BeamSystem``, and a second exported beam class would be the
        second beam pathway, which is not allowed.
        """
        return "implemented"

    def _antenna_id(self, antenna_idx: int) -> AntennaId:
        if type(antenna_idx) is not int:
            raise InstrumentAdapterInvariantError("antenna_idx must be an integer")
        try:
            number = self._instrument.antenna_numbers[antenna_idx]
            name = self._instrument.antenna_names[antenna_idx]
        except IndexError as exc:
            raise InstrumentAdapterInvariantError(
                f"antenna row {antenna_idx} is absent from the solver instrument view"
            ) from exc
        return AntennaId(number, name)

    @override
    def compute_jones_batch(
        self,
        *,
        antenna_idx: int,
        directions: DirectionBatch,
        frequency_hz: float,
        freq_idx: int,
        time_mjd: float,
        time_idx: int,
        backend: Any,
        dtype: Any,
    ) -> Any:
        """Return this antenna's ``(n_dir, 2, 2)`` beam response.

        The batch, frequency and time are checked against the ones this adapter
        was resolved for rather than silently preferred one way or the other: the
        adapter carries the exact host arrays ``BeamSystem`` was going to be
        asked about, and a caller evaluating it against a different step is a
        solver bug, not something to paper over.
        """
        if type(directions) is not DirectionBatch:
            raise TypeError("directions must be an exact DirectionBatch")
        if directions.n_dir != self._altitude_rad.size:
            raise InstrumentAdapterInvariantError(
                "Jones direction count does not match the resolved beam direction batch"
            )
        if float(frequency_hz) != self._frequency_hz:
            raise InstrumentAdapterInvariantError(
                "Jones frequency does not match the resolved beam frequency"
            )
        if float(time_mjd) != self._time_mjd:
            raise InstrumentAdapterInvariantError(
                "Jones time does not match the resolved beam time"
            )
        canonical = self._antenna_id(antenna_idx)
        try:
            _handler_id = self._handler_by_antenna[canonical]
        except KeyError as exc:
            raise InstrumentAdapterInvariantError(
                "BeamSystem assignment state does not cover solver antenna "
                f"number={canonical.number}, name={canonical.name!r}"
            ) from exc
        # Keyed on the response key, not the handler id: two antennas of the
        # same diameter and model share one handler, and a per-antenna pointing
        # offset, surface error, or squint record with its receptor
        # state makes their responses differ.  With none of
        # them configured the response key *is* the handler id, so the cache
        # behaves exactly as it did before.
        response_key = self._beam_system.response_key(canonical)
        device_key = (response_key, str(np.dtype(dtype)))
        cached = self._device_cache.get(device_key)
        if cached is not None:
            # The same host response, already placed on the backend at this
            # dtype for an earlier antenna of this step: one transfer per
            # distinct response instead of one per antenna.
            return cached
        if response_key not in self._handler_cache:
            self._handler_cache[response_key] = self._beam_system.evaluate_jones(
                canonical,
                altitude_rad=np.array(
                    self._altitude_rad,
                    dtype=np.float64,
                    copy=True,
                    order="C",
                ),
                azimuth_rad=np.array(
                    self._azimuth_rad,
                    dtype=np.float64,
                    copy=True,
                    order="C",
                ),
                frequency_hz=self._frequency_hz,
                time_mjd=self._time_mjd,
                backend=backend,
                celestial_pole_enu=directions.celestial_pole_enu,
            )
        placed = backend.asarray(self._handler_cache[response_key], dtype=dtype)
        self._device_cache[device_key] = placed
        return placed


def build_receptor_frame_term(
    *,
    instrument: "SolverInstrumentView",
    receptors: ResolvedReceptorSet,
    beam_system: BeamSystem,
    location: Any,
) -> ParallacticAngleJones | None:
    """Build the solver-owned receptor-frame term ``P`` once per call, or ``None``.

    ``P`` exists only when ``receptors.frame`` is ``az_za`` or ``ludwig3`` and
    rotates at least one antenna; ``celestial`` and an omitted frame (accepted
    only where it cannot change the result) leave the chain exactly
    ``H @ C @ E``.  Rows follow the solver instrument view, so the term indexes
    antennas exactly as ``C`` and ``E`` do.
    """
    frame = receptors.frame
    if frame is None or frame == "celestial":
        return None
    plan = {
        entry.antenna_id: entry
        for entry in receptor_frame_plan(
            receptors, beam_system.state.resolved.assignments
        )
    }
    rows: list[ReceptorFrameAntenna] = []
    for number, name in zip(
        instrument.antenna_numbers, instrument.antenna_names, strict=True
    ):
        entry = plan.get(AntennaId(number, name))
        if entry is None:
            raise InstrumentAdapterInvariantError(
                f"antenna number={number}, name={name!r} has no beam assignment "
                "to resolve its receptor frame against"
            )
        rows.append(entry)
    term = ParallacticAngleJones(
        latitude_rad=float(location.lat.rad),
        frame=frame,
        antennas=rows,
        local_frames=receptor_local_frames(
            receptors, positions_enu_m=instrument.positions_enu_m, location=location
        ),
        shared_geometry=receptor_shared_geometry(
            receptors,
            positions_enu_m=instrument.positions_enu_m,
            antenna_names=instrument.antenna_names,
            location=location,
        ),
    )
    return None if term.is_identity() else term


def _resolved_receptor_terms(
    *,
    instrument: "SolverInstrumentView",
    receptors: ResolvedReceptorSet,
) -> tuple[BasisTransformJones, ReceptorConfigJones]:
    """Build the two run-constant receptor terms ``(H, C)`` once per call.

    ``C`` and ``H`` depend on the resolved receptor set and the instrument and on
    nothing else -- not on direction, time, or frequency -- so their matrices are
    resolved once above the time loop and the same two term objects are reused by
    every ``(time, frequency)`` chain.  That preserves the property for
    the HEALPix path (the constant receptor factor is not rebuilt per time
    sample) and extends it to the point path, which used to reconstruct both
    terms for every channel.

    The terms are immutable after construction and their evaluation is pure, so
    sharing them across solver worker threads is safe.
    """
    return (
        BasisTransformJones(receptors=receptors, instrument=instrument),
        ReceptorConfigJones(receptors=receptors, instrument=instrument),
    )


def reporting_basis_transform(
    basis_transform_term: BasisTransformJones,
    row_pairs: Sequence[tuple[int, int]],
    *,
    backend: ArrayBackend,
    dtype: Any,
) -> Callable[[Any], Any] | None:
    """Return ``V -> H_p V H_q^H`` on a ``(B, 2, 2)`` block of native products.

    ``H`` does not depend on direction, so it leaves the sum over sources
    exactly. ``None`` when every antenna reports in its own basis.
    """
    matrices = np.stack(basis_transform_term.matrices)
    if bool(np.all(matrices == np.eye(2))):
        return None
    left = backend.asarray(matrices[[p for p, _ in row_pairs]], dtype=dtype)
    right = backend.asarray(
        np.conj(np.swapaxes(matrices[[q for _, q in row_pairs]], -1, -2)), dtype=dtype
    )

    def transform(block: Any) -> Any:
        return backend.matmul(backend.matmul(left, block), right)

    return transform


@runs_under_pinned_earth_orientation
def _calculate_visibility(
    instrument: "SolverInstrumentView",
    beam_system: BeamSystem,
    source_arrays: "SourceArrays",
    location: Any,
    time_grid: "ObservationTimeGrid",
    frequencies: Any,
    backend: ArrayBackend,
    receptors: ResolvedReceptorSet,
    jones_terms: ResolvedJonesTerms = EMPTY_JONES_TERMS,
    solver_execution: ResolvedSolverExecutionConfig = SERIAL_SOLVER_EXECUTION,
    *,
    phase_center: TrackedPhaseCenter | None = None,
    gaussian_source_model: str | None = None,
    _source_bucket_policy: str = PRODUCTION_SOURCE_BUCKET_POLICY,
) -> Any:
    """
    Calculate complex visibility using full polarization (RIME).

    Implements: V_pq = Σ_sources J_p @ C_source @ J_q^H

    Where J is the canonical Jones chain
    J = H @ G @ B @ Rc @ Kd @ X @ D @ C @ E @ P @ T @ Z,
    with K applied separately as a
    scalar phase.

    Parameters
    ----------
    instrument : SolverInstrumentView
        Owned canonical antenna values and selected baseline geometry.
    beam_system : BeamSystem
        Canonical per-antenna beam evaluator.
    source_arrays : dict
        Dict of source arrays from ``SkyModel.as_point_source_arrays()``.
        Keys: ``ra_rad``, ``dec_rad``, ``flux``, ``spectral_index``,
        ``stokes_q``, ``stokes_u``, ``stokes_v``, ``ref_freq``,
        ``rotation_measure``, ``major_arcsec``, ``minor_arcsec``,
        ``pa_deg``, ``spectral_coeffs``.
    location : EarthLocation
        Observer's geographical location.
    time_grid : ObservationTimeGrid
        Exact canonical UTC sample-center grid.
    frequencies : ndarray
        Canonical frequency centers in Hz.
    backend : ArrayBackend
        Explicit array backend used by supported kernels.
        Options: get_backend("numpy"), get_backend("jax", device=...),
        get_backend("dask", chunks=...)
    receptors : ResolvedReceptorSet
        Canonical resolved receptor inventory from ``resolve_receptors()``.
        Supplies the per-antenna receptor term ``C`` and basis transform ``H``.
        The default configuration (linear feeds, zero rotation, ``auto``) gives
        ``C=P`` for east-X reporting and ``H=I2``.
    jones_terms : ResolvedJonesTerms, optional
        The run's resolved Jones-term inventory,
        resolved once in
        ``Simulator.setup()`` and spliced into the chain at each term's
        canonical position.  The default is the current empty optional-term
        inventory, which composes exactly ``H @ C @ E`` with the canonical
        receptor convention.
    solver_execution : ResolvedSolverExecutionConfig, optional
        Resolved solver worker policy. ``workers=1`` (the default) is the exact
        serial path; ``workers=N`` distributes contiguous time blocks over a
        thread pool of ``N`` threads and reassembles them in time order, which
        is bit-identical to the serial result for every ``N``.
    phase_center : TrackedPhaseCenter or None, optional
        ``None`` (the default) phases to the fixed local zenith, exactly as
        before.  A :class:`~radiosim.core.phase_center.TrackedPhaseCenter`
        phases every time step to its direction ``s0(t)``, computed by the
        same transform as the sources; ``K`` becomes
        ``exp(-2 pi i b.(s - s0(t))/lambda)`` and ``Q`` smears about it.  No
        other term changes: the beam and every DDE see the same ENU directions.
    gaussian_source_model : {"flat_envelope", "sphere_exact"}, optional
        How a row with a positive major axis is evaluated; required when the
        catalogue has one, since both readings are legitimate.
        ``"flat_envelope"`` multiplies the point visibility by the Fourier
        transform of the Gaussian on the tangent plane, with the Jones response
        of the centre and no sky curvature.  ``"sphere_exact"`` integrates the
        Gaussian over the sphere (:mod:`radiosim.core.gaussian_sphere`), the
        model the ``mmode`` solver uses, at the cost of one point source per
        quadrature node.

    Returns
    -------
    backend array
        Receptor visibility cube with shape ``(T, B, F, 2, 2)`` in exact
        time-grid, selected-baseline, frequency, receptor-row, receptor-column
        order.

    Raises
    ------
    radiosim.core.iers.IersCoverageError
        If a sample centre lies outside the pinned offline IERS table.  The
        whole computation runs under that one table
        (:func:`radiosim.core.iers.pinned_earth_orientation`), never under
        whatever table astropy would find or download, and the caller's astropy
        IERS state is restored afterwards.

    Examples
    --------
    The solver inputs are built by :meth:`radiosim.api.Simulator.setup`, so
    this is illustrative rather than executed:

    .. code-block:: python

        from radiosim.backends import get_backend

        selected_backend = get_backend("jax", device="cpu")
        vis = calculate_visibility(
            instrument=instrument,
            beam_system=beam_system,
            source_arrays=source_arrays,
            location=location,
            time_grid=time_grid,
            frequencies=frequencies,
            backend=selected_backend,
            receptors=receptors,
        )
    """
    from radiosim.core.instrument_adapters import SolverInstrumentView
    from radiosim.core.time_grid import ObservationTimeGrid

    if type(instrument) is not SolverInstrumentView:
        raise TypeError("instrument must be a SolverInstrumentView")
    if type(beam_system) is not BeamSystem:
        raise TypeError("beam_system must be an exact BeamSystem")
    if type(time_grid) is not ObservationTimeGrid:
        raise TypeError("time_grid must be an exact ObservationTimeGrid")
    backend = _require_backend(backend)
    frequencies = _require_frequencies(frequencies)
    receptors = _require_receptors(receptors)
    jones_terms = _require_jones_terms(jones_terms)
    solver_execution = require_solver_execution(solver_execution)
    source_bucket_policy = _require_source_bucket_policy(_source_bucket_policy)
    phase_center = _require_tracked_phase_center(phase_center)
    # Every sample centre must lie inside the pinned Earth-orientation table
    # before any solver computation; the whole body runs under that table.
    require_iers_coverage(time_grid)

    # Get array namespace from backend
    xp = backend.xp
    output_complex_dtype = backend.get_complex_dtype("output")

    # One resolved complex dtype for the whole Jones chain and for the sum over
    # sources, from the precision model rather than from a literal.  The
    # accumulation precision is the right source: the chain product *is* an
    # accumulation of matrix factors, and it is what the identity seed and
    # every term must agree on.  ``mixed``, ``double`` and ``extended`` resolve
    # ``complex128`` or wider here; ``single`` resolves ``complex64``.
    jones_complex_dtype = backend.get_complex_dtype("accumulation")
    accumulation_real_dtype = backend.get_real_dtype("accumulation")

    # ``sphere_exact`` turns each Gaussian row into the quadrature nodes of its
    # integral over the sphere, once per run; everything below then sees point
    # sources only.
    if _require_gaussian_source_model(gaussian_source_model, source_arrays):
        catalogue_rows = len(source_arrays["ra_rad"])
        source_arrays = expand_gaussian_sources(
            source_arrays,
            frequencies,
            run_wavenumber(
                baseline_vectors_m=instrument.baseline_vectors_enu_m,
                diameters_m=instrument.diameters_m,
                frequencies_hz=frequencies,
            ),
        )
        logger.info(
            "Sphere-exact Gaussian sources: %d catalogue rows became %d nodes",
            catalogue_rows,
            len(source_arrays["ra_rad"]),
        )

    # Extract arrays from source_arrays dict
    _ra_rad = source_arrays["ra_rad"]
    _dec_rad = source_arrays["dec_rad"]
    _ref_freq = source_arrays["ref_freq"]

    n_times = len(time_grid)
    n_baselines = len(instrument.selected_pairs)
    n_freq = len(frequencies)
    sample_times = time_grid.as_astropy()

    # The one compiled kernel. Solver calls share its leaf, so a compiling
    # backend reuses the executables of shapes it has already seen.
    contraction = baseline_contraction_for(backend)
    # The phase path is float64 under every precision configuration. Kept on the
    # host: ``uvw_in_wavelengths`` divides there and places the quotient.
    baseline_vectors = np.asarray(
        instrument.baseline_vectors_enu_m,
        dtype=PHASE_PATH_REAL_DTYPE,
    )

    # Run-constant Jones inputs, resolved once above the time loop: the two
    # receptor terms and the antenna-row view of the selected baseline pairs.
    # Rows, not numbers, because that is what every chain term indexes by.
    receptor_terms = _resolved_receptor_terms(
        instrument=instrument,
        receptors=receptors,
    )
    # One memo for the whole call: the identity seed and the matrices of the
    # direction-independent terms are evaluated once, not per channel and step.
    jones_memo = JonesTermMemo()
    frame_term = build_receptor_frame_term(
        instrument=instrument,
        receptors=receptors,
        beam_system=beam_system,
        location=location,
    )
    selected_row_pairs = tuple(
        (instrument.row_for_number(ant1), instrument.row_for_number(ant2))
        for ant1, ant2 in instrument.selected_pairs
    )
    # Antenna *numbers*, not rows: the baseline-dependent terms are configured
    # by number, and handing them rows would make a silent mis-keying possible.
    selected_number_pairs = tuple(instrument.selected_pairs)
    baseline_terms = jones_terms.baseline_terms
    _selected_rows = {row for pair in selected_row_pairs for row in pair}
    selected_rows = tuple(
        row for row in range(len(instrument.antenna_numbers)) if row in _selected_rows
    )
    # Where each baseline's two antennas sit in the evaluated batch.
    _position = {row: index for index, row in enumerate(selected_rows)}
    antenna_pairs = (
        tuple(_position[row_p] for row_p, _ in selected_row_pairs),
        tuple(_position[row_q] for _, row_q in selected_row_pairs),
    )

    def _zero_cube() -> Any:
        return backend.zeros_complex(
            (n_times, n_baselines, n_freq, 2, 2),
            dtype=output_complex_dtype,
        )

    # Handle empty source arrays, and any degenerate axis: there is nothing to
    # assemble, so return the canonical zero cube directly.
    if len(_ra_rad) == 0 or n_times == 0 or n_baselines == 0 or n_freq == 0:
        return _zero_cube()

    # Build SkyCoord from RA/Dec arrays (time-invariant).  Source positions
    # are part of the phase path: the conversion runs in float64.
    _ra_rad = np.asarray(_ra_rad, dtype=PHASE_PATH_REAL_DTYPE)
    _dec_rad = np.asarray(_dec_rad, dtype=PHASE_PATH_REAL_DTYPE)
    source_coords = SkyCoord(
        ra=np.rad2deg(_ra_rad) * u.deg,
        dec=np.rad2deg(_dec_rad) * u.deg,
        frame="icrs",
    )
    # A piecewise spectrum, validity bounds or a polarization table is
    # evaluated once on the host at every simulated channel and read below as
    # an exact per-channel table (an out-of-bounds channel raises here).
    from radiosim.core.sky.containers.spectral import tabulate_source_arrays

    source_arrays = tabulate_source_arrays(source_arrays, np.asarray(frequencies))
    if isinstance(_ref_freq, np.ndarray):
        source_ref_freq_orig = _ref_freq.astype(np.float64, copy=False)
    else:
        source_ref_freq_orig = np.full(len(_ra_rad), _ref_freq, dtype=np.float64)
    source_stokes_I_orig = source_arrays["flux"]
    source_stokes_Q_orig = source_arrays["stokes_q"]
    source_stokes_U_orig = source_arrays["stokes_u"]
    source_stokes_V_orig = source_arrays["stokes_v"]
    source_spectral_indices_orig = source_arrays["spectral_index"]
    source_rm_orig = (
        source_arrays["rotation_measure"]
        if source_arrays["rotation_measure"] is not None
        else np.zeros(len(_ra_rad), dtype=np.float64)
    )

    # Multi-term spectral coefficients, and the rows of them that are ordinary
    # (LogarithmicSI=false) polynomials rather than log10 polynomials.
    source_spectral_coeffs_orig = source_arrays["spectral_coeffs"]
    source_ordinary_mask_orig = source_arrays.get("ordinary_polynomial_mask")
    # Rows whose V, and Q/U without a rotation measure, stay fixed in Jy (DP3).
    source_fixed_mask_orig = source_arrays.get("fixed_polarization_mask")

    # Per-channel Stokes tables (lossless multi-frequency spectrum).
    # When populated, evaluate_point_flux_at_freq reads the channel that is
    # the observation frequency (D10 match rule; off-grid raises) instead of
    # spectral-index extrapolation.
    source_per_channel_flux_orig = source_arrays["per_channel_flux"]
    source_per_channel_q_orig = source_arrays["per_channel_stokes_q"]
    source_per_channel_u_orig = source_arrays["per_channel_stokes_u"]
    source_per_channel_v_orig = source_arrays["per_channel_stokes_v"]
    source_channel_frequencies = source_arrays["channel_frequencies"]
    has_polarized_sources = any(
        value is not None and bool(np.any(np.asarray(value) != 0))
        for value in (
            source_stokes_Q_orig,
            source_stokes_U_orig,
            source_stokes_V_orig,
            source_per_channel_q_orig,
            source_per_channel_u_orig,
            source_per_channel_v_orig,
        )
    )

    # Gaussian morphology
    _maj = source_arrays["major_arcsec"]
    _minn = source_arrays["minor_arcsec"]
    _pa = source_arrays["pa_deg"]
    source_major_orig = _maj if _maj is not None else np.zeros(len(_ra_rad))
    source_minor_orig = _minn if _minn is not None else np.zeros(len(_ra_rad))
    source_pa_orig = _pa if _pa is not None else np.zeros(len(_ra_rad))
    has_gaussians = np.any(source_major_orig > 0)

    # Pre-compute Gaussian (a, b, c) quadratic form coefficients
    if has_gaussians:
        _maj_rad = np.deg2rad(source_major_orig / 3600.0)
        _min_rad = np.deg2rad(source_minor_orig / 3600.0)
        _pa_rad = np.deg2rad(source_pa_orig)
        _K_maj = (np.pi**2 * _maj_rad**2) / (4.0 * np.log(2))
        _K_min = (np.pi**2 * _min_rad**2) / (4.0 * np.log(2))
        gauss_a_orig = np.cos(_pa_rad) ** 2 * _K_min + np.sin(_pa_rad) ** 2 * _K_maj
        gauss_b_orig = 0.5 * np.sin(2 * _pa_rad) * (_K_maj - _K_min)
        gauss_c_orig = np.sin(_pa_rad) ** 2 * _K_min + np.cos(_pa_rad) ** 2 * _K_maj

    # ===========================================================================
    # TIME LOOP: Iterate over time steps, updating source positions each step
    #
    # Each time step is prepared on the host on its own (``_time_step``). Steps
    # that fit one call of the kernel together are then contracted as one block
    # (``_time_block``).
    #
    # Output accumulation: one (B, 2, 2) block per time and channel, one
    # (B, F, 2, 2) block per time, and exactly one (T, B, F, 2, 2) assembly per
    # call. Nothing is written into a pre-allocated cube, so an immutable-array
    # backend performs one assembly instead of T*B*F whole-cube functional copies.
    #
    # Because every time step reads only run-constant inputs, contiguous ranges
    # of time indices are exactly the unit of solver worker parallelism.
    # ``_time_range`` below is that unit; ``execute_time_blocks`` runs it inline
    # for ``workers=1`` and on a thread pool otherwise, with ordered reassembly.
    # ===========================================================================
    has_envelope = bool(has_gaussians or baseline_terms)
    # ``Q`` may smear the products of two native feeds differently. Its factor
    # then goes inside the sum over sources, so the chains stop short of ``H``
    # and the contracted block is taken to the reporting basis afterwards.
    has_feed_smearing = smears_feed_products(baseline_terms)
    reporting_basis = (
        reporting_basis_transform(
            receptor_terms[0],
            selected_row_pairs,
            backend=backend,
            dtype=jones_complex_dtype,
        )
        if has_feed_smearing
        else None
    )

    def _time_step(time_idx: int, horizontal: _HostHorizontalRange) -> TimeStep | None:
        """Prepare one time index on the host; ``None`` if nothing is visible."""
        current_obstime = sample_times[time_idx]

        # ---- host preprocessing (named stage; see _host_preprocess_time_step,
        # made for several steps at once by the worker's _HostHorizontalRange)
        above_horizon, alt_rad_t, az_rad_t = horizontal.at(time_idx)
        if not np.any(above_horizon):
            return None

        # The tracked centre's ENU direction at this sample, through the same
        # transform as the sources (``None`` keeps the zenith-drift phase).
        phase_center_enu_t = (
            None
            if phase_center is None
            else tracked_phase_center_enu(phase_center, current_obstime, location)
        )

        transport_angle = None
        if has_polarized_sources:
            transport_angle = icrs_tangent_basis_angle(
                _ra_rad[above_horizon],
                _dec_rad[above_horizon],
                current_obstime,
                location,
            )

        # Apply horizon filter for this time step
        source_stokes_I_t = source_stokes_I_orig[above_horizon]
        source_stokes_Q_t = source_stokes_Q_orig[above_horizon]
        source_stokes_U_t = source_stokes_U_orig[above_horizon]
        source_stokes_V_t = source_stokes_V_orig[above_horizon]
        is_unpolarized = not has_polarized_sources
        source_spectral_indices_t = source_spectral_indices_orig[above_horizon]
        source_ref_freq_t = source_ref_freq_orig[above_horizon]
        source_rm_t = source_rm_orig[above_horizon]
        source_spectral_coeffs_t = (
            source_spectral_coeffs_orig[above_horizon]
            if source_spectral_coeffs_orig is not None
            else None
        )
        source_ordinary_mask_t = (
            source_ordinary_mask_orig[above_horizon]
            if source_ordinary_mask_orig is not None
            else None
        )
        source_fixed_mask_t = (
            source_fixed_mask_orig[above_horizon]
            if source_fixed_mask_orig is not None
            else None
        )
        source_per_channel_flux_t = (
            source_per_channel_flux_orig[:, above_horizon]
            if source_per_channel_flux_orig is not None
            else None
        )
        source_per_channel_q_t = (
            source_per_channel_q_orig[:, above_horizon]
            if source_per_channel_q_orig is not None
            else None
        )
        source_per_channel_u_t = (
            source_per_channel_u_orig[:, above_horizon]
            if source_per_channel_u_orig is not None
            else None
        )
        source_per_channel_v_t = (
            source_per_channel_v_orig[:, above_horizon]
            if source_per_channel_v_orig is not None
            else None
        )
        if has_gaussians:
            east_t, north_t = icrs_tangent_axes_enu(
                _ra_rad[above_horizon],
                _dec_rad[above_horizon],
                current_obstime,
                location,
            )
            gauss_a_t = gauss_a_orig[above_horizon]
            gauss_b_t = gauss_b_orig[above_horizon]
            gauss_c_t = gauss_c_orig[above_horizon]

        logical_n_sources = len(az_rad_t)
        source_bucket = _resolve_source_bucket(
            logical_n_sources,
            supports_compilation=backend.supports_compilation,
            policy=source_bucket_policy,
        )

        # Calculate direction cosines (l, m, n) for this time step
        l_np, m_np, n_np = _host_direction_cosines(alt_rad_t, az_rad_t)

        # P-b pads at the earliest domain-safe host boundary: after the horizon
        # mask and accepted zero-visible return, but before DirectionBatch,
        # backend conversion, Jones/phase evaluation, morphology, or the
        # contraction. Real sources remain first and byte-for-byte unchanged.
        alt_rad_t = _pad_host_repeated(alt_rad_t, source_bucket)
        az_rad_t = _pad_host_repeated(az_rad_t, source_bucket)
        l_np = _pad_host_repeated(l_np, source_bucket)
        m_np = _pad_host_repeated(m_np, source_bucket)
        n_np = _pad_host_repeated(n_np, source_bucket)
        source_stokes_I_t = _pad_host_zeros(source_stokes_I_t, source_bucket)
        source_stokes_Q_t = _pad_host_zeros(source_stokes_Q_t, source_bucket)
        source_stokes_U_t = _pad_host_zeros(source_stokes_U_t, source_bucket)
        source_stokes_V_t = _pad_host_zeros(source_stokes_V_t, source_bucket)
        source_spectral_indices_t = _pad_host_zeros(
            source_spectral_indices_t,
            source_bucket,
        )
        source_ref_freq_t = _pad_reference_frequencies(
            source_ref_freq_t,
            source_bucket,
            fallback_hz=float(frequencies[0]),
        )
        source_rm_t = _pad_host_zeros(source_rm_t, source_bucket)
        if source_spectral_coeffs_t is not None:
            source_spectral_coeffs_t = _pad_host_zeros(
                source_spectral_coeffs_t,
                source_bucket,
            )
        if source_ordinary_mask_t is not None:
            # Padded sources have zero flux; False keeps them logarithmic.
            source_ordinary_mask_t = _pad_host_zeros(
                source_ordinary_mask_t,
                source_bucket,
            )
        if source_fixed_mask_t is not None:
            # Padded sources have zero Q, U and V, so False changes nothing.
            source_fixed_mask_t = _pad_host_zeros(source_fixed_mask_t, source_bucket)
        if source_per_channel_flux_t is not None:
            source_per_channel_flux_t = _pad_host_zeros(
                source_per_channel_flux_t,
                source_bucket,
                axis=1,
            )
        if source_per_channel_q_t is not None:
            source_per_channel_q_t = _pad_host_zeros(
                source_per_channel_q_t,
                source_bucket,
                axis=1,
            )
        if source_per_channel_u_t is not None:
            source_per_channel_u_t = _pad_host_zeros(
                source_per_channel_u_t,
                source_bucket,
                axis=1,
            )
        if source_per_channel_v_t is not None:
            source_per_channel_v_t = _pad_host_zeros(
                source_per_channel_v_t,
                source_bucket,
                axis=1,
            )
        if has_gaussians:
            east_t = _pad_host_zeros(east_t, source_bucket)
            north_t = _pad_host_zeros(north_t, source_bucket)
            gauss_a_t = _pad_host_zeros(gauss_a_t, source_bucket)
            gauss_b_t = _pad_host_zeros(gauss_b_t, source_bucket)
            gauss_c_t = _pad_host_zeros(gauss_c_t, source_bucket)

        n_sources = source_bucket.kernel_count
        logger.debug(
            "Point source bucket at time step %d/%d: logical=%d, kernel=%d",
            time_idx + 1,
            n_times,
            source_bucket.logical_count,
            source_bucket.kernel_count,
        )

        # The one direction batch every Jones term sees at this time step,
        # carrying both the horizontal and the equatorial description of the
        # same directions.
        pole = apparent_celestial_pole(current_obstime, location)
        directions = DirectionBatch.from_horizontal(
            alt_rad=alt_rad_t,
            az_rad=az_rad_t,
            dir_l=l_np,
            dir_m=m_np,
            dir_n=n_np,
            latitude_rad=pole.altitude_rad,
            pole_azimuth_rad=pole.azimuth_rad,
            local_sidereal_time_rad=pole.local_sidereal_time_rad,
        )
        l_dir = backend.asarray(l_np, dtype=PHASE_PATH_REAL_DTYPE)
        m_dir = backend.asarray(m_np, dtype=PHASE_PATH_REAL_DTYPE)
        n_dir = backend.asarray(n_np, dtype=PHASE_PATH_REAL_DTYPE)
        source_stokes_I_t = backend.asarray(
            source_stokes_I_t, dtype=backend.default_real_dtype
        )
        source_stokes_Q_t = backend.asarray(
            source_stokes_Q_t, dtype=backend.default_real_dtype
        )
        source_stokes_U_t = backend.asarray(
            source_stokes_U_t, dtype=backend.default_real_dtype
        )
        source_stokes_V_t = backend.asarray(
            source_stokes_V_t, dtype=backend.default_real_dtype
        )
        source_spectral_indices_t = backend.asarray(
            source_spectral_indices_t, dtype=backend.default_real_dtype
        )
        source_ref_freq_t = backend.asarray(
            source_ref_freq_t, dtype=backend.default_real_dtype
        )
        source_rm_t = backend.asarray(source_rm_t, dtype=backend.default_real_dtype)
        if source_spectral_coeffs_t is not None:
            source_spectral_coeffs_t = backend.asarray(
                source_spectral_coeffs_t, dtype=backend.default_real_dtype
            )
        if source_ordinary_mask_t is not None:
            source_ordinary_mask_t = backend.asarray(
                source_ordinary_mask_t, dtype=np.bool_
            )
        if source_fixed_mask_t is not None:
            source_fixed_mask_t = backend.asarray(source_fixed_mask_t, dtype=np.bool_)
        if source_per_channel_flux_t is not None:
            source_per_channel_flux_t = backend.asarray(
                source_per_channel_flux_t, dtype=backend.default_real_dtype
            )
        if source_per_channel_q_t is not None:
            source_per_channel_q_t = backend.asarray(
                source_per_channel_q_t, dtype=backend.default_real_dtype
            )
        if source_per_channel_u_t is not None:
            source_per_channel_u_t = backend.asarray(
                source_per_channel_u_t, dtype=backend.default_real_dtype
            )
        if source_per_channel_v_t is not None:
            source_per_channel_v_t = backend.asarray(
                source_per_channel_v_t, dtype=backend.default_real_dtype
            )
        if has_gaussians:
            east_t = backend.asarray(east_t, dtype=backend.default_real_dtype)
            north_t = backend.asarray(north_t, dtype=backend.default_real_dtype)
            gauss_a_t = backend.asarray(gauss_a_t, dtype=backend.default_real_dtype)
            gauss_b_t = backend.asarray(gauss_b_t, dtype=backend.default_real_dtype)
            gauss_c_t = backend.asarray(gauss_c_t, dtype=backend.default_real_dtype)

        angle_xp = (
            backend.asarray(
                _pad_host_repeated(transport_angle, source_bucket),
                dtype=backend.default_real_dtype,
            )
            if transport_angle is not None
            else None
        )

        def _channel_operands(freq_idx: int) -> tuple[ChannelOperands, Any]:
            """Build one channel's kernel operands, and its ``M`` factor."""
            freq = frequencies[freq_idx]
            # Resolve Stokes at this observation frequency. Reads the matching
            # channel when per_channel_flux is populated;
            # otherwise applies spectral-index extrapolation + Faraday rotation.
            from radiosim.core.sky.containers.spectral import (
                evaluate_point_flux_at_freq,
            )

            I_scaled, Q_scaled, U_scaled, V_scaled = evaluate_point_flux_at_freq(
                source_stokes_I_t,
                source_stokes_Q_t,
                source_stokes_U_t,
                source_stokes_V_t,
                source_spectral_indices_t,
                source_spectral_coeffs_t,
                source_ref_freq_t,
                source_rm_t,
                source_per_channel_flux_t,
                source_per_channel_q_t,
                source_per_channel_u_t,
                source_per_channel_v_t,
                source_channel_frequencies,
                freq,
                ordinary_polynomial_mask=source_ordinary_mask_t,
                fixed_polarization_mask=source_fixed_mask_t,
                xp=xp,
            )

            if angle_xp is not None:
                Q_scaled, U_scaled = transport_linear_stokes(
                    Q_scaled, U_scaled, angle_xp, xp=xp
                )

            # Coherency matrices: (n_sources, 2, 2); the unpolarized kernel
            # specialization reads Stokes I instead.
            coherency_matrices = (
                None
                if is_unpolarized
                else stokes_to_coherency(I_scaled, Q_scaled, U_scaled, V_scaled, xp=xp)
            )

            # Build JonesChain (without K — K is applied separately)
            chain = _build_jones_chain(
                backend,
                instrument,
                alt_rad_t,
                az_rad_t,
                freq,
                freq_idx,
                n_sources,
                location,
                time_mjd=float(current_obstime.mjd),
                beam_system=beam_system,
                receptors=receptors,
                receptor_terms=receptor_terms,
                jones_terms=jones_terms,
                frame_term=frame_term,
                native_feeds=has_feed_smearing,
            )

            # One chain evaluation per selected antenna, through the one
            # evaluator both solvers share.
            jones_by_row = evaluate_antenna_jones(
                chain=chain,
                antenna_rows=selected_rows,
                directions=directions,
                frequency_hz=float(freq),
                freq_idx=freq_idx,
                time_mjd=float(current_obstime.mjd),
                time_idx=time_idx,
                backend=backend,
                dtype=jones_complex_dtype,
                memo=jones_memo,
            )

            uvw_wavelengths = uvw_in_wavelengths(
                baseline_vectors_m=baseline_vectors,
                wavelength_m=float(C_LIGHT) / float(freq),
                backend=backend,
            )

            # Gaussian envelope: scalar attenuation per (baseline, source)
            if has_gaussians:
                bl_u, bl_v = source_tangent_uv(uvw_wavelengths, east_t, north_t, xp=xp)
                envelope = backend.exp(
                    -(
                        gauss_a_t * bl_u**2
                        + 2 * gauss_b_t * bl_u * bl_v
                        + gauss_c_t * bl_v**2
                    )
                )
            else:
                envelope = 1.0

            # The baseline-dependent Hadamard terms, through the
            # one evaluator both solvers share.  The whole block is skipped when
            # the run configured none, so equivalent current runs with the
            # empty optional baseline-term inventory execute no baseline-factor
            # multiplication.
            baseline_factors = EMPTY_BASELINE_FACTORS
            if baseline_terms:
                baseline_factors = evaluate_baseline_factors(
                    baseline_terms,
                    baseline_pairs=selected_number_pairs,
                    baseline_uvw_wavelengths=uvw_wavelengths,
                    directions=directions,
                    frequency_hz=float(freq),
                    freq_idx=freq_idx,
                    time_mjd=float(current_obstime.mjd),
                    time_idx=time_idx,
                    backend=backend,
                    real_dtype=backend.default_real_dtype,
                    complex_dtype=jones_complex_dtype,
                    phase_center_enu=phase_center_enu_t,
                )
                if baseline_factors.envelope is not None:
                    # The order is fixed: the morphology envelope
                    # first, then ``Q``, so the floating-point result is
                    # reproducible even though the product commutes.
                    envelope = (
                        envelope * baseline_factors.envelope
                        if has_gaussians
                        else baseline_factors.envelope
                    )

            # Every operand of the sum over sources at the accumulation
            # precision, so the sum runs in the dtype ``accumulation`` names.
            if not isinstance(envelope, float):
                envelope = backend.asarray(envelope, dtype=accumulation_real_dtype)

            return (
                ChannelOperands(
                    jones=tuple(jones_by_row[row] for row in selected_rows),
                    coherency=None
                    if coherency_matrices is None
                    else backend.asarray(coherency_matrices, dtype=jones_complex_dtype),
                    stokes_i=backend.asarray(I_scaled, dtype=accumulation_real_dtype)
                    if is_unpolarized
                    else None,
                    uvw_wavelengths=uvw_wavelengths,
                    envelope=envelope,
                    feed_smearing=feed_smearing_at(
                        baseline_factors.feed_smearing,
                        backend=backend,
                        real_dtype=accumulation_real_dtype,
                        complex_dtype=jones_complex_dtype,
                    ),
                ),
                baseline_factors.correlation,
            )

        return TimeStep(
            n_sources=n_sources,
            dir_l=l_dir,
            dir_m=m_dir,
            dir_n=n_dir,
            phase_center_enu=phase_center_enu_t,
            channel_operands=_channel_operands,
        )

    def _time_block(steps: list[TimeStep]) -> list[Any]:
        """Contract one block of time steps: one ``(B, F, 2, 2)`` array a step.

        A block of several steps holds all of their channels and is one call of
        the kernel. Only a step that is alone can need several channel blocks.
        """
        freq_blocks: list[list[Any]] = [[] for _ in steps]
        for block_channels in channel_blocks(
            n_freq,
            n_antennas=len(selected_rows),
            n_baselines=n_baselines,
            n_sources=steps[0].n_sources,
            has_envelope=has_envelope,
            has_feed_smearing=has_feed_smearing,
            backend=backend,
        ):
            operands, correlations = zip(
                *(
                    step.channel_operands(freq_idx)
                    for step in steps
                    for freq_idx in block_channels
                ),
                strict=True,
            )
            # The one compiled kernel, batched over all baselines and every
            # cell of the block: one (B, 2, 2) block per time step and channel.
            blocks = contract_channel_block(
                contraction,
                operands,
                antenna_pairs=antenna_pairs,
                phase=block_phase(
                    steps,
                    len(block_channels),
                    backend=backend,
                    dtype=jones_complex_dtype,
                ),
                backend=backend,
            )
            for cell, (block, correlation) in enumerate(
                zip(blocks, correlations, strict=True)
            ):
                if reporting_basis is not None:
                    block = reporting_basis(block)
                accumulated = block
                if correlation is not None:
                    # ``M``, elementwise on the kernel's own output shape and
                    # *before* the output cast, so closure errors participate
                    # at accumulation precision.
                    accumulated = block * correlation
                freq_blocks[cell // len(block_channels)].append(
                    backend.asarray(accumulated, dtype=output_complex_dtype)
                )

        # One (B, F, 2, 2) block per time step.
        return [backend.stack(step_blocks, axis=1) for step_blocks in freq_blocks]

    def _time_range(start: int, stop: int) -> list[Any]:
        """Compute one contiguous worker share of the time axis, in order."""
        outputs: list[Any] = []
        empty_block: Any = None
        # Row J2: a checkpointing job restores the share's finished prefix,
        # cut only after a yielded block.  The generator restarts at the first
        # unfinished step but keeps ``n_times`` the share's length, so the
        # later blocks are the ones the uninterrupted run forms.
        checkpoint = checkpoint_share(
            start,
            stop,
            backend=backend,
            step_shape=(n_baselines, n_freq, 2, 2),
            dtype=output_complex_dtype,
        )
        if checkpoint is not None:
            outputs.extend(checkpoint.restored())
        horizontal = _HostHorizontalRange(
            source_coords, sample_times, location, stop=stop, n_sources=len(_ra_rad)
        )
        for steps in time_blocks(
            (
                _time_step(time_idx, horizontal)
                for time_idx in range(start + len(outputs), stop)
            ),
            n_times=stop - start,
            n_channels=n_freq,
            n_antennas=len(selected_rows),
            n_baselines=n_baselines,
            has_envelope=has_envelope,
            has_feed_smearing=has_feed_smearing,
            backend=backend,
        ):
            if steps is not None:
                outputs.extend(_time_block(steps))
            else:
                # Nothing visible at this time: an exactly zero block keeps the
                # time axis' slot in the single final assembly.
                if empty_block is None:
                    empty_block = backend.zeros_complex(
                        (n_baselines, n_freq, 2, 2),
                        dtype=output_complex_dtype,
                    )
                outputs.append(empty_block)
            if checkpoint is not None:
                checkpoint.advanced(outputs)
        if checkpoint is not None:
            checkpoint.finished(outputs)
        return outputs

    cube_blocks = execute_time_blocks(
        _time_range,
        n_times=n_times,
        solver_execution=solver_execution,
        thread_name_prefix="radiosim-point-solver",
    )

    # One (T, B, F, 2, 2) cube, assembled in a single operation.
    return backend.stack(cube_blocks, axis=0)


def calculate_visibility(
    instrument: "SolverInstrumentView",
    beam_system: BeamSystem,
    source_arrays: "SourceArrays",
    location: Any,
    time_grid: "ObservationTimeGrid",
    frequencies: Any,
    backend: ArrayBackend,
    receptors: ResolvedReceptorSet,
    jones_terms: ResolvedJonesTerms = EMPTY_JONES_TERMS,
    solver_execution: ResolvedSolverExecutionConfig = SERIAL_SOLVER_EXECUTION,
    phase_center: TrackedPhaseCenter | None = None,
    gaussian_source_model: str | None = None,
) -> Any:
    """Calculate point-source visibility with production source scheduling.

    The private evidence control is deliberately absent from this public
    signature. Production always uses the reviewed power-of-two policy, which
    is an identity operation for backends that do not compile.
    """
    return _calculate_visibility(
        instrument=instrument,
        beam_system=beam_system,
        source_arrays=source_arrays,
        location=location,
        time_grid=time_grid,
        frequencies=frequencies,
        backend=backend,
        receptors=receptors,
        jones_terms=jones_terms,
        solver_execution=solver_execution,
        phase_center=phase_center,
        gaussian_source_model=gaussian_source_model,
        _source_bucket_policy=PRODUCTION_SOURCE_BUCKET_POLICY,
    )


# Keep the established user-facing API documentation on the public wrapper;
# only the evidence-only keyword is private, not the solver documentation.
calculate_visibility.__doc__ = _calculate_visibility.__doc__


def _build_jones_chain(
    backend: ArrayBackend,
    instrument: "SolverInstrumentView",
    alt_rad: Any,
    az_rad: Any,
    freq: Any,
    freq_idx: int,
    n_sources: int,
    location: Any,
    time_mjd: Any,
    beam_system: BeamSystem,
    receptors: ResolvedReceptorSet,
    receptor_terms: tuple[BasisTransformJones, ReceptorConfigJones] | None = None,
    jones_terms: ResolvedJonesTerms = EMPTY_JONES_TERMS,
    frame_term: ParallacticAngleJones | _BuildFrameTerm | None = _BUILD_FRAME_TERM,
    native_feeds: bool = False,
) -> JonesChain:
    """Build a JonesChain in the canonical order (K excluded).

    Terms are added correlator-side first, because ``JonesChain`` composes
    ``terms[0] @ ... @ terms[-1]``.  The canonical factorization::

        J = H @ G @ B @ Rc @ Kd @ X @ D @ C @ E @ P @ T @ Z

    ``P`` sits sky-side of ``C`` and ``E``, because a field rotation acts on the
    incoming field.  ``C_p P_p = M(basis) R(chi_p + beta_p(s))`` is the
    receptor at ``chi_p + beta_p`` rather than a rotation of the receptor's own
    output pair.

    ``H``, ``C``, ``E`` and ``P`` are the terms the solver owns: ``H`` and
    ``C`` because they come from the resolved receptor set rather than from
    ``jones:``, ``E`` because the beam adapter closes over the direction,
    frequency and time of the step it is evaluated at and therefore cannot be
    built once at setup, and ``P`` because it is the receptor frame
    (``receptors.frame``) resolved against the beams, present only for the
    ``az_za`` and ``ludwig3`` frames.  Every other letter comes from
    ``jones_terms``, and the
    chain is assembled by walking
    :data:`~radiosim.core.jones_terms.CANONICAL_CHAIN_ORDER` once, so the chain's
    shape is a function of *which* terms are enabled and never of the order the
    user wrote the YAML keys in.

    K is excluded because it requires baseline coordinates and is applied
    separately as a scalar phase multiplication for efficiency.

    Parameters
    ----------
    backend : ArrayBackend
        Computation backend.
    instrument : SolverInstrumentView
        Owned canonical antenna values.
    alt_rad, az_rad : ndarray
        Source altitudes/azimuths in radians.
    freq : float
        Frequency in Hz.
    freq_idx : int
        Frequency index.
    n_sources : int
        Number of sources.
    location : EarthLocation
        Observer location.
    time_mjd : float
        Current observation time in MJD.
    beam_system : BeamSystem
        Canonical per-antenna beam evaluator.
    receptors : ResolvedReceptorSet
        Canonical resolved receptor inventory supplying the C and H terms.
    receptor_terms : tuple, optional
        The ``(H, C)`` terms already built by :func:`_resolved_receptor_terms`
        for this call.  They are run-constant, so a solver builds them once above
        its time loop and passes them here rather than paying for two term
        constructions per ``(time, frequency)`` step.  ``None`` builds them.
    jones_terms : ResolvedJonesTerms, optional
        The resolved inventory whose terms are spliced into their canonical
        positions.  The default is empty, giving exactly ``H @ C @ E``.
    frame_term : ParallacticAngleJones or None, optional
        The receptor-frame term already built by :func:`build_receptor_frame_term`
        for this call, or ``None`` for no frame rotation.  Omitted, it is built
        here.
    native_feeds : bool, optional
        Stop at the native feeds and leave out ``H``, for a caller that applies
        it to the contracted visibility (:func:`reporting_basis_transform`).

    Returns
    -------
    JonesChain
        The H, C and E terms plus every configured term, added in the canonical
        order.
    """
    receptors = _require_receptors(receptors)
    if receptor_terms is None:
        receptor_terms = _resolved_receptor_terms(
            instrument=instrument,
            receptors=receptors,
        )
    basis_transform_term, receptor_config_term = receptor_terms

    # E term: one exact canonical BeamSystem adapter (always enabled).  Built
    # here, not at setup: it closes over this step's directions, frequency and
    # time, which is why it is the one always-on term that cannot live in
    # ``ResolvedJonesTerms``.
    e_jones = _ResolvedBeamJones(
        beam_system=beam_system,
        instrument=instrument,
        altitude_rad=alt_rad,
        azimuth_rad=az_rad,
        frequency_hz=float(freq),
        time_mjd=float(time_mjd),
        location=location,
    )

    # H is leftmost because the reporting-basis change happens at the
    # correlator; C sits between the electronics-side direction-independent
    # terms and the sky-side direction-dependent ones, because leakage and gains
    # are defined in the receptor's own basis; E is sky-side of C, and P is
    # sky-side of E.  Configured terms take their canonical slots around those
    # three.
    if frame_term is _BUILD_FRAME_TERM:
        frame_term = build_receptor_frame_term(
            instrument=instrument,
            receptors=receptors,
            beam_system=beam_system,
            location=location,
        )
    solver_owned: dict[str, JonesTerm] = {
        "C": receptor_config_term,
        "E": e_jones,
    }
    if not native_feeds:
        solver_owned["H"] = basis_transform_term
    if frame_term is not None:
        solver_owned["P"] = frame_term
    configured = {term.name: term for term in jones_terms.chain_terms}

    chain = JonesChain(backend)
    for letter in CANONICAL_CHAIN_ORDER:
        term = solver_owned.get(letter) or configured.get(letter)
        if term is not None:
            chain.add_term(term)

    return chain
