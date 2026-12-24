# radiosim/core/visibility_healpix.py
"""
HEALPix-based visibility calculation for diffuse emission.

This module provides visibility calculation that works directly with HEALPix
brightness temperature maps, avoiding the inefficiency of converting each
pixel to a point source.

The key advantages over the point source approach:
1. Works in brightness temperature (K) - more physical for diffuse emission
2. No per-pixel point-source objects
3. Pixel coordinates pre-computed and cached

Brightness temperature becomes flux density per pixel and channel. Stokes I
uses the sky model's ``brightness_conversion``: the linear Rayleigh-Jeans
factor ``2 k nu^2 / c^2 * Omega_pix`` by default (radio maps in kelvin are
Rayleigh-Jeans brightness temperatures, and the conversion is sign-preserving,
so zero and negative pixels are valid), or the exact Planck law, evaluated on
the host, only when the model explicitly selects
``brightness_conversion = "planck"``. Under Planck every Stokes-I pixel of
every simulated channel must be finite and strictly positive; otherwise the
solver raises ``ValueError`` before any visibility work rather than zeroing
those pixels. Stokes Q, U and V use the model's
``polarization_brightness_conversion``: the linear Rayleigh-Jeans factor by
default, or, when the model selects ``"planck"``, the Planck law applied to
each Stokes parameter's own temperature (``X_nu = B_nu(T_X) Omega_pix``, the
reading :mod:`radiosim.core.sky.operations.convert` writes and reads back),
which needs every Q/U/V pixel of every simulated channel finite and strictly
positive and otherwise raises ``ValueError`` before any visibility work. A
model with ``coherent_brightness_conversion=True`` is read with Rayleigh-Jeans
for Stokes I and for Q/U/V whatever its two labels say, as
``materialize_point_sources_model`` reads it. ``output_units="K.sr"`` exists
only on the Stokes-I path; asking for it on the polarized path raises.

Each pixel centre is moved to its apparent direction (aberration and light
deflection included). ``pixel_measure`` says what stays fixed when it moves:
the pixel's flux (``catalogue_flux``: ``Omega_pix`` is the catalogue pixel
area at every time) or its brightness (``apparent_brightness``: ``Omega_pix``
is multiplied by the apparent-to-catalogue solid angle ratio, which departs
from one by up to about 2.1e-4). The argument has no default.

References
----------
- healvis: https://github.com/rasg-affiliates/healvis
- pyuvsim: https://github.com/RadioAstronomySoftwareGroup/pyuvsim
"""

import logging
from importlib import import_module
from typing import TYPE_CHECKING, Any, Final

if TYPE_CHECKING:
    from radiosim.core.instrument_adapters import SolverInstrumentView
    from radiosim.core.time_grid import ObservationTimeGrid

import numpy as np

from radiosim.backends import ArrayBackend
from radiosim.core.apparent_tangents import apparent_solid_angle_ratio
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
from radiosim.core.iers import (
    require_iers_coverage,
    runs_under_pinned_earth_orientation,
)
from radiosim.core.instrument import AntennaId
from radiosim.core.instrument_adapters import InstrumentAdapterInvariantError
from radiosim.core.jones.antenna_geometry import apparent_celestial_pole
from radiosim.core.jones.baseline_errors import (
    BaselineFactors,
    evaluate_baseline_factors,
    smears_feed_products,
)
from radiosim.core.jones.directions import DirectionBatch
from radiosim.core.jones.evaluate import JonesTermMemo, evaluate_antenna_jones
from radiosim.core.jones.geometric import uvw_in_wavelengths
from radiosim.core.jones_terms import EMPTY_JONES_TERMS, ResolvedJonesTerms
from radiosim.core.phase_center import TrackedPhaseCenter
from radiosim.core.phase_center import (
    phase_center_enu as tracked_phase_center_enu,
)
from radiosim.core.phase_center import (
    require_tracked_phase_center as _require_tracked_phase_center,
)
from radiosim.core.polarization import stokes_to_coherency
from radiosim.core.polarization_transport import (
    tangent_basis_angle,
    transport_linear_stokes,
)
from radiosim.core.precision import PHASE_PATH_REAL_DTYPE
from radiosim.core.receptor import ResolvedReceptorSet
from radiosim.core.runtime_config import ResolvedSolverExecutionConfig
from radiosim.core.sky import (
    SkyModel,
    brightness_temp_to_flux_density,
    rayleigh_jeans_factor,
)
from radiosim.core.sky.containers.constants import (
    C_LIGHT,
    BrightnessConversion,
    require_planck_temperatures,
)
from radiosim.core.solver_partition import (
    SERIAL_SOLVER_EXECUTION,
    execute_time_blocks,
    require_solver_execution,
)
from radiosim.core.source_bucketing import (
    PRODUCTION_SOURCE_BUCKET_POLICY,
    _pad_host_repeated,
    _pad_host_zeros,
    _require_source_bucket_policy,
    _resolve_source_bucket,
)

# The chain builder, the run-constant receptor terms, and the sidereal-time host
# stage are shared with the point solver rather than reimplemented here.  That
# sharing is the point: a second private copy of "which terms are in the chain"
# is a defect waiting to happen, and importing the one builder is
# what makes it impossible for the two solvers to disagree about the chain.
from radiosim.core.visibility import (  # noqa: E402
    _build_jones_chain,
    _HostHorizontalRange,
    _require_jones_terms,
    _resolved_receptor_terms,
    build_receptor_frame_term,
    reporting_basis_transform,
)
from radiosim.jobs.hooks import checkpoint_share

# astropy ships no type information; the same class, taken as ``Any``.
AltAz: Any = import_module("astropy.coordinates").AltAz

logger = logging.getLogger(__name__)

#: The factors of a run that configured no baseline-dependent term; see
#: ``core/visibility.py`` for why the empty case is a named constant.
EMPTY_BASELINE_FACTORS = BaselineFactors()

#: What the solver keeps fixed when a pixel moves to its apparent direction.
#: ``catalogue_flux``: the pixel's flux, its brightness times the catalogue
#: pixel area.  ``apparent_brightness``: the pixel's brightness, so its flux is
#: that brightness times the area the pixel covers in the apparent frame.
HEALPIX_PIXEL_MEASURES: Final = ("catalogue_flux", "apparent_brightness")


def _require_backend(backend: object) -> ArrayBackend:
    if not isinstance(backend, ArrayBackend):
        raise TypeError("backend must be an ArrayBackend")
    return backend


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


def _require_bool(value: object, *, field_name: str) -> bool:
    if type(value) is not bool:
        raise TypeError(f"{field_name} must be a bool")
    return value


def _require_pixel_measure(value: object) -> str:
    """Return a stated pixel measure; there is no default reading."""
    if type(value) is not str or value not in HEALPIX_PIXEL_MEASURES:
        raise ValueError(
            "pixel_measure must be one of "
            f"{', '.join(repr(name) for name in HEALPIX_PIXEL_MEASURES)}"
        )
    return value


def _require_receptors(receptors: object) -> ResolvedReceptorSet:
    if type(receptors) is not ResolvedReceptorSet:
        raise TypeError(
            "receptors must be an exact ResolvedReceptorSet from resolve_receptors()"
        )
    return receptors


def _host_preprocess_time_step(
    pixel_coords: Any,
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
    altaz = pixel_coords.transform_to(AltAz(obstime=obstime, location=location))
    az_rad = altaz.az.rad
    alt_rad = altaz.alt.rad
    above_horizon = alt_rad > 0
    return above_horizon, alt_rad[above_horizon], az_rad[above_horizon]


def _host_direction_cosines(
    altitude_rad: np.ndarray,
    azimuth_rad: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Direction cosines ``(l, m, n)`` in the local ENU frame, on the host.

    The second half of the host-preprocessing stage: a fixed-cost
    trigonometric transform of the astropy output, evaluated once per time step
    and then transferred once. ``l`` is East, ``m`` is North, ``n`` is Up.
    """
    return (
        np.cos(altitude_rad) * np.sin(azimuth_rad),
        np.cos(altitude_rad) * np.cos(azimuth_rad),
        np.sin(altitude_rad),
    )


def _host_visible_stokes(
    stokes_map: Any,
    above_horizon: np.ndarray,
) -> np.ndarray | None:
    """One host cast of one Stokes map down to the visible pixels.

    This is the single host cast
    allowed on the HEALPix sky-data path: boolean-mask a HEALPix map (which is
    always a host NumPy array, because it came from healpy or a FITS reader) and
    promote it to ``float64``. P-b performs the scalar physical-unit conversion
    on this logical host array, appends exact-zero flux, and then crosses the
    backend boundary. Coherency assembly and contraction remain backend-routed.

    Returns ``None`` when the map is absent, so the caller can supply an exact
    zero host array at the scheduled kernel size before backend conversion.
    """
    if stokes_map is None:
        return None
    return np.asarray(stokes_map)[above_horizon].astype(np.float64)


def _host_planck_flux_density(
    temperature_k: np.ndarray,
    frequency_hz: float,
    omega_pixel: float,
) -> np.ndarray:
    """Named host-preprocessing stage for the Planck brightness conversion.

    This stage stays on the host deliberately: it is a nonlinear scalar
    transform of sky data, not a hot array operation, and it runs once per
    (time, frequency) rather than per baseline. Every temperature must be
    finite and strictly positive -- the whole-map preflight in
    :func:`_require_planck_stokes_i_domain` has already rejected any other
    value, and the conversion itself rejects it again rather than zeroing it.
    """
    return brightness_temp_to_flux_density(
        np.asarray(temperature_k, dtype=np.float64),
        frequency_hz,
        omega_pixel,
        method="planck",
    )


def _require_planck_stokes_i_domain(
    sky_model: SkyModel, frequencies: np.ndarray
) -> None:
    """Reject a Planck-labelled Stokes-I map with any pixel outside T > 0.

    The check runs over the whole stored map at every simulated channel, not
    only the pixels above the horizon at one time step, so whether a run is
    accepted never depends on the observing epoch.
    """
    assert sky_model.healpix is not None
    for freq in frequencies:
        require_planck_temperatures(
            sky_model.healpix.get_map_at_frequency(float(freq)),
            context=(
                f"HEALPix visibility solver, Stokes I at {float(freq) / 1e6:.6g} MHz"
            ),
        )


def _require_planck_polarization_domain(
    sky_model: SkyModel, frequencies: np.ndarray
) -> None:
    """Reject Planck-labelled Q/U/V maps with any pixel outside T > 0.

    A Planck-labelled Stokes-X map holds the temperature ``T_X`` with
    ``X_nu = B_nu(T_X) Omega_pix``, defined only for finite ``T_X > 0``. The
    whole stored map is checked at every simulated channel, so acceptance never
    depends on which pixels are above the horizon.
    """
    assert sky_model.healpix is not None
    for freq in frequencies:
        maps = sky_model.healpix.get_stokes_maps_at_frequency(float(freq))
        for name, stokes_map in zip(("Q", "U", "V"), maps[1:], strict=True):
            if stokes_map is None:
                continue
            values = np.asarray(stokes_map)
            bad = ~(np.isfinite(values) & (values > 0))
            n_bad = int(np.count_nonzero(bad))
            if n_bad:
                raise ValueError(
                    "HEALPix visibility solver, Stokes "
                    f"{name} at {float(freq) / 1e6:.6g} MHz: "
                    "polarization_brightness_conversion='planck' reads each "
                    "Stokes map as the temperature T with X = B_nu(T) Omega_pix, "
                    f"which is undefined for {n_bad} of {values.size} pixel(s) "
                    "with T <= 0 K or a non-finite value. Polarized brightness "
                    "may be negative; if these maps are Rayleigh-Jeans "
                    "temperatures, label them "
                    "polarization_brightness_conversion='rayleigh-jeans'."
                )


def _host_stokes_flux_density(
    stokes_vis: np.ndarray | None,
    conversion: BrightnessConversion,
    frequency_hz: float,
    omega_pixel: float,
) -> np.ndarray | None:
    """Host Planck flux density of one visible Q/U/V slice, or ``None``.

    Only the Planck label reaches this stage; the Rayleigh-Jeans path keeps its
    linear on-backend arithmetic unchanged.
    """
    if stokes_vis is None:
        return None
    assert conversion is BrightnessConversion.PLANCK
    return _host_planck_flux_density(stokes_vis, frequency_hz, omega_pixel)


def _canonical_antenna_id(
    instrument: "SolverInstrumentView",
    antenna_number: int,
) -> AntennaId:
    """Resolve one exact canonical antenna identity from the solver view."""
    row = instrument.row_for_number(antenna_number)
    try:
        name = instrument.antenna_names[row]
    except IndexError as exc:
        raise InstrumentAdapterInvariantError(
            f"antenna row {row} has no canonical name in the solver instrument view"
        ) from exc
    return AntennaId(antenna_number, name)


def compute_beam_squared_integral(
    beam_power: np.ndarray, pixel_solid_angle: float
) -> float:
    """Compute the beam squared integral (beam solid angle).

    Omega_pp = sum(B^2 * Omega_pix)

    Useful for power spectrum normalization.

    Parameters
    ----------
    beam_power : ndarray
        Beam power pattern B^2, shape (N_pixels,).
    pixel_solid_angle : float
        Solid angle per pixel in steradians.

    Returns
    -------
    float
        Beam squared integral in steradians.
    """
    return float(np.sum(beam_power * pixel_solid_angle))


@runs_under_pinned_earth_orientation
def _calculate_visibility_healpix(
    sky_model: SkyModel,
    instrument: "SolverInstrumentView",
    beam_system: BeamSystem,
    location: Any,
    time_grid: "ObservationTimeGrid",
    frequencies: Any,
    backend: ArrayBackend,
    receptors: ResolvedReceptorSet,
    jones_terms: ResolvedJonesTerms = EMPTY_JONES_TERMS,
    output_units: str = "Jy",
    include_polarization: bool = False,
    solver_execution: ResolvedSolverExecutionConfig = SERIAL_SOLVER_EXECUTION,
    *,
    pixel_measure: str,
    phase_center: TrackedPhaseCenter | None = None,
    _source_bucket_policy: str = PRODUCTION_SOURCE_BUCKET_POLICY,
) -> Any:
    """
    Calculate visibility directly from HEALPix brightness temperature map.

    This function computes visibilities using the direct sum over HEALPix pixels,
    converting each pixel's Stokes-I brightness temperature to flux density with
    the sky model's ``brightness_conversion``. Under the default
    ``"rayleigh-jeans"`` convention the conversion is the linear factor
    ``2kν²/c² × Ω_pixel`` and negative pixels keep their sign; under an
    explicit ``"planck"`` convention each pixel is converted with the exact
    Planck law ``B_ν(T) = 2hν³/c² / (exp(hν/kT) - 1)`` and any pixel with
    ``T <= 0`` or a non-finite value raises ``ValueError``. Stokes Q/U/V use
    ``polarization_brightness_conversion`` the same way (Planck per Stokes
    parameter, strictly positive pixels only), and
    ``coherent_brightness_conversion=True`` reads all four with Rayleigh-Jeans.

    **Scalar mode** (default, Rayleigh-Jeans shown):

    ``V(b, ν) = (2kν²/c²) × Ω_pixel × Σ_pixels T(p) × exp(-2πi b·ŝ(p) / λ)``

    **Polarized mode** (``include_polarization=True``):

    ``V_pq(ν) = Σ_pixels J_p(p) @ C(p) @ J_q^H(p) × exp(-2πi b·ŝ(p) / λ)``

    where C(p) is the 2×2 coherency matrix built from Stokes I/Q/U/V per pixel.

    Parameters
    ----------
    sky_model : SkyModel
        Sky model in HEALPix mode (brightness temperature in K).
    instrument : SolverInstrumentView
        Owned canonical antenna values and selected baseline geometry.
    beam_system : BeamSystem
        Canonical per-antenna beam evaluator.
    location : EarthLocation
        Observer's geographical location.
    time_grid : ObservationTimeGrid
        Exact canonical UTC sample-center grid.
    frequencies : ndarray
        Canonical frequency centers in Hz.
    receptors : ResolvedReceptorSet
        Canonical resolved receptor inventory from ``resolve_receptors()``.
        Supplies the always-present ``C`` and ``H`` factors at their canonical
        positions in the same chain used by the point path.  Reported
        cross-hands follow the selected basis and the complete configured
        physics; they are not forced to zero.
    jones_terms : ResolvedJonesTerms, optional
        The run's resolved Jones-term inventory.  It reaches the chain through the *same*
        ``_build_jones_chain`` the point solver uses, which is what makes a
        configured term unable to apply to point sources without also applying
        to the diffuse sky.  The default is the empty inventory.
    output_units : str, default="Jy"
        Output units: "Jy" (convert to Jansky) or "K.sr" (keep temperature ×
        solid angle). "K.sr" is defined only for the Stokes-I path; with
        polarized maps and ``include_polarization=True`` it raises
        ``ValueError``.
    include_polarization : bool, default=False
        If True and sky model has polarized HEALPix maps, compute full 2×2
        visibility matrices using the RIME with Jones beam matrices. Output
        The returned cube retains the same canonical shape in both paths.
    solver_execution : ResolvedSolverExecutionConfig, optional
        Resolved solver worker policy. ``workers=1`` (the default) is the exact
        serial path; ``workers=N`` distributes contiguous time blocks over a
        thread pool of ``N`` threads and reassembles them in time order, which
        is bit-identical to the serial result for every ``N``.
    pixel_measure : {"catalogue_flux", "apparent_brightness"}
        What stays fixed when a pixel centre moves to its apparent direction
        (aberration and light deflection). Required: both readings are
        legitimate and their visibilities differ by about 1e-4.
        ``"catalogue_flux"`` treats the map as a set of fluxes attached to the
        pixel centres, ``T * Omega_pix`` with the catalogue pixel area.
        ``"apparent_brightness"`` treats it as a brightness field, so the flux
        is ``T * Omega_pix * J`` with ``J`` the apparent-to-catalogue solid
        angle ratio of the pixel centre at that sample
        (:func:`radiosim.core.apparent_tangents.apparent_solid_angle_ratio`).
        Neither applies the Doppler change of the brightness itself.
    phase_center : TrackedPhaseCenter or None, optional
        ``None`` (the default) phases to the fixed local zenith, exactly as
        before; a tracked centre replaces the zenith in ``K`` and ``Q`` with
        its direction ``s0(t)``, computed by the same transform as the pixels.

    Returns
    -------
    backend array
        Receptor visibility cube with shape ``(T, B, F, 2, 2)``.

    Raises
    ------
    radiosim.core.iers.IersCoverageError
        If a sample centre lies outside the pinned offline IERS table.  The
        whole computation runs under that one table
        (:func:`radiosim.core.iers.pinned_earth_orientation`), never under
        whatever table astropy would find or download, and the caller's astropy
        IERS state is restored afterwards.
    """
    from radiosim.core.instrument_adapters import SolverInstrumentView
    from radiosim.core.time_grid import ObservationTimeGrid

    if type(instrument) is not SolverInstrumentView:
        raise TypeError("instrument must be a SolverInstrumentView")
    if type(beam_system) is not BeamSystem:
        raise TypeError("beam_system must be an exact BeamSystem")
    if type(time_grid) is not ObservationTimeGrid:
        raise TypeError("time_grid must be an exact ObservationTimeGrid")
    # Every sample centre must lie inside the pinned Earth-orientation table
    # before any solver computation; the whole body runs under that table.
    require_iers_coverage(time_grid)
    backend = _require_backend(backend)
    frequencies = _require_frequencies(frequencies)
    if type(output_units) is not str or output_units not in {"Jy", "K.sr"}:
        raise ValueError("output_units must be 'Jy' or 'K.sr'")
    include_polarization = _require_bool(
        include_polarization,
        field_name="include_polarization",
    )
    receptors = _require_receptors(receptors)
    jones_terms = _require_jones_terms(jones_terms)
    solver_execution = require_solver_execution(solver_execution)
    source_bucket_policy = _require_source_bucket_policy(_source_bucket_policy)
    phase_center = _require_tracked_phase_center(phase_center)
    pixel_measure = _require_pixel_measure(pixel_measure)
    if sky_model.healpix is None:
        raise ValueError(
            "sky_model must contain a HEALPix payload. "
            "Materialize a HEALPix payload first (for point-source catalogs) "
            "or load a diffuse HEALPix model with frequencies=...."
        )
    # Bound once after the check, so the per-channel closure sees it non-None.
    healpix_payload = sky_model.healpix
    xp = backend.xp
    output_complex_dtype = backend.get_complex_dtype("output")

    # One resolved complex dtype for the whole Jones chain, from the precision
    # model rather than from a literal, exactly as the point solver resolves it;
    # the sum over pixels runs in this dtype as well
    jones_complex_dtype = backend.get_complex_dtype("accumulation")
    accumulation_real_dtype = backend.get_real_dtype("accumulation")

    # Determine if we should use the polarized path
    use_polarization = include_polarization and sky_model.has_polarized_healpix_maps

    # Get multi-frequency map metadata
    nside = sky_model.healpix.nside
    omega_pixel = sky_model.healpix.pixel_solid_angle
    pixel_coords = sky_model.healpix.pixel_coords
    n_pixels = len(pixel_coords)

    pol_label = "polarized (2x2 RIME)" if use_polarization else "scalar"
    logger.info(
        f"HEALPix visibility calculation: nside={nside}, {n_pixels} pixels, {pol_label}"
    )
    logger.info(
        f"Pixel solid angle: {omega_pixel:.6f} sr ({np.degrees(np.sqrt(omega_pixel)):.3f}\u00b0)"
    )

    n_times = len(time_grid)
    sample_times = time_grid.as_astropy()

    # Setup baseline info
    selected_pairs = instrument.selected_pairs
    n_baselines = len(selected_pairs)
    n_freqs = len(frequencies)

    # Baseline vectors in local ENU, kept on the host: ``uvw_in_wavelengths``
    # divides there and places the quotient.  The phase path is float64 under
    # every precision configuration.
    baseline_vectors = np.asarray(
        instrument.baseline_vectors_enu_m,
        dtype=PHASE_PATH_REAL_DTYPE,
    )

    logger.info(
        f"Computing visibilities: {n_times} times \u00d7 {n_freqs} freqs "
        f"\u00d7 {n_baselines} baselines"
    )

    # Any degenerate axis leaves nothing to assemble.
    if n_times == 0 or n_baselines == 0 or n_freqs == 0:
        return backend.zeros_complex(
            (n_times, n_baselines, n_freqs, 2, 2),
            dtype=output_complex_dtype,
        )

    # The sky model's Stokes-I convention, read once. Under an explicit Planck
    # convention every pixel that the run converts must be inside the Planck
    # domain; reject the map up front instead of zeroing offending pixels.
    if use_polarization and output_units != "Jy":
        raise ValueError(
            "output_units='K.sr' is defined only for the Stokes-I path: the "
            "polarized path builds coherencies in Jy. Use output_units='Jy', "
            "or include_polarization=False for a Stokes-I K.sr cube."
        )
    # Coherent mode reads every map with Rayleigh-Jeans, as
    # ``materialize_point_sources_model`` does; otherwise each component's own
    # label applies.
    if sky_model.coherent_brightness_conversion:
        stokes_i_conversion = BrightnessConversion.RAYLEIGH_JEANS
        stokes_pol_conversion = BrightnessConversion.RAYLEIGH_JEANS
    else:
        stokes_i_conversion = BrightnessConversion(sky_model.brightness_conversion)
        stokes_pol_conversion = BrightnessConversion(
            sky_model.polarization_brightness_conversion
        )
    converts_stokes_i_to_jy = use_polarization or output_units == "Jy"
    if stokes_i_conversion is BrightnessConversion.PLANCK and converts_stokes_i_to_jy:
        _require_planck_stokes_i_domain(sky_model, frequencies)
    if stokes_pol_conversion is BrightnessConversion.PLANCK and use_polarization:
        _require_planck_polarization_domain(sky_model, frequencies)

    # ``C`` and ``H`` are direction, time, and frequency independent, so the two
    # receptor terms are built once for the whole call rather than rebuilt inside
    # the time loop (the pair of run-constant chain terms that produce the
    # constant ``H_p @ C_p`` product, hoisted to the same place).
    selected_numbers = {number for pair in selected_pairs for number in pair}
    ant_nums = tuple(
        number for number in instrument.antenna_numbers if number in selected_numbers
    )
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
        for ant1, ant2 in selected_pairs
    )
    selected_rows = tuple(instrument.row_for_number(number) for number in ant_nums)
    # Where each baseline's two antennas sit in the evaluated batch.
    _position = {row: index for index, row in enumerate(selected_rows)}
    antenna_pairs = (
        tuple(_position[row_p] for row_p, _ in selected_row_pairs),
        tuple(_position[row_q] for _, row_q in selected_row_pairs),
    )

    # The one compiled kernel. Solver calls share its leaf, so a compiling
    # backend reuses the executables of shapes it has already seen.
    contraction = baseline_contraction_for(backend)
    baseline_terms = jones_terms.baseline_terms

    # ==========================================================================
    # TIME LOOP
    #
    # Each time step is prepared on the host on its own (``_time_step``). Steps
    # that fit one call of the kernel together are then contracted as one block
    # (``_time_block``).
    #
    # Output accumulation: one (B, 2, 2) block per time and channel, one
    # (B, F, 2, 2) block per time, and exactly one (T, B, F, 2, 2) assembly per
    # call.
    #
    # Every time step reads only run-constant inputs, so contiguous time ranges
    # are exactly the unit of solver worker parallelism.
    # ==========================================================================
    has_envelope = bool(baseline_terms)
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
        above_horizon, alt_vis, az_vis = horizontal.at(time_idx)
        if not np.any(above_horizon):
            return None

        # The tracked centre's ENU direction at this sample, through the same
        # transform as the pixels (``None`` keeps the zenith-drift phase).
        phase_center_enu_t = (
            None
            if phase_center is None
            else tracked_phase_center_enu(phase_center, current_obstime, location)
        )

        transport_angle = None
        if use_polarization:
            transport_angle = tangent_basis_angle(
                pixel_coords, current_obstime, location, mask=above_horizon
            )

        logical_n_visible = int(np.sum(above_horizon))
        source_bucket = _resolve_source_bucket(
            logical_n_visible,
            supports_compilation=backend.supports_compilation,
            policy=source_bucket_policy,
        )

        dir_l, dir_m, dir_n = _host_direction_cosines(alt_vis, az_vis)
        # P-b repeats a finite real visible direction before any backend or
        # Jones work. Signal is converted from logical HEALPix temperatures and
        # zero-padded separately for each channel below.
        alt_vis = _pad_host_repeated(alt_vis, source_bucket)
        az_vis = _pad_host_repeated(az_vis, source_bucket)
        dir_l = _pad_host_repeated(dir_l, source_bucket)
        dir_m = _pad_host_repeated(dir_m, source_bucket)
        dir_n = _pad_host_repeated(dir_n, source_bucket)
        dir_l_xp = backend.asarray(dir_l, dtype=PHASE_PATH_REAL_DTYPE)
        dir_m_xp = backend.asarray(dir_m, dtype=PHASE_PATH_REAL_DTYPE)
        dir_n_xp = backend.asarray(dir_n, dtype=PHASE_PATH_REAL_DTYPE)
        kernel_n_visible = source_bucket.kernel_count
        logger.debug(
            "HEALPix source bucket at time step %d/%d: logical=%d, kernel=%d",
            time_idx + 1,
            n_times,
            source_bucket.logical_count,
            source_bucket.kernel_count,
        )

        # The one direction batch every Jones term sees at this time step -- the
        # visible pixels, in both the horizontal and the equatorial frame.
        pole = apparent_celestial_pole(current_obstime, location)
        directions = DirectionBatch.from_horizontal(
            alt_rad=alt_vis,
            az_rad=az_vis,
            dir_l=dir_l,
            dir_m=dir_m,
            dir_n=dir_n,
            latitude_rad=pole.altitude_rad,
            pole_azimuth_rad=pole.azimuth_rad,
            local_sidereal_time_rad=pole.local_sidereal_time_rad,
        )

        angle_xp = (
            backend.asarray(
                _pad_host_repeated(transport_angle, source_bucket),
                dtype=backend.default_real_dtype,
            )
            if transport_angle is not None
            else None
        )
        # The apparent-to-catalogue solid angle of every visible pixel, one
        # factor for all four Stokes parameters and every channel.  ``None``
        # under ``catalogue_flux``, which multiplies nothing.
        area_ratio_xp = (
            backend.asarray(
                _pad_host_repeated(
                    apparent_solid_angle_ratio(
                        pixel_coords[above_horizon], current_obstime, location
                    ),
                    source_bucket,
                ),
                dtype=backend.default_real_dtype,
            )
            if pixel_measure == "apparent_brightness"
            else None
        )

        def _channel_operands(freq_idx: int) -> tuple[ChannelOperands, Any]:
            """Build one channel's kernel operands, and its ``M`` factor."""
            freq = frequencies[freq_idx]
            wavelength_m = float(C_LIGHT) / float(freq)

            if use_polarization:
                # ----- POLARIZED PATH -----
                # Get all Stokes maps at this frequency
                I_map, Q_map, U_map, V_map = (
                    healpix_payload.get_stokes_maps_at_frequency(freq)
                )

                # One logical host cast per map. Linear RJ data
                # is zero-padded before the backend boundary; nonlinear Planck
                # data is converted first and then padded as zero flux.
                I_vis = _host_visible_stokes(I_map, above_horizon)
                assert I_vis is not None  # I is mandatory on a HEALPix payload
                Q_vis = _host_visible_stokes(Q_map, above_horizon)
                U_vis = _host_visible_stokes(U_map, above_horizon)
                V_vis = _host_visible_stokes(V_map, above_horizon)

                # A dummy thermodynamic temperature must never enter nonlinear
                # Planck conversion. RJ is linear, so zero-temperature padding
                # before its scalar conversion is exactly zero flux.
                if stokes_i_conversion is BrightnessConversion.RAYLEIGH_JEANS:
                    rj_factor_I = rayleigh_jeans_factor(
                        freq, omega_pixel, dtype=backend.default_real_dtype
                    )
                    # Preserve the accepted cast-before-multiply arithmetic:
                    # fast NumPy/Dask cast the logical temperatures to float32
                    # before applying the scalar. RJ is linear, so host-side
                    # zero-temperature padding is exactly zero signal while the
                    # real-source bytes remain unchanged.
                    I_jy = (
                        backend.asarray(
                            _pad_host_zeros(I_vis, source_bucket),
                            dtype=backend.default_real_dtype,
                        )
                        * rj_factor_I
                    )
                else:
                    # Named host-preprocessing stage, host-side by design.
                    I_jy_host = _host_planck_flux_density(
                        I_vis,
                        freq,
                        omega_pixel,
                    )
                    I_jy = backend.asarray(
                        _pad_host_zeros(I_jy_host, source_bucket),
                        dtype=backend.default_real_dtype,
                    )

                # Stokes Q/U/V: the polarized label (RJ by default; Planck is
                # converted on the host first and padded as zero flux, like I).
                rj_factor_pol = rayleigh_jeans_factor(
                    freq, omega_pixel, dtype=backend.default_real_dtype
                )
                zero_stokes = backend.zeros(
                    (kernel_n_visible,),
                    dtype=backend.default_real_dtype,
                )
                if stokes_pol_conversion is BrightnessConversion.PLANCK:
                    Q_vis = _host_stokes_flux_density(
                        Q_vis, stokes_pol_conversion, freq, omega_pixel
                    )
                    U_vis = _host_stokes_flux_density(
                        U_vis, stokes_pol_conversion, freq, omega_pixel
                    )
                    V_vis = _host_stokes_flux_density(
                        V_vis, stokes_pol_conversion, freq, omega_pixel
                    )
                    rj_factor_pol = 1.0
                Q_jy = (
                    backend.asarray(
                        _pad_host_zeros(Q_vis, source_bucket),
                        dtype=backend.default_real_dtype,
                    )
                    * rj_factor_pol
                    if Q_vis is not None
                    else zero_stokes
                )
                U_jy = (
                    backend.asarray(
                        _pad_host_zeros(U_vis, source_bucket),
                        dtype=backend.default_real_dtype,
                    )
                    * rj_factor_pol
                    if U_vis is not None
                    else zero_stokes
                )
                V_jy = (
                    backend.asarray(
                        _pad_host_zeros(V_vis, source_bucket),
                        dtype=backend.default_real_dtype,
                    )
                    * rj_factor_pol
                    if V_vis is not None
                    else zero_stokes
                )

                if angle_xp is not None:
                    Q_jy, U_jy = transport_linear_stokes(Q_jy, U_jy, angle_xp, xp=xp)

                if area_ratio_xp is not None:
                    I_jy, Q_jy, U_jy, V_jy = (
                        stokes * area_ratio_xp for stokes in (I_jy, Q_jy, U_jy, V_jy)
                    )

                # Build per-pixel coherency matrices: (n_visible, 2, 2)
                coherency = stokes_to_coherency(I_jy, Q_jy, U_jy, V_jy, xp=xp)

            else:
                # ----- I-ONLY PATH -----
                full_temp_map = healpix_payload.get_map_at_frequency(freq)
                # One logical host cast, then domain-safe host
                # padding before the backend boundary.
                temp_vis = _host_visible_stokes(full_temp_map, above_horizon)
                assert temp_vis is not None

                if output_units == "Jy":
                    if stokes_i_conversion is BrightnessConversion.RAYLEIGH_JEANS:
                        rj_factor = rayleigh_jeans_factor(
                            freq, omega_pixel, dtype=backend.default_real_dtype
                        )
                        signal = (
                            backend.asarray(
                                _pad_host_zeros(temp_vis, source_bucket),
                                dtype=backend.default_real_dtype,
                            )
                            * rj_factor
                        )
                    else:
                        # Named host-preprocessing stage, host-side by design.
                        signal_host = _host_planck_flux_density(
                            temp_vis,
                            freq,
                            omega_pixel,
                        )
                        signal = backend.asarray(
                            _pad_host_zeros(signal_host, source_bucket),
                            dtype=backend.default_real_dtype,
                        )
                else:
                    signal = (
                        backend.asarray(
                            _pad_host_zeros(temp_vis, source_bucket),
                            dtype=backend.default_real_dtype,
                        )
                        * omega_pixel
                    )

                if area_ratio_xp is not None:
                    signal = signal * area_ratio_xp

                # Construct C=(I/2)I2, then apply the complete matrix RIME.
                coherency = backend.batch_eye(
                    (kernel_n_visible,),
                    2,
                    dtype=backend.default_complex_dtype,
                )
                coherency = coherency * (signal / 2.0)[:, None, None]

            # The same chain the point solver builds, evaluated through the same
            # shared evaluator after every source-bearing host input has its
            # scheduled kernel shape. A Jones term cannot
            # apply to point sources and silently not apply to diffuse sky.
            # Optional terms are spliced at their canonical positions; the
            # current empty inventory composes exactly ``H @ C @ E``.
            chain = _build_jones_chain(
                backend,
                instrument,
                alt_vis,
                az_vis,
                freq,
                freq_idx,
                kernel_n_visible,
                location,
                time_mjd=float(current_obstime.mjd),
                beam_system=beam_system,
                receptors=receptors,
                receptor_terms=receptor_terms,
                jones_terms=jones_terms,
                frame_term=frame_term,
                native_feeds=has_feed_smearing,
            )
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
                wavelength_m=wavelength_m,
                backend=backend,
            )

            # The baseline-dependent Hadamard terms, through the
            # same evaluator the point path uses -- which is what stops a
            # configured ``M`` or ``Q`` from corrupting point sources and
            # silently leaving the diffuse sky clean (one axis over).
            # Skipped entirely when the run configured none, so equivalent
            # current runs with the empty optional baseline-term inventory
            # execute no baseline-factor multiplication.
            baseline_factors = EMPTY_BASELINE_FACTORS
            envelope: Any = 1.0
            if baseline_terms:
                baseline_factors = evaluate_baseline_factors(
                    baseline_terms,
                    baseline_pairs=selected_pairs,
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
                    # The diffuse path has no Gaussian morphology envelope, so
                    # ``Q`` *is* the envelope here rather than a factor of it.
                    envelope = baseline_factors.envelope

            if not isinstance(envelope, float):
                envelope = backend.asarray(envelope, dtype=accumulation_real_dtype)
            # The HEALPix path always carries an explicit coherency -- the
            # I-only branch builds ``C = (I/2) I_2`` above -- so it never takes
            # the kernel's unpolarized specialization.
            return (
                ChannelOperands(
                    jones=tuple(jones_by_row[row] for row in selected_rows),
                    coherency=backend.asarray(coherency, dtype=jones_complex_dtype),
                    stokes_i=None,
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

        if time_idx % 10 == 0 or time_idx == n_times - 1:
            logger.debug(
                "Time step %d/%d: %d pixels visible, %d scheduled",
                time_idx + 1,
                n_times,
                logical_n_visible,
                kernel_n_visible,
            )

        return TimeStep(
            n_sources=kernel_n_visible,
            dir_l=dir_l_xp,
            dir_m=dir_m_xp,
            dir_n=dir_n_xp,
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
            n_freqs,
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
                    # ``M``, before the output cast, exactly as on the point path.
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
            step_shape=(n_baselines, n_freqs, 2, 2),
            dtype=output_complex_dtype,
        )
        if checkpoint is not None:
            outputs.extend(checkpoint.restored())
        horizontal = _HostHorizontalRange(
            pixel_coords, sample_times, location, stop=stop, n_sources=len(pixel_coords)
        )
        for steps in time_blocks(
            (
                _time_step(time_idx, horizontal)
                for time_idx in range(start + len(outputs), stop)
            ),
            n_times=stop - start,
            n_channels=n_freqs,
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
                        (n_baselines, n_freqs, 2, 2),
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
        thread_name_prefix="radiosim-healpix-solver",
    )

    logger.info(
        f"HEALPix visibility calculation complete. "
        f"Output units: {output_units}, "
        f"mode: {pol_label}"
    )

    # One (T, B, F, 2, 2) cube, assembled in a single operation.
    return backend.stack(cube_blocks, axis=0)


def calculate_visibility_healpix(
    sky_model: SkyModel,
    instrument: "SolverInstrumentView",
    beam_system: BeamSystem,
    location: Any,
    time_grid: "ObservationTimeGrid",
    frequencies: Any,
    backend: ArrayBackend,
    receptors: ResolvedReceptorSet,
    jones_terms: ResolvedJonesTerms = EMPTY_JONES_TERMS,
    output_units: str = "Jy",
    include_polarization: bool = False,
    solver_execution: ResolvedSolverExecutionConfig = SERIAL_SOLVER_EXECUTION,
    phase_center: TrackedPhaseCenter | None = None,
    *,
    pixel_measure: str,
) -> Any:
    """Calculate HEALPix visibility with production source scheduling.

    The public surface intentionally has no evidence-policy control. Production
    always uses power-of-two scheduling for compiling backends and identity
    scheduling for noncompiling backends.
    """
    return _calculate_visibility_healpix(
        sky_model=sky_model,
        instrument=instrument,
        beam_system=beam_system,
        location=location,
        time_grid=time_grid,
        frequencies=frequencies,
        backend=backend,
        receptors=receptors,
        jones_terms=jones_terms,
        output_units=output_units,
        include_polarization=include_polarization,
        solver_execution=solver_execution,
        pixel_measure=pixel_measure,
        phase_center=phase_center,
        _source_bucket_policy=PRODUCTION_SOURCE_BUCKET_POLICY,
    )


# Preserve the established user-facing API documentation while keeping the
# evidence-only scheduling keyword absent from the public signature.
calculate_visibility_healpix.__doc__ = _calculate_visibility_healpix.__doc__
