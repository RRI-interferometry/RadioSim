"""Abstract base class for visibility simulators.

This module defines the interface that all visibility simulators must implement,
allowing for different algorithms (direct RIME, m-mode harmonic, and any future
FFT- or matrix-based one) to be swapped without changing the user-facing API.

The design follows the Strategy pattern, enabling runtime selection of simulation
algorithms based on problem characteristics (source count, array density, etc.).
"""

import operator
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, cast

if TYPE_CHECKING:
    from radiosim.backends.base import ArrayBackend
    from radiosim.core.beam import BeamSystem
    from radiosim.core.instrument_adapters import SolverInstrumentView
    from radiosim.core.jones_terms import ResolvedJonesTerms
    from radiosim.core.receptor import ResolvedReceptorSet
    from radiosim.core.runtime_config import ResolvedSolverExecutionConfig
    from radiosim.core.sky.containers.model import SkyModel, SourceArrays
    from radiosim.core.time_grid import ObservationTimeGrid

import numpy as np

from radiosim.core.immutable import readonly_array, readonly_array_mapping
from radiosim.core.jones_terms import EMPTY_JONES_TERMS


@dataclass(frozen=True, slots=True)
class SkySolveRequest:
    """Every resolved input one registered strategy needs, at the sky boundary.

    The earlier registry was not a full-sky strategy boundary:
    ``calculate_visibilities`` accepted ``SourceArrays``, so the abstract
    interface described only the point component, ``Simulator.run()`` always
    called ``core.hybrid.solve_sky`` itself, and ``solve_sky`` dispatched point
    sources through the registered object while calling
    ``calculate_visibility_healpix`` directly.  Registering a second algorithm
    against that interface would have been false architecture, because HEALPix
    and hybrid runs would still have bypassed it.

    This request is the replacement boundary: one immutable object carrying the
    **whole** resolved ``SkyModel`` together with the point arrays, instrument
    view, beam system, location, time and frequency coordinates, receptors,
    Jones inventory, backend and worker policy.  ``RIMESimulator.solve`` is a
    thin wrapper around the maintained point/HEALPix/hybrid path, and
    ``MModeSimulator.solve`` consumes the same whole request and never calls the
    direct kernels.
    """

    sky_representation: str
    sky_model: "SkyModel"
    source_arrays: "SourceArrays | None"
    instrument: "SolverInstrumentView"
    beam_system: "BeamSystem"
    location: Any
    time_grid: "ObservationTimeGrid"
    frequencies: np.ndarray
    receptors: "ResolvedReceptorSet"
    jones: "ResolvedJonesTerms"
    backend: "ArrayBackend"
    worker_policy: "ResolvedSolverExecutionConfig"
    #: The resolved ``execution.mmode`` block, present only for an m-mode run.
    mmode: Any = None
    #: The resolved full-sidereal ``obs_time`` variant, when one was declared.
    era_grid: Any = None
    #: The tracked phase centre (``TrackedPhaseCenter``), or ``None`` for the
    #: fixed zenith drift.  The m-mode strategy never receives a tracked one:
    #: ``visibility.phase_center`` is refused for it at the config stage.
    phase_center: Any = None
    #: ``visibility.healpix_pixel_measure``; ``None`` when the document does
    #: not state it (a run with no HEALPix component, or an m-mode run).
    healpix_pixel_measure: str | None = None
    #: ``visibility.gaussian_source_model``; ``None`` when the document does not
    #: state it (a run without Gaussian sources, or an m-mode run).
    gaussian_source_model: str | None = None

    def __post_init__(self) -> None:
        # A frozen dataclass only prevents rebinding its fields. Detach the
        # numeric inputs too: neither caller-owned buffers nor an inspection
        # request may change the Simulator's future execution state.
        object.__setattr__(self, "frequencies", readonly_array(self.frequencies))
        if self.source_arrays is not None:
            # SourceArrays describes the read-only column schema; the proxy
            # supplies that schema without exposing dict mutation at runtime.
            snapshot = cast("SourceArrays", readonly_array_mapping(self.source_arrays))
            object.__setattr__(self, "source_arrays", snapshot)


@dataclass(frozen=True, slots=True)
class SkySolveOutcome:
    """The one receptor-visibility cube of a run and its solver record.

    Point, HEALPix and hybrid remain *solver provenance*, not separate output
    products, so a strategy returns one backend-native
    ``(T, B, F, 2, 2)`` receptor cube plus the component identity and element
    counts the result provenance publishes.
    """

    receptor_visibilities: Any
    components: tuple[str, ...]
    component_element_counts: tuple[int, ...]
    execution_path: Literal["scalar", "polarized"]
    component_seconds: tuple[float, ...] = ()
    #: Solver-specific provenance the API copies into the tagged result record.
    solver_record: Any = None
    #: The pinned Earth-orientation table a direct-sum solve ran under: its
    #: SHA-256 and the installed ``astropy-iers-data`` version.  The ``rime``
    #: strategy always sets both; the API copies them into the ``rime`` arm of
    #: the solver record.  An m-mode solve records its table inside
    #: ``solver_record`` instead.
    iers_table_sha256: str | None = None
    iers_package_version: str | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def seconds_for(self, name: str) -> float:
        """Return a component's wall time, or ``0.0`` when it did not run."""
        for index, component in enumerate(self.components):
            if component == name and index < len(self.component_seconds):
                return self.component_seconds[index]
        return 0.0


def _require_kernel_n_sources(
    n_sources: int,
    kernel_n_sources: int | None,
) -> int:
    """Resolve a non-contracting kernel source count for memory accounting."""
    if kernel_n_sources is None:
        return n_sources
    if isinstance(kernel_n_sources, bool):
        raise TypeError("kernel_n_sources must be a nonnegative integer or None")
    try:
        resolved = operator.index(kernel_n_sources)
    except TypeError as exc:
        raise TypeError(
            "kernel_n_sources must be a nonnegative integer or None"
        ) from exc
    if resolved < 0:
        raise ValueError("kernel_n_sources must be nonnegative")
    if resolved < n_sources:
        raise ValueError("kernel_n_sources cannot be smaller than n_sources")
    return resolved


class VisibilitySimulator(ABC):
    """
    Abstract base class for visibility simulators.

    This interface allows swapping visibility calculation algorithms without
    changing the user-facing API. Implementations can optimize for different
    scenarios (accuracy vs speed, few vs many sources, etc.).

    Current Implementations:
        - RIMESimulator: Direct RIME summation, O(N_src × N_bl × N_freq), accurate
        - MModeSimulator: m-mode full-sidereal harmonic forward model,
          point-source skies with scalar beams

    Those two are the registered ones. Other solver families -- an FFT/NUFFT
    solver, a matrix-based solver -- would be future registrations against this
    same interface; no release promises them and nothing here measures what
    they would cost.

    Examples
    --------
    >>> from radiosim.simulator import get_simulator
    >>> sim = get_simulator("rime")
    >>> print(sim.name, sim.complexity)
    rime O(N_src × N_bl × N_freq)

    The solver inputs come from :meth:`radiosim.api.Simulator.setup`, so the
    call itself is illustrative rather than executed:

    .. code-block:: python

        visibilities = sim.calculate_visibilities(
            instrument=instrument_view,
            beam_system=beam_system,
            source_arrays=source_arrays,
            frequencies=freqs,
            backend=backend,
            location=location,
            time_grid=time_grid,
        )
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """
        Short identifier for the simulator.

        Returns
        -------
        str
            Simulator name (e.g., 'rime', 'fft', 'matvis').
            Used for registry lookup and logging.
        """
        pass

    @property
    @abstractmethod
    def description(self) -> str:
        """
        Human-readable description of the simulator.

        Returns
        -------
        str
            Description including algorithm type and key characteristics.
        """
        pass

    @property
    def complexity(self) -> str:
        """
        Algorithm complexity in Big-O notation.

        Returns
        -------
        str
            Complexity string (e.g., 'O(N_src × N_bl × N_freq)').
            Default returns 'Unknown' if not overridden.
        """
        return "Unknown"

    @property
    def supports_polarization(self) -> bool:
        """
        Whether the simulator supports full polarization.

        Returns
        -------
        bool
            True if simulator computes full 2×2 Jones/coherency matrices.
            Default is True.
        """
        return True

    @property
    def supports_gpu(self) -> bool:
        """
        Whether an end-to-end accelerator run of this simulator has been
        measured.

        This is a claim about evidence, not about whether an accelerator
        library can be imported. RadioSim has measured none: the shipped
        ``RIMESimulator`` overrides this property to return ``False``, the
        standard gates use CPU-only JAX, and the isolated GPU environment is
        readiness infrastructure rather than accepted evidence. JAX on CPU has
        not been measured to be faster than NumPy.

        The conservative inherited value is ``False``. A subclass may return
        ``True`` only when an independently accepted end-to-end accelerator
        record names that exact implementation.

        Returns
        -------
        bool
            Whether a measured accelerator run backs this simulator.
        """
        return False

    @abstractmethod
    def calculate_visibilities(
        self,
        instrument: "SolverInstrumentView",
        beam_system: "BeamSystem",
        source_arrays: "SourceArrays",
        frequencies: np.ndarray,
        backend: "ArrayBackend",
        *,
        location: Any,
        time_grid: "ObservationTimeGrid",
        receptors: "ResolvedReceptorSet",
        jones_terms: "ResolvedJonesTerms" = EMPTY_JONES_TERMS,
    ) -> Any:
        """
        Calculate visibilities for all baselines.

        This is the core computation method that each simulator must implement.
        The specific algorithm (direct summation, FFT, matrix multiplication)
        depends on the implementation.

        Parameters
        ----------
        instrument : SolverInstrumentView
            Owned canonical antenna values and selected baseline geometry.

        beam_system : BeamSystem
            Exact canonical per-antenna beam evaluator.

        source_arrays : dict
            Dict of source arrays from ``SkyModel.as_point_source_arrays()``.

        frequencies : ndarray
            Frequency array in Hz. Shape: (N_freq,)

        backend : ArrayBackend
            Computation backend instance from radiosim.backends.
            Provides array operations (numpy-like API) and device management.
            Use get_backend("numpy"), get_backend("jax"), etc.

        location : EarthLocation
            Observer coordinates.

        time_grid : ObservationTimeGrid
            Exact canonical UTC sample-center grid.

        receptors : ResolvedReceptorSet
            Canonical resolved receptor inventory supplying the per-antenna
            receptor term C and reporting-basis transform H.

        jones_terms : ResolvedJonesTerms
            The one canonical Jones-term inventory for the run, resolved once in
            ``Simulator.setup()``.  It
            replaces an untyped dictionary parameter that no caller could ever
            populate: a solver receives resolved terms and never
            parses configuration.  The default is the empty optional-term
            inventory.  Always-present beam, receptor, reporting-basis, and
            geometric factors still apply; the default polarized linear receptor
            is the east-X permutation, not the historical identity.

        Returns
        -------
        backend array
            Receptor cube with shape ``(T, B, F, 2, 2)`` in canonical time,
            selected-baseline, frequency, receptor-row, receptor-column order.

        Raises
        ------
        ValueError
            If required parameters are missing or invalid.
        RuntimeError
            If computation fails (e.g., backend error, memory overflow).

        Notes
        -----
        The Radio Interferometer Measurement Equation (RIME) computes:

            V_pq = Σ_s J_p(s) @ C_s @ J_q(s)^H

        Where:

        - V_pq: 2×2 visibility matrix for baseline (p, q)
        - J_p(s): Jones matrix for antenna p, source s
        - C_s: 2×2 coherency matrix for source s (from Stokes params)
        - ^H: Hermitian conjugate

        The canonical Jones chain is
        J = H @ G @ B @ Rc @ Kd @ X @ D @ C @ E @ P @ T @ Z,
        with the leftmost term nearest the
        correlator and K applied separately as a scalar phase:

        - H: Reporting-basis transform
        - G: Electronic gains
        - B: Bandpass
        - Rc: Cable reflection ripple
        - Kd: Instrumental delay
        - X: Cross-hand phase and delay
        - D: Polarization leakage
        - C: Receptor configuration (basis and static feed rotation)
        - E: Primary beam response
        - P: Parallactic angle / field rotation
        - T: Troposphere
        - Z: Ionosphere (Faraday rotation)
        - K: Geometric phase (fringe rotation)
        """
        pass

    def solve(self, request: SkySolveRequest) -> SkySolveOutcome:
        """Solve one complete run from the whole-``SkyModel`` request.

        This is the strategy boundary: the high-level API calls only
        the selected registered strategy, and every representation -- point,
        HEALPix and hybrid -- arrives through this one method.  The inherited
        implementation raises, so a registered strategy that has not adopted the
        boundary cannot silently fall back to the direct kernels.

        Parameters
        ----------
        request : SkySolveRequest
            The immutable resolved inputs of one run.

        Returns
        -------
        SkySolveOutcome
            One backend-native ``(T, B, F, 2, 2)`` receptor cube and its
            component record.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement the whole-SkyModel "
            "solve(request) boundary"
        )

    def validate_inputs(
        self,
        instrument: "SolverInstrumentView",
        sources: list[dict],
        frequencies: np.ndarray,
        **kwargs,
    ) -> tuple[bool, list[str]]:
        """
        Validate inputs before computation.

        This method checks that all required data is present and correctly
        formatted. Override in subclasses for algorithm-specific validation.

        Parameters
        ----------
        instrument : SolverInstrumentView
            Canonical solver adapter (see calculate_visibilities).
        sources : list
            Source list (see calculate_visibilities).
        frequencies : ndarray
            Frequency array in Hz.
        **kwargs : dict
            Additional parameters to validate.

        Returns
        -------
        tuple
            (is_valid, errors) where:
                - is_valid: bool, True if all inputs are valid
                - errors: list of str, error messages (empty if valid)

        Examples
        --------
        .. code-block:: python

            sim = get_simulator("rime")
            valid, errors = sim.validate_inputs(
                instrument_view, baselines, sources, freqs
            )
            if not valid:
                for err in errors:
                    print(f"Validation error: {err}")
        """
        errors = []

        from radiosim.core.instrument_adapters import SolverInstrumentView

        if type(instrument) is not SolverInstrumentView:
            errors.append("instrument must be a SolverInstrumentView")

        # Check sources (empty is allowed, just returns zero visibilities)
        if sources:
            for i, src in enumerate(sources):
                if "coords" not in src:
                    errors.append(f"Source {i} missing 'coords' key")
                if "flux" not in src:
                    errors.append(f"Source {i} missing 'flux' key")
                if "spectral_index" not in src:
                    errors.append(f"Source {i} missing 'spectral_index' key")

        # Check frequencies
        if frequencies is None or len(frequencies) == 0:
            errors.append("Frequency array is empty")
        else:
            # Convert to numpy array for validation
            freq_array = np.asarray(frequencies)
            if not np.all(np.isfinite(freq_array)):
                errors.append("Frequency array contains non-finite values")
            elif np.any(freq_array <= 0):
                errors.append("Frequency array contains non-positive values")

        return (len(errors) == 0, errors)

    def get_memory_estimate(
        self,
        n_antennas: int,
        n_baselines: int,
        n_sources: int,
        n_frequencies: int,
        n_times: int = 1,
        polarized: bool = True,
        *,
        kernel_n_sources: int | None = None,
    ) -> dict[str, Any]:
        """
        Estimate memory requirements for the simulation.

        Provides rough estimates of memory usage to help users determine
        if the simulation will fit in available memory. Override in
        subclasses for algorithm-specific estimates.

        Parameters
        ----------
        n_antennas : int
            Number of antennas.
        n_baselines : int
            Number of baselines (typically n_antennas * (n_antennas + 1) / 2).
        n_sources : int
            Number of sky sources.
        n_frequencies : int
            Number of frequency channels.
        n_times : int, optional
            Number of time steps (default 1).
        polarized : bool, optional
            Whether the logical sky carries full Stokes polarization. It never
            changes the 2x2 visibility/Jones matrix shape.
        kernel_n_sources : int, optional
            Source-axis size actually presented to backend kernels. ``None``
            uses the logical source count. A compiling backend may use a
            larger scheduling bucket without changing ``n_sources``.

        Returns
        -------
        dict
            Memory estimates with keys:
                - "output_bytes": int, memory for output visibilities
                - "working_bytes": int, estimated working memory
                - "total_bytes": int, total estimated memory
                - "output_human": str, human-readable output size
                - "total_human": str, human-readable total size
                - "warning": str or None, warning if memory is high

        Examples
        --------
        >>> from radiosim.simulator import get_simulator
        >>> sim = get_simulator("rime")
        >>> mem = sim.get_memory_estimate(
        ...     n_antennas=350, n_baselines=61425, n_sources=10000, n_frequencies=1024
        ... )
        >>> mem["total_bytes"] > mem["output_bytes"]
        True
        """
        resolved_kernel_sources = _require_kernel_n_sources(
            n_sources,
            kernel_n_sources,
        )
        # Bytes per complex number (complex128 = 16 bytes)
        bytes_per_complex = 16

        # Every shipped visibility path returns a 2x2 receptor matrix, including
        # an I-only sky. ``polarized`` can affect source-only storage in a
        # subclass, never the output or Jones matrix shape.
        matrix_factor = 4

        # Output visibilities: n_baselines × n_freq × n_times × 2 × 2
        output_bytes = (
            n_baselines * n_frequencies * n_times * matrix_factor * bytes_per_complex
        )

        # Working memory estimate (varies by algorithm)
        # Default: assume we need source arrays, beam patterns, intermediate results
        # This is a rough estimate; subclasses should override for accuracy
        working_bytes = (
            resolved_kernel_sources
            * n_frequencies
            * bytes_per_complex
            * 2  # Source flux arrays
            + n_antennas
            * n_frequencies
            * matrix_factor
            * bytes_per_complex  # Beam arrays
            + n_baselines
            * n_frequencies
            * matrix_factor
            * bytes_per_complex  # Intermediate
        )

        total_bytes = output_bytes + working_bytes

        # Human-readable formatting
        def format_bytes(b: int) -> str:
            value = float(b)
            for unit in ["B", "KB", "MB", "GB", "TB"]:
                if value < 1024:
                    return f"{value:.1f} {unit}"
                value /= 1024
            return f"{value:.1f} PB"

        # Warning thresholds
        warning = None
        if total_bytes > 16 * 1024**3:  # > 16 GB
            warning = (
                "Very high memory usage. Consider reducing sources or frequencies."
            )
        elif total_bytes > 4 * 1024**3:  # > 4 GB
            warning = "High memory usage. Ensure sufficient RAM available."

        return {
            "output_bytes": output_bytes,
            "working_bytes": working_bytes,
            "total_bytes": total_bytes,
            "output_human": format_bytes(output_bytes),
            "working_human": format_bytes(working_bytes),
            "total_human": format_bytes(total_bytes),
            "warning": warning,
            "details": {
                "n_antennas": n_antennas,
                "n_baselines": n_baselines,
                "n_sources": n_sources,
                "logical_n_sources": n_sources,
                "kernel_n_sources": resolved_kernel_sources,
                "n_frequencies": n_frequencies,
                "n_times": n_times,
                "polarized": polarized,
            },
        }

    def __repr__(self) -> str:
        """String representation of the simulator."""
        return f"<{self.__class__.__name__} name='{self.name}' complexity='{self.complexity}'>"

    def __str__(self) -> str:
        """Human-readable string representation."""
        return f"{self.name}: {self.description}"
