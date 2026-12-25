"""Abstract base class for visibility simulators.

This module defines the interface that all visibility simulators must implement,
allowing the registered algorithms (direct RIME and m-mode harmonic) to be
swapped without changing the user-facing API. An FFT/NUFFT or matrix-based
solver is a candidate for a future registration against the same interface.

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
from typing_extensions import override

from radiosim.core.immutable import readonly_array, readonly_array_mapping
from radiosim.core.jones_terms import EMPTY_JONES_TERMS
from radiosim.core.precision import PrecisionConfig
from radiosim.core.solver_partition import SERIAL_SOLVER_EXECUTION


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
    diagnostics: dict[str, Any] = field(default_factory=dict[str, Any])

    def seconds_for(self, name: str) -> float:
        """Return a component's wall time, or ``0.0`` when it did not run."""
        for index, component in enumerate(self.components):
            if component == name and index < len(self.component_seconds):
                return self.component_seconds[index]
        return 0.0


def require_kernel_n_sources(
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
        - MModeSimulator: m-mode full-sidereal harmonic forward model for
          point and Gaussian skies with scalar or full-efield beams in any of
          the three receptor frames, and no optional Jones terms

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
            Simulator name ('rime' or 'mmode').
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
        Whether this simulator has been measured end to end on a GPU.

        Meaning (owner decision, 2026-12-23): ``True`` only for what was
        measured end to end on a GPU, that is a complete ``Simulator`` run
        through the JAX backend on a named GPU, compared with NumPy and
        recorded. It says nothing about GPU types, problems or devices that
        were not measured, and it never changes because a GPU-capable JAX can
        be imported or a device is present (``execution.jax.device`` and
        ``device_index`` choose a device; they do not establish this flag).

        This is a claim about evidence, not about whether an accelerator
        library can be imported, and not about speed. ``RIMESimulator`` returns
        ``True`` for one measured NVIDIA GPU; ``MModeSimulator`` returns
        ``False``. The standard gates use CPU-only JAX.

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
        solver_execution: "ResolvedSolverExecutionConfig" = SERIAL_SOLVER_EXECUTION,
    ) -> Any:
        """
        Calculate visibilities for all baselines.

        This is the core computation method that each simulator must implement.
        The specific algorithm depends on the implementation.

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
            Use get_backend("numpy"), get_backend("jax", device="cpu"), etc.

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

        solver_execution : ResolvedSolverExecutionConfig, optional
            Resolved solver worker policy; the hybrid summation always passes
            it.  The default is the exact serial path.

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
        target_kernel_pairs: int | None = None,
        precision: PrecisionConfig | None = None,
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
        target_kernel_pairs : int, optional
            Baseline-cell-source triples one backend kernel call aims at. This
            generic estimate does not use it; an algorithm that splits its
            kernel calls by it (``rime``) does.
        precision : PrecisionConfig, optional
            The run's precision: the output is sized at its ``output`` dtype
            and the working arrays at its ``accumulation`` dtype. ``None``
            means :meth:`PrecisionConfig.double`.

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
        resolved_kernel_sources = require_kernel_n_sources(
            n_sources,
            kernel_n_sources,
        )
        resolved = precision if precision is not None else PrecisionConfig.double()
        output_complex = int(np.dtype(resolved.get_complex_dtype("output")).itemsize)
        bytes_per_complex = int(
            np.dtype(resolved.get_complex_dtype("accumulation")).itemsize
        )

        # Every shipped visibility path returns a 2x2 receptor matrix, including
        # an I-only sky. ``polarized`` can affect source-only storage in a
        # subclass, never the output or Jones matrix shape.
        matrix_factor = 4

        # Output visibilities: n_baselines × n_freq × n_times × 2 × 2
        output_bytes = (
            n_baselines * n_frequencies * n_times * matrix_factor * output_complex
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

    @override
    def __repr__(self) -> str:
        """String representation of the simulator."""
        return f"<{self.__class__.__name__} name='{self.name}' complexity='{self.complexity}'>"

    @override
    def __str__(self) -> str:
        """Human-readable string representation."""
        return f"{self.name}: {self.description}"
