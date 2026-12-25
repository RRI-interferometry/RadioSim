"""Direct RIME visibility simulator (reference implementation).

This module implements the RIMESimulator, which computes visibilities using
direct summation over sources following the Radio Interferometer Measurement
Equation (RIME). It is the package's reference solver.

The RIME computes:
    V_pq = Σ_sources J_p @ C_source @ J_q^H

Where:
    - V_pq: 2×2 visibility matrix for baseline (p, q)
    - J_p: Jones matrix chain for antenna p
    - C_source: 2×2 coherency matrix from Stokes parameters
    - ^H: Hermitian conjugate
"""

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from radiosim.backends.base import ArrayBackend
    from radiosim.core.beam import BeamSystem
    from radiosim.core.instrument_adapters import SolverInstrumentView
    from radiosim.core.jones_terms import ResolvedJonesTerms
    from radiosim.core.receptor import ResolvedReceptorSet
    from radiosim.core.runtime_config import ResolvedSolverExecutionConfig
    from radiosim.core.sky.containers.model import SourceArrays
    from radiosim.core.time_grid import ObservationTimeGrid

import numpy as np
from typing_extensions import override

from radiosim.core.contraction import (  # pyright: ignore[reportPrivateUsage]
    _TARGET_KERNEL_PAIRS,
    channel_blocks,
    time_block_limit,
)
from radiosim.core.jones_terms import EMPTY_JONES_TERMS
from radiosim.core.precision import PrecisionConfig
from radiosim.core.solver_partition import SERIAL_SOLVER_EXECUTION
from radiosim.simulator.base import (
    SkySolveOutcome,
    SkySolveRequest,
    VisibilitySimulator,
    require_kernel_n_sources,
)


class RIMESimulator(VisibilitySimulator):
    """
    Direct Radio Interferometer Measurement Equation (RIME) simulator.

    This simulator computes visibilities using direct summation over sources
    and baselines, implementing the full polarized RIME [1]_ with Jones
    matrices in the Hamaker-Bregman-Sault formalism [2]_.  It serves as the
    reference implementation for accuracy validation.

    Algorithm
    ---------
    For each baseline (p, q) and frequency ν:

        V_pq(ν) = Σ_s J_p(s, ν) @ C_s(ν) @ J_q(s, ν)^H

    Where the canonical Jones chain is
    J = H @ G @ B @ Rc @ Kd @ X @ D @ C @ E @ P @ T @ Z,
    with the leftmost term nearest the
    correlator and K applied separately as a scalar phase:

    - H: Reporting-basis transform (always present)
    - G: Electronic gains (time-variable)
    - B: Bandpass (frequency-dependent)
    - Rc: Cable reflection ripple
    - Kd: Instrumental delay
    - X: Cross-hand phase and delay
    - D: Polarization leakage
    - C: Receptor configuration and static feed rotation (always present)
    - E: Primary beam response (direction-dependent, always present)
    - P: Parallactic angle / field rotation (direction-dependent)
    - T: Tropospheric effects
    - Z: Ionospheric effects (Faraday rotation, TEC)
    - K: Geometric phase delay (fringe rotation), applied separately

    Complexity
    ----------
    - Time: O(N_sources × N_baselines × N_frequencies)
    - Memory: O(N_baselines × N_frequencies) for output
              + O(N_sources × N_frequencies) for working arrays

    Performance Characteristics
    ---------------------------
    - Accurate for all problem sizes and source distributions
    - Optimal for small to medium source counts (< 10,000)
    - Handles arbitrary source positions (no gridding required)
    - Full polarization support (2×2 Jones matrices)
    - Explicit NumPy, JAX, or Dask backend selection for supported kernels

    Use Cases
    ---------
    - Reference calculations requiring high accuracy
    - Small to medium simulations (< 10,000 sources)
    - Arbitrary source positions (point sources, catalog sources)
    - Full polarization studies
    - Validation of faster approximate methods

    Limitations
    -----------
    - Cost grows linearly with the number of sources or HEALPix pixels
    - Memory scales with N_sources × N_frequencies
    - No FFT/NUFFT or matrix-based solver is registered; one is a candidate
      for a future registration

    Examples
    --------
    >>> from radiosim.simulator import get_simulator
    >>> from radiosim.backends import get_backend
    >>>
    >>> # Create RIME simulator
    >>> sim = get_simulator("rime")
    >>> print(sim.name, sim.complexity)
    rime O(N_src × N_bl × N_freq)

    The solver inputs come from :meth:`radiosim.api.Simulator.setup`, so the
    call itself is illustrative rather than executed:

    .. code-block:: python

        # Calculate visibilities with an explicit optional backend
        backend = get_backend(
            "jax", device="cpu"
        )  # or "numpy"; "dask" needs chunks=...
        visibilities = sim.calculate_visibilities(
            instrument=instrument_view,
            beam_system=beam_system,
            source_arrays=source_arrays,
            frequencies=freqs,
            backend=backend,
            location=location,
            time_grid=time_grid,
        )

        # Backend-native receptor matrix cube: time, baseline, frequency, 2, 2
        assert visibilities.shape == (1, 15, 2, 2, 2)

    See Also
    --------
    radiosim.core.visibility.calculate_visibility : Core implementation
    radiosim.core.jones : Jones matrix framework
    radiosim.backends : Backend abstraction for CPU/GPU

    References
    ----------
    .. [1] Smirnov, O. M. (2011). "Revisiting the radio interferometer
           measurement equation." A&A, 527, A106.
    .. [2] Hamaker, J. P., Bregman, J. D., & Sault, R. J. (1996).
           "Understanding radio polarimetry." A&AS, 117, 137.
    """

    @property
    @override
    def name(self) -> str:
        """Simulator identifier."""
        return "rime"

    @property
    @override
    def description(self) -> str:
        """Human-readable description."""
        return "Direct RIME summation (accurate reference implementation)"

    @property
    @override
    def complexity(self) -> str:
        """Algorithm complexity."""
        return "O(N_src × N_bl × N_freq)"

    #: Full polarization support.  Declared as a class attribute rather than a
    #: property so the flag can be read from the class itself, as in
    #: ``RIMESimulator.supports_polarization is True`` beside
    #: ``MModeSimulator.supports_polarization``; a property object would answer
    #: neither.
    supports_polarization = True

    @property
    @override
    def supports_gpu(self) -> bool:
        """Whether an end-to-end accelerator run has been measured: yes, on one GPU.

        ``supports_gpu`` is ``True`` only for what was measured end to end on
        a GPU (see :attr:`VisibilitySimulator.supports_gpu`); for this solver
        that is the one run below, and the value says nothing about other GPU
        types or problems.

        Point-source and HEALPix skies, unpolarized and polarized, with and
        without optional Jones terms, were solved through JAX on one NVIDIA
        RTX 3090 and compared with NumPy. ``docs/user_guide/backends.rst``
        ("First GPU run") lists the problems and times. It covers no other
        accelerator, no TPU and no run on several devices.

        It is not a promise of speed: the GPU was slower than NumPy on small
        problems. Every time step is still prepared, and every channel's Jones
        chain evaluated, from host-side Python, and coordinate transforms and
        beam interpolation run on the host.
        """
        return True

    @override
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
        phase_center: Any = None,
        gaussian_source_model: str | None = None,
    ) -> Any:
        """
        Calculate visibilities using direct RIME summation.

        Delegates to the core visibility calculation function, which has full
        polarization support and routes its array work through the backend.

        Parameters
        ----------
        instrument : SolverInstrumentView
            Owned canonical antenna values and selected baseline geometry.

        beam_system : BeamSystem
            Exact canonical per-antenna beam evaluator.

        source_arrays : dict
            Dict of source arrays from ``SkyModel.as_point_source_arrays()``.

        frequencies : ndarray
            Frequency array in Hz.

        backend : ArrayBackend
            Computation backend (numpy, jax, or dask).

        location : EarthLocation
            Observer coordinates.

        time_grid : ObservationTimeGrid
            Exact canonical UTC sample-center grid.

        receptors : ResolvedReceptorSet
            Canonical resolved receptor inventory supplying the C and H terms.

        jones_terms : ResolvedJonesTerms
            The run's resolved optional Jones-term inventory.
            Defaults to the current empty inventory; always-present beam,
            receptor, reporting-basis, and geometric factors still apply.

        solver_execution : ResolvedSolverExecutionConfig, optional
            Resolved solver worker policy.  ``workers=1`` is the exact serial
            path; larger counts spread contiguous time blocks over a thread pool and
            reassemble them in time order, bit-identically.

        phase_center : TrackedPhaseCenter or None
            The tracked phase centre, or ``None`` (the default) for the fixed
            zenith drift.

        gaussian_source_model : {"flat_envelope", "sphere_exact"} or None
            How a Gaussian source is evaluated; required when the catalogue
            has one.

        Returns
        -------
        backend array
            Receptor cube with shape ``(T, B, F, 2, 2)``.

        Raises
        ------
        ImportError
            If core.visibility module cannot be imported.

        Notes
        -----
        This method is a thin wrapper around
        `radiosim.core.visibility.calculate_visibility()`. All the heavy
        computation is done in the core module, which has been extensively
        tested and validated against other simulators.
        """
        # Import here to avoid circular imports.
        from radiosim.core.visibility import calculate_visibility

        # Delegate to core implementation
        return calculate_visibility(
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
        )

    @override
    def solve(self, request: "SkySolveRequest") -> "SkySolveOutcome":
        """Solve one whole-``SkyModel`` run through the maintained direct path.

        This is deliberately a **thin wrapper**.
        The arithmetic, component order, source reduction, result bytes and
        fingerprints of the direct path remain unchanged when the registry
        is a full-sky strategy boundary, so the wrapper forwards the
        request's already resolved objects to ``core.hybrid.solve_sky`` and adds
        no numerical step of its own.  ``solve_sky`` still dispatches the point
        component through ``self`` and the HEALPix component through
        ``calculate_visibility_healpix``, in the same fixed
        ``("point", "healpix")`` order, and still sums hybrid components with
        ``ArrayBackend.add`` in the backend array domain before any host
        transfer.

        The one step it does own is Earth orientation: the whole solve runs
        under :func:`radiosim.core.iers.pinned_earth_orientation`, an
        observation outside that table raises
        :class:`radiosim.core.iers.IersCoverageError` before any component is
        solved, and the table's SHA-256 and package version are returned for
        the result's solver record.

        It also runs every ``array_reference`` tolerance check of the run, with
        the ``T`` and ``Z`` elevation floors ahead of them as in the solve, over
        all time samples before the first component
        (:func:`radiosim.core.shared_geometry_preflight.refuse_shared_geometry_before_solve`),
        so a sample late in the run cannot refuse it after the work before
        that sample.  The same checks still run inside the solve.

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
        from radiosim.core.hybrid import solve_sky
        from radiosim.core.iers import (
            pinned_earth_orientation,
            require_iers_coverage,
        )
        from radiosim.core.shared_geometry_preflight import (
            refuse_shared_geometry_before_solve,
        )

        # Every component runs under the one pinned, offline IERS table, and
        # an observation outside that table fails here -- before the first
        # component, so a hybrid run never solves its point half first.
        with pinned_earth_orientation() as earth_orientation:
            require_iers_coverage(request.time_grid)
            refuse_shared_geometry_before_solve(
                sky_representation=request.sky_representation,
                sky_model=request.sky_model,
                source_arrays=request.source_arrays,
                instrument=request.instrument,
                beam_system=request.beam_system,
                location=request.location,
                time_grid=request.time_grid,
                frequencies=request.frequencies,
                receptors=request.receptors,
                jones_terms=request.jones,
                gaussian_source_model=request.gaussian_source_model,
            )
            outcome = solve_sky(
                sky_representation=request.sky_representation,
                sky_model=request.sky_model,
                source_arrays=request.source_arrays,
                point_solver=self,
                backend=request.backend,
                instrument=request.instrument,
                beam_system=request.beam_system,
                location=request.location,
                time_grid=request.time_grid,
                frequencies=request.frequencies,
                receptors=request.receptors,
                jones_terms=request.jones,
                solver_execution=request.worker_policy,
                phase_center=request.phase_center,
                healpix_pixel_measure=request.healpix_pixel_measure,
                gaussian_source_model=request.gaussian_source_model,
            )
        return SkySolveOutcome(
            receptor_visibilities=outcome.receptor_visibilities,
            components=outcome.component_names,
            component_element_counts=outcome.component_element_counts,
            execution_path=outcome.execution_path,
            component_seconds=tuple(
                component.seconds for component in outcome.components
            ),
            iers_table_sha256=earth_orientation.table_sha256,
            iers_package_version=earth_orientation.package_version,
        )

    @override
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
        Estimate memory requirements for RIME simulation.

        The estimate distinguishes the operands kept for one block of time
        steps and channels from the source-dependent working set of one
        contraction leaf, gathered Jones matrices and phase included. Output and assembly storage, and the
        optional morphology or smearing envelope, still grow with the logical
        baseline count.

        Parameters
        ----------
        n_antennas : int
            Number of antennas.
        n_baselines : int
            Number of baselines.
        n_sources : int
            Number of sky sources.
        n_frequencies : int
            Number of frequency channels.
        n_times : int, optional
            Number of time steps (default 1).
        polarized : bool, optional
            Whether the logical sky carries full Stokes polarization. The RIME
            output, Jones inputs, and contraction intermediates remain 2x2
            matrices for an I-only sky.
        kernel_n_sources : int, optional
            Source-axis size actually presented to the contraction. ``None``
            uses ``n_sources``. A compiling backend can pass the bucket its
            production rule schedules (the next power of two, or the next
            quarter octave for JAX on a CPU), which remains strictly less than
            twice the positive logical count.
        target_kernel_pairs : int, optional
            Baseline-cell-source triples one contraction call aims at, which
            sets the leaf working set. ``None`` uses 131072, the largest any
            backend schedules, so the leaf terms stay an upper bound; JAX on a
            CPU schedules 65536 (``production_target_kernel_pairs``).
        precision : PrecisionConfig, optional
            The run's precision. Each array is sized at the dtype its role
            uses: the output at ``output``; Jones, beam, coherency and
            contraction arrays at ``accumulation``; source signal and metadata
            arrays at ``default``; per-channel Stokes at the sky-model flux
            dtype; and the phase path (positions, direction cosines, the
            phasor) at ``float64``/``complex128`` under every configuration.
            ``None`` sizes every array as :meth:`PrecisionConfig.double`.

        Returns
        -------
        dict
            Memory estimates with human-readable sizes.
        """
        resolved_kernel_sources = require_kernel_n_sources(
            n_sources,
            kernel_n_sources,
        )
        if target_kernel_pairs is None:
            target_kernel_pairs = _TARGET_KERNEL_PAIRS
        elif type(target_kernel_pairs) is not int or target_kernel_pairs <= 0:
            raise ValueError("target_kernel_pairs must be a positive integer")
        resolved = precision if precision is not None else PrecisionConfig.double()

        def _complex_size(component: str) -> int:
            return int(np.dtype(resolved.get_complex_dtype(component)).itemsize)

        def _real_size(component: str, sub_component: str | None = None) -> int:
            return int(
                np.dtype(resolved.get_real_dtype(component, sub_component)).itemsize
            )

        output_complex = _complex_size("output")
        accumulation_complex = _complex_size("accumulation")
        phase_complex = _complex_size("phase")
        accumulation_real = _real_size("accumulation")
        default_real = _real_size("default")
        phase_real = _real_size("phase")
        flux_real = _real_size("sky_model", "flux")
        matrix_factor = 4  # every RIME visibility/Jones value is 2x2

        # Output: baselines × freq × time × 2 × 2, even for an I-only sky.
        output_bytes = (
            n_baselines * n_frequencies * n_times * matrix_factor * output_complex
        )

        # The logical catalog remains alive while one horizon-selected batch is
        # padded. Count the largest fixed-width forms used by either point or
        # HEALPix input: four per-channel Stokes arrays, l/m/n, scalar Stokes,
        # and RA/Dec plus spectral/morphology metadata.
        source_arrays = 4 * n_sources * n_frequencies * flux_real
        direction_cosines = 3 * n_sources * phase_real
        stokes_params = 4 * n_sources * flux_real
        logical_source_metadata = 8 * n_sources * default_real

        # The solver keeps the operands of one block, then forms the
        # baseline-bearing ones a leaf chunk at a time. A block is the channels
        # of one time step, or every channel of several steps that fit one leaf
        # together; both splits come from the solver's own rules. An optional
        # envelope makes the block smaller, so the two cases are sized apart and
        # the larger terms kept.
        def _block(*, has_envelope: bool) -> tuple[int, int]:
            channels = channel_blocks(
                n_frequencies,
                n_antennas=n_antennas,
                n_baselines=n_baselines,
                n_sources=resolved_kernel_sources,
                has_envelope=has_envelope,
            )
            steps = time_block_limit(
                n_frequencies,
                n_times=n_times,
                n_antennas=n_antennas,
                n_baselines=n_baselines,
                n_sources=resolved_kernel_sources,
                has_envelope=has_envelope,
            )
            return len(channels[0]) if channels else 0, steps

        channel_block, time_block = _block(has_envelope=False)
        envelope_channel_block, envelope_time_block = _block(has_envelope=True)
        cell_block = channel_block * time_block
        envelope_cell_block = envelope_channel_block * envelope_time_block

        # P-b first creates five padded horizontal/direction arrays, then
        # DirectionBatch owns eight float64 copies. The point path can also
        # retain four Stokes signals, three spectral scalars, three Gaussian
        # morphology arrays, and four per-channel Stokes arrays. Counting all
        # fixed-width optional arrays simultaneously is deliberately
        # conservative and covers the smaller HEALPix payload as well. Every
        # time step of a block keeps its own.
        padded_host_directions = 5 * time_block * resolved_kernel_sources * phase_real
        direction_batch_host_arrays = (
            8 * time_block * resolved_kernel_sources * phase_real
        )
        fixed_signal_metadata_arrays = 10 + 4 * n_frequencies
        padded_host_signal_metadata = (
            fixed_signal_metadata_arrays
            * time_block
            * resolved_kernel_sources
            * default_real
        )

        # Backend copies coexist with the host batch. l/m/n plus the fixed
        # signal/metadata payload are included; DirectionBatch itself stays
        # host-owned and is counted immediately above.
        backend_source_only_arrays = (
            time_block
            * resolved_kernel_sources
            * (3 * phase_real + fixed_signal_metadata_arrays * default_real)
        )

        # Point-polarized and both HEALPix paths can materialize an explicit
        # per-source 2x2 coherency. This worst case also safely covers the point
        # I-only specialization's smaller Stokes-I vector. Here and below the
        # factor 2 is the per-cell arrays coexisting with their stack.
        source_only_coherency_or_stokes = (
            2
            * cell_block
            * resolved_kernel_sources
            * matrix_factor
            * accumulation_complex
        )
        # Per-antenna Jones evaluations at the actual kernel source count, for
        # every cell of the block.
        beam_arrays = (
            2
            * cell_block
            * n_antennas
            * resolved_kernel_sources
            * matrix_factor
            * accumulation_complex
        )
        # The optional real envelope (Gaussian morphology, ``Q``) is the one
        # input still formed for all baselines at once.
        caller_array_envelope = (
            2
            * envelope_cell_block
            * n_baselines
            * resolved_kernel_sources
            * accumulation_real
        )

        pairs_per_baseline = cell_block * resolved_kernel_sources
        if n_baselines == 0 or pairs_per_baseline == 0:
            max_kernel_baselines = 0
        else:
            max_kernel_baselines = max(
                1,
                min(n_baselines, target_kernel_pairs // pairs_per_baseline),
            )
        max_kernel_pair_count = max_kernel_baselines * pairs_per_baseline

        # The gathered antenna Jones matrices and the phase of one leaf chunk.
        caller_jones_inputs = (
            2 * max_kernel_pair_count * matrix_factor * accumulation_complex
        )
        caller_phase_input = max_kernel_pair_count * phase_complex

        # Two matrix-product-sized intermediates, one weighted product, and one
        # scalar weight are the bounded source-dependent leaf component. This
        # is 208 bytes/pair for either polarization mode at complex128.
        contraction_leaf_working = (
            max_kernel_pair_count * accumulation_complex * (3 * matrix_factor + 1)
        )
        # At concatenation, retained chunk outputs and the assembled output can
        # coexist. This remains O(B) and is deliberately outside the leaf bound.
        contraction_output_assembly = (
            2 * cell_block * n_baselines * matrix_factor * accumulation_complex
        )

        breakdown_bytes = {
            "source_arrays": source_arrays,
            "direction_cosines": direction_cosines,
            "stokes_parameters": stokes_params,
            "logical_source_metadata": logical_source_metadata,
            "padded_host_directions": padded_host_directions,
            "direction_batch_host_arrays": direction_batch_host_arrays,
            "padded_host_signal_metadata": padded_host_signal_metadata,
            "backend_source_only_arrays": backend_source_only_arrays,
            "source_only_coherency_or_stokes": source_only_coherency_or_stokes,
            "beam_patterns": beam_arrays,
            "caller_jones_inputs": caller_jones_inputs,
            "caller_phase_input": caller_phase_input,
            "caller_array_envelope": caller_array_envelope,
            "contraction_leaf_working": contraction_leaf_working,
            "contraction_output_assembly": contraction_output_assembly,
        }
        working_bytes = sum(breakdown_bytes.values())
        total_bytes = output_bytes + working_bytes

        def format_bytes(b: int) -> str:
            value = float(b)
            for unit in ["B", "KB", "MB", "GB", "TB"]:
                if value < 1024:
                    return f"{value:.1f} {unit}"
                value /= 1024
            return f"{value:.1f} PB"

        warning = None
        if total_bytes > 16 * 1024**3:
            warning = (
                "Very high memory usage. Consider: "
                "(1) reducing source count, "
                "(2) using fewer frequency channels."
            )
        elif total_bytes > 4 * 1024**3:
            warning = "High memory usage. Ensure sufficient RAM is available."

        return {
            "output_bytes": output_bytes,
            "working_bytes": working_bytes,
            "total_bytes": total_bytes,
            "output_human": format_bytes(output_bytes),
            "working_human": format_bytes(working_bytes),
            "total_human": format_bytes(total_bytes),
            "warning": warning,
            "algorithm": "rime",
            "details": {
                "n_antennas": n_antennas,
                "n_baselines": n_baselines,
                "n_sources": n_sources,
                "logical_n_sources": n_sources,
                "kernel_n_sources": resolved_kernel_sources,
                "n_frequencies": n_frequencies,
                "n_times": n_times,
                "polarized": polarized,
                "matrix_factor": matrix_factor,
                "target_kernel_pairs": target_kernel_pairs,
                "channel_block": channel_block,
                "time_block": time_block,
                "max_kernel_baselines": max_kernel_baselines,
                "max_kernel_pair_count": max_kernel_pair_count,
                "caller_array_envelope_assumption": (
                    "conservative optional real baseline-channel-source array"
                ),
                "estimate_limitations": (
                    "All fixed-width point and HEALPix padded arrays are counted "
                    "concurrently. Additional variable-width spectral "
                    "coefficients are excluded because their coefficient width "
                    "is not an input to this API. Native allocator overhead and "
                    "parallel worker multiplication are also excluded."
                ),
            },
            "breakdown_bytes": breakdown_bytes,
            "breakdown": {
                name: format_bytes(value) for name, value in breakdown_bytes.items()
            },
        }
