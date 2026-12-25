"""High-level resolved-configuration Simulator API for RadioSim.

Examples
--------
Every entry point needs a configuration document or an already resolved
configuration model, so these are illustrative rather than executed:

.. code-block:: python

    from radiosim.api import Simulator

    sim = Simulator.from_yaml("config.yaml")
    result = sim.run()
    assert result is sim.result

    sim = Simulator.from_mapping(config_data, base_dir=project_dir)
    result = sim.run()

    sim = Simulator.from_config(config_model, base_dir=project_dir)

``examples/scripts/simple_simulation.py`` is the executed counterpart: it
builds a simulator with :meth:`Simulator.from_parameters` and runs offline.
"""

from __future__ import annotations

import functools
import logging
import math
import threading
import time
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol, TypeGuard, cast

import astropy.units as u
import numpy as np
from astropy.constants import c as speed_of_light
from typing_extensions import override

from radiosim.__about__ import __version__
from radiosim.core.iers import (
    EarthOrientationReads,
    recording_earth_orientation_reads,
)
from radiosim.io.result_format import ResultFormat
from radiosim.io.standard_visibility import (
    ExportFeedLabelOrder,
    ExportPolConvention,
    UvfitsAntennaNumbers,
    UvfitsPrecision,
)
from radiosim.utils.logging import (
    console,
    print_header,
    print_info,
    print_success,
    print_table,
    print_warning,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from bokeh.models import UIElement
    from numpy.typing import NDArray

    from radiosim.core.beam import BeamSystem, LoadedBeamState, ResolvedBeamState
    from radiosim.core.healpix_nside import NsideInput
    from radiosim.core.instrument import (
        ResolvedAntenna,
        ResolvedBaseline,
        ResolvedInstrument,
    )
    from radiosim.core.jones_terms import ResolvedJonesTerms
    from radiosim.core.observability import ObservabilityPlan
    from radiosim.core.phase_center import AnyPhaseCenter, TrackedPhaseCenter
    from radiosim.core.precision import PrecisionConfig
    from radiosim.core.receptor import ResolvedReceptorSet
    from radiosim.core.result import SimulationResult
    from radiosim.core.runtime_config import (
        ConfigurationProvenance,
        ResolvedConfiguration,
        ResolvedSimulationConfig,
    )
    from radiosim.core.sky.containers.model import SkyModel
    from radiosim.core.sky.containers.point import SourceArrays
    from radiosim.core.sky.operations.parallel import LoaderExecutionRecord
    from radiosim.io.beam_config import BeamsConfig
    from radiosim.io.config import (
        ExecutionConfig,
        RadioSimConfig,
        SkyModelConfig,
        VisibilityConfig,
    )
    from radiosim.io.config_resolution import SimulationOverrides
    from radiosim.io.instrument_config import (
        AntennaReference,
        BaselineSelectionConfig,
        InstrumentConfig,
    )
    from radiosim.simulator.base import SkySolveRequest
    from radiosim.utils.healpix import BeamSamplingRequirement


logger = logging.getLogger(__name__)

#: Declared canonical plot files, kept here so importing the API never imports
#: Bokeh, Plotly, or any renderer module.
_PLOT_FILENAMES: dict[str, str] = {
    "antenna": "antenna_layout.html",
    "visibility": "visibility-phase-lsts.html",
    "heatmap": "heatmaps-freq-time.html",
    "frequency": "modulus-phase-freq.html",
}

_PLOT_FAMILIES: dict[str, tuple[str, ...]] = {
    "all": ("antenna", "visibility", "heatmap", "frequency"),
    "antenna": ("antenna",),
    "visibility": ("visibility",),
    "heatmap": ("heatmap",),
    "frequency": ("frequency",),
}


@dataclass(frozen=True, slots=True)
class PreflightFailure:
    """One setup check that rejected the document, and the error it raised."""

    #: The setup step that raised: ``instrument``, ``receptors``, ``jones``,
    #: ``beams`` or ``mmode``.
    stage: str
    error: Exception


@dataclass(frozen=True, slots=True)
class PreflightReport:
    """What :meth:`Simulator.preflight` checked, rejected, and left unchecked.

    ``checked`` names the steps that ran and passed; ``failures`` holds every
    step that raised; ``withheld`` names data-free checks that could not run
    because a step they need failed; ``deferred`` names those that wait for an
    instrument source only setup reads; ``unchecked`` names what a run still
    builds or reads (sky contents, beam evaluators and files, datasets, the
    backend, the network) and so could still reject.  An empty ``failures``
    means the checks in ``checked`` passed, never "this run will succeed".
    """

    checked: tuple[str, ...]
    failures: tuple[PreflightFailure, ...]
    #: Data-free checks that did not run because a step they need failed;
    #: each entry names the step it waited on.
    withheld: tuple[str, ...]
    #: Data-free checks that did not run because the instrument source was
    #: left to setup; nothing failed.
    deferred: tuple[str, ...]
    unchecked: tuple[str, ...]
    #: The resolved instrument, or ``None`` when it was left to setup or failed.
    instrument: ResolvedInstrument | None

    @property
    def ok(self) -> bool:
        """Return whether no check rejected the document."""
        return not self.failures


class _ModelDump(Protocol):
    """A pydantic model, as far as :meth:`Simulator._input_section` uses one."""

    def model_dump(self, *, mode: str) -> object: ...


def _has_model_dump(value: object) -> TypeGuard[_ModelDump]:
    return hasattr(value, "model_dump")


def _runtime_loader_value(value: Any) -> Any:
    """Copy immutable resolved loader values into ordinary call arguments."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        mapping = cast(Mapping[object, object], value)
        return {str(key): _runtime_loader_value(item) for key, item in mapping.items()}
    if isinstance(value, tuple):
        items = cast(tuple[object, ...], value)
        return tuple(_runtime_loader_value(item) for item in items)
    return value


def _format_memory_bytes(value: int) -> str:
    """Format one nonnegative byte count using binary unit boundaries."""
    amount = float(value)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if amount < 1024:
            return f"{amount:.1f} {unit}"
        amount /= 1024
    return f"{amount:.1f} PB"


def _records_earth_orientation_reads(method: Callable[..., Any]) -> Callable[..., Any]:
    """Note every Earth-orientation read ``method`` makes in the simulator's log.

    The result's ``earth_orientation`` record is built from these observed
    reads, so it covers whatever path read the table during :meth:`preflight`,
    :meth:`setup`, :meth:`build_solve_request` (which maps and caches the
    m-mode exposure grid) and :meth:`run`: the solvers, ``Q``'s apparent sky
    motion, the m-mode frame certificate, and any reader added later.  Only
    this simulator's reads are noted: those of the calling thread and of the
    worker threads and pools ``method`` starts (``execution.solver.workers``),
    never those of other code running in the process at the same time.
    """

    @functools.wraps(method)
    def recorded(self: Simulator, *args: Any, **kwargs: Any) -> Any:
        with recording_earth_orientation_reads(self._earth_orientation_reads):
            return method(self, *args, **kwargs)

    return recorded


class Simulator:
    """
    High-level API for radio interferometry visibility simulation.

    This class provides a source-resolved interface for configuring and running
    direct-sum visibility simulations using the RIME (Radio Interferometer
    Measurement Equation).

    The Simulator handles all the complexity of:
    - loading antenna positions from supported layout formats;
    - generating and selecting canonical baselines;
    - loading strict sky-model requests;
    - computing the supported analytic beam;
    - selecting a resolved backend and precision policy; and
    - returning results for explicit saving or plotting.

    Analytic, FITS, and mixed per-antenna beams share one canonical BeamSystem.
    Backend selection does not promise end-to-end GPU execution.

    Parameters
    ----------
    resolved : ResolvedSimulationConfig
        Already validated, deeply immutable scientific/runtime configuration.

    Examples
    --------
    Illustrative rather than executed; each form needs a configuration
    document or mapping supplied by the caller:

    .. code-block:: python

        # Basic usage with a YAML document
        sim = Simulator.from_yaml("config.yaml")
        result = sim.run()
        assert result is sim.result

        # Programmatic mapping usage
        sim = Simulator.from_mapping(config_data, base_dir=project_dir)
        result = sim.run()

    See Also
    --------
    radiosim.simulator : Simulator algorithms
    radiosim.backends : Computation backends
    """

    #: Result formats :meth:`check_result_format` has passed for this
    #: simulator, so :meth:`save` does not repeat their warnings.  A class
    #: default, so that a simulator whose result was set without ``__init__``
    #: (``object.__new__``, or a restored result) can still :meth:`save`.
    _checked_result_formats: frozenset[ResultFormat] = frozenset()

    def __init__(self, resolved: ResolvedSimulationConfig, /) -> None:
        """Construct from an already validated immutable runtime config."""
        from radiosim.core.runtime_config import ResolvedSimulationConfig

        if type(resolved) is not ResolvedSimulationConfig:
            raise TypeError("Simulator accepts only ResolvedSimulationConfig")

        self.version = __version__
        self._resolved = resolved
        self._provenance: ConfigurationProvenance | None = None
        self._result: SimulationResult | None = None
        #: Source index -> seed drawn at setup for an unseeded stochastic source
        #: under ``sky_model.unseeded_random_sources: draw_and_record``.
        self._drawn_sky_seeds: dict[int, int] = {}
        self._backend_name = resolved.execution.backend_strategy
        self._precision = resolved.execution.precision
        self._simulator_name = resolved.execution.simulator
        self._backend = None
        self._simulator = None
        self._solver_instrument_view = None
        #: The exact-turn ERA grid of a full-sidereal m-mode run,
        #: built once and passed by identity to the selected strategy.
        self._era_grid: Any = None

        # Canonical state is assigned atomically before later setup work.
        self._instrument_state = None
        self._receptor_set: ResolvedReceptorSet | None = None
        self._jones_terms: ResolvedJonesTerms | None = None
        #: Every row of the pinned Earth-orientation table this simulator's
        #: preflight, setup and runs have read; the result's
        #: ``earth_orientation`` record is built from it.
        self._earth_orientation_reads = EarthOrientationReads()
        #: The receiver of the ``noise:`` section, resolved against the
        #: instrument and channels before any side effect; ``None`` without
        #: noise.
        self._noise_receiver: Any = None
        self._beam_assignments: ResolvedBeamState | None = None
        self._beam_system: BeamSystem | None = None
        self._beam_system_lock = threading.RLock()
        self._source_arrays: SourceArrays | None = None
        self._sky_model = None  # SkyModel for healpix_map representation
        self._location: Any | None = None
        self._obstime = None
        self._frequencies_hz: np.ndarray | None = None
        self._wavelengths = None
        self._is_setup = False
        self._network_status = None
        self._device_resources = None
        self._offline = resolved.execution.offline
        self._loader_execution: LoaderExecutionRecord | None = None

    @classmethod
    def from_resolved(cls, bundle: ResolvedConfiguration) -> Simulator:
        """Construct from a resolved configuration bundle, keeping its provenance.

        Every classmethod entry point and ``radiosim --config`` build their
        simulator here, so a result carries the bundle's workflow-free
        configuration provenance however the document was resolved.
        """
        from radiosim.core.runtime_config import ResolvedConfiguration

        if type(bundle) is not ResolvedConfiguration:
            raise TypeError("from_resolved accepts only ResolvedConfiguration")
        simulator = cls(bundle.runtime)
        simulator._provenance = bundle.provenance.runtime_only()
        return simulator

    @staticmethod
    def _input_section(value: object) -> object:
        if _has_model_dump(value):
            return value.model_dump(mode="python")
        if isinstance(value, Mapping):
            return dict(cast(Mapping[object, object], value))
        return value

    @classmethod
    def from_yaml(
        cls,
        path: str | Path,
        *,
        overrides: SimulationOverrides | None = None,
    ) -> Simulator:
        """Load and resolve YAML using the document parent as its path base."""
        from radiosim.io.config import load_config

        return cls.from_resolved(load_config(path, overrides=overrides))

    @classmethod
    def from_config(
        cls,
        config: RadioSimConfig,
        *,
        base_dir: str | Path | None = None,
        overrides: SimulationOverrides | None = None,
    ) -> Simulator:
        """Resolve a typed input model with explicit model-source semantics."""
        from radiosim.io.config import RadioSimConfig
        from radiosim.io.config_resolution import ConfigurationSource, resolve_config

        if type(config) is not RadioSimConfig:
            raise TypeError("from_config accepts only RadioSimConfig")
        invocation_dir = Path.cwd().resolve(strict=False)
        bundle = resolve_config(
            config,
            source=ConfigurationSource.for_model(
                base_dir=base_dir,
                invocation_dir=invocation_dir,
            ),
            overrides=overrides,
        )
        return cls.from_resolved(bundle)

    @classmethod
    def from_mapping(
        cls,
        data: Mapping[str, object],
        *,
        base_dir: str | Path | None = None,
        overrides: SimulationOverrides | None = None,
    ) -> Simulator:
        """Resolve a Python mapping through the complete shared pipeline."""
        from radiosim.io.config import RadioSimConfig
        from radiosim.io.config_resolution import ConfigurationSource, resolve_config

        # Checked on an unnarrowed view: a caller outside the type checker may
        # pass anything.
        subject = cast(object, data)
        if isinstance(subject, RadioSimConfig) or not isinstance(subject, Mapping):
            raise TypeError("from_mapping accepts only a Mapping, not RadioSimConfig")
        invocation_dir = Path.cwd().resolve(strict=False)
        bundle = resolve_config(
            data,
            source=ConfigurationSource.for_mapping(
                base_dir=base_dir,
                invocation_dir=invocation_dir,
            ),
            overrides=overrides,
        )
        return cls.from_resolved(bundle)

    @classmethod
    def from_parameters(
        cls,
        *,
        instrument: InstrumentConfig,
        baseline_selection: BaselineSelectionConfig | None = None,
        channel_frequencies_hz: Sequence[float],
        channel_widths_hz: Sequence[float],
        start_time: str,
        duration_seconds: float = 1.0,
        time_step_seconds: float = 1.0,
        exposure_rule: Literal["full_cadence", "clip_last"],
        sky_model: SkyModelConfig | Mapping[str, object],
        beams: BeamsConfig | Mapping[str, object] | None = None,
        visibility: VisibilityConfig | Mapping[str, object] | None = None,
        execution: ExecutionConfig | Mapping[str, object] | None = None,
        base_dir: str | Path | None = None,
        overrides: SimulationOverrides | None = None,
    ) -> Simulator:
        """Build an explicit-Hz document and resolve it as parameter input."""
        from radiosim.io.config_resolution import ConfigurationSource, resolve_config
        from radiosim.io.instrument_config import (
            BaselineSelectionConfig,
            InstrumentConfig,
        )

        if type(instrument) is not InstrumentConfig:
            raise TypeError("instrument must be an InstrumentConfig")
        if baseline_selection is not None and (
            type(baseline_selection) is not BaselineSelectionConfig
        ):
            raise TypeError("baseline_selection must be a BaselineSelectionConfig")

        data: dict[str, object] = {
            "instrument": instrument.model_dump(mode="python"),
            "baseline_selection": (
                BaselineSelectionConfig()
                if baseline_selection is None
                else baseline_selection
            ).model_dump(mode="python"),
            "obs_time": {
                "start_time": start_time,
                "duration_seconds": duration_seconds,
                "time_step_seconds": time_step_seconds,
                "exposure_rule": exposure_rule,
            },
            "obs_frequency": {
                "mode": "explicit",
                "channel_frequencies_hz": channel_frequencies_hz,
                "channel_widths_hz": channel_widths_hz,
            },
            "sky_model": cls._input_section(sky_model),
        }
        for name, value in (
            ("beams", beams),
            ("visibility", visibility),
            ("execution", execution),
        ):
            if value is not None:
                data[name] = cls._input_section(value)
        invocation_dir = Path.cwd().resolve(strict=False)
        bundle = resolve_config(
            data,
            source=ConfigurationSource.for_parameters(
                base_dir=base_dir,
                invocation_dir=invocation_dir,
            ),
            overrides=overrides,
        )
        return cls.from_resolved(bundle)

    @property
    def config(self) -> ResolvedSimulationConfig:
        """Return immutable resolved scientific/runtime configuration."""
        return self._resolved

    @property
    def provenance(self) -> ConfigurationProvenance | None:
        """Return immutable source provenance for classmethod construction."""
        return self._provenance

    @property
    def result(self) -> SimulationResult | None:
        """Return the last successfully published canonical result."""
        return self._result

    @property
    def instrument(self) -> ResolvedInstrument:
        """Return the exact canonical resolved instrument."""
        if self._instrument_state is None:
            raise RuntimeError("Instrument resolution has not completed")
        return self._instrument_state.instrument

    @property
    def antennas(self) -> tuple[ResolvedAntenna, ...]:
        """Return the exact immutable canonical antenna tuple."""
        if self._instrument_state is None:
            raise RuntimeError("Instrument resolution has not completed")
        return self._instrument_state.instrument.antennas

    @property
    def baselines(self) -> tuple[ResolvedBaseline, ...]:
        """Return the exact immutable selected baseline tuple."""
        if self._instrument_state is None:
            raise RuntimeError("Instrument resolution has not completed")
        return self._instrument_state.selection.baselines

    @property
    def receptors(self) -> ResolvedReceptorSet:
        """Return the exact canonical resolved receptor set."""
        if self._receptor_set is None:
            raise RuntimeError("Receptor resolution has not completed")
        return self._receptor_set

    @property
    def jones_terms(self) -> ResolvedJonesTerms:
        """Return the exact canonical resolved Jones-term inventory.

        Empty when the configuration has no ``jones:`` section.  This means no
        optional Jones term is enabled; always-present beam, receptor,
        reporting-basis, and geometric factors still apply.
        """
        if self._jones_terms is None:
            raise RuntimeError("Jones resolution has not completed")
        return self._jones_terms

    @property
    def beam_system(self) -> BeamSystem:
        """Return the exact successfully loaded canonical BeamSystem."""
        if self._beam_system is None:
            raise RuntimeError("Beam resolution has not completed")
        return self._beam_system

    @property
    def beam_state(self) -> LoadedBeamState:
        """Return the immutable loaded beam-state snapshot."""
        if self._beam_system is None:
            raise RuntimeError("Beam resolution has not completed")
        return self._beam_system.state

    @property
    def source_arrays(self) -> SourceArrays | None:
        """Return a detached, read-only snapshot of the loaded point columns.

        Both the mapping and its numeric buffers reject writes. Each access
        owns separate array metadata, so reshaping an inspection array cannot
        change later runs. Returns ``None`` before setup or for a HEALPix-only
        sky. Construct a new Simulator to change scientific inputs.
        """
        from radiosim.core.immutable import readonly_array_mapping

        if self._source_arrays is None:
            return None
        return cast("SourceArrays", readonly_array_mapping(self._source_arrays))

    @property
    def precision(self) -> PrecisionConfig | None:
        """Get requested precision, or the backend's actual precision after setup."""
        if self._backend is not None:
            return self._backend.precision
        return self._precision

    @property
    def network_status(self):
        """Get the network status detected during setup.

        Returns None if setup() hasn't been called yet.
        """
        return self._network_status

    @property
    def device_resources(self):
        """Get the device resources detected during setup.

        Returns None if setup() hasn't been called yet.
        """
        return self._device_resources

    @property
    def loader_execution(self) -> LoaderExecutionRecord | None:
        """Get the loader worker policy that actually ran during setup.

        Returns None before ``setup()``, and also after a setup that needed no
        loader (a sky model supplied by another route).
        """
        return self._loader_execution

    def _ensure_instrument_state(self) -> None:
        """Resolve and atomically retain the canonical instrument-only state."""
        if self._instrument_state is not None:
            return

        from radiosim.core.baseline_resolution import (
            generate_resolved_baselines,
            select_resolved_baselines,
        )
        from radiosim.core.instrument_adapters import ResolvedInstrumentState
        from radiosim.core.instrument_resolution import resolve_instrument

        instrument = resolve_instrument(self._resolved.instrument)
        all_baselines = generate_resolved_baselines(instrument)
        selection = select_resolved_baselines(
            all_baselines,
            instrument=instrument,
            config=self._resolved.baseline_selection,
        )
        state = ResolvedInstrumentState(
            instrument=instrument,
            all_baselines=all_baselines,
            selection=selection,
        )
        self._instrument_state = state

    def _ensure_receptor_set(self) -> None:
        """Resolve and atomically retain the canonical receptor set.

        Receptor resolution is pure and runs after instrument resolution and
        before any beam load, backend selection, device transfer, filesystem
        access, or network access.
        """
        if self._receptor_set is not None:
            return
        if self._instrument_state is None:
            raise RuntimeError("Instrument resolution has not completed")

        from radiosim.core.receptor import (
            check_receptor_frequencies,
            resolve_receptors,
        )

        receptors = resolve_receptors(
            self._resolved.receptors,
            self._instrument_state.instrument,
        )
        check_receptor_frequencies(
            receptors, self._resolved.frequency.channel_frequencies_hz
        )
        self._receptor_set = receptors

    def _ensure_jones_terms(self) -> None:
        """Resolve and atomically retain the canonical Jones-term inventory.

        Runs after instrument and receptor resolution and **before** any beam
        load, sky load, network access, or solver work: every ``jones:``
        rejection is therefore raised before the first side effect, which is the
        "reject before side effects" property extended to the ``jones:`` section.

        The resolved baseline selection and the resolved channel widths are
        handed down with the instrument because two terms are functions of the
        *run* rather than of the document: ``M`` is keyed by baseline, so it
        needs the selection, and ``Q`` smears over the declared width of each
        channel and the declared integration time of each sample rather than
        over anything ``jones.Q`` could have said.
        """
        if self._jones_terms is not None:
            return
        if self._instrument_state is None:
            raise RuntimeError("Instrument resolution has not completed")

        from radiosim.core.jones_terms import resolve_jones_terms

        self._jones_terms = resolve_jones_terms(
            self._resolved.jones,
            self._instrument_state.instrument,
            frequencies_hz=self._resolved.frequency.channel_frequencies_hz,
            channel_widths_hz=self._resolved.frequency.channel_widths_hz,
            time_grid=self._resolved.observation.time_grid,
            baseline_selection=self._instrument_state.selection,
            precision=self._precision,
            receptor_slots=(
                None
                if self._receptor_set is None
                else {
                    antenna.number: receptor.receptor_slots
                    for antenna, receptor in (
                        self._receptor_set.receptor_by_antenna.items()
                    )
                }
            ),
        )
        if self._receptor_set is not None:
            from radiosim.core.receptor import check_single_feed_jones

            check_single_feed_jones(
                self._receptor_set,
                self._resolved.jones,
                self._instrument_state.selection.baselines,
            )

    def _noise_pairs(self) -> tuple[tuple[int, int], ...]:
        if self._instrument_state is None:
            raise RuntimeError("Instrument resolution has not completed")
        return tuple(
            (baseline.ant1.number, baseline.ant2.number)
            for baseline in self._instrument_state.selection.baselines
        )

    def _internal_noise_pairs(self) -> tuple[tuple[int, int], ...]:
        """Return the pairs the noise needs solved but not published.

        Empty when the run has no noise or excludes the sky.  The independent
        model needs autocorrelations alone.  A correlated model needs the
        coherence of the voltages, which a correlator's closure error ``M`` is
        no part of, so with ``M`` every pair it uses is solved again without it.
        """
        noise = self._resolved.noise
        if noise is None or self._instrument_state is None:
            return ()
        from radiosim.core.noise import needed_coherence_pairs

        pairs = self._noise_pairs()
        needed = needed_coherence_pairs(
            noise,
            pairs,
            [a.id.number for a in self._instrument_state.instrument.antennas],
        )
        jones = self._resolved.jones
        if noise.model != "independent" and jones is not None and jones.M is not None:
            return needed
        return tuple(sorted(set(needed) - set(pairs)))

    def _ensure_noise_receiver(self) -> None:
        """Resolve the ``noise:`` receiver tables before any side effect.

        Every receiver table is checked against the instrument's antennas and
        the run's channels here, so a missing antenna, an unknown antenna, or a
        channel outside a table is refused before beams, skies or solvers run.
        """
        noise = self._resolved.noise
        if noise is None or self._noise_receiver is not None:
            return
        if self._instrument_state is None:
            raise RuntimeError("Instrument resolution has not completed")
        from radiosim.core.jones.receptor import resolved_basis_transform_matrix
        from radiosim.core.noise import (
            OSKAR_NOISE_GENERATOR,
            check_oskar_representable,
            resolve_receiver,
        )

        receptors = self.receptors
        native_output = {"linear": "linear_xy", "circular": "circular_rl"}
        antennas = self._instrument_state.instrument.antennas
        receiver = resolve_receiver(
            noise.receiver,
            antenna_numbers=[antenna.id.number for antenna in antennas],
            receptor_feeds=[
                receptors.receptor_by_antenna[antenna.id].feed_array
                for antenna in antennas
            ],
            native_is_output_basis=[
                native_output[receptors.receptor_by_antenna[antenna.id].basis]
                == receptors.output_basis
                for antenna in antennas
            ],
            frequencies_hz=np.asarray(
                self._resolved.frequency.channel_frequencies_hz, dtype=np.float64
            ),
            output_transforms=(
                None
                if noise.model == "independent"
                else [
                    resolved_basis_transform_matrix(
                        receptors.receptor_by_antenna[antenna.id],
                        receptors.output_basis,
                    )
                    for antenna in antennas
                ]
            ),
        )
        if noise.generator == OSKAR_NOISE_GENERATOR:
            # Again in the plan, once a beam-derived area is known; here so that
            # a run OSKAR cannot represent is refused before beams and solvers.
            check_oskar_representable(
                noise,
                receiver=receiver,
                frequencies_hz=np.asarray(
                    self._resolved.frequency.channel_frequencies_hz, dtype=np.float64
                ),
                channel_widths_hz=np.asarray(
                    self._resolved.frequency.channel_widths_hz, dtype=np.float64
                ),
                integration_time_seconds=np.asarray(
                    self._resolved.observation.time_grid.integration_time_seconds,
                    dtype=np.float64,
                ),
            )
        self._noise_receiver = receiver

    def _noise_plan(self, solver: Any) -> Any:
        """Return the frozen noise plan for this run, or ``None`` without noise.

        When the sky enters the system power and the selection does not publish
        an autocorrelation (or, for a correlated model, a baseline) the noise
        needs, those pairs are solved here through the same strategy, backend
        and request, with the baseline set replaced and the per-baseline closure
        error ``M`` (a correlator error, not part of the voltages' coherence)
        dropped, and are never published.
        """
        noise = self._resolved.noise
        if noise is None:
            return None
        from radiosim.core.noise import build_noise_plan

        self._ensure_noise_receiver()
        receiver = self._noise_receiver
        if not receiver.complete:
            # ``effective_area_m2: from_beam_solid_angle``: the area is the run's
            # own beam's, so it is derived here, after the beam has loaded.
            import dataclasses

            from radiosim.core.beam import load_beam_system, resolve_beam_assignments
            from radiosim.core.jones.receptor import resolved_receptor_matrix
            from radiosim.core.noise import (
                aperture_physics_choice,
                beam_effective_area_m2,
            )

            if self._beam_system is None or self._instrument_state is None:
                raise RuntimeError("Simulation setup did not load the beams")
            aperture = aperture_physics_choice(
                present=self._resolved.beams.aperture_physics is not None,
                choice=noise.receiver.aperture_physics,
            )
            area_beams = self._beam_system
            if aperture == "divided_out":
                # The unmodified ideal aperture: the pattern's normalization.
                area_beams = load_beam_system(
                    resolve_beam_assignments(
                        dataclasses.replace(
                            self._resolved.beams, aperture_physics=None
                        ),
                        self.instrument,
                    ),
                    observation_frequencies_hz=(
                        self._resolved.frequency.channel_frequencies_hz
                    ),
                    precision=self._precision,
                    receptors=self._receptor_set,
                    site_latitude_rad=math.radians(
                        self.instrument.location.latitude_deg
                    ),
                )
            antennas = [a.id for a in self._instrument_state.instrument.antennas]
            receptors = self.receptors.receptor_by_antenna
            logger.info(
                "Integrating the beam solid angle for the noise effective area: "
                "%d antennas, %d channels (minutes or more per channel for a "
                "pattern with aperture physics)",
                len(antennas),
                len(self._resolved.frequency.channel_frequencies_hz),
            )
            area, quadrature = beam_effective_area_m2(
                area_beams,
                antennas=antennas,
                receptor_matrices=[
                    resolved_receptor_matrix(receptors[antenna]) for antenna in antennas
                ],
                frequencies_hz=np.asarray(
                    self._resolved.frequency.channel_frequencies_hz, dtype=np.float64
                ),
                time_mjd=float(self._resolved.observation.time_grid.to_mjd()[0]),
                aperture_physics=aperture,
            )
            receiver = receiver.with_beam_area(area, quadrature)
        internal: dict[tuple[int, int], NDArray[np.complexfloating]] = {}
        missing = self._internal_noise_pairs()
        if missing:
            import dataclasses

            from radiosim.core.instrument_adapters import SolverInstrumentView

            view = self._solver_instrument_view
            backend = self._backend
            if view is None or backend is None:
                raise RuntimeError("Simulation setup did not publish solver state")
            rows = view.row_index_by_number
            internal_view = SolverInstrumentView(
                antenna_numbers=view.antenna_numbers,
                antenna_names=view.antenna_names,
                positions_enu_m=view.positions_enu_m,
                diameters_m=view.diameters_m,
                row_index_by_number=view.row_index_by_number,
                selected_pairs=missing,
                baseline_vectors_enu_m=np.array(
                    [
                        view.positions_enu_m[rows[q]] - view.positions_enu_m[rows[p]]
                        for p, q in missing
                    ],
                    dtype=np.float64,
                ),
            )
            base_request = self.build_solve_request()
            # The closure error M is resolved against the published baselines
            # and is no part of the voltages' coherence, so the internal request
            # drops it; every other term, the sky, the beams and the
            # backend stay as the run has them.
            internal_jones = dataclasses.replace(
                base_request.jones,
                baseline_terms=tuple(
                    term
                    for term in base_request.jones.baseline_terms
                    if term.name != "M"
                ),
            )
            request = dataclasses.replace(
                base_request, instrument=internal_view, jones=internal_jones
            )
            # The job layer counts this second pass in its progress plan.
            self._extend_job_progress()
            try:
                outcome = solver.solve(request)
            except Exception as error:
                # An m-mode solve certifies its own pairs, so the internal one
                # can be refused after the published one passed.
                error.add_note(
                    "raised while solving the pairs the noise needs but the "
                    f"selection does not publish: {missing}"
                )
                raise
            solved = np.asarray(backend.to_numpy(outcome.receptor_visibilities))
            internal = {pair: solved[:, index] for index, pair in enumerate(missing)}
        correlated = noise.model != "independent"
        time_grid = self._resolved.observation.time_grid
        return build_noise_plan(
            noise,
            receiver=receiver,
            pairs=self._noise_pairs(),
            integration_time_seconds=np.array(
                time_grid.integration_time_seconds, dtype=np.float64, copy=True
            ),
            channel_widths_hz=np.array(
                self._resolved.frequency.channel_widths_hz, dtype=np.float64, copy=True
            ),
            internal_autocorrelations=(
                {}
                if correlated
                else {
                    p: np.stack(
                        (auto[:, :, 0, 0].real, auto[:, :, 1, 1].real), axis=-1
                    ).astype(np.float64)
                    for (p, _), auto in internal.items()
                }
            ),
            internal_coherences=internal if correlated else {},
            frequencies_hz=np.array(
                self._resolved.frequency.channel_frequencies_hz,
                dtype=np.float64,
                copy=True,
            ),
        )

    def _ensure_beam_assignments(self) -> None:
        """Resolve and retain the per-antenna beam assignments.

        This is the pure half of beam resolution: identity lookup, mount
        science, and the full-efield mount rule, against the resolved
        instrument. It opens no beam file, so ``preflight()`` runs it too.
        """
        if self._beam_assignments is not None:
            return
        if self._instrument_state is None:
            raise RuntimeError("Instrument resolution has not completed")

        from radiosim.core.beam import resolve_beam_assignments

        self._beam_assignments = resolve_beam_assignments(
            self._resolved.beams,
            self.instrument,
        )

    def _ensure_beam_system(self) -> None:
        """Resolve and atomically retain one complete canonical BeamSystem."""
        if self._beam_system is not None:
            return
        with self._beam_system_lock:
            if self._beam_system is not None:
                return
            if self._instrument_state is None:
                raise RuntimeError("Instrument resolution has not completed")

            from radiosim.core.beam import load_beam_system

            self._ensure_beam_assignments()
            resolved_beams = self._beam_assignments
            assert resolved_beams is not None
            self._check_receptor_frame_beams()
            loaded = load_beam_system(
                resolved_beams,
                observation_frequencies_hz=(
                    self._resolved.frequency.channel_frequencies_hz
                ),
                precision=self._precision,
                receptors=self._receptor_set,
                site_latitude_rad=math.radians(self.instrument.location.latitude_deg),
            )
            self._beam_system = loaded

    def _clear_later_runtime_state(self) -> None:
        """Clear setup state that is safe to recreate after instrument resolution."""
        self._backend = None
        self._simulator = None
        self._solver_instrument_view = None
        self._era_grid = None
        self._source_arrays = None
        self._sky_model = None
        self._location = None
        self._obstime = None
        self._frequencies_hz = None
        self._wavelengths = None
        self._network_status = None
        self._device_resources = None
        self._loader_execution = None
        self._is_setup = False

    def _result_history(self) -> tuple[str, ...]:
        """Return the canonical result history for one completed run.

        The executed loader worker policy travels as one encoded line, so it
        survives HDF5, the summary JSON, and the standard visibility formats
        without a result-schema field.
        """
        history = (f"RadioSim {self.version} canonical visibility simulation",)
        if self._loader_execution is not None:
            history += (self._loader_execution.to_history_line(),)
        return history

    def _healpix_nside_requests(self) -> list[NsideInput]:
        """Return every ``nside`` the document writes, in source order.

        An option default (``kind: diffuse_sky`` loads at 64 unless told
        otherwise) is not a request; see :mod:`radiosim.core.healpix_nside`.
        """
        from radiosim.core.healpix_nside import NsideInput

        return [
            NsideInput(
                f"sky_model.sources[{index}] ({request.kind})",
                request.requested_nside,
                request.nside_option_path,
                "requested",
            )
            for index, request in enumerate(self._resolved.sky_model.sources)
            if request.requested_nside is not None
        ]

    def _pre_load_healpix_nside(self) -> int | None:
        """Return the run's NSIDE when the resolved requests already fix it.

        That is an explicit request; or, without one, the one NSIDE every
        HEALPix-producing request will load at (or the materialization default
        when no request produces a map). ``None`` when the NSIDE depends on a
        file read at load time, or when the requests disagree (setup raises
        after loading, naming every NSIDE).
        """
        from radiosim.core.healpix_nside import (
            DEFAULT_MATERIALIZATION_NSIDE,
            static_healpix_nside,
        )

        requests = self._healpix_nside_requests()
        if requests:
            return requests[0].nside
        statics: set[int] = set()
        for request in self._resolved.sky_model.sources:
            determinable, nside = static_healpix_nside(request.kind, request.options)
            if not determinable:
                return None
            if nside is not None:
                statics.add(nside)
        if not statics:
            return DEFAULT_MATERIALIZATION_NSIDE
        return next(iter(statics)) if len(statics) == 1 else None

    def _decide_healpix_nside(
        self,
        sky_representation: str,
        loaded_models: Sequence[SkyModel],
    ) -> int:
        """Choose the run's NSIDE from the requests and the loaded HEALPix inputs."""
        from radiosim.core.healpix_nside import (
            NsideInput,
            decide_healpix_nside,
        )

        inputs = [
            NsideInput(
                f"sky_model.sources[{index}] ({request.kind})",
                int(model.healpix.nside),
                request.nside_option_path,
                (
                    "requested"
                    if request.requested_nside is not None
                    else "default"
                    if request.nside_option_path is not None
                    else "native"
                ),
            )
            for index, (request, model) in enumerate(
                zip(self._resolved.sky_model.sources, loaded_models, strict=True)
            )
            if model.healpix is not None
        ]
        decision = decide_healpix_nside(
            sky_representation=sky_representation,
            requests=self._healpix_nside_requests(),
            inputs=inputs,
        )
        if decision.origin == "default" and sky_representation == "healpix_map":
            logger.info(
                "No HEALPix input and no nside requested: point sources are "
                f"materialized at the default NSIDE {decision.nside}. Set the "
                "nside of a sky_model.sources entry that accepts one (for "
                "example sky_model.sources[i].nside on test_sources) to choose "
                "another."
            )
        return decision.nside

    @staticmethod
    def _warn_for_coarse_beam_sampling(
        requirement: BeamSamplingRequirement,
    ) -> bool:
        """Log the deterministic advisory when the actual grid is too coarse."""
        if requirement.actual_pixel_scale_rad <= requirement.pixel_limit_rad:
            return False
        p = f"{requirement.baseline_ant1.number}:{requirement.baseline_ant1.name}"
        q = f"{requirement.baseline_ant2.number}:{requirement.baseline_ant2.name}"
        fringe = (
            "no fringe on an autocorrelation"
            if requirement.fringe_scale_rad is None
            else f"fringe {requirement.fringe_scale_rad:.6g} rad"
        )
        set_by = {
            "aliasing": "the beam product times the fringe",
            "grid_pole": "a map pole inside the beam",
            "horizon": "the horizon cut",
        }[requirement.limiting_condition]
        clamped = (
            f" (the limit is finer than the retained maximum NSIDE "
            f"{requirement.recommended_nside}, so the advice is clamped to it)"
            if requirement.recommended_nside_clamped
            else ""
        )
        if requirement.metric_kind == "native_grid_representation_bound":
            scale_name = "beam product scale from the BeamFITS grid step"
            scope = (
                "The limit was measured with analytic beams only, so for this "
                "BeamFITS product it is an estimate and the accuracy is not "
                "established; it also assumes"
            )
        else:
            scale_name = "beam product scale"
            scope = "The limit was measured with plain analytic beams and assumes"
        logger.warning(
            f"HEALPix nside={requirement.actual_nside} has pixel scale "
            f"{requirement.actual_pixel_scale_rad:.6g} rad, above the "
            f"sampling limit {requirement.pixel_limit_rad:.6g} rad derived for "
            f"visibility.pixel_sum_accuracy={requirement.accuracy:g} (a fraction of "
            f"the autocorrelation), set by {set_by} ({scale_name} "
            f"{requirement.product_feature_scale_rad:.6g} rad, {fringe}; "
            f"baseline {p}-{q}, frequency {requirement.frequency_hz:.6g} Hz). "
            f"Use at least nside={requirement.recommended_nside}{clamped}; the "
            f"run's NSIDE is unchanged. {scope} a sky smooth on the pixel scale: a "
            "map with independent values in its pixels has a further error that no "
            "such limit covers."
        )
        return True

    @_records_earth_orientation_reads
    def setup(self) -> Simulator:
        """
        Set up simulation components (antennas, baselines, sources).

        This method is called automatically by run(), but can be called
        separately to inspect the setup before running.

        Returns
        -------
        Simulator
            self (for method chaining)

        Examples
        --------
        .. code-block:: python

            sim = Simulator.from_yaml("config.yaml")
            sim.setup()
            print(f"Antennas: {len(sim.antennas)}")
            print(f"Baselines: {len(sim.baselines)}")
        """
        if self._is_setup:
            return self
        self._ensure_instrument_state()
        from radiosim.core.beam import BeamSamplingDerivationError
        from radiosim.utils import network as network_module

        previous_offline_policy = network_module.offline_policy()
        try:
            self._ensure_receptor_set()
            self._ensure_jones_terms()
            self._ensure_noise_receiver()
            self._ensure_beam_system()
            self._clear_later_runtime_state()
            return self._setup_after_instrument_state()
        except BeamSamplingDerivationError:
            # Sampling characterization is part of accepting the loaded beam
            # state. A retry must rebuild it from the retained instrument state.
            self._beam_system = None
            self._clear_later_runtime_state()
            raise
        except Exception:
            self._clear_later_runtime_state()
            raise
        finally:
            network_module.set_offline_policy(previous_offline_policy)

    @_records_earth_orientation_reads
    def preflight(self) -> PreflightReport:
        """Run the setup and pre-solve checks that need no data.

        These are the steps :meth:`setup` and :meth:`run` perform before the
        first sky load, beam-evaluator build, beam-file read, backend
        allocation, or network access, called through the same functions, so
        a rejection here is the rejection a run would raise. Each step runs
        whenever its inputs resolved, even when an unrelated step failed, so
        independent rejections are reported together:

        - instrument resolution and baseline selection (reads the local
          layout file the document names);
        - receptor resolution;
        - the Jones inventory, including the identity-block rejection;
        - beam assignments, then the beam plans ``load_beam_system`` checks
          before its first handler (squint feasibility at every channel, the
          squint feed label against the receptor basis, full-efield receptors);
        - for ``execution.simulator: mmode``, the m-mode public-scope rules
          the document decides (HEALPix-bearing or hybrid representation, a
          nonempty Jones inventory, ``beams.squint``).

        A check whose input failed to resolve is listed in ``withheld``.  An
        instrument source that would read a whole dataset (``uvfits``,
        ``measurement_set``) or may use the network (``known_telescope`` with
        ``registry_policy: allow_network``) is not resolved here, and the
        checks that need it are listed in ``deferred``.  Building
        the beam evaluators (analytic set-up, beam precision support on this
        platform, FITS reads) is left to setup and listed in ``unchecked``.

        Retained state is the state ``setup()`` would build, so a later
        ``setup()`` reuses it.

        Returns
        -------
        PreflightReport
            Passed steps, failures, withheld and deferred checks, and what
            was left unchecked.
        """
        from radiosim.io.instrument_config import KnownTelescopeSourceConfig

        checked: list[str] = []
        failures: list[PreflightFailure] = []
        withheld: list[str] = []
        deferred: list[str] = []
        unchecked: list[str] = []
        is_mmode = self._resolved.execution.simulator == "mmode"

        source = self._resolved.instrument.source
        if isinstance(source, KnownTelescopeSourceConfig):
            skip_reason = (
                f"instrument.source (known_telescope {source.name!r}): "
                "registry_policy allow_network may use the network"
                if source.registry_policy == "allow_network"
                else None
            )
        elif source.format in {"measurement_set", "uvfits"}:
            skip_reason = (
                f"instrument.source ({source.format} {source.path}): "
                "the dataset is read at setup"
            )
        else:
            skip_reason = None

        instrument_ready = False
        if skip_reason is not None:
            unchecked.append(skip_reason)
        else:
            try:
                self._ensure_instrument_state()
            except Exception as error:
                failures.append(PreflightFailure("instrument", error))
            else:
                instrument_ready = True
                state = self._instrument_state
                assert state is not None
                checked.append(
                    f"instrument ({len(state.instrument.antennas)} antennas)"
                )
                checked.append(
                    f"baseline selection ({len(state.selection.baselines)} "
                    f"of {len(state.all_baselines)} baselines)"
                )

        if instrument_ready:
            for stage, label, step in (
                ("receptors", "receptors", self._ensure_receptor_set),
                ("jones", "Jones terms", self._ensure_jones_terms),
                ("beams", "beam assignments", self._ensure_beam_assignments),
            ):
                try:
                    step()
                except Exception as error:
                    failures.append(PreflightFailure(stage, error))
                else:
                    checked.append(label)
        else:
            waiting = (
                "baseline selection, receptors, Jones terms, beam assignments "
                "and the beam plans (squint, full-efield receptors): "
            )
            if skip_reason is not None:
                deferred.append(waiting + "the instrument source is read at setup")
            else:
                withheld.append(waiting + "instrument resolution failed")

        if self._beam_assignments is not None and self._receptor_set is not None:
            try:
                self._check_beam_plans()
            except Exception as error:
                failures.append(PreflightFailure("beams", error))
            else:
                checked.append("beam plans (squint, full-efield receptors)")
        elif instrument_ready:
            missing = " and ".join(
                name
                for name, value in (
                    ("receptors", self._receptor_set),
                    ("beam assignments", self._beam_assignments),
                )
                if value is None
            )
            withheld.append(
                f"beam plans (squint, full-efield receptors): {missing} did not resolve"
            )

        if is_mmode:
            self._preflight_mmode_scope(
                checked,
                failures,
                withheld=withheld,
                deferred=deferred,
                instrument_skipped=skip_reason is not None,
            )

        unchecked.extend(self._preflight_data_dependencies())
        return PreflightReport(
            checked=tuple(checked),
            failures=tuple(failures),
            withheld=tuple(withheld),
            deferred=tuple(deferred),
            unchecked=tuple(unchecked),
            instrument=self.instrument if instrument_ready else None,
        )

    def _check_receptor_frame_beams(self) -> None:
        """Require a parked feed angle exactly where ``ludwig3`` reads one.

        Needs the receptor set and the beam assignments (for each antenna's
        pointing offset and whether its beam carries its own feed frame), and
        reads no beam file, so ``preflight()`` runs it too.
        """
        from radiosim.core.receptor import check_parked_feed_angles

        assert self._beam_assignments is not None
        if self._receptor_set is None:
            self._ensure_receptor_set()
        assert self._receptor_set is not None
        check_parked_feed_angles(self._receptor_set, self._beam_assignments)

    def _check_receptor_frame_named(self) -> None:
        """Reject an omitted ``receptors.frame`` where the frame changes the result.

        Runs once the sky is loaded, because whether the sky carries Stokes Q
        or U is part of the rule.  The rule is the same for both solvers.
        """
        from radiosim.core.receptor import check_receptor_frame_named

        assert self._receptor_set is not None
        assert self._beam_assignments is not None
        check_receptor_frame_named(
            self._receptor_set, self._beam_assignments, self._sky_model
        )

    def _check_gaussian_source_model_named(self) -> None:
        """Require ``visibility.gaussian_source_model`` once the sky has Gaussians.

        Only the loaded catalogue says whether a source is extended, so this
        runs at setup.  ``mmode`` has one model and asks for none.
        """
        from radiosim.core.gaussian_sphere import carries_gaussians
        from radiosim.io.config import ConfigIssue
        from radiosim.io.config_resolution import ConfigSemanticError

        if (
            self._resolved.execution.simulator != "rime"
            or self._resolved.visibility.get("gaussian_source_model") is not None
            or not carries_gaussians(self._source_arrays)
        ):
            return
        raise ConfigSemanticError(
            [
                ConfigIssue(
                    "visibility.gaussian_source_model",
                    "gaussian_source_model_required",
                    "is required because the sky has Gaussian sources: "
                    "'flat_envelope' multiplies the point visibility by the "
                    "source's tangent-plane Fourier transform, 'sphere_exact' "
                    "integrates the source over the sphere, the model 'mmode' uses",
                )
            ]
        )

    def _check_beam_plans(self) -> None:
        """Run the beam-loading rules that precede any handler load."""
        from radiosim.core.beam.runtime import check_beam_plans

        assert self._beam_assignments is not None
        assert self._receptor_set is not None
        self._check_receptor_frame_beams()
        check_beam_plans(
            self._beam_assignments,
            observation_frequencies_hz=(
                self._resolved.frequency.channel_frequencies_hz
            ),
            receptors=self._receptor_set,
        )

    def _preflight_mmode_scope(
        self,
        checked: list[str],
        failures: list[PreflightFailure],
        *,
        withheld: list[str],
        deferred: list[str],
        instrument_skipped: bool,
    ) -> None:
        """Apply every m-mode public-scope rule whose input has resolved.

        The components rule needs only the requested representation, so it
        always runs; the Jones and beam rules need the resolved inventory and
        assignments, and are reported as withheld when those failed or as
        deferred when the instrument source was left to setup.
        """
        from radiosim.io.config_resolution import UnsupportedConfigError
        from radiosim.simulator.mmode import static_public_capability_issues

        issues = static_public_capability_issues(
            sky_representation=str(self._resolved.visibility["sky_representation"]),
            jones=self._jones_terms,
            beam_assignments=self._beam_assignments,
        )
        rules = ["components"]
        for rule, value, needs in (
            ("Jones", self._jones_terms, "the Jones inventory"),
            ("beams", self._beam_assignments, "the beam assignments"),
        ):
            if value is None:
                if instrument_skipped:
                    deferred.append(
                        f"m-mode public scope, {rule} rule: the instrument "
                        "source is read at setup"
                    )
                else:
                    withheld.append(
                        f"m-mode public scope, {rule} rule: needs {needs}, "
                        "which did not resolve"
                    )
            else:
                rules.append(rule)
        if issues:
            failures.append(PreflightFailure("mmode", UnsupportedConfigError(issues)))
        else:
            checked.append(f"m-mode public scope ({', '.join(rules)})")

    def _preflight_data_dependencies(self) -> list[str]:
        """Name what a run still reads, and therefore what preflight cannot judge."""
        from radiosim.core.beam.models import ResolvedFITSBeamDefinition
        from radiosim.utils.network import (
            SERVICE_DISPLAY_NAMES,
            get_required_services,
        )

        is_mmode = self._resolved.execution.simulator == "mmode"
        sky_config = self._resolved.sky_model
        services_by_kind: dict[str, list[str]] = {}
        for service, kinds in get_required_services(
            {"sources": [{"kind": request.kind} for request in sky_config.sources]}
        ).items():
            for kind in kinds:
                services_by_kind.setdefault(kind, []).append(
                    SERVICE_DISPLAY_NAMES.get(service, service)
                )
        payload_rules = "its payload decides the sky-representation checks" + (
            ", the m-mode elevation checks of jones.T and jones.Z"
            " and the m-mode source-shape check (malformed axes, Gaussian extent)"
            if is_mmode
            else ""
        )
        items: list[str] = []
        for index, request in enumerate(sky_config.sources):
            network = services_by_kind.get(request.kind)
            items.append(
                f"sky_model.sources[{index}] ({request.kind}): loaded at setup; "
                + payload_rules
                + (f"; needs {', '.join(network)}" if network else "")
            )

        fits_files: list[str] | None = None
        if self._beam_assignments is not None:
            fits_files = sorted(
                {
                    str(definition.path)
                    for definition in self._beam_assignments.unique_definitions
                    if isinstance(definition, ResolvedFITSBeamDefinition)
                }
            )
        if fits_files:
            items.append(
                f"beam file contents ({len(fits_files)} BeamFITS file(s)): "
                "read and validated at setup"
            )
        elif fits_files is None and self._resolved.beams.mode != "analytic":
            items.append("beam file contents: read and validated at setup")
        # Every beam, analytic included, builds its evaluator only at setup;
        # that step can still reject (for example a beam precision this
        # platform cannot represent), so it is never claimed as checked.
        items.append(
            "beam evaluators: built at setup (analytic set-up, the beam "
            "precision this platform supports, FITS interpolation)"
        )

        jax_block = self._resolved.execution.jax
        if jax_block is not None:
            # Validation reads the device name only; whether such a device is
            # present is decided by the JAX backend at setup.
            index = (
                ""
                if jax_block.device_index is None
                else f" (device_index {jax_block.device_index})"
            )
            items.append(
                f"backend 'jax' on device {jax_block.device!r}{index}: initialized "
                "at setup, which refuses the run if that device is absent"
            )
        else:
            items.append(
                f"backend {self._resolved.execution.backend_strategy!r}: "
                "initialized at setup"
            )
        if is_mmode:
            items.append(
                "m-mode frame certificate and truncation gate: evaluated during "
                "the solve"
            )
        return items

    def _setup_after_instrument_state(self) -> Simulator:
        """Create backend, observation, and sky state after canonical resolution."""
        if self._instrument_state is None:
            raise RuntimeError("Instrument resolution has not completed")
        if self._beam_system is None:
            raise RuntimeError("Beam resolution has not completed")

        from radiosim.utils.healpix import derive_beam_sampling_requirement

        visibility_config = self._resolved.visibility
        sky_representation = visibility_config["sky_representation"]
        # Absent for point sources, which sum no pixels: no advice for them.
        pixel_sum_accuracy = visibility_config.get("pixel_sum_accuracy")
        allow_lossy_point_materialization = visibility_config.get(
            "allow_lossy_point_materialization", False
        )
        allow_lossy_point_rasterization = visibility_config.get(
            "allow_lossy_point_rasterization", False
        )
        # The coarse-sampling advisory runs before the (possibly slow) sky load
        # whenever the requests already fix the run's NSIDE; when the NSIDE is a
        # file's own, it waits for the loaded map below.
        pre_load_nside = self._pre_load_healpix_nside()
        pre_sky_sampling = None
        pre_sky_warning_emitted = False
        if pixel_sum_accuracy is not None and pre_load_nside is not None:
            pre_sky_sampling = derive_beam_sampling_requirement(
                selected_baselines=self.baselines,
                beam_state=self.beam_state,
                observation_frequencies_hz=(
                    self._resolved.frequency.channel_frequencies_hz
                ),
                actual_nside=pre_load_nside,
                accuracy=pixel_sum_accuracy,
            )
            pre_sky_warning_emitted = self._warn_for_coarse_beam_sampling(
                pre_sky_sampling
            )

        # Import core modules
        from radiosim.backends import get_backend
        from radiosim.core.observation import get_location_and_time
        from radiosim.simulator import get_simulator

        print_info("Setting up simulation...")

        # Device resource detection
        from radiosim.utils.device import get_device_resources

        self._device_resources = get_device_resources()
        print_info(f"Device: {self._device_resources.summary()}")

        # Initialize backend with precision
        self._backend = get_backend(
            self._backend_name,
            precision=self._precision,
            **self._resolved.execution.backend_options(),
        )
        logger.debug(f"Using backend: {self._backend.name}")
        if self._backend.precision:
            logger.debug(f"Precision: {self._backend.precision.default}")

        # Initialize simulator
        self._simulator = get_simulator(self._simulator_name)
        logger.debug(
            f"Using simulator: {self._simulator.name} ({self._simulator.complexity})"
        )

        from radiosim.core.instrument_adapters import SolverInstrumentView

        self._solver_instrument_view = SolverInstrumentView.from_state(
            self._instrument_state
        )

        logger.debug(
            "Resolved %d antennas and selected %d of %d baselines",
            len(self.antennas),
            len(self.baselines),
            len(self._instrument_state.all_baselines),
        )

        # Get location and observation time
        loc_config = self.instrument.location
        time_config = self._resolved.observation
        self._location, self._obstime = get_location_and_time(
            lat=loc_config.latitude_deg,
            lon=loc_config.longitude_deg,
            height=loc_config.height_m,
            starttime=time_config.start_time_iso,
        )

        # Create one new Simulator-owned runtime array from the immutable tuple.
        self._frequencies_hz = self._resolved.frequency.as_numpy()

        # Calculate wavelengths
        self._wavelengths = (speed_of_light / (self._frequencies_hz * u.Hz)).to(u.m)

        logger.debug(
            f"Frequencies: {len(self._frequencies_hz)} channels, "
            f"{self._frequencies_hz[0] / 1e6:.1f} - {self._frequencies_hz[-1] / 1e6:.1f} MHz"
        )

        # Network connectivity check (before sky model loading)
        from radiosim.utils import network as network_module
        from radiosim.utils.network import (
            CACHED_DATA_SERVICES,
            SERVICE_DISPLAY_NAMES,
            get_network_status,
            get_required_hosts,
            get_required_services,
        )

        # The resolved offline policy is installed once,
        # before network status or any loader runs, and is propagated into every
        # loader worker. ``setup()`` restores the caller's previous policy after
        # this setup attempt succeeds or fails.
        network_module.set_offline_policy(self._offline)
        sky_config = self._resolved.sky_model
        required_services = get_required_services(
            {"sources": [{"kind": request.kind} for request in sky_config.sources]}
        )
        # Only the hosts this run's sources ask are probed: a run with no
        # network-dependent source opens no connection.
        required_hosts = get_required_hosts(
            (request.kind, request.options) for request in sky_config.sources
        )
        self._network_status = get_network_status(
            offline=self._offline, hosts=required_hosts
        )

        if self._network_status.forced_offline:
            status_label = "offline (forced)"
        elif self._network_status.internet is None:
            status_label = "not checked"
        elif self._network_status.is_online:
            status_label = "online"
        else:
            status_label = "offline"

        if required_services:
            service_names = [SERVICE_DISPLAY_NAMES.get(s, s) for s in required_services]
            print_info(
                f"Network: {status_label} (required: {', '.join(service_names)})"
            )
            forced = self._network_status.forced_offline
            for service, models in required_services.items():
                if not forced and (
                    self._network_status.service_available(service) is not False
                ):
                    continue
                display = SERVICE_DISPLAY_NAMES.get(service, service)
                model_names = ", ".join(models)
                if forced and service in CACHED_DATA_SERVICES:
                    print_info(
                        f"Sky model(s) [{model_names}] read {display} from the "
                        f"local cache only"
                    )
                elif forced:
                    print_warning(
                        f"Sky model(s) [{model_names}] require {display} "
                        f"but network is unavailable"
                    )
                else:
                    asked = ", ".join(required_hosts[service])
                    print_warning(
                        f"Sky model(s) [{model_names}] require {display} "
                        f"but not every host answers ({asked})"
                    )
        else:
            print_info(f"Network: {status_label} (no network-dependent models)")

        # Load sky model using unified SkyModel class
        # Extract precision config to pass to SkyModel factory methods
        from radiosim.core.precision import PrecisionConfig

        _precision = (
            self._backend.precision if self._backend else PrecisionConfig.double()
        )
        if _precision is None:
            _precision = PrecisionConfig.double()

        # Flux unit conversion: convert user-specified flux values to canonical Jy
        flux_unit = sky_config.flux_unit
        _flux_multipliers = {"Jy": 1.0, "mJy": 1e-3, "uJy": 1e-6}
        _flux_mul = _flux_multipliers[flux_unit]
        self._flux_unit = flux_unit

        # Brightness conversion method (applies to all loaders)
        _brightness_conv = sky_config.brightness_conversion
        mixed_model_policy = sky_config.mixed_model_policy
        assume_disjoint = sky_config.assume_disjoint

        from radiosim.io.config import (
            build_sky_region,
            scale_nested_flux_options,
            unseeded_random_source,
        )

        region = build_sky_region(sky_config.region)

        # Collect all requested sky models
        sky_models: list[SkyModel] = []
        from radiosim.core.sky.registry import loader_registry

        loader_requests: list[tuple[str, dict[str, Any]]] = []

        self._drawn_sky_seeds = {}
        for source_index, request in enumerate(sky_config.sources):
            definition = loader_registry.definition(request.kind)
            kwargs = {
                name: _runtime_loader_value(value)
                for name, value in request.options.items()
                if value is not None
            }
            if (
                definition.path_options.get("file_glob") == "glob"
                and isinstance(kwargs.get("file_glob"), tuple)
                and "filenames" in definition.config_fields
            ):
                # Resolution has already expanded and validated the glob. Pass
                # those deterministic matches to the loader without re-globbing.
                kwargs["filenames"] = list(kwargs.pop("file_glob"))
            for flux_field in ("flux_limit", "flux_min", "flux_max"):
                if flux_field in kwargs:
                    kwargs[flux_field] *= _flux_mul
            scale_nested_flux_options(kwargs, _flux_mul)
            if unseeded_random_source(request.kind, request.options):
                if sky_config.unseeded_random_sources != "draw_and_record":
                    raise ValueError(
                        f"sky_model.sources[{source_index}] ({request.kind}) "
                        "draws random numbers without a seed; give it a seed or "
                        "set sky_model.unseeded_random_sources: draw_and_record."
                    )
                entropy = np.random.SeedSequence().entropy
                if not isinstance(entropy, int):
                    raise TypeError("SeedSequence() drew a non-integer entropy")
                drawn_seed = entropy
                kwargs["seed"] = drawn_seed
                self._drawn_sky_seeds[source_index] = drawn_seed
            brightness_conversion = request.brightness_conversion or _brightness_conv
            kwargs["brightness_conversion"] = brightness_conversion
            source_region = (
                build_sky_region(request.region)
                if request.region is not None
                else region
            )
            if source_region is not None:
                kwargs["region"] = source_region
            if definition.supports_healpix_map:
                kwargs["frequencies"] = self._frequencies_hz
            if "frequency_resampling" in definition.config_fields:
                # A loader of sampled spectra or cubes applies the run's D10
                # frequency-match tolerance itself.
                kwargs["frequency_match_tolerance_hz"] = (
                    sky_config.frequency_match_tolerance_hz
                )
            if request.provenance_override is not None:
                from radiosim.core.sky.containers import SkyFootprint, SkyProvenance

                provenance = _runtime_loader_value(request.provenance_override)
                footprint = provenance.get("coverage_footprint")
                if footprint is not None:
                    provenance["coverage_footprint"] = SkyFootprint(
                        nside=footprint["nside"],
                        hpx_inds=np.asarray(footprint["hpx_inds"], dtype=np.int64),
                        coordinate_frame=footprint["coordinate_frame"],
                    )
                kwargs["provenance"] = SkyProvenance(**provenance)
            loader_requests.append((request.kind, kwargs))

        if loader_requests:
            from radiosim.core.sky.operations import parallel as parallel_module

            sky_loading = self._resolved.execution.sky_loading
            loaded_models, loader_record = parallel_module.load_models_parallel(
                loader_requests,
                max_workers=sky_loading.max_workers,
                precision=_precision,
                strict=True,
                executor=sky_loading.executor,
            )
            # Apply each source's declared tangent-polarization convention to
            # its own loader output, before combination and before either
            # solver sees the payload: a ``north_through_west`` declaration
            # negates U, and a declared coordinate frame must match the
            # payload's own.  Loader results are in request order.
            from radiosim.core.sky.operations.polarization_frame import (
                apply_tangent_polarization_declaration,
            )

            for index, (request, loaded) in enumerate(
                zip(sky_config.sources, loaded_models, strict=True)
            ):
                declaration = request.tangent_polarization_frame
                sky_models.append(
                    apply_tangent_polarization_declaration(
                        loaded,
                        dict(declaration) if declaration is not None else None,
                        label=f"sky_model.sources[{index}] ({request.kind})",
                    )
                )
            self._loader_execution = loader_record

        # If no models selected, raise an error
        if not sky_models:
            raise ValueError(
                "No sky model enabled in configuration. "
                "Enable at least one sky model source spec "
                "(for example kind='test_sources', 'gleam', or 'diffuse_sky') "
                "in the sky_model section of your config."
            )

        from radiosim.core.hybrid import check_representation_compatibility
        from radiosim.core.sky.combine.pipeline import prepare_sky_model

        # ``hybrid`` is a solve mode, not a payload representation: it resolves
        # to the existing hybrid-preserving combine path, which reduces the
        # point pile and the HEALPix pile independently and converts neither.
        combine_representation = (
            None if sky_representation == "hybrid" else sky_representation
        )
        # The one NSIDE rule (radiosim.core.healpix_nside): an explicit request
        # exactly, otherwise the loaded maps' own NSIDE, otherwise the
        # materialization default; inputs that disagree raise a typed error
        # naming every NSIDE and the key that changes it.
        requested_nside = self._decide_healpix_nside(sky_representation, sky_models)
        self._sky_model = prepare_sky_model(
            sky_models,
            representation=combine_representation,
            nside=requested_nside,
            # Only the channel of a requested lossy HEALPix-to-point
            # conversion; never a reference frequency for point sources.
            frequency=(
                float(self._frequencies_hz[0])
                if allow_lossy_point_materialization
                else None
            ),
            frequencies=self._frequencies_hz,
            frequency_match_tolerance_hz=sky_config.frequency_match_tolerance_hz,
            allow_lossy=allow_lossy_point_materialization,
            mixed_model_policy=mixed_model_policy,
            assume_disjoint=assume_disjoint,
            brightness_conversion=_brightness_conv,
            precision=_precision,
            backend=self._backend,
        )

        # Reject a representation that would silently lose
        # or degrade a payload.  This runs after combination because the hybrid
        # and point-source decisions need the *combined* model's payload set,
        # and before any solver work or output path exists.
        check_representation_compatibility(
            sky_representation=sky_representation,
            contributed_models=sky_models,
            resolved_model=self._sky_model,
            allow_lossy_point_rasterization=allow_lossy_point_rasterization,
        )

        # The receptor frame is required wherever it can change the result,
        # which for a scalar beam depends on whether the sky carries Q or U.
        self._check_receptor_frame_named()

        # Get point source arrays for RIME calculator (not in healpix_map mode)
        if pixel_sum_accuracy is not None and self._sky_model.healpix is not None:
            actual_nside = int(self._sky_model.healpix.nside)
            post_sky_sampling = derive_beam_sampling_requirement(
                selected_baselines=self.baselines,
                beam_state=self.beam_state,
                observation_frequencies_hz=(
                    self._resolved.frequency.channel_frequencies_hz
                ),
                actual_nside=actual_nside,
                accuracy=pixel_sum_accuracy,
            )
            if not (
                pre_sky_warning_emitted
                and pre_sky_sampling is not None
                and actual_nside == pre_sky_sampling.actual_nside
            ):
                _ = self._warn_for_coarse_beam_sampling(post_sky_sampling)

        if sky_representation == "healpix_map":
            self._source_arrays = None
        else:
            self._source_arrays = self._sky_model.as_point_source_arrays()
            self._check_gaussian_source_model_named()

        self._is_setup = True
        print_success(
            f"Setup complete: {len(self.antennas)} antennas, "
            f"{len(self.baselines)} baselines, "
            f"{self._sky_label(sky_representation)}"
        )
        return self

    def _solved_sky_element_count(self) -> int:
        """Return the total sky elements every solved component consumes.

        The estimate sums the components the requested mode actually solves, so
        a ``healpix_map`` run is not reported as zero and a hybrid run is not
        under-reported.
        """
        from radiosim.core.hybrid import component_names_for_representation

        representation = str(self._resolved.visibility["sky_representation"])
        total = 0
        for name in component_names_for_representation(representation):
            if name == "point":
                total += (
                    len(self._source_arrays["ra_rad"]) if self._source_arrays else 0
                )
            elif self._sky_model is not None:
                total += self._sky_model.n_healpix_pixels
        return total

    def _sky_label(self, sky_representation: str) -> str:
        """Describe the resolved sky the way the requested mode consumes it.

        A hybrid run prints *both* component counts, because reporting only one
        of them would understate the sky the solvers actually see.
        """
        from radiosim.core.hybrid import component_names_for_representation

        if self._sky_model is None:
            return "0 sources"
        labels: list[str] = []
        for name in component_names_for_representation(sky_representation):
            if name == "point":
                labels.append(f"{self._sky_model.n_point_sources} sources")
            else:
                labels.append(f"{self._sky_model.n_healpix_pixels} pixels")
        return " + ".join(labels)

    def _resolve_era_grid(self) -> Any:
        """Return the retained ``CanonicalEraGrid`` of a full-sidereal run.

        One immutable exact-turn object is passed *by identity* to every
        consumer, so it is built once here and handed to the strategy.  A
        UTC-uniform ``rime`` run has no such object and receives ``None``.
        """
        from radiosim.io.config import FullSiderealObsTimeConfig
        from radiosim.io.config_resolution import resolve_canonical_era_grid

        obs_time = getattr(self._resolved, "obs_time", None)
        if not isinstance(obs_time, FullSiderealObsTimeConfig):
            return None
        if self._era_grid is None:
            self._era_grid = resolve_canonical_era_grid(obs_time)
        return self._era_grid

    @_records_earth_orientation_reads
    def build_solve_request(self) -> SkySolveRequest:
        """Return the immutable request ``run()`` hands the selected strategy.

        This object is the whole strategy boundary, so it is public: an
        evidence generator or an out-of-band re-derivation needs exactly the inputs a run consumed,
        and rebuilding them by hand would be a second, divergent definition of
        the boundary. Frequencies and point-source columns are detached,
        read-only snapshots; inspecting them cannot modify later runs.
        Setup runs first when it has not already.
        """
        from radiosim.simulator.base import SkySolveRequest

        if not self._is_setup:
            self.setup()
        backend = self._backend
        instrument_view = self._solver_instrument_view
        frequencies = self._frequencies_hz
        location = self._location
        if (
            backend is None
            or instrument_view is None
            or frequencies is None
            or location is None
            or self._sky_model is None
        ):
            raise RuntimeError("Simulation setup did not publish complete solver state")
        return SkySolveRequest(
            sky_representation=str(self._resolved.visibility["sky_representation"]),
            sky_model=self._sky_model,
            source_arrays=self._source_arrays,
            instrument=instrument_view,
            beam_system=self.beam_system,
            location=location,
            time_grid=self._resolved.observation.time_grid,
            frequencies=frequencies,
            receptors=self.receptors,
            jones=self.jones_terms,
            backend=backend,
            worker_policy=self._resolved.execution.solver,
            mmode=self._resolved.execution.mmode,
            era_grid=self._resolve_era_grid(),
            phase_center=self._tracked_phase_center(),
            healpix_pixel_measure=self._resolved.visibility.get(
                "healpix_pixel_measure"
            ),
            gaussian_source_model=self._resolved.visibility.get(
                "gaussian_source_model"
            ),
        )

    @property
    def phase_center(self) -> AnyPhaseCenter:
        """The run's canonical phase-centre identity.

        :class:`~radiosim.core.phase_center.PhaseCenter` (fixed zenith drift)
        when ``visibility.phase_center`` is absent or says ``zenith_drift``;
        :class:`~radiosim.core.phase_center.TrackedPhaseCenter` when it states
        a tracked RA/Dec centre.
        """
        from radiosim.core.phase_center import PhaseCenter

        tracked = self._tracked_phase_center()
        return PhaseCenter() if tracked is None else tracked

    def _tracked_phase_center(self) -> TrackedPhaseCenter | None:
        """The tracked centre the solvers phase to, or ``None`` for zenith drift."""
        from radiosim.core.phase_center import TrackedPhaseCenter

        block = self._resolved.visibility.get("phase_center")
        if block is None or block["kind"] == "zenith_drift":
            return None
        return TrackedPhaseCenter(
            frame=block["frame"],
            ra_deg=float(block["ra_deg"]),
            dec_deg=float(block["dec_deg"]),
            name=str(block["name"]),
            equinox=block.get("equinox"),
        )

    def _job_steps_per_pass(self) -> int | None:
        """Time steps one direct-sum pass reports, or ``None`` for m-mode."""
        if self._resolved.execution.simulator != "rime":
            return None
        components = (
            2 if self._resolved.visibility["sky_representation"] == "hybrid" else 1
        )
        return len(self._resolved.observation.time_grid) * components

    def _begin_job_solve(self, job: Any, *, solver_name: str) -> None:
        """Tell the job what the solve will report and how it is cancelled.

        The direct-sum solvers report every finished time step and check the cancel
        token there (a cooperative phase).  The m-mode solver's loop is inside its
        governed sources, which carry no hook: it reports the phase only and a
        cancel interrupts it in the main thread.
        """
        import hashlib

        grid = self._resolved.observation.time_grid
        digest = hashlib.sha256()
        for array in (grid.utc_jd1, grid.utc_jd2, grid.integration_time_seconds):
            digest.update(np.ascontiguousarray(array, dtype=">f8").tobytes())
        job.set_resume(
            n_times=len(grid),
            time_grid_sha256=digest.hexdigest(),
            partial_dir=str(job.runs_dir.partial_path(job.run_id)),
        )
        steps = self._job_steps_per_pass()
        store = job.checkpoints
        if store is not None:
            # Row J2: bind the checkpoints to this solve.  A fresh run writes the
            # identity of everything that enters its result; a resume checks it,
            # verifies every block file and takes back the Earth-orientation rows
            # the interrupted run read.  m-mode has no time-block loop to cut.
            from radiosim.jobs.checkpoint import CheckpointUnsupportedError

            if steps is None:
                refusal = CheckpointUnsupportedError(
                    "checkpoints and resume are available for execution.simulator: "
                    f"rime only, not {self._resolved.execution.simulator!r}; run "
                    "without --checkpoint-every"
                )
                store.refusal = refusal
                raise refusal
            from radiosim.jobs.identity import checkpoint_identity

            backend = self._backend
            store.begin_run(
                checkpoint_identity(self),
                earth_orientation_reads=self._earth_orientation_reads,
                compiled_calls=lambda: int(getattr(backend, "compiled_calls", 0)),
            )
        if steps is None:
            job.begin_progress(unit="phase", planned=None)
            job.set_phase(f"solving ({solver_name})", cooperative=False)
        else:
            job.begin_progress(unit="time_step", planned=steps)
            job.set_phase(f"solving ({solver_name})", cooperative=True)

    def _extend_job_progress(self) -> None:
        from radiosim.jobs.hooks import active_job

        job = active_job()
        steps = self._job_steps_per_pass()
        if job is not None and steps is not None:
            job.extend_planned(steps)

    @_records_earth_orientation_reads
    def run(self, *, progress: bool = True) -> SimulationResult:
        """
        Run the visibility simulation.

        Solver concurrency is **not** a ``run()`` argument: it is declared once,
        in ``execution.solver.workers``, resolved centrally, and recorded in the
        result's provenance.

        Parameters
        ----------
        progress : bool, optional
            Show progress information (default: True). Keyword-only.

        Returns
        -------
        SimulationResult
            Immutable canonical result with dimensions ``(T, B, F, 4)`` and
            row-major correlation order for the resolved output basis:
            ``XX, XY, YX, YY`` for ``linear_xy`` or ``RR, RL, LR, LL`` for
            ``circular_rl``.

        Examples
        --------
        .. code-block:: python

            sim = Simulator.from_yaml("config.yaml")
            result = sim.run()
            assert result is sim.result
        """
        t_start = time.perf_counter()

        # The run id is made for every run: by the active job when the run is
        # recorded (``radiosim.jobs.lifecycle``; every CLI run), fresh otherwise.  It
        # is stored on the result and enters neither fingerprint.
        from radiosim.jobs.hooks import active_job
        from radiosim.jobs.ids import new_run_id

        job = active_job()
        run_id = job.claim_run() if job is not None else new_run_id()

        # Set up if not already done
        if not self._is_setup:
            self.setup()

        backend = self._backend
        solver = self._simulator
        instrument_view = self._solver_instrument_view
        frequencies = self._frequencies_hz
        location = self._location
        if (
            backend is None
            or solver is None
            or instrument_view is None
            or frequencies is None
            or location is None
        ):
            raise RuntimeError("Simulation setup did not publish complete solver state")

        if progress:
            print_header(
                f"RadioSim Simulator v{self.version}",
                "Radio Interferometer Visibility Simulator",
            )

        t_setup = time.perf_counter() - t_start

        sky_representation = str(self._resolved.visibility["sky_representation"])

        if progress:
            # Print configuration table (after setup, needs backend/sky_model info)
            sky_label = self._sky_label(sky_representation)
            config_data = {
                "Backend": backend.name,
                "Precision": backend.precision.default
                if backend.precision
                else "double",
                "Simulator": f"{solver.name} ({solver.complexity})",
                "Sky Mode": sky_representation,
                "Antennas": len(self.antennas),
                "Baselines": len(self.baselines),
                "Sky Model": sky_label,
                "Frequencies": f"{len(frequencies)} channels",
            }
            if hasattr(self, "_flux_unit") and self._flux_unit != "Jy":
                config_data["Flux Unit"] = self._flux_unit
            print_table("Simulation Configuration", config_data)
            console.print()  # Add spacing

        print_info(f"Running visibility simulation ({sky_representation} mode)...")

        if self._sky_model is None:
            raise RuntimeError("Simulation setup did not publish a sky model")

        if job is not None:
            self._begin_job_solve(job, solver_name=solver.name)

        solver_started = time.perf_counter()
        compiled_calls_before = getattr(backend, "compiled_calls", 0)

        # The high-level API calls only the *selected registered strategy*, through one
        # immutable whole-``SkyModel`` request.  ``RIMESimulator.solve`` is a
        # thin wrapper around the maintained ``core.hybrid.solve_sky`` path, so
        # every component still receives the identical shared objects and a
        # hybrid run's two cubes are still summed in the backend array domain
        # before the single host transfer below.
        outcome = solver.solve(self.build_solve_request())
        receptor_visibilities = outcome.receptor_visibilities
        # Thermal noise is a post-solve stage: it never enters the solver, and
        # it is drawn on the single host copy inside the result builder.
        noise_plan = self._noise_plan(solver)

        solver_seconds = time.perf_counter() - solver_started
        if job is not None:
            job.set_phase("building result", cooperative=False)
        if self._instrument_state is None:
            raise RuntimeError("Instrument resolution has not completed")
        from radiosim.core.phase_center import TRACKED_RIME_CONVENTION
        from radiosim.core.precision import PrecisionConfig
        from radiosim.core.result import (
            BackendResultProvenance,
            MModeSolverResultProvenance,
            ResultPerformance,
            SolverResultProvenance,
            build_simulation_result,
        )

        # M-mode runs its per-m products and time synthesis on the selected
        # backend, always in double precision; the execution policy of its solver
        # record says which stages stay on the host.
        actual_precision = backend.precision or PrecisionConfig.double()
        if self._resolved.execution.simulator == "mmode":
            actual_precision = PrecisionConfig.double()
        result_dtype = np.dtype(backend.get_complex_dtype("output")).name
        elapsed_before_result = time.perf_counter() - t_start
        performance = ResultPerformance(
            setup_seconds=t_setup,
            solver_seconds=solver_seconds,
            solver_point_seconds=outcome.seconds_for("point"),
            solver_healpix_seconds=outcome.seconds_for("healpix"),
            result_construction_seconds=0.0,
            host_transfer_seconds=0.0,
            total_seconds=elapsed_before_result,
        )
        result = build_simulation_result(
            receptor_visibilities=receptor_visibilities,
            backend=backend,
            time_grid=self._resolved.observation.time_grid,
            frequencies_hz=self._resolved.frequency.channel_frequencies_hz,
            channel_widths_hz=self._resolved.frequency.channel_widths_hz,
            instrument=self.instrument,
            selection=self._instrument_state.selection,
            beam_state=self.beam_state,
            receptors=self.receptors,
            jones_terms=self.jones_terms,
            phase_center=self.phase_center,
            backend_provenance=BackendResultProvenance(
                requested_backend=self._resolved.execution.backend_strategy,
                actual_backend=backend.name,
                requested_precision=self._resolved.execution.precision.model_dump(
                    mode="json"
                ),
                actual_precision=actual_precision.model_dump(mode="json"),
                result_dtype=result_dtype,
                device_kind=backend.device_kind,
                # Whether the compiled kernel ran in this solve, not whether
                # the backend could compile: an m-mode run compiles nothing,
                # and a direct run whose sources never rise calls no kernel.
                compilation_used=getattr(backend, "compiled_calls", 0)
                > compiled_calls_before
                # A resumed run counts the calls its checkpoints recorded.
                or (
                    job is not None
                    and job.checkpoints is not None
                    and job.checkpoints.restored_kernel_called
                ),
            ),
            solver_provenance=(
                # The solver record is a strict tagged union.  A direct run keeps
                # the unchanged ``rime`` arm byte for byte; an m-mode run
                # publishes the snapshot its own strategy built.
                MModeSolverResultProvenance(snapshot=outcome.solver_record)
                if outcome.solver_record is not None
                else SolverResultProvenance(
                    solver="rime",
                    sky_representation=cast(
                        Literal["point_sources", "healpix_map", "hybrid"],
                        sky_representation,
                    ),
                    convention=(
                        "radiosim.rime-zenith-drift.v1"
                        if self._tracked_phase_center() is None
                        else TRACKED_RIME_CONVENTION
                    ),
                    execution_path=outcome.execution_path,
                    components=outcome.components,
                    component_element_counts=outcome.component_element_counts,
                    # The pinned Earth-orientation table the solve actually
                    # ran under, as the strategy reported it.
                    iers_table_sha256=cast(str, outcome.iers_table_sha256),
                    iers_package_version=cast(str, outcome.iers_package_version),
                )
            ),
            resolved_config=self._resolved_config_with_drawn_seeds(),
            configuration_provenance=(
                None if self._provenance is None else self._provenance.to_json_safe()
            ),
            performance=performance,
            history=self._result_history(),
            noise=noise_plan,
            # The rows of the pinned table every read so far gave a weight.
            earth_orientation=self._earth_orientation_reads.record(),
            run_id=run_id,
        )

        if progress:
            print_success(
                "Simulation complete! "
                f"({result.performance.total_seconds:.3f}s total, "
                f"setup {result.performance.setup_seconds:.3f}s)"
            )

        self._result = result
        return result

    def _resolved_config_with_drawn_seeds(self) -> dict[str, Any]:
        """The resolved configuration, with each seed drawn at setup written
        into its source's ``options.seed`` so the result names the draw."""
        resolved = self._resolved.to_json_safe()
        if not self._drawn_sky_seeds:
            return resolved
        sky = cast(dict[str, Any], resolved["sky_model"])
        sources = cast(list[dict[str, Any]], sky["sources"])
        for source_index, seed in sorted(self._drawn_sky_seeds.items()):
            options = dict(cast(dict[str, Any], sources[source_index]["options"]))
            options["seed"] = seed
            sources[source_index] = {**sources[source_index], "options": options}
        return resolved

    def plot(
        self,
        *,
        plot_type: Literal[
            "all",
            "antenna",
            "visibility",
            "heatmap",
            "frequency",
        ] = "all",
        output_dir: str | Path | None = None,
        backend: Literal["bokeh", "matplotlib"] = "bokeh",
        show: bool = True,
        overwrite: bool = False,
        visibility_phase_unit: Literal["radians", "degrees"] = "radians",
    ) -> tuple[Path, ...]:
        """Render the published canonical result into one explicit directory.

        Every requested renderer consumes the published `SimulationResult`
        coordinate arrays directly.  Contract validation and collision checks
        precede any filesystem work; browser presentation follows publication
        of every declared file.

        Parameters
        ----------
        plot_type
            Which canonical plot family to render.
        output_dir
            Required explicit directory receiving the declared HTML files.
        backend
            Rendering backend; only ``bokeh`` is implemented.
        show
            Open each published file in a browser after all files are written.
        overwrite
            Replace declared files that already exist.
        visibility_phase_unit
            Display unit for visibility phase; canonical values stay radians.

        Returns
        -------
        tuple of Path
            The published plot files in deterministic declaration order.
        """
        from radiosim.core.result import ResultUnavailableError
        from radiosim.io.result_errors import OutputCollisionError, OutputPathError
        from radiosim.visualization.errors import (
            ResultBrowserError,
            ResultPlotContractError,
        )

        if plot_type not in _PLOT_FAMILIES:
            raise ResultPlotContractError(
                f"plot_type must be one of {sorted(_PLOT_FAMILIES)}; "
                f"received {plot_type!r}"
            )
        if backend != "bokeh":
            raise ResultPlotContractError(
                "only the bokeh result renderer is implemented; "
                f"received backend {backend!r}"
            )
        # The argument checks run on unnarrowed views: a caller outside the
        # type checker may pass anything.
        if type(cast(object, show)) is not bool:
            raise ResultPlotContractError("show must be a boolean")
        if type(cast(object, overwrite)) is not bool:
            raise ResultPlotContractError("overwrite must be a boolean")
        if cast(object, visibility_phase_unit) not in ("radians", "degrees"):
            raise ResultPlotContractError(
                "visibility_phase_unit must be 'radians' or 'degrees'; "
                f"received {visibility_phase_unit!r}"
            )

        result = self._result
        if result is None:
            raise ResultUnavailableError(
                "plotting requires a successfully published SimulationResult"
            )
        if output_dir is None:
            raise OutputPathError("plotting requires an explicit output_dir")
        if not isinstance(cast(object, output_dir), (str, Path)):
            raise OutputPathError("output_dir must be a string or Path")

        directory = Path(output_dir)
        requested = _PLOT_FAMILIES[plot_type]
        targets = tuple(directory / _PLOT_FILENAMES[name] for name in requested)
        for target in targets:
            if target.is_symlink() or (target.exists() and not target.is_file()):
                raise OutputCollisionError(
                    f"plot target is not a safe regular file: {target}"
                )
            if target.exists() and not overwrite:
                raise OutputCollisionError(f"plot target already exists: {target}")

        from radiosim.visualization.bokeh_plots import (
            plot_antenna_layout,
            plot_heatmaps,
            plot_modulus_vs_frequency,
            plot_visibility,
        )

        directory.mkdir(parents=True, exist_ok=True)
        for name, target in zip(requested, targets, strict=True):
            if name == "antenna":
                _ = plot_antenna_layout(
                    result.instrument.antennas,
                    save_simulation_data=True,
                    folder_path=str(directory),
                    open_in_browser=False,
                )
                continue
            renderer = {
                "visibility": plot_visibility,
                "heatmap": plot_heatmaps,
                "frequency": plot_modulus_vs_frequency,
            }[name]
            _ = renderer(
                result,
                output_path=target,
                visibility_phase_unit=visibility_phase_unit,
            )
        for target in targets:
            if not target.is_file() or target.is_symlink():
                raise ResultPlotContractError(
                    f"declared plot file was not published: {target}"
                )

        if show:
            import webbrowser

            for target in targets:
                try:
                    _ = webbrowser.open(target.as_uri())
                except Exception as exc:
                    raise ResultBrowserError(
                        f"published plot could not be opened in a browser: {target}"
                    ) from exc
        return targets

    def plan_observability(
        self,
        *,
        reference_antenna: AntennaReference | None = None,
        channel_index: int | None = None,
        lst_start_hours: float | None = None,
        lst_end_hours: float | None = None,
        x_axis: Literal["ra", "lst"] = "ra",
        background_layer: Literal["none", "diffuse"] = "none",
        footprint_model: Literal[
            "beam_threshold",
            "manual_circular",
        ] = "beam_threshold",
        field_radius_deg: float | None = None,
        mode: Literal["summary", "snapshots"] = "summary",
        snapshot_step_seconds: float = 3600.0,
        footprint_step_seconds: float = 60.0,
        beam_time_reference: Literal["start", "midpoint", "end"] = "midpoint",
        beam_contour_min_db: float = -40.0,
        beam_contour_max_db: float = 0.0,
        grid_resolution_deg: float = 1.0,
        max_point_sources: int = 1000,
        top_n_sources: int = 5,
        nearby_source_count: int = 3,
        nearby_buffer_deg: float = 10.0,
        include_source_metrics: bool = False,
    ) -> ObservabilityPlan:
        """Build a canonical observability plan without full simulation setup."""
        from radiosim.core.instrument import AntennaId
        from radiosim.core.observability import (
            InvalidObservabilityContextError,
            InvalidObservabilityReferenceError,
            LSTObservabilityWindow,
            ObservabilityOptions,
            ObservabilityPlanner,
            UTCObservabilityWindow,
        )
        from radiosim.io.instrument_config import (
            AntennaNameReference,
            AntennaNumberReference,
        )

        self._ensure_instrument_state()
        self._ensure_receptor_set()
        self._ensure_beam_system()

        frequencies = self._resolved.frequency.channel_frequencies_hz
        if channel_index is None:
            if len(frequencies) != 1:
                raise InvalidObservabilityContextError(
                    "channel_index is required for a multi-channel observation."
                )
            selected_channel = 0
        elif type(channel_index) is not int or not (
            0 <= channel_index < len(frequencies)
        ):
            raise InvalidObservabilityContextError(
                "channel_index must be a strict integer in range."
            )
        else:
            selected_channel = channel_index
        frequency_hz = frequencies[selected_channel]

        state = self.beam_state
        handler_by_id = {handler.handler_id: handler for handler in state.handlers}
        assigned = tuple(state.assignment_handler_ids)
        assigned_fingerprints = {
            handler_by_id[handler_id].scientific_fingerprint
            for _antenna_id, handler_id in assigned
        }
        if reference_antenna is None:
            if len(assigned_fingerprints) != 1:
                raise InvalidObservabilityReferenceError(
                    "Heterogeneous beam assignments require an explicit exact "
                    "reference antenna."
                )
            selected_reference = min(
                (antenna_id for antenna_id, _handler_id in assigned),
                key=lambda antenna_id: antenna_id.number,
            )
            selection_reason: Literal[
                "explicit",
                "homogeneous_default_minimum_number",
            ] = "homogeneous_default_minimum_number"
        else:
            if type(reference_antenna) is AntennaNumberReference:
                matched = tuple(
                    antenna.id
                    for antenna in self.antennas
                    if antenna.id.number == reference_antenna.number
                )
            elif type(reference_antenna) is AntennaNameReference:
                matched = tuple(
                    antenna.id
                    for antenna in self.antennas
                    if antenna.id.name == reference_antenna.name
                )
            else:
                raise InvalidObservabilityReferenceError(
                    "reference_antenna must be an exact tagged AntennaReference."
                )
            if len(matched) != 1:
                raise InvalidObservabilityReferenceError(
                    "reference_antenna does not match one exact canonical antenna."
                )
            selected_reference = matched[0]
            selection_reason = "explicit"

        canonical_reference = AntennaId(
            selected_reference.number,
            selected_reference.name,
        )
        if (lst_start_hours is None) != (lst_end_hours is None):
            raise InvalidObservabilityContextError(
                "lst_start_hours and lst_end_hours must be supplied together."
            )
        if lst_start_hours is not None:
            from importlib import import_module

            time_module: Any = import_module("astropy.time")
            start_mjd = float(
                time_module.Time(
                    self._resolved.observation.start_time_iso,
                    format="isot",
                    scale="utc",
                ).mjd
            )
            window = LSTObservabilityWindow(
                kind="lst",
                start_hours=lst_start_hours,
                end_hours=cast(float, lst_end_hours),
                wraps_midnight=cast(float, lst_end_hours) < lst_start_hours,
                source="explicit_lst",
                beam_evaluation_time_mjd=start_mjd,
            )
        else:
            window = UTCObservabilityWindow(
                kind="utc",
                start_time_iso=self._resolved.observation.start_time_iso,
                duration_seconds=self._resolved.observation.duration_seconds,
                source="resolved_utc",
            )
        options = ObservabilityOptions(
            x_axis=x_axis,
            background_layer=background_layer,
            footprint_model=footprint_model,
            field_radius_deg=field_radius_deg,
            mode=mode,
            snapshot_step_seconds=snapshot_step_seconds,
            footprint_step_seconds=footprint_step_seconds,
            beam_time_reference=beam_time_reference,
            beam_contour_min_db=beam_contour_min_db,
            beam_contour_max_db=beam_contour_max_db,
            grid_resolution_deg=grid_resolution_deg,
            max_point_sources=max_point_sources,
            top_n_sources=top_n_sources,
            nearby_source_count=nearby_source_count,
            nearby_buffer_deg=nearby_buffer_deg,
            include_source_metrics=include_source_metrics,
        )
        return ObservabilityPlanner(
            instrument=self.instrument,
            beam_system=self.beam_system,
            reference_antenna=canonical_reference,
            reference_selection_reason=selection_reason,
            location=self.instrument.location,
            frequency_hz=frequency_hz,
            channel_index=selected_channel,
            window=window,
            sky_model=self._sky_model,
            options=options,
        ).build()

    def plot_observability(
        self,
        *,
        reference_antenna: AntennaReference | None = None,
        channel_index: int | None = None,
        lst_start_hours: float | None = None,
        lst_end_hours: float | None = None,
        x_axis: Literal["ra", "lst"] = "ra",
        background_layer: Literal["none", "diffuse"] = "none",
        footprint_model: Literal[
            "beam_threshold",
            "manual_circular",
        ] = "beam_threshold",
        field_radius_deg: float | None = None,
        mode: Literal["summary", "snapshots"] = "summary",
        snapshot_step_seconds: float = 3600.0,
        footprint_step_seconds: float = 60.0,
        beam_time_reference: Literal["start", "midpoint", "end"] = "midpoint",
        beam_contour_min_db: float = -40.0,
        beam_contour_max_db: float = 0.0,
        grid_resolution_deg: float = 1.0,
        max_point_sources: int = 1000,
        top_n_sources: int = 5,
        nearby_source_count: int = 3,
        nearby_buffer_deg: float = 10.0,
        include_source_metrics: bool = False,
        show_source_colorbar: bool = False,
        color_scale: Literal["log", "linear"] = "log",
        output_dir: Path | None = None,
        filename: str | None = None,
        overwrite: bool = False,
        open_in_browser: bool = False,
    ) -> UIElement:
        """Plan first, then render and optionally persist an observability view."""
        plan = self.plan_observability(
            reference_antenna=reference_antenna,
            channel_index=channel_index,
            lst_start_hours=lst_start_hours,
            lst_end_hours=lst_end_hours,
            x_axis=x_axis,
            background_layer=background_layer,
            footprint_model=footprint_model,
            field_radius_deg=field_radius_deg,
            mode=mode,
            snapshot_step_seconds=snapshot_step_seconds,
            footprint_step_seconds=footprint_step_seconds,
            beam_time_reference=beam_time_reference,
            beam_contour_min_db=beam_contour_min_db,
            beam_contour_max_db=beam_contour_max_db,
            grid_resolution_deg=grid_resolution_deg,
            max_point_sources=max_point_sources,
            top_n_sources=top_n_sources,
            nearby_source_count=nearby_source_count,
            nearby_buffer_deg=nearby_buffer_deg,
            include_source_metrics=include_source_metrics,
        )
        from radiosim.core.observability import ObservabilityOutputError

        if (output_dir is None) != (filename is None):
            raise ObservabilityOutputError(
                "output_dir and filename must be supplied together."
            )
        if open_in_browser and output_dir is None:
            raise ObservabilityOutputError(
                "open_in_browser=True requires an explicit output target."
            )
        from radiosim.visualization.observability import ObservabilityBokehRenderer

        renderer = ObservabilityBokehRenderer(
            plan,
            show_source_colorbar=show_source_colorbar,
            color_scale=color_scale,
        )
        layout = renderer.create_plot()
        if output_dir is not None and filename is not None:
            _ = renderer.save(
                layout,
                output_dir=output_dir,
                filename=filename,
                overwrite=overwrite,
                open_in_browser=open_in_browser,
            )
        return layout

    def save(
        self,
        path: str | Path,
        /,
        *,
        format: ResultFormat = ResultFormat.HDF5,
        overwrite: bool = False,
        export_pol_convention: ExportPolConvention | None = None,
        uvfits_antenna_numbers: UvfitsAntennaNumbers | None = None,
        uvfits_precision: UvfitsPrecision | None = None,
        export_feed_label_order: ExportFeedLabelOrder | None = None,
    ) -> Path:
        """Save the last successful result to one exact final artifact path.

        ``export_pol_convention`` is required for ``ResultFormat.MS`` and
        ``ResultFormat.UVFITS`` and refused for any other format: ``"sum"``
        stores the visibilities as computed (Stokes I = XX + YY) and ``"avg"``
        every correlation multiplied by exactly 2 (Stokes I = (XX + YY) / 2).
        The result itself, and HDF5 and summary JSON files, always hold the
        ``sum`` convention.

        ``export_feed_label_order`` is required for ``ResultFormat.MS`` and
        ``ResultFormat.UVFITS`` when the result's feeds are linear, refused for
        circular feeds and for any other format: ``"x_east"`` writes the feed
        RadioSim calls X as the file's x, ``"x_north"`` its Y (``XX``/``YY``
        and ``XY``/``YX`` swapped, the IAU order).  The result itself, and HDF5
        and summary JSON files, always hold ``x_east``.

        ``uvfits_antenna_numbers`` (``"keep"`` or ``"add_one"``) and
        ``uvfits_precision`` (``"float32"`` or ``"float64"``) are UVFITS export
        choices, refused for any other format; see
        :func:`radiosim.io.uvfits.write_uvfits` for when each is required.
        """
        from radiosim.core.result import ResultUnavailableError
        from radiosim.io.atomic_paths import require_nameable_target
        from radiosim.io.result_format import (
            normalize_result_path,
            require_result_format,
        )

        # Under a job, saving is a cooperative phase: a cancel requested before
        # this point stops here, before anything is written, and one requested
        # during the write lets the atomic write finish.
        from radiosim.jobs.hooks import active_job

        job = active_job()
        if job is not None:
            job.set_phase("saving", cooperative=True)

        if self._result is None:
            raise ResultUnavailableError(
                "no successfully published SimulationResult is available to save"
            )
        typed_format = require_result_format(format)
        if typed_format not in (ResultFormat.MS, ResultFormat.UVFITS):
            for name, value in (
                ("export_pol_convention", export_pol_convention),
                ("export_feed_label_order", export_feed_label_order),
            ):
                if value is not None:
                    raise ValueError(
                        f"{name} applies to the ms and uvfits result "
                        f"formats only, not {typed_format.value}"
                    )
        if typed_format is not ResultFormat.UVFITS and (
            uvfits_antenna_numbers is not None or uvfits_precision is not None
        ):
            raise ValueError(
                "uvfits_antenna_numbers and uvfits_precision apply to the "
                f"uvfits result format only, not {typed_format.value}"
            )
        final = normalize_result_path(path, typed_format)
        require_nameable_target(final, directory=typed_format is ResultFormat.MS)
        if job is not None and job.record.output_path is None:
            # ``radiosim simulate``: the result file is the run's output.  A
            # workflow run already named its run directory.
            job.set_output_path(final)
        if typed_format is ResultFormat.HDF5:
            from radiosim.io.hdf5 import write_result_hdf5

            return write_result_hdf5(self._result, final, overwrite=overwrite)
        if typed_format is ResultFormat.SUMMARY_JSON:
            from radiosim.io.summary_json import write_result_summary_json

            return write_result_summary_json(self._result, final, overwrite=overwrite)
        if typed_format is ResultFormat.MS:
            from radiosim.io.measurement_set import write_measurement_set

            return write_measurement_set(
                self._result,
                final,
                overwrite=overwrite,
                export_pol_convention=export_pol_convention,
                export_feed_label_order=export_feed_label_order,
            )
        if typed_format is ResultFormat.UVFITS:
            from radiosim.io.standard_visibility import UvfitsFixedMountWarning
            from radiosim.io.uvfits import UvfitsAntennaNumberWarning, write_uvfits

            choices: dict[str, Any] = {
                "overwrite": overwrite,
                "export_pol_convention": export_pol_convention,
                "export_feed_label_order": export_feed_label_order,
                "uvfits_antenna_numbers": uvfits_antenna_numbers,
                "uvfits_precision": uvfits_precision,
            }
            if ResultFormat.UVFITS not in self._checked_result_formats:
                return write_uvfits(self._result, final, **choices)
            # check_result_format already gave the antenna-number and
            # fixed-mount warnings for this run.  Python's own
            # once-per-location rule cannot be relied on: pyuvdata and Astropy
            # enter warnings.catch_warnings, which resets it, and the writer's
            # copy was printed a second time.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UvfitsAntennaNumberWarning)
                warnings.simplefilter("ignore", UvfitsFixedMountWarning)
                return write_uvfits(self._result, final, **choices)
        raise AssertionError("unreachable ResultFormat dispatch")

    def check_result_format(
        self,
        format: ResultFormat,
        *,
        export_pol_convention: ExportPolConvention | None = None,
        uvfits_antenna_numbers: UvfitsAntennaNumbers | None = None,
        uvfits_precision: UvfitsPrecision | None = None,
        export_feed_label_order: ExportFeedLabelOrder | None = None,
    ) -> None:
        """Refuse a result format this run's result could not be saved in.

        Call it before :meth:`run`, so that a refusal which needs no
        visibilities costs no computation.  It resolves the instrument
        (retained for the run), checks the format's dependencies, and applies
        the writer's own rules to the instrument and the frequency axis.  For
        Measurement Set and UVFITS it also resolves the beam assignments
        (without opening a beam file) and applies the feed-metadata rule (a
        ``receptors.frame`` ``ludwig3`` boresight moved by a pointing offset is
        refused); a UVFITS run that writes an antenna ``fixed`` gives its
        :class:`~radiosim.io.standard_visibility.UvfitsFixedMountWarning`
        here, and :meth:`save` does not repeat it.  Refusals that depend on
        the computed visibilities still come from :meth:`save`.  An output
        precision of ``float128`` (the ``extended`` preset, a ``complex256``
        result) is refused here for every format but ``summary_json``.

        Parameters
        ----------
        format : ResultFormat
            The format a later :meth:`save` will use.
        export_pol_convention
            The Measurement Set or UVFITS convention a later :meth:`save` will
            state; refused here, by name, when missing for either format.
        export_feed_label_order
            The linear-feed label order a later :meth:`save` will state;
            refused here, by name, when missing for either format and linear
            output feeds, or when stated for circular ones.
        uvfits_antenna_numbers, uvfits_precision
            The UVFITS export choices a later :meth:`save` will state.  A
            missing required choice is refused here, by name: the antenna
            numbering when the numbers include 0, the precision when the
            configured output precision is ``float64`` (a ``complex128``
            result).

        Raises
        ------
        radiosim.io.result_errors.UnrepresentableResultDtypeError
            The format cannot store the configured output precision.
        radiosim.io.result_errors.FormatRepresentationError
            The format cannot hold this instrument or frequency axis.
        radiosim.io.result_errors.OptionalResultDependencyError
            A package the format's writer needs is missing.
        """
        from radiosim.io.result_format import (
            planned_result_dtype,
            require_result_dependencies,
            require_result_format,
            require_result_representation,
        )

        typed_format = require_result_format(format)
        require_result_dependencies(typed_format)
        self._ensure_instrument_state()
        self._ensure_receptor_set()
        assert self._receptor_set is not None
        beam_assignments: object = None
        if typed_format in (ResultFormat.MS, ResultFormat.UVFITS):
            # Pure: resolves the assignments without opening a beam file.
            self._ensure_beam_assignments()
            beam_assignments = self._beam_assignments
        require_result_representation(
            typed_format,
            frequencies_hz=self._resolved.frequency.channel_frequencies_hz,
            channel_widths_hz=self._resolved.frequency.channel_widths_hz,
            instrument=self.instrument,
            result_dtype=planned_result_dtype(self._resolved.execution.precision),
            export_pol_convention=export_pol_convention,
            uvfits_antenna_numbers=uvfits_antenna_numbers,
            uvfits_precision=uvfits_precision,
            export_feed_label_order=export_feed_label_order,
            output_basis=self._receptor_set.output_basis,
            receptors=self._receptor_set,
            beam_assignments=beam_assignments,
        )
        # Rebound, never mutated: the class default is shared.
        self._checked_result_formats = self._checked_result_formats | {typed_format}

    def get_memory_estimate(self) -> dict[str, Any]:
        """
        Estimate memory requirements for the simulation.

        For direct RIME, the strategy sizes each array at the dtype the run's
        precision gives its role, so ``precision_factor`` is ``1.0``.

        For m-mode, returns the strategy's seven-component scheduled host
        estimate and logical/scheduled dimensions. That estimator uses
        float64/complex128 internally, so output precision does not rescale it.
        The working-memory budget describes the helper's schedule; the current
        production solver does not use that schedule, so this is not a bound
        on the run's actual peak memory.

        Returns
        -------
        dict
            Memory estimates with human-readable sizes, including:

            - total_bytes: Total estimated bytes
            - total_human: Human-readable size
            - precision_factor: Always 1.0; the strategy sizes each array
              at the run's dtypes itself

        Examples
        --------
        .. code-block:: python

            sim = Simulator.from_yaml("config.yaml")
            sim.setup()
            mem = sim.get_memory_estimate()
            print(f"Estimated memory: {mem['total_human']}")
        """
        if not self._is_setup:
            self.setup()

        solver = self._simulator
        frequencies = self._frequencies_hz
        if solver is None or frequencies is None:
            raise RuntimeError("Simulation setup did not publish complete solver state")

        if self._resolved.execution.simulator == "mmode":
            from radiosim.simulator.mmode import MModeSimulator

            dimensions = self._resolved.execution.mmode
            assert dimensions is not None
            # A narrowing for the type checker only: an ``assert isinstance``
            # here would make a stand-in strategy fail or pass with ``-O``.
            mmode_solver = cast(MModeSimulator, solver)
            estimate = mmode_solver.get_memory_estimate(
                n_antennas=len(self.antennas),
                n_baselines=len(self.baselines),
                n_frequencies=len(frequencies),
                lmax=dimensions.lmax,
                mmax=dimensions.mmax,
                quadrature_nside=dimensions.quadrature_nside,
                working_memory_bytes=dimensions.working_memory_bytes,
                sidereal_samples=len(self._resolved.observation.time_grid),
            )
            return {
                **estimate.as_mapping(),
                "total_bytes": estimate.total_bytes,
                "total_human": _format_memory_bytes(estimate.total_bytes),
                "precision_factor": 1.0,
            }

        from radiosim.core.source_bucketing import production_kernel_source_count

        backend = self._backend
        if backend is None:
            raise RuntimeError("Simulation setup did not publish a backend")
        # The solvers' own scheduling rules, not a copy of them: the source
        # count padded by the backend's production rule, and the blocks and leaf
        # pair target the backend forms (4096 triples on NumPy). The count is the
        # whole sky: the solver pads only the visible sources and may then batch
        # more cells together, so with a horizon cut the estimate is not a bound.
        logical_n_sources = self._solved_sky_element_count()
        estimate = solver.get_memory_estimate(
            n_antennas=len(self.antennas),
            n_baselines=len(self.baselines),
            n_sources=logical_n_sources,
            n_frequencies=len(frequencies),
            n_times=len(self._resolved.observation.time_grid),
            kernel_n_sources=production_kernel_source_count(logical_n_sources, backend),
            backend=backend,
            precision=backend.precision,
        )
        # The strategy already sized every array at the run's dtypes.
        estimate["precision_factor"] = 1.0
        return estimate

    @override
    def __repr__(self) -> str:
        """String representation of Simulator."""
        status = "configured" if self._result is None else "completed"
        backend = self._backend.name if self._backend else self._backend_name
        return f"<Simulator v{self.version} [{status}] backend={backend}>"
