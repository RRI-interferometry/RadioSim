"""Resolved CLI error rendering, validation summaries, and output workflow."""

from __future__ import annotations

import logging
import os
import re
import stat
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import click

from radiosim.core.precision import PrecisionConfig
from radiosim.io.atomic_paths import (
    capture_directory_identity,
    create_sibling_temporary_directory,
    exchange_directories,
    fsync_directory,
    inspect_output_path,
    open_parent_directory,
    publish_directory_no_clobber,
    remove_directory_by_identity,
    require_nameable_target,
    require_writable_location,
    temporary_sibling_shape,
)
from radiosim.io.config_resolution import ConfigResolutionError
from radiosim.io.result_errors import (
    AtomicWriteError,
    OutputCollisionError,
    OverwriteRefusedError,
    PartialCleanupError,
    ResultIOError,
    UnsafeOutputDirectoryError,
)
from radiosim.io.result_format import (
    ResultFormat,
    export_choice_arguments,
    normalize_result_path,
    planned_result_dtype,
    require_result_dependencies,
    require_result_representation,
)
from radiosim.io.workflow_artifacts import (
    validate_owned_run_directory,
    write_resolved_config_artifact,
    write_workflow_manifest,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from radiosim.api.simulator import PreflightReport, Simulator
    from radiosim.core.instrument import ResolvedInstrument
    from radiosim.core.runtime_config import (
        ConfigurationProvenance,
        ResolvedConfiguration,
        ResolvedSimulationConfig,
    )
    from radiosim.io.config import CliWorkflowConfig


logger = logging.getLogger(__name__)

_ERROR_LABELS = {
    "ConfigSourceError": "source",
    "ConfigParseError": "parse",
    "ConfigSchemaError": "schema",
    "ConfigOverrideError": "override",
    "ConfigSemanticError": "semantic",
    "UnsupportedConfigError": "unsupported feature",
    "ConfigPathError": "path",
    "ConfigResolutionError": "resolution",
}


class WorkflowOutputError(RuntimeError):
    """A requested CLI result workflow violates the orchestration contract."""


class NonInteractivePromptError(WorkflowOutputError):
    """Prompt collision policy was requested without an interactive TTY."""


@dataclass(frozen=True, slots=True)
class _ReplacementDirectoryIdentity:
    """Exact directory identity and content contract approved for replacement."""

    st_dev: int
    st_ino: int
    file_type: int
    content_contract: str


@dataclass(frozen=True, slots=True)
class WorkflowExecutionPlan:
    """Read-only preflight decision consumed only after simulation succeeds."""

    enabled: bool
    declined: bool
    target: Path | None
    publish_mode: str | None
    _replacement_identity: _ReplacementDirectoryIdentity | None = None

    def validate_for_execution(self) -> None:
        """Reject internally inconsistent plans before workflow mutation."""
        if self.publish_mode == "exchange":
            if type(self._replacement_identity) is not _ReplacementDirectoryIdentity:
                raise WorkflowOutputError(
                    "workflow exchange plan lacks a valid replacement identity"
                )
        elif self._replacement_identity is not None:
            raise WorkflowOutputError(
                "workflow non-exchange plan unexpectedly contains a "
                "replacement identity"
            )

    def revalidate_replacement(self, path: Path, *, phase: str) -> None:
        """Revalidate the private replacement identity without exposing it."""
        identity = self._replacement_identity
        if type(identity) is not _ReplacementDirectoryIdentity:
            raise WorkflowOutputError(
                "workflow exchange plan lacks a valid replacement identity"
            )
        _revalidate_replacement_directory(path, identity, phase=phase)

    def remove_replacement(self, path: Path, parent_fd: int) -> None:
        """Remove the exchange residual through its captured identity only."""
        identity = self._replacement_identity
        if type(identity) is not _ReplacementDirectoryIdentity:
            raise WorkflowOutputError(
                "workflow exchange plan lacks a valid replacement identity"
            )
        remove_directory_by_identity(
            path,
            parent_fd,
            expected_st_dev=identity.st_dev,
            expected_st_ino=identity.st_ino,
            expected_file_type=identity.file_type,
        )


def _note_job_error(error: BaseException | str) -> None:
    """Give the active job (if any) the error its record reports on failure."""
    from radiosim.jobs.hooks import active_job

    job = active_job()
    if job is not None:
        job.note_error(error)


def render_workflow_error(error: RuntimeError, *, command: str) -> None:
    """Render one typed workflow failure without traceback."""
    _note_job_error(error)
    click.echo(f"Workflow failed for {command} — {error}")


def render_configuration_error(
    error: ConfigResolutionError,
    *,
    command: str,
) -> None:
    """Render every production issue in stable resolver order."""
    category = _ERROR_LABELS.get(type(error).__name__, "resolution")
    lines = [
        f"Configuration invalid for {command} ({category}) — "
        f"{len(error.issues)} issue(s)"
    ]
    lines.extend(
        f"  [{index}] {issue.render()}" for index, issue in enumerate(error.issues, 1)
    )
    _note_job_error("\n".join(lines))
    for line in lines:
        click.echo(line)


def _precision_summary(config: PrecisionConfig) -> str:
    for name in ("single", "mixed", "double", "extended"):
        if config == getattr(PrecisionConfig, name)():
            return name
    return (
        f"custom (default={config.default}, accumulation={config.accumulation}, "
        f"output={config.output})"
    )


def _format_hz(value: float) -> str:
    return format(value, ".15g")


def render_resolved_summary(
    bundle: ResolvedConfiguration,
    report: PreflightReport,
) -> None:
    """Print what ``validate`` checked and what a run still reads.

    The headline claims only what ran: the document passed the data-free
    checks listed under "Checked".  The "Not checked" list names what setup
    still builds or loads and can still reject, so a reader can tell
    "well-formed and passes these checks" from "this run will succeed".
    """
    source = bundle.provenance.source
    frequencies = bundle.runtime.frequency.channel_frequencies_hz
    scientific_paths = sum(
        not key.startswith(("workflow.", "configuration_source."))
        for key in bundle.provenance.path_resolutions
    )
    click.echo(
        "Configuration is valid as a document: it passed the data-free checks "
        "listed below"
    )
    click.echo(f"  Source: {source.label}")
    click.echo(f"  Resolved config path: {source.config_path}")
    click.echo(f"  Document base: {source.document_base}")
    click.echo(f"  Backend strategy: {bundle.runtime.execution.backend_strategy}")
    click.echo(f"  Precision: {_precision_summary(bundle.runtime.execution.precision)}")
    click.echo(f"  Frequency channels: {len(frequencies)}")
    click.echo(f"  Frequency minimum (Hz): {_format_hz(min(frequencies))}")
    click.echo(f"  Frequency maximum (Hz): {_format_hz(max(frequencies))}")
    click.echo(f"  Scientific input paths: {scientific_paths}")
    click.echo("  Checked: schema and cross-field rules")
    for item in (*report.checked, "workflow output settings"):
        click.echo(f"  Checked: {item}")
    click.echo("  Not checked (needs data or the run environment):")
    for item in (*report.unchecked, *report.deferred, *report.withheld):
        click.echo(f"    - {item}")
    click.echo("  A run can still fail on what was not checked.")


def render_preflight_failures(
    failures: Sequence[tuple[str, Exception]],
    *,
    command: str,
    withheld: Sequence[str] = (),
    deferred: Sequence[str] = (),
) -> None:
    """Render every setup-check rejection, each under the stage that raised it.

    A typed configuration error contributes each of its issues; any other
    error contributes its own message, which is the message a run prints.
    ``withheld`` names the data-free checks a failure kept from running, and
    ``deferred`` those that wait for an instrument source only setup reads,
    so a fix can surface further rejections only where the output says so.
    """
    lines: list[str] = []
    for stage, error in failures:
        if isinstance(error, ConfigResolutionError):
            lines.extend(issue.render() for issue in error.issues)
        else:
            lines.append(f"{stage} ({type(error).__name__}): {error}")
    click.echo(
        f"Configuration invalid for {command} (setup check) — {len(lines)} issue(s)"
    )
    for index, line in enumerate(lines, 1):
        click.echo(f"  [{index}] {line}")
    for heading, items in (
        ("Not checked because a step they need failed:", withheld),
        ("Not checked because setup reads the instrument source:", deferred),
    ):
        if items:
            click.echo(f"  {heading}")
            for item in items:
                click.echo(f"    - {item}")


def _safe_fragment(value: str) -> str:
    fragment = re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip("-.")
    return fragment or "simulation"


def deterministic_run_subdir(runtime: ResolvedSimulationConfig) -> str:
    """Derive one safe stable run name from resolved scientific state."""
    frequencies = runtime.frequency.channel_frequencies_hz
    start = _safe_fragment(runtime.observation.start_time_iso)
    source = runtime.instrument.source
    telescope = _safe_fragment(
        source.name
        if source.kind == "known_telescope"
        else (source.telescope_name or "simulation")
    )
    return (
        f"{telescope}_{_format_hz(frequencies[0])}-"
        f"{_format_hz(frequencies[-1])}Hz_{len(frequencies)}channels_"
        f"{start}_{_format_hz(runtime.observation.duration_seconds)}s"
    )


def _artifact_mapping(
    runtime: ResolvedSimulationConfig,
    workflow: CliWorkflowConfig,
    provenance: ConfigurationProvenance,
) -> dict[str, Any]:
    """Create a newly owned YAML-safe reproducibility artifact."""
    return {
        "schema_version": 1,
        "scientific_runtime": runtime.to_json_safe(),
        "workflow": workflow.model_dump(mode="json"),
        "provenance": provenance.to_json_safe(),
    }


def _path_status(path: Path) -> os.stat_result | None:
    return inspect_output_path(path)


def _validate_target_ancestors(path: Path) -> None:
    current = Path(path.anchor)
    for component in path.parts[1:-1]:
        current = current / component
        status = _path_status(current)
        if status is None:
            continue
        if stat.S_ISLNK(status.st_mode) or not stat.S_ISDIR(status.st_mode):
            raise UnsafeOutputDirectoryError(
                f"workflow output ancestor is unsafe: {current}"
            )


def _is_empty_directory(path: Path) -> bool:
    status = _path_status(path)
    if status is None:
        return False
    if stat.S_ISLNK(status.st_mode) or not stat.S_ISDIR(status.st_mode):
        return False
    try:
        return next(path.iterdir(), None) is None
    except OSError as exc:
        raise UnsafeOutputDirectoryError(
            f"could not inspect workflow output directory: {path}"
        ) from exc


def _replacement_identity(
    path: Path,
    status: os.stat_result,
    *,
    content_contract: str,
) -> _ReplacementDirectoryIdentity:
    if stat.S_ISLNK(status.st_mode) or not stat.S_ISDIR(status.st_mode):
        raise UnsafeOutputDirectoryError(
            f"workflow replacement target is not a safe directory: {path}"
        )
    if content_contract not in {"empty", "owned"}:
        raise WorkflowOutputError(
            f"unknown workflow replacement content contract: {content_contract}"
        )
    return _ReplacementDirectoryIdentity(
        st_dev=status.st_dev,
        st_ino=status.st_ino,
        file_type=stat.S_IFMT(status.st_mode),
        content_contract=content_contract,
    )


def _require_replacement_identity(
    path: Path,
    expected: _ReplacementDirectoryIdentity,
    *,
    phase: str,
) -> os.stat_result:
    status = _path_status(path)
    if status is None:
        raise OutputCollisionError(
            f"workflow replacement target disappeared {phase}: {path}"
        )
    if stat.S_ISLNK(status.st_mode) or not stat.S_ISDIR(status.st_mode):
        raise OutputCollisionError(
            f"workflow replacement target changed kind {phase}: {path}"
        )
    observed = (
        status.st_dev,
        status.st_ino,
        stat.S_IFMT(status.st_mode),
    )
    authorized = (
        expected.st_dev,
        expected.st_ino,
        expected.file_type,
    )
    if observed != authorized:
        raise OutputCollisionError(
            f"workflow replacement target changed identity {phase}: {path}"
        )
    return status


def _revalidate_replacement_directory(
    path: Path,
    expected: _ReplacementDirectoryIdentity,
    *,
    phase: str,
) -> None:
    _ = _require_replacement_identity(path, expected, phase=phase)
    if expected.content_contract == "empty":
        if not _is_empty_directory(path):
            raise UnsafeOutputDirectoryError(
                f"workflow replacement target is no longer empty {phase}: {path}"
            )
    elif expected.content_contract == "owned":
        _ = validate_owned_run_directory(path)
    else:
        raise WorkflowOutputError(
            "workflow replacement identity has an invalid content contract"
        )
    _ = _require_replacement_identity(path, expected, phase=phase)


def _fsync_published_parent_or_note(
    parent_fd: int,
    error: PartialCleanupError,
) -> None:
    try:
        fsync_directory(parent_fd)
    except Exception as sync_error:
        error.add_note(f"published parent fsync failure: {sync_error!r}")


def _validate_format_preflight(workflow: CliWorkflowConfig) -> None:
    if not workflow.save_results:
        return
    result_format = workflow.result_format
    if type(result_format) is not ResultFormat:
        raise TypeError("workflow.result_format must resolve to ResultFormat")
    # The output precision each format can store is checked with the
    # writer's other rules, by ``require_result_representation`` in
    # ``check_workflow_document``.
    require_result_dependencies(result_format)


def _validate_plot_preflight(workflow: CliWorkflowConfig) -> None:
    """Reject an unrenderable plot request before any directory or run work."""
    if not workflow.plot_results:
        return
    from radiosim.visualization.errors import ResultPlotContractError

    if workflow.plotting_backend != "bokeh":
        raise ResultPlotContractError(
            "only the bokeh result renderer is implemented; "
            f"workflow.plotting_backend={workflow.plotting_backend!r}"
        )
    if workflow.visibility_phase_unit not in ("radians", "degrees"):
        raise ResultPlotContractError(
            "workflow.visibility_phase_unit must be 'radians' or 'degrees'; "
            f"received {workflow.visibility_phase_unit!r}"
        )


def _open_published_plots(paths: tuple[Path, ...]) -> None:
    """Open published plots last; a browser failure never unpublishes data."""
    import webbrowser

    from radiosim.visualization.errors import ResultBrowserError

    for path in paths:
        try:
            _ = webbrowser.open(path.as_uri())
        except Exception as exc:
            failure = ResultBrowserError(
                f"published plot could not be opened in a browser: {path}"
            )
            failure.__cause__ = exc
            logger.error(
                f"{type(failure).__name__}: {failure} "
                f"(published output is unaffected; cause {exc!r})"
            )


def _suffix_target(base: Path) -> Path:
    for index in range(1, 1000):
        candidate = base.with_name(f"{base.name}-{index:03d}")
        if _path_status(candidate) is None:
            return candidate
    raise OutputCollisionError(
        f"workflow suffix policy exhausted candidates -001 through -999: {base}"
    )


def check_workflow_document(
    workflow: CliWorkflowConfig,
    *,
    runtime: ResolvedSimulationConfig,
    instrument: ResolvedInstrument | None = None,
) -> list[Exception]:
    """Return every workflow rejection that needs no filesystem state.

    These are the plot request, the result writer's optional dependencies, the
    output precision the chosen format can hold, and the frequency axis (and
    the instrument, where one has been resolved) it can hold.
    ``preflight_cli_workflow`` raises the first of them before any directory
    work, and ``radiosim validate`` reports all of them.  The collision
    outcome and the write permission are left out: they depend on what exists
    under ``output_dir`` when the run starts.
    """
    rejections: list[Exception] = []
    try:
        _validate_plot_preflight(workflow)
    except Exception as error:
        rejections.append(error)
    try:
        _validate_format_preflight(workflow)
    except Exception as error:
        rejections.append(error)
    if workflow.save_results:
        try:
            output_basis: str | None = None
            receptors = None
            beam_assignments: object = None
            if instrument is not None:
                from radiosim.core.receptor import resolve_receptors

                receptors = resolve_receptors(runtime.receptors, instrument)
                output_basis = receptors.output_basis
                beam_assignments = _feed_beam_assignments(
                    workflow.result_format, runtime, instrument
                )
            require_result_representation(
                workflow.result_format,
                frequencies_hz=runtime.frequency.channel_frequencies_hz,
                channel_widths_hz=runtime.frequency.channel_widths_hz,
                instrument=instrument,
                result_dtype=planned_result_dtype(runtime.execution.precision),
                export_pol_convention=workflow.export_pol_convention,
                uvfits_antenna_numbers=workflow.uvfits_antenna_numbers,
                uvfits_precision=workflow.uvfits_precision,
                export_feed_label_order=workflow.export_feed_label_order,
                output_basis=output_basis,
                receptors=receptors,
                beam_assignments=beam_assignments,
            )
        except Exception as error:
            rejections.append(error)
    return rejections


def _feed_beam_assignments(
    result_format: ResultFormat,
    runtime: ResolvedSimulationConfig,
    instrument: ResolvedInstrument,
) -> object:
    """Return the beam assignments the export feed rules need, if resolvable.

    Only Measurement Set and UVFITS write feed metadata.  A beam section that
    does not resolve gives ``None`` and the feed rules are skipped here: setup
    resolves the same assignments and refuses the run before the solver, so
    no run that could reach ``save`` skips them.
    """
    if result_format not in (ResultFormat.MS, ResultFormat.UVFITS):
        return None
    from radiosim.core.beam import resolve_beam_assignments

    try:
        return resolve_beam_assignments(runtime.beams, instrument)
    except Exception:
        return None


def unresolved_instrument_checks(
    workflow: CliWorkflowConfig,
    report: PreflightReport,
) -> PreflightReport:
    """Add the writer's instrument rules to a report whose instrument is unknown.

    These rules did not run: they are listed as deferred (the instrument source
    is a dataset or a network registry, read at setup) or withheld (instrument
    resolution failed), never as checked.  A Measurement Set or UVFITS result
    adds the export feed-metadata rule, which needs each antenna's mount (here
    still in the unread source); UVFITS adds its antenna and telescope-name
    limits and the fixed-mount warning, which needs the mounts too.
    """
    if not (
        workflow.save_results
        and workflow.result_format in (ResultFormat.MS, ResultFormat.UVFITS)
    ):
        return report
    rules = ["export feed metadata (a ludwig3 boresight moved by a pointing offset): "]
    if workflow.result_format is ResultFormat.UVFITS:
        rules.insert(0, "UVFITS antenna and telescope-name limits: ")
        rules.append(
            "the UVFITS fixed-mount warning (an antenna written 'fixed', "
            "which CASA's importer misreads): "
        )
    if report.deferred:
        return replace(
            report,
            deferred=(
                *report.deferred,
                *(rule + "the instrument source is read at setup" for rule in rules),
            ),
        )
    return replace(
        report,
        withheld=(
            *report.withheld,
            *(rule + "instrument resolution failed" for rule in rules),
        ),
    )


def _require_nameable_run(target: Path, workflow: CliWorkflowConfig) -> None:
    """Refuse a run directory or result name the file system cannot hold.

    The run directory is staged beside ``target`` under a longer name, and the
    result is written inside that staging directory through a temporary
    sibling of its own, so each of those names must fit as well.
    """
    require_nameable_target(target, directory=True)
    if workflow.save_results:
        staging = temporary_sibling_shape(target, directory=True)
        require_nameable_target(
            normalize_result_path(
                staging / workflow.result_filename, workflow.result_format
            ),
            directory=workflow.result_format is ResultFormat.MS,
        )


def preflight_cli_workflow(
    workflow: CliWorkflowConfig,
    *,
    runtime: ResolvedSimulationConfig,
) -> WorkflowExecutionPlan:
    """Resolve collision policy and prompt outcome without filesystem mutation."""
    rejections = check_workflow_document(workflow, runtime=runtime)
    if rejections:
        raise rejections[0]
    any_output = workflow.save_results or workflow.plot_results or workflow.save_log
    if not any_output:
        return WorkflowExecutionPlan(False, False, None, None)
    run_subdir = workflow.run_subdir or deterministic_run_subdir(runtime)
    target = Path(os.path.abspath(os.path.normpath(workflow.output_dir / run_subdir)))
    _validate_target_ancestors(target)
    _require_nameable_run(target, workflow)
    require_writable_location(target)
    status = _path_status(target)
    if status is None:
        return WorkflowExecutionPlan(True, False, target, "no_clobber")
    if _is_empty_directory(target):
        identity = _replacement_identity(
            target,
            status,
            content_contract="empty",
        )
        _revalidate_replacement_directory(
            target,
            identity,
            phase="during preflight",
        )
        return WorkflowExecutionPlan(
            True,
            False,
            target,
            "exchange",
            identity,
        )
    if workflow.collision_policy == "suffix":
        suffixed = _suffix_target(target)
        _require_nameable_run(suffixed, workflow)
        return WorkflowExecutionPlan(
            True,
            False,
            suffixed,
            "no_clobber",
        )
    if stat.S_ISLNK(status.st_mode) or not stat.S_ISDIR(status.st_mode):
        raise UnsafeOutputDirectoryError(
            f"workflow output target is not a safe directory: {target}"
        )
    try:
        _ = validate_owned_run_directory(target)
    except UnsafeOutputDirectoryError:
        raise
    identity = _replacement_identity(
        target,
        status,
        content_contract="owned",
    )
    _revalidate_replacement_directory(
        target,
        identity,
        phase="during preflight",
    )
    if workflow.collision_policy == "error":
        raise OverwriteRefusedError(f"owned workflow run already exists: {target}")
    if workflow.collision_policy == "prompt":
        stream = click.get_text_stream("stdin")
        if not stream.isatty():
            raise NonInteractivePromptError(
                f"collision policy prompt requires a TTY for owned run: {target}"
            )
        if not click.confirm(
            f"Replace owned workflow run {target}?",
            default=False,
            show_default=True,
        ):
            return WorkflowExecutionPlan(False, True, target, None)
    return WorkflowExecutionPlan(
        True,
        False,
        target,
        "exchange",
        identity,
    )


def _close_file_handler(handler: logging.FileHandler | None) -> None:
    if handler is None:
        return
    root = logging.getLogger()
    root.removeHandler(handler)
    try:
        handler.flush()
        handler.close()
    except Exception as exc:
        raise AtomicWriteError("workflow file logger failed to flush or close") from exc


def _fsync_staged_tree(staging: Path) -> None:
    for path in sorted(staging.rglob("*"), key=lambda item: item.as_posix()):
        status = path.lstat()
        if stat.S_ISLNK(status.st_mode):
            raise UnsafeOutputDirectoryError(
                f"staged workflow contains a symbolic link: {path}"
            )
        if stat.S_ISREG(status.st_mode):
            descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
        elif not stat.S_ISDIR(status.st_mode):
            raise UnsafeOutputDirectoryError(
                f"staged workflow contains a special file: {path}"
            )
    for directory in sorted(
        (path for path in staging.rglob("*") if path.is_dir()),
        key=lambda item: len(item.parts),
        reverse=True,
    ):
        descriptor = open_parent_directory(directory, create=False)
        try:
            fsync_directory(descriptor)
        finally:
            os.close(descriptor)
    descriptor = open_parent_directory(staging, create=False)
    try:
        fsync_directory(descriptor)
    finally:
        os.close(descriptor)


def run_cli_workflow(
    simulator: Simulator,
    workflow: CliWorkflowConfig,
    *,
    runtime: ResolvedSimulationConfig,
    provenance: ConfigurationProvenance,
    verbose: int = 0,
    plan: WorkflowExecutionPlan | None = None,
) -> tuple[Path, ...]:
    """Build, verify, and atomically publish one complete owned run."""
    execution_plan = plan or preflight_cli_workflow(workflow, runtime=runtime)
    if execution_plan.declined or not execution_plan.enabled:
        return ()
    if execution_plan.target is None or execution_plan.publish_mode is None:
        raise WorkflowOutputError("workflow preflight produced an incomplete plan")
    execution_plan.validate_for_execution()

    from radiosim.utils.logging import (
        print_info,
    )

    target = execution_plan.target
    from radiosim.jobs.hooks import RunCancelled, active_job, check_cancel

    job = active_job()
    if job is not None:
        job.set_output_path(target)
        job.set_phase("staging the run directory", cooperative=True)
    parent_fd: int | None = None
    staging: Path | None = None
    staging_identity: tuple[int, int, int] | None = None
    handler: logging.FileHandler | None = None
    published = False
    artifact_names: list[str] = []
    plot_names: list[str] = []
    try:
        parent_fd = open_parent_directory(target.parent, create=True)
        staging = create_sibling_temporary_directory(target, parent_fd)
        captured_staging = capture_directory_identity(staging, parent_fd)
        staging_identity = (
            captured_staging.st_dev,
            captured_staging.st_ino,
            captured_staging.file_type,
        )
        if workflow.save_log:
            log_path = staging / "simulation.log"
            try:
                handler = logging.FileHandler(log_path, encoding="utf-8", delay=False)
                handler.setLevel(logging.DEBUG if verbose >= 2 else logging.INFO)
                logging.getLogger().addHandler(handler)
            except Exception as exc:
                raise AtomicWriteError(
                    "workflow file logger could not be initialized in staging"
                ) from exc
            artifact_names.append(log_path.name)
            print_info(f"Logging to staged run for: {target / log_path.name}")
        config_path = write_resolved_config_artifact(
            _artifact_mapping(runtime, workflow, provenance),
            staging / "resolved-config.yaml",
        )
        artifact_names.append(config_path.name)
        if workflow.save_results:
            result_path = simulator.save(
                staging / workflow.result_filename,
                format=workflow.result_format,
                overwrite=False,
                **export_choice_arguments(
                    workflow.export_pol_convention,
                    workflow.uvfits_antenna_numbers,
                    workflow.uvfits_precision,
                    workflow.export_feed_label_order,
                ),
            )
            artifact_names.append(result_path.name)
        if workflow.plot_results:
            rendered = simulator.plot(
                plot_type="all",
                output_dir=staging,
                backend=workflow.plotting_backend,
                show=False,
                overwrite=False,
                visibility_phase_unit=workflow.visibility_phase_unit,
            )
            if type(rendered) is not tuple or not rendered:
                raise WorkflowOutputError(
                    "the result renderer declared no staged workflow plot files"
                )
            for candidate in rendered:
                plot_path = Path(candidate)
                if plot_path.parent != staging:
                    raise WorkflowOutputError(
                        "the result renderer wrote outside the staged run "
                        f"directory: {plot_path}"
                    )
                artifact_names.append(plot_path.name)
                plot_names.append(plot_path.name)
        _close_file_handler(handler)
        handler = None
        artifact_paths = tuple(staging / name for name in artifact_names)
        _ = write_workflow_manifest(staging, artifact_paths)
        _fsync_staged_tree(staging)
        # The last cancel point: a cancel requested while the run was staged
        # stops here, and the failure path below removes the staging
        # directory, so the target is never published incomplete.  Once
        # publication starts it completes.
        check_cancel()
        if job is not None:
            job.set_phase("publishing", cooperative=True)
        if execution_plan.publish_mode == "no_clobber":
            publish_directory_no_clobber(staging, target, parent_fd)
            staging = None
        elif execution_plan.publish_mode == "exchange":
            execution_plan.revalidate_replacement(
                target,
                phase="before exchange",
            )
            exchange_directories(staging, target, parent_fd)
            published = True
            old_run = staging
            try:
                execution_plan.revalidate_replacement(
                    old_run,
                    phase="after exchange",
                )
            except Exception as exc:
                residual_error = PartialCleanupError(old_run)
                _fsync_published_parent_or_note(parent_fd, residual_error)
                staging = None
                raise residual_error from exc
            try:
                execution_plan.remove_replacement(old_run, parent_fd)
            except Exception as exc:
                residual_error = PartialCleanupError(old_run)
                _fsync_published_parent_or_note(parent_fd, residual_error)
                staging = None
                raise residual_error from exc
            staging = None
        else:
            raise WorkflowOutputError(
                f"unknown workflow publication mode: {execution_plan.publish_mode}"
            )
        published = True
        fsync_directory(parent_fd)
        final_names = ["manifest.json", *artifact_names]
        final_paths = tuple(target / name for name in final_names)
        if plot_names and workflow.open_plots_in_browser:
            _open_published_plots(tuple(target / name for name in plot_names))
        return final_paths
    except PartialCleanupError:
        raise
    except Exception as exc:
        try:
            _close_file_handler(handler)
        except Exception as close_error:
            exc.add_note(f"logger cleanup failure: {close_error!r}")
        if staging is not None and staging_identity is not None:
            assert parent_fd is not None
            try:
                remove_directory_by_identity(
                    staging,
                    parent_fd,
                    expected_st_dev=staging_identity[0],
                    expected_st_ino=staging_identity[1],
                    expected_file_type=staging_identity[2],
                )
            except Exception as cleanup_error:
                if _path_status(staging) is not None:
                    error = PartialCleanupError(staging)
                    error.add_note(f"cleanup failure: {cleanup_error!r}")
                    raise error from exc
        if isinstance(exc, (ResultIOError, WorkflowOutputError, RunCancelled)):
            raise
        if published:
            raise AtomicWriteError(
                f"workflow run published with a post-publication error: {target}"
            ) from exc
        raise AtomicWriteError(
            f"workflow transaction failed before publication: {target}"
        ) from exc
    finally:
        if parent_fd is not None:
            os.close(parent_fd)


__all__ = [
    "deterministic_run_subdir",
    "NonInteractivePromptError",
    "check_workflow_document",
    "preflight_cli_workflow",
    "render_configuration_error",
    "render_preflight_failures",
    "render_resolved_summary",
    "render_workflow_error",
    "run_cli_workflow",
    "unresolved_instrument_checks",
    "WorkflowExecutionPlan",
    "WorkflowOutputError",
]
