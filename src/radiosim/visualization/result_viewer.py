"""A self-contained HTML page for one finished RadioSim result.

The viewer reads a result HDF5 file, or a staged run directory whose manifest
names one, and writes a single HTML file that works offline: BokehJS is
inlined, no CDN or other external resource is referenced, and the matplotlib
sky-model figures are embedded as PNG data URIs.

The viewer reads; it never writes into the run directory, never recomputes the
visibility cube and never builds a new result.  The existing result renderers
of :mod:`radiosim.visualization.bokeh_plots` are reused unchanged.  Anything the
page cannot draw from what it was given is omitted with a stated reason, never
drawn from a guess; any reduction of what is embedded is labelled on the page.

The observability plan and the sky-model plots need the instrument, the beams
and the sky model, which a result file does not hold.  They are drawn only under
the ``rebuild_inputs`` context, which re-resolves the input document stored in
the result's configuration provenance, runs :meth:`Simulator.setup` (no solve)
and draws nothing unless the rebuilt resolved configuration equals the stored
one exactly.
"""

from __future__ import annotations

import base64
import html
import io
import json
import math
import os
import webbrowser
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal, cast

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from bokeh.models import UIElement

    from radiosim.core.result import LoadedSimulationResult

__all__ = [
    "VIEWER_CONTEXTS",
    "ResultView",
    "ResultViewerContextError",
    "ResultViewerError",
    "ResultViewerInputError",
    "ResultViewerOutputError",
    "ViewSection",
    "ViewerContext",
    "ViewerLimits",
    "ViewerSource",
    "build_result_view",
    "render_result_view",
    "resolve_viewer_source",
    "write_result_view",
]

ViewerContext = Literal["result_only", "rebuild_inputs"]

#: The two accepted readings of what the page may draw beyond the result file.
VIEWER_CONTEXTS: Final[tuple[str, ...]] = ("result_only", "rebuild_inputs")

#: The schema literal of a staged run directory's manifest.
_RUN_MANIFEST = "manifest.json"
_RUN_RESOLVED_CONFIG = "resolved-config.yaml"


class ResultViewerError(Exception):
    """Base class of every result viewer refusal."""


class ResultViewerInputError(ResultViewerError):
    """The viewer source is not a viewable result file or run directory."""


class ResultViewerContextError(ResultViewerError):
    """A viewer choice is missing, malformed or contradicts the result."""


class ResultViewerOutputError(ResultViewerError):
    """The page target is unsafe (inside the run directory, or exists)."""


@dataclass(frozen=True, slots=True)
class ViewerLimits:
    """Size limits of what one page embeds; both are printed on the page.

    Attributes
    ----------
    max_explorer_values
        Largest number of complex visibilities (all four correlations counted)
        the selection explorer embeds.  A larger cube is reduced by a regular
        stride per axis, stated on the page.
    max_renderer_baselines
        Largest baseline count for which the existing result renderers (two
        figures per baseline) are embedded.  Above it they are omitted with the
        counts; they are never fed a subset of the result.
    """

    max_explorer_values: int = 500_000
    max_renderer_baselines: int = 32

    def __post_init__(self) -> None:
        for name in ("max_explorer_values", "max_renderer_baselines"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ResultViewerContextError(
                    f"{name} must be a positive integer; received {value!r}"
                )
        if self.max_explorer_values < 4:
            raise ResultViewerContextError(
                "max_explorer_values must hold at least the four correlations "
                "of one sample"
            )


@dataclass(frozen=True, slots=True)
class ViewerSource:
    """Where the result came from.

    ``kind`` is ``hdf5_file`` or ``run_directory``.  A run directory's manifest
    was verified (every artifact re-hashed) before the result was read.
    """

    kind: Literal["hdf5_file", "run_directory"]
    result_path: Path
    run_directory: Path | None
    manifest_artifacts: tuple[tuple[str, str, str], ...]


@dataclass(frozen=True, slots=True)
class ViewSection:
    """One section of the page.

    ``body_html`` is already escaped HTML.  ``roots`` are Bokeh models drawn
    after the body, in order.  A section with ``omitted_reason`` draws nothing
    else and states the reason.
    """

    key: str
    title: str
    body_html: str = ""
    roots: tuple[UIElement, ...] = ()
    omitted_reason: str | None = None
    figure_heights: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class ResultView:
    """A built page: the result it was built from and its sections."""

    source: ViewerSource
    result: LoadedSimulationResult
    context: ViewerContext
    limits: ViewerLimits
    sections: tuple[ViewSection, ...]
    explorer_indices: Mapping[str, NDArray[np.intp]] = field(
        default_factory=lambda: dict[str, NDArray[np.intp]]()
    )

    def section(self, key: str) -> ViewSection:
        """Return the section with ``key``."""
        for candidate in self.sections:
            if candidate.key == key:
                return candidate
        raise KeyError(key)


# ---------------------------------------------------------------------------
# Input
# ---------------------------------------------------------------------------


def resolve_viewer_source(path: str | Path) -> ViewerSource:
    """Identify the result behind ``path`` without reading the cube.

    A regular ``.h5`` file is read as it is.  A directory must be a staged run
    directory: its manifest is verified, and its ``resolved-config.yaml`` names
    the result file and format.  Only the HDF5 format holds the whole result
    record; the other formats are refused with the reason.
    """
    from radiosim.io.result_errors import UnsafeOutputDirectoryError

    candidate = Path(path).expanduser()
    if candidate.is_symlink():
        raise ResultViewerInputError(f"viewer source is a symbolic link: {candidate}")
    if candidate.is_file():
        if candidate.suffix != ".h5":
            raise ResultViewerInputError(
                f"viewer source {candidate} is not a result HDF5 file (.h5); "
                "summary JSON holds no cube, and UVFITS and Measurement Set "
                "files hold neither the solver, backend, noise nor m-mode gate "
                "records"
            )
        return ViewerSource(
            kind="hdf5_file",
            result_path=candidate.resolve(),
            run_directory=None,
            manifest_artifacts=(),
        )
    if not candidate.is_dir():
        raise ResultViewerInputError(f"viewer source does not exist: {candidate}")

    from radiosim.io.workflow_artifacts import validate_owned_run_directory

    run = candidate.resolve()
    if not (run / _RUN_MANIFEST).is_file():
        raise ResultViewerInputError(
            f"directory {run} is not a staged run directory: it has no {_RUN_MANIFEST}"
        )
    try:
        manifest = validate_owned_run_directory(run)
    except UnsafeOutputDirectoryError as exc:
        raise ResultViewerInputError(
            f"run directory {run} failed manifest verification: {exc}"
        ) from exc
    workflow = _run_workflow_block(run)
    if workflow.get("save_results") is not True:
        raise ResultViewerInputError(
            f"run directory {run} holds no result: its workflow had save_results false"
        )
    result_format = workflow.get("result_format")
    result_filename = workflow.get("result_filename")
    if type(result_format) is not str or type(result_filename) is not str:
        raise ResultViewerInputError(
            f"run directory {run}: {_RUN_RESOLVED_CONFIG} names no result "
            "file and format"
        )
    from radiosim.io.result_format import ResultFormat, normalize_result_path

    try:
        typed_format = ResultFormat(result_format)
    except ValueError as exc:
        raise ResultViewerInputError(
            f"run directory {run}: unknown result format {result_format!r}"
        ) from exc
    if typed_format is not ResultFormat.HDF5:
        raise ResultViewerInputError(
            f"run directory {run} saved its result as {result_format!r}; the "
            "viewer reads only hdf5, the one format holding the whole result "
            "record (summary JSON holds no cube; UVFITS and Measurement Set "
            "hold neither the solver, backend, noise nor m-mode gate records)"
        )
    result_path = normalize_result_path(run / result_filename, typed_format)
    owned = {path_text for path_text, _kind, _digest in manifest.artifacts}
    if result_path.name not in owned:
        raise ResultViewerInputError(
            f"run directory {run}: its manifest does not list the result file "
            f"{result_path.name}"
        )
    return ViewerSource(
        kind="run_directory",
        result_path=result_path,
        run_directory=run,
        manifest_artifacts=manifest.artifacts,
    )


def _run_workflow_block(run: Path) -> Mapping[str, object]:
    from radiosim.io.yaml_loader import safe_load

    try:
        document = safe_load((run / _RUN_RESOLVED_CONFIG).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError) as exc:
        raise ResultViewerInputError(
            f"run directory {run}: {_RUN_RESOLVED_CONFIG} could not be read: {exc}"
        ) from exc
    if not isinstance(document, Mapping):
        raise ResultViewerInputError(
            f"run directory {run}: {_RUN_RESOLVED_CONFIG} is not a mapping"
        )
    workflow = cast(Mapping[str, object], document).get("workflow")
    if not isinstance(workflow, Mapping):
        raise ResultViewerInputError(
            f"run directory {run}: {_RUN_RESOLVED_CONFIG} has no workflow block"
        )
    return cast(Mapping[str, object], workflow)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _plain(value: object) -> Any:
    """Return ``value`` as plain JSON-shaped Python (dicts, lists, scalars)."""
    if isinstance(value, Mapping):
        return {
            str(key): _plain(item)
            for key, item in cast(Mapping[object, object], value).items()
        }
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in cast(Sequence[object], value)]
    if isinstance(value, (np.ndarray, np.generic)):
        converted: object = np.asarray(cast(object, value)).tolist()
        return _plain(converted)
    return value


def _number(value: object) -> str:
    """Format a number exactly: the shortest text that reads back the same."""
    if isinstance(value, (np.integer, np.floating)):
        value = cast(object, np.asarray(cast(object, value)).item())
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return repr(value)
    return str(value)


def _cell(value: object) -> str:
    if value is None:
        return "<span class='none'>none</span>"
    if isinstance(value, (bool, int, float, np.integer, np.floating)):
        return f"<code>{html.escape(_number(cast(object, value)))}</code>"
    if isinstance(value, (Mapping, list, tuple)):
        text = json.dumps(_plain(cast(object, value)), sort_keys=True, allow_nan=True)
        return f"<code>{html.escape(text)}</code>"
    return html.escape(str(value))


def _table(rows: Sequence[tuple[str, object]], *, data_key: str = "") -> str:
    body = "".join(
        f"<tr data-field='{html.escape(name)}'><th>{html.escape(name)}</th>"
        f"<td>{_cell(value)}</td></tr>"
        for name, value in rows
    )
    attribute = f" data-table='{html.escape(data_key)}'" if data_key else ""
    return f"<table class='kv'{attribute}>{body}</table>"


def _details(summary: str, payload: object) -> str:
    text = json.dumps(_plain(payload), indent=2, sort_keys=True, allow_nan=True)
    return (
        f"<details><summary>{html.escape(summary)}</summary>"
        f"<pre>{html.escape(text)}</pre></details>"
    )


def _note(text: str) -> str:
    return f"<p class='note'>{html.escape(text)}</p>"


def _baseline_pairs(result: LoadedSimulationResult) -> tuple[tuple[int, int], ...]:
    pairs = cast(Sequence[Sequence[int]], result.selection_snapshot["selected_ids"])
    return tuple((int(pair[0]), int(pair[1])) for pair in pairs)


# ---------------------------------------------------------------------------
# Header sections
# ---------------------------------------------------------------------------


def _source_section(source: ViewerSource) -> ViewSection:
    rows: list[tuple[str, object]] = [
        ("source kind", source.kind),
        ("result file", str(source.result_path)),
    ]
    if source.run_directory is not None:
        rows.append(("run directory", str(source.run_directory)))
        rows.append(
            (
                "manifest",
                f"verified: {len(source.manifest_artifacts)} artifacts re-hashed",
            )
        )
    body = _table(rows, data_key="source")
    if source.manifest_artifacts:
        body += _table(
            [
                (path, f"{kind} sha256 {digest}")
                for path, kind, digest in (source.manifest_artifacts)
            ],
            data_key="manifest",
        )
    body += _note(
        "The result was read with load_result_hdf5, which verifies "
        "scientific_sha256 and provenance_sha256 and refuses a partial file. "
        "This page was built from it; nothing was recomputed."
    )
    return ViewSection(key="source", title="Source", body_html=body)


def _run_section(result: LoadedSimulationResult) -> ViewSection:
    summary = result.to_summary_snapshot()
    solver = _plain(result.solver_snapshot)
    backend = _plain(result.backend_snapshot)
    resolved = _plain(result.resolved_config_snapshot)
    execution = cast(dict[str, Any], resolved.get("execution", {}))
    identity: list[tuple[str, object]] = [
        ("scientific_sha256", result.scientific_sha256),
        ("provenance_sha256", result.provenance_sha256),
        ("radiosim_version (producer)", result.radiosim_version),
        ("schema_version", result.schema_version),
        ("pol_convention", result.pol_convention),
    ]
    solver_rows: list[tuple[str, object]] = [
        ("solver", solver.get("solver")),
    ]
    for key in (
        "convention",
        "execution_path",
        "sky_representation",
        "components",
        "component_element_counts",
        "iers_table_sha256",
    ):
        if key in solver:
            solver_rows.append((key, solver[key]))
    if execution.get("mmode") is not None:
        mmode = cast(dict[str, Any], execution["mmode"])
        for key in ("lmax", "mmax", "quadrature_nside", "deficit_tolerance"):
            if key in mmode:
                solver_rows.append((f"mmode.{key}", mmode[key]))
    backend_rows: list[tuple[str, object]] = [
        (key, backend[key])
        for key in (
            "actual_backend",
            "requested_backend",
            "device_kind",
            "compilation_used",
            "result_dtype",
            "actual_precision",
            "requested_precision",
        )
        if key in backend
    ]
    performance = result.performance
    performance_rows: list[tuple[str, object]] = [
        (name, getattr(performance, name))
        for name in (
            "setup_seconds",
            "solver_seconds",
            "solver_point_seconds",
            "solver_healpix_seconds",
            "result_construction_seconds",
            "host_transfer_seconds",
            "total_seconds",
        )
        if hasattr(performance, name)
    ]
    body = (
        "<h3>Identity</h3>"
        + _table(identity, data_key="identity")
        + "<h3>Solver</h3>"
        + _table(solver_rows, data_key="solver")
        + "<h3>Backend and precision</h3>"
        + _table(backend_rows, data_key="backend")
        + "<h3>Performance (seconds, as recorded by the run)</h3>"
        + _table(performance_rows, data_key="performance")
        + _details("Result summary snapshot (to_summary_snapshot)", summary)
    )
    return ViewSection(key="run", title="Run", body_html=body)


def _cube_section(result: LoadedSimulationResult) -> ViewSection:
    times = result.time_grid.to_mjd()
    frequencies = result.frequencies_hz
    pairs = _baseline_pairs(result)
    rows: list[tuple[str, object]] = [
        (
            "shape (time, baseline, channel, correlation)",
            list(result.visibilities.shape),
        ),
        ("dtype", result.visibilities.dtype.name),
        ("correlations", list(result.correlations)),
        ("polarization_basis", result.polarization_basis),
        ("time samples", len(result.time_grid)),
        ("start_time_iso", result.time_grid.start_time_iso),
        ("duration_seconds", result.time_grid.duration_seconds),
        ("cadence_seconds", result.time_grid.cadence_seconds),
        ("first time (MJD UTC)", float(times[0])),
        ("last time (MJD UTC)", float(times[-1])),
        ("channels", int(frequencies.size)),
        ("lowest channel (Hz)", float(frequencies[0])),
        ("highest channel (Hz)", float(frequencies[-1])),
        ("baselines", len(pairs)),
        ("phase centre", result.phase_center.to_snapshot()),
    ]
    return ViewSection(
        key="cube",
        title="Visibility cube",
        body_html=_table(rows, data_key="cube"),
    )


def _config_section(result: LoadedSimulationResult) -> ViewSection:
    resolved = _plain(result.resolved_config_snapshot)
    instrument = _plain(result.instrument_snapshot)
    receptors = _plain(result.receptors)
    summary = result.to_summary_snapshot()
    rows: list[tuple[str, object]] = []
    for key in ("telescope_name", "location"):
        if key in instrument:
            rows.append((f"instrument.{key}", instrument[key]))
    antennas = cast(list[object], instrument.get("antennas", []))
    rows.append(("antennas", len(antennas)))
    selection = _plain(result.selection_snapshot)
    rows.append(("baseline selection criteria", selection.get("criteria")))
    rows.append(("baselines generated", selection.get("generated_count")))
    rows.append(("baselines selected", len(_baseline_pairs(result))))
    sky = cast(dict[str, Any], resolved.get("sky_model", {}))
    for index, source in enumerate(cast(list[dict[str, Any]], sky.get("sources", []))):
        options = cast(dict[str, Any], source.get("options") or {})
        description = source.get("kind")
        if "representation" in options:
            description = f"{description} ({options['representation']})"
        rows.append((f"sky_model.sources[{index}]", description))
    visibility = cast(dict[str, Any], resolved.get("visibility", {}))
    if "sky_representation" in visibility:
        rows.append(("visibility.sky_representation", visibility["sky_representation"]))
    beams = cast(dict[str, Any], resolved.get("beams", {}))
    rows.append(("beams.mode", beams.get("mode")))
    model = beams.get("model")
    if isinstance(model, Mapping):
        rows.append(("beams.model.kind", cast(Mapping[str, object], model).get("kind")))
    rows.append(("receptors.output_basis", receptors.get("output_basis")))
    receptor_block = cast(dict[str, Any], summary["receptor"])
    rows.append(("receptor native basis counts", receptor_block["native_basis_counts"]))
    jones = cast(dict[str, Any], summary["jones"])
    rows.append(("jones enabled terms", jones["enabled_terms"]))
    rows.append(("jones chain order", jones["chain_order"]))
    body = (
        _table(rows, data_key="config")
        + _details("Resolved configuration (as stored in the result)", resolved)
        + _details("Instrument snapshot", instrument)
        + _details("Receptor snapshot", receptors)
        + _details("Jones snapshot", result.jones)
    )
    if result.history:
        body += _details("History", list(result.history))
    return ViewSection(key="config", title="Resolved configuration", body_html=body)


def _records_section(result: LoadedSimulationResult) -> ViewSection:
    summary = result.to_summary_snapshot()
    parts: list[str] = []
    if "noise" in summary:
        noise = cast(dict[str, Any], summary["noise"])
        parts.append("<h3>Thermal noise record</h3>")
        parts.append(_table(sorted(noise.items()), data_key="noise"))
        parts.append(_details("Full noise record", result.noise))
        parts.append(
            _note(
                "The cube shown is the noisy cube. "
                + (
                    "The noiseless cube is stored in the file."
                    if result.noiseless_visibilities is not None
                    else "The noiseless cube was not stored (store_noiseless false)."
                )
            )
        )
    else:
        parts.append(_note("No thermal noise record: the run added no noise."))
    solver = _plain(result.solver_snapshot)
    gate = solver.get("direct_gate")
    if isinstance(gate, Mapping):
        gate_map = cast(dict[str, Any], gate)
        parts.append("<h3>m-mode truncation gate record</h3>")
        keys = (
            "pass",
            "tolerance_reference",
            "accuracy_bound_jy",
            "deficit_tolerance",
            "tier_one_policy",
            "tier_1a_pass",
            "tier_1b_pass",
            "tier_1c_pass",
            "tier_2_pass",
            "deficit_max_jy",
            "operational_deficit_max_jy",
            "deficit_l2",
            "deficit_max_quarter_jy",
            "deficit_max_half_jy",
            "convergence_factor",
            "reference_max_jy",
            "truncation_lmax",
            "truncation_lcheck",
            "horizon_free_truncation_jy",
            "horizon_free_truncation_limit_jy",
        )
        parts.append(
            _table(
                [(key, gate_map[key]) for key in keys if key in gate_map],
                data_key="gate",
            )
        )
        parts.append(_details("Full gate record", gate_map))
    elif solver.get("solver") == "mmode":
        parts.append(_note("The m-mode solver record holds no gate record."))
    if "earth_orientation" in summary:
        parts.append("<h3>Earth-orientation record</h3>")
        parts.append(
            _details("Earth-orientation summary", summary["earth_orientation"])
        )
    return ViewSection(key="records", title="Run records", body_html="".join(parts))


def _flags_section(result: LoadedSimulationResult) -> ViewSection:
    flags = np.asarray(result.flags, dtype=bool)
    # NaN in either part (complex isnan): a product a single feed cannot form.
    nan = np.isnan(np.asarray(result.visibilities, dtype=np.complex128))
    zero_weight = np.asarray(result.weights) == 0
    pairs = _baseline_pairs(result)
    total = int(flags[..., 0].size)
    rows: list[tuple[str, object]] = []
    for index, label in enumerate(result.correlations):
        rows.append(
            (
                label,
                f"flagged {int(flags[..., index].sum())} of {total}; "
                f"NaN {int(nan[..., index].sum())}; "
                f"zero weight {int(zero_weight[..., index].sum())}",
            )
        )
    body = _table(rows, data_key="flags")
    fully: list[tuple[str, object]] = []
    for b_index, pair in enumerate(pairs):
        labels = [
            label
            for c_index, label in enumerate(result.correlations)
            if bool(flags[:, b_index, :, c_index].all())
        ]
        if labels:
            fully.append((f"baseline {pair}", ", ".join(labels)))
    if fully:
        body += "<h3>Baselines with a correlation flagged in every cell</h3>"
        body += _table(fully, data_key="flagged-baselines")
        body += _note(
            "A product a single-feed antenna cannot form is flagged, has zero "
            "weight and is NaN; it shows here."
        )
    else:
        body += _note("No baseline has a correlation flagged in every cell.")
    return ViewSection(key="flags", title="Flags and NaN products", body_html=body)


# ---------------------------------------------------------------------------
# Explorer
# ---------------------------------------------------------------------------


def _explorer_strides(
    counts: tuple[int, int, int], budget_values: int
) -> tuple[int, int, int]:
    """Return per-axis strides (time, baseline, channel) that fit the budget.

    Each step widens the stride of the axis that currently keeps the most
    samples, so the reduction is spread over the largest axes first.
    """
    strides = [1, 1, 1]

    def kept() -> list[int]:
        return [
            math.ceil(count / stride)
            for count, stride in zip(counts, strides, strict=False)
        ]

    while math.prod(kept()) * 4 > budget_values:
        current = kept()
        axis = max(range(3), key=lambda item: (current[item], -item))
        if current[axis] == 1:
            break
        strides[axis] += 1
    return strides[0], strides[1], strides[2]


def _explorer_section(
    result: LoadedSimulationResult, limits: ViewerLimits
) -> tuple[ViewSection, dict[str, np.ndarray]]:
    from bokeh.layouts import column, row
    from bokeh.models import (
        ColumnDataSource,
        CustomJS,
        Div,
        HoverTool,
        Select,
        Slider,
    )
    from bokeh.plotting import figure

    from radiosim.core.polarization_basis import parallel_hand_indices

    n_time, n_baseline, n_channel, _ = result.visibilities.shape
    pairs = _baseline_pairs(result)
    s_time, s_baseline, s_channel = _explorer_strides(
        (n_time, n_baseline, n_channel), limits.max_explorer_values
    )
    t_index: NDArray[np.intp] = np.arange(0, n_time, s_time, dtype=np.intp)
    b_index: NDArray[np.intp] = np.arange(0, n_baseline, s_baseline, dtype=np.intp)
    f_index: NDArray[np.intp] = np.arange(0, n_channel, s_channel, dtype=np.intp)
    selection = np.ix_(t_index, b_index, f_index)
    # complex128 holds a complex64 cube exactly.
    sub: NDArray[np.complex128] = np.asarray(
        np.asarray(result.visibilities)[selection], dtype=np.complex128
    )
    sub_flags: NDArray[np.bool_] = np.asarray(result.flags, dtype=bool)[selection]
    nt, nb, nf = int(t_index.size), int(b_index.size), int(f_index.size)

    cube_data: dict[str, Any] = {}
    for p in range(4):
        cube_data[f"re{p}"] = np.ascontiguousarray(
            sub[..., p].real.astype(np.float64).ravel()
        )
        cube_data[f"im{p}"] = np.ascontiguousarray(
            sub[..., p].imag.astype(np.float64).ravel()
        )
        cube_data[f"fl{p}"] = np.ascontiguousarray(
            sub_flags[..., p].astype(np.int8).ravel()
        )
    cube = ColumnDataSource(cube_data, name="explorer_cube")

    mjd = np.asarray(result.time_grid.to_mjd(), dtype=np.float64)[t_index]
    freq = np.asarray(result.frequencies_hz, dtype=np.float64)[f_index]
    first, second = parallel_hand_indices(result.correlations)
    stokes_label = (
        f"Stokes I ({result.correlations[first]} + {result.correlations[second]})"
    )

    def series(b: int, corr: str, *, t: int | None, f: int | None) -> dict[str, Any]:
        if corr == "I":
            values = sub[:, b, :, first] + sub[:, b, :, second]
            flagged = sub_flags[:, b, :, first] | sub_flags[:, b, :, second]
        else:
            values = sub[:, b, :, int(corr)]
            flagged = sub_flags[:, b, :, int(corr)]
        if t is None:
            line, mask, x = values[:, cast(int, f)], flagged[:, cast(int, f)], mjd
        else:
            line, mask, x = values[t, :], flagged[t, :], freq
        line = line.astype(np.complex128)
        return {
            "x": x,
            "mod": np.abs(line),
            "phase": np.angle(line),
            "flagged": mask.astype(np.int8),
        }

    initial_corr = "I"
    time_source = ColumnDataSource(
        series(0, initial_corr, t=None, f=0), name="explorer_time"
    )
    freq_source = ColumnDataSource(
        series(0, initial_corr, t=0, f=None), name="explorer_frequency"
    )
    flag_time = ColumnDataSource({"x": [], "y": []}, name="explorer_time_flags")
    flag_freq = ColumnDataSource({"x": [], "y": []}, name="explorer_frequency_flags")
    for source, flagged in ((time_source, flag_time), (freq_source, flag_freq)):
        mask = np.asarray(cast(object, source.data["flagged"]), dtype=bool)
        flagged.data = {
            "x": np.asarray(cast(object, source.data["x"]))[mask],
            "y": np.zeros(int(mask.sum())),
        }

    baseline_select = Select(
        title="Baseline",
        value="0",
        options=cast(
            Any, [(str(k), f"{pairs[int(b)]}") for k, b in enumerate(b_index.tolist())]
        ),
        name="explorer_baseline",
    )
    correlation_select = Select(
        title="Correlation",
        value=initial_corr,
        options=cast(
            Any,
            [("I", stokes_label)]
            + [(str(p), label) for p, label in enumerate(result.correlations)],
        ),
        name="explorer_correlation",
    )
    time_slider = Slider(
        title="Time sample (index into the embedded samples)",
        start=0,
        end=max(nt - 1, 1),
        value=0,
        step=1,
        disabled=nt == 1,
        name="explorer_time_slider",
    )
    channel_slider = Slider(
        title="Channel (index into the embedded channels)",
        start=0,
        end=max(nf - 1, 1),
        value=0,
        step=1,
        disabled=nf == 1,
        name="explorer_channel_slider",
    )
    readout = Div(name="explorer_readout")

    def labelled(title: str, x_label: str, y_label: str) -> Any:
        plot = figure(width=560, height=260, title=title, x_axis_label=x_label)
        plot.yaxis.axis_label = y_label
        return plot

    plots: list[Any] = []
    for source, flags_source, x_label, axis in (
        (time_source, flag_time, "Time (MJD, UTC)", "time"),
        (freq_source, flag_freq, "Frequency (Hz)", "frequency"),
    ):
        for column_name, y_label in (
            ("mod", "|V| (Jy)"),
            ("phase", "arg V (rad, wrapped to [-pi, pi])"),
        ):
            what = "Modulus" if column_name == "mod" else "Phase"
            plot = labelled(f"{what} vs {axis}", x_label, y_label)
            line = plot.line("x", column_name, source=source, line_width=2)
            plot.scatter("x", column_name, source=source, size=4)
            plot.scatter(
                "x",
                "y",
                source=flags_source,
                marker="x",
                size=9,
                color="#c0392b",
                legend_label="flagged (drawn at 0)",
            )
            plot.legend.location = "top_left"
            plot.add_tools(
                HoverTool(
                    renderers=[line],
                    tooltips=[
                        (x_label, "@x{0.000000000}"),
                        (y_label, f"@{column_name}"),
                    ],
                )
            )
            plots.append(plot)

    callback = CustomJS(
        args={
            "cube": cube,
            "ts": time_source,
            "fs": freq_source,
            "tflag": flag_time,
            "fflag": flag_freq,
            "bsel": baseline_select,
            "csel": correlation_select,
            "tsl": time_slider,
            "fsl": channel_slider,
            "readout": readout,
            "mjd": mjd.tolist(),
            "freq": freq.tolist(),
            "B": nb,
            "F": nf,
            "T": nt,
            "p0": first,
            "p1": second,
        },
        code=_EXPLORER_JS,
    )
    for widget in (baseline_select, correlation_select):
        widget.js_on_change("value", callback)
    for widget in (time_slider, channel_slider):
        widget.js_on_change("value", callback)
    readout.text = _explorer_readout_text(mjd[0], freq[0], pairs[int(b_index[0])])

    layout = column(
        row(baseline_select, correlation_select),
        row(time_slider, channel_slider),
        readout,
        row(plots[0], plots[2]),
        row(plots[1], plots[3]),
        name="explorer",
    )

    decimated = (s_time, s_baseline, s_channel) != (1, 1, 1)
    rows: list[tuple[str, object]] = [
        ("embedded complex values", int(nt * nb * nf * 4)),
        ("limit (max_explorer_values)", limits.max_explorer_values),
        ("time samples", f"{nt} of {n_time} (every {s_time})"),
        ("baselines", f"{nb} of {n_baseline} (every {s_baseline})"),
        ("channels", f"{nf} of {n_channel} (every {s_channel})"),
    ]
    body = _table(rows, data_key="explorer")
    if decimated:
        body += (
            "<p class='warn' data-decimated='true'>The cube is larger than the "
            "explorer limit, so only every k-th sample of an axis is embedded "
            "(stated per axis above). The values shown are the stored values of "
            "those samples, not averages. Rebuild the page with a larger "
            "--max-explorer-values to embed more.</p>"
        )
    else:
        body += _note("The whole cube is embedded; nothing was left out.")
    body += _note(
        "Values are the stored visibilities in Jy, embedded as float64 (exact "
        "for a complex64 or complex128 cube). Phase is wrapped, not unwrapped. "
        "Stokes I is the sum of the two parallel hands, as Simulator.plot draws it."
    )
    indices = {"time": t_index, "baseline": b_index, "channel": f_index}
    return (
        ViewSection(
            key="explorer",
            title="Selection explorer",
            body_html=body,
            roots=(layout,),
        ),
        indices,
    )


def _explorer_readout_text(mjd: float, frequency: float, pair: tuple[int, int]) -> str:
    return (
        f"Baseline {pair} &middot; time MJD {mjd:.9f} (frequency plots) "
        f"&middot; channel {frequency:.6f} Hz (time plots)"
    )


_EXPLORER_JS: Final[str] = """
const d = cube.data;
const b = parseInt(bsel.value);
const c = csel.value;
const ti = Math.min(tsl.value, T - 1);
const fi = Math.min(fsl.value, F - 1);
function at(t, f) {
  const i = (t * B + b) * F + f;
  if (c === "I") {
    return [d["re" + p0][i] + d["re" + p1][i], d["im" + p0][i] + d["im" + p1][i],
            d["fl" + p0][i] || d["fl" + p1][i]];
  }
  return [d["re" + c][i], d["im" + c][i], d["fl" + c][i]];
}
function fill(n, get, xs, src, flag) {
  const mod = new Float64Array(n), ph = new Float64Array(n);
  const fl = [], fx = [], fy = [];
  for (let k = 0; k < n; k++) {
    const v = get(k);
    mod[k] = Math.hypot(v[0], v[1]);
    ph[k] = Math.atan2(v[1], v[0]);
    fl.push(v[2] ? 1 : 0);
    if (v[2]) { fx.push(xs[k]); fy.push(0); }
  }
  src.data = {x: xs, mod: mod, phase: ph, flagged: fl};
  flag.data = {x: fx, y: fy};
}
fill(T, (k) => at(k, fi), mjd, ts, tflag);
fill(F, (k) => at(ti, k), freq, fs, fflag);
const label = bsel.options.find((o) => o[0] === bsel.value)[1];
readout.text = "Baseline " + label + " &middot; time MJD " + mjd[ti].toFixed(9) +
  " (frequency plots) &middot; channel " + freq[fi].toFixed(6) + " Hz (time plots)";
"""


# ---------------------------------------------------------------------------
# Existing renderers
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _AntennaRow:
    """The two attributes ``plot_antenna_layout`` reads from an antenna."""

    id: Any
    position_enu_m: tuple[float, float, float]


def _snapshot_antennas(result: LoadedSimulationResult) -> tuple[_AntennaRow, ...]:
    from radiosim.core.instrument import AntennaId

    instrument = _plain(result.instrument_snapshot)
    rows: list[_AntennaRow] = []
    for antenna in cast(list[dict[str, Any]], instrument["antennas"]):
        east, north, up = (float(v) for v in antenna["position_enu_m"])
        rows.append(
            _AntennaRow(
                id=AntennaId(int(antenna["number"]), str(antenna["name"])),
                position_enu_m=(east, north, up),
            )
        )
    return tuple(rows)


def _renderer_sections(
    result: LoadedSimulationResult, limits: ViewerLimits
) -> list[ViewSection]:
    from radiosim.visualization.bokeh_plots import (
        plot_antenna_layout,
        plot_heatmaps,
        plot_modulus_vs_frequency,
        plot_visibility,
    )

    sections: list[ViewSection] = []
    antennas = _snapshot_antennas(result)
    layout = plot_antenna_layout(
        cast(Any, antennas),
        save_simulation_data=False,
        folder_path=None,
        open_in_browser=False,
    )
    sections.append(
        ViewSection(
            key="plot-antenna",
            title="Antenna layout (Simulator.plot 'antenna')",
            body_html=_note(
                "Drawn by plot_antenna_layout from the instrument snapshot stored "
                "in the result (antenna numbers, names, ENU positions)."
            ),
            roots=(cast("UIElement", layout),),
        )
    )

    n_time, n_baseline, n_channel, _ = result.visibilities.shape
    too_many_baselines = n_baseline > limits.max_renderer_baselines
    too_large = n_time * n_baseline * n_channel * 4 > limits.max_explorer_values
    renderers: tuple[tuple[str, str, Callable[..., Any], int], ...] = (
        (
            "visibility",
            "Visibility vs time (Simulator.plot 'visibility')",
            plot_visibility,
            0,
        ),
        (
            "heatmap",
            "Heatmaps over time and frequency (Simulator.plot 'heatmap')",
            plot_heatmaps,
            1,
        ),
        (
            "frequency",
            "Visibility vs frequency at peak modulus (Simulator.plot 'frequency')",
            plot_modulus_vs_frequency,
            2,
        ),
    )
    for name, title, renderer, kind in renderers:
        key = f"plot-{name}"
        if too_many_baselines or too_large:
            reasons: list[str] = []
            if too_many_baselines:
                reasons.append(
                    f"the result has {n_baseline} baselines and this renderer "
                    "draws two figures per baseline; the page limit "
                    f"max_renderer_baselines is {limits.max_renderer_baselines}"
                )
            if too_large:
                reasons.append(
                    f"the cube holds {n_time * n_baseline * n_channel * 4} complex "
                    "values, above max_explorer_values "
                    f"{limits.max_explorer_values}"
                )
            sections.append(
                ViewSection(
                    key=key,
                    title=title,
                    omitted_reason="Omitted: "
                    + "; ".join(reasons)
                    + ". The renderer is never fed a subset of the result. Use "
                    "the selection explorer, Simulator.plot on the in-memory "
                    "result, or rebuild the page with larger limits.",
                )
            )
            continue
        try:
            document = renderer(result, visibility_phase_unit="radians")
        except Exception as exc:  # a renderer refusal is stated, never hidden
            sections.append(
                ViewSection(
                    key=key,
                    title=title,
                    omitted_reason=(
                        f"Omitted: the renderer refused this result: "
                        f"{type(exc).__name__}: {exc}"
                    ),
                )
            )
            continue
        per_baseline = 2 * n_baseline
        heights = (300,) * per_baseline + ((1400, 1400) if kind != 1 else ())
        sections.append(
            ViewSection(
                key=key,
                title=title,
                body_html=_note(
                    "Drawn by the existing renderer, unchanged, from the loaded "
                    "result; phase in radians. "
                    + (
                        "Stokes I at channel 0 for every baseline."
                        if kind == 0
                        else "Stokes I for every baseline."
                    )
                ),
                roots=(document,),
                figure_heights=heights,
            )
        )
    return sections


# ---------------------------------------------------------------------------
# Rebuilt context: observability plan and sky-model plots
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Rebuilt:
    simulator: Any | None
    reason: str | None


def _rebuild_simulator(result: LoadedSimulationResult) -> _Rebuilt:
    provenance = result.configuration_provenance_snapshot
    if provenance is None:
        return _Rebuilt(None, "the result carries no configuration provenance")
    plain = _plain(provenance)
    input_snapshot = plain.get("input_snapshot")
    source = plain.get("source")
    if not isinstance(input_snapshot, dict) or not isinstance(source, dict):
        return _Rebuilt(None, "the configuration provenance holds no input document")
    base_dir = cast(dict[str, Any], source).get("base_dir")
    from radiosim.api import Simulator

    try:
        simulator = Simulator.from_mapping(
            cast(dict[str, Any], input_snapshot), base_dir=base_dir
        )
    except Exception as exc:
        return _Rebuilt(
            None,
            "the stored input document did not resolve again: "
            f"{type(exc).__name__}: {exc}",
        )
    rebuilt = _plain(simulator.config.to_json_safe())
    stored = _plain(result.resolved_config_snapshot)
    if rebuilt != stored:
        differing = sorted(
            key
            for key in set(rebuilt) | set(stored)
            if rebuilt.get(key) != stored.get(key)
        )
        return _Rebuilt(
            None,
            "the re-resolved configuration differs from the one stored in the "
            f"result (sections {differing}); an input file may have moved or "
            "changed, or the run drew seeds the document does not hold",
        )
    try:
        simulator.setup()
    except Exception as exc:
        return _Rebuilt(
            None,
            "Simulator.setup on the stored input document failed: "
            f"{type(exc).__name__}: {exc}",
        )
    # The resolved configuration names input files by path, not by content, so
    # a file edited since the run resolves to the same configuration.  The
    # identities the result records for those files are compared as well.
    rebuilt_pairs = [
        [baseline.ant1.number, baseline.ant2.number] for baseline in simulator.baselines
    ]
    identities = (
        (
            "instrument",
            _plain(simulator.instrument.to_snapshot()),
            _plain(result.instrument_snapshot),
        ),
        (
            "baseline selection",
            rebuilt_pairs,
            _plain(result.selection_snapshot["selected_ids"]),
        ),
        (
            "beams",
            _plain(simulator.beam_state.to_snapshot()),
            _plain(result.beam_snapshot),
        ),
        (
            "receptors",
            # The result stores a projection of the receptor snapshot; its
            # fingerprint is the field both carry.
            _plain(simulator.receptors.to_snapshot())["receptor_sha256"],
            _plain(result.receptors)["receptor_sha256"],
        ),
    )
    differing_identities = [
        name for name, now, stored_identity in identities if now != stored_identity
    ]
    if differing_identities:
        return _Rebuilt(
            None,
            "the stored input document now resolves to a different "
            f"{', '.join(differing_identities)} than the result records; an "
            "input file changed since the run",
        )
    return _Rebuilt(simulator, None)


def _observability_section(
    result: LoadedSimulationResult,
    rebuilt: _Rebuilt,
    channel: int | None,
    footprint_step_seconds: float | None,
) -> ViewSection:
    key, title = "observability", "Observability plan"
    if rebuilt.simulator is None:
        return ViewSection(
            key=key, title=title, omitted_reason=f"Omitted: {rebuilt.reason}."
        )
    n_channel = int(result.frequencies_hz.size)
    if channel is None and n_channel > 1:
        return ViewSection(
            key=key,
            title=title,
            omitted_reason=(
                f"Omitted: the plan is drawn for one channel and this result has "
                f"{n_channel}; rebuild the page with --observability-channel N "
                f"(0 to {n_channel - 1})."
            ),
        )
    selected = 0 if channel is None else channel
    from radiosim.visualization.observability import ObservabilityBokehRenderer

    simulator = rebuilt.simulator
    sky = simulator._sky_model
    has_points = sky is not None and sky.point is not None
    try:
        options: dict[str, Any] = {
            "channel_index": selected,
            "include_source_metrics": bool(has_points),
        }
        if footprint_step_seconds is not None:
            options["footprint_step_seconds"] = footprint_step_seconds
        plan = simulator.plan_observability(**options)
        layout = ObservabilityBokehRenderer(
            plan, show_source_colorbar=False, color_scale="log"
        ).create_plot()
    except Exception as exc:
        return ViewSection(
            key=key,
            title=title,
            omitted_reason=(
                "Omitted: the observability planner refused this run: "
                f"{type(exc).__name__}: {exc}"
            ),
        )
    body = _table(
        [
            ("channel index", selected),
            ("frequency (Hz)", float(result.frequencies_hz[selected])),
            (
                "footprint step (s)",
                _planner_default("footprint_step_seconds")
                if footprint_step_seconds is None
                else footprint_step_seconds,
            ),
            (
                "other planner options",
                "Simulator.plot_observability defaults",
            ),
            ("source metrics", bool(has_points)),
        ],
        data_key="observability",
    ) + _note(
        "Planned from the re-resolved input document (instrument, beams, sky "
        "model, site and time window), not from the cube. Its resolved "
        "configuration, instrument, baseline selection, beams and receptors were "
        "checked equal to the ones stored in the result."
    )
    return ViewSection(key=key, title=title, body_html=body, roots=(layout,))


def _planner_default(name: str) -> str:
    import inspect

    from radiosim.api import Simulator

    default = inspect.signature(Simulator.plan_observability).parameters[name].default
    return f"{default!r} (the plot_observability default)"


def _figure_png(make: Callable[[], Any]) -> str:
    import matplotlib.pyplot as plt

    figure = make()
    try:
        buffer = io.BytesIO()
        figure.savefig(buffer, format="png", dpi=90, bbox_inches="tight")
    finally:
        plt.close(figure)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"<img class='sky' alt='' src='data:image/png;base64,{encoded}'>"


def _sky_section(rebuilt: _Rebuilt) -> ViewSection:
    key, title = "sky", "Sky model"
    if rebuilt.simulator is None:
        return ViewSection(
            key=key, title=title, omitted_reason=f"Omitted: {rebuilt.reason}."
        )
    sky = rebuilt.simulator._sky_model
    if sky is None:
        return ViewSection(
            key=key,
            title=title,
            omitted_reason="Omitted: setup produced no sky model.",
        )
    from radiosim.visualization.sky import (
        plot_flux_histogram,
        plot_healpix_map,
        plot_pixel_histogram,
        plot_source_positions,
    )

    parts: list[str] = []
    rows: list[tuple[str, object]] = [("formats", sorted(f.value for f in sky.formats))]
    if sky.point is not None:
        rows.append(("point sources", int(sky.point.ra_rad.size)))
    if sky.healpix is not None:
        rows.append(("HEALPix nside", int(sky.healpix.nside)))
        rows.append(("HEALPix frequencies", int(len(sky.healpix.frequencies))))
    parts.append(_table(rows, data_key="sky"))
    figures: list[tuple[str, Callable[[], Any]]] = []
    if sky.point is not None:
        figures.append(("Source positions", lambda: plot_source_positions(sky)))
        figures.append(("Flux histogram", lambda: plot_flux_histogram(sky)))
    if sky.healpix is not None:
        figures.append(("HEALPix map", lambda: plot_healpix_map(sky)))
        figures.append(("Pixel histogram", lambda: plot_pixel_histogram(sky)))
    for name, make in figures:
        try:
            image = _figure_png(make)
        except Exception as exc:
            parts.append(
                f"<h3>{html.escape(name)}</h3>"
                + _note(f"Omitted: {type(exc).__name__}: {exc}")
            )
            continue
        parts.append(f"<h3>{html.escape(name)}</h3>{image}")
    parts.append(
        _note(
            "Drawn by the radiosim.visualization.sky functions, with their own "
            "defaults (frequency: the model's reference frequency, else its first "
            "map frequency), from the sky model the re-resolved input document "
            "loads at setup. Embedded as PNG images. The result records the sky "
            "only as its configuration (source kinds, options, file paths) and "
            "the solver's component counts, not the contents of a sky file, so "
            "a sky file edited since the run would not be detected here."
        )
    )
    return ViewSection(key=key, title=title, body_html="".join(parts))


# ---------------------------------------------------------------------------
# Build, render, write
# ---------------------------------------------------------------------------


def build_result_view(
    source: str | Path | ViewerSource,
    *,
    context: ViewerContext,
    observability_channel: int | None = None,
    observability_footprint_step_seconds: float | None = None,
    limits: ViewerLimits | None = None,
) -> ResultView:
    """Read one result and build every page section.

    Parameters
    ----------
    source
        A result ``.h5`` file, a staged run directory, or a resolved
        :class:`ViewerSource`.
    context
        Required.  ``result_only`` draws only what the result file holds;
        ``rebuild_inputs`` also re-resolves the stored input document and runs
        setup (no solve) to draw the observability plan and the sky model.
    observability_channel
        Channel index of the observability plan; needed under
        ``rebuild_inputs`` for a result with more than one channel, refused
        under ``result_only``.
    observability_footprint_step_seconds
        Time step of the planner's beam footprint; the planner's own default
        (stated on the page) when omitted.  A full-day window at the default
        step takes about 1 440 footprint samples: building the page of one
        full-day m-mode result took 967 s that way (macOS arm64, under load
        from other jobs), against 7 s under ``result_only``.  A larger step
        makes the plan coarser and faster.
        Refused under ``result_only``.
    limits
        Page size limits; :class:`ViewerLimits` defaults when omitted.
    """
    if cast(object, context) not in VIEWER_CONTEXTS:
        raise ResultViewerContextError(
            f"context must be one of {VIEWER_CONTEXTS}; received {context!r}"
        )
    typed_limits = ViewerLimits() if limits is None else limits
    if type(cast(object, typed_limits)) is not ViewerLimits:
        raise ResultViewerContextError("limits must be an exact ViewerLimits")
    if observability_channel is not None:
        if context == "result_only":
            raise ResultViewerContextError(
                "observability_channel applies only under context "
                "'rebuild_inputs'; under 'result_only' no plan is drawn"
            )
        if type(observability_channel) is not int or observability_channel < 0:
            raise ResultViewerContextError(
                "observability_channel must be a non-negative integer"
            )
    if observability_footprint_step_seconds is not None:
        if context == "result_only":
            raise ResultViewerContextError(
                "observability_footprint_step_seconds applies only under "
                "context 'rebuild_inputs'; under 'result_only' no plan is drawn"
            )
        step = cast(object, observability_footprint_step_seconds)
        if (
            type(step) not in (int, float)
            or not math.isfinite(cast(float, step))
            or cast(float, step) <= 0
        ):
            raise ResultViewerContextError(
                "observability_footprint_step_seconds must be a positive finite "
                "number of seconds"
            )
    resolved_source = (
        source
        if type(source) is ViewerSource
        else resolve_viewer_source(cast("str | Path", source))
    )
    from radiosim.io.hdf5 import load_result_hdf5

    result = load_result_hdf5(resolved_source.result_path)
    n_channel = int(result.frequencies_hz.size)
    if observability_channel is not None and observability_channel >= n_channel:
        raise ResultViewerContextError(
            f"observability_channel {observability_channel} is out of range for "
            f"a result with {n_channel} channels"
        )

    sections: list[ViewSection] = [
        _source_section(resolved_source),
        _run_section(result),
        _cube_section(result),
        _config_section(result),
        _records_section(result),
        _flags_section(result),
    ]
    explorer, indices = _explorer_section(result, typed_limits)
    sections.append(explorer)
    sections.extend(_renderer_sections(result, typed_limits))
    if context == "rebuild_inputs":
        rebuilt = _rebuild_simulator(result)
    else:
        rebuilt = _Rebuilt(
            None,
            "the page was built with context 'result_only'; the observability "
            "plan and the sky model need the instrument, beams and sky model, "
            "which a result file does not hold (build with --context "
            "rebuild_inputs to re-resolve the stored input document)",
        )
    sections.append(
        _observability_section(
            result,
            rebuilt,
            observability_channel,
            None
            if observability_footprint_step_seconds is None
            else float(observability_footprint_step_seconds),
        )
    )
    sections.append(_sky_section(rebuilt))
    return ResultView(
        source=resolved_source,
        result=result,
        context=context,
        limits=typed_limits,
        sections=tuple(sections),
        explorer_indices=indices,
    )


_STYLE: Final[str] = """
:root { --fg: #1d2327; --muted: #5f6b73; --line: #d8dde1; --bg: #ffffff;
        --panel: #f5f7f8; --warn: #8a4b00; --warnbg: #fff4e0; }
body { font-family: -apple-system, "Segoe UI", Helvetica, Arial, sans-serif;
       color: var(--fg); background: var(--bg); margin: 0; }
header { padding: 16px 24px; border-bottom: 1px solid var(--line); }
header h1 { margin: 0 0 4px 0; font-size: 20px; }
nav { padding: 8px 24px; border-bottom: 1px solid var(--line);
      background: var(--panel); font-size: 13px; }
nav a { margin-right: 14px; color: var(--fg); }
main { padding: 0 24px 40px 24px; }
section { margin-top: 28px; }
section h2 { font-size: 17px; border-bottom: 1px solid var(--line);
             padding-bottom: 4px; }
section h3 { font-size: 14px; margin: 16px 0 6px 0; }
table.kv { border-collapse: collapse; font-size: 13px; margin: 6px 0; }
table.kv th { text-align: left; font-weight: 600; padding: 3px 14px 3px 0;
              vertical-align: top; color: var(--muted); white-space: nowrap; }
table.kv td { padding: 3px 0; word-break: break-all; }
code { font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 12px; }
p.note { color: var(--muted); font-size: 13px; max-width: 70em; }
p.warn, p.omitted { background: var(--warnbg); color: var(--warn); padding: 8px 10px;
                    font-size: 13px; max-width: 70em; }
details { margin: 6px 0; font-size: 13px; }
pre { background: var(--panel); padding: 8px; overflow: auto; max-height: 30em;
      font-size: 12px; }
img.sky { max-width: 100%; display: block; margin: 6px 0; }
.none { color: var(--muted); }
"""


def render_result_view(view: ResultView) -> str:
    """Return the page as one self-contained HTML document."""
    from bokeh.embed import components
    from bokeh.resources import INLINE

    roots: dict[str, Any] = {}
    for section in view.sections:
        for index, root in enumerate(section.roots):
            roots[f"{section.key}-{index}"] = root
    script, divs = components(roots) if roots else ("", {})
    div_map = divs

    nav = "".join(
        f"<a href='#{html.escape(section.key)}'>{html.escape(section.title)}</a>"
        for section in view.sections
    )
    body_parts: list[str] = []
    for section in view.sections:
        status = "omitted" if section.omitted_reason else "shown"
        parts = [
            f"<section id='{html.escape(section.key)}' data-status='{status}'>",
            f"<h2>{html.escape(section.title)}</h2>",
        ]
        if section.omitted_reason:
            parts.append(
                f"<p class='omitted'>{html.escape(section.omitted_reason)}</p>"
            )
        else:
            parts.append(section.body_html)
            for index, _root in enumerate(section.roots):
                height = sum(section.figure_heights) + 40 * len(section.figure_heights)
                style = f" style='min-height:{height}px'" if height else ""
                parts.append(f"<div{style}>{div_map[f'{section.key}-{index}']}</div>")
        parts.append("</section>")
        body_parts.append("".join(parts))

    result = view.result
    title = f"RadioSim result {result.scientific_sha256[:12]}"
    limits = view.limits
    header = (
        f"<header><h1>{html.escape(title)}</h1>"
        f"<div class='note'>context <code>{html.escape(view.context)}</code>; "
        f"limits: max_explorer_values <code>{limits.max_explorer_values}</code>, "
        f"max_renderer_baselines <code>{limits.max_renderer_baselines}</code>. "
        "Self-contained page: no network access is needed to view it.</div>"
        "</header>"
    )
    return (
        "<!DOCTYPE html>\n<html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        f"<title>{html.escape(title)}</title>"
        f"<style>{_STYLE}</style>"
        f"{INLINE.render_css()}{INLINE.render_js()}"
        f"</head><body>{header}<nav>{nav}</nav><main>"
        + "".join(body_parts)
        + f"</main>{script}</body></html>\n"
    )


def write_result_view(
    view: ResultView,
    output_path: str | Path,
    *,
    overwrite: bool = False,
    open_in_browser: bool = False,
) -> Path:
    """Write the page atomically, never inside the run directory."""
    from radiosim.io.atomic_paths import (
        create_sibling_temporary,
        fsync_file,
        open_parent_directory,
        publish_no_clobber,
        publish_replace,
        unlink_temporary,
        validate_output_target,
    )
    from radiosim.io.result_errors import OutputCollisionError, OutputPathError

    if (
        type(cast(object, overwrite)) is not bool
        or type(cast(object, open_in_browser)) is not bool
    ):
        raise ResultViewerOutputError("overwrite and open_in_browser must be bool")
    try:
        target = validate_output_target(
            output_path, extension=".html", overwrite=overwrite
        )
    except (OutputPathError, OutputCollisionError) as exc:
        raise ResultViewerOutputError(str(exc)) from exc
    resolved_target = target.parent.resolve() / target.name
    run = view.source.run_directory
    if run is not None and (resolved_target == run or run in resolved_target.parents):
        raise ResultViewerOutputError(
            f"the page target {resolved_target} is inside the run directory "
            f"{run}; the viewer never writes into a run directory"
        )
    if resolved_target == view.source.result_path:
        raise ResultViewerOutputError("the page target is the result file itself")

    payload = render_result_view(view).encode("utf-8")
    target.parent.mkdir(parents=True, exist_ok=True)
    parent_fd = open_parent_directory(target.parent, create=False)
    temporary: Path | None = None
    try:
        descriptor, temporary = create_sibling_temporary(target, parent_fd)
        try:
            view_bytes = memoryview(payload)
            while view_bytes:
                written = os.write(descriptor, view_bytes)
                view_bytes = view_bytes[written:]
            fsync_file(descriptor)
        finally:
            os.close(descriptor)
        if overwrite:
            publish_replace(temporary, target, parent_fd)
        else:
            publish_no_clobber(temporary, target, parent_fd)
            unlink_temporary(temporary, parent_fd)
        temporary = None
    finally:
        if temporary is not None:
            try:
                unlink_temporary(temporary, parent_fd)
            except FileNotFoundError:
                pass
        os.close(parent_fd)
    if open_in_browser:
        _ = webbrowser.open(resolved_target.as_uri())
    return resolved_target
