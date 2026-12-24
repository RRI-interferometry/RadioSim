"""``radiosim view``: build the result viewer page for one finished run."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import cast

import click


@click.command(name="view")
@click.argument("source", type=click.Path(path_type=Path))
@click.option(
    "-o",
    "--output",
    "output",
    required=True,
    type=click.Path(path_type=Path),
    help=(
        "Page to write (one .html file). Refused inside the run directory: "
        "the viewer never writes into a run"
    ),
)
@click.option(
    "--context",
    required=True,
    type=click.Choice(["result_only", "rebuild_inputs"]),
    help=(
        "What the page may draw beyond the result file. result_only: the "
        "result alone (no observability plan, no sky-model plots). "
        "rebuild_inputs: also re-resolve the input document stored in the "
        "result and run setup (instrument, beams, sky model; no solve) to draw "
        "them, only if the rebuilt configuration equals the stored one"
    ),
)
@click.option(
    "--observability-channel",
    type=click.IntRange(min=0),
    default=None,
    help=(
        "Channel index of the observability plan (rebuild_inputs only). "
        "Without it a multi-channel result's plan is omitted, and the page says so"
    ),
)
@click.option(
    "--observability-footprint-step",
    "observability_footprint_step",
    type=click.FloatRange(min=0.0, min_open=True),
    default=None,
    help=(
        "Seconds between the planner's beam-footprint samples (rebuild_inputs "
        "only); the planner default, stated on the page, when omitted. A full "
        "day at the default is slow; a larger step is coarser and faster"
    ),
)
@click.option(
    "--max-explorer-values",
    type=click.IntRange(min=4),
    default=500_000,
    show_default=True,
    help=(
        "Complex values (all four correlations) the selection explorer embeds; "
        "a larger cube is strided per axis, stated on the page"
    ),
)
@click.option(
    "--max-renderer-baselines",
    type=click.IntRange(min=1),
    default=32,
    show_default=True,
    help=(
        "Largest baseline count for which the Simulator.plot renderers are "
        "embedded (two figures per baseline); above it they are omitted, stated"
    ),
)
@click.option("--overwrite", is_flag=True, help="Replace an existing page")
@click.option(
    "--open", "open_in_browser", is_flag=True, help="Open the page once written"
)
def view(
    source: Path,
    output: Path,
    context: str,
    observability_channel: int | None,
    observability_footprint_step: float | None,
    max_explorer_values: int,
    max_renderer_baselines: int,
    overwrite: bool,
    open_in_browser: bool,
) -> None:
    """Write a self-contained HTML page for a result file or run directory.

    SOURCE is a result .h5 file or a staged run directory (its manifest is
    verified first). The page works offline: run header and records, a
    selection explorer, the Simulator.plot renderers, and (with --context
    rebuild_inputs) the observability plan and sky-model plots.
    """
    from radiosim.io.result_errors import ResultIOError
    from radiosim.visualization.result_viewer import (
        ResultViewerError,
        ViewerContext,
        ViewerLimits,
        build_result_view,
        write_result_view,
    )

    try:
        page = build_result_view(
            source,
            context=cast(ViewerContext, context),
            observability_channel=observability_channel,
            observability_footprint_step_seconds=observability_footprint_step,
            limits=ViewerLimits(
                max_explorer_values=max_explorer_values,
                max_renderer_baselines=max_renderer_baselines,
            ),
        )
        written = write_result_view(
            page, output, overwrite=overwrite, open_in_browser=open_in_browser
        )
    except (ResultViewerError, ResultIOError) as exc:
        click.echo(f"Error: {exc}", err=True)
        sys.exit(1)
    omitted = [section.title for section in page.sections if section.omitted_reason]
    click.echo(f"Wrote {written}")
    if omitted:
        click.echo("Omitted (reasons on the page): " + "; ".join(omitted))
