"""Command-line interface for RadioSim.

Provides the main entry point for running simulations from the command line.
"""

import logging
import sys
from pathlib import Path
from typing import Any, Literal, cast

import click
from typing_extensions import override

from radiosim.__about__ import __description__, __version__
from radiosim.cli.config_builder import config_builder
from radiosim.cli.runs import (
    InvocationRecordingGroup,
    job_options,
    recorded_run,
    runs,
)
from radiosim.cli.view import view as view_command

_BACKEND_CHOICES = click.Choice(["auto", "numpy", "jax", "dask"])
BackendStrategy = Literal["auto", "numpy", "jax", "dask"]
_LEGACY_JSON_GUIDANCE = (
    "format 'json' was removed before v1.0 because it did not contain visibility "
    "data; use 'summary_json' for metadata or 'hdf5' for a lossless RadioSim result"
)


DaskChunks = Literal["whole_array"] | int
JaxDeviceChoice = Literal["cpu", "gpu", "tpu", "runtime_default"]
_JAX_DEVICE_CHOICES = click.Choice(["cpu", "gpu", "tpu", "runtime_default"])


class _DaskChunksParam(click.ParamType):
    """``whole_array`` or a positive integer number of bytes."""

    name = "whole_array|BYTES"

    @override
    def convert(
        self,
        value: object,
        param: click.Parameter | None,
        ctx: click.Context | None,
    ) -> DaskChunks:
        if value == "whole_array":
            return "whole_array"
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            return value
        if isinstance(value, str) and value.isdigit() and int(value) > 0:
            return int(value)
        self.fail(
            f"{value!r} is neither 'whole_array' nor a positive number of bytes",
            param,
            ctx,
        )


_DASK_CHUNKS_HELP = (
    "Dask backend only, required with it: how its Dask arrays are chunked. "
    "'whole_array' makes each array one chunk; a number is the largest chunk in "
    "bytes, and a sum spanning several chunks can then differ from NumPy in the "
    "last bits. Recorded in the result's backend provenance"
)

_JAX_DEVICE_HELP = (
    "JAX backend only, required with it: the device it computes on. 'cpu', "
    "'gpu' and 'tpu' are strict: the run is refused at setup when no such "
    "device is present, never moved to another; 'gpu' and 'tpu' also need "
    "--jax-device-index. 'runtime_default' is the "
    "device the JAX runtime defaults to (the GPU in a CUDA build, the CPU "
    "otherwise). The device used is named in the result's backend provenance"
)

_JAX_DEVICE_INDEX_HELP = (
    "JAX backend only: the JAX id of the device of the --jax-device kind "
    "(0 for cuda:0). Required with 'gpu' and 'tpu', refused with 'cpu' and "
    "'runtime_default'. An id the machine does not have is refused at setup, "
    "never replaced by another device"
)


class _ResultFormatChoice(click.Choice[str]):
    """Parse exact CLI formats while preserving the legacy migration error."""

    @override
    def convert(
        self,
        value: object,
        param: click.Parameter | None,
        ctx: click.Context | None,
    ) -> str:
        if value == "json":
            self.fail(_LEGACY_JSON_GUIDANCE, param, ctx)
        return super().convert(value, param, ctx)


_RESULT_FORMAT_CHOICES = _ResultFormatChoice(["hdf5", "summary_json", "ms", "uvfits"])


@click.group(
    cls=InvocationRecordingGroup,
    invoke_without_command=True,
    help=__description__,
    epilog=(
        "Examples:\n\n"
        "  # Run with config file\n"
        "  radiosim --config config.yaml\n\n"
        "  # Run with CLI arguments\n"
        "  radiosim simulate --antenna-layout "
        "antenna_layout_examples/hera_5.txt --frequencies 100,150,200 "
        "--channel-widths-mhz 1,1,1 "
        "--telescope-name HERA --default-diameter-m 14 "
        "--latitude -30.72152612 --longitude 21.42830383 --height 1051.69 "
        "--start-time 2025-01-01T00:00:00\n\n"
        "  # Show version\n"
        "  radiosim --version\n\n"
        "For more information, see https://github.com/RRI-interferometry/RadioSim"
    ),
)
@click.version_option(version=__version__, prog_name="radiosim")
@click.option(
    "--config", "config_flag", type=click.Path(), help="Path to YAML configuration file"
)
@click.option(
    "--antenna-file",
    type=click.Path(path_type=Path),
    default=None,
    help="Path override for a config layout_file instrument source",
)
@click.option(
    "--sim-data-dir",
    type=click.Path(path_type=Path),
    default=None,
    help="Directory for simulation output (overrides config)",
)
@click.option(
    "--backend",
    type=_BACKEND_CHOICES,
    default=None,
    show_default=False,
    help="Computation backend override",
)
@click.option(
    "--dask-chunks",
    type=_DaskChunksParam(),
    default=None,
    help=_DASK_CHUNKS_HELP + " (overrides execution.dask.chunks)",
)
@click.option(
    "--jax-device",
    type=_JAX_DEVICE_CHOICES,
    default=None,
    help=_JAX_DEVICE_HELP + " (overrides execution.jax.device)",
)
@click.option(
    "--jax-device-index",
    type=click.IntRange(min=0),
    default=None,
    help=_JAX_DEVICE_INDEX_HELP + " (overrides execution.jax.device_index)",
)
@click.option(
    "-v", "--verbose", count=True, help="Increase verbosity (use -vv for debug)"
)
@click.option("-q", "--quiet", is_flag=True, help="Suppress non-error output")
@click.option(
    "--export-pol-convention",
    type=click.Choice(["sum", "avg"]),
    default=None,
    help=(
        "Measurement Set and UVFITS export only, required for both: store the "
        "visibilities as computed (sum: Stokes I = XX + YY) or every "
        "correlation multiplied by 2 (avg: Stokes I = (XX + YY) / 2, the "
        "convention CASA forms Stokes I with). The file declares the choice"
    ),
)
@click.option(
    "--export-feed-label-order",
    type=click.Choice(["x_east", "x_north"]),
    default=None,
    help=(
        "Measurement Set and UVFITS export of linear feeds only, required for "
        "both: write the feed RadioSim calls X as the file's x (x_east, "
        "RadioSim's and pyuvdata's order) or its Y (x_north: XX/YY and XY/YX "
        "swapped, the IAU order CASA uses). The file records the choice"
    ),
)
@click.option(
    "--uvfits-antenna-numbers",
    type=click.Choice(["keep", "add_one"]),
    default=None,
    help=(
        "UVFITS export only: write the antenna numbers as they are (keep) or "
        "each plus 1 (add_one). "
        "Required when the numbers include 0, on which CASA 6.7.6 importuvfits "
        "failed in every case measured"
    ),
)
@click.option(
    "--uvfits-precision",
    type=click.Choice(["float32", "float64"]),
    default=None,
    help=(
        "UVFITS export only: store the visibilities in float32 (CASA 6.7.6 "
        "importuvfits reads it; a double-precision result is rounded once) or "
        "float64 (CASA 6.7.6 importuvfits refuses it). Required for a "
        "double-precision result"
    ),
)
@click.option(
    "--offline/--online",
    default=None,
    help="Override network mode; omit to preserve the configuration",
)
@job_options
@click.pass_context
def cli(
    ctx: click.Context,
    config_flag: str | None,
    antenna_file: Path | None,
    sim_data_dir: Path | None,
    backend: BackendStrategy | None,
    dask_chunks: DaskChunks | None,
    jax_device: JaxDeviceChoice | None,
    jax_device_index: int | None,
    verbose: int,
    quiet: bool,
    export_pol_convention: Literal["sum", "avg"] | None,
    export_feed_label_order: Literal["x_east", "x_north"] | None,
    uvfits_antenna_numbers: Literal["keep", "add_one"] | None,
    uvfits_precision: Literal["float32", "float64"] | None,
    offline: bool | None,
    runs_dir: Path | None,
    notify_command: str | None,
    checkpoint_every: float | None,
) -> None:
    """RadioSim — Radio Interferometer Visibility Simulator."""
    _ = cast(dict[str, Any], ctx.ensure_object(dict))
    ctx.obj["runs_dir"] = runs_dir
    ctx.obj["notify_command"] = notify_command
    ctx.obj["checkpoint_every"] = checkpoint_every
    ctx.obj["verbose"] = verbose
    ctx.obj["quiet"] = quiet
    ctx.obj["backend"] = backend
    ctx.obj["dask_chunks"] = dask_chunks
    ctx.obj["jax_device"] = jax_device
    ctx.obj["jax_device_index"] = jax_device_index
    ctx.obj["antenna_file"] = antenna_file
    ctx.obj["sim_data_dir"] = sim_data_dir
    ctx.obj["offline"] = offline

    if ctx.invoked_subcommand is None:
        if config_flag:
            sys.exit(
                run_config_mode(
                    config_flag=config_flag,
                    antenna_file=antenna_file,
                    sim_data_dir=sim_data_dir,
                    backend=backend,
                    dask_chunks=dask_chunks,
                    jax_device=jax_device,
                    jax_device_index=jax_device_index,
                    verbose=verbose,
                    quiet=quiet,
                    offline=offline,
                    export_pol_convention=export_pol_convention,
                    export_feed_label_order=export_feed_label_order,
                    uvfits_antenna_numbers=uvfits_antenna_numbers,
                    uvfits_precision=uvfits_precision,
                )
            )
        else:
            click.echo(ctx.get_help())


@cli.command()
@click.option(
    "--antenna-layout", required=True, type=str, help="Path to antenna positions file"
)
@click.option(
    "--telescope-name", required=True, type=str, help="Canonical telescope name"
)
@click.option(
    "--default-diameter-m",
    type=click.FloatRange(min=0.0, min_open=True),
    default=None,
    help="Positive fallback diameter in metres; omit when the layout is complete",
)
@click.option(
    "--correlations",
    type=click.Choice(["all", "cross", "auto"]),
    default="all",
    show_default=True,
    help="Baseline correlation selection",
)
@click.option(
    "--frequencies",
    required=True,
    type=str,
    help="Frequencies in MHz (comma-separated, e.g., '100,150,200')",
)
@click.option(
    "--channel-widths-mhz",
    required=True,
    type=str,
    help="Required channel widths in MHz, matching --frequencies",
)
@click.option(
    "--sky-model",
    type=click.Choice(["test", "gleam", "gsm"]),
    default="test",
    show_default=True,
    help="Sky model to use",
)
@click.option(
    "--vizier-host",
    default=None,
    help=(
        "VizieR server a VizieR sky model (gleam) is loaded from, e.g. "
        "vizier.cfa.harvard.edu. Required with --sky-model gleam; no default."
    ),
)
@click.option(
    "--output-frame",
    type=click.Choice(["icrs", "galactic"]),
    default=None,
    help=(
        "Frame of a diffuse sky model's map (gsm): icrs rotates the Galactic "
        "map into ICRS at the model's native NSIDE and then averages it down; "
        "galactic keeps the Galactic pixels and only averages. Required with "
        "--sky-model gsm; no default."
    ),
)
@click.option(
    "--healpix-pixel-measure",
    type=click.Choice(["catalogue_flux", "apparent_brightness"]),
    default=None,
    help=(
        "What a HEALPix sky model keeps when aberration moves a pixel: its flux, "
        "with the catalogue pixel area (catalogue_flux), or its brightness, with "
        "the pixel area in the apparent frame (apparent_brightness). Required "
        "with a sky model solved as a HEALPix map (gsm); no default."
    ),
)
@click.option(
    "--pixel-sum-accuracy",
    type=click.FloatRange(min=1e-3, max=1e-1),
    default=None,
    help=(
        "Largest acceptable error of the sum over a HEALPix map's pixels, as a "
        "fraction of the autocorrelation; a coarser map is reported, never "
        "changed. Required with --sky-model gsm; no default."
    ),
)
@click.option(
    "--output",
    default=None,
    help=(
        "Exact final result artifact path, with the extension of --format: "
        ".h5, .summary.json, .ms or .uvfits (appended when the name has none)  "
        "[default: 'visibilities' with that extension]"
    ),
)
@click.option(
    "--format",
    "output_format",
    type=_RESULT_FORMAT_CHOICES,
    default="hdf5",
    show_default=True,
    help=(
        "Output format. A path or run this format cannot hold is refused "
        "before anything is computed, apart from the refusals the user guide "
        "lists as coming after the run"
    ),
)
@click.option(
    "--backend",
    type=_BACKEND_CHOICES,
    default="auto",
    show_default=True,
    help="Computation backend",
)
@click.option(
    "--dask-chunks",
    type=_DaskChunksParam(),
    default=None,
    help=_DASK_CHUNKS_HELP,
)
@click.option(
    "--jax-device",
    type=_JAX_DEVICE_CHOICES,
    default=None,
    help=_JAX_DEVICE_HELP,
)
@click.option(
    "--jax-device-index",
    type=click.IntRange(min=0),
    default=None,
    help=_JAX_DEVICE_INDEX_HELP,
)
@click.option(
    "--latitude",
    required=True,
    type=float,
    help="Latitude (required): geodetic, decimal degrees in [-90, 90]",
)
@click.option(
    "--longitude",
    required=True,
    type=float,
    help=(
        "Longitude (required): east-positive, decimal degrees in [-180, 360); "
        "values outside are rejected, not wrapped"
    ),
)
@click.option(
    "--height",
    required=True,
    type=float,
    help=(
        "Height in metres (required): WGS84 ellipsoidal, in [-12000, 100000]; "
        "zero and negative heights are valid"
    ),
)
@click.option(
    "--start-time",
    required=True,
    type=str,
    help="Observation start time (required)",
)
@click.option(
    "--duration-seconds",
    type=float,
    default=1.0,
    show_default=True,
    help="Observation duration in seconds",
)
@click.option(
    "--time-step-seconds",
    type=float,
    default=1.0,
    show_default=True,
    help="Observation cadence in seconds",
)
@click.option(
    "--exposure-rule",
    required=True,
    type=click.Choice(["full_cadence", "clip_last"]),
    metavar="RULE",
    help=(
        "Exposure rule (required): how the last sample is sized when the "
        "duration is not a whole number of cadences. full_cadence keeps every "
        "sample one cadence "
        "wide, so the last runs past the end of the observation; clip_last "
        "ends the last sample at the end of the observation"
    ),
)
@click.option(
    "--export-pol-convention",
    type=click.Choice(["sum", "avg"]),
    default=None,
    help=(
        "Measurement Set and UVFITS export only, required for both: store the "
        "visibilities as computed (sum: Stokes I = XX + YY) or every "
        "correlation multiplied by 2 (avg: Stokes I = (XX + YY) / 2, the "
        "convention CASA forms Stokes I with). The file declares the choice"
    ),
)
@click.option(
    "--export-feed-label-order",
    type=click.Choice(["x_east", "x_north"]),
    default=None,
    help=(
        "Measurement Set and UVFITS export of linear feeds only, required for "
        "both: write the feed RadioSim calls X as the file's x (x_east, "
        "RadioSim's and pyuvdata's order) or its Y (x_north: XX/YY and XY/YX "
        "swapped, the IAU order CASA uses). The file records the choice"
    ),
)
@click.option(
    "--uvfits-antenna-numbers",
    type=click.Choice(["keep", "add_one"]),
    default=None,
    help=(
        "UVFITS export only: write the antenna numbers as they are (keep) or "
        "each plus 1 (add_one). "
        "Required when the numbers include 0, on which CASA 6.7.6 importuvfits "
        "failed in every case measured"
    ),
)
@click.option(
    "--uvfits-precision",
    type=click.Choice(["float32", "float64"]),
    default=None,
    help=(
        "UVFITS export only: store the visibilities in float32 (CASA 6.7.6 "
        "importuvfits reads it; a double-precision result is rounded once) or "
        "float64 (CASA 6.7.6 importuvfits refuses it). Required for a "
        "double-precision result"
    ),
)
def simulate(
    antenna_layout: str,
    telescope_name: str,
    default_diameter_m: float | None,
    correlations: Literal["all", "cross", "auto"],
    frequencies: str,
    channel_widths_mhz: str,
    sky_model: str,
    vizier_host: str | None,
    output_frame: Literal["icrs", "galactic"] | None,
    healpix_pixel_measure: Literal["catalogue_flux", "apparent_brightness"] | None,
    pixel_sum_accuracy: float | None,
    output: str | None,
    output_format: str,
    backend: BackendStrategy,
    dask_chunks: DaskChunks | None,
    jax_device: JaxDeviceChoice | None,
    jax_device_index: int | None,
    latitude: float,
    longitude: float,
    height: float,
    start_time: str,
    duration_seconds: float,
    time_step_seconds: float,
    exposure_rule: Literal["full_cadence", "clip_last"],
    export_pol_convention: Literal["sum", "avg"] | None,
    export_feed_label_order: Literal["x_east", "x_north"] | None,
    uvfits_antenna_numbers: Literal["keep", "add_one"] | None,
    uvfits_precision: Literal["float32", "float64"] | None,
) -> None:
    """Run a simulation from CLI arguments and save one result artifact.

    --output and --format must agree, and the format must be able to hold the
    run. UVFITS needs evenly spaced channels as wide as their spacing, antennas
    numbered 0 to 16777216 (numbers above 254 bring a caution),
    antenna names of at most 8 ASCII characters and an ASCII telescope name,
    and it needs
    --uvfits-antenna-numbers when the numbers include 0 and --uvfits-precision
    for this command's default double-precision result. Measurement Set and
    UVFITS both need --export-pol-convention, and --export-feed-label-order
    when the feeds are linear. A refusal exits 1 before the simulation starts.
    """
    sys.exit(
        run_simulate_mode(
            antenna_layout=antenna_layout,
            telescope_name=telescope_name,
            default_diameter_m=default_diameter_m,
            correlations=correlations,
            frequencies=frequencies,
            channel_widths_mhz=channel_widths_mhz,
            sky_model=sky_model,
            vizier_host=vizier_host,
            output_frame=output_frame,
            healpix_pixel_measure=healpix_pixel_measure,
            pixel_sum_accuracy=pixel_sum_accuracy,
            output=output,
            output_format=output_format,
            backend=backend,
            dask_chunks=dask_chunks,
            jax_device=jax_device,
            jax_device_index=jax_device_index,
            latitude=latitude,
            longitude=longitude,
            height=height,
            start_time=start_time,
            duration_seconds=duration_seconds,
            time_step_seconds=time_step_seconds,
            exposure_rule=exposure_rule,
            export_pol_convention=export_pol_convention,
            export_feed_label_order=export_feed_label_order,
            uvfits_antenna_numbers=uvfits_antenna_numbers,
            uvfits_precision=uvfits_precision,
        )
    )


@cli.command()
@click.option(
    "-o",
    "--output",
    default="config.yaml",
    show_default=True,
    help="Output config file path",
)
def init(output: str) -> None:
    """Write a runnable starter config and the antenna layout it names.

    The layout file (antenna_layout.txt) is written next to the config, so
    the template validates and runs wherever it is created.
    """
    sys.exit(run_init_mode(output=output))


@cli.command()
@click.argument("config", type=click.Path())
def validate(config: str) -> None:
    """Check a configuration without loading sky or beam data or running it.

    Runs the schema and cross-field rules and the setup checks that need no
    data (instrument, baseline selection, receptors, Jones terms, beam
    assignments and squint plans, the m-mode public scope, workflow output
    settings), and lists what a run still builds or loads and can still
    reject. Exits 1 on any rejection.
    """
    sys.exit(run_validate_mode(config=config))


@cli.command()
@click.option(
    "--vizier-host",
    default=None,
    help=(
        "VizieR server to check, e.g. vizier.cfa.harvard.edu. VizieR has no "
        "default host; without this option it is not checked."
    ),
)
@click.pass_context
def status(ctx: click.Context, vizier_host: str | None) -> None:
    """Check network connectivity and service availability."""
    sys.exit(
        run_status_mode(verbose=ctx.obj.get("verbose", 0), vizier_host=vizier_host)
    )


cli.add_command(config_builder)
cli.add_command(view_command)


# ---------------------------------------------------------------------------
# Handler functions — parameters are direct (no Namespace)
# ---------------------------------------------------------------------------


@recorded_run(config_argument="config_flag")
def run_config_mode(
    config_flag: str | None,
    antenna_file: str | Path | None,
    sim_data_dir: str | Path | None,
    backend: BackendStrategy | None,
    verbose: int,
    quiet: bool,
    offline: bool | None = None,
    dask_chunks: DaskChunks | None = None,
    jax_device: JaxDeviceChoice | None = None,
    jax_device_index: int | None = None,
    export_pol_convention: Literal["sum", "avg"] | None = None,
    export_feed_label_order: Literal["x_east", "x_north"] | None = None,
    uvfits_antenna_numbers: Literal["keep", "add_one"] | None = None,
    uvfits_precision: Literal["float32", "float64"] | None = None,
) -> int:
    """Resolve one document, run its scientific state, then its workflow."""
    if quiet:
        level = logging.ERROR
    elif verbose >= 2:
        level = logging.DEBUG
    elif verbose >= 1:
        level = logging.INFO
    else:
        level = logging.INFO

    if not config_flag:
        click.echo("No configuration file specified")
        click.echo("Usage: radiosim --config config.yaml")
        return 1

    config_path = Path(config_flag)

    from radiosim.cli.workflow import (
        WorkflowOutputError,
        preflight_cli_workflow,
        render_workflow_error,
    )
    from radiosim.io.config_resolution import ConfigResolutionError
    from radiosim.io.result_errors import ResultIOError

    # Every name an ``except`` clause below reads is bound before the ``try``:
    # a failed import or a Ctrl-C inside it would otherwise surface as an
    # ``UnboundLocalError`` instead of the real error.
    try:
        from radiosim.io.config import load_config
        from radiosim.io.config_resolution import (
            InstrumentSourcePathOverride,
            SimulationOverrides,
            WorkflowOverrides,
        )

        antenna_override = (
            InstrumentSourcePathOverride(path=Path(antenna_file))
            if antenna_file is not None
            else None
        )
        bundle = load_config(
            config_path,
            overrides=SimulationOverrides(
                backend=backend,
                dask_chunks=dask_chunks,
                jax_device=jax_device,
                jax_device_index=jax_device_index,
                offline=offline,
                instrument_source=antenna_override,
            ),
            workflow_overrides=WorkflowOverrides(
                output_dir=None if sim_data_dir is None else Path(sim_data_dir),
                export_pol_convention=export_pol_convention,
                export_feed_label_order=export_feed_label_order,
                uvfits_antenna_numbers=uvfits_antenna_numbers,
                uvfits_precision=uvfits_precision,
            ),
            check_input_paths=True,
        )
        workflow = bundle.workflow
        workflow_plan = preflight_cli_workflow(
            workflow,
            runtime=bundle.runtime,
        )
    except ConfigResolutionError as error:
        from radiosim.cli.workflow import render_configuration_error

        render_configuration_error(error, command="config mode")
        return 1
    except (WorkflowOutputError, ResultIOError) as error:
        render_workflow_error(error, command="config mode")
        return 1
    except Exception as error:
        click.echo(f"Configuration setup failed: {error}")
        if verbose >= 2:
            import traceback

            traceback.print_exc()
        return 1

    if workflow_plan.declined:
        click.echo("Workflow declined; no simulation or output work was performed.")
        return 0

    from radiosim.utils.logging import (
        get_logger,
        print_info,
        print_success,
        setup_logging,
    )

    _ = setup_logging(level=level)
    logger = get_logger("radiosim.cli")
    print_info(f"Loading configuration from: {config_path}")

    from radiosim.api.simulator import Simulator

    simulator = Simulator.from_resolved(bundle)
    try:
        if workflow.save_results:
            try:
                from radiosim.io.result_format import export_choice_arguments

                simulator.check_result_format(
                    workflow.result_format,
                    **export_choice_arguments(
                        workflow.export_pol_convention,
                        workflow.uvfits_antenna_numbers,
                        workflow.uvfits_precision,
                        workflow.export_feed_label_order,
                    ),
                )
            except ResultIOError as error:
                render_workflow_error(error, command="config mode")
                return 1
        _ = simulator.run()
    except Exception as error:
        logger.error(f"Simulation failed: {error}")
        if verbose >= 2:
            import traceback

            traceback.print_exc()
        return 1

    try:
        from radiosim.cli.workflow import run_cli_workflow

        saved_files = run_cli_workflow(
            simulator,
            workflow,
            runtime=bundle.runtime,
            provenance=bundle.provenance,
            verbose=verbose,
            plan=workflow_plan,
        )
    except Exception as error:
        logger.error(f"CLI workflow failed: {error}")
        if verbose >= 2:
            import traceback

            traceback.print_exc()
        return 1

    for path in saved_files:
        print_info(f"Output: {path}")
    print_success("Done.")
    return 0


@recorded_run(config_argument=None)
def run_simulate_mode(
    antenna_layout: str,
    telescope_name: str,
    default_diameter_m: float | None,
    correlations: Literal["all", "cross", "auto"],
    frequencies: str,
    channel_widths_mhz: str,
    sky_model: str,
    output: str | None,
    output_format: str,
    backend: BackendStrategy,
    latitude: float,
    longitude: float,
    height: float,
    start_time: str,
    exposure_rule: Literal["full_cadence", "clip_last"],
    duration_seconds: float = 1.0,
    dask_chunks: DaskChunks | None = None,
    jax_device: JaxDeviceChoice | None = None,
    jax_device_index: int | None = None,
    time_step_seconds: float = 1.0,
    export_pol_convention: Literal["sum", "avg"] | None = None,
    export_feed_label_order: Literal["x_east", "x_north"] | None = None,
    uvfits_antenna_numbers: Literal["keep", "add_one"] | None = None,
    uvfits_precision: Literal["float32", "float64"] | None = None,
    vizier_host: str | None = None,
    output_frame: Literal["icrs", "galactic"] | None = None,
    healpix_pixel_measure: (
        Literal["catalogue_flux", "apparent_brightness"] | None
    ) = None,
    pixel_sum_accuracy: float | None = None,
) -> int:
    """Resolve typed scientific parameters, run, and save explicitly.

    ``vizier_host`` is the VizieR server of a VizieR sky model; it is
    required for one (there is no default) and refused for any other.
    ``output_frame`` is the map frame of a diffuse sky model, required for one
    (there is no default) and refused for any other.
    ``healpix_pixel_measure`` is ``visibility.healpix_pixel_measure``, required
    for a sky model solved as a HEALPix map and refused for any other.
    ``pixel_sum_accuracy`` is ``visibility.pixel_sum_accuracy``, required for a
    sky model solved as a HEALPix map and refused for any other.
    """
    from radiosim.utils.logging import get_logger, setup_logging

    _ = setup_logging()
    logger = get_logger("radiosim.cli")

    try:
        frequency_mhz = [float(value.strip()) for value in frequencies.split(",")]
    except ValueError:
        logger.error(f"Invalid frequencies format: {frequencies}")
        logger.info("Expected comma-separated numbers, e.g., '100,150,200'")
        return 1
    channel_frequencies_hz = tuple(value * 1e6 for value in frequency_mhz)
    try:
        width_mhz = [float(value.strip()) for value in channel_widths_mhz.split(",")]
    except ValueError:
        logger.error(f"Invalid channel widths format: {channel_widths_mhz}")
        logger.info("Expected comma-separated numbers, e.g., '1,1,1'")
        return 1
    if len(width_mhz) != len(frequency_mhz):
        logger.error(
            "--channel-widths-mhz must contain the same number of values "
            "as --frequencies"
        )
        return 1
    channel_widths_hz = tuple(value * 1e6 for value in width_mhz)

    logger.info(f"Running simulation with {len(frequency_mhz)} frequencies")
    logger.info(f"Antenna layout: {antenna_layout}")
    logger.info(f"Sky model: {sky_model}")

    # Every name an ``except`` clause below reads is bound before the ``try``:
    # a failed import or a Ctrl-C inside it would otherwise surface as an
    # ``UnboundLocalError`` instead of the real error.
    from radiosim.core.instrument_resolution import DiameterResolutionError
    from radiosim.io.config_resolution import ConfigResolutionError

    try:
        from pydantic import ValidationError

        from radiosim.api.simulator import Simulator
        from radiosim.core.sky.registry import loader_registry
        from radiosim.io.config import (
            PIXEL_SUM_ACCURACY_GUIDANCE,
            DaskExecutionConfig,
            ExecutionConfig,
            JaxExecutionConfig,
            PrecisionInput,
            SkyModelConfig,
            VisibilityConfig,
            schema_issues_from_validation_error,
        )
        from radiosim.io.config_resolution import ConfigSchemaError
        from radiosim.io.instrument_config import (
            BaselineSelectionConfig,
            InstrumentConfig,
            InstrumentLocationConfig,
            LayoutFileSourceConfig,
        )
        from radiosim.io.result_errors import ResultIOError
        from radiosim.io.result_format import (
            ResultFormat,
            default_result_name,
            preflight_result_target,
            require_result_dependencies,
        )
        from radiosim.utils.vizier_host import validate_vizier_host

        result_format = ResultFormat(output_format)
        if output is None:
            output = default_result_name(result_format)
        try:
            _ = preflight_result_target(
                output,
                result_format,
                overwrite=False,
            )
            require_result_dependencies(result_format)
        except ResultIOError as error:
            logger.error(f"Output refused before the simulation: {error}")
            return 1

        loader_name, defaults = loader_registry.resolve_request(sky_model, {})
        meta = loader_registry.meta(sky_model)
        source: dict[str, object] = {"kind": loader_name, **defaults}
        takes_host = "vizier_host" in (
            loader_registry.definition(loader_name).config_fields.values()
        )
        if takes_host:
            try:
                source["vizier_host"] = validate_vizier_host(
                    vizier_host, where="--vizier-host"
                )
            except ValueError as error:
                logger.error(str(error))
                return 1
        elif vizier_host is not None:
            logger.error(
                f"--vizier-host applies only to a VizieR sky model, not {sky_model!r}"
            )
            return 1
        takes_frame = "output_frame" in (
            loader_registry.definition(loader_name).config_fields.values()
        )
        if takes_frame:
            if output_frame is None:
                logger.error(
                    f"--output-frame is required with --sky-model {sky_model}: "
                    "icrs (rotate the Galactic map into ICRS at the model's native "
                    "NSIDE, then average it down) or galactic (keep the Galactic "
                    "pixels, average only). There is no default."
                )
                return 1
            source["output_frame"] = output_frame
        elif output_frame is not None:
            logger.error(
                f"--output-frame applies only to a diffuse sky model, not {sky_model!r}"
            )
            return 1
        is_healpix = meta["representations"][0] == "healpix_map"
        if is_healpix and healpix_pixel_measure is None:
            logger.error(
                f"--healpix-pixel-measure is required with --sky-model {sky_model}: "
                "catalogue_flux (a pixel keeps its flux when aberration moves it) or "
                "apparent_brightness (a pixel keeps its brightness and covers its "
                "apparent solid angle). There is no default."
            )
            return 1
        if not is_healpix and healpix_pixel_measure is not None:
            logger.error(
                "--healpix-pixel-measure applies only to a sky model solved as a "
                f"HEALPix map, not {sky_model!r}"
            )
            return 1
        if is_healpix and pixel_sum_accuracy is None:
            logger.error(
                f"--pixel-sum-accuracy is required with --sky-model {sky_model}. "
                f"{PIXEL_SUM_ACCURACY_GUIDANCE}. There is no default."
            )
            return 1
        if not is_healpix and pixel_sum_accuracy is not None:
            logger.error(
                "--pixel-sum-accuracy applies only to a HEALPix sky model, not "
                f"{sky_model!r}"
            )
            return 1
        try:
            instrument = InstrumentConfig(
                source=LayoutFileSourceConfig(
                    path=antenna_layout,
                    format="radiosim",
                    telescope_name=telescope_name,
                ),
                location=InstrumentLocationConfig(
                    latitude_deg=latitude,
                    longitude_deg=longitude,
                    height_m=height,
                ),
                default_diameter_m=default_diameter_m,
            )
            baseline_selection = BaselineSelectionConfig(correlations=correlations)
            sky_input = SkyModelConfig.model_validate(
                {
                    "flux_unit": "Jy",
                    "sources": [source],
                }
            )
            visibility = VisibilityConfig(
                sky_representation="healpix_map" if is_healpix else "point_sources",
                healpix_pixel_measure=healpix_pixel_measure,
                pixel_sum_accuracy=pixel_sum_accuracy,
            )
            if jax_device_index is not None and jax_device is None:
                from radiosim.io.config import ConfigIssue

                raise ConfigSchemaError(
                    [
                        ConfigIssue(
                            "execution.jax.device_index",
                            "jax_device_index_without_device",
                            "--jax-device-index needs --jax-device naming the "
                            "device kind it indexes.",
                            "Add --jax-device gpu or --jax-device tpu (with "
                            "--backend jax), or remove --jax-device-index.",
                        )
                    ]
                )
            execution = ExecutionConfig(
                backend=backend,
                precision=PrecisionInput(),
                dask=(
                    None
                    if dask_chunks is None
                    else DaskExecutionConfig(chunks=dask_chunks)
                ),
                jax=(
                    None
                    if jax_device is None
                    else JaxExecutionConfig(
                        device=jax_device, device_index=jax_device_index
                    )
                ),
            )
        except ValidationError as error:
            raise ConfigSchemaError(
                schema_issues_from_validation_error(error)
            ) from error

        simulator = Simulator.from_parameters(
            instrument=instrument,
            baseline_selection=baseline_selection,
            channel_frequencies_hz=channel_frequencies_hz,
            channel_widths_hz=channel_widths_hz,
            start_time=start_time,
            duration_seconds=duration_seconds,
            time_step_seconds=time_step_seconds,
            exposure_rule=exposure_rule,
            sky_model=sky_input,
            visibility=visibility,
            execution=execution,
        )

        # Only stated choices are passed, so other formats see no new argument.
        from radiosim.io.result_format import export_choice_arguments

        choices = export_choice_arguments(
            export_pol_convention,
            uvfits_antenna_numbers,
            uvfits_precision,
            export_feed_label_order,
        )
        try:
            simulator.check_result_format(result_format, **choices)
        except ResultIOError as error:
            logger.error(f"Output refused before the simulation: {error}")
            return 1

        _ = simulator.run()
        saved_path = simulator.save(
            output,
            format=result_format,
            overwrite=False,
            **choices,
        )

        logger.info(f"Results saved to: {saved_path}")
        return 0

    except ConfigResolutionError as error:
        from radiosim.cli.workflow import render_configuration_error

        render_configuration_error(error, command="simulate")
        return 1
    except DiameterResolutionError as error:
        logger.error(
            f"Simulation failed: {error}. Add a positive Diameter column or pass "
            "--default-diameter-m."
        )
        return 1
    except Exception as error:
        logger.error(f"Simulation failed: {error}")
        return 1


def run_init_mode(output: str) -> int:
    """Write a runnable starter configuration and its antenna layout."""
    from radiosim.io.config import DEFAULT_TEMPLATE_LAYOUT_NAME, create_default_config

    output_path = Path(output)
    layout_path = output_path.parent / DEFAULT_TEMPLATE_LAYOUT_NAME
    for path in (output_path, layout_path):
        if path.exists():
            print(f"File already exists: {path}")
            response = input("Overwrite? [y/N] ")
            if response.lower() != "y":
                print("Aborted.")
                return 1

    written = create_default_config(output_path)
    print(f"Created configuration: {written.config_path}")
    print(f"Created antenna layout: {written.layout_path}")
    print(
        "The template simulates a 5-antenna HERA-like array at the HERA site "
        "observing 10 synthetic test sources (no download) for 2 minutes in "
        "three 1 MHz channels at 100-102 MHz, with the rime solver on the "
        "numpy backend, offline."
    )
    print(
        "Running it writes the HDF5 result to "
        f"{written.result_dir}/visibilities.h5 (relative paths resolve "
        "against the configuration file's directory)."
    )
    print(f"Check it:  radiosim validate {written.config_path}")
    print(f"Run it:    radiosim --config {written.config_path}")
    return 0


def run_validate_mode(config: str) -> int:
    """Resolve a document and run the setup checks that need no data.

    Resolution collects every schema, semantic, unsupported and path issue at
    once.  A document that resolves then goes through ``Simulator.preflight``
    (the data-free checks of ``setup()`` and of the m-mode pre-solve gate) and
    through the workflow checks ``radiosim --config`` makes before any
    directory work.  Nothing is downloaded, no sky or beam file is loaded, no
    backend is allocated, and nothing is written.
    """
    from radiosim.io.config import load_config
    from radiosim.io.config_resolution import ConfigResolutionError

    try:
        bundle = load_config(config, check_input_paths=True)
    except ConfigResolutionError as error:
        from radiosim.cli.workflow import render_configuration_error

        render_configuration_error(error, command="validate")
        return 1

    from radiosim.api.simulator import Simulator
    from radiosim.cli.workflow import (
        check_workflow_document,
        render_preflight_failures,
        render_resolved_summary,
        unresolved_instrument_checks,
    )

    report = Simulator.from_resolved(bundle).preflight()
    workflow = bundle.workflow
    if report.instrument is None:
        report = unresolved_instrument_checks(workflow, report)
    failures: list[tuple[str, Exception]] = [
        (failure.stage, failure.error) for failure in report.failures
    ]
    failures.extend(
        ("workflow", error)
        for error in check_workflow_document(
            workflow, runtime=bundle.runtime, instrument=report.instrument
        )
    )
    if failures:
        render_preflight_failures(
            failures,
            command="validate",
            withheld=report.withheld,
            deferred=report.deferred,
        )
        return 1

    render_resolved_summary(bundle, report)
    return 0


def run_status_mode(verbose: int = 0, vizier_host: str | None = None) -> int:
    """Check and display whether each network service answers at its own host.

    VizieR is checked at ``vizier_host`` (``--vizier-host``); it has no
    default host, so without one its row says so and it is not checked.
    """
    from rich.panel import Panel
    from rich.table import Table

    from radiosim.utils.logging import console, setup_logging
    from radiosim.utils.network import (
        SERVICE_DISPLAY_NAMES,
        SERVICE_ENDPOINTS,
        check_all_services,
        service_endpoint,
    )
    from radiosim.utils.vizier_host import validate_vizier_host

    _ = setup_logging(level=logging.DEBUG if verbose >= 2 else logging.INFO)

    console.print()
    if vizier_host is not None:
        try:
            vizier_host = validate_vizier_host(vizier_host, where="--vizier-host")
        except ValueError as exc:
            console.print(f"[red]{exc}[/red]")
            return 2
    with console.status("Checking network connectivity..."):
        net_status = check_all_services(vizier_host=vizier_host)

    table = Table(show_header=True, header_style="bold cyan", padding=(0, 1))
    table.add_column("Service", style="white")
    table.add_column("Endpoint", style="dim")
    table.add_column("Status")

    # One row per service, each checked at its own host
    for name in SERVICE_ENDPOINTS:
        if name == "vizier" and vizier_host is None:
            host = "no host stated (--vizier-host)"
        else:
            host, _port = service_endpoint(
                name, host=vizier_host if name == "vizier" else None
            )
        available = net_status.service_available(name)
        display = SERVICE_DISPLAY_NAMES.get(name, name)
        if available is True:
            svc_status = "[green]Reachable[/green]"
        elif available is False:
            svc_status = "[red]Unreachable[/red]"
        else:
            svc_status = "[dim]Not checked[/dim]"
        table.add_row(display, host, svc_status)

    console.print(
        Panel(
            table,
            title="[bold]RadioSim Network Status[/bold]",
            border_style="cyan",
        )
    )

    # Device resources panel
    from radiosim.utils.device import get_device_resources

    with console.status("Detecting device resources..."):
        dev = get_device_resources()

    dev_table = Table(show_header=True, header_style="bold cyan", padding=(0, 1))
    dev_table.add_column("Resource", style="white")
    dev_table.add_column("Value")

    # OS
    dev_table.add_row(
        "OS",
        f"{dev.os_info.name} {dev.os_info.version} "
        f"({dev.os_info.architecture}, {dev.os_info.bits})",
    )

    # CPU
    cores_str = ""
    if dev.cpu.physical_cores is not None:
        cores_str = (
            f"{dev.cpu.physical_cores} physical / {dev.cpu.logical_cores} logical"
        )
    else:
        cores_str = f"{dev.cpu.logical_cores} logical"
    cpu_label = dev.cpu.model or dev.cpu.architecture
    dev_table.add_row("CPU", f"{cpu_label} ({dev.cpu.architecture}, {cores_str})")

    # RAM
    if dev.memory.total_gb is not None:
        ram_parts = [f"{dev.memory.total_gb:.2f} GB total"]
        if dev.memory.available_gb is not None:
            ram_parts.append(f"{dev.memory.available_gb:.2f} GB available")
        dev_table.add_row("RAM", ", ".join(ram_parts))
    else:
        dev_table.add_row("RAM", "[dim]Unknown (install psutil for detection)[/dim]")

    # Storage
    dev_table.add_row(
        "Storage",
        f"{dev.storage.free_gb:.2f} GB free / {dev.storage.total_gb:.2f} GB total",
    )

    # GPU(s)
    if dev.gpus:
        for i, gpu in enumerate(dev.gpus):
            label = "GPU" if i == 0 else ""
            parts = [gpu.name or gpu.vendor]
            details: list[str] = []
            if gpu.vram_total_gb is not None:
                details.append(f"{gpu.vram_total_gb:.1f} GB VRAM")
            if gpu.cores is not None:
                details.append(f"{gpu.cores} cores")
            if gpu.metal_support:
                details.append(gpu.metal_support)
            if gpu.cuda_driver:
                details.append(f"Driver {gpu.cuda_driver}")
            if details:
                parts.append(f"({', '.join(details)})")
            dev_table.add_row(label, " ".join(parts))
    else:
        dev_table.add_row("GPU", "[dim]None detected[/dim]")

    console.print(
        Panel(
            dev_table,
            title="[bold]RadioSim Device Resources[/bold]",
            border_style="cyan",
        )
    )
    console.print()
    return 0


cli.add_command(runs)


def main() -> None:
    """Main entry point for the CLI."""
    cli()


if __name__ == "__main__":
    main()
