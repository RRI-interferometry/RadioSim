"""Target-contract tests for the typed parameter-driven simulate command."""

from __future__ import annotations

import pytest
from click.testing import CliRunner

from radiosim.cli.main import cli
from radiosim.io.result_format import ResultFormat
from tests.fixtures.configs import write_minimal_antenna_file


def _simulate_args(antenna_path, *extra: str) -> list[str]:
    return [
        "simulate",
        "--antenna-layout",
        str(antenna_path),
        "--telescope-name",
        "CLI Array",
        "--default-diameter-m",
        "14",
        "--frequencies",
        "100,101.5,108",
        "--channel-widths-mhz",
        "1,0.5,2",
        "--latitude",
        "-30.72152",
        "--longitude",
        "21.4283",
        "--height",
        "1051.69",
        "--start-time",
        "2025-01-01T00:00:00",
        "--exposure-rule",
        "full_cadence",
        "--output",
        str(antenna_path.parent / "direct-result"),
        *extra,
    ]


def test_simulate_uses_typed_parameters_and_preserves_nonuniform_hz(
    tmp_path, recording_simulator
):
    antenna_path = write_minimal_antenna_file(tmp_path)
    output_path = tmp_path / "output-summary"

    result = CliRunner().invoke(
        cli,
        _simulate_args(
            antenna_path,
            "--sky-model",
            "test",
            "--output",
            str(output_path),
            "--format",
            "summary_json",
            "--backend",
            "numpy",
        ),
    )

    assert result.exit_code == 0, result.output
    simulator = recording_simulator.instances[0]
    assert simulator.config.frequency.channel_frequencies_hz == (
        100e6,
        101.5e6,
        108e6,
    )
    assert simulator.config.frequency.channel_widths_hz == (1e6, 0.5e6, 2e6)
    assert simulator.save_calls == [
        (
            (str(output_path),),
            {"format": ResultFormat.SUMMARY_JSON, "overwrite": False},
        )
    ]


@pytest.mark.parametrize(
    ("sky_alias", "kind", "representation"),
    [
        ("test", "test_sources", "point_sources"),
        ("gsm", "diffuse_sky", "healpix_map"),
    ],
)
def test_simulate_resolves_registered_sky_alias_to_typed_inputs(
    tmp_path, recording_simulator, sky_alias, kind, representation
):
    antenna_path = write_minimal_antenna_file(tmp_path)

    host = ["--vizier-host", "vizier.example.invalid"] if sky_alias == "gleam" else []
    frame = (
        [
            "--output-frame",
            "galactic",
            "--healpix-pixel-measure",
            "apparent_brightness",
            "--pixel-sum-accuracy",
            "0.003",
        ]
        if sky_alias == "gsm"
        else []
    )
    result = CliRunner().invoke(
        cli, _simulate_args(antenna_path, "--sky-model", sky_alias, *host, *frame)
    )

    assert result.exit_code == 0, result.output
    simulator = recording_simulator.instances[0]
    assert simulator.config.sky_model.sources[0].kind == kind
    assert simulator.config.visibility["sky_representation"] == representation
    if sky_alias == "gsm":
        assert (
            simulator.config.sky_model.sources[0].options["output_frame"] == "galactic"
        )
        assert (
            simulator.config.visibility["healpix_pixel_measure"]
            == "apparent_brightness"
        )
        assert simulator.config.visibility["pixel_sum_accuracy"] == 0.003
    else:
        assert "pixel_sum_accuracy" not in simulator.config.visibility


def test_simulate_requires_the_diffuse_output_frame(tmp_path, recording_simulator):
    """``--sky-model gsm`` without ``--output-frame`` exits 1 before any run
    (parent: no such option, the map was rotated into ICRS silently)."""
    antenna_path = write_minimal_antenna_file(tmp_path)
    result = CliRunner().invoke(cli, _simulate_args(antenna_path, "--sky-model", "gsm"))
    assert result.exit_code == 1
    assert "--output-frame is required with --sky-model gsm" in result.output
    assert recording_simulator.instances == []


def test_simulate_requires_the_pixel_sum_accuracy_of_a_map(
    tmp_path, recording_simulator
):
    """``--sky-model gsm`` without it names the option and what its values buy."""
    antenna_path = write_minimal_antenna_file(tmp_path)
    arguments = _simulate_args(
        antenna_path,
        "--sky-model",
        "gsm",
        "--output-frame",
        "icrs",
        "--healpix-pixel-measure",
        "catalogue_flux",
    )

    result = CliRunner().invoke(cli, arguments)

    assert result.exit_code == 1
    output = " ".join(result.output.split())  # the log wraps at the terminal width
    assert "--pixel-sum-accuracy is required with --sky-model gsm" in output
    assert "64 at 0.01 and 512 at 0.001" in output
    assert recording_simulator.instances == []


def test_simulate_refuses_a_pixel_sum_accuracy_for_a_point_sky(
    tmp_path, recording_simulator
):
    antenna_path = write_minimal_antenna_file(tmp_path)
    result = CliRunner().invoke(
        cli, _simulate_args(antenna_path, "--pixel-sum-accuracy", "0.01")
    )
    assert result.exit_code == 1
    output = " ".join(result.output.split())
    assert "--pixel-sum-accuracy applies only to a HEALPix sky model" in output
    assert recording_simulator.instances == []


def test_simulate_refuses_an_output_frame_for_a_point_sky(
    tmp_path, recording_simulator
):
    antenna_path = write_minimal_antenna_file(tmp_path)
    result = CliRunner().invoke(
        cli, _simulate_args(antenna_path, "--output-frame", "icrs")
    )
    assert result.exit_code == 1
    assert "--output-frame applies only to a diffuse sky model" in result.output
    assert recording_simulator.instances == []


def test_simulate_refuses_a_catalogue_alias_without_its_conventions(
    tmp_path, recording_simulator
):
    """A catalogue load states its flux cut, flux quantity and spectral index,
    with no default, which the ``simulate`` flags do not carry: the alias is
    refused, naming them, before any simulation (a YAML document states
    them)."""
    antenna_path = write_minimal_antenna_file(tmp_path)
    result = CliRunner().invoke(
        cli,
        _simulate_args(
            antenna_path,
            "--sky-model",
            "gleam",
            "--vizier-host",
            "vizier.example.invalid",
        ),
    )
    assert result.exit_code != 0
    for field in ("flux_limit", "flux_quantity", "spectral_index"):
        assert field in result.output
    assert recording_simulator.instances == []


def test_simulate_default_sky_is_flat(tmp_path, recording_simulator):
    from radiosim.core.precision import PrecisionConfig
    from radiosim.core.sky import load_test_sources

    antenna_path = write_minimal_antenna_file(tmp_path)
    result = CliRunner().invoke(cli, _simulate_args(antenna_path))

    assert result.exit_code == 0, result.output
    (request,) = recording_simulator.instances[0].config.sky_model.sources
    assert request.kind == "test_sources"
    options = {k: v for k, v in request.options.items() if v is not None}
    assert "reference_frequency_hz" not in options
    sky = load_test_sources(**options, precision=PrecisionConfig.double())
    assert (sky.point.spectral_index == 0.0).all()


@pytest.mark.parametrize(
    "frequencies",
    ["100,100", "101,100", "0,100", "-1,100", "nan,100", "100,inf"],
)
def test_simulate_rejects_invalid_frequency_sequences_through_resolver(
    tmp_path, recording_simulator, frequencies
):
    antenna_path = write_minimal_antenna_file(tmp_path)
    args = _simulate_args(antenna_path)
    args[args.index("--frequencies") + 1] = frequencies
    count = len(frequencies.split(","))
    args[args.index("--channel-widths-mhz") + 1] = ",".join(["1"] * count)

    result = CliRunner().invoke(cli, args)

    assert result.exit_code == 1
    assert "obs_frequency.explicit.channel_frequencies_hz" in result.output
    assert recording_simulator.instances == []


def test_simulate_rejects_width_length_mismatch_before_simulator_construction(
    tmp_path,
    recording_simulator,
):
    antenna_path = write_minimal_antenna_file(tmp_path)
    args = _simulate_args(antenna_path)
    args[args.index("--channel-widths-mhz") + 1] = "1,1"

    result = CliRunner().invoke(cli, args)

    assert result.exit_code == 1
    assert "--channel-widths-mhz must contain the same number" in result.output
    assert recording_simulator.instances == []


def test_simulate_rejects_missing_antenna_before_simulator_construction(
    tmp_path, recording_simulator
):
    missing_antenna = tmp_path / "missing.txt"

    result = CliRunner().invoke(cli, _simulate_args(missing_antenna))

    assert result.exit_code == 1
    assert recording_simulator.instances == []
    assert "instrument.source.path" in result.output


def test_simulate_reports_missing_diameter_without_an_implicit_default(
    tmp_path,
):
    antenna_path = tmp_path / "missing-diameter.txt"
    antenna_path.write_text(
        "Name Number BeamID E N U\nANT0 0 0 0.0 0.0 0.0\nANT1 1 0 14.0 0.0 0.0\n",
        encoding="utf-8",
    )
    args = _simulate_args(antenna_path)
    default_index = args.index("--default-diameter-m")
    del args[default_index : default_index + 2]
    assert "--default-diameter-m" not in args

    result = CliRunner().invoke(cli, args)

    normalized_output = " ".join(result.output.split())
    assert result.exit_code == 1
    assert "incomplete antenna diameters" in normalized_output


def test_simulate_requires_explicit_location_and_start_time(
    tmp_path, recording_simulator
):
    antenna_path = write_minimal_antenna_file(tmp_path)

    result = CliRunner().invoke(
        cli,
        [
            "simulate",
            "--antenna-layout",
            str(antenna_path),
            "--telescope-name",
            "CLI Array",
            "--frequencies",
            "100,101",
            "--channel-widths-mhz",
            "1,1",
        ],
    )

    assert result.exit_code == 2
    assert "Missing option '--latitude'" in result.output
    assert recording_simulator.instances == []


def test_simulate_help_documents_required_observation_inputs():
    result = CliRunner().invoke(cli, ["simulate", "--help"])

    assert result.exit_code == 0
    for option in (
        "--telescope-name",
        "--latitude",
        "--longitude",
        "--height",
        "--start-time",
        "--channel-widths-mhz",
        "--exposure-rule",
    ):
        line = next(line for line in result.output.splitlines() if option in line)
        assert "required" in line.lower()
    assert "--duration-seconds" in result.output
    assert "--time-step-seconds" in result.output
    assert "--default-diameter-m" in result.output
    assert "--correlations" in result.output


def test_root_help_uses_real_native_layout_and_scopes_config_path_override():
    result = CliRunner().invoke(cli, ["--help"])

    assert result.exit_code == 0
    normalized = " ".join(result.output.split())
    assert "--antenna-layout antenna_layout_examples/hera_5.txt" in normalized
    assert "Path override for a config layout_file instrument source" in normalized
    assert "HERA65.csv" not in result.output


def test_direct_simulate_saves_exact_final_target_without_workflow_policy(
    tmp_path,
    recording_simulator,
):
    antenna_path = write_minimal_antenna_file(tmp_path)
    output = tmp_path / "must-not-exist"

    result = CliRunner().invoke(
        cli,
        _simulate_args(
            antenna_path,
            "--sky-model",
            "test",
            "--output",
            str(output),
        ),
    )

    assert result.exit_code == 0, result.output
    simulator = recording_simulator.instances[0]
    assert simulator.ran is True
    assert simulator.save_calls == [
        (
            (str(output),),
            {"format": ResultFormat.HDF5, "overwrite": False},
        )
    ]


def test_direct_simulate_rejects_legacy_json_with_exact_guidance(
    tmp_path,
    recording_simulator,
):
    antenna_path = write_minimal_antenna_file(tmp_path)

    result = CliRunner().invoke(
        cli,
        _simulate_args(antenna_path, "--format", "json"),
    )

    normalized = " ".join(result.output.split())
    assert result.exit_code == 2
    assert (
        "format 'json' was removed before v1.0 because it did not contain "
        "visibility data; use 'summary_json' for metadata or 'hdf5' for a "
        "lossless RadioSim result"
    ) in normalized
    assert recording_simulator.instances == []


def test_simulate_with_a_vizier_sky_needs_the_host(tmp_path, recording_simulator):
    antenna_path = write_minimal_antenna_file(tmp_path)
    result = CliRunner().invoke(
        cli, _simulate_args(antenna_path, "--sky-model", "gleam")
    )
    assert result.exit_code == 1
    assert "--vizier-host is required" in result.output
    assert recording_simulator.instances == []


def test_simulate_refuses_a_host_a_non_vizier_sky_would_not_use(
    tmp_path, recording_simulator
):
    antenna_path = write_minimal_antenna_file(tmp_path)
    result = CliRunner().invoke(
        cli,
        _simulate_args(
            antenna_path, "--sky-model", "test", "--vizier-host", "vizier.idia.ac.za"
        ),
    )
    assert result.exit_code == 1
    assert "--vizier-host applies only to a VizieR sky model" in result.output
    assert recording_simulator.instances == []
