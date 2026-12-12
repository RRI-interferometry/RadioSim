"""Contracts for shipped configs, docstrings, and runnable examples."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner

import radiosim
from radiosim.api import simulator as simulator_api
from radiosim.backends import base as backend_base
from radiosim.backends import dask_backend, get_backend, jax_backend
from radiosim.cli.main import cli
from radiosim.core import visibility, visibility_healpix
from radiosim.core.precision import PrecisionConfig
from radiosim.io import measurement_set
from radiosim.io.config import (
    RadioSimConfig,
    SkyModelConfig,
    create_default_config,
    dump_config,
    load_config,
)
from radiosim.simulator import base as simulator_base
from radiosim.simulator import rime as rime_simulator

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
SHIPPED_CONFIGS = (
    REPOSITORY_ROOT / "configs" / "config.yaml",
    REPOSITORY_ROOT / "configs" / "realistic_foreground_example.yaml",
    REPOSITORY_ROOT / "configs" / "receptor_circular_example.yaml",
    REPOSITORY_ROOT / "antenna_layout_examples" / "example_telescope_config.yaml",
)
CURRENT_API_SURFACES = (
    REPOSITORY_ROOT / "README.md",
    REPOSITORY_ROOT / "docs" / "index.rst",
    REPOSITORY_ROOT / "docs" / "quickstart.rst",
    REPOSITORY_ROOT / "docs" / "agent_guide.rst",
    REPOSITORY_ROOT / "docs" / "user_guide" / "configuration.rst",
    REPOSITORY_ROOT / "docs" / "user_guide" / "configuration_support.rst",
    REPOSITORY_ROOT / "docs" / "user_guide" / "instrument_resolution.rst",
    REPOSITORY_ROOT / "docs" / "user_guide" / "backends.rst",
    REPOSITORY_ROOT / "docs" / "user_guide" / "beam_models.rst",
    REPOSITORY_ROOT / "docs" / "user_guide" / "sky_models.rst",
    REPOSITORY_ROOT / "docs" / "user_guide" / "jones_matrices.rst",
    REPOSITORY_ROOT / "docs" / "installation.rst",
    REPOSITORY_ROOT / "docs" / "api" / "simulator.rst",
    REPOSITORY_ROOT / "docs" / "api" / "io.rst",
    REPOSITORY_ROOT / "docs" / "api" / "jones.rst",
    REPOSITORY_ROOT / "docs" / "api" / "backends.rst",
    REPOSITORY_ROOT / "docs" / "api" / "core.rst",
    REPOSITORY_ROOT / "examples" / "README.md",
    REPOSITORY_ROOT / "examples" / "scripts" / "simple_simulation.py",
    REPOSITORY_ROOT / "antenna_layout_examples" / "README_antenna_formats.md",
)


@pytest.mark.parametrize("config_path", SHIPPED_CONFIGS, ids=lambda path: path.name)
def test_shipped_config_uses_strict_schema_and_resolves(config_path):
    document = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    input_config = RadioSimConfig.model_validate(document)
    bundle = load_config(config_path)

    assert input_config.obs_frequency.mode in {"grid", "explicit"}
    assert type(document["instrument"]) is dict
    assert document["instrument"]["source"]["kind"] in {
        "layout_file",
        "known_telescope",
    }
    assert "telescope" not in document
    assert "antenna_layout" not in document
    assert "location" not in document
    assert "feeds" not in document
    assert set(document["baseline_selection"]) <= {
        "correlations",
        "length_filter",
        "azimuth_ranges_deg",
    }
    assert document["beams"] == {
        "mode": "analytic",
        "model": {
            "kind": "circular_aperture",
            "taper": {"kind": "gaussian", "edge_taper_db": 10.0},
        },
    }
    assert bundle.runtime.beams.mode == "analytic"
    assert bundle.runtime.frequency.channel_frequencies_hz
    assert bundle.runtime.frequency.channel_widths_hz
    assert bundle.provenance.source.config_path == config_path.resolve()


def test_default_config_generator_emits_tier1_input_shape(tmp_path):
    output = tmp_path / "generated.yaml"

    written = create_default_config(output)
    document = yaml.safe_load(output.read_text(encoding="utf-8"))
    config = RadioSimConfig.model_validate(document)

    assert written.config_path == output
    assert written.layout_path == tmp_path / "antenna_layout.txt"
    assert written.layout_path.is_file()
    assert document["instrument"]["source"]["path"] == "antenna_layout.txt"
    assert document["obs_frequency"]["mode"] == "explicit"
    assert document["execution"]["backend"] == "numpy"
    assert document["execution"]["offline"] is True
    assert document["workflow"]["save_results"] is True
    assert config.obs_frequency.channel_frequencies_hz == (
        100_000_000.0,
        101_000_000.0,
        102_000_000.0,
    )
    assert config.obs_frequency.channel_widths_hz == (1_000_000.0,) * 3
    assert load_config(output, check_input_paths=True).workflow.save_results


def test_default_config_generator_writes_a_flat_sky(tmp_path):
    output = tmp_path / "generated.yaml"
    _ = create_default_config(output)
    (source,) = yaml.safe_load(output.read_text(encoding="utf-8"))["sky_model"][
        "sources"
    ]
    assert source["kind"] == "test_sources"
    assert source["spectral_index"] == 0.0
    assert "reference_frequency_hz" not in source


def test_shipped_input_model_serializes_and_reloads_at_input_boundary(tmp_path):
    source = REPOSITORY_ROOT / "configs" / "config.yaml"
    input_config = RadioSimConfig.model_validate(
        yaml.safe_load(source.read_text(encoding="utf-8"))
    )
    output = tmp_path / "round-trip.yaml"

    dump_config(input_config, output)
    reloaded_input = RadioSimConfig.model_validate(
        yaml.safe_load(output.read_text(encoding="utf-8"))
    )
    resolved = load_config(output, check_input_paths=False)

    assert reloaded_input == input_config
    assert resolved.runtime.frequency.channel_frequencies_hz
    assert resolved.runtime.frequency.channel_widths_hz


def test_simple_example_help_and_offline_smoke(tmp_path):
    script = REPOSITORY_ROOT / "examples" / "scripts" / "simple_simulation.py"

    help_result = subprocess.run(
        [sys.executable, str(script), "--help"],
        cwd=tmp_path,
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert help_result.returncode == 0, help_result.stderr
    assert "--progress" in help_result.stdout
    assert "--dask-chunks" in help_result.stdout
    assert "--save" not in help_result.stdout
    assert "--plot" not in help_result.stdout

    smoke_result = subprocess.run(
        [sys.executable, str(script)],
        cwd=tmp_path,
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert smoke_result.returncode == 0, smoke_result.stderr
    assert "Simulation complete" in smoke_result.stdout
    assert "Visibility shape (T, B, F, C): (1, 15, 2, 4)" in smoke_result.stdout
    assert not (tmp_path / "simulation_output").exists()


def test_notebook_source_uses_current_public_api_and_has_no_stale_outputs():
    notebook_path = REPOSITORY_ROOT / "examples" / "notebooks" / "01_basic_usage.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    source = "\n".join(
        "".join(cell.get("source", ()))
        for cell in notebook["cells"]
        if cell.get("cell_type") == "code"
    )

    assert "Simulator.from_parameters(" in source
    assert "channel_widths_hz=" in source
    assert "instrument=instrument" in source
    assert "baseline_selection=baseline_selection" in source
    assert "antenna_layout=" not in source
    assert "antenna_diameter_m=" not in source
    assert "Simulator(config=" not in source
    assert '"frequencies_hz"' not in source
    assert "Simulator.from_config(" not in source
    assert "simulator._" not in source
    assert ".benchmark(" not in source
    assert "result = simulator.run(" in source
    assert "result.visibilities" in source
    assert "result.stokes_i()" in source
    assert "simulator.result" in source
    assert 'results["visibilities"]' not in source
    assert "simulator.save(" not in source
    assert "simulator.plot(" not in source
    for cell in notebook["cells"]:
        assert cell.get("id")
        if cell.get("cell_type") == "code":
            assert cell.get("execution_count") is None
            assert cell.get("outputs") == []


@pytest.mark.parametrize("path", CURRENT_API_SURFACES, ids=lambda path: path.name)
def test_current_docs_do_not_present_removed_simulator_patterns(path):
    text = path.read_text(encoding="utf-8")

    assert 'Simulator.from_config("' not in text
    assert "Simulator(config=" not in text
    assert "Simulator(backend=" not in text
    assert "sim = Simulator()" not in text
    assert '"frequencies_hz":' not in text
    assert "use_pyuvdata_telescope" not in text
    assert "use_pyuvdata_antennas" not in text
    assert "antenna_file_format: pyuvdata" not in text
    assert "antenna_file_format: casa" not in text


@pytest.mark.parametrize("path", SHIPPED_CONFIGS, ids=lambda path: path.name)
def test_tier4g_shipped_configs_declare_only_active_workflow_fields(path):
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    workflow = document["workflow"]

    assert "angle_unit" not in workflow
    assert "sky_model_frequency_hz" not in workflow
    assert workflow["visibility_phase_unit"] in {"radians", "degrees"}


def test_public_docstrings_do_not_overstate_gpu_or_performance_support():
    assert "full polarization support" not in (radiosim.__doc__ or "")
    assert "GPU acceleration" not in (radiosim.__doc__ or "")
    assert "10-20x" not in (PrecisionConfig.extended.__doc__ or "")


def test_active_instrument_integration_docstrings_match_public_contract():
    rendered = "\n".join(
        (
            simulator_api.Simulator.__doc__ or "",
            visibility.__doc__ or "",
            visibility.calculate_visibility.__doc__ or "",
            visibility_healpix.calculate_visibility_healpix.__doc__ or "",
            measurement_set.__doc__ or "",
            simulator_base.VisibilitySimulator.__doc__ or "",
            rime_simulator.RIMESimulator.__doc__ or "",
        )
    )

    assert "all-baseline inventory" not in rendered
    assert "Supports both beam FITS files" not in rendered
    assert "CPU/GPU/TPU acceleration" not in rendered
    assert "antennas=results" not in rendered
    assert "baselines=results" not in rendered
    assert "location=results" not in rendered
    assert "_instrument_state" not in rendered
    assert "10-50× speedup" not in rendered
    assert "Calculate visibilities with GPU acceleration" not in rendered


def test_root_cli_help_does_not_claim_end_to_end_gpu_support():
    result = CliRunner().invoke(cli, ["--help"])

    assert result.exit_code == 0
    assert "GPU support" not in result.output


def test_active_backend_autodoc_avoids_unverified_acceleration_claims():
    rendered_docstrings = "\n".join(
        text
        for text in (
            get_backend.__doc__,
            backend_base.__doc__,
            backend_base.ArrayBackend.__doc__,
            jax_backend.__doc__,
            jax_backend.JAXBackend.__doc__,
            jax_backend.JAXBackend.matmul.__doc__,
            dask_backend.__doc__,
            dask_backend.DaskBackend.__doc__,
        )
        if text
    )

    for unsupported_claim in (
        "2-10x speedup",
        "10-100x speedup",
        "universal hardware acceleration",
        "Universal hardware support",
        "NumbaBackend: CPU/GPU",
        "DaskBackend: CPU/GPU",
        "GPU support via CUDA",
        "Matrix multiplication (GPU-accelerated)",
    ):
        assert unsupported_claim not in rendered_docstrings


def test_tier5g_shipped_receptor_sample_declares_a_circular_array():
    path = REPOSITORY_ROOT / "configs" / "receptor_circular_example.yaml"
    document = yaml.safe_load(path.read_text(encoding="utf-8"))

    config = RadioSimConfig.model_validate(document)
    bundle = load_config(path)

    assert document["receptors"]["default"]["basis"] == "circular"
    assert document["receptors"]["output_basis"] == "auto"
    assert config.receptors.default.basis == "circular"
    assert config.receptors.default.feed_rotation_deg == 0.0
    assert config.receptors.overrides == ()
    assert config.receptors.output_basis == "auto"
    assert bundle.runtime.receptors.output_basis == "auto"
    assert document["execution"]["offline"] is True


def test_tier5g_default_shipped_sample_spells_out_the_linear_default():
    document = yaml.safe_load(
        (REPOSITORY_ROOT / "configs" / "config.yaml").read_text(encoding="utf-8")
    )

    config = RadioSimConfig.model_validate(document)

    assert document["receptors"]["default"]["basis"] == "linear"
    assert (
        config.receptors
        == RadioSimConfig.model_validate(
            {key: value for key, value in document.items() if key != "receptors"}
        ).receptors
    )


def test_custom_sky_alias_documentation_uses_strict_options_envelope():
    config = SkyModelConfig.model_validate(
        {
            "sources": [
                {"kind": "gsm2016", "options": {"nside": 128, "output_frame": "icrs"}},
                {
                    "kind": "gsm2016",
                    "options": {
                        "model": "haslam",
                        "nside": 64,
                        "output_frame": "icrs",
                        "haslam_spectral_index": -2.6,
                        "cmb_brightness": "rayleigh_jeans",
                    },
                },
            ]
        }
    )

    assert config.sources[0].options["nside"] == 128
    assert config.sources[1].options["model"] == "haslam"
