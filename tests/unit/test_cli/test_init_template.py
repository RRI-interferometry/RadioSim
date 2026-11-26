"""The unedited ``radiosim init`` template validates, runs, and writes a result."""

from __future__ import annotations

from pathlib import Path

import pytest
from click.testing import CliRunner

from radiosim.cli.main import cli


def test_unedited_init_template_validates_runs_and_writes_a_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = tmp_path / "project"
    project.mkdir()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    config_path = project / "starter.yaml"
    runner = CliRunner()

    created = runner.invoke(cli, ["init", "--output", str(config_path)])

    assert created.exit_code == 0, created.output
    layout_path = project / "antenna_layout.txt"
    assert config_path.is_file()
    assert layout_path.is_file()
    result_path = project / "output" / "starter" / "visibilities.h5"
    assert f"Created antenna layout: {layout_path}" in created.output
    assert str(result_path) in created.output
    assert "10 synthetic test sources" in created.output

    # Relative paths resolve against the template's directory, not the cwd,
    # so it validates and runs from anywhere.
    monkeypatch.chdir(elsewhere)
    validated = runner.invoke(cli, ["validate", str(config_path)])
    assert validated.exit_code == 0, validated.output
    assert "Checked: instrument (5 antennas)" in validated.output

    ran = runner.invoke(cli, ["--config", str(config_path)])
    assert ran.exit_code == 0, ran.output
    assert result_path.is_file()
    assert not (elsewhere / "output").exists()

    from radiosim.io.hdf5 import load_result_hdf5

    result = load_result_hdf5(result_path)
    assert result.visibilities.shape == (2, 15, 3, 4)

    # A second run of the unedited template must not be refused because the
    # first run's directory exists: it publishes the next free suffix.
    again = runner.invoke(cli, ["--config", str(config_path)])
    assert again.exit_code == 0, again.output
    assert (project / "output" / "starter-001" / "visibilities.h5").is_file()
    assert result_path.is_file()


def test_init_refuses_to_overwrite_the_layout_without_confirmation(
    tmp_path: Path,
) -> None:
    layout_path = tmp_path / "antenna_layout.txt"
    layout_path.write_text("user layout\n", encoding="utf-8")

    created = CliRunner().invoke(
        cli, ["init", "--output", str(tmp_path / "config.yaml")], input="n\n"
    )

    assert created.exit_code == 1
    assert f"File already exists: {layout_path}" in created.output
    assert layout_path.read_text(encoding="utf-8") == "user layout\n"
    assert not (tmp_path / "config.yaml").exists()
