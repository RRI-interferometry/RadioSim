"""Output refusals that precede the simulation, and one known not to.

The solver is watched, not replaced: the spy counts entries to the direct-sum
``solve`` and then runs it, so a refusal that came only after the computation
would leave a count of one and fail here.  A NUL in an antenna name is refused
when the instrument is resolved, for every format.  A character outside
printable ASCII in a UVFITS HISTORY line is escaped, not refused.
"""

from __future__ import annotations

import importlib
import json
import os
import warnings
from pathlib import Path
from typing import Any

import pytest
from astropy.io import fits
from click.testing import CliRunner

from radiosim import Simulator
from radiosim.cli.main import cli
from radiosim.io.result_errors import FormatRepresentationError, OutputPathError
from radiosim.io.result_format import ResultFormat, preflight_result_target
from radiosim.io.uvfits import UvfitsAntennaNumberWarning
from radiosim.simulator.rime import RIMESimulator
from tests.fixtures.configs import valid_config_mapping, write_config_yaml
from tests.support.uvfits_choices import (
    SUM_CONVENTION_OPTIONS,
    UVFITS_KEEP_FLOAT64_OPTIONS,
)


@pytest.fixture
def solver_entries(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    entries: list[str] = []
    solve = RIMESimulator.solve

    def watched(self: RIMESimulator, request: Any) -> Any:
        entries.append("solve")
        return solve(self, request)

    monkeypatch.setattr(RIMESimulator, "solve", watched)
    return entries


def _layout(
    tmp_path: Path,
    *,
    second_number: int = 1,
    second_name: str = "ANT1",
    diameter_m: str = "14.0",
    count: int = 2,
) -> Path:
    rows = [f"ANT0 0 0 0.0 0.0 0.0 {diameter_m}"]
    rows.append(f"{second_name} {second_number} 0 14.0 0.0 0.0 {diameter_m}")
    rows.extend(
        f"A{number} {number} 0 {14.0 * number} 0.0 0.0 {diameter_m}"
        for number in range(2, count)
    )
    path = tmp_path / "layout.txt"
    path.write_text(
        "Name Number BeamID E N U Diameter\n" + "\n".join(rows) + "\n",
        encoding="utf-8",
    )
    return path


def _simulate(
    layout: Path,
    *extra: str,
    frequencies: str = "100,101,102",
    widths: str = "1,1,1",
    telescope: str = "CLI Array",
    uvfits_choices: bool = True,
) -> Any:
    # An MS or UVFITS run states the choices that reproduce the file written
    # before they were required (the convention ``sum``; for UVFITS, the
    # layouts here number from 0, and simulate's default output precision is
    # float64), unless the test states its own.
    if (
        uvfits_choices
        and ("uvfits" in extra or "ms" in extra)
        and "--export-pol-convention" not in extra
    ):
        extra = (*extra, *SUM_CONVENTION_OPTIONS)
    if (
        uvfits_choices
        and "uvfits" in extra
        and not any(option.startswith("--uvfits-") for option in extra)
    ):
        extra = (*extra, *UVFITS_KEEP_FLOAT64_OPTIONS)
    return CliRunner().invoke(
        cli,
        [
            "simulate",
            "--antenna-layout",
            str(layout),
            "--telescope-name",
            telescope,
            "--frequencies",
            frequencies,
            "--channel-widths-mhz",
            widths,
            "--latitude",
            "-30.7",
            "--longitude",
            "21.4",
            "--height",
            "1051.69",
            "--start-time",
            "2025-01-01T00:00:00",
            "--exposure-rule",
            "full_cadence",
            *extra,
        ],
    )


def _flat(output: str) -> str:
    return " ".join(output.split())


def test_omitted_output_takes_the_extension_of_the_format(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    layout = _layout(tmp_path)
    for output_format, name in (
        (None, "visibilities.h5"),
        ("hdf5", "visibilities.h5"),
        ("summary_json", "visibilities.summary.json"),
        ("ms", "visibilities.ms"),
        ("uvfits", "visibilities.uvfits"),
    ):
        work = tmp_path / f"work-{output_format}"
        work.mkdir()
        monkeypatch.chdir(work)

        result = _simulate(
            layout, *(() if output_format is None else ("--format", output_format))
        )

        assert result.exit_code == 0, result.output
        assert [path.name for path in work.iterdir()] == [name]


@pytest.mark.parametrize(
    ("arguments", "advice"),
    [
        (("--format", "summary_json", "--output", "result.json"), ["result.summary"]),
        (("--format", "summary_json", "--output", "r.h5"), ["r.summary.json", "hdf5"]),
        (("--format", "uvfits", "--output", "r.ms"), ["'r.uvfits'", "'ms'"]),
        (("--format", "ms", "--output", "run.v1"), ["'run_v1.ms'"]),
        (("--output", "r.uvfits"), ["'r.h5'", "format 'uvfits'"]),
        (("--output", "run.v1.h5"), ["one exact .h5", "'run_v1.h5'"]),
        (("--format", "ms", "--output", "run.v1.ms"), ["'run_v1.ms'"]),
        (("--format", "uvfits", "--output", "run.v1.uvfits"), ["'run_v1.uvfits'"]),
    ],
)
def test_output_and_format_must_agree_before_the_simulation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    solver_entries: list[str],
    arguments: tuple[str, ...],
    advice: list[str],
) -> None:
    layout = _layout(tmp_path)
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)

    result = _simulate(layout, *arguments)

    flat = _flat(result.output)
    assert result.exit_code == 1
    assert solver_entries == []
    assert "Output refused before the simulation" in flat
    assert "Simulation failed" not in flat
    # The path may be wrapped by the logger, so compare without spaces.
    for text in advice:
        assert text.replace(" ", "") in flat.replace(" ", ""), flat
    assert list(work.iterdir()) == []


_REFUSALS: dict[str, tuple[dict[str, Any], dict[str, str], str]] = {
    # The command line the CLI help and the README print as their example.
    "documented_example": (
        {},
        {"frequencies": "100,150,200", "widths": "1,1,1"},
        "spacing must equal channel width",
    ),
    "unequal_widths": (
        {},
        {"frequencies": "100,101,102", "widths": "1,1,2"},
        "equal channel widths",
    ),
    # pyuvdata reads back numbers up to 2**24 exactly, not beyond.
    "antenna_number_beyond_2_24": (
        {"second_number": 16_777_217},
        {},
        "0..16777216",
    ),
    "nine_character_name": (
        {"second_name": "ANTENNA_1"},
        {},
        "at most 8 ASCII characters",
    ),
    "non_ascii_name": ({"second_name": "Ä1"}, {}, "at most 8 ASCII characters"),
    # pyuvdata's reader deletes these two from every name it reads back.
    "name_with_exclamation_mark": (
        {"second_name": "AB!C"},
        {},
        "must not contain '!' or BEL",
    ),
    "name_with_bel": ({"second_name": "A\x07B"}, {}, "must not contain '!' or BEL"),
    # float32 holds 14.6 to 4e-7 m; this one it holds only as zero.
    "diameter_below_single_precision": (
        {"diameter_m": "1e-46"},
        {},
        "positive finite single-precision value",
    ),
    "non_ascii_telescope": ({}, {"telescope": "Télescope"}, "name must be ASCII"),
}


@pytest.mark.parametrize("case", sorted(_REFUSALS))
def test_simulate_refuses_an_unrepresentable_uvfits_run_before_it(
    tmp_path: Path,
    solver_entries: list[str],
    case: str,
) -> None:
    layout_options, run_options, message = _REFUSALS[case]
    layout = _layout(tmp_path, **layout_options)
    target = tmp_path / "result.uvfits"

    result = _simulate(
        layout, "--format", "uvfits", "--output", str(target), **run_options
    )

    flat = _flat(result.output)
    assert result.exit_code == 1
    assert solver_entries == []
    assert "Output refused before the simulation" in flat
    assert message in flat
    assert not target.exists()


def test_simulate_writes_a_uvfits_file_of_256_antennas(
    tmp_path: Path,
    solver_entries: list[str],
) -> None:
    # 1 to 255 antennas were required before; pyuvdata writes the numbers in
    # ANTENNA1 and ANTENNA2 and reads every antenna back.
    uvdata_class: Any = importlib.import_module("pyuvdata").UVData
    layout = _layout(tmp_path, count=256)
    target = tmp_path / "result.uvfits"

    result = _simulate(
        layout,
        "--format",
        "uvfits",
        "--output",
        str(target),
        frequencies="100",
        widths="1",
    )

    assert result.exit_code == 0, result.output
    assert solver_entries == ["solve"]
    uvdata: Any = uvdata_class.from_file(str(target))
    assert uvdata.telescope.Nants == 256
    assert sorted(uvdata.telescope.antenna_numbers.tolist()) == list(range(256))
    assert uvdata.Nbls == 256 * 257 // 2


@pytest.mark.parametrize(
    ("output_format", "suffix"),
    [
        ("hdf5", ".h5"),
        ("summary_json", ".summary.json"),
        ("ms", ".ms"),
        ("uvfits", ".uvfits"),
    ],
)
def test_a_nul_antenna_name_is_refused_before_the_run_for_every_format(
    tmp_path: Path,
    solver_entries: list[str],
    output_format: str,
    suffix: str,
) -> None:
    # No format can store it, so the instrument refuses it, naming the antenna.
    layout = _layout(tmp_path, second_name="A\x00B")
    output = tmp_path / "out"
    output.mkdir()

    result = _simulate(
        layout,
        "--format",
        output_format,
        "--output",
        str(output / f"result{suffix}"),
    )

    flat = _flat(result.output)
    assert result.exit_code == 1
    assert solver_entries == []
    assert "antenna 1 name 'A\\x00B' contains NUL" in flat
    assert "remove it from the name" in flat
    assert "Use HDF5" not in flat
    assert list(output.iterdir()) == []


def _uvfits_projection_record(path: Path) -> dict[str, Any]:
    with fits.open(path) as handle:
        cards = [
            str(card.value)
            for card in handle[0].header.cards
            if card.keyword == "HISTORY"
        ]
    starts = [
        index
        for index, card in enumerate(cards)
        if card.startswith("RADIOSIM_PROJECTION_JSON=")
    ]
    assert len(starts) == 1
    text = "".join(cards[starts[0] :])[len("RADIOSIM_PROJECTION_JSON=") :]
    record, _end = json.JSONDecoder().raw_decode(text)
    return record


def test_uvfits_escapes_a_non_ascii_layout_path_in_its_history(
    tmp_path: Path,
    solver_entries: list[str],
) -> None:
    folder = tmp_path / "d\u00e9j\u00e0 \U0001f4e1"
    folder.mkdir()
    layout = _layout(folder)
    target = tmp_path / "result.uvfits"

    result = _simulate(layout, "--format", "uvfits", "--output", str(target))

    assert result.exit_code == 0, result.output
    assert solver_entries == ["solve"]
    with fits.open(target) as handle:
        history = "".join(
            str(card.value)
            for card in handle[0].header.cards
            if card.keyword == "HISTORY"
        )
    assert "d\\u00e9j\\u00e0 \\ud83d\\udce1" in history
    record = _uvfits_projection_record(target)
    # JSON escapes decode back to the path exactly, astral character included.
    assert str(layout) in json.dumps(record, ensure_ascii=False)


def test_uvfits_writes_and_reads_back_a_name_holding_del(
    tmp_path: Path,
    solver_entries: list[str],
) -> None:
    layout = _layout(tmp_path, second_name="A\x7fB")
    target = tmp_path / "result.uvfits"

    result = _simulate(layout, "--format", "uvfits", "--output", str(target))

    assert result.exit_code == 0, result.output
    assert solver_entries == ["solve"]
    with fits.open(target) as handle:
        names = [str(name) for name in handle["AIPS AN"].data["ANNAME"]]
    assert names == ["ANT0", "A\x7fB"]
    record = _uvfits_projection_record(target)
    assert [antenna["name"] for antenna in record["instrument"]["antennas"]] == [
        "ANT0",
        "A\x7fB",
    ]


def test_simulate_decides_each_uvfits_antenna_limit_at_its_boundary(
    tmp_path: Path,
    solver_entries: list[str],
) -> None:
    target = tmp_path / "result.uvfits"
    beyond = _layout(
        tmp_path,
        second_number=16_777_217,
        second_name="ANTENNA_1",
        diameter_m="1e-46",
    )
    refused = _simulate(beyond, "--format", "uvfits", "--output", str(target))
    assert refused.exit_code == 1
    assert solver_entries == []
    for message in ("0..16777216", "8 ASCII characters", "single-precision"):
        assert message in _flat(refused.output)

    layout = _layout(
        tmp_path, second_number=16_777_216, second_name="ANTENNA1", diameter_m="13.6"
    )

    result = _simulate(layout, "--format", "uvfits", "--output", str(target))

    assert result.exit_code == 0, result.output
    assert solver_entries == ["solve"]
    with fits.open(target) as handle:
        antennas = handle["AIPS AN"].data
        assert [str(name) for name in antennas["ANNAME"]] == ["ANT0", "ANTENNA1"]
        assert [float(value) for value in antennas["DIAMETER"]] == [
            13.600000381469727,
            13.600000381469727,
        ]


def test_simulate_writes_antenna_names_with_other_punctuation(
    tmp_path: Path,
    solver_entries: list[str],
) -> None:
    layout = _layout(tmp_path, second_name="A#$%&B")
    target = tmp_path / "result.uvfits"

    result = _simulate(layout, "--format", "uvfits", "--output", str(target))

    assert result.exit_code == 0, result.output
    assert solver_entries == ["solve"]
    with fits.open(target) as handle:
        names = [str(name) for name in handle["AIPS AN"].data["ANNAME"]]
    assert names == ["ANT0", "A#$%&B"]


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permissions")
@pytest.mark.parametrize("new_directory", [False, True])
def test_unwritable_output_directory_is_refused_before_the_simulation(
    tmp_path: Path,
    solver_entries: list[str],
    new_directory: bool,
) -> None:
    layout = _layout(tmp_path)
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0o555)
    parent = locked / "new" if new_directory else locked
    mapping = valid_config_mapping(
        tmp_path,
        workflow={"save_results": True, "output_dir": str(parent)},
    )
    config_path = write_config_yaml(tmp_path, mapping, name="locked.yaml")
    try:
        direct = _simulate(layout, "--output", str(parent / "result.h5"))
        configured = CliRunner().invoke(cli, ["--config", str(config_path)])
    finally:
        locked.chmod(0o755)

    assert direct.exit_code == configured.exit_code == 1
    assert solver_entries == []
    assert "output directory is not writable" in _flat(direct.output)
    assert "output directory is not writable" in _flat(configured.output)


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permissions")
def test_output_directory_without_search_permission_is_refused_before_the_run(
    tmp_path: Path,
    solver_entries: list[str],
) -> None:
    # Writable but not searchable: the run directory could not be created in it.
    unsearchable = tmp_path / "unsearchable"
    unsearchable.mkdir()
    mapping = valid_config_mapping(
        tmp_path,
        workflow={"save_results": True, "output_dir": str(unsearchable)},
    )
    config_path = write_config_yaml(tmp_path, mapping, name="unsearchable.yaml")
    unsearchable.chmod(0o600)
    try:
        configured = CliRunner().invoke(cli, ["--config", str(config_path)])
    finally:
        unsearchable.chmod(0o755)

    flat = _flat(configured.output)
    assert configured.exit_code == 1
    assert solver_entries == []
    assert "cannot be searched (it has no execute permission)" in flat
    assert list(unsearchable.iterdir()) == []


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permissions")
@pytest.mark.parametrize("inner", ["result.h5", "sub/result.h5"])
def test_simulate_names_a_directory_it_cannot_search(
    tmp_path: Path,
    solver_entries: list[str],
    inner: str,
) -> None:
    # Readable and writable but not searchable: lstat of anything inside fails
    # with EACCES, which was printed as a raw "[Errno 13] Permission denied".
    layout = _layout(tmp_path)
    unsearchable = tmp_path / "unsearchable"
    unsearchable.mkdir()
    unsearchable.chmod(0o666)
    try:
        result = _simulate(layout, "--output", str(unsearchable / inner))
    finally:
        unsearchable.chmod(0o755)

    flat = _flat(result.output)
    assert result.exit_code == 1
    assert solver_entries == []
    assert "Errno" not in flat
    assert "cannot be searched (it has no execute permission)" in flat
    assert list(unsearchable.iterdir()) == []


def _name_max(directory: Path) -> int:
    return os.pathconf(directory, "PC_NAME_MAX")


@pytest.mark.parametrize("where", ["file", "directory"])
def test_simulate_names_a_component_longer_than_the_file_system_allows(
    tmp_path: Path,
    solver_entries: list[str],
    where: str,
) -> None:
    layout = _layout(tmp_path)
    long_name = "a" * (_name_max(tmp_path) + 5)
    target = (
        tmp_path / f"{long_name}.h5"
        if where == "file"
        else tmp_path / long_name / "result.h5"
    )
    size = len(target.name) if where == "file" else len(long_name)

    result = _simulate(layout, "--output", str(target))

    flat = _flat(result.output)
    assert result.exit_code == 1
    assert solver_entries == []
    assert "Errno" not in flat
    assert "holds a name this file system refuses as too long" in flat
    assert f"({size} characters, {size} bytes in UTF-8)" in flat


@pytest.mark.parametrize("character", ["n", "\u00e9", "\u6e2c", "\U0001f600"])
@pytest.mark.parametrize(
    ("result_format", "extension"),
    [(ResultFormat.HDF5, ".h5"), (ResultFormat.MS, ".ms")],
)
def test_the_longest_name_the_writer_can_publish_is_the_limit(
    tmp_path: Path,
    result_format: ResultFormat,
    extension: str,
    character: str,
) -> None:
    # The oracle is the file system: the longest final name for which the
    # writer's temporary sibling can be created.  Find it by creating siblings
    # of the writer's naming, then require preflight to accept exactly that.
    # The characters take 1, 2, 3 and 4 bytes in UTF-8 (1, 1, 1 and 2 UTF-16
    # units), so a limit counted in the wrong unit is caught.
    probe = tmp_path / "probe"
    probe.mkdir()
    sibling_extra = ".tmp.ms" if result_format is ResultFormat.MS else ".tmp"
    longest = 0
    for count in range(1, _name_max(tmp_path) + 1):
        final = character * count + extension
        try:
            (probe / f".{final}.{'0' * 32}{sibling_extra}").touch()
        except OSError:
            break
        longest = count
    assert 0 < longest < _name_max(tmp_path)

    accepted = tmp_path / (character * longest + extension)
    refused = tmp_path / (character * (longest + 1) + extension)
    assert preflight_result_target(accepted, result_format, overwrite=False) == (
        accepted
    )
    with pytest.raises(OutputPathError, match="temporary sibling") as caught:
        preflight_result_target(refused, result_format, overwrite=False)
    expected = longest + len(extension)
    assert f"use a name of at most {expected} characters" in str(caught.value)


def test_simulate_writes_a_non_ascii_name_that_fits(
    tmp_path: Path,
    solver_entries: list[str],
) -> None:
    # 214 CJK characters plus ".h5" are 645 bytes in UTF-8 but 217 UTF-16
    # units, which APFS holds; a limit counted in bytes refused it.
    layout = _layout(tmp_path)
    target = tmp_path / ("\u6e2c" * 214 + ".h5")
    probe = tmp_path / "probe"
    probe.mkdir()
    try:
        (probe / f".{target.name}.{'0' * 32}.tmp").touch()
    except OSError:
        pytest.skip("this file system cannot hold the writer's sibling name")

    result = _simulate(layout, "--output", str(target))

    assert result.exit_code == 0, _flat(result.output)
    assert solver_entries == ["solve"]
    assert target.is_file()


def test_simulate_refuses_a_name_without_room_for_the_temporary_before_the_run(
    tmp_path: Path,
    solver_entries: list[str],
) -> None:
    # The final name fits, but the temporary sibling the writer creates first
    # does not; this used to fail only after the solver.
    layout = _layout(tmp_path)
    target = tmp_path / ("c" * (_name_max(tmp_path) - 20) + ".h5")

    result = _simulate(layout, "--output", str(target))

    flat = _flat(result.output)
    assert result.exit_code == 1
    assert solver_entries == []
    assert "temporary sibling the writer creates first, whose name is 38" in flat
    assert not target.exists()


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permissions")
@pytest.mark.parametrize("case", ["unsearchable", "long"])
def test_config_mode_names_an_output_dir_it_cannot_use(
    tmp_path: Path,
    solver_entries: list[str],
    case: str,
) -> None:
    # Both came as "Configuration setup failed: [Errno 13]" or "[Errno 63]".
    blocked = tmp_path / "blocked"
    blocked.mkdir()
    output_dir = blocked / "sub" if case == "unsearchable" else tmp_path / ("L" * 300)
    mapping = valid_config_mapping(
        tmp_path, workflow={"save_results": True, "output_dir": str(output_dir)}
    )
    config_path = write_config_yaml(tmp_path, mapping, name=f"{case}.yaml")
    if case == "unsearchable":
        blocked.chmod(0o666)
    try:
        result = CliRunner().invoke(cli, ["--config", str(config_path)])
    finally:
        blocked.chmod(0o755)

    flat = _flat(result.output)
    assert result.exit_code == 1
    assert solver_entries == []
    assert "Errno" not in flat
    assert "workflow.output_dir: output_dir cannot be used" in flat
    expected = (
        "cannot be searched (it has no execute permission)"
        if case == "unsearchable"
        else "refuses as too long: 'LLL"
    )
    assert expected in flat


def test_config_mode_refuses_a_run_directory_without_room_for_its_staging(
    tmp_path: Path,
    solver_entries: list[str],
) -> None:
    # The run directory is staged beside itself under a longer name; the
    # longest run_subdir is found from the file system, as for files above.
    probe = tmp_path / "probe"
    probe.mkdir()
    longest = 0
    for length in range(1, _name_max(tmp_path) + 1):
        try:
            (probe / f".{'R' * length}.{'0' * 32}.tmp.ms").mkdir()
        except OSError:
            break
        longest = length

    outcomes: dict[int, tuple[int, int]] = {}
    for length in (longest, longest + 1):
        mapping = valid_config_mapping(
            tmp_path,
            workflow={
                "save_results": True,
                "output_dir": str(tmp_path / "out"),
                "run_subdir": "R" * length,
            },
        )
        config_path = write_config_yaml(tmp_path, mapping, name=f"r{length}.yaml")
        solver_entries.clear()
        result = CliRunner().invoke(cli, ["--config", str(config_path)])
        outcomes[length] = (result.exit_code, len(solver_entries))
        if length > longest:
            flat = _flat(result.output)
            assert f"use a name of at most {longest} characters" in flat

    assert outcomes == {longest: (0, 1), longest + 1: (1, 0)}
    assert (tmp_path / "out" / ("R" * longest)).is_dir()


def test_config_mode_refuses_a_result_name_without_room_before_the_run(
    tmp_path: Path,
    solver_entries: list[str],
) -> None:
    # The result file is written inside the staged run directory through a
    # temporary sibling of its own; its longest stem is found by creating that
    # sibling's name, as above.  The name used to fail after the solver.
    probe = tmp_path / "probe"
    probe.mkdir()
    longest = 0
    for length in range(1, _name_max(tmp_path) + 1):
        try:
            (probe / f".{'F' * length}.h5.{'0' * 32}.tmp").touch()
        except OSError:
            break
        longest = length

    outcomes: dict[int, tuple[int, int]] = {}
    for length in (longest, longest + 1):
        mapping = valid_config_mapping(
            tmp_path,
            workflow={
                "save_results": True,
                "output_dir": str(tmp_path / f"out{length}"),
                "result_filename": "F" * length,
            },
        )
        config_path = write_config_yaml(tmp_path, mapping, name=f"f{length}.yaml")
        solver_entries.clear()
        result = CliRunner().invoke(cli, ["--config", str(config_path)])
        outcomes[length] = (result.exit_code, len(solver_entries))
        if length > longest:
            assert "temporary sibling" in _flat(result.output)

    assert outcomes == {longest: (0, 1), longest + 1: (1, 0)}


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permissions")
def test_replacing_a_target_needs_a_writable_directory(tmp_path: Path) -> None:
    # Replacing writes a temporary sibling first, so the directory must take one.
    directory = tmp_path / "results"
    directory.mkdir()
    target = directory / "result.h5"
    target.write_bytes(b"previous result")
    directory.chmod(0o555)
    try:
        with pytest.raises(OutputPathError, match="output directory is not writable"):
            preflight_result_target(target, ResultFormat.HDF5, overwrite=True)
    finally:
        directory.chmod(0o755)

    assert preflight_result_target(target, ResultFormat.HDF5, overwrite=True) == target
    assert target.read_bytes() == b"previous result"


@pytest.mark.parametrize(
    ("channel_width", "antenna_number", "message"),
    [
        (0.5, 1, "spacing must equal channel width"),
        (1.0, 16_777_217, "UVFITS antenna numbers must be in 0..16777216"),
    ],
    ids=["channels", "antennas"],
)
def test_config_mode_and_validate_refuse_an_unrepresentable_uvfits_result(
    tmp_path: Path,
    solver_entries: list[str],
    channel_width: float,
    antenna_number: int,
    message: str,
) -> None:
    mapping = valid_config_mapping(
        tmp_path,
        workflow={
            "save_results": True,
            "result_format": "uvfits",
            "uvfits_antenna_numbers": "keep",
            "export_pol_convention": "sum",
            "export_feed_label_order": "x_east",
            "uvfits_precision": "float64",
        },
    )
    mapping["obs_frequency"]["channel_width"] = channel_width
    mapping["instrument"]["source"]["path"] = str(
        _layout(tmp_path, second_number=antenna_number)
    )
    config_path = write_config_yaml(tmp_path, mapping, name="uvfits.yaml")
    runner = CliRunner()

    validated = runner.invoke(cli, ["validate", str(config_path)])
    configured = runner.invoke(cli, ["--config", str(config_path)])

    assert validated.exit_code == configured.exit_code == 1
    assert message in _flat(validated.output)
    assert message in _flat(configured.output)
    assert "1 issue(s)" in validated.output
    assert solver_entries == []
    assert not (tmp_path / "output").exists()

    # Without a saved result the same run is fine.
    mapping["workflow"]["save_results"] = False
    unsaved = write_config_yaml(tmp_path, mapping, name="unsaved.yaml")
    assert runner.invoke(cli, ["validate", str(unsaved)]).exit_code == 0
    assert runner.invoke(cli, ["--config", str(unsaved)]).exit_code == 0
    assert solver_entries == ["solve"]


def test_validate_reports_channel_and_antenna_rules_together(tmp_path: Path) -> None:
    mapping = valid_config_mapping(
        tmp_path,
        workflow={
            "save_results": True,
            "result_format": "uvfits",
            "uvfits_antenna_numbers": "keep",
            "export_pol_convention": "sum",
            "export_feed_label_order": "x_east",
            "uvfits_precision": "float64",
        },
    )
    mapping["obs_frequency"]["channel_width"] = 0.5
    mapping["instrument"]["source"]["path"] = str(
        _layout(tmp_path, second_number=16_777_217)
    )
    config_path = write_config_yaml(tmp_path, mapping, name="both.yaml")

    result = CliRunner().invoke(cli, ["validate", str(config_path)])

    assert result.exit_code == 1
    assert "0..16777216" in result.output
    assert "spacing must equal channel width" in result.output


@pytest.mark.parametrize("skipped", [True, False], ids=["deferred", "failed"])
def test_validate_names_the_uvfits_antenna_limits_it_could_not_check(
    tmp_path: Path, skipped: bool
) -> None:
    mapping = valid_config_mapping(
        tmp_path,
        workflow={
            "save_results": True,
            "result_format": "uvfits",
            "uvfits_antenna_numbers": "keep",
            "export_pol_convention": "sum",
            "export_feed_label_order": "x_east",
            "uvfits_precision": "float64",
        },
    )
    if skipped:
        (tmp_path / "obs.uvfits").write_bytes(b"not read by validate")
        mapping["instrument"]["source"] = {
            "kind": "layout_file",
            "path": "obs.uvfits",
            "format": "uvfits",
        }
        reason = "the instrument source is read at setup"
    else:
        mapping["instrument"]["diameter_overrides"] = [
            {"antenna": {"kind": "number", "number": 7}, "diameter_m": 10.0}
        ]
        reason = "instrument resolution failed"
    config_path = write_config_yaml(tmp_path, mapping, name="limits.yaml")

    result = CliRunner().invoke(cli, ["validate", str(config_path)])

    assert result.exit_code == (0 if skipped else 1)
    assert f"UVFITS antenna and telescope-name limits: {reason}" in result.output
    assert (
        "baseline selection, receptors, Jones terms, beam assignments and the "
        f"beam plans (squint, full-efield receptors): {reason}"
    ) in result.output


@pytest.mark.parametrize("result_format", ["ms", "uvfits"])
def test_validate_lists_the_feed_rules_as_not_checked_for_a_dataset(
    tmp_path: Path, result_format: str
) -> None:
    # A dataset is the one layout that carries mounts, and validate reads no
    # data, so the feed rules are deferred, by name, not passed.
    workflow: dict[str, object] = {
        "save_results": True,
        "result_format": result_format,
        "export_pol_convention": "sum",
        "export_feed_label_order": "x_east",
    }
    if result_format == "uvfits":
        workflow |= {"uvfits_antenna_numbers": "keep", "uvfits_precision": "float64"}
    mapping = valid_config_mapping(tmp_path, workflow=workflow)
    (tmp_path / "obs.uvfits").write_bytes(b"not read by validate")
    mapping["instrument"]["source"] = {
        "kind": "layout_file",
        "path": "obs.uvfits",
        "format": "uvfits",
    }
    config_path = write_config_yaml(tmp_path, mapping, name="feeds.yaml")

    result = CliRunner().invoke(cli, ["validate", str(config_path)])

    flat = _flat(result.output)
    assert result.exit_code == 0, flat
    not_checked = flat[flat.index("Not checked") :]
    assert (
        "export feed metadata (a ludwig3 boresight moved by a pointing offset): "
        "the instrument source is read at setup"
    ) in not_checked
    # A fixed mount is no longer refused for UVFITS: it warns, and validate
    # names that warning as not checked, since the mounts are read at setup.
    warning_line = (
        "the UVFITS fixed-mount warning (an antenna written 'fixed', which "
        "CASA's importer misreads): the instrument source is read at setup"
    )
    assert (warning_line in not_checked) is (result_format == "uvfits")
    assert "UVFITS antenna written 'fixed'" not in flat


def _ludwig3_pointing_mapping(
    tmp_path: Path, source: dict[str, object]
) -> dict[str, Any]:
    mapping = valid_config_mapping(
        tmp_path,
        workflow={
            "save_results": True,
            "result_format": "ms",
            "output_dir": str(tmp_path / "out"),
            "export_pol_convention": "sum",
            "export_feed_label_order": "x_east",
        },
    )
    mapping["instrument"]["source"] = source
    if source["kind"] == "known_telescope":
        mapping["instrument"].pop("location", None)
    mapping["receptors"] = {
        "frame": "ludwig3",
        "antenna_geometry": "array_reference",
        "array_reference_tolerance": {"frame_angle_rad": 1e-3},
        "default": {"basis": "linear"},
    }
    mapping["beams"] = {
        "mode": "analytic",
        "pointing": {"default": {"form": "azimuth_tilt", "elevation_offset_deg": 5.0}},
    }
    return mapping


def test_validate_and_the_run_agree_on_the_feed_rules_for_resolved_sources(
    tmp_path: Path, solver_entries: list[str]
) -> None:
    # A layout file gives unspecified mounts, which no feed rule refuses; the
    # offline pyuvdata HERA entry gives fixed mounts, which the ludwig3
    # pointing rule refuses.  validate resolves both, and decides as the run.
    layout = _layout(tmp_path)
    outcomes: dict[str, tuple[int, int, int]] = {}
    for name, source in (
        (
            "layout",
            {
                "kind": "layout_file",
                "path": str(layout),
                "format": "radiosim",
                "telescope_name": "T",
            },
        ),
        ("known_telescope", {"kind": "known_telescope", "name": "HERA"}),
    ):
        work = tmp_path / name
        work.mkdir()
        mapping = _ludwig3_pointing_mapping(work, source)
        config_path = write_config_yaml(work, mapping, name=f"{name}.yaml")
        validated = CliRunner().invoke(cli, ["validate", str(config_path)])
        solver_entries.clear()
        ran = CliRunner().invoke(cli, ["--config", str(config_path)])
        outcomes[name] = (validated.exit_code, ran.exit_code, len(solver_entries))
        if name == "known_telescope":
            for output in (validated.output, ran.output):
                assert "with a pointing offset has no pyuvdata mount label" in (
                    _flat(output)
                )

    assert outcomes == {"layout": (0, 0, 1), "known_telescope": (1, 1, 0)}


def test_check_result_format_decides_without_running(
    tmp_path: Path, solver_entries: list[str]
) -> None:
    mapping = valid_config_mapping(tmp_path)
    mapping["obs_frequency"]["channel_width"] = 0.5
    simulator = Simulator.from_mapping(mapping, base_dir=tmp_path)

    for accepted in (ResultFormat.HDF5, ResultFormat.SUMMARY_JSON):
        simulator.check_result_format(accepted)
    simulator.check_result_format(
        ResultFormat.MS, export_pol_convention="sum", export_feed_label_order="x_east"
    )
    with pytest.raises(FormatRepresentationError, match="spacing must equal"):
        simulator.check_result_format(ResultFormat.UVFITS)
    with pytest.raises(TypeError):
        simulator.check_result_format("uvfits")  # type: ignore[arg-type]

    assert solver_entries == []
    assert simulator.result is None


def test_the_uvfits_antenna_number_caution_is_given_once_per_run(
    tmp_path: Path,
    solver_entries: list[str],
) -> None:
    # Numbers 0 and 300: the caution above 254 applies, and number 0 needs the
    # stated numbering (keep here).  The pre-run check gives the caution; the
    # writer, which warns too when called on its own, stays silent.
    layout = _layout(tmp_path, second_number=300)
    target = tmp_path / "result.uvfits"

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = _simulate(layout, "--format", "uvfits", "--output", str(target))

    assert result.exit_code == 0, result.output
    assert solver_entries == ["solve"]
    messages = [
        str(item.message)
        for item in caught
        if issubclass(item.category, UvfitsAntennaNumberWarning)
    ]
    assert len(messages) == 1
    assert "above 254" in messages[0]
