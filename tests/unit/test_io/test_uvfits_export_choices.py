"""The two stated UVFITS export choices: antenna numbering and precision.

CASA 6.7.6 ``importuvfits`` failed on every UVFITS file holding antenna number
0 that was tried and refuses double-precision (``BITPIX -64``) files, so a
UVFITS export states ``uvfits_antenna_numbers`` (``keep`` or ``add_one``) when
the numbers include 0, and ``uvfits_precision`` (``float32`` or ``float64``)
when the result is ``complex128``.  The files are read here with pyuvdata and
Astropy; the single-precision rounding is checked against Python's ``struct``,
which rounds to the nearest binary32 independently of NumPy.
"""

from __future__ import annotations

import json
import struct
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from astropy.io import fits
from click.testing import CliRunner
from pyuvdata import UVData

from radiosim import Simulator
from radiosim.cli.main import cli
from radiosim.io.result_errors import (
    FormatRepresentationError,
    UnsafeResultInputError,
)
from radiosim.io.result_format import ResultFormat
from radiosim.io.uvfits import UvfitsAntennaNumberWarning, read_uvfits
from radiosim.simulator.rime import RIMESimulator


def _layout(tmp_path: Path, first: int, count: int = 5) -> Path:
    rows = [
        f"A{first + index} {first + index} 0 {14.0 * index} {5.0 * (index % 3)} "
        f"{0.5 * index} 14.0"
        for index in range(count)
    ]
    path = tmp_path / f"layout-from-{first}.txt"
    path.write_text("Name Number BeamID E N U Diameter\n" + "\n".join(rows) + "\n")
    return path


def _mapping(tmp_path: Path, first: int, preset: str) -> dict[str, Any]:
    return {
        "instrument": {
            "source": {
                "kind": "layout_file",
                "path": str(_layout(tmp_path, first)),
                "format": "radiosim",
                "telescope_name": "Choice Array",
            },
            "location": {
                "longitude_deg": 21.4,
                "latitude_deg": -30.7,
                "height_m": 1051.69,
            },
        },
        "baseline_selection": {"correlations": "all"},
        "beams": {
            "mode": "analytic",
            "model": {
                "kind": "circular_aperture",
                "taper": {"kind": "gaussian", "edge_taper_db": 10.0},
            },
        },
        "obs_time": {
            "start_time": "2025-01-01T00:00:00",
            "duration_seconds": 20.0,
            "time_step_seconds": 10.0,
            "exposure_rule": "full_cadence",
        },
        "obs_frequency": {
            "mode": "explicit",
            "channel_frequencies_hz": [1.0e8, 1.01e8, 1.02e8],
            "channel_widths_hz": [1.0e6, 1.0e6, 1.0e6],
        },
        "sky_model": {
            "sources": [{"kind": "test_sources", "num_sources": 3, "seed": 5}]
        },
        "execution": {
            "backend": "numpy",
            "offline": True,
            "precision": {"preset": preset},
        },
    }


@pytest.fixture
def solver_entries(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    entries: list[str] = []
    solve = RIMESimulator.solve

    def watched(self: RIMESimulator, request: Any) -> Any:
        entries.append("solve")
        return solve(self, request)

    monkeypatch.setattr(RIMESimulator, "solve", watched)
    return entries


def _read(path: Path) -> UVData:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return UVData.from_file(str(path))


def _history(path: Path) -> list[str]:
    with fits.open(path) as handle:
        return [
            str(card.value)
            for card in handle[0].header.cards
            if card.keyword == "HISTORY"
        ]


def _simulate(layout: Path, target: Path, *options: str) -> Any:
    return CliRunner().invoke(
        cli,
        [
            "simulate",
            "--antenna-layout",
            str(layout),
            "--telescope-name",
            "Choice Array",
            "--frequencies",
            "100,101,102",
            "--channel-widths-mhz",
            "1,1,1",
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
            "--format",
            "uvfits",
            "--output",
            str(target),
            "--export-pol-convention",
            "sum",
            "--export-feed-label-order",
            "x_east",
            *options,
        ],
    )


def test_simulate_refuses_a_missing_required_choice_by_name_before_the_run(
    tmp_path: Path,
    solver_entries: list[str],
) -> None:
    # Numbered from 0, at simulate's default float64 output precision.
    target = tmp_path / "result.uvfits"

    refused = _simulate(_layout(tmp_path, 0), target)

    flat = " ".join(refused.output.split())
    assert refused.exit_code == 1
    assert solver_entries == []
    assert "Output refused before the simulation" in flat
    for text in (
        "uvfits_antenna_numbers is required",
        "uvfits_precision is required",
        "--uvfits-antenna-numbers",
        "--uvfits-precision",
    ):
        assert text in flat
    assert not target.exists()

    stated = _simulate(
        _layout(tmp_path, 0),
        target,
        "--uvfits-antenna-numbers",
        "add_one",
        "--uvfits-precision",
        "float32",
    )

    assert stated.exit_code == 0, stated.output
    assert solver_entries == ["solve"]
    assert fits.getheader(target, 0)["BITPIX"] == -32
    assert sorted(int(n) for n in _read(target).telescope.antenna_numbers) == [
        1,
        2,
        3,
        4,
        5,
    ]


def test_config_mode_and_validate_name_the_missing_choices(
    tmp_path: Path,
    solver_entries: list[str],
) -> None:
    import yaml

    mapping = _mapping(tmp_path, 0, "double")
    mapping["workflow"] = {
        "save_results": True,
        "result_format": "uvfits",
        "export_pol_convention": "sum",
        "export_feed_label_order": "x_east",
        "output_dir": str(tmp_path / "out"),
    }
    config = tmp_path / "choices.yaml"
    config.write_text(yaml.safe_dump(mapping))
    runner = CliRunner()

    validated = runner.invoke(cli, ["validate", str(config)])
    flat = " ".join(validated.output.split())
    assert validated.exit_code == 1
    assert "uvfits_antenna_numbers is required" in flat
    assert "uvfits_precision is required" in flat

    # Config mode checks the workflow before it reads the instrument, so it
    # names the precision first and the numbering once the precision is given;
    # both before the solver.
    configured = runner.invoke(cli, ["--config", str(config)])
    assert configured.exit_code == 1
    assert "uvfits_precision is required" in " ".join(configured.output.split())
    half = runner.invoke(
        cli, ["--config", str(config), "--uvfits-precision", "float64"]
    )
    assert half.exit_code == 1
    assert "uvfits_antenna_numbers is required" in " ".join(half.output.split())
    assert solver_entries == []

    # The same choices given on the command line, over the document.
    stated = runner.invoke(
        cli,
        [
            "--config",
            str(config),
            "--uvfits-antenna-numbers",
            "keep",
            "--uvfits-precision",
            "float64",
        ],
    )
    assert stated.exit_code == 0, stated.output
    assert solver_entries == ["solve"]
    written = sorted((tmp_path / "out").rglob("*.uvfits"))
    assert len(written) == 1
    assert fits.getheader(written[0], 0)["BITPIX"] == -64
    assert "uvfits_antenna_numbers=keep" in _history(written[0])


def test_the_choices_are_refused_for_other_formats(tmp_path: Path) -> None:
    from pydantic import ValidationError

    from radiosim.io.config import CliWorkflowConfig

    with pytest.raises(ValidationError, match="applies to result_format uvfits only"):
        CliWorkflowConfig(result_format=ResultFormat.HDF5, uvfits_precision="float32")
    # Unset, the fields stay out of the dump, so other documents keep their
    # configuration snapshot.
    dumped = CliWorkflowConfig(result_format=ResultFormat.UVFITS).model_dump()
    assert "uvfits_antenna_numbers" not in dumped
    assert "uvfits_precision" not in dumped
    assert (
        CliWorkflowConfig(
            result_format=ResultFormat.UVFITS,
            export_pol_convention="sum",
            export_feed_label_order="x_east",
            uvfits_precision="float32",
        ).model_dump()["uvfits_precision"]
        == "float32"
    )

    simulator = Simulator.from_mapping(
        _mapping(tmp_path, 0, "mixed"), base_dir=tmp_path
    )
    with pytest.raises(FormatRepresentationError, match="uvfits result format only"):
        simulator.check_result_format(
            ResultFormat.MS,
            export_pol_convention="sum",
            export_feed_label_order="x_east",
            uvfits_precision="float32",
        )
    simulator.run(progress=False)
    with pytest.raises(ValueError, match="uvfits result format only"):
        simulator.save(
            tmp_path / "r.ms", format=ResultFormat.MS, uvfits_antenna_numbers="keep"
        )
    # A Measurement Set numbered from 0 needs no choice: CASA 6.7.6 reads it.
    assert simulator.save(
        tmp_path / "r.ms",
        format=ResultFormat.MS,
        export_pol_convention="sum",
        export_feed_label_order="x_east",
    ).is_dir()
    with pytest.raises(FormatRepresentationError, match="'keep' or 'add_one'"):
        simulator.check_result_format(
            ResultFormat.UVFITS,
            uvfits_antenna_numbers="plus_one",
            export_pol_convention="sum",
            export_feed_label_order="x_east",
        )


def test_add_one_moves_every_number_and_keeps_names_positions_and_baselines(
    tmp_path: Path,
) -> None:
    simulator = Simulator.from_mapping(
        _mapping(tmp_path, 0, "mixed"), base_dir=tmp_path
    )
    result = simulator.run(progress=False)
    kept = simulator.save(
        tmp_path / "keep.uvfits",
        format=ResultFormat.UVFITS,
        uvfits_antenna_numbers="keep",
        export_pol_convention="sum",
        export_feed_label_order="x_east",
    )
    shifted = simulator.save(
        tmp_path / "add_one.uvfits",
        format=ResultFormat.UVFITS,
        uvfits_antenna_numbers="add_one",
        export_pol_convention="sum",
        export_feed_label_order="x_east",
    )

    plain, plus = _read(kept), _read(shifted)
    plain_names = dict(
        zip(
            plain.telescope.antenna_numbers, plain.telescope.antenna_names, strict=False
        )
    )
    plus_names = dict(
        zip(plus.telescope.antenna_numbers, plus.telescope.antenna_names, strict=False)
    )
    assert sorted(plain_names) == [0, 1, 2, 3, 4]
    assert {number - 1: name for number, name in plus_names.items()} == plain_names
    # The same antenna, by name, sits at the same place in both files.
    for numbers, names, positions, other in (
        (
            plus.telescope.antenna_numbers,
            plus.telescope.antenna_names,
            plus.telescope.antenna_positions,
            plain,
        ),
    ):
        lookup = dict(
            zip(
                other.telescope.antenna_names,
                other.telescope.antenna_positions,
                strict=False,
            )
        )
        for number, name, position in zip(numbers, names, positions, strict=False):
            np.testing.assert_array_equal(position, lookup[name])
            assert plain_names[number - 1] == name
    # Every baseline is the same pair of antennas, numbered one higher.
    np.testing.assert_array_equal(plus.ant_1_array, plain.ant_1_array + 1)
    np.testing.assert_array_equal(plus.ant_2_array, plain.ant_2_array + 1)
    np.testing.assert_array_equal(plus.data_array, plain.data_array)
    with fits.open(shifted) as handle:
        assert sorted(int(n) for n in handle["AIPS AN"].data["NOSTA"]) == [
            1,
            2,
            3,
            4,
            5,
        ]

    # The file states the shift, and RadioSim's reader undoes it.
    history = _history(shifted)
    assert "uvfits_antenna_numbers=add_one" in history
    assert any(line.startswith("antenna_number_offset=1;") for line in history)
    assert "uvfits_antenna_numbers=keep" in _history(kept)
    restored = read_uvfits(shifted)
    expected_pairs = [
        (baseline.ant1.number, baseline.ant2.number)
        for baseline in result.selection.baselines
    ]
    observed = list(
        zip(
            restored.antenna1_numbers.tolist(),
            restored.antenna2_numbers.tolist(),
            strict=True,
        )
    )
    assert observed[: len(expected_pairs)] == expected_pairs


def _binary32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", value))[0]


def test_float32_rounds_a_double_result_once_and_records_it(tmp_path: Path) -> None:
    simulator = Simulator.from_mapping(
        _mapping(tmp_path, 1, "double"), base_dir=tmp_path
    )
    with pytest.raises(FormatRepresentationError, match="uvfits_precision is required"):
        simulator.check_result_format(
            ResultFormat.UVFITS,
            export_pol_convention="sum",
            export_feed_label_order="x_east",
        )
    simulator.run(progress=False)
    with pytest.raises(FormatRepresentationError, match="uvfits_precision is required"):
        simulator.save(
            tmp_path / "missing.uvfits",
            format=ResultFormat.UVFITS,
            export_pol_convention="sum",
            export_feed_label_order="x_east",
        )

    single = simulator.save(
        tmp_path / "single.uvfits",
        format=ResultFormat.UVFITS,
        export_pol_convention="sum",
        export_feed_label_order="x_east",
        uvfits_precision="float32",
    )
    double = simulator.save(
        tmp_path / "double.uvfits",
        format=ResultFormat.UVFITS,
        export_pol_convention="sum",
        export_feed_label_order="x_east",
        uvfits_precision="float64",
    )

    with fits.open(single) as narrow, fits.open(double) as wide:
        assert narrow[0].header["BITPIX"] == -32
        assert wide[0].header["BITPIX"] == -64
        stored = np.asarray(narrow[0].data.data[..., :2], dtype=np.float64).ravel()
        reference = np.asarray(wide[0].data.data[..., :2], dtype=np.float64).ravel()
    rounded = np.array([_binary32(float(value)) for value in reference])
    np.testing.assert_array_equal(stored, rounded)
    assert "lossy_visibility_conversion=true" in _history(single)
    assert "stored_visibility_dtype=complex64" in _history(single)
    assert "lossy_visibility_conversion=false" in _history(double)


def test_a_single_precision_result_from_one_needs_no_choice(
    tmp_path: Path,
    solver_entries: list[str],
) -> None:
    # Numbered from 1 and single precision: what exported before is unchanged,
    # and widening to float64 is allowed.
    simulator = Simulator.from_mapping(
        _mapping(tmp_path, 1, "mixed"), base_dir=tmp_path
    )
    simulator.check_result_format(
        ResultFormat.UVFITS,
        export_pol_convention="sum",
        export_feed_label_order="x_east",
    )
    simulator.run(progress=False)
    plain = simulator.save(
        tmp_path / "plain.uvfits",
        format=ResultFormat.UVFITS,
        export_pol_convention="sum",
        export_feed_label_order="x_east",
    )
    wide = simulator.save(
        tmp_path / "wide.uvfits",
        format=ResultFormat.UVFITS,
        export_pol_convention="sum",
        export_feed_label_order="x_east",
        uvfits_precision="float64",
    )

    kept = simulator.save(
        tmp_path / "kept.uvfits",
        format=ResultFormat.UVFITS,
        uvfits_antenna_numbers="keep",
        export_pol_convention="sum",
        export_feed_label_order="x_east",
    )

    assert fits.getheader(plain, 0)["BITPIX"] == -32
    assert fits.getheader(wide, 0)["BITPIX"] == -64
    assert not any(
        line.startswith("uvfits_antenna_numbers=") for line in _history(plain)
    )
    # keep where no number is 0 changes nothing, so it records nothing.
    assert kept.read_bytes() == plain.read_bytes()


def test_the_caution_counts_the_numbers_the_file_will_hold(tmp_path: Path) -> None:
    layout = tmp_path / "edge.txt"
    layout.write_text(
        "Name Number BeamID E N U Diameter\nA0 0 0 0 0 0 14.0\nA254 254 0 14 0 0 14.0\n"
    )
    mapping = _mapping(tmp_path, 0, "mixed")
    mapping["instrument"]["source"]["path"] = str(layout)
    simulator = Simulator.from_mapping(mapping, base_dir=tmp_path)

    def cautions(choice: str) -> list[str]:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            simulator.check_result_format(
                ResultFormat.UVFITS,
                uvfits_antenna_numbers=choice,
                export_pol_convention="sum",
                export_feed_label_order="x_east",
            )
        return [
            str(item.message)
            for item in caught
            if issubclass(item.category, UvfitsAntennaNumberWarning)
        ]

    # 254 stays 254 under keep; under add_one the file holds 255.
    assert cautions("keep") == []
    shifted = cautions("add_one")
    assert len(shifted) == 1
    assert "up to 255" in shifted[0]


def test_a_uvfits_option_on_another_format_is_refused_by_name(
    tmp_path: Path,
    solver_entries: list[str],
) -> None:
    import yaml

    mapping = _mapping(tmp_path, 1, "mixed")
    mapping["workflow"] = {
        "save_results": True,
        "result_format": "hdf5",
        "output_dir": str(tmp_path / "out"),
    }
    config = tmp_path / "hdf5.yaml"
    config.write_text(yaml.safe_dump(mapping))

    refused = CliRunner().invoke(
        cli, ["--config", str(config), "--uvfits-precision", "float32"]
    )

    flat = " ".join(refused.output.split())
    assert refused.exit_code == 1
    assert solver_entries == []
    assert "overrides.workflow.uvfits_precision" in flat
    assert "applies to result_format uvfits only, not hdf5" in flat
    assert "pydantic" not in flat


def test_add_one_cannot_pass_the_uvfits_number_limit(tmp_path: Path) -> None:
    layout = tmp_path / "top.txt"
    layout.write_text(
        "Name Number BeamID E N U Diameter\n"
        "A0 0 0 0 0 0 14.0\n"
        "AMAX 16777216 0 14 0 0 14.0\n"
    )
    mapping = _mapping(tmp_path, 0, "mixed")
    mapping["instrument"]["source"]["path"] = str(layout)
    simulator = Simulator.from_mapping(mapping, base_dir=tmp_path)

    with pytest.raises(FormatRepresentationError, match="16777217"):
        simulator.check_result_format(
            ResultFormat.UVFITS,
            uvfits_antenna_numbers="add_one",
            export_pol_convention="sum",
            export_feed_label_order="x_east",
        )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        simulator.check_result_format(
            ResultFormat.UVFITS,
            uvfits_antenna_numbers="keep",
            export_pol_convention="sum",
            export_feed_label_order="x_east",
        )


def _projection_record(path: Path) -> dict[str, Any]:
    with fits.open(path) as handle:
        cards = [
            str(card.value)
            for card in handle[0].header.cards
            if card.keyword == "HISTORY"
        ]
    # The record is one HISTORY line cut into 72-character cards after its
    # prefix; joining the cards from the prefix onwards restores it.
    prefix = "RADIOSIM_PROJECTION_JSON="
    start = next(index for index, card in enumerate(cards) if card.startswith(prefix))
    joined = "".join(cards[start:])
    record, _ = json.JSONDecoder().raw_decode(joined[len(prefix) :])
    return record


def test_the_stated_precision_is_recorded_by_name(tmp_path: Path) -> None:
    # Owner decision R5-4: the data-precision choice is written to provenance,
    # as a plain HISTORY line and as a projection-record field.  A file that
    # stated no precision (a single-precision result) records none.
    double = Simulator.from_mapping(_mapping(tmp_path, 1, "double"), base_dir=tmp_path)
    double.run(progress=False)
    single = Simulator.from_mapping(_mapping(tmp_path, 1, "mixed"), base_dir=tmp_path)
    single.run(progress=False)
    files = {
        ("double", "float32"): double.save(
            tmp_path / "d32.uvfits",
            format=ResultFormat.UVFITS,
            export_pol_convention="sum",
            export_feed_label_order="x_east",
            uvfits_precision="float32",
        ),
        ("double", "float64"): double.save(
            tmp_path / "d64.uvfits",
            format=ResultFormat.UVFITS,
            export_pol_convention="sum",
            export_feed_label_order="x_east",
            uvfits_precision="float64",
        ),
        ("single", None): single.save(
            tmp_path / "s.uvfits",
            format=ResultFormat.UVFITS,
            export_pol_convention="sum",
            export_feed_label_order="x_east",
        ),
        ("single", "float64"): single.save(
            tmp_path / "s64.uvfits",
            format=ResultFormat.UVFITS,
            export_pol_convention="sum",
            export_feed_label_order="x_east",
            uvfits_precision="float64",
        ),
    }
    bitpix = {"float32": -32, "float64": -64}
    for (_, choice), path in files.items():
        # Match the ``name=value`` line itself: the JSON record is cut into
        # 72-character cards, and a cut can leave a card that starts with the
        # same name followed by ``":``.
        lines = [
            line for line in _history(path) if line.startswith("uvfits_precision=")
        ]
        record = _projection_record(path)
        if choice is None:
            assert lines == []
            assert "uvfits_precision" not in record
        else:
            assert lines == [f"uvfits_precision={choice}"]
            assert record["uvfits_precision"] == choice
            assert fits.getheader(path, 0)["BITPIX"] == bitpix[choice]


def test_a_record_whose_precision_disagrees_with_the_data_is_refused(
    tmp_path: Path,
) -> None:
    simulator = Simulator.from_mapping(
        _mapping(tmp_path, 1, "double"), base_dir=tmp_path
    )
    simulator.run(progress=False)
    path = simulator.save(
        tmp_path / "narrow.uvfits",
        format=ResultFormat.UVFITS,
        export_pol_convention="sum",
        export_feed_label_order="x_east",
        uvfits_precision="float32",
    )
    assert read_uvfits(path).visibilities.dtype == np.complex64
    _replace_in_projection_record(
        path, '"uvfits_precision":"float32"', '"uvfits_precision":"float64"'
    )
    assert _projection_record(path)["uvfits_precision"] == "float64"
    with pytest.raises(UnsafeResultInputError, match="uvfits_precision"):
        read_uvfits(path)


def _replace_in_projection_record(path: Path, old: str, new: str) -> None:
    """Edit the record's text in place, across the cards it is cut into.

    The record carries the run's paths, so where its 72-character cards are cut
    depends on the length of the temporary directory; a search of the raw
    file bytes misses ``old`` whenever it straddles two cards (27 of 90
    directory lengths under the macOS temporary directory). ``old`` and ``new``
    have the same length, so every card keeps its length and the file its size.
    """
    assert len(old) == len(new)
    with fits.open(path) as handle:
        cards = [card for card in handle[0].header.cards if card.keyword == "HISTORY"]
    prefix = "RADIOSIM_PROJECTION_JSON="
    start = next(
        index for index, card in enumerate(cards) if str(card.value).startswith(prefix)
    )
    record_cards = cards[start:]
    joined = "".join(str(card.value) for card in record_cards)
    assert joined.count(old) == 1
    edited = joined.replace(old, new)
    content = path.read_bytes()
    offset = 0
    for card in record_cards:
        value = str(card.value)
        replacement = edited[offset : offset + len(value)]
        offset += len(value)
        if replacement == value:
            continue
        old_image = card.image.encode("ascii")
        new_image = fits.Card("HISTORY", replacement).image.encode("ascii")
        assert len(new_image) == len(old_image) and content.count(old_image) == 1
        content = content.replace(old_image, new_image)
    path.write_bytes(content)
