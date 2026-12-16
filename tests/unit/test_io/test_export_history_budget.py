"""The projection HISTORY is shortened to fit its readers' HISTORY bounds.

RadioSim's UVFITS and Measurement Set readers refuse a HISTORY longer than
16,000 bytes, each counted its own way: the UVFITS header screen adds one
newline per 72-character card, and pyuvdata's readers add their own framing
and version line.  The Measurement Set reader also refuses more than 1,024
HISTORY rows.  The UVFITS screen also reads at most 262,144 bytes of the
primary header (3,276 card images), so thousands of short history lines, or a
telescope name of about 105,000 characters, are budgeted too: the card images
are counted from the files' raw bytes here.  Escaped UVFITS history
lines are decoded with ``json`` and compared with the originals.  These tests read the written files with pyuvdata, Astropy
and casacore, decode the projection record with their own code, and count the
bytes those readers return, so they do not rely on the writer's own checks.
"""

from __future__ import annotations

import hashlib
import json
import random
import warnings
from collections.abc import Mapping
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import pytest
from astropy.io import fits
from click.testing import CliRunner
from pyuvdata import UVData

from radiosim.cli.main import cli
from radiosim.io.hdf5 import load_result_hdf5, write_result_hdf5
from radiosim.io.measurement_set import write_measurement_set
from radiosim.io.standard_visibility import project_simulation_result
from radiosim.io.uvfits import write_uvfits
from tests.support.uvfits_choices import (
    SUM_CONVENTION_OPTIONS,
    UVFITS_KEEP_FLOAT64_OPTIONS,
    uvfits_choices_for,
    uvfits_choices_if,
)
from tests.unit.test_io.test_standard_visibility import build_standard_result

_PREFIX = "RADIOSIM_PROJECTION_JSON="
_LIMIT = 16_000
_EXTENSIONS = {"uvfits": ".uvfits", "ms": ".ms"}
_needs_casacore = pytest.mark.skipif(
    find_spec("casacore") is None, reason="Measurement Set export needs casacore"
)


def _layout(tmp_path: Path, diameters: tuple[str, ...]) -> Path:
    rows = [
        f"A{index} {index} 0 {14.0 * index} {3.0 * index} 0.0 "
        f"{diameters[index % len(diameters)]}"
        for index in range(12)
    ]
    path = tmp_path / "layout.txt"
    path.write_text(
        "Name Number BeamID E N U Diameter\n" + "\n".join(rows) + "\n",
        encoding="utf-8",
    )
    return path


def _simulate(layout: Path, output: Path, output_format: str, channels: int) -> Any:
    return CliRunner().invoke(
        cli,
        [
            "simulate",
            "--antenna-layout",
            str(layout),
            "--telescope-name",
            "T",
            "--frequencies",
            ",".join(str(100 + index) for index in range(channels)),
            "--channel-widths-mhz",
            ",".join("1" for _ in range(channels)),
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
            output_format,
            "--output",
            str(output),
            *SUM_CONVENTION_OPTIONS,
            *(UVFITS_KEEP_FLOAT64_OPTIONS if output_format == "uvfits" else ()),
        ],
    )


def _loaded_history(path: Path) -> str:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return str(UVData.from_file(str(path)).history)


def _screened_bytes(path: Path) -> int:
    """Count the HISTORY as each file's own header or table screen sees it."""
    if path.suffix == ".uvfits":
        cards = [
            card for card in fits.getheader(path, 0).cards if card.keyword == "HISTORY"
        ]
        return len("\n".join(card.image[8:].rstrip(" ") for card in cards).encode())
    import casacore.tables as tables

    with tables.table(str(path / "HISTORY"), ack=False) as history:
        messages = [str(message) for message in history.getcol("MESSAGE")]
    return len("\n".join(messages).encode())


def _record(history: str) -> dict[str, Any]:
    lines = history.splitlines()
    starts = [index for index, line in enumerate(lines) if line.startswith(_PREFIX)]
    assert len(starts) == 1
    text = lines[starts[0]][len(_PREFIX) :] + "".join(lines[starts[0] + 1 :])
    record, _end = json.JSONDecoder().raw_decode(text)
    return record


def _assert_within_every_reader(path: Path) -> str:
    history = _loaded_history(path)
    assert len(history.encode()) <= _LIMIT
    assert _screened_bytes(path) <= _LIMIT
    return history


@pytest.mark.parametrize(
    "output_format",
    ["uvfits", pytest.param("ms", marks=_needs_casacore)],
)
def test_an_array_with_three_diameters_exports(
    tmp_path: Path,
    output_format: str,
) -> None:
    # Reported: the beam snapshot of three diameters is about 9,000 bytes, so
    # the full record fits on its own but not after the earlier lines.
    target = tmp_path / f"result{_EXTENSIONS[output_format]}"

    result = _simulate(
        _layout(tmp_path, ("14.0", "12.0", "6.0")), target, output_format, 3
    )

    assert result.exit_code == 0, " ".join(result.output.split())
    record = _record(_assert_within_every_reader(target))
    assert record["provenance_omitted"] is True
    assert record["beam"] == {
        "full_provenance": "available in HDF5 or summary metadata",
        "provenance_omitted": True,
    }
    assert set(record["instrument"]) == {"instrument_sha256", "name"}
    assert record["instrument"]["name"] == "T"


def _joined_history_bytes(result: Any, output_format: str) -> int:
    """Measure the HISTORY text the projection joins, to place the padding.

    Only the size of the padding depends on it; the assertions read the files.
    """
    projected = project_simulation_result(
        result, format=output_format, **uvfits_choices_if(result, output_format)
    )
    return len(str(projected.uvdata.history).encode())


@pytest.mark.parametrize(
    "output_format",
    ["uvfits", pytest.param("ms", marks=_needs_casacore)],
)
@pytest.mark.parametrize(
    "joined_bytes",
    [
        # The joined text fits, but a reader's count does not: the UVFITS
        # screen adds a newline per card, pyuvdata adds its framing.
        pytest.param(_LIMIT - 20, id="reader-count-over"),
        # The full record fits on its own, the joined text does not.
        pytest.param(_LIMIT + 500, id="joined-text-over"),
    ],
)
def test_a_record_that_does_not_fit_its_readers_is_shortened(
    tmp_path: Path,
    output_format: str,
    joined_bytes: int,
) -> None:
    base = build_standard_result(tmp_path / "base", history=("pad",))
    padding = joined_bytes - _joined_history_bytes(base, output_format)
    assert padding > 100
    # Lines of at most 72 characters, so each is one UVFITS card.
    count, remainder = divmod(padding, 71)
    history = ("pad" + "p" * remainder,) + tuple(
        f"{index:05d}" + "p" * 65 for index in range(count)
    )
    result = build_standard_result(tmp_path / "padded", history=history)
    target = tmp_path / f"result{_EXTENSIONS[output_format]}"
    writer = write_uvfits if output_format == "uvfits" else write_measurement_set

    _ = writer(result, target, **uvfits_choices_if(result, output_format))

    loaded = _assert_within_every_reader(target)
    record = _record(loaded)
    assert record["provenance_omitted"] is True
    assert set(record["instrument"]) == {"instrument_sha256", "name"}
    # Omitting the two snapshots was enough: the earlier lines are all there.
    lines = loaded.splitlines()
    assert all(line in lines for line in history)


@pytest.mark.parametrize("output_format", ["uvfits", "ms"])
def test_omitted_items_are_named_in_the_file_and_kept_in_hdf5(
    tmp_path: Path,
    output_format: str,
) -> None:
    if output_format == "ms" and find_spec("casacore") is None:
        pytest.skip("Measurement Set export needs casacore")
    # A telescope name and earlier history lines that cannot fit even after the
    # instrument and beam snapshots are omitted.
    name = "Array " + "N" * 9_000
    history = tuple(f"note {index:04d} " + "h" * 60 for index in range(250))
    result = build_standard_result(
        tmp_path / "inputs", telescope_name=name, history=history
    )
    target = tmp_path / f"result{_EXTENSIONS[output_format]}"
    writer = write_uvfits if output_format == "uvfits" else write_measurement_set

    _ = writer(result, target, **uvfits_choices_if(result, output_format))

    loaded = _assert_within_every_reader(target)
    record = _record(loaded)
    assert record["provenance_omitted"] is True
    assert record["instrument"] == {
        "full_provenance": "available in HDF5 or summary metadata",
        "instrument_sha256": result.instrument.provenance.instrument_sha256,
        "name_omitted": True,
    }
    digest = hashlib.sha256("\n".join(history).encode("utf-8")).hexdigest()
    omission = (
        f"result_history_omitted=lines:250;sha256:{digest};"
        "full_history=available-in-hdf5-or-summary-metadata"
    )
    # UVFITS cuts a line into 72-character cards; join them back.
    assert omission in loaded.replace("\n", "")
    assert not any(line in loaded for line in history)

    # The native result keeps everything the export left out.
    stored = load_result_hdf5(write_result_hdf5(result, tmp_path / "result.h5"))
    assert stored.instrument_snapshot["name"] == name
    assert _plain(stored.instrument_snapshot) == _plain(result.instrument.to_snapshot())
    assert _plain(stored.beam_snapshot) == _plain(result.beam_state.to_snapshot())
    assert stored.history == history
    assert hashlib.sha256("\n".join(stored.history).encode()).hexdigest() == digest


def _plain(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


@pytest.mark.parametrize("output_format", ["uvfits", "ms"])
def test_a_long_name_alone_drops_only_the_name(
    tmp_path: Path,
    output_format: str,
) -> None:
    if output_format == "ms" and find_spec("casacore") is None:
        pytest.skip("Measurement Set export needs casacore")
    history = ("a short result history line",)
    result = build_standard_result(
        tmp_path / "inputs", telescope_name="Array " + "N" * 15_000, history=history
    )
    target = tmp_path / f"result{_EXTENSIONS[output_format]}"
    writer = write_uvfits if output_format == "uvfits" else write_measurement_set

    _ = writer(result, target, **uvfits_choices_if(result, output_format))

    loaded = _assert_within_every_reader(target)
    assert _record(loaded)["instrument"]["name_omitted"] is True
    assert history[0] in loaded.splitlines()
    assert not any(
        line.startswith("result_history_omitted=") for line in loaded.splitlines()
    )


_LINE_PREFIX = "RADIOSIM_HISTORY_LINE_JSON="


def _history_lines(seed: int) -> tuple[str, ...]:
    # Lines that need escaping, lines that do not, and lines that look escaped.
    fixed = (
        "literal \\u00e9 and real \u00e9",
        "literal \u00e9 and real \u00e9",
        "C:\\data\\new\\x",
        _LINE_PREFIX + "not json",
        'tab\there and a quote " here',
        "carriage\rreturn",
        "dish \U0001f4e1 and DEL \x7f",
        "plain ascii line",
    )
    rng = random.Random(seed)
    alphabet = [chr(code) for code in range(0x20, 0x7F)] + list(
        '\\"\t\r\x0b\x0c\x85\u2028\x7f\u00e9\u4e2d\U0001f4e1'
    )
    drawn: list[str] = []
    while len(drawn) < 24:
        line = "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 60)))
        if line.strip() == line and line:
            drawn.append(line[:72])
    return fixed + tuple(drawn)


def _decode_lines(text_lines: list[str]) -> list[str]:
    """Decode HISTORY lines with ``json``: an escaped line is one JSON string."""
    decoded: list[str] = []
    index = 0
    while index < len(text_lines):
        line = text_lines[index]
        if line.startswith("radiosim_version="):
            break
        if not line.startswith(_LINE_PREFIX):
            decoded.append(line)
            index += 1
            continue
        joined = line[len(_LINE_PREFIX) :]
        while True:
            try:
                value, end = json.JSONDecoder().raw_decode(joined)
            except json.JSONDecodeError:
                end = -1
            if end == len(joined):
                break
            index += 1
            joined += text_lines[index]
        decoded.append(value)
        index += 1
    return decoded


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_uvfits_history_lines_read_back_exactly(tmp_path: Path, seed: int) -> None:
    history = _history_lines(seed)
    result = build_standard_result(tmp_path / "inputs", history=history)

    target = write_uvfits(
        result, tmp_path / "history.uvfits", **uvfits_choices_for(result)
    )

    with fits.open(target) as handle:
        cards = [
            str(card.value)
            for card in handle[0].header.cards
            if card.keyword == "HISTORY"
        ]
    assert all(" " <= character <= "~" for card in cards for character in card)
    # The reviewer's two lines differ by one backslash; they stay distinct.
    assert _decode_lines(cards)[: len(history)] == list(history)
    assert _decode_lines(_loaded_history(target).splitlines())[: len(history)] == (
        list(history)
    )
    # A line of printable ASCII that does not start with the prefix is kept.
    for line in history:
        if all(" " <= character <= "~" for character in line) and not (
            line.startswith(_LINE_PREFIX)
        ):
            assert line in cards

    # A Measurement Set stores the same lines as written, one row per line (a
    # line pyuvdata splits, at a carriage return for example, spans rows).
    if find_spec("casacore") is None:
        return
    import casacore.tables as tables

    stored = write_measurement_set(
        result,
        tmp_path / "history.ms",
        export_pol_convention="sum",
        export_feed_label_order="x_east",
    )
    with tables.table(str(stored / "HISTORY"), ack=False) as table:
        messages = [str(message) for message in table.getcol("MESSAGE")]
    expected = [piece for line in history for piece in line.splitlines()]
    assert messages[: len(expected)] == expected


def test_the_uvfits_count_includes_pyuvdata_s_version_line(tmp_path: Path) -> None:
    # Pad until pyuvdata's own HISTORY string, version line included, is just
    # over the limit while the cards alone are under it.
    base = build_standard_result(tmp_path / "base", history=("pad",))
    loaded = len(
        _loaded_history(
            write_uvfits(base, tmp_path / "base.uvfits", **uvfits_choices_for(base))
        ).encode()
    )
    padding = _LIMIT + 10 - loaded
    count, remainder = divmod(padding, 71)
    history = ("pad" + "p" * remainder,) + tuple(
        f"{index:05d}" + "q" * 65 for index in range(count)
    )
    result = build_standard_result(tmp_path / "padded", history=history)

    target = write_uvfits(
        result, tmp_path / "padded.uvfits", **uvfits_choices_for(result)
    )

    record = _record(_assert_within_every_reader(target))
    assert record["provenance_omitted"] is True


@_needs_casacore
def test_a_measurement_set_holds_at_most_1024_history_rows(tmp_path: Path) -> None:
    history = tuple(f"n{index}" for index in range(1_100))
    result = build_standard_result(tmp_path / "inputs", history=history)

    target = write_measurement_set(
        result,
        tmp_path / "rows.ms",
        export_pol_convention="sum",
        export_feed_label_order="x_east",
    )

    import casacore.tables as tables

    with tables.table(str(target / "HISTORY"), ack=False) as table:
        assert table.nrows() <= 1_024
    loaded = _assert_within_every_reader(target)
    digest = hashlib.sha256("\n".join(history).encode("utf-8")).hexdigest()
    assert f"result_history_omitted=lines:1100;sha256:{digest};" in loaded


def _primary_header_images(path: Path) -> tuple[int, int]:
    """Count a file's primary-header card images, END included, from its bytes.

    Returns the total and the HISTORY images.  Read with plain file I/O, not
    with Astropy or the writer's own screen.
    """
    images = 0
    history = 0
    with path.open("rb") as handle:
        while True:
            block = handle.read(2880)
            assert len(block) == 2880
            for offset in range(0, 2880, 80):
                card = block[offset : offset + 80]
                images += 1
                history += card[:8] == b"HISTORY "
                if card[:8] == b"END     ":
                    return images, history


# 262,144 bytes is 91 whole blocks of 2,880 bytes, 36 card images each.
_MAX_HEADER_IMAGES = (262_144 // 2880) * 36


@pytest.mark.parametrize("count", [3_082, 3_200, 20_000])
def test_many_short_history_lines_fit_the_whole_primary_header(
    tmp_path: Path, count: int
) -> None:
    # Before the budget, 3,082 one-character lines on this fixture wrote a
    # primary header the reader then refused ("exceeds the bounded size").
    history = tuple("x" for _ in range(count))
    result = build_standard_result(tmp_path / "inputs", history=history)

    target = write_uvfits(
        result, tmp_path / "short-lines.uvfits", **uvfits_choices_for(result)
    )

    images, _history = _primary_header_images(target)
    assert images <= _MAX_HEADER_IMAGES
    loaded = _assert_within_every_reader(target)
    if count == 20_000:
        digest = hashlib.sha256("\n".join(history).encode("utf-8")).hexdigest()
        # UVFITS cuts the line into 72-character cards; join them to search.
        joined = loaded.replace("\n", "")
        assert f"result_history_omitted=lines:20000;sha256:{digest};" in joined


@pytest.mark.parametrize(
    ("preset", "first", "name_length", "precision", "convention"),
    [
        ("double", 1, 12, "float32", "sum"),
        ("double", 1, 12, "float64", "avg"),
        ("mixed", 1, 69, None, "sum"),
        ("double", 300, 300, "float32", "sum"),
        ("double", 300, 300, "float64", "sum"),
    ],
)
def test_the_other_primary_header_cards_are_counted_exactly(
    tmp_path: Path,
    preset: str,
    first: int,
    name_length: int,
    precision: str | None,
    convention: str,
) -> None:
    from radiosim import Simulator
    from radiosim.io.result_format import ResultFormat
    from radiosim.io.standard_visibility import uvfits_other_header_images
    from tests.unit.test_io.test_uvfits_export_choices import _mapping

    mapping = _mapping(tmp_path, first, preset)
    name = ("Array" + "N" * name_length)[:name_length]
    mapping["instrument"]["source"]["telescope_name"] = name
    simulator = Simulator.from_mapping(mapping, base_dir=tmp_path)
    simulator.run(progress=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        target = simulator.save(
            tmp_path / "cards.uvfits",
            format=ResultFormat.UVFITS,
            export_pol_convention=convention,
            export_feed_label_order="x_east",
            uvfits_precision=precision,
        )

    images, history = _primary_header_images(target)
    header = fits.getheader(target, 0)
    assert header["TELESCOP"] == name
    predicted = uvfits_other_header_images(
        telescope_name=name,
        instrument=name,
        object_name=str(header["OBJECT"]),
        vis_units="Jy",
        frame="icrs",
        pol_convention=convention,
        single_precision=header["BITPIX"] == -32,
        baseline_parameter=first + 4 < 255,
    )
    assert images - history == predicted


def _long_name_simulator(tmp_path: Path, length: int) -> Any:
    from radiosim import Simulator
    from tests.unit.test_io.test_uvfits_export_choices import _mapping

    mapping = _mapping(tmp_path, 1, "double")
    mapping["instrument"]["source"]["telescope_name"] = "T" * length
    return Simulator.from_mapping(mapping, base_dir=tmp_path)


_UVFITS_FLOAT32 = {
    "export_pol_convention": "sum",
    "export_feed_label_order": "x_east",
    "uvfits_precision": "float32",
}


def test_a_telescope_name_too_long_for_any_header_is_refused_before_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from radiosim.io.result_errors import FormatRepresentationError
    from radiosim.io.result_format import ResultFormat
    from radiosim.simulator.rime import RIMESimulator

    def forbidden(self: object, request: object) -> object:
        raise AssertionError("the solver ran")

    monkeypatch.setattr(RIMESimulator, "solve", forbidden)
    # TELESCOP and INSTRUME both hold the name; at 106,531 characters they
    # alone, with the other cards and one HISTORY card, pass 3,276 images.
    simulator = _long_name_simulator(tmp_path, 106_531)
    with pytest.raises(
        FormatRepresentationError, match="telescope name of 106531 characters"
    ):
        simulator.check_result_format(ResultFormat.UVFITS, **_UVFITS_FLOAT32)


@pytest.mark.parametrize(("length", "exports"), [(100_000, True), (105_500, False)])
def test_a_long_telescope_name_is_budgeted_before_the_file_is_written(
    tmp_path: Path, length: int, exports: bool
) -> None:
    from radiosim.io.result_errors import FormatRepresentationError
    from radiosim.io.result_format import ResultFormat

    simulator = _long_name_simulator(tmp_path, length)
    simulator.check_result_format(ResultFormat.UVFITS, **_UVFITS_FLOAT32)
    simulator.run(progress=False)
    target = tmp_path / "named.uvfits"
    if exports:
        simulator.save(target, format=ResultFormat.UVFITS, **_UVFITS_FLOAT32)
        assert _primary_header_images(target)[0] <= _MAX_HEADER_IMAGES
        assert fits.getheader(target, 0)["TELESCOP"] == "T" * length
        return
    with pytest.raises(
        FormatRepresentationError, match="even with every omittable item omitted"
    ):
        simulator.save(target, format=ResultFormat.UVFITS, **_UVFITS_FLOAT32)
    assert (
        sorted(path.name for path in tmp_path.iterdir() if "named" in path.name) == []
    )
