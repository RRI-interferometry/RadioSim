"""The three MWA metafits antenna numberings, each checked against its source.

The metafits fixture is laid out as a real one is: two rows per tile (one per
polarization) in correlator-input order, with the ``Input``, ``Antenna``,
``Tile``, ``TileName``, ``Pol``, ``Rx``, ``Slot``, ``Flag``, ``Length``,
``North``, ``East``, ``Height`` and ``Gains`` columns.  Its tiles are chosen so
that ordering them by ``Antenna`` and by ``Tile`` gives different orders.

The oracles are independent of RadioSim's loader: pyuvdata's own metafits
reader for ``tile`` (pyuvdata numbers MWA antennas by ``Tile``), the
``Antenna`` column as Astropy reads it for ``correlator_input``, and a ranking
of the distinct ``Tile`` values for ``tile_rank`` (WODEN sorts tiles by
``Tile`` and writes them as stations 1 to N).
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from astropy.io import fits
from pyuvdata import UVData
from pyuvdata.uvdata.mwa_corr_fits import read_metafits

import radiosim.io.uvfits as uvfits_module
from radiosim import Simulator
from radiosim.io.result_errors import FormatRepresentationError
from radiosim.io.result_format import ResultFormat

# (Antenna, Tile, TileName, East, North, Height): correlator order is not
# Tile order, and Tile reaches past 254 as Phase II tile IDs do.
_TILES = (
    (0, 1031, "HexS31", 31.5, -12.25, 377.5),
    (1, 11, "Tile011", -7.0, 4.5, 376.75),
    (2, 2042, "LBE42", 120.25, 60.0, 378.0),
    (3, 105, "Tile105", 15.75, 22.5, 377.25),
)


def _write_metafits(path: Path) -> Path:
    rows = [
        (2 * antenna + pol, antenna, tile, name, "YX"[pol], east, north, height)
        for antenna, tile, name, east, north, height in _TILES
        for pol in (0, 1)
    ]
    count = len(rows)

    def column(index: int) -> np.ndarray:
        return np.asarray([row[index] for row in rows])

    columns = [
        fits.Column(name="Input", format="I", array=column(0)),
        fits.Column(name="Antenna", format="I", array=column(1)),
        fits.Column(name="Tile", format="I", array=column(2)),
        fits.Column(name="TileName", format="8A", array=column(3)),
        fits.Column(name="Pol", format="1A", array=column(4)),
        fits.Column(name="Rx", format="I", array=np.ones(count, dtype=np.int16)),
        fits.Column(name="Slot", format="I", array=np.ones(count, dtype=np.int16)),
        fits.Column(name="Flag", format="I", array=np.zeros(count, dtype=np.int16)),
        fits.Column(name="Length", format="14A", array=np.full(count, "EL_100")),
        fits.Column(name="North", format="E", array=column(6)),
        fits.Column(name="East", format="E", array=column(5)),
        fits.Column(name="Height", format="E", array=column(7)),
        fits.Column(
            name="Gains", format="24I", array=np.full((count, 24), 64, np.int16)
        ),
    ]
    primary = fits.PrimaryHDU()
    primary.header["TELESCOP"] = "MWA"
    primary.header["INSTRUME"] = "128T"
    fits.HDUList(
        [primary, fits.BinTableHDU.from_columns(columns, name="TILEDATA")]
    ).writeto(path)
    return path


def _mapping(
    tmp_path: Path,
    numbering: str,
    **instrument: object,
) -> dict[str, Any]:
    metafits = _write_metafits(tmp_path / "obs.metafits")
    return {
        "instrument": {
            "source": {
                "kind": "layout_file",
                "path": str(metafits),
                "format": "mwa_metafits",
                "telescope_name": "MWA",
                "antenna_numbering": numbering,
                "tile_height": "local_up",
            },
            "location": {
                "longitude_deg": 116.67,
                "latitude_deg": -26.7033,
                "height_m": 377.827,
            },
            "default_diameter_m": 4.0,
            **instrument,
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
            "duration_seconds": 2.0,
            "time_step_seconds": 1.0,
            "exposure_rule": "full_cadence",
        },
        "obs_frequency": {
            "mode": "explicit",
            "channel_frequencies_hz": [150e6, 151e6],
            "channel_widths_hz": [1e6, 1e6],
        },
        "sky_model": {
            "sources": [{"kind": "test_sources", "num_sources": 1, "seed": 3}]
        },
        "execution": {"backend": "numpy", "offline": True},
    }


def _simulator(tmp_path: Path, numbering: str, **instrument: object) -> Simulator:
    simulator = Simulator.from_mapping(
        _mapping(tmp_path, numbering, **instrument), base_dir=tmp_path
    )
    simulator._ensure_instrument_state()
    return simulator


def _expected(tmp_path: Path, numbering: str) -> dict[int, str]:
    """Return number -> TileName from a reader that is not RadioSim's."""
    path = tmp_path / "oracle.metafits"
    if not path.exists():
        _write_metafits(path)
    if numbering == "tile":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            info = read_metafits(str(path), telescope_info_only=True)
        return {
            int(number): str(name)
            for number, name in zip(
                info["antenna_numbers"], info["antenna_names"], strict=True
            )
        }
    with fits.open(path) as handle:
        table = handle["TILEDATA"].data
        names = [str(name) for name in table["TileName"]]
        if numbering == "correlator_input":
            return {
                int(number): name
                for number, name in zip(table["Antenna"], names, strict=True)
            }
        tiles = {
            int(tile): name for tile, name in zip(table["Tile"], names, strict=True)
        }
    return {rank: tiles[tile] for rank, tile in enumerate(sorted(tiles), start=1)}


@pytest.mark.parametrize("numbering", ["tile", "correlator_input", "tile_rank"])
def test_each_numbering_matches_its_reference(tmp_path: Path, numbering: str) -> None:
    simulator = _simulator(tmp_path, numbering)
    instrument = simulator.instrument
    expected = _expected(tmp_path, numbering)

    numbers = [antenna.id.number for antenna in instrument.antennas]
    assert {antenna.id.number: antenna.id.name for antenna in instrument.antennas} == (
        expected
    )
    # Antennas, and so baselines, are in the order of the chosen number.
    assert numbers == sorted(expected)
    pairs = [
        (baseline.ant1.number, baseline.ant2.number)
        for baseline in simulator._instrument_state.selection.baselines
    ]
    assert pairs == sorted(pairs)
    assert {number for pair in pairs for number in pair} == set(expected)
    # The name and the position belong to the tile whatever the number.
    positions = {
        name: (east, north, height) for *_ids, name, east, north, height in _TILES
    }
    for antenna in instrument.antennas:
        assert antenna.position_enu_m == positions[antenna.id.name]
    snapshot = instrument.to_snapshot()
    assert snapshot["source"]["antenna_numbering"] == numbering
    # The fixture is meaningful: its two column orders differ.
    by_antenna = [tile for _antenna, tile, *_rest in sorted(_TILES)]
    assert by_antenna != sorted(by_antenna)


def test_only_an_mwa_instrument_records_an_antenna_numbering(tmp_path: Path) -> None:
    (tmp_path / "mwa").mkdir()
    mwa = _simulator(tmp_path / "mwa", "tile_rank")
    assert mwa.instrument.to_snapshot()["source"]["antenna_numbering"] == "tile_rank"

    mapping = _mapping(tmp_path, "tile")
    layout = tmp_path / "layout.txt"
    layout.write_text("Name Number E N U\nA0 0 0 0 0\nA1 1 14 0 0\n", "utf-8")
    mapping["instrument"]["source"] = {
        "kind": "layout_file",
        "path": str(layout),
        "format": "radiosim",
        "telescope_name": "Local",
    }
    simulator = Simulator.from_mapping(mapping, base_dir=tmp_path)
    simulator._ensure_instrument_state()

    assert "antenna_numbering" not in simulator.instrument.to_snapshot()["source"]


@pytest.mark.parametrize(
    ("numbering", "number"),
    [("tile", 1031), ("correlator_input", 0), ("tile_rank", 3)],
)
def test_a_diameter_override_by_number_follows_the_numbering(
    tmp_path: Path, numbering: str, number: int
) -> None:
    # Each number names tile HexS31 under its own numbering.
    simulator = _simulator(
        tmp_path,
        numbering,
        diameter_overrides=[
            {"antenna": {"kind": "number", "number": number}, "diameter_m": 6.0}
        ],
    )

    diameters = {
        antenna.id.name: antenna.diameter_m for antenna in simulator.instrument.antennas
    }
    assert diameters == {"HexS31": 6.0, "Tile011": 4.0, "LBE42": 4.0, "Tile105": 4.0}


def _antenna_number_warnings(caught: list[warnings.WarningMessage]) -> list[str]:
    return [
        str(item.message)
        for item in caught
        if issubclass(item.category, uvfits_module.UvfitsAntennaNumberWarning)
    ]


def test_tile_numbering_exports_to_uvfits_with_one_caution(tmp_path: Path) -> None:
    simulator = Simulator.from_mapping(_mapping(tmp_path, "tile"), base_dir=tmp_path)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        simulator.check_result_format(
            ResultFormat.UVFITS,
            export_pol_convention="sum",
            export_feed_label_order="x_east",
            uvfits_precision="float32",
        )
    messages = _antenna_number_warnings(caught)
    assert len(messages) == 1
    for text in (
        "above 254",
        "up to 2042",
        "CASA 6.7.6",
        "Measurement Set",
        "tile_rank",
    ):
        assert text in messages[0]
    # Only what was measured to import is recommended.
    assert "correlator_input" not in messages[0]

    simulator.run()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        target = simulator.save(
            tmp_path / "mwa.uvfits",
            format=ResultFormat.UVFITS,
            export_pol_convention="sum",
            export_feed_label_order="x_east",
            uvfits_precision="float32",
        )
    # The pre-run check gave the caution for this run; the writer does not repeat it.
    assert _antenna_number_warnings(caught) == []

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        stored = UVData.from_file(str(target))
    assert dict(
        zip(
            (int(number) for number in stored.telescope.antenna_numbers),
            (str(name) for name in stored.telescope.antenna_names),
            strict=True,
        )
    ) == _expected(tmp_path, "tile")


def test_correlator_input_needs_the_uvfits_numbering_stated(tmp_path: Path) -> None:
    # Its numbers start at 0, on which CASA 6.7.6 importuvfits failed.
    simulator = Simulator.from_mapping(
        _mapping(tmp_path, "correlator_input"), base_dir=tmp_path
    )

    with pytest.raises(FormatRepresentationError) as refused:
        simulator.check_result_format(
            ResultFormat.UVFITS,
            export_pol_convention="sum",
            export_feed_label_order="x_east",
            uvfits_precision="float32",
        )
    for text in ("uvfits_antenna_numbers is required", "CASA 6.7.6", "add_one"):
        assert text in str(refused.value)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        simulator.check_result_format(
            ResultFormat.UVFITS,
            uvfits_antenna_numbers="add_one",
            export_pol_convention="sum",
            export_feed_label_order="x_east",
            uvfits_precision="float32",
        )
        simulator.run()
        target = simulator.save(
            tmp_path / "corr.uvfits",
            format=ResultFormat.UVFITS,
            uvfits_antenna_numbers="add_one",
            export_pol_convention="sum",
            export_feed_label_order="x_east",
            uvfits_precision="float32",
        )
    assert _antenna_number_warnings(caught) == []

    # pyuvdata sees each Antenna value plus 1 under its own TileName.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        stored = UVData.from_file(str(target))
    expected = _expected(tmp_path, "correlator_input")
    assert dict(
        zip(
            (int(number) for number in stored.telescope.antenna_numbers),
            (str(name) for name in stored.telescope.antenna_names),
            strict=True,
        )
    ) == {number + 1: name for number, name in expected.items()}


def test_tile_rank_exports_to_uvfits_without_a_warning(tmp_path: Path) -> None:
    simulator = Simulator.from_mapping(
        _mapping(tmp_path, "tile_rank"), base_dir=tmp_path
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        simulator.check_result_format(
            ResultFormat.UVFITS,
            export_pol_convention="sum",
            export_feed_label_order="x_east",
            uvfits_precision="float32",
        )
        simulator.run()
        _ = simulator.save(
            tmp_path / "rank.uvfits",
            format=ResultFormat.UVFITS,
            export_pol_convention="sum",
            export_feed_label_order="x_east",
            uvfits_precision="float32",
        )

    assert _antenna_number_warnings(caught) == []


def test_a_direct_write_uvfits_call_warns(tmp_path: Path) -> None:
    # Without the pre-run check, the writer gives the caution itself.
    simulator = Simulator.from_mapping(_mapping(tmp_path, "tile"), base_dir=tmp_path)
    result = simulator.run()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _ = uvfits_module.write_uvfits(
            result,
            tmp_path / "direct.uvfits",
            export_pol_convention="sum",
            export_feed_label_order="x_east",
            uvfits_precision="float32",
        )

    messages = _antenna_number_warnings(caught)
    assert len(messages) == 1
    assert "above 254" in messages[0]
