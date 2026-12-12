"""The two readings of the MWA metafits ``Height`` column.

References: the MWA metafits definition (``Height_Code`` true: local Up plus the
array centre's 377.8269 m; false: height above the WGS84 ellipsoid), ERFA's
geocentric-to-geodetic conversion through astropy, and pyuvdata's own metafits
reader.  The real file is one pyuvdata ships in its own package; nothing is
downloaded or copied here.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import EarthLocation
from astropy.io import fits
from pydantic import ValidationError

from radiosim.core.instrument_resolution import (
    InstrumentFormatError,
    resolve_instrument,
)
from radiosim.io.instrument_config import (
    InstrumentConfig,
    InstrumentLocationConfig,
    LayoutFileSourceConfig,
)

pyuvdata = pytest.importorskip("pyuvdata")

#: mwalib's MWA array centre.
CENTRE = EarthLocation.from_geodetic(
    2.0362898668561042 * u.rad, -0.4660608448386394 * u.rad, 377.8269 * u.m
)
OFFSET_M = 377.8269

# (Antenna, Tile, TileName, East, North, Height, Height_Code).  The codes of the
# last two contradict their names, so a reader that went by name would show.
TILES = (
    (0, 11, "Tile011", -7.0, 4.5, 376.75, 1),
    (1, 1031, "HexS31", 31.5, -12.25, 377.5, 1),
    (2, 2031, "LBD7", 3200.0, -1400.0, 376.795, 0),
    (3, 2042, "LBE42", 2100.0, 1800.0, 377.0, 1),
    (4, 105, "Tile105", -2500.0, 900.0, 374.5, 0),
)


def _write(path: Path, *, codes: bool = True, code_values=None) -> Path:
    rows = [
        (2 * row[0] + pol, *row[:3], "YX"[pol], *row[3:])
        for row in TILES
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
        fits.Column(name="Flag", format="I", array=np.zeros(count, dtype=np.int16)),
        fits.Column(name="Length", format="14A", array=np.full(count, "EL_100")),
        fits.Column(name="North", format="E", unit="m", array=column(6)),
        fits.Column(name="East", format="E", unit="m", array=column(5)),
        fits.Column(name="Height", format="E", unit="m", array=column(7)),
        fits.Column(
            name="Gains", format="24I", array=np.full((count, 24), 64, np.int16)
        ),
    ]
    if codes:
        values = column(8) if code_values is None else np.full(count, code_values)
        columns.append(fits.Column(name="Height_Code", format="I", array=values))
    primary = fits.PrimaryHDU()
    primary.header["TELESCOP"] = "MWA"
    primary.header["INSTRUME"] = "128T"
    fits.HDUList(
        [primary, fits.BinTableHDU.from_columns(columns, name="TILEDATA")]
    ).writeto(path)
    return path


def _resolve(path: Path, tile_height: str):
    return resolve_instrument(
        InstrumentConfig(
            source=LayoutFileSourceConfig(
                path=path,
                format="mwa_metafits",
                telescope_name="MWA",
                antenna_numbering="tile",
                tile_height=tile_height,
            ),
            location=InstrumentLocationConfig(
                longitude_deg=float(CENTRE.lon.deg),
                latitude_deg=float(CENTRE.lat.deg),
                height_m=OFFSET_M,
            ),
            default_diameter_m=4.0,
        )
    )


def _positions(instrument) -> dict[str, np.ndarray]:
    return {
        antenna.id.name: np.array(antenna.position_enu_m)
        for antenna in instrument.antennas
    }


def _ellipsoidal_height(enu: np.ndarray) -> float:
    """Height above the ellipsoid of a point about the array centre, by ERFA."""
    lon, lat = CENTRE.lon.rad, CENTRE.lat.rad
    east = np.array([-np.sin(lon), np.cos(lon), 0.0])
    up = np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
    north = np.cross(up, east)
    centre = np.array([axis.to_value(u.m) for axis in (CENTRE.x, CENTRE.y, CENTRE.z)])
    point = centre + enu[0] * east + enu[1] * north + enu[2] * up
    return float(EarthLocation.from_geocentric(*point, unit=u.m).height.to_value(u.m))


def test_height_code_gives_up_about_the_array_centre(tmp_path: Path) -> None:
    instrument = _resolve(_write(tmp_path / "obs.metafits"), "height_code")
    positions = _positions(instrument)

    for _antenna, _tile, name, east, north, height, code in TILES:
        stored = float(np.float32(height))
        assert tuple(positions[name][:2]) == (east, north)
        if code == 1:
            assert positions[name][2] == stored - OFFSET_M
        else:
            assert _ellipsoidal_height(positions[name]) == pytest.approx(
                stored, abs=1e-8
            )
    # The tangent plane stands d^2 / 2R = 0.96 m above the ellipsoid at LBD7.
    drop = positions["LBD7"][2] - (float(np.float32(376.795)) - OFFSET_M)
    assert drop == pytest.approx(-(3200.0**2 + 1400.0**2) / (2 * 6.37e6), rel=5e-3)
    assert instrument.to_snapshot()["source"]["tile_height"] == "height_code"


def test_without_the_code_column_the_long_baseline_names_decide(
    tmp_path: Path,
) -> None:
    positions = _positions(
        _resolve(_write(tmp_path / "old.metafits", codes=False), "height_code")
    )

    for _antenna, _tile, name, _east, _north, height, _code in TILES:
        stored = float(np.float32(height))
        if name.startswith("LB"):
            assert _ellipsoidal_height(positions[name]) == pytest.approx(
                stored, abs=1e-8
            )
        else:
            assert positions[name][2] == stored - OFFSET_M


def test_local_up_takes_the_column_as_it_stands(tmp_path: Path) -> None:
    instrument = _resolve(_write(tmp_path / "obs.metafits"), "local_up")
    positions = _positions(instrument)

    for _antenna, _tile, name, east, north, height, _code in TILES:
        assert tuple(positions[name]) == (east, north, float(np.float32(height)))
    assert instrument.to_snapshot()["source"]["tile_height"] == "local_up"


def test_an_unknown_height_code_is_refused(tmp_path: Path) -> None:
    path = _write(tmp_path / "bad.metafits", code_values=2)

    with pytest.raises(InstrumentFormatError, match="Height_Code must be 0"):
        _resolve(path, "height_code")
    # The other reading does not use the column.
    assert len(_resolve(path, "local_up").antennas) == len(TILES)


def test_tile_height_is_required_for_metafits_and_refused_elsewhere() -> None:
    metafits = {
        "path": "obs.metafits",
        "format": "mwa_metafits",
        "telescope_name": "MWA",
        "antenna_numbering": "tile",
    }
    with pytest.raises(ValidationError) as missing:
        LayoutFileSourceConfig(**metafits)
    for text in ("tile_height is required", "height_code", "local_up"):
        assert text in str(missing.value)
    with pytest.raises(ValidationError):
        LayoutFileSourceConfig(**metafits, tile_height="absolute")

    layout = {"path": "a.txt", "format": "radiosim", "telescope_name": "Local"}
    with pytest.raises(ValidationError, match="tile_height applies only"):
        LayoutFileSourceConfig(**layout, tile_height="local_up")
    assert "tile_height" not in LayoutFileSourceConfig(**layout).model_dump()


def _pyuvdata_positions(path: Path) -> dict[str, np.ndarray]:
    """Name -> ENU about pyuvdata's MWA centre, from pyuvdata's reader."""
    from pyuvdata.uvdata.mwa_corr_fits import read_metafits

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        info = read_metafits(str(path), telescope_info_only=True)
    centre = info["telescope_location"]
    xyz = np.array([axis.to_value(u.m) for axis in (centre.x, centre.y, centre.z)])
    enu = pyuvdata.utils.ENU_from_ECEF(
        np.asarray(info["antenna_positions"]) + xyz, center_loc=centre
    )
    return {str(n): p for n, p in zip(info["antenna_names"], enu, strict=True)}


def _real_metafits() -> Path:
    path = (
        Path(pyuvdata.__file__).parent
        / "data/mwa_corr_fits_testfiles/1131733552.metafits"
    )
    if not path.is_file():
        pytest.skip("this pyuvdata installation ships no test data")
    return path


def test_a_real_metafits_matches_pyuvdata_up_to_the_common_height() -> None:
    path = _real_metafits()
    reference = _pyuvdata_positions(path)
    as_up = _positions(_resolve(path, "local_up"))
    defined = _positions(_resolve(path, "height_code"))

    assert len(reference) == 128
    assert set(as_up) == set(defined) == set(reference)
    for name, expected in reference.items():
        np.testing.assert_allclose(as_up[name], expected, rtol=0, atol=5e-9)
        np.testing.assert_allclose(
            defined[name], expected - [0.0, 0.0, OFFSET_M], rtol=0, atol=5e-9
        )
    # Observation 1131733552 has no long-baseline tile; its tiles stand within
    # 10 m below the array centre, not 370 m above it.
    ups = np.array([position[2] for position in defined.values()])
    assert -10.0 < ups.min() and ups.max() < 0.0


def test_the_shipped_example_is_a_metafits_pyuvdata_reads() -> None:
    path = (
        Path(__file__).parents[3] / "antenna_layout_examples/1101503312_metafits.fits"
    )
    reference = _pyuvdata_positions(path)
    positions = _positions(_resolve(path, "height_code"))

    assert set(positions) == set(reference) and len(reference) == 128
    for name, expected in reference.items():
        np.testing.assert_allclose(
            positions[name], expected - [0.0, 0.0, OFFSET_M], rtol=0, atol=5e-9
        )
