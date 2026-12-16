"""IONEX 1.x ingestion for ``Z``: the reader, the interpolation, the geometry.

The files are written here by a small writer that follows the record layout
of the IONEX 1.0 tables (Schaer, Gurtner & Feltens 1998): labels in columns
61-80, epochs ``6I6``, grid records ``2X,3F6.1``, data blocks
``LAT/LON1/LON2/DLON/H`` in ``2X,5F6.1`` followed by ``16I5`` values.

Oracles are independent of the reader: a map that is linear in latitude,
longitude and time, for which every interpolation scheme of the standard has a
closed form; hand-indexed grid values; and the pierce point from a ray-sphere
intersection in Cartesian coordinates, which shares no formula with the
spherical-trigonometry path under test.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from radiosim.backends import get_backend
from radiosim.core.jones.directions import DirectionBatch
from radiosim.core.jones.ionex import (
    IonexCoverageError,
    IonexFormatError,
    ResolvedIonexTecModel,
    interpolate_ionex,
    ionex_pierce_point,
    read_ionex,
)
from radiosim.core.jones.ionosphere import IonosphereJones
from radiosim.core.jones_errors import IdentityJonesTermError, InvalidJonesConfigError

_BACKEND = get_backend("numpy")
_LATS = np.arange(87.5, -87.5 - 1e-9, -2.5)
_LONS = np.arange(-180.0, 180.0 + 1e-9, 5.0)
_EPOCHS = [(2025, 1, 1, 0, 0, 0), (2025, 1, 1, 2, 0, 0), (2025, 1, 1, 4, 0, 0)]
_A = (30.0, 34.0, 28.0)  # TECU at latitude 0, longitude 0, per map
_B = 0.2  # TECU per degree of latitude
_C = 0.02  # TECU per degree of longitude
_MJD0 = 60676.0  # 2025-01-01 00:00 UTC


def _linear_map(index: int) -> np.ndarray:
    """The map in units of 0.1 TECU: integers by construction of A, B, C."""
    field = _A[index] + _B * _LATS[:, None] + _C * _LONS[None, :]
    units = np.rint(field * 10.0).astype(int)
    assert np.allclose(units, field * 10.0)
    return units


def _line(data: str, label: str) -> str:
    assert len(data) <= 60
    return data.ljust(60) + label


def write_ionex(
    path: Path,
    maps: list[np.ndarray],
    *,
    rms: list[np.ndarray] | None = None,
    epochs: list[tuple[int, ...]] = _EPOCHS,
    mapping: str | None = "COSZ",
    dimension: int = 2,
    heights: tuple[float, float, float] = (450.0, 450.0, 0.0),
    exponent: int | None = -1,
    height_maps: list[np.ndarray] | None = None,
) -> Path:
    """Write an IONEX 1.0 file in the layout of the standard's tables."""
    out = [
        _line(
            f"{1.0:8.1f}" + " " * 12 + "I" + " " * 19 + "GPS", "IONEX VERSION / TYPE"
        ),
        _line(
            "test writer".ljust(20) + "radiosim".ljust(20) + "11-dec-26",
            "PGM / RUN BY / DATE",
        ),
        _line("synthetic maps, linear in lat, lon and time", "DESCRIPTION"),
        _line("".join(f"{v:6d}" for v in epochs[0]), "EPOCH OF FIRST MAP"),
        _line("".join(f"{v:6d}" for v in epochs[-1]), "EPOCH OF LAST MAP"),
        _line(f"{7200:6d}", "INTERVAL"),
        _line(f"{len(maps):6d}", "# OF MAPS IN FILE"),
    ]
    if mapping is not None:
        out.append(_line(f"  {mapping:4s}", "MAPPING FUNCTION"))
    out += [
        _line(f"{0.0:8.1f}", "ELEVATION CUTOFF"),
        _line("", "OBSERVABLES USED"),
        _line(f"{6371.0:8.1f}", "BASE RADIUS"),
        _line(f"{dimension:6d}", "MAP DIMENSION"),
        _line("  " + "".join(f"{v:6.1f}" for v in heights), "HGT1 / HGT2 / DHGT"),
        _line(
            "  " + "".join(f"{v:6.1f}" for v in (87.5, -87.5, -2.5)),
            "LAT1 / LAT2 / DLAT",
        ),
        _line(
            "  " + "".join(f"{v:6.1f}" for v in (-180.0, 180.0, 5.0)),
            "LON1 / LON2 / DLON",
        ),
    ]
    if exponent is not None:
        out.append(_line(f"{exponent:6d}", "EXPONENT"))
    out += [
        _line("TEC values in 0.1 tec units; 9999, if no value available", "COMMENT"),
        _line("DIFFERENTIAL CODE BIASES", "START OF AUX DATA"),
        _line("   G01     -1.234     0.012", "PRN / BIAS / RMS"),
        _line("DIFFERENTIAL CODE BIASES", "END OF AUX DATA"),
        _line("", "END OF HEADER"),
    ]
    for kind, block in (
        ("TEC", maps),
        ("RMS", rms or []),
        ("HEIGHT", height_maps or []),
    ):
        for number, grid in enumerate(block, start=1):
            out.append(_line(f"{number:6d}", f"START OF {kind} MAP"))
            out.append(
                _line(
                    "".join(f"{v:6d}" for v in epochs[number - 1]),
                    "EPOCH OF CURRENT MAP",
                )
            )
            for row, lat in enumerate(_LATS):
                out.append(
                    _line(
                        "  "
                        + "".join(
                            f"{v:6.1f}" for v in (lat, -180.0, 180.0, 5.0, heights[0])
                        ),
                        "LAT/LON1/LON2/DLON/H",
                    )
                )
                values = [int(v) for v in grid[row]]
                for start in range(0, len(values), 16):
                    out.append("".join(f"{v:5d}" for v in values[start : start + 16]))
            out.append(_line(f"{number:6d}", f"END OF {kind} MAP"))
    out.append(_line("", "END OF FILE"))
    path.write_text("\n".join(out) + "\n", encoding="ascii")
    return path


@pytest.fixture
def linear_file(tmp_path) -> Path:
    rms = [np.full((_LATS.size, _LONS.size), 25 + k) for k in range(3)]
    return write_ionex(
        tmp_path / "linear.25i", [_linear_map(k) for k in range(3)], rms=rms
    )


# ---------------------------------------------------------------------------
# The reader
# ---------------------------------------------------------------------------


def test_the_reader_returns_the_written_grid(linear_file: Path) -> None:
    ionex = read_ionex(linear_file)
    assert ionex.sha256 == hashlib.sha256(linear_file.read_bytes()).hexdigest()
    assert ionex.version == "1.0"
    assert ionex.satellite_system == "GPS"
    assert ionex.mapping_function == "COSZ"
    assert (ionex.base_radius_m, ionex.shell_height_m) == (6_371_000.0, 450_000.0)
    np.testing.assert_array_equal(ionex.latitudes_deg, _LATS)
    np.testing.assert_array_equal(ionex.longitudes_deg, _LONS)
    np.testing.assert_allclose(
        ionex.epochs_mjd, [_MJD0, _MJD0 + 2 / 24, _MJD0 + 4 / 24], rtol=0, atol=1e-12
    )
    # Hand-indexed values: latitude row 35 is 0.0 deg, column 36 is 0.0 deg.
    assert _LATS[35] == 0.0 and _LONS[36] == 0.0
    assert ionex.tec_tecu[0, 35, 36] == pytest.approx(30.0)
    assert ionex.tec_tecu[1, 0, 0] == pytest.approx(34.0 + 0.2 * 87.5 - 0.02 * 180.0)
    assert ionex.tec_tecu[2, 70, 72] == pytest.approx(28.0 - 0.2 * 87.5 + 0.02 * 180.0)
    assert ionex.rms_tecu is not None
    assert ionex.rms_tecu[2, 10, 10] == pytest.approx(2.7)
    assert ionex.wraps_in_longitude


def test_an_exponent_in_the_data_section_rescales_the_following_maps(tmp_path) -> None:
    maps = [_linear_map(k) for k in range(3)]
    path = write_ionex(tmp_path / "x.25i", maps)
    text = path.read_text().splitlines()
    second = next(
        i
        for i, line in enumerate(text)
        if line.endswith("START OF TEC MAP") and line.startswith("     2")
    )
    text.insert(second, _line(f"{-2:6d}", "EXPONENT"))
    path.write_text("\n".join(text) + "\n")
    ionex = read_ionex(path)
    np.testing.assert_allclose(ionex.tec_tecu[0], maps[0] * 0.1)
    np.testing.assert_allclose(ionex.tec_tecu[1], maps[1] * 0.01)
    np.testing.assert_allclose(ionex.tec_tecu[2], maps[2] * 0.01)


def test_a_missing_value_is_kept_as_not_available(tmp_path) -> None:
    maps = [_linear_map(k) for k in range(3)]
    maps[0][35, 36] = 9999
    ionex = read_ionex(write_ionex(tmp_path / "m.25i", maps))
    assert math.isnan(ionex.tec_tecu[0, 35, 36])
    with pytest.raises(IonexCoverageError, match="9999"):
        interpolate_ionex(
            ionex,
            1.0,
            1.0,
            _MJD0,
            time_interpolation="nearest",
            spatial_interpolation="bilinear",
        )
    # A point whose four neighbours avoid the gap is unaffected.
    value = interpolate_ionex(
        ionex,
        11.0,
        21.0,
        _MJD0,
        time_interpolation="nearest",
        spatial_interpolation="bilinear",
    )
    assert float(value) == pytest.approx(30.0 + 0.2 * 11.0 + 0.02 * 21.0)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"dimension": 3}, "MAP DIMENSION 3"),
        ({"heights": (200.0, 800.0, 50.0)}, "single layer"),
        ({"epochs": [_EPOCHS[0], _EPOCHS[2], _EPOCHS[1]]}, "increasing"),
    ],
)
def test_a_file_this_reader_cannot_use_is_refused(tmp_path, kwargs, match) -> None:
    path = write_ionex(
        tmp_path / "bad.25i", [_linear_map(k) for k in range(3)], **kwargs
    )
    with pytest.raises(IonexFormatError, match=match):
        read_ionex(path)


@pytest.mark.parametrize(
    ("mapping", "recorded"),
    [("COSZ", "COSZ"), ("QFAC", "QFAC"), ("NONE", "NONE"), (None, "absent")],
)
def test_every_mapping_function_record_is_read_and_recorded(
    tmp_path, mapping, recorded
) -> None:
    """The record describes how the maps were estimated, not what they hold.

    CODE's production maps say ``NONE``; the values are vertical TEC either way.
    """
    path = write_ionex(
        tmp_path / "map.25i", [_linear_map(k) for k in range(3)], mapping=mapping
    )
    ionex = read_ionex(path)
    assert ionex.mapping_function == recorded
    np.testing.assert_allclose(ionex.tec_tecu[0], _linear_map(0) * 0.1)


def test_a_truncated_or_foreign_file_is_refused(tmp_path, linear_file: Path) -> None:
    lines = linear_file.read_text().splitlines()
    cut = tmp_path / "cut.25i"
    cut.write_text("\n".join(lines[:60]) + "\n")
    with pytest.raises(IonexFormatError):
        read_ionex(cut)
    foreign = tmp_path / "rinex.25o"
    foreign.write_text(
        _line("     3.04           OBSERVATION DATA", "RINEX VERSION / TYPE") + "\n"
    )
    with pytest.raises(IonexFormatError, match="IONEX VERSION / TYPE"):
        read_ionex(foreign)


# ---------------------------------------------------------------------------
# Interpolation: closed forms on a linear field
# ---------------------------------------------------------------------------


def _closed_form(lat: float, lon: float, hours: float, scheme: str) -> float:
    """The standard's time schemes applied to ``A_i + B lat + C lon`` by hand."""
    epochs = (0.0, 2.0, 4.0)
    i = min(int(hours // 2.0), 1)
    t_i, t_j = epochs[i], epochs[i + 1]
    w = (hours - t_i) / (t_j - t_i)

    def value(k: int, rotate: bool) -> float:
        shift = 15.0 * (hours - epochs[k]) if rotate else 0.0
        return _A[k] + _B * lat + _C * (lon + shift)

    rotate = scheme.startswith("rotated")
    if scheme.endswith("linear"):
        return (1.0 - w) * value(i, rotate) + w * value(i + 1, rotate)
    nearest = i if (hours - t_i) <= (t_j - hours) else i + 1
    return value(nearest, rotate)


@pytest.mark.parametrize(
    "scheme", ["nearest", "rotated_nearest", "linear", "rotated_linear"]
)
def test_every_time_scheme_matches_its_closed_form(
    linear_file: Path, scheme: str
) -> None:
    ionex = read_ionex(linear_file)
    rng = np.random.default_rng(5)
    lats = rng.uniform(-80.0, 80.0, 40)
    lons = rng.uniform(-120.0, 120.0, 40)
    for hours in (0.0, 0.7, 1.0, 2.0, 3.3, 4.0):
        got = interpolate_ionex(
            ionex,
            lats,
            lons,
            _MJD0 + hours / 24.0,
            time_interpolation=scheme,  # type: ignore[arg-type]
            spatial_interpolation="bilinear",
        )
        expected = [
            _closed_form(a, b, hours, scheme) for a, b in zip(lats, lons, strict=True)
        ]
        np.testing.assert_allclose(got, expected, rtol=0.0, atol=1e-9)


def test_the_rotated_maps_turn_with_the_earth(linear_file: Path) -> None:
    """At 1 h after a map, the rotated map is read 15 degrees further East."""
    ionex = read_ionex(linear_file)
    plain = interpolate_ionex(
        ionex,
        10.0,
        40.0,
        _MJD0 + 1 / 24,
        time_interpolation="nearest",
        spatial_interpolation="bilinear",
    )
    rotated = interpolate_ionex(
        ionex,
        10.0,
        40.0,
        _MJD0 + 1 / 24,
        time_interpolation="rotated_nearest",
        spatial_interpolation="bilinear",
    )
    assert float(rotated - plain) == pytest.approx(_C * 15.0, abs=1e-9)


def test_nearest_in_space_takes_the_hand_indexed_grid_point(linear_file: Path) -> None:
    ionex = read_ionex(linear_file)
    # 11.1 deg is nearest 12.5 (row 30), 21.2 deg is nearest 20 (column 40).
    assert _LATS[30] == 12.5 and _LONS[40] == 20.0
    got = interpolate_ionex(
        ionex,
        11.9,
        21.2,
        _MJD0,
        time_interpolation="nearest",
        spatial_interpolation="nearest",
    )
    assert float(got) == pytest.approx(ionex.tec_tecu[0, 30, 40])


def test_longitude_wraps_across_the_date_line(tmp_path) -> None:
    """A field periodic in longitude interpolates across 180 without a seam."""
    field = 300 + np.rint(50 * np.cos(np.radians(_LONS)))[None, :] + 0 * _LATS[:, None]
    ionex = read_ionex(write_ionex(tmp_path / "wrap.25i", [field.astype(int)] * 3))
    west = interpolate_ionex(
        ionex,
        0.0,
        177.5,
        _MJD0,
        time_interpolation="linear",
        spatial_interpolation="bilinear",
    )
    east = interpolate_ionex(
        ionex,
        0.0,
        -182.5,
        _MJD0,
        time_interpolation="linear",
        spatial_interpolation="bilinear",
    )
    expected = 0.5 * (field[0, 71] + field[0, 72 % 72]) * 0.1
    assert float(west) == pytest.approx(expected)
    assert float(east) == pytest.approx(expected)


def test_a_time_or_a_latitude_outside_the_maps_is_refused(linear_file: Path) -> None:
    ionex = read_ionex(linear_file)
    with pytest.raises(IonexCoverageError, match="outside the maps"):
        interpolate_ionex(
            ionex,
            0.0,
            0.0,
            _MJD0 + 4.5 / 24,
            time_interpolation="linear",
            spatial_interpolation="bilinear",
        )
    with pytest.raises(IonexCoverageError, match="latitudes"):
        interpolate_ionex(
            ionex,
            88.0,
            0.0,
            _MJD0,
            time_interpolation="linear",
            spatial_interpolation="bilinear",
        )


def test_the_rms_maps_interpolate_like_the_tec_maps(linear_file: Path) -> None:
    ionex = read_ionex(linear_file)
    got = interpolate_ionex(
        ionex,
        5.0,
        5.0,
        _MJD0 + 1 / 24,
        time_interpolation="linear",
        spatial_interpolation="bilinear",
        quantity="rms",
    )
    assert float(got) == pytest.approx(2.55)


# ---------------------------------------------------------------------------
# Geometry: pierce point and slant factor against a ray-sphere intersection
# ---------------------------------------------------------------------------


def _ray_sphere(
    lat_rad: float, lon_rad: float, alt: float, az: float, radius: float, height: float
):
    up = np.array(
        [
            math.cos(lat_rad) * math.cos(lon_rad),
            math.cos(lat_rad) * math.sin(lon_rad),
            math.sin(lat_rad),
        ]
    )
    east = np.array([-math.sin(lon_rad), math.cos(lon_rad), 0.0])
    north = np.cross(up, east)
    ray = (
        math.cos(alt) * (math.sin(az) * east + math.cos(az) * north)
        + math.sin(alt) * up
    )
    origin = radius * up
    b = 2.0 * origin @ ray
    c = origin @ origin - (radius + height) ** 2
    point = origin + 0.5 * (-b + math.sqrt(b * b - 4 * c)) * ray
    unit = point / np.linalg.norm(point)
    return (
        math.degrees(math.asin(unit[2])),
        math.degrees(math.atan2(unit[1], unit[0])),
        1.0 / float(unit @ ray),
    )


def test_the_pierce_point_and_slant_factor_match_a_ray_sphere_intersection() -> None:
    rng = np.random.default_rng(11)
    for _ in range(60):
        lat = math.radians(rng.uniform(-70.0, 70.0))
        lon = math.radians(rng.uniform(-170.0, 170.0))
        alt = math.radians(rng.uniform(5.0, 90.0))
        az = math.radians(rng.uniform(0.0, 360.0))
        got_lat, got_lon, got_slant = ionex_pierce_point(
            latitude_rad=lat,
            longitude_rad=lon,
            alt_rad=alt,
            az_rad=az,
            base_radius_m=6_371_000.0,
            shell_height_m=450_000.0,
        )
        ref_lat, ref_lon, ref_slant = _ray_sphere(
            lat, lon, alt, az, 6_371_000.0, 450_000.0
        )
        assert float(got_lat) == pytest.approx(ref_lat, abs=1e-9)
        assert (float(got_lon) - ref_lon + 180.0) % 360.0 - 180.0 == pytest.approx(
            0.0, abs=1e-9
        )
        assert float(got_slant) == pytest.approx(ref_slant, rel=1e-12)


def test_the_slant_column_is_the_interpolated_vertical_times_the_slant_factor(
    linear_file: Path,
) -> None:
    """Closed form end to end: ``(A + B lat_p + C lon_p) / cos z'`` for one antenna."""
    ionex = read_ionex(linear_file)
    lat_a, lon_a = math.radians(-30.0), math.radians(21.0)
    model = ResolvedIonexTecModel(
        ionex=ionex,
        time_interpolation="linear",
        spatial_interpolation="bilinear",
        antenna_latitudes_rad=np.array([lat_a]),
        antenna_longitudes_rad=np.array([lon_a]),
        reference_latitude_rad=lat_a,
        reference_longitude_rad=lon_a,
    )
    alts = np.radians([85.0, 50.0, 20.0])
    azs = np.radians([0.0, 120.0, 250.0])
    got = model.slant_tec_tecu(0, alts, azs, _MJD0 + 0.5 / 24, own_elevation=True)
    for k in range(3):
        p_lat, p_lon, slant = _ray_sphere(
            lat_a, lon_a, alts[k], azs[k], 6_371_000.0, 450_000.0
        )
        vertical = 0.75 * (_A[0] + _B * p_lat + _C * p_lon) + 0.25 * (
            _A[1] + _B * p_lat + _C * p_lon
        )
        assert float(got[k]) == pytest.approx(vertical * slant, rel=1e-11)


@pytest.mark.parametrize("mslm", [False, True])
def test_a_second_antenna_looks_along_a_parallel_ray(
    linear_file: Path, mslm: bool
) -> None:
    """A station 2 deg away, looking along the reference's own direction vector.

    The column is taken where that ray crosses the layer.  Only the slant factor
    depends on whose elevation it uses.
    """
    radius, height = 6_371_000.0, 450_000.0
    reference = (math.radians(-30.0), math.radians(21.0))
    station = (math.radians(-28.6), math.radians(22.5))

    def axes(lat: float, lon: float) -> np.ndarray:
        up = np.array(
            [
                math.cos(lat) * math.cos(lon),
                math.cos(lat) * math.sin(lon),
                math.sin(lat),
            ]
        )
        east = np.array([-math.sin(lon), math.cos(lon), 0.0])
        return np.array([east, np.cross(up, east), up])

    model = ResolvedIonexTecModel(
        ionex=read_ionex(linear_file),
        time_interpolation="linear",
        spatial_interpolation="bilinear",
        antenna_latitudes_rad=np.array([reference[0], station[0]]),
        antenna_longitudes_rad=np.array([reference[1], station[1]]),
        reference_latitude_rad=reference[0],
        reference_longitude_rad=reference[1],
        mslm_height_m=506_700.0 if mslm else None,
        mslm_alpha=0.9782 if mslm else None,
    )

    def factor(zenith: float) -> float:
        top, alpha = (506_700.0, 0.9782) if mslm else (height, 1.0)
        return 1.0 / math.sqrt(
            1.0 - (radius * math.sin(alpha * zenith) / (radius + top)) ** 2
        )

    alts, azs = np.radians([80.0, 50.0, 20.0]), np.radians([10.0, 120.0, 250.0])
    columns = {
        own: model.slant_tec_tecu(1, alts, azs, _MJD0, own_elevation=own)
        for own in (True, False)
    }
    for k in range(3):
        enu = np.array(
            [
                math.cos(alts[k]) * math.sin(azs[k]),
                math.cos(alts[k]) * math.cos(azs[k]),
                math.sin(alts[k]),
            ]
        )
        ray = enu @ axes(*reference)
        local = axes(*station) @ ray
        own_alt = math.atan2(local[2], math.hypot(local[0], local[1]))
        p_lat, p_lon, _ = _ray_sphere(
            *station, own_alt, math.atan2(local[0], local[1]), radius, height
        )
        vertical = _A[0] + _B * p_lat + _C * p_lon
        assert abs(own_alt - alts[k]) > 5e-3
        for own, zenith in ((True, own_alt), (False, alts[k])):
            assert float(columns[own][k]) == pytest.approx(
                vertical * factor(0.5 * math.pi - zenith), rel=1e-11
            )


@pytest.mark.parametrize("mapping", ["thin_shell", "modified_single_layer"])
def test_the_shared_geometry_bound_is_the_largest_slant_error(
    tmp_path: Path, mapping: str
) -> None:
    """Over azimuth, for a station 110 km to the North, with either slant factor.

    The vertical column is uniform, so the slant factors alone differ.
    """
    from radiosim.core.jones.antenna_geometry import (
        AntennaLocalFrames,
        SharedArrayGeometry,
    )
    from radiosim.core.jones.directions import DirectionBatch
    from radiosim.core.jones.ionosphere import IonosphereJones

    path = write_ionex(
        tmp_path / "uniform.25i", maps=[np.full_like(_linear_map(0), 10.0)] * 3
    )
    latitudes = np.radians([0.0, 1.0])
    single = mapping == "modified_single_layer"
    model = ResolvedIonexTecModel(
        ionex=read_ionex(path),
        time_interpolation="linear",
        spatial_interpolation="bilinear",
        antenna_latitudes_rad=latitudes,
        antenna_longitudes_rad=np.zeros(2),
        reference_latitude_rad=0.0,
        reference_longitude_rad=0.0,
        mslm_height_m=506_700.0 if single else None,
        mslm_alpha=0.9782 if single else None,
    )
    positions = np.array([[0.0, 0.0, 0.0], [0.0, 1.11e5, 0.0]])
    site = {
        "latitude_deg": 0.0,
        "longitude_deg": 0.0,
        "height_m": 0.0,
        "positions_enu_m": positions,
    }
    common = {
        "tec_model": model,
        "antenna_positions_enu_m": positions,
        "shell_height_m": model.shell_height_m,
        "rotation_measures_rad_m2": np.zeros(2),
        "minimum_elevation_deg": 0.0,
    }
    own = IonosphereJones(**common, local_frames=AntennaLocalFrames.from_site(**site))
    shared = IonosphereJones(
        **common,
        shared_geometry=SharedArrayGeometry.from_site(
            document_path="jones.Z",
            antenna_names=["A", "B"],
            tolerances={"slant_tec_tecu": 1.0},
            **site,
        ),
    )
    azimuth = np.radians(np.arange(0.0, 360.0, 0.5))
    time = _MJD0 + 0.01
    for elevation_deg in (85.0, 45.0, 15.0):
        altitude = np.full(azimuth.shape, math.radians(elevation_deg))
        batch = DirectionBatch.from_horizontal(
            alt_rad=altitude,
            az_rad=azimuth,
            dir_l=np.cos(altitude) * np.sin(azimuth),
            dir_m=np.cos(altitude) * np.cos(azimuth),
            dir_n=np.sin(altitude),
            latitude_rad=0.0,
            local_sidereal_time_rad=0.0,
        )
        assert shared.shared_slant_error_bound_tecu(0, batch, time_mjd=time) == 0.0
        exact = np.abs(
            own.slant_tec_tecu(1, batch, time_mjd=time)
            - shared.slant_tec_tecu(1, batch, time_mjd=time)
        )
        bound = shared.shared_slant_error_bound_tecu(1, batch, time_mjd=time)
        assert 0.9999 * bound < float(exact.max()) <= bound * (1.0 + 1e-9)
        if single:
            # A rotation measure on the thin shell reads that factor too.
            derived = IonosphereJones(
                **common,
                shared_geometry=shared._shared_geometry,
                geomagnetic_faraday=SimpleNamespace(
                    n_antenna_rows=2, slant_tec="thin_shell"
                ),
            )
            both = derived.shared_slant_error_bound_tecu(1, batch, time_mjd=time)
            zenith = math.radians(90.0 - elevation_deg)
            tilt = model.antenna_tilt_rad(1)
            column = float(np.max(model.ionex.tec_tecu))
            ratio = model.ionex.base_radius_m / (
                model.ionex.base_radius_m + model.shell_height_m
            )

            def thin(
                angle: float, ratio: float = ratio, column: float = column
            ) -> float:
                return column / math.sqrt(1.0 - (ratio * math.sin(angle)) ** 2)

            expected = thin(zenith + tilt) - thin(zenith)
            assert both == pytest.approx(max(bound, expected), rel=1e-9)
            assert expected > bound


# ---------------------------------------------------------------------------
# Through the configuration, the resolver and the solver
# ---------------------------------------------------------------------------


def _ionex_block(
    path: Path, slant_mapping: dict[str, Any] | None = None, **extra: Any
) -> dict[str, Any]:
    return {
        "Z": {
            "tec": {
                "kind": "ionex",
                "file": str(path),
                "time_interpolation": "rotated_linear",
                "spatial_interpolation": "bilinear",
                "slant_mapping": slant_mapping or {"kind": "thin_shell"},
            },
            "antenna_geometry": "array_reference",
            "array_reference_tolerance": {"slant_tec_tecu": 1e-2},
            "minimum_elevation_deg": 0.0,
            **extra,
        }
    }


def test_the_fingerprint_holds_the_file_digest_not_its_path(
    tmp_path, linear_file: Path
) -> None:
    from tests.unit.test_core.test_jones_resolution import resolve_for

    copy = tmp_path / "elsewhere" / "copy.25i"
    copy.parent.mkdir()
    copy.write_bytes(linear_file.read_bytes())
    first = resolve_for(
        _dir(tmp_path, "a"),
        _ionex_block(linear_file),
    )
    second = resolve_for(
        _dir(tmp_path, "b"),
        _ionex_block(copy),
    )
    assert first.provenance.jones_sha256 == second.provenance.jones_sha256
    tec = first.provenance.term_snapshots["Z"]["tec"]
    assert "file" not in tec
    assert tec["file_sha256"] == hashlib.sha256(linear_file.read_bytes()).hexdigest()
    changed = tmp_path / "changed.25i"
    changed.write_bytes(linear_file.read_bytes().replace(b"synthetic", b"Synthetic"))
    third = resolve_for(
        _dir(tmp_path, "c"),
        _ionex_block(changed),
    )
    assert third.provenance.jones_sha256 != first.provenance.jones_sha256


def test_a_relative_path_resolves_against_the_document(
    tmp_path, linear_file: Path
) -> None:
    from radiosim.api.simulator import Simulator
    from tests.fixtures.configs import valid_config_mapping

    data = valid_config_mapping(tmp_path)
    data["jones"] = _ionex_block(Path(linear_file.name))
    simulator = Simulator.from_mapping(data, base_dir=tmp_path)
    assert Path(simulator._resolved.jones.Z.tec.file) == linear_file.resolve()


def test_a_written_shell_height_is_refused_with_ionex(linear_file: Path) -> None:
    from pydantic import ValidationError

    from radiosim.io.jones_config import IonosphereTermConfig

    block = _ionex_block(linear_file, shell_height_km=350.0)["Z"]
    with pytest.raises(ValidationError, match="shell_height_km must not be set"):
        IonosphereTermConfig.model_validate(block)


@pytest.mark.parametrize(
    "missing", ["time_interpolation", "spatial_interpolation", "file", "slant_mapping"]
)
def test_every_ionex_choice_is_required(linear_file: Path, missing: str) -> None:
    from pydantic import ValidationError

    from radiosim.io.jones_config import IonosphereTermConfig

    block = _ionex_block(linear_file)["Z"]
    block["tec"].pop(missing)
    with pytest.raises(ValidationError, match=missing) as caught:
        IonosphereTermConfig.model_validate(block)
    if missing == "slant_mapping":
        assert "thin_shell" in str(caught.value)
        assert "modified_single_layer" in str(caught.value)


def test_a_run_outside_the_maps_is_refused_at_resolution(tmp_path) -> None:
    from tests.unit.test_core.test_jones_resolution import resolve_for

    late = [(2025, 1, 1, 1, 0, 0), (2025, 1, 1, 3, 0, 0), (2025, 1, 1, 5, 0, 0)]
    path = write_ionex(
        tmp_path / "late.25i", [_linear_map(k) for k in range(3)], epochs=late
    )
    with pytest.raises(InvalidJonesConfigError, match="reach outside the IONEX maps"):
        resolve_for(tmp_path, _ionex_block(path))


def test_all_zero_maps_without_faraday_are_the_identity(tmp_path) -> None:
    from tests.unit.test_core.test_jones_resolution import resolve_for

    zero = np.zeros((_LATS.size, _LONS.size), dtype=int)
    path = write_ionex(tmp_path / "zero.25i", [zero] * 3)
    with pytest.raises(IdentityJonesTermError):
        resolve_for(tmp_path, _ionex_block(path))
    block = _ionex_block(path, faraday={"rotation_measure_rad_m2": 0.5})
    assert resolve_for(tmp_path, block).term("Z") is not None


def test_a_negative_map_value_is_refused(tmp_path) -> None:
    from tests.unit.test_core.test_jones_resolution import resolve_for

    maps = [_linear_map(k) for k in range(3)]
    maps[1][3, 3] = -5
    path = write_ionex(tmp_path / "neg.25i", maps)
    with pytest.raises(InvalidJonesConfigError, match="negative column"):
        resolve_for(tmp_path, _ionex_block(path))


def _dir(tmp_path, name):
    path = tmp_path / name
    path.mkdir()
    return path


def _cube(tmp_path, jones, time_grid=None):
    from radiosim.core.visibility import calculate_visibility
    from tests.characterization.test_tier6_current_behavior import (
        WORKLOAD_LOCATION,
        WORKLOAD_TIME_GRID,
        _workload_point_sources,
    )
    from tests.unit.test_core.test_jones_resolution import solver_components_with_jones

    instrument, beam_system, receptors, jones_terms, frequencies = (
        solver_components_with_jones(tmp_path, jones)
    )
    return np.asarray(
        calculate_visibility(
            instrument=instrument,
            beam_system=beam_system,
            source_arrays=_workload_point_sources(polarized=True, gaussian=False),
            location=WORKLOAD_LOCATION,
            time_grid=WORKLOAD_TIME_GRID if time_grid is None else time_grid,
            frequencies=frequencies,
            backend=_BACKEND,
            receptors=receptors,
            jones_terms=jones_terms,
        )
    )


def test_a_uniform_map_is_the_constant_model_on_the_same_shell(tmp_path) -> None:
    """Uniform 25 TECU at 450 km over a 6371 km sphere is ``constant`` at 450 km."""
    uniform = np.full((_LATS.size, _LONS.size), 250, dtype=int)
    path = write_ionex(tmp_path / "uniform.25i", [uniform] * 3)
    from_file = _cube(_dir(tmp_path, "f"), _ionex_block(path))
    constant = _cube(
        _dir(tmp_path, "k"),
        {
            "Z": {
                "tec": {"kind": "constant", "vertical_tec_tecu": 25.0},
                "shell_height_km": 450.0,
                "antenna_geometry": "array_reference",
                "array_reference_tolerance": {"slant_tec_tecu": 1e-2},
                "minimum_elevation_deg": 0.0,
            }
        },
    )
    scale = float(np.max(np.abs(constant)))
    np.testing.assert_allclose(from_file, constant, rtol=0.0, atol=1e-12 * scale)


def test_ionex_maps_change_the_visibilities_and_a_time_subset_keeps_them(
    tmp_path, linear_file: Path
) -> None:
    from radiosim.core.time_grid import build_observation_time_grid

    full_grid = build_observation_time_grid(
        start_time="2025-01-01T00:00:00",
        duration_seconds=1800.0,
        cadence_seconds=600.0,
        exposure_rule="full_cadence",
    )
    late_grid = build_observation_time_grid(
        start_time="2025-01-01T00:10:00",
        duration_seconds=1200.0,
        cadence_seconds=600.0,
        exposure_rule="full_cadence",
    )
    clean = _cube(_dir(tmp_path, "c"), None, full_grid)
    corrupted = _cube(_dir(tmp_path, "z"), _ionex_block(linear_file), full_grid)
    late = _cube(_dir(tmp_path, "l"), _ionex_block(linear_file), late_grid)
    scale = float(np.max(np.abs(clean)))
    # A linear map acts like a gradient: on the fixture's short baselines the
    # differential column is small, 2.5e-4 of the peak, still far above round-off.
    assert float(np.max(np.abs(corrupted - clean))) / scale > 1e-5
    np.testing.assert_allclose(late, corrupted[1:], rtol=0.0, atol=1e-12 * scale)


def test_the_term_record_names_the_file_by_digest(tmp_path, linear_file: Path) -> None:
    from tests.unit.test_core.test_jones_resolution import resolve_for

    term = resolve_for(tmp_path, _ionex_block(linear_file)).term("Z")
    assert isinstance(term, IonosphereJones)
    record = term.get_config()["tec_screen"]
    assert record["file_sha256"] == hashlib.sha256(linear_file.read_bytes()).hexdigest()
    assert record["rms_maps"] is True
    assert record["shell_height_m"] == term.shell_height_m == 450_000.0
    assert "file" not in record


def test_the_term_needs_a_time_for_ionex(tmp_path, linear_file: Path) -> None:
    from tests.unit.test_core.test_jones_resolution import resolve_for

    term = resolve_for(tmp_path, _ionex_block(linear_file)).term("Z")
    alt = np.radians([60.0])
    az = np.radians([10.0])
    directions = DirectionBatch.from_horizontal(
        alt_rad=alt,
        az_rad=az,
        dir_l=np.cos(alt) * np.sin(az),
        dir_m=np.cos(alt) * np.cos(az),
        dir_n=np.sin(alt),
        latitude_rad=math.radians(-30.72152),
        local_sidereal_time_rad=0.0,
    )
    with pytest.raises(ValueError, match="needs time_mjd"):
        term.slant_tec_tecu(0, directions)


@pytest.mark.parametrize("backend_name", ["dask", "jax"])
def test_ionex_backend_parity(tmp_path, linear_file: Path, backend_name: str) -> None:
    """Dask equal to NumPy, JAX within ``rtol = 1e-12``, on the point path."""
    from radiosim.core.visibility import calculate_visibility
    from tests.characterization.test_tier6_current_behavior import (
        WORKLOAD_LOCATION,
        WORKLOAD_TIME_GRID,
        _workload_point_sources,
    )
    from tests.unit.test_core.test_jones_resolution import solver_components_with_jones
    from tests.unit.test_jones.test_backend_parity import assert_backend_parity

    block = _ionex_block(linear_file, faraday={"rotation_measure_rad_m2": 1.5})
    instrument, beam_system, receptors, jones_terms, frequencies = (
        solver_components_with_jones(_dir(tmp_path, "p"), block)
    )
    sources = _workload_point_sources(polarized=True, gaussian=False)

    def build(backend):
        return calculate_visibility(
            instrument=instrument,
            beam_system=beam_system,
            source_arrays=sources,
            location=WORKLOAD_LOCATION,
            time_grid=WORKLOAD_TIME_GRID,
            frequencies=frequencies,
            backend=backend,
            receptors=receptors,
            jones_terms=jones_terms,
        )

    assert_backend_parity(build, backend_name=backend_name)


def test_the_geocentric_antenna_coordinates_match_astropy() -> None:
    """The WGS84 closed form against astropy's ``EarthLocation`` ECEF."""
    from astropy import units as u
    from astropy.coordinates import EarthLocation

    from radiosim.core.jones.ionex import geocentric_antenna_coordinates

    lat, lon, height = -30.72152, 21.4283, 1051.69
    enu = np.array(
        [[0.0, 0.0, 0.0], [3000.0, -1200.0, 15.0], [-25000.0, 40000.0, -3.0]]
    )
    got_lat, got_lon = geocentric_antenna_coordinates(
        latitude_deg=lat, longitude_deg=lon, height_m=height, positions_enu_m=enu
    )
    site = EarthLocation.from_geodetic(lon * u.deg, lat * u.deg, height * u.m)
    x, y, z = (site.x.to_value(u.m), site.y.to_value(u.m), site.z.to_value(u.m))
    phi, lam = math.radians(lat), math.radians(lon)
    east = np.array([-math.sin(lam), math.cos(lam), 0.0])
    north = np.array(
        [-math.sin(phi) * math.cos(lam), -math.sin(phi) * math.sin(lam), math.cos(phi)]
    )
    up = np.array(
        [math.cos(phi) * math.cos(lam), math.cos(phi) * math.sin(lam), math.sin(phi)]
    )
    ecef = np.array([x, y, z]) + enu @ np.vstack([east, north, up])
    np.testing.assert_allclose(
        got_lat, np.arctan2(ecef[:, 2], np.hypot(ecef[:, 0], ecef[:, 1])), atol=1e-14
    )
    np.testing.assert_allclose(got_lon, np.arctan2(ecef[:, 1], ecef[:, 0]), atol=1e-14)
    # Geocentric latitude is closer to the equator than geodetic at -30.7 deg.
    assert 0.0 < math.degrees(got_lat[0]) - lat < 0.2


# ---------------------------------------------------------------------------
# Height maps and the modified single-layer mapping
# ---------------------------------------------------------------------------


def test_zero_height_maps_are_read_and_recorded(tmp_path) -> None:
    """The standard's own 2-D example carries height maps of zeros: one shell."""
    zero = [np.zeros((_LATS.size, _LONS.size), dtype=int)] * 3
    path = write_ionex(
        tmp_path / "h.25i", [_linear_map(k) for k in range(3)], height_maps=zero
    )
    ionex = read_ionex(path)
    assert ionex.height_maps
    assert ionex.shell_height_m == 450_000.0
    np.testing.assert_allclose(ionex.tec_tecu[2], _linear_map(2) * 0.1)
    assert not read_ionex(
        write_ionex(tmp_path / "n.25i", [_linear_map(0)] * 3)
    ).height_maps


@pytest.mark.parametrize("value", [3, 9999])
def test_a_varying_or_unknown_layer_height_is_refused(tmp_path, value: int) -> None:
    heights = [np.zeros((_LATS.size, _LONS.size), dtype=int) for _ in range(3)]
    heights[1][10, 20] = value
    path = write_ionex(
        tmp_path / "v.25i", [_linear_map(k) for k in range(3)], height_maps=heights
    )
    with pytest.raises(IonexFormatError, match="height map 2"):
        read_ionex(path)


def _mslm_by_hand(alt: float, radius: float, height: float, alpha: float) -> float:
    zenith = math.pi / 2 - alt
    return 1.0 / math.cos(
        math.asin(radius / (radius + height) * math.sin(alpha * zenith))
    )


def test_the_mslm_factor_is_the_published_formula() -> None:
    from radiosim.core.jones.ionex import modified_single_layer_factor

    alts = np.radians([90.0, 60.0, 30.0, 10.0, 0.0])
    got = modified_single_layer_factor(
        alts, base_radius_m=6_371_000.0, height_m=506_700.0, alpha=0.9782
    )
    expected = [_mslm_by_hand(a, 6_371_000.0, 506_700.0, 0.9782) for a in alts]
    np.testing.assert_allclose(got, expected, rtol=1e-14)
    assert got[0] == 1.0
    # With alpha = 1 and the layer height it is the thin shell of the ray-sphere oracle.
    thin = modified_single_layer_factor(
        alts[1:4], base_radius_m=6_371_000.0, height_m=450_000.0, alpha=1.0
    )
    for k, alt in enumerate(alts[1:4]):
        assert thin[k] == pytest.approx(
            _ray_sphere(0.3, 0.2, alt, 0.7, 6_371_000.0, 450_000.0)[2], rel=1e-12
        )


def test_the_mslm_changes_only_the_slant_factor(tmp_path, linear_file: Path) -> None:
    from tests.unit.test_core.test_jones_resolution import resolve_for

    mslm = {"kind": "modified_single_layer", "height_km": 506.7, "alpha": 0.9782}
    thin_term = resolve_for(_dir(tmp_path, "t"), _ionex_block(linear_file)).term("Z")
    mslm_resolved = resolve_for(_dir(tmp_path, "m"), _ionex_block(linear_file, mslm))
    mslm_term = mslm_resolved.term("Z")
    assert isinstance(thin_term, IonosphereJones) and isinstance(
        mslm_term, IonosphereJones
    )
    assert mslm_resolved.provenance.term_snapshots["Z"]["tec"]["slant_mapping"] == mslm
    assert mslm_term.get_config()["tec_screen"]["slant_mapping"] == {
        "kind": "modified_single_layer",
        "height_m": 506_700.0,
        "alpha": 0.9782,
    }
    alt = np.radians([80.0, 40.0, 15.0])
    az = np.radians([30.0, 150.0, 260.0])
    directions = DirectionBatch.from_horizontal(
        alt_rad=alt,
        az_rad=az,
        dir_l=np.cos(alt) * np.sin(az),
        dir_m=np.cos(alt) * np.cos(az),
        dir_n=np.sin(alt),
        latitude_rad=math.radians(-30.72152),
        local_sidereal_time_rad=0.0,
    )
    t = _MJD0 + 0.25 / 24
    thin = thin_term.slant_tec_tecu(0, directions, time_mjd=t)
    mapped = mslm_term.slant_tec_tecu(0, directions, time_mjd=t)
    for k, a in enumerate(alt):
        ratio = _mslm_by_hand(a, 6_371_000.0, 506_700.0, 0.9782) / _mslm_by_hand(
            a, 6_371_000.0, 450_000.0, 1.0
        )
        assert float(mapped[k] / thin[k]) == pytest.approx(ratio, rel=1e-12)
    assert abs(float(mapped[2] / thin[2]) - 1.0) > 1e-3


@pytest.mark.parametrize(
    ("mapping", "match"),
    [
        ({"kind": "modified_single_layer", "height_km": 506.7}, "alpha"),
        ({"kind": "modified_single_layer", "alpha": 0.9782}, "height_km"),
        (
            {"kind": "modified_single_layer", "height_km": 506.7, "alpha": 1.2},
            "less than or equal to 1",
        ),
        ({"kind": "cosz"}, "thin_shell"),
    ],
)
def test_an_incomplete_slant_mapping_is_refused(
    linear_file: Path, mapping, match
) -> None:
    from pydantic import ValidationError

    from radiosim.io.jones_config import IonosphereTermConfig

    with pytest.raises(ValidationError, match=match):
        IonosphereTermConfig.model_validate(_ionex_block(linear_file, mapping)["Z"])
