"""Per-antenna geometry of ``P``, ``T`` and ``Z``, and the pole of date.

Every expected value is built from Earth-fixed vectors: a station's vertical is
the WGS84 normal at its own latitude and longitude as Astropy's
``EarthLocation`` gives them, a direction is one vector for the whole array, and
the pole is the third column of Astropy's CIRS-to-ITRS matrix.  None of them
goes through the module under test.
"""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import TETE, AltAz, EarthLocation, SkyCoord
from astropy.coordinates.builtin_frames.intermediate_rotation_transforms import (
    cirs_to_itrs_mat,
)
from astropy.time import Time

from radiosim import Simulator
from radiosim.core.iers import pinned_earth_orientation
from radiosim.core.jones.antenna_geometry import (
    AntennaLocalFrames,
    SharedArrayGeometry,
    apparent_celestial_pole,
)
from radiosim.core.jones.directions import DirectionBatch, DirectionBatchError
from radiosim.core.jones.ionex import ionex_pierce_point
from radiosim.core.jones.ionosphere import (
    EARTH_RADIUS_M,
    IonosphereJones,
    ResolvedTecModel,
    antenna_slant_factor,
    slant_factor,
)
from radiosim.core.jones.parallactic import ParallacticAngleJones
from radiosim.core.jones.troposphere import (
    TroposphereJones,
    ZenithOpacityTable,
    niell_mapping_function,
)
from radiosim.core.jones_errors import InvalidJonesConfigError
from radiosim.core.receptor import InvalidReceptorConfigError
from radiosim.io.config_resolution import ConfigSchemaError
from tests.fixtures.configs import (
    backend_execution,
    valid_config_mapping,
    visibility_section,
)

# The shared test site (``valid_config_mapping``), at HERA's registry height.
LONGITUDE_DEG, LATITUDE_DEG, HEIGHT_M = 21.4283, -30.72152, 1051.69
SITE = EarthLocation.from_geodetic(
    LONGITUDE_DEG * u.deg, LATITUDE_DEG * u.deg, HEIGHT_M * u.m
)
TIME = Time("2025-01-01T03:00:00", scale="utc")
#: A compact array's offsets, then stations up to 316 km away.
POSITIONS = np.array(
    [
        [0.0, 0.0, 0.0],
        [14.0, 3.0, 0.0],
        [900.0, -200.0, 10.0],
        [2.0e5, 1.0e5, -3.0e3],
        [-1.0e5, 3.0e5, 50.0],
    ]
)
SHELL_M = 350_000.0
CANONICAL_TANGENT_FRAME = {
    "schema_version": "radiosim.sky-tangent-polarization.v1",
    "coordinate_frame": "icrs",
    "axes": "north_east",
    "position_angle": "north_through_east",
    "linear_complex": "q_plus_i_u",
    "stokes_v": "iau_incoming_r_minus_l",
}


@pytest.fixture(autouse=True)
def _pinned() -> Any:
    with pinned_earth_orientation():
        yield


def _axes(latitude: float, longitude: float) -> np.ndarray:
    """East, North, Up rows in Earth-fixed axes."""
    sp, cp, sl, cl = (
        math.sin(latitude),
        math.cos(latitude),
        math.sin(longitude),
        math.cos(longitude),
    )
    return np.array([[-sl, cl, 0.0], [-sp * cl, -sp * sl, cp], [cp * cl, cp * sl, sp]])


SITE_AXES = _axes(float(SITE.lat.rad), float(SITE.lon.rad))


def _station(row: int) -> EarthLocation:
    origin = np.array([float(x.to_value(u.m)) for x in (SITE.x, SITE.y, SITE.z)])
    return EarthLocation.from_geocentric(
        *(origin + POSITIONS[row] @ SITE_AXES), unit=u.m
    )


def _station_axes(row: int) -> np.ndarray:
    station = _station(row).geodetic
    return _axes(float(station.lat.rad), float(station.lon.rad))


def _angles(count: int = 300) -> tuple[np.ndarray, np.ndarray]:
    """Directions at least 11 degrees above the reference horizon."""
    rng = np.random.default_rng(56)
    return np.arcsin(rng.uniform(0.2, 0.999, count)), rng.uniform(0, 2 * np.pi, count)


def _vectors(alt: np.ndarray, az: np.ndarray) -> np.ndarray:
    return np.stack(
        (np.cos(alt) * np.sin(az), np.cos(alt) * np.cos(az), np.sin(alt)), axis=-1
    )


def _batch(
    alt: np.ndarray, az: np.ndarray, site: EarthLocation = SITE
) -> DirectionBatch:
    pole = apparent_celestial_pole(TIME, site)
    east, north, up = _vectors(alt, az).T
    return DirectionBatch.from_horizontal(
        alt_rad=alt,
        az_rad=az,
        dir_l=east,
        dir_m=north,
        dir_n=up,
        latitude_rad=pole.altitude_rad,
        pole_azimuth_rad=pole.azimuth_rad,
        local_sidereal_time_rad=pole.local_sidereal_time_rad,
    )


def _frames(height_m: float = HEIGHT_M) -> AntennaLocalFrames:
    return AntennaLocalFrames.from_site(
        latitude_deg=LATITUDE_DEG,
        longitude_deg=LONGITUDE_DEG,
        height_m=height_m,
        positions_enu_m=POSITIONS,
    )


def _wrap(angle: np.ndarray) -> np.ndarray:
    return np.abs(np.mod(angle + np.pi, 2 * np.pi) - np.pi)


# ---------------------------------------------------------------------------
# The pole of date
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("time", ["2012-06-01T00:00:00", "2025-01-01T03:00:00"])
@pytest.mark.parametrize("latitude_deg", [LATITUDE_DEG, 0.0, 52.9, 78.0, -89.9])
def test_the_batch_holds_the_coordinates_of_date(
    latitude_deg: float, time: str
) -> None:
    """Right ascension and declination are Astropy's ``TETE`` ones.

    With the geodetic latitude as the pole's altitude they were off by the
    polar motion, 1.6e-6 to 2.2e-6 rad at these epochs.
    """
    site = EarthLocation.from_geodetic(21.4 * u.deg, latitude_deg * u.deg, 10 * u.m)
    epoch = Time(time, scale="utc")
    alt, az = _angles()
    expected = SkyCoord(
        alt=alt * u.rad,
        az=az * u.rad,
        frame=AltAz(obstime=epoch, location=site, pressure=0 * u.hPa),
    ).transform_to(TETE(obstime=epoch, location=site))
    pole = apparent_celestial_pole(epoch, site)
    east, north, up = _vectors(alt, az).T
    batch = DirectionBatch.from_horizontal(
        alt_rad=alt,
        az_rad=az,
        dir_l=east,
        dir_m=north,
        dir_n=up,
        latitude_rad=pole.altitude_rad,
        pole_azimuth_rad=pole.azimuth_rad,
        local_sidereal_time_rad=pole.local_sidereal_time_rad,
    )
    dec = np.asarray(expected.dec.rad)
    np.testing.assert_allclose(batch.dec_rad, dec, rtol=0, atol=5e-15)
    difference = _wrap(batch.ra_rad - np.asarray(expected.ra.rad)) * np.cos(dec)
    assert float(difference.max()) < 1e-14


def test_both_solvers_hand_the_terms_the_pole_of_date(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The batch every term sees points at the CIP, in both direct solvers."""
    from radiosim.core import visibility, visibility_healpix

    poles: list[tuple[float, float, float]] = []
    original = DirectionBatch.from_horizontal.__func__  # type: ignore[attr-defined]

    def spy(cls: type, **arguments: Any) -> DirectionBatch:
        batch = original(cls, **arguments)
        poles.append(batch.celestial_pole_enu)
        return batch

    monkeypatch.setattr(DirectionBatch, "from_horizontal", classmethod(spy))
    assert visibility.DirectionBatch is visibility_healpix.DirectionBatch
    for representation in ("point_sources", "healpix_map"):
        mapping = valid_config_mapping(
            tmp_path, visibility=visibility_section(representation)
        )
        source = mapping["sky_model"]["sources"][0]
        source["representation"] = representation
        if representation == "healpix_map":
            source["nside"] = 2
        simulator = Simulator.from_mapping(mapping, base_dir=tmp_path)
        poles.clear()
        simulator.run(progress=False)
        location = simulator.instrument.location
        axes = _axes(
            math.radians(location.latitude_deg), math.radians(location.longitude_deg)
        )
        times = simulator.config.observation.time_grid.as_astropy()
        assert len(poles) == len(times)
        for pole, time in zip(poles, times, strict=True):
            expected = axes @ np.asarray(cirs_to_itrs_mat(time))[:, 2]
            np.testing.assert_allclose(pole, expected, rtol=0, atol=1e-15)


def test_a_batch_without_a_pole_is_refused_where_one_is_read() -> None:
    values = np.array([0.5])
    batch = DirectionBatch(*([values] * 8), n_dir=1)
    with pytest.raises(DirectionBatchError, match="carries no celestial pole"):
        _ = batch.celestial_pole_enu
    with pytest.raises(DirectionBatchError, match="both pole angles"):
        DirectionBatch(*([values] * 8), n_dir=1, pole_altitude_rad=0.1)


# ---------------------------------------------------------------------------
# The frames and P
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("row", range(len(POSITIONS)))
def test_local_angles_are_the_stations_own(row: int) -> None:
    alt, az = _angles()
    got_alt, got_az = _frames().horizontal(row, _batch(alt, az))
    own = _vectors(alt, az) @ SITE_AXES @ _station_axes(row).T
    expected_alt = np.arctan2(own[:, 2], np.hypot(own[:, 0], own[:, 1]))
    expected_az = np.arctan2(own[:, 0], own[:, 1])
    np.testing.assert_allclose(got_alt, expected_alt, rtol=0, atol=2e-15)
    assert float((_wrap(got_az - expected_az) * np.cos(alt)).max()) < 5e-15


@pytest.mark.parametrize("row", range(len(POSITIONS)))
def test_local_angles_agree_with_astropy_at_the_station(row: int) -> None:
    """To the difference of the two sites' diurnal aberration, and no more.

    Astropy gives each site its own rotation velocity; the solvers state one
    direction for the array.  The bound is the velocity difference over ``c``.
    """
    alt, az = _angles()
    reference = SkyCoord(
        alt=alt * u.rad,
        az=az * u.rad,
        frame=AltAz(obstime=TIME, location=SITE, pressure=0 * u.hPa),
    ).transform_to("icrs")
    station = reference.transform_to(
        AltAz(obstime=TIME, location=_station(row), pressure=0 * u.hPa)
    )
    got, _ = _frames().horizontal(row, _batch(alt, az))
    bound = 7.292e-5 * float(np.linalg.norm(POSITIONS[row])) / 299_792_458.0
    errors = np.abs(got - np.asarray(station.alt.rad))
    assert float(errors.max()) < bound + 1e-12


def _entry(**overrides: Any) -> Any:
    values = {
        "mount_type": "fixed",
        "pointing": None,
        "rotated": True,
        "parked_at_zenith": False,
        "parked_feed_angle_rad": None,
    }
    return SimpleNamespace(**{**values, **overrides})


def _frame_term(frame: str, frames: AntennaLocalFrames | None) -> ParallacticAngleJones:
    return ParallacticAngleJones(
        latitude_rad=math.radians(LATITUDE_DEG),
        frame=frame,
        antennas=[_entry() for _ in POSITIONS],
        local_frames=frames,
    )


def _sky_pair(direction: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """North and East of date at Earth-fixed unit vectors."""
    pole = np.asarray(cirs_to_itrs_mat(TIME))[:, 2]
    north = pole - (direction @ pole)[:, None] * direction
    north /= np.linalg.norm(north, axis=1, keepdims=True)
    return north, np.cross(north, direction)


@pytest.mark.parametrize("row", range(len(POSITIONS)))
def test_az_za_follows_each_antennas_own_vertical(row: int) -> None:
    alt, az = _angles()
    direction = _vectors(alt, az) @ SITE_AXES
    north, east = _sky_pair(direction)
    vertical = _station_axes(row)[2]
    expected = np.arctan2(east @ vertical, north @ vertical)
    got = _frame_term("az_za", _frames()).field_angles(row, _batch(alt, az))
    # Conditioned by the distance to the station's zenith and to the pole.
    weight = np.linalg.norm(np.cross(direction, vertical), axis=1) * np.linalg.norm(
        np.cross(direction, np.asarray(cirs_to_itrs_mat(TIME))[:, 2]), axis=1
    )
    assert float((_wrap(got - expected) * weight).max()) < 5e-15


@pytest.mark.parametrize("row", range(len(POSITIONS)))
def test_ludwig3_is_about_each_antennas_own_zenith(row: int) -> None:
    """The co-polar axis is the ground's, carried from the antenna's zenith."""
    alt, az = _angles()
    direction = _vectors(alt, az) @ SITE_AXES
    north, east = _sky_pair(direction)
    _, ground_north, zenith = _station_axes(row)
    # Parallel transport of the ground's North from the zenith to ``direction``.
    total = direction + zenith
    carried = (
        ground_north
        - ((direction @ ground_north) / (1.0 + direction @ zenith))[:, None] * total
    )
    expected = np.arctan2(np.sum(carried * east, axis=1), np.sum(carried * north, 1))
    got = _frame_term("ludwig3", _frames()).field_angles(row, _batch(alt, az))
    # ``beta`` turns (North, East) onto the pair the receptors follow.
    weight = np.linalg.norm(
        np.cross(direction, np.asarray(cirs_to_itrs_mat(TIME))[:, 2]), axis=1
    )
    assert float((_wrap(got - expected) * weight).max()) < 5e-15


def test_the_shared_geometry_error_grows_with_the_array() -> None:
    """What ``array_reference`` leaves out at each station, at 11 to 80 degrees."""
    alt, az = _angles(4000)
    keep = alt < math.radians(80.0)
    site_1073 = EarthLocation.from_geodetic(
        LONGITUDE_DEG * u.deg, LATITUDE_DEG * u.deg, 1073.0 * u.m
    )
    batch = _batch(alt[keep], az[keep], site_1073)
    # At 1073 m the reference antenna's geodetic round trip is exact, so its own
    # frame equals the shared one to the bit; at 1051.69 m the round trip leaves
    # 4.4e-15 rad.  The shared frame does not use the height.
    own = _frame_term("az_za", _frames(height_m=1073.0))
    shared = _frame_term("az_za", None)
    sizes = [
        float(
            _wrap(own.field_angles(row, batch) - shared.field_angles(row, batch)).max()
        )
        for row in range(len(POSITIONS))
    ]
    assert sizes[0] == 0.0
    assert 5e-6 < sizes[1] < 2e-5
    assert 4e-4 < sizes[2] < 9e-4
    assert 0.1 < sizes[3] < 0.3 and 0.2 < sizes[4] < 0.4


def test_the_boresight_is_the_antennas_own_zenith_in_reference_axes() -> None:
    term = _frame_term("ludwig3", _frames())
    for row in range(len(POSITIONS)):
        expected = SITE_AXES @ _station_axes(row)[2]
        np.testing.assert_allclose(term.boresight_enu(row), expected, atol=1e-15)


# ---------------------------------------------------------------------------
# T and Z
# ---------------------------------------------------------------------------


def _troposphere(
    mapping: str = "simple", floor_deg: float = 0.0, *, own: bool = True
) -> TroposphereJones:
    rows = len(POSITIONS)
    return TroposphereJones(
        zenith_hydrostatic_delay_m=np.full(rows, 2.3),
        zenith_wet_delay_m=np.full(rows, 0.1),
        mapping_function=mapping,
        latitude_deg=LATITUDE_DEG,
        orthometric_heights_m=np.full(rows, 500.0),
        opacity=None,
        minimum_elevation_deg=floor_deg,
        local_frames=_frames() if own else None,
    )


@pytest.mark.parametrize("row", range(len(POSITIONS)))
def test_the_delay_is_mapped_at_the_antennas_own_elevation(row: int) -> None:
    alt, az = _angles()
    sine = _vectors(alt, az) @ SITE_AXES @ _station_axes(row)[2]
    batch = _batch(alt, az)
    got = _troposphere().delay_s(row, batch, 60_676.125)
    np.testing.assert_allclose(got, 2.4 / sine / 299_792_458.0, rtol=2e-14)
    niell = _troposphere("niell").mapping_factors(
        np.arcsin(sine), antenna_idx=row, time_mjd=60_676.125
    )
    latitude = float(_station(row).geodetic.lat.deg)
    expected = niell_mapping_function(
        np.arcsin(sine),
        component="wet",
        latitude_deg=latitude,
        day_of_year=1.125,
    )
    np.testing.assert_allclose(niell[1], expected, rtol=1e-13)


def test_a_direction_below_one_antennas_horizon_is_refused_by_name() -> None:
    """1 degree up at the reference, 2.7 degrees down at a station 316 km behind."""
    batch = _batch(np.array([math.radians(1.0)]), np.array([math.atan2(1.0, -3.0)]))
    _troposphere().reject_low_elevation(batch, 0)
    _troposphere(own=False).reject_low_elevation(batch, 4)
    with pytest.raises(InvalidJonesConfigError, match=r"-1\.\d+ deg at antenna row 4"):
        _troposphere().reject_low_elevation(batch, 4)
    with pytest.raises(InvalidJonesConfigError, match="antenna row 4"):
        _ionosphere(floor_deg=0.5).reject_low_elevation(batch, 4)
    # With no floor the ray still crosses the shell.
    assert np.isfinite(_ionosphere().slant_tec_tecu(4, batch)).all()


def _ionosphere(floor_deg: float = 0.0, *, own: bool = True) -> IonosphereJones:
    return IonosphereJones(
        tec_model=ResolvedTecModel(10.0),
        antenna_positions_enu_m=POSITIONS,
        shell_height_m=SHELL_M,
        rotation_measures_rad_m2=np.zeros(len(POSITIONS)),
        minimum_elevation_deg=floor_deg,
        local_frames=_frames() if own else None,
    )


@pytest.mark.parametrize("row", range(len(POSITIONS)))
def test_the_slant_factor_is_the_antennas_own_ray(row: int) -> None:
    """``1 / cos`` of the angle between the ray and the shell's normal."""
    alt, az = _angles()
    ray = _vectors(alt, az)
    origin = POSITIONS[row] + np.array([0.0, 0.0, EARTH_RADIUS_M])
    radius = EARTH_RADIUS_M + SHELL_M
    along = ray @ origin
    distance = -along + np.sqrt(along**2 - origin @ origin + radius**2)
    normal = (origin + distance[:, None] * ray) / radius
    expected = 10.0 / np.sum(ray * normal, axis=1)
    got = _ionosphere().slant_tec_tecu(row, _batch(alt, az))
    np.testing.assert_allclose(got, expected, rtol=1e-12)
    shared = _ionosphere(own=False).slant_tec_tecu(row, _batch(alt, az))
    np.testing.assert_array_equal(
        shared, 10.0 * slant_factor(alt, shell_height_m=SHELL_M)
    )


def test_the_slant_factor_at_the_reference_is_the_textbook_one() -> None:
    alt, az = _angles()
    np.testing.assert_allclose(
        antenna_slant_factor(
            alt, az, shell_height_m=SHELL_M, antenna_position_enu_m=(0.0, 0.0, 0.0)
        ),
        slant_factor(alt, shell_height_m=SHELL_M),
        rtol=1e-14,
    )


@pytest.mark.parametrize("elevation_deg", [90.0, 70.0, 45.0, 20.0])
def test_ionex_pierce_points_belong_to_parallel_rays(elevation_deg: float) -> None:
    """3 km apart on the ground, 3000 to 2142 m apart on a 450 km shell.

    Each antenna's own position with the reference's elevation gave 3212 m at
    every elevation, 7 to 50 % too far apart.
    """
    from radiosim.core.jones.ionex import ResolvedIonexTecModel

    radius, height, baseline = 6_371_000.0, 450_000.0, 3000.0
    model = object.__new__(ResolvedIonexTecModel)
    for name, value in (
        ("antenna_latitudes_rad", np.zeros(2)),
        ("antenna_longitudes_rad", np.array([0.0, baseline / radius])),
        ("reference_latitude_rad", 0.0),
        ("reference_longitude_rad", 0.0),
    ):
        object.__setattr__(model, name, value)
    altitude, azimuth = np.array([math.radians(elevation_deg)]), np.array([np.pi / 2])
    longitudes = []
    for row in (0, 1):
        own_alt, own_az = model.antenna_horizontal(row, altitude, azimuth)
        _, longitude, _ = ionex_pierce_point(
            latitude_rad=0.0,
            longitude_rad=float(model.antenna_longitudes_rad[row]),
            alt_rad=own_alt,
            az_rad=own_az,
            base_radius_m=radius,
            shell_height_m=height,
        )
        longitudes.append(math.radians(float(longitude[0])))
    ray = np.array([math.cos(altitude[0]), math.sin(altitude[0])])

    def crossing(angle: float) -> float:
        origin = radius * np.array([math.sin(angle), math.cos(angle)])
        along = float(origin @ ray)
        distance = -along + math.sqrt(along**2 - radius**2 + (radius + height) ** 2)
        point = origin + distance * ray
        return math.atan2(point[0], point[1])

    expected = crossing(baseline / radius) - crossing(0.0)
    assert longitudes[1] - longitudes[0] == pytest.approx(expected, rel=1e-9)


# ---------------------------------------------------------------------------
# Documents
# ---------------------------------------------------------------------------

_T = {
    "zenith_delay": {"kind": "explicit", "zenith_hydrostatic_delay_m": 2.3},
    "mapping_function": "simple",
    "minimum_elevation_deg": 0.0,
}
_Z = {
    "tec": {
        "kind": "gradient",
        "vertical_tec_tecu": 10.0,
        "gradient_east_tecu_per_km": 0.01,
        "gradient_north_tecu_per_km": 0.0,
        "evaluated_at": "antenna",
    },
    "minimum_elevation_deg": 0.0,
}


def _document(
    tmp_path: Path,
    east_m: float,
    *,
    north_m: float = 0.0,
    up_m: float = 0.0,
    **sections: Any,
) -> Simulator:
    tmp_path.mkdir(parents=True, exist_ok=True)
    layout = tmp_path / "pair.txt"
    layout.write_text(
        "Name Number BeamID E N U Diameter\n"
        "ANT0 0 0 0.0 0.0 0.0 14.0\n"
        f"ANT1 1 0 {east_m} {north_m} {up_m} 14.0\n"
    )
    mapping = valid_config_mapping(tmp_path, **sections)
    mapping["instrument"]["source"]["path"] = str(layout)
    return Simulator.from_mapping(mapping, base_dir=tmp_path)


@pytest.mark.parametrize(("letter", "block"), [("T", _T), ("Z", _Z)])
def test_a_propagation_block_must_state_its_geometry(
    tmp_path: Path, letter: str, block: dict[str, Any]
) -> None:
    with pytest.raises(ConfigSchemaError) as raised:
        _document(tmp_path, 14.0, jones={letter: block})
    text = str(raised.value)
    assert "antenna_geometry is required" in text
    assert "'per_antenna'" in text and "'array_reference'" in text


_FRAME = {
    "frame": "ludwig3",
    "antenna_geometry": "array_reference",
    "array_reference_tolerance": {"frame_angle_rad": 1e-3},
}


def _shared(block: dict[str, Any], **tolerance: float) -> dict[str, Any]:
    return {
        **block,
        "antenna_geometry": "array_reference",
        "array_reference_tolerance": tolerance,
    }


@pytest.mark.parametrize(
    ("letter", "block", "field"),
    [("T", _T, "slant_delay_m"), ("Z", _Z, "slant_tec_tecu")],
)
def test_the_shared_geometry_must_state_its_tolerance(
    tmp_path: Path, letter: str, block: dict[str, Any], field: str
) -> None:
    bare = {**block, "antenna_geometry": "array_reference"}
    with pytest.raises(ConfigSchemaError) as raised:
        _document(tmp_path, 14.0, jones={letter: bare})
    text = str(raised.value)
    assert "array_reference_tolerance is required" in text
    assert field in text and "'per_antenna'" in text
    with pytest.raises(ConfigSchemaError, match="read only with antenna_geometry"):
        _document(
            tmp_path,
            14.0,
            jones={
                letter: {
                    **_shared(block, **{field: 1.0}),
                    "antenna_geometry": "per_antenna",
                }
            },
        )
    for value in (0.0, -1.0, float("inf"), float("nan")):
        with pytest.raises(ConfigSchemaError):
            _document(tmp_path, 14.0, jones={letter: _shared(block, **{field: value})})


def test_an_opacity_needs_its_own_tolerance(tmp_path: Path) -> None:
    opacity = {
        "model": "per_channel",
        "zenith_opacity": [0.1],
        "mapping_component": "hydrostatic",
    }
    with pytest.raises(ConfigSchemaError, match="slant_opacity is required"):
        _document(
            tmp_path,
            14.0,
            jones={"T": _shared({**_T, "opacity": opacity}, slant_delay_m=1.0)},
        )
    with pytest.raises(ConfigSchemaError, match="slant_opacity is read only"):
        _document(
            tmp_path,
            14.0,
            jones={"T": _shared(_T, slant_delay_m=1.0, slant_opacity=1.0)},
        )


def test_a_ground_fixed_frame_must_state_its_geometry(tmp_path: Path) -> None:
    with pytest.raises(ConfigSchemaError, match="antenna_geometry is required"):
        _document(tmp_path, 14.0, receptors={"frame": "ludwig3"})
    with pytest.raises(ConfigSchemaError, match="so delete it"):
        _document(
            tmp_path,
            14.0,
            receptors={"frame": "celestial", "antenna_geometry": "per_antenna"},
        )
    bare = {"frame": "ludwig3", "antenna_geometry": "array_reference"}
    with pytest.raises(ConfigSchemaError, match="array_reference_tolerance is req"):
        _document(tmp_path, 14.0, receptors=bare)
    with pytest.raises(ConfigSchemaError, match="delete it"):
        _document(
            tmp_path, 14.0, receptors={**_FRAME, "antenna_geometry": "per_antenna"}
        )


def test_the_choice_enters_the_receptor_fingerprint_only_where_it_is_read(
    tmp_path: Path,
) -> None:
    digests = {}
    for geometry, section in (
        ("per_antenna", {"frame": "ludwig3", "antenna_geometry": "per_antenna"}),
        ("array_reference", _FRAME),
    ):
        simulator = _document(tmp_path, 14.0, receptors=section)
        simulator.setup()
        snapshot = simulator.receptors.to_snapshot()
        assert snapshot["antenna_geometry"] == geometry
        assert snapshot.get("array_reference_tolerance") == section.get(
            "array_reference_tolerance"
        )
        digests[geometry] = snapshot["receptor_sha256"]
    assert digests["per_antenna"] != digests["array_reference"]
    # ``array_reference`` is the only geometry there was before the field, so its
    # digest is the one of the payload without the field.
    from radiosim.core.receptor import _compute_receptor_sha256

    receptors = simulator.receptors
    assert digests["array_reference"] == _compute_receptor_sha256(
        receptors.output_basis, receptors.receptor_by_antenna, "ludwig3"
    )
    celestial = _document(tmp_path, 14.0, receptors={"frame": "celestial"})
    celestial.setup()
    assert "antenna_geometry" not in celestial.receptors.to_snapshot()


# ---------------------------------------------------------------------------
# Through the solver
# ---------------------------------------------------------------------------

_EAST_M = 1.0e5
_FREQUENCY_HZ = 1.0e8
_START = Time("2025-01-01T00:00:00", scale="utc")
#: Altitude and azimuth of the one source at the reference, in degrees.
_SOURCE_DEG = (60.0, 80.0)


def _one_source_cube(
    work: Path,
    backend: str = "numpy",
    *,
    source_deg: tuple[float, float] = _SOURCE_DEG,
    east_m: float = _EAST_M,
    up_m: float = 0.0,
    **sections: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the 2x2 visibility of a polarized source on one East baseline."""
    work.mkdir(parents=True, exist_ok=True)
    source = SkyCoord(
        alt=source_deg[0] * u.deg,
        az=source_deg[1] * u.deg,
        frame=AltAz(obstime=_START, location=SITE, pressure=0 * u.hPa),
    ).transform_to("icrs")
    ra, dec = float(source.ra.deg), float(source.dec.deg)
    sky = work / "one.skymodel"
    sky.write_text(
        "# (Name, Type, Ra, Dec, I, Q, U, V, ReferenceFrequency='100000000.0', "
        "SpectralIndex='[]') = format\n\n"
        f"S, POINT, {ra!r}deg, {dec!r}deg, 1.0, 0.6, 0.3, 0.1, , [0.0]\n"
    )
    layout = work / "pair.txt"
    layout.write_text(
        "Name Number BeamID E N U Diameter\n"
        "ANT0 0 0 0.0 0.0 0.0 1.0\n"
        f"ANT1 1 0 {east_m} 0.0 {up_m} 1.0\n"
    )
    mapping = valid_config_mapping(
        work,
        frequency={
            "mode": "explicit",
            "channel_frequencies_hz": [_FREQUENCY_HZ],
            "channel_widths_hz": [1.0e5],
        },
        obs_time={
            "start_time": "2025-01-01T00:00:00",
            "duration_seconds": 1.0,
            "time_step_seconds": 1.0,
            "exposure_rule": "full_cadence",
        },
        baseline_selection={"correlations": "cross"},
        execution=backend_execution(backend),
        **sections,
    )
    mapping["instrument"]["source"]["path"] = str(layout)
    mapping["instrument"]["default_diameter_m"] = 1.0
    mapping["sky_model"]["sources"] = [
        {
            "kind": "bbs",
            "filename": str(sky),
            "tangent_polarization_frame": CANONICAL_TANGENT_FRAME,
        }
    ]
    mapping["receptors"] = mapping.get("receptors") or {"frame": "celestial"}
    simulator = Simulator.from_mapping(mapping, base_dir=work)
    cube = np.asarray(simulator.run(progress=False).visibilities)
    # The run's own sample time, for the expected geometry.
    time = simulator.config.observation.time_grid.as_astropy()[0]
    horizontal = source.transform_to(
        AltAz(obstime=time, location=SITE, pressure=0 * u.hPa)
    )
    direction = (
        _vectors(
            np.atleast_1d(float(horizontal.alt.rad)),
            np.atleast_1d(float(horizontal.az.rad)),
        )
        @ SITE_AXES
    )
    return cube[0, 0, 0].reshape(2, 2), np.concatenate(
        (direction[0], np.asarray(cirs_to_itrs_mat(time))[:, 2])
    )


def _station_verticals() -> list[np.ndarray]:
    origin = np.array([float(x.to_value(u.m)) for x in (SITE.x, SITE.y, SITE.z)])
    verticals = []
    for east in (0.0, _EAST_M):
        station = EarthLocation.from_geocentric(
            *(origin + east * SITE_AXES[0]), unit=u.m
        ).geodetic
        verticals.append(_axes(float(station.lat.rad), float(station.lon.rad))[2])
    return verticals


@pytest.mark.parametrize("backend", ["numpy", "jax"])
def test_a_long_baseline_carries_each_stations_own_delay(
    tmp_path: Path, backend: str
) -> None:
    """``T`` multiplies one source by the phase of the two stations' delays."""
    if backend == "jax":
        pytest.importorskip("jax")
    plain, geometry = _one_source_cube(tmp_path / "plain", backend)
    delayed, _ = _one_source_cube(
        tmp_path / "t", backend, jones={"T": {**_T, "antenna_geometry": "per_antenna"}}
    )
    delays = [
        2.3 / float(geometry[:3] @ vertical) / 299_792_458.0
        for vertical in _station_verticals()
    ]
    # 22 mm of path between the stations, which the shared geometry calls zero.
    assert abs(delays[1] - delays[0]) * 299_792_458.0 > 0.01
    expected = np.exp(-2j * np.pi * _FREQUENCY_HZ * (delays[0] - delays[1]))
    np.testing.assert_allclose(delayed / plain, expected, rtol=1e-11)


def test_a_long_baseline_rotates_each_stations_own_feeds(tmp_path: Path) -> None:
    """``az_za`` turns each end by the parallactic angle at that station."""
    sky, geometry = _one_source_cube(tmp_path / "celestial")
    turned, _ = _one_source_cube(
        tmp_path / "own",
        receptors={"frame": "az_za", "antenna_geometry": "per_antenna"},
    )
    direction, pole = geometry[:3], geometry[3:]
    north = pole - (direction @ pole) * direction
    east = np.cross(north, direction)
    swap = np.array([[0.0, 1.0], [1.0, 0.0]])  # X is East, Y is North.
    rotations = []
    for vertical in _station_verticals():
        psi = math.atan2(float(east @ vertical), float(north @ vertical))
        turn = np.array(
            [[math.cos(psi), math.sin(psi)], [-math.sin(psi), math.cos(psi)]]
        )
        rotations.append(swap @ turn @ swap)
    expected = rotations[0] @ sky @ rotations[1].T
    np.testing.assert_allclose(turned, expected, atol=1e-13 * np.abs(sky).max())
    shared = rotations[0] @ sky @ rotations[0].T
    assert np.abs(shared - expected).max() > 1e-3 * np.abs(sky).max()


# ---------------------------------------------------------------------------
# The error of ``array_reference``
# ---------------------------------------------------------------------------

#: Eight stations on a ring of 1 km and eight on one of 100 km, 30 m up.
_BEARINGS = np.arange(8) * np.pi / 4
_RINGS = np.concatenate(
    [
        np.stack(
            (
                size * np.sin(_BEARINGS),
                size * np.cos(_BEARINGS),
                np.full(8, 30.0),
            ),
            axis=1,
        )
        for size in (1.0e3, 1.0e5)
    ]
)
_TOLERANCES = {
    "frame_angle_rad": 1e-9,
    "slant_delay_m": 1e-9,
    "slant_opacity": 1e-9,
    "slant_tec_tecu": 1e-9,
}


def _ring_geometry(
    latitude_deg: float = LATITUDE_DEG,
) -> tuple[AntennaLocalFrames, SharedArrayGeometry]:
    site = {
        "latitude_deg": latitude_deg,
        "longitude_deg": LONGITUDE_DEG,
        "height_m": HEIGHT_M,
        "positions_enu_m": _RINGS,
    }
    return AntennaLocalFrames.from_site(**site), SharedArrayGeometry.from_site(
        document_path="jones.T",
        antenna_names=[f"S{row}" for row in range(len(_RINGS))],
        tolerances=_TOLERANCES,
        **site,
    )


def _circle(elevation_deg: float, latitude_deg: float = LATITUDE_DEG) -> DirectionBatch:
    """Every quarter degree of azimuth at one elevation."""
    az = np.radians(np.arange(0.0, 360.0, 0.25))
    alt = np.full(az.shape, math.radians(elevation_deg))
    east, north, up = _vectors(alt, az).T
    return DirectionBatch.from_horizontal(
        alt_rad=alt,
        az_rad=az,
        dir_l=east,
        dir_m=north,
        dir_n=up,
        latitude_rad=math.radians(latitude_deg),
        local_sidereal_time_rad=0.0,
    )


def _assert_covers(exact: np.ndarray, bound: float, sharpness: float) -> None:
    """``exact`` never exceeds ``bound`` and comes within ``sharpness`` of it.

    The allowance is the rounding of the two angles that are subtracted.
    """
    largest = float(exact.max())
    assert largest <= bound * (1.0 + 1e-9) + 1e-14
    assert largest >= sharpness * bound


@pytest.mark.parametrize("latitude_deg", [LATITUDE_DEG, 0.0, 78.0, -88.0])
@pytest.mark.parametrize("elevation_deg", [80.0, 30.0, 10.0])
@pytest.mark.parametrize("frame", ["az_za", "ludwig3"])
def test_the_frame_angle_bound_is_the_largest_error(
    frame: str, elevation_deg: float, latitude_deg: float
) -> None:
    """Against the two evaluations themselves, at every quarter degree."""
    own_frames, shared = _ring_geometry(latitude_deg)
    common = {
        "latitude_rad": math.radians(latitude_deg),
        "frame": frame,
        "antennas": [_entry() for _ in _RINGS],
    }
    own = ParallacticAngleJones(**common, local_frames=own_frames)
    reference = ParallacticAngleJones(**common, shared_geometry=shared)
    batch = _circle(elevation_deg, latitude_deg)
    for row in range(len(_RINGS)):
        exact = _wrap(own.field_angles(row, batch) - reference.field_angles(row, batch))
        bound = reference.shared_angle_error_bound_rad(row, batch)
        _assert_covers(exact, bound, 0.99999)


@pytest.mark.parametrize("frame", ["az_za", "ludwig3"])
def test_the_frame_angle_bound_covers_offsets_and_nasmyth_feeds(frame: str) -> None:
    """A dish tilted by 17 degrees under ``ludwig3``, a Nasmyth feed under ``az_za``."""
    from radiosim.core.beam.models import ResolvedPointingOffset

    own_frames, shared = _ring_geometry()
    entry = (
        _entry(
            pointing=ResolvedPointingOffset(
                azimuth_offset_rad=0.7, elevation_offset_rad=0.3
            )
        )
        if frame == "ludwig3"
        else _entry(mount_type="alt-az+nasmyth-r")
    )
    common = {
        "latitude_rad": math.radians(LATITUDE_DEG),
        "frame": frame,
        "antennas": [entry for _ in _RINGS],
    }
    own = ParallacticAngleJones(**common, local_frames=own_frames)
    reference = ParallacticAngleJones(**common, shared_geometry=shared)
    for elevation_deg in (80.0, 45.0, 2.0):
        batch = _circle(elevation_deg)
        for row in range(len(_RINGS)):
            exact = _wrap(
                own.field_angles(row, batch) - reference.field_angles(row, batch)
            )
            bound = reference.shared_angle_error_bound_rad(row, batch)
            _assert_covers(exact, bound, 0.4 if frame == "ludwig3" else 0.7)


def test_the_az_za_bound_ends_at_the_tilt_of_the_vertical() -> None:
    _, shared = _ring_geometry()
    term = ParallacticAngleJones(
        latitude_rad=math.radians(LATITUDE_DEG),
        frame="az_za",
        antennas=[_entry() for _ in _RINGS],
        shared_geometry=shared,
    )
    tilt_deg = math.degrees(shared.frames.tilt_rad(0))
    assert tilt_deg == pytest.approx(9.0e-3, rel=0.02)  # 0.54 arcmin for 1 km
    just_outside = term.shared_angle_error_bound_rad(
        0, _circle(90.0 - 1.0001 * tilt_deg)
    )
    assert 1.5 < just_outside < math.pi / 2
    inside = _circle(90.0 - 0.9 * tilt_deg)
    assert math.isinf(term.shared_angle_error_bound_rad(0, inside))


def _ring_troposphere(
    mapping: str,
    *,
    height_m: float = 500.0,
    opacity: Any = None,
    latitude_deg: float = LATITUDE_DEG,
    **geometry: Any,
) -> TroposphereJones:
    rows = len(_RINGS)
    return TroposphereJones(
        zenith_hydrostatic_delay_m=np.full(rows, 2.3),
        zenith_wet_delay_m=np.full(rows, 0.1),
        mapping_function=mapping,
        latitude_deg=latitude_deg,
        orthometric_heights_m=np.full(rows, height_m),
        opacity=opacity,
        minimum_elevation_deg=0.0,
        **geometry,
    )


@pytest.mark.parametrize("elevation_deg", [80.0, 30.0, 10.0, 2.0])
@pytest.mark.parametrize("height_m", [500.0, -400.0])
@pytest.mark.parametrize("mapping", ["simple", "niell"])
def test_the_delay_and_opacity_bounds_are_the_largest_error(
    mapping: str, height_m: float, elevation_deg: float
) -> None:
    rows = len(_RINGS)
    frequency = np.array([1.4e9])
    opacity = ZenithOpacityTable(
        model="per_channel",
        frequencies_hz=frequency,
        hydrostatic=np.full((rows, 1), 0.05),
        wet=np.full((rows, 1), 0.02),
    )
    own_frames, shared = _ring_geometry()
    own = _ring_troposphere(
        mapping, height_m=height_m, opacity=opacity, local_frames=own_frames
    )
    reference = _ring_troposphere(
        mapping, height_m=height_m, opacity=opacity, shared_geometry=shared
    )
    batch, time = _circle(elevation_deg), 60_676.125
    channel = {"freq_idx": 0, "frequency_hz": 1.4e9, "time_mjd": time}
    for row in range(rows):
        exact = 299_792_458.0 * np.abs(
            own.delay_s(row, batch, time) - reference.delay_s(row, batch, time)
        )
        lowest = math.radians(elevation_deg)
        _assert_covers(
            exact, reference.shared_delay_error_bound_m(row, lowest, time), 0.999
        )
        # The voltage factor is exp(-opacity / 2).
        exact = 2.0 * np.abs(
            np.log(own.opacity_attenuation(row, batch, **channel))
            - np.log(reference.opacity_attenuation(row, batch, **channel))
        )
        bound = reference.shared_opacity_error_bound(
            row, lowest, time, freq_idx=0, frequency_hz=1.4e9
        )
        _assert_covers(exact, bound, 0.999)


def test_the_delay_bound_is_unbounded_at_an_antennas_horizon() -> None:
    """100 km away the vertical is 0.9 degrees off."""
    _, shared = _ring_geometry()
    reference = _ring_troposphere("simple", shared_geometry=shared)
    assert math.isinf(
        reference.shared_delay_error_bound_m(8, math.radians(0.8), 60_676.0)
    )
    assert math.isfinite(
        reference.shared_delay_error_bound_m(8, math.radians(1.0), 60_676.0)
    )


def test_the_mapping_functions_have_the_shape_the_bounds_read() -> None:
    """Falling with elevation, and a delay bound that falls with it too.

    Both were derived for ``1 / sin(el)``; for Niell's function this is the check,
    over latitude, season, height and tilt: to 0.01 degrees from the horizon, and
    to the 0.4 degrees the bound stops at for a height below sea level.
    """

    def altitudes(height_m: float) -> np.ndarray:
        start = 0.401 if height_m < 0.0 else 0.01
        return np.radians(
            np.concatenate((np.geomspace(start, 5.0, 150), np.arange(5.1, 90.0, 0.2)))
        )

    for latitude in (-80.0, -45.0, -15.0, 0.0, 37.0, 75.0):
        for height in (-1000.0, -400.0, 0.0, 5000.0):
            for day in (28.0, 119.0, 211.0):
                hydrostatic = niell_mapping_function(
                    altitudes(height),
                    component="hydrostatic",
                    latitude_deg=latitude,
                    height_m=height,
                    day_of_year=day,
                )
                assert np.all(np.diff(hydrostatic) < 0.0)
        wet = niell_mapping_function(
            altitudes(0.0), component="wet", latitude_deg=latitude
        )
        assert np.all(np.diff(wet) < 0.0)
    for latitude in (LATITUDE_DEG, 0.0, 78.0):
        _, shared = _ring_geometry(latitude)
        for height in (-1000.0, -400.0, 0.0, 5000.0):
            for mapping in ("simple", "niell"):
                term = _ring_troposphere(
                    mapping,
                    height_m=height,
                    latitude_deg=latitude,
                    shared_geometry=shared,
                )
                for row in (0, 2, 8, 10):
                    tilt = shared.frames.tilt_rad(row)
                    bounds = [
                        term.shared_delay_error_bound_m(row, float(value), 60_676.0)
                        for value in altitudes(height) + tilt
                        if value <= math.pi / 2
                    ]
                    assert np.all(np.isfinite(bounds))
                    assert np.all(np.diff(bounds) < 0.0)
    _, shared = _ring_geometry()
    below = _ring_troposphere("niell", height_m=-400.0, shared_geometry=shared)
    close = math.radians(0.39) + shared.frames.tilt_rad(0)
    assert math.isinf(below.shared_delay_error_bound_m(0, close, 60_676.0))


@pytest.mark.parametrize("elevation_deg", [90.0, 80.0, 30.0, 10.0, 0.3])
def test_the_slant_column_bound_is_the_largest_error(elevation_deg: float) -> None:
    own_frames, shared = _ring_geometry()

    def term(**geometry: Any) -> IonosphereJones:
        return IonosphereJones(
            tec_model=ResolvedTecModel(10.0),
            antenna_positions_enu_m=_RINGS,
            shell_height_m=SHELL_M,
            rotation_measures_rad_m2=np.zeros(len(_RINGS)),
            minimum_elevation_deg=0.0,
            **geometry,
        )

    own, reference = term(local_frames=own_frames), term(shared_geometry=shared)
    batch = _circle(elevation_deg)
    for row in range(len(_RINGS)):
        exact = np.abs(
            own.slant_tec_tecu(row, batch) - reference.slant_tec_tecu(row, batch)
        )
        bound = reference.shared_slant_error_bound_tecu(row, batch)
        _assert_covers(exact, bound, 0.999 if elevation_deg < 90.0 else 0.0)


_DOCUMENT_CASES = [
    ("T", _T, "slant_delay_m", "slant delay"),
    ("Z", _Z, "slant_tec_tecu", "slant column"),
]


@pytest.mark.parametrize(("letter", "block", "field", "quantity"), _DOCUMENT_CASES)
def test_a_run_beyond_its_tolerance_is_refused(
    tmp_path: Path, letter: str, block: dict[str, Any], field: str, quantity: str
) -> None:
    """One array and sky, accepted or not by the tolerance alone."""
    _document(
        tmp_path / "loose", 5000.0, jones={letter: _shared(block, **{field: 1e3})}
    ).run(progress=False)
    strict = _document(
        tmp_path / "strict", 5000.0, jones={letter: _shared(block, **{field: 1e-7})}
    )
    with pytest.raises(InvalidJonesConfigError) as raised:
        strict.run(progress=False)
    text = str(raised.value)
    assert text.startswith(f"jones.{letter}.antenna_geometry: 'array_reference'")
    assert "Antenna 'ANT1' is 5000 m from it" in text
    assert f"its {quantity} can be off by" in text
    assert f"array_reference_tolerance.{field} accepts 1e-07" in text
    assert "Use 'per_antenna'" in text
    # The tolerance is per quantity, not a distance: no array is too large for it.
    _document(
        tmp_path / "own",
        5000.0,
        jones={letter: {**block, "antenna_geometry": "per_antenna"}},
    ).run(progress=False)


@pytest.mark.parametrize("frame", ["az_za", "ludwig3"])
def test_a_frame_beyond_its_tolerance_is_refused(tmp_path: Path, frame: str) -> None:
    def simulator(tolerance: float, **receptors: Any) -> Simulator:
        section = {
            **_FRAME,
            "frame": frame,
            "array_reference_tolerance": {"frame_angle_rad": tolerance},
        }
        return _document(tmp_path, 5000.0, receptors={**section, **receptors})

    simulator(0.5).run(progress=False)
    with pytest.raises(InvalidReceptorConfigError) as raised:
        simulator(1e-5).run(progress=False)
    text = str(raised.value)
    assert text.startswith("receptors.antenna_geometry: 'array_reference'")
    assert "Antenna 'ANT1' is 5000 m from it" in text
    assert "its feed angle can be off by" in text
    assert "array_reference_tolerance.frame_angle_rad accepts 1e-05 rad" in text
    assert "Use 'per_antenna'" in text


def test_the_delay_bound_reads_the_antennas_own_zenith_delay(tmp_path: Path) -> None:
    """Saastamoinen's delay depends on latitude, which the shared one ignores."""
    block = {
        "zenith_delay": {"kind": "saastamoinen", "wet_model": "saastamoinen"},
        "surface_meteorology": {
            "pressure_hpa": 1013.25,
            "temperature_k": 288.15,
            "relative_humidity_percent": 0.0,
            "saturation_vapour_pressure": "itu_r_p453_water",
            "temperature_lapse_rate_k_per_km": 6.5,
        },
        "geoid_undulation_m": 0.0,
        "mapping_function": "simple",
        "minimum_elevation_deg": 0.0,
    }
    terms = {}
    for name, section in (
        ("shared", _shared(block, slant_delay_m=1.0)),
        ("own", {**block, "antenna_geometry": "per_antenna"}),
    ):
        simulator = _document(tmp_path / name, 0.0, north_m=1.0e5, jones={"T": section})
        simulator.setup()
        terms[name] = simulator.jones_terms.term("T")
    batch, time = _circle(89.0), 60_676.0
    exact = 299_792_458.0 * np.abs(
        terms["own"].delay_s(1, batch, time) - terms["shared"].delay_s(1, batch, time)
    )
    bound = terms["shared"].shared_delay_error_bound_m(1, math.radians(89.0), time)
    _assert_covers(exact, bound, 0.999)
    zenith_delays = [
        float(term.zenith_hydrostatic_delay_m[1]) for term in terms.values()
    ]
    assert 1e-5 < abs(zenith_delays[0] - zenith_delays[1]) < 1e-3


def test_an_opacity_beyond_its_tolerance_is_refused(tmp_path: Path) -> None:
    opacity = {
        "model": "per_channel",
        "zenith_opacity": [0.1, 0.1, 0.1],
        "mapping_component": "hydrostatic",
    }
    block = _shared({**_T, "opacity": opacity}, slant_delay_m=1e3, slant_opacity=1e-9)
    simulator = _document(tmp_path, 900.0, jones={"T": block})
    with pytest.raises(InvalidJonesConfigError) as raised:
        simulator.run(progress=False)
    assert "its slant opacity can be off by" in str(raised.value)
    assert "array_reference_tolerance.slant_opacity accepts 1e-09" in str(raised.value)


def test_antennas_the_frame_does_not_rotate_have_no_error() -> None:
    """An equatorial antenna's feeds track the sky, however far away it is."""
    _, shared = _ring_geometry()
    entries = [_entry() for _ in _RINGS]
    entries[8] = _entry(mount_type="equatorial", rotated=False)
    for frame in ("az_za", "ludwig3"):
        term = ParallacticAngleJones(
            latitude_rad=math.radians(LATITUDE_DEG),
            frame=frame,
            antennas=entries,
            shared_geometry=shared,
        )
        batch = _circle(30.0)
        assert term.shared_angle_error_bound_rad(8, batch) == 0.0
        assert term.shared_angle_error_bound_rad(9, batch) > 1e-3


def test_a_refusal_names_the_antenna_with_the_largest_error() -> None:
    """So that one change of the tolerance serves every antenna at that time."""
    _, shared = _ring_geometry()
    text = shared.violation(
        0,
        lambda row: float(row),
        tolerance="slant_delay_m",
        quantity="slant delay",
        unit=" m",
        unbounded_where="",
        time_idx=3,
    )
    assert text is None  # Row 0 itself is within the tolerance.
    text = shared.violation(
        2,
        lambda row: float(row),
        tolerance="slant_delay_m",
        quantity="slant delay",
        unit=" m",
        unbounded_where="",
        time_idx=3,
    )
    assert text is not None
    assert "Antenna 'S15' is 100000 m from it" in text
    assert "time sample 3" in text and "off by 15 m" in text
    # Rounded up: the number a user copies into the document is enough.
    text = shared.violation(
        2,
        lambda row: 0.0010001,
        tolerance="slant_delay_m",
        quantity="slant delay",
        unit=" m",
        unbounded_where="",
        time_idx=3,
    )
    assert text is not None and "off by 0.00101 m" in text


def _far_ionosphere(
    position_enu_m: tuple[float, float, float], shell_m: float, geometry: str
) -> IonosphereJones:
    """The reference antenna and one other, under a uniform 10 TECU shell."""
    positions = np.array([(0.0, 0.0, 0.0), position_enu_m])
    site = {
        "latitude_deg": LATITUDE_DEG,
        "longitude_deg": LONGITUDE_DEG,
        "height_m": HEIGHT_M,
        "positions_enu_m": positions,
    }
    shared = SharedArrayGeometry.from_site(
        document_path="jones.Z",
        antenna_names=("ANT0", "ANT1"),
        tolerances={"slant_tec_tecu": 1e-3},
        **site,
    )
    return IonosphereJones(
        tec_model=ResolvedTecModel(10.0),
        antenna_positions_enu_m=positions,
        shell_height_m=shell_m,
        rotation_measures_rad_m2=np.zeros(2),
        minimum_elevation_deg=0.0,
        **(
            {"shared_geometry": shared}
            if geometry == "array_reference"
            else {"local_frames": AntennaLocalFrames.from_site(**site)}
        ),
    )


def _ray_crossings(
    origin: np.ndarray, direction: np.ndarray, shell_radius: float
) -> list[float]:
    """The secants of every crossing of the shell's sphere by the ray, in order.

    From the physical statement, not from the code: the antenna sees along the
    half-line ``p(t) = o + t s``, ``t > 0``, toward the source.  It meets the
    sphere ``|p| = S`` at the positive roots of
    ``t^2 + 2 t (o.s) + |o|^2 - S^2 = 0``, and the column through the thin shell
    at a crossing ``p`` is the vertical column times the secant of the angle
    between the ray and the sphere's normal there, ``|p| / |p.s|``.
    """
    along = float(origin @ direction)
    disc = along * along - float(origin @ origin) + shell_radius * shell_radius
    if disc <= 0.0:
        return []
    roots = (-along - math.sqrt(disc), -along + math.sqrt(disc))
    secants = []
    for t in roots:
        if t > 0.0:
            point = origin + t * direction
            secants.append(float(np.linalg.norm(point) / abs(point @ direction)))
    return secants


def _ray_column_error_tecu(
    position_enu_m: tuple[float, float, float], shell_m: float, batch: DirectionBatch
) -> np.ndarray:
    """``10 TECU |F_ref - F_own|`` per direction; ``inf`` unless one crossing each.

    A thin-shell column exists only for a ray that starts below the shell and
    crosses it once on the way out.
    """
    shell = EARTH_RADIUS_M + shell_m
    own = np.array(
        [position_enu_m[0], position_enu_m[1], EARTH_RADIUS_M + position_enu_m[2]]
    )
    reference = np.array([0.0, 0.0, EARTH_RADIUS_M])
    rays = np.stack((batch.dir_l, batch.dir_m, batch.dir_n), axis=-1)
    errors = []
    for ray in rays:
        ours, theirs = (
            _ray_crossings(reference, ray, shell),
            _ray_crossings(own, ray, shell),
        )
        below = float(np.linalg.norm(own)) < shell
        if len(ours) != 1 or len(theirs) != 1 or not below:
            errors.append(math.inf)
        else:
            errors.append(10.0 * abs(ours[0] - theirs[0]))
    return np.array(errors)


# (position, shell height): on the shell, 1 km and 150 km above it straight up,
# 131 km above it by an East offset, and a 350 km shell 3000 km away.
_ON_OR_ABOVE = [
    ((0.0, 0.0, 1.0e5), 1.0e5),
    ((20.0, 0.0, 1.01e5), 1.0e5),
    ((20.0, 0.0, 2.5e5), 1.0e5),
    ((1.3e6, 0.0, 0.0), 1.0e5),
    ((3.0e6, 0.0, 0.0), 3.5e5),
]


@pytest.mark.parametrize(("position_m", "shell_m"), _ON_OR_ABOVE)
@pytest.mark.parametrize("elevation_deg", [89.99, 89.0, 45.0, 5.0])
def test_an_antenna_on_or_above_the_shell_has_no_slant_column_bound(
    position_m: tuple[float, float, float], shell_m: float, elevation_deg: float
) -> None:
    """No ray from it crosses the shell once, so no direction has a bound."""
    from radiosim.backends import get_backend

    batch = _circle(elevation_deg)
    own = np.array([position_m[0], position_m[1], EARTH_RADIUS_M + position_m[2]])
    rays = np.stack((batch.dir_l, batch.dir_m, batch.dir_n), axis=-1)
    counts = {len(_ray_crossings(own, ray, EARTH_RADIUS_M + shell_m)) for ray in rays}
    # Twice or never from outside; once only for a downward ray from on it.
    assert counts <= ({0, 1, 2} if position_m[2] == shell_m else {0, 2})
    assert np.isinf(_ray_column_error_tecu(position_m, shell_m, batch)).all()
    term = _far_ionosphere(position_m, shell_m, "array_reference")
    assert term.shared_slant_error_bound_tecu(0, batch) == 0.0
    assert term.shared_slant_error_bound_tecu(1, batch) == math.inf
    with pytest.raises(InvalidJonesConfigError) as raised:
        term.compute_jones_batch(
            antenna_idx=1,
            directions=batch,
            frequency_hz=1.5e8,
            freq_idx=0,
            time_mjd=60_676.0,
            time_idx=0,
            backend=get_backend("numpy"),
            dtype=np.complex128,
        )
    text = str(raised.value)
    assert f"stands on or above the ionosphere's shell ({shell_m / 1e3:.6g} km)" in text
    assert "needs a ray that starts below the shell and crosses it once" in text
    assert "'per_antenna' refuses an antenna on or above the shell as well" in text
    assert "Use 'per_antenna'" not in text and "larger tolerance" not in text


@pytest.mark.parametrize("elevation_deg", [89.99, 45.0, 5.0, 0.5])
@pytest.mark.parametrize(
    "position_m", [(0.0, 0.0, 1.0e5 - 1.0), (20.0, 0.0, 99_000.0), (1.1e6, 0.0, 0.0)]
)
def test_an_antenna_just_below_the_shell_keeps_a_bound_that_covers_its_ray(
    position_m: tuple[float, float, float], elevation_deg: float
) -> None:
    """One metre under the shell, 1 km under it, and 95 km up by an East offset."""
    batch = _circle(elevation_deg)
    exact = _ray_column_error_tecu(position_m, 1.0e5, batch)
    assert np.isfinite(exact).all()
    term = _far_ionosphere(position_m, 1.0e5, "array_reference")
    bound = term.shared_slant_error_bound_tecu(1, batch)
    assert math.isfinite(bound)
    _assert_covers(exact, bound, 0.98)


@pytest.mark.parametrize(
    ("position_m", "shell_m", "az_rad", "exact_tecu"),
    [
        # Found by the row A8 repair 1 stress run; exact from the forward-ray
        # oracle in 50-digit arithmetic.
        (
            (-58.44106759714953, -21.563539033916925, 284585.3785450384),
            3.5e5,
            1.2170678296237445,
            3.4264901099400597895e-8,
        ),
        (
            (89.33856888198278, -5.7225707139793265, 42649.3753874572),
            1.0e5,
            4.7762447137321535,
            3.0386136042339074967e-8,
        ),
    ],
)
def test_the_slant_column_bound_is_rounded_up_past_the_float_factors(
    position_m: tuple[float, float, float],
    shell_m: float,
    az_rad: float,
    exact_tecu: float,
) -> None:
    """Near the zenith the bound is a small difference of two factors.

    Unrounded, it came out 3.8e-8 and 7.0e-9 below the exact error here.
    """
    alt = np.array([1.5706])
    az = np.array([az_rad])
    east, north, up = _vectors(alt, az).T
    batch = DirectionBatch.from_horizontal(
        alt_rad=alt,
        az_rad=az,
        dir_l=east,
        dir_m=north,
        dir_n=up,
        latitude_rad=math.radians(LATITUDE_DEG),
        local_sidereal_time_rad=0.0,
    )
    term = _far_ionosphere(position_m, shell_m, "array_reference")
    bound = term.shared_slant_error_bound_tecu(1, batch)
    assert exact_tecu <= bound <= exact_tecu * (1.0 + 1e-5)


def test_the_shell_height_divides_bounded_from_unbounded() -> None:
    """Straight up: a finite bound one metre under the shell, none at it."""
    batch = _circle(60.0)
    below = _far_ionosphere((0.0, 0.0, 1.0e5 - 1.0), 1.0e5, "array_reference")
    at = _far_ionosphere((0.0, 0.0, 1.0e5), 1.0e5, "array_reference")
    assert math.isfinite(below.shared_slant_error_bound_tecu(1, batch))
    assert at.shared_slant_error_bound_tecu(1, batch) == math.inf


def test_a_refusal_with_an_antenna_above_the_shell_names_it_not_per_antenna() -> None:
    """Three antennas: one beyond the tolerance below the shell, one above it.

    ``per_antenna`` refuses the antenna above the shell, so the refusal must not
    advise it, whichever antenna's bound exceeded the tolerance first.
    """
    positions = np.array([(0.0, 0.0, 0.0), (6.0e5, 0.0, 0.0), (0.0, 0.0, 1.01e5)])
    site = {
        "latitude_deg": LATITUDE_DEG,
        "longitude_deg": LONGITUDE_DEG,
        "height_m": HEIGHT_M,
        "positions_enu_m": positions,
    }
    term = IonosphereJones(
        tec_model=ResolvedTecModel(10.0),
        antenna_positions_enu_m=positions,
        shell_height_m=1.0e5,
        rotation_measures_rad_m2=np.zeros(3),
        minimum_elevation_deg=0.0,
        shared_geometry=SharedArrayGeometry.from_site(
            document_path="jones.Z",
            antenna_names=("ANT0", "ANT1", "ANT2"),
            tolerances={"slant_tec_tecu": 0.3},
            **site,
        ),
    )
    batch = _circle(60.0)
    assert 0.3 < term.shared_slant_error_bound_tecu(1, batch) < math.inf
    for asked in (1, 2):
        with pytest.raises(InvalidJonesConfigError) as raised:
            term.reject_shared_geometry(
                asked,
                batch,
                time_mjd=60_676.0,
                time_idx=0,
                slant_tecu=term.slant_tec_tecu(asked, batch),
            )
        text = str(raised.value)
        assert "Antenna 'ANT2'" in text and "has no bound" in text
        assert "Use 'per_antenna'" not in text and "larger tolerance" not in text


@pytest.mark.parametrize(
    ("east_m", "up_m", "refused"),
    [
        (1.13e6, 0.0, False),
        (1.14e6, 0.0, True),
        (0.0, 1.0e5, True),
        (0.0, 99_999.0, False),
    ],
)
def test_per_antenna_refuses_an_antenna_on_or_above_the_shell(
    east_m: float, up_m: float, refused: bool
) -> None:
    """A 100 km shell: East 1133.2 km with Up 0, or Up 100 km, is at its height."""
    if not refused:
        _far_ionosphere((east_m, 0.0, up_m), 1.0e5, "per_antenna")
        return
    with pytest.raises(ValueError, match=r"antenna rows \[1\] stand on or above"):
        _far_ionosphere((east_m, 0.0, up_m), 1.0e5, "per_antenna")


@pytest.mark.parametrize(
    ("east_m", "up_m", "refused"),
    [
        (1.13e6, 0.0, False),
        (1.14e6, 0.0, True),
        (0.0, 1.0e5, True),
        (0.0, 99_999.0, False),
    ],
)
def test_a_per_antenna_document_names_the_antenna_above_the_shell(
    tmp_path: Path, east_m: float, up_m: float, refused: bool
) -> None:
    """The same four positions, through a document."""
    block = {**_Z, "shell_height_km": 100.0, "antenna_geometry": "per_antenna"}
    height = math.hypot(east_m, EARTH_RADIUS_M + up_m) - EARTH_RADIUS_M
    assert (height >= 1.0e5) is refused
    simulator = _document(tmp_path, east_m, up_m=up_m, jones={"Z": block})
    if not refused:
        simulator.setup()
        return
    with pytest.raises(InvalidJonesConfigError) as raised:
        simulator.setup()
    text = str(raised.value)
    assert text.startswith("jones.Z.antenna_geometry: 'per_antenna'")
    assert f"'ANT1' at {height:.10g} m" in text
    assert "ionosphere's shell (100000 m)" in text


_CONSTANT_Z = {
    "tec": {"kind": "constant", "vertical_tec_tecu": 10.0},
    "shell_height_km": 100.0,
    "minimum_elevation_deg": 0.0,
}


@pytest.mark.parametrize(
    ("east_m", "up_m", "source_deg"),
    [
        # The row A8 verifier's run: 101 km up, a source 1 degree off the zenith.
        (20.0, 1.01e5, (89.0, 90.0)),
        (20.0, 1.0e5, (89.99, 90.0)),
        (1.3e6, 0.0, (80.0, 90.0)),
        (1.3e6, 0.0, (5.0, 90.0)),
    ],
)
def test_a_run_with_an_antenna_on_or_above_the_shell_is_refused(
    tmp_path: Path, east_m: float, up_m: float, source_deg: tuple[float, float]
) -> None:
    """Its column along the ray to the source is not a thin-shell column at all."""
    block = _shared(_CONSTANT_Z, slant_tec_tecu=0.01)
    with pytest.raises(InvalidJonesConfigError) as raised:
        _one_source_cube(
            tmp_path,
            source_deg=source_deg,
            east_m=east_m,
            up_m=up_m,
            jones={"Z": block},
        )
    text = str(raised.value)
    assert "Antenna 'ANT1'" in text
    assert "has no bound, because that antenna stands on or above" in text
    assert "Use 'per_antenna'" not in text


def test_an_error_that_is_not_a_number_is_not_within_a_tolerance() -> None:
    _, shared = _ring_geometry()
    good = _circle(30.0)

    def spoiled(name: str) -> Any:
        values = np.array(getattr(good, name), copy=True)
        values[7] = np.nan
        return values

    names = ("alt_rad", "az_rad", "dir_l", "dir_m", "dir_n")
    # A bare holder: a batch with a ``nan`` is what no caller should build.
    batch: Any = SimpleNamespace(
        n_dir=good.n_dir, **{name: spoiled(name) for name in names}
    )
    entries = [_entry() for _ in _RINGS]
    for frame in ("az_za", "ludwig3"):
        term = ParallacticAngleJones(
            latitude_rad=math.radians(LATITUDE_DEG),
            frame=frame,
            antennas=entries,
            shared_geometry=shared,
        )
        assert math.isnan(term.shared_angle_error_bound_rad(8, batch))
        with pytest.raises(InvalidReceptorConfigError, match="not a number"):
            term.reject_shared_geometry(8, batch, 0)
    troposphere = _ring_troposphere("simple", shared_geometry=shared)
    # The mapping function itself refuses a ``nan`` elevation.
    with pytest.raises(ValueError, match="alt_rad=nan"):
        troposphere.reject_shared_geometry(
            8, batch, freq_idx=0, frequency_hz=1.4e9, time_mjd=60_676.0, time_idx=0
        )
    ionosphere = _far_ionosphere((1.0e5, 0.0, 0.0), SHELL_M, "array_reference")
    column = np.full(good.n_dir, 10.0)
    column[7] = np.nan
    assert math.isnan(
        ionosphere.shared_slant_error_bound_tecu(1, good, slant_tecu=column)
    )


def test_the_delay_bound_reads_the_higher_end_of_the_elevations() -> None:
    """Where the own zenith delay is the smaller, the error peaks high in the sky."""
    own_frames, shared = _ring_geometry()
    rows = len(_RINGS)

    def term(zenith_m: float, **geometry: Any) -> TroposphereJones:
        return TroposphereJones(
            zenith_hydrostatic_delay_m=np.full(rows, zenith_m),
            zenith_wet_delay_m=np.zeros(rows),
            mapping_function="simple",
            latitude_deg=LATITUDE_DEG,
            orthometric_heights_m=np.zeros(rows),
            opacity=None,
            minimum_elevation_deg=0.0,
            **geometry,
        )

    own = term(1.5, local_frames=own_frames)
    reference = term(
        2.3, shared_geometry=shared, own_zenith_hydrostatic_delay_m=np.full(rows, 1.5)
    )
    batch, time = _circle(10.0), 60_676.0
    for row in range(rows):
        exact = 299_792_458.0 * np.abs(
            own.delay_s(row, batch, time) - reference.delay_s(row, batch, time)
        )
        bound = reference.shared_delay_error_bound_m(row, math.radians(10.0), time)
        _assert_covers(exact, bound, 0.999)


def test_the_slant_column_bound_covers_an_antenna_below_the_reference() -> None:
    """Deeper under the shell the own factor is the smaller near the horizon."""
    position = (1.0e3, 0.0, -3.0e3)
    own = _far_ionosphere(position, SHELL_M, "per_antenna")
    reference = _far_ionosphere(position, SHELL_M, "array_reference")
    for elevation_deg in (30.0, 10.0, 2.0):
        batch = _circle(elevation_deg)
        signed = own.slant_tec_tecu(1, batch) - reference.slant_tec_tecu(1, batch)
        # The excess above the reference alone would not cover the error.
        assert -signed.min() > 1.5 * max(signed.max(), 0.0)
        bound = reference.shared_slant_error_bound_tecu(1, batch)
        _assert_covers(np.abs(signed), bound, 0.999)


@pytest.mark.parametrize("value", [0.0, -1.0, math.inf, math.nan])
def test_a_shared_geometry_takes_only_a_positive_tolerance(value: float) -> None:
    _, shared = _ring_geometry()
    with pytest.raises(ValueError, match="tolerances must be positive"):
        SharedArrayGeometry(
            document_path="jones.Z",
            frames=shared.frames,
            antenna_names=shared.antenna_names,
            distances_m=shared.distances_m,
            tolerances={"slant_tec_tecu": value},
        )
