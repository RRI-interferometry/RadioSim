"""Resolved site and antenna geometry, against exact references.

Positions: a 50-digit rotation (mpmath) of the dataset's own relative ECEF
vectors.  Site: the configured numbers themselves.  Neither reference calls
RadioSim's conversion or pyuvdata's.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import mpmath as mp
import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import EarthLocation

from radiosim.core.instrument_resolution import resolve_instrument_source
from radiosim.core.observation import get_location_and_time
from radiosim.io.instrument_config import (
    InstrumentConfig,
    InstrumentLocationConfig,
    KnownTelescopeSourceConfig,
    LayoutFileSourceConfig,
)

SITES = (
    (116.67, -26.70, 377.0),
    (21.4283, -30.72152, 1051.69),
    (-107.6184, 34.0784, 2115.0),
)


def _telescope(location: EarthLocation, positions: np.ndarray) -> SimpleNamespace:
    count = len(positions)
    return SimpleNamespace(
        name="Array",
        location=location,
        antenna_names=[f"A{index}" for index in range(count)],
        antenna_numbers=list(range(count)),
        antenna_positions=positions,
        antenna_diameters=None,
        mount_type=None,
    )


def _relative_ecef() -> np.ndarray:
    return np.random.default_rng(71).uniform(-3000.0, 3000.0, (50, 3))


def _staged(tmp_path: Path, location: EarthLocation, explicit=None):
    path = tmp_path / "array.uvfits"
    path.write_bytes(b"placeholder")
    return resolve_instrument_source(
        InstrumentConfig(
            source=LayoutFileSourceConfig(path=path, format="uvfits"),
            location=explicit,
        ),
        dataset_loader=lambda _path, _format: _telescope(location, _relative_ecef()),
        pyuvdata_version="3.2.1",
    )


def _exact_rotation(longitude_deg: float, latitude_deg: float) -> mp.matrix:
    lon, lat = mp.radians(mp.mpf(longitude_deg)), mp.radians(mp.mpf(latitude_deg))
    return mp.matrix(
        [
            [-mp.sin(lon), mp.cos(lon), 0],
            [-mp.sin(lat) * mp.cos(lon), -mp.sin(lat) * mp.sin(lon), mp.cos(lat)],
            [mp.cos(lat) * mp.cos(lon), mp.cos(lat) * mp.sin(lon), mp.sin(lat)],
        ]
    )


def _exact_enu(vectors: np.ndarray, longitude_deg: float, latitude_deg: float):
    rotation = _exact_rotation(longitude_deg, latitude_deg)
    return [rotation * mp.matrix([mp.mpf(float(v)) for v in row]) for row in vectors]


def _largest_error(actual: np.ndarray, exact: list) -> float:
    return max(
        float(abs(mp.mpf(float(actual[i, k])) - exact[i][k]))
        for i in range(len(exact))
        for k in range(3)
    )


@pytest.mark.parametrize("site", SITES)
def test_dataset_enu_keeps_the_precision_of_the_relative_vectors(
    tmp_path: Path, site: tuple[float, float, float]
) -> None:
    with mp.workdps(50):
        staged = _staged(tmp_path, EarthLocation.from_geodetic(*site))
        actual = np.array([item.position_enu_m for item in staged.antennas])
        exact = _exact_enu(
            _relative_ecef(),
            staged.location.longitude_deg,
            staged.location.latitude_deg,
        )
        # Through the absolute geocentric position this is 5e-10 m or more; the
        # float64 spacing at 3 km is 4.5e-13 m.
        assert _largest_error(actual, exact) < 3e-12


@pytest.mark.parametrize("site", SITES)
def test_an_explicit_site_is_the_origin_and_leaves_the_antennas_in_place(
    tmp_path: Path, site: tuple[float, float, float]
) -> None:
    embedded = EarthLocation.from_geodetic(*site)
    lon = embedded.lon.rad
    moved = EarthLocation.from_geocentric(
        embedded.x.to_value(u.m) - 0.5 * np.sin(lon),
        embedded.y.to_value(u.m) + 0.5 * np.cos(lon),
        embedded.z.to_value(u.m),
        unit=u.m,
    )
    explicit = InstrumentLocationConfig(
        longitude_deg=float(moved.lon.deg),
        latitude_deg=float(moved.lat.deg),
        height_m=float(moved.height.to_value(u.m)),
    )
    staged = _staged(tmp_path, embedded, explicit)
    actual = np.array([item.position_enu_m for item in staged.antennas])
    relative = _relative_ecef()

    # Every antenna moves 0.5 m west in the local frame, plus the tilt of the
    # frame: 0.5 m / 6.4e6 m over at most 5.2 km, below 1 mm.
    own = np.array(
        [item.position_enu_m for item in _staged(tmp_path, embedded).antennas]
    )
    np.testing.assert_allclose(actual - own, [[-0.5, 0.0, 0.0]] * 50, atol=1e-3)

    with mp.workdps(50):
        # Baselines are the same ECEF vectors, read along the explicit site's
        # own east, north and up.
        baselines = _exact_enu(
            relative[1:] - relative[0], explicit.longitude_deg, explicit.latitude_deg
        )
        assert _largest_error(actual[1:] - actual[0], baselines) < 5e-12


@pytest.mark.parametrize(
    ("longitude", "resolved_longitude"),
    [(21.4283, 21.4283), (190.25, -169.75), (-180.0, -180.0), (359.5, -0.5)],
)
@pytest.mark.parametrize(
    ("latitude", "height"),
    [(-30.72152, 1051.69), (34.0784, 2115.0), (0.0, 0.0), (-90.0, 2835.0)],
)
def test_the_configured_site_is_resolved_unchanged(
    tmp_path: Path,
    longitude: float,
    resolved_longitude: float,
    latitude: float,
    height: float,
) -> None:
    path = tmp_path / "layout.txt"
    path.write_text("Name Number E N U\nA0 0 0 0 0\n", encoding="utf-8")
    location = resolve_instrument_source(
        InstrumentConfig(
            source=LayoutFileSourceConfig(
                path=path, format="radiosim", telescope_name="Local"
            ),
            location=InstrumentLocationConfig(
                longitude_deg=longitude, latitude_deg=latitude, height_m=height
            ),
        )
    ).location

    # 190.25 - 360 and 359.5 - 360 are exact in float64.
    assert location.longitude_deg == resolved_longitude
    assert location.latitude_deg == latitude
    assert location.height_m == height
    # The observing site is built from the same numbers, so it is the same point.
    observed, _ = get_location_and_time(
        lat=location.latitude_deg,
        lon=location.longitude_deg,
        height=location.height_m,
        starttime="2025-01-01T00:00:00",
    )
    assert location.itrs_xyz_m == tuple(
        float(axis.to_value(u.m)) for axis in (observed.x, observed.y, observed.z)
    )


def test_the_default_observing_site_is_the_registry_hera() -> None:
    pyuvdata = pytest.importorskip("pyuvdata")
    registry = pyuvdata.Telescope.from_known_telescopes("HERA").location
    location, _ = get_location_and_time(starttime="2025-01-01T00:00:00")

    for axis in ("x", "y", "z"):
        assert getattr(location, axis).to_value(u.m) == pytest.approx(
            getattr(registry, axis).to_value(u.m), abs=1e-8
        )


def test_a_known_telescope_keeps_its_relative_vectors() -> None:
    location = EarthLocation.from_geodetic(*SITES[1])
    with mp.workdps(50):
        staged = resolve_instrument_source(
            InstrumentConfig(source=KnownTelescopeSourceConfig(name="Array")),
            known_telescope_loader=lambda _name: _telescope(location, _relative_ecef()),
            pyuvdata_version="3.2.1",
        )
        exact = _exact_enu(
            _relative_ecef(),
            staged.location.longitude_deg,
            staged.location.latitude_deg,
        )
        actual = np.array([item.position_enu_m for item in staged.antennas])
        assert _largest_error(actual, exact) < 3e-12
