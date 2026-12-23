"""Point-source Q/U binned into a map are written in the pixel centre's basis.

A source's polarization angle is measured from North at its own position, a
map pixel's from North at the pixel centre. The expected values come from
``tests.support.great_circle``, a Rodrigues rotation of the polarization
direction that imports nothing from RadioSim.
"""

from __future__ import annotations

import astropy.units as u
import healpy as hp
import numpy as np
import pytest
from astropy.coordinates import SkyCoord

from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky import (
    HealpixData,
    SkyModel,
    create_from_arrays,
    materialize_healpix_model,
    prepare_sky_model,
)
from radiosim.core.sky.containers.constants import rayleigh_jeans_factor
from tests.support.great_circle import at_pixel_centre, moved_polarization

PRECISION = PrecisionConfig.double()
FREQUENCY = np.array([150e6])
LINEAR = 0.6 - 0.3j

# One source per named place; none shares a pixel with another at NSIDE 16.
PLACES = {
    "near_north_pole": (0.3, np.pi / 2 - 1e-3),
    "near_south_pole": (4.0, -np.pi / 2 + 1e-4),
    "north_pole": (2.0, np.pi / 2),
    "below_ra_wrap": (2 * np.pi - 1e-6, 0.95),
    "above_ra_wrap": (1e-6, -0.95),
    "mid_latitude": (1.0, 0.7),
    "equator": (3.0, 0.02),
}


def _sky(lon: np.ndarray, lat: np.ndarray) -> SkyModel:
    n = len(lon)
    return create_from_arrays(
        ra_rad=lon,
        dec_rad=lat,
        flux=np.ones(n),
        stokes_q=np.full(n, LINEAR.real),
        stokes_u=np.full(n, LINEAR.imag),
        stokes_v=np.full(n, 0.1),
        reference_frequency=FREQUENCY[0],
        precision=PRECISION,
    )


def _to_map(sky: SkyModel, route: str, nside: int, frame: str = "icrs") -> HealpixData:
    if route == "materialize":
        result = materialize_healpix_model(sky, nside=nside, frequencies=FREQUENCY)
    else:
        empty = SkyModel(
            healpix=HealpixData(
                maps=np.zeros((1, hp.nside2npix(nside))),
                nside=nside,
                frequencies=FREQUENCY,
                coordinate_frame=frame,
            ),
            reference_frequency=FREQUENCY[0],
            precision=PRECISION,
        )
        result = prepare_sky_model(
            [sky, empty], representation="healpix_map", mixed_model_policy="allow"
        )
    assert result.healpix is not None
    return result.healpix


def _linear_jy(healpix: HealpixData, pixels: np.ndarray) -> np.ndarray:
    assert healpix.q_maps is not None and healpix.u_maps is not None
    omega = 4 * np.pi / hp.nside2npix(healpix.nside)
    factor = rayleigh_jeans_factor(FREQUENCY[0], omega, dtype=np.float64)
    q = np.asarray(healpix.q_maps[0][pixels], dtype=np.float64)
    u = np.asarray(healpix.u_maps[0][pixels], dtype=np.float64)
    return (q + 1j * u) * factor


@pytest.mark.parametrize("route", ["materialize", "combine"])
@pytest.mark.parametrize("place", PLACES)
def test_polarization_is_carried_to_the_pixel_centre(route: str, place: str) -> None:
    lon, lat = (np.array([value]) for value in PLACES[place])
    nside = 16
    healpix = _to_map(_sky(lon, lat), route, nside)
    pixels = hp.ang2pix(nside, np.pi / 2 - lat, lon)
    expected = at_pixel_centre(np.array([LINEAR]), lon, lat, nside)
    # The default map dtype is at least float32.
    np.testing.assert_allclose(_linear_jy(healpix, pixels), expected, rtol=3e-7)


@pytest.mark.parametrize("route", ["materialize", "combine"])
def test_a_whole_sky_of_sources_is_transported(route: str) -> None:
    """One source in each of 3,000-odd pixels, and the old error is large."""
    nside = 32
    rng = np.random.default_rng(50)
    lon = rng.uniform(0.0, 2 * np.pi, 4000)
    lat = np.arcsin(rng.uniform(-1.0, 1.0, 4000))
    _, first = np.unique(hp.ang2pix(nside, np.pi / 2 - lat, lon), return_index=True)
    lon, lat = lon[first], lat[first]
    healpix = _to_map(_sky(lon, lat), route, nside)
    got = _linear_jy(healpix, hp.ang2pix(nside, np.pi / 2 - lat, lon))
    expected = at_pixel_centre(np.full(len(lon), LINEAR), lon, lat, nside)
    np.testing.assert_allclose(got, expected, rtol=3e-7)
    untransported = np.degrees(np.abs(np.angle(expected / LINEAR)) / 2)
    assert untransported.max() > 5.0


def test_a_galactic_map_gets_the_galactic_basis_of_its_pixel_centre() -> None:
    nside = 16
    coordinates = SkyCoord(
        l=[0.2, 250.0, 359.9999], b=[89.5, -40.0, 60.0], unit="deg", frame="galactic"
    )
    icrs = coordinates.icrs
    healpix = _to_map(
        _sky(icrs.ra.rad, icrs.dec.rad), "combine", nside, frame="galactic"
    )
    # A point along the polarization direction fixes its Galactic angle.
    endpoint = icrs.directional_offset_by(0.5 * np.angle(LINEAR) * u.rad, 1 * u.deg)
    angle = coordinates.position_angle(endpoint.galactic).rad
    lon, lat = coordinates.l.rad, coordinates.b.rad
    pixels = hp.ang2pix(nside, np.pi / 2 - lat, lon)
    theta, phi = hp.pix2ang(nside, pixels)
    expected = moved_polarization(
        abs(LINEAR) * np.exp(2j * angle), lon, lat, phi, np.pi / 2 - theta
    )
    np.testing.assert_allclose(_linear_jy(healpix, pixels), expected, rtol=3e-7)


def test_a_source_at_a_pixel_centre_is_not_rotated() -> None:
    nside = 8
    pixels = np.array([0, 3, 100, 767])
    theta, phi = hp.pix2ang(nside, pixels)
    healpix = _to_map(_sky(phi, np.pi / 2 - theta), "materialize", nside)
    np.testing.assert_allclose(_linear_jy(healpix, pixels), LINEAR, rtol=3e-7)
