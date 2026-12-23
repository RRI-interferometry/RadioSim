"""``fits_image``: its two routes, frames, polarization and resolution limit.

Rows 87 (owner decision D12) and 88 (D21) of the audit fix programme. Every
oracle here is independent of the loader: spherical trigonometry for basis
angles, closed-form or Gauss-Legendre pixel solid angles, astropy for sky
positions, ``reproject`` called directly for the bilinear control, and a
hand-written direct sum for visibilities.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import healpy as hp
import numpy as np
import pytest
from astropy.coordinates import ICRS, SkyCoord
from astropy.io import fits
from astropy.wcs import WCS

from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky.containers.constants import (
    brightness_temp_to_flux_density,
    rayleigh_jeans_kelvin_per_jansky,
)
from radiosim.core.sky.loaders._fits_geometry import (
    image_vertical_position_angle,
    pixel_solid_angles,
)
from radiosim.core.sky.loaders.fits import (
    RESOLUTION_LIMIT_STARTING_VALUES,
    load_fits_image,
)
from radiosim.core.sky.support.point_frames import frame_north_position_angle

pytest.importorskip("reproject")

P = PrecisionConfig.double()
FREQ = np.array([1.0e8])


# --------------------------------------------------------------------------- #
# Writers and oracles
# --------------------------------------------------------------------------- #


def _header(
    ctype: tuple[str, str],
    crval: tuple[float, float],
    cdelt: float,
    n: int,
    bunit: str,
    *,
    stokes: int = 0,
    pc: np.ndarray | None = None,
    extra: dict[str, Any] | None = None,
) -> fits.Header:
    naxis = 3 if stokes else 2
    w = WCS(naxis=naxis)
    w.wcs.ctype = [ctype[0], ctype[1]] + (["STOKES"] if stokes else [])
    w.wcs.crval = [crval[0], crval[1]] + ([1.0] if stokes else [])
    w.wcs.crpix = [n / 2 + 0.5, n / 2 + 0.5] + ([1.0] if stokes else [])
    w.wcs.cdelt = [-cdelt, cdelt] + ([1.0] if stokes else [])
    if pc is not None:
        full = np.eye(naxis)
        full[:2, :2] = pc
        w.wcs.pc = full
    header = w.to_header()
    header["BUNIT"] = bunit
    for key, value in (extra or {}).items():
        header[key] = value
    return header


def _write(tmp_path: Path, name: str, data: np.ndarray, header: fits.Header) -> str:
    path = tmp_path / name
    fits.PrimaryHDU(data=data, header=header).writeto(path, overwrite=True)
    return str(path)


def _iqu(n: int, chi_deg: float, p: float = 0.5) -> np.ndarray:
    chi = math.radians(chi_deg)
    data = np.zeros((3, n, n))
    data[0] = 1.0
    data[1] = p * math.cos(2 * chi)
    data[2] = p * math.sin(2 * chi)
    return data


def _north_pole_pa(
    ra: np.ndarray, dec: np.ndarray, pole_ra: float, pole_dec: float
) -> np.ndarray:
    """Position angle (N through E) of the great circle towards a pole.

    Spherical trigonometry: the direction from (ra, dec) towards the point
    (pole_ra, pole_dec). For a frame whose pole that is, this is the local
    North of the frame.
    """
    dra = pole_ra - ra
    return np.arctan2(
        np.cos(pole_dec) * np.sin(dra),
        np.sin(pole_dec) * np.cos(dec) - np.cos(pole_dec) * np.sin(dec) * np.cos(dra),
    )


def _galactic_pole_icrs() -> tuple[float, float]:
    pole = SkyCoord(l=0.0, b=90.0, unit="deg", frame="galactic").icrs
    return float(pole.ra.rad), float(pole.dec.rad)


def _wrap(angle: np.ndarray) -> np.ndarray:
    """Wrap a polarization angle difference into [-pi/2, pi/2)."""
    return (np.asarray(angle) + np.pi / 2) % np.pi - np.pi / 2


def _sin_pixel_areas(cdelt_deg: float, n: int) -> np.ndarray:
    """Exact SIN pixel solid angles (reference pixel at the image centre).

    The orthographic area element ``dx dy / sqrt(1 - x^2 - y^2)`` integrates
    in x to ``arcsin(x / sqrt(1 - y^2))``; the y-integral is 40-point
    Gauss-Legendre.
    """
    c = math.radians(cdelt_deg)
    centre = (n - 1) / 2
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float64)
    x1 = c * (xx - centre - 0.5)
    x2 = x1 + c
    y1 = c * (yy - centre - 0.5)
    y2 = y1 + c
    nodes, weights = np.polynomial.legendre.leggauss(40)
    total = np.zeros((n, n))
    for node, weight in zip(nodes, weights, strict=True):
        y = 0.5 * (y1 + y2) + 0.5 * (y2 - y1) * node
        a = np.sqrt(1.0 - y * y)
        total += 0.5 * (y2 - y1) * weight * (np.arcsin(x2 / a) - np.arcsin(x1 / a))
    return total


def _kelvin_to_jy(t: np.ndarray, nside: int) -> np.ndarray:
    return brightness_temp_to_flux_density(
        np.asarray(t, dtype=np.float64), float(FREQ[0]), hp.nside2pixarea(nside)
    )


# --------------------------------------------------------------------------- #
# Row 87: frames and linear polarization
# --------------------------------------------------------------------------- #


GAL_CENTRE = (60.0, 30.0)  # the audit's 76 deg case


@pytest.fixture
def galactic_iqu(tmp_path: Path) -> str:
    n = 48
    header = _header(("GLON-CAR", "GLAT-CAR"), GAL_CENTRE, 0.25, n, "K", stokes=3)
    return _write(tmp_path, "gal.fits", _iqu(n, 20.0), header)


@pytest.mark.parametrize("resampling", ["interpolate", "flux_conserving"])
def test_galactic_qu_rotated_into_icrs_at_each_pixel(
    galactic_iqu: str, resampling: str
) -> None:
    """The parent stored chi = 20 deg in the ICRS basis; the true angle there
    is 20 deg plus the position angle of Galactic North, 76.35 deg off at
    (l, b) = (60, 30)."""
    sky = load_fits_image(
        galactic_iqu,
        representation="healpix_map",
        nside=64,
        resampling=resampling,
        resolution_limit=0.2,
        output_frame="icrs",
        polarization_reference="frame_north",
        frequencies=FREQ,
        precision=P,
    )
    hpx = sky.healpix
    assert hpx is not None and hpx.coordinate_frame == "icrs"
    assert hpx.tangent_polarization_frame is not None
    assert hpx.tangent_polarization_frame.coordinate_frame == "icrs"
    q = np.asarray(hpx.q_maps[0])
    u = np.asarray(hpx.u_maps[0])
    pixels = np.flatnonzero(np.hypot(q, u) > 1e-6)
    assert pixels.size > 50
    ra, dec = hp.pix2ang(64, pixels, lonlat=True)
    pole_ra, pole_dec = _galactic_pole_icrs()
    expected = math.radians(20.0) + _north_pole_pa(
        np.deg2rad(ra), np.deg2rad(dec), pole_ra, pole_dec
    )
    stored = 0.5 * np.arctan2(u[pixels], q[pixels])
    np.testing.assert_allclose(_wrap(stored - expected), 0.0, atol=1e-10)
    # The polarized intensity is unchanged by the rotation.
    np.testing.assert_allclose(
        np.hypot(q[pixels], u[pixels]) / np.asarray(hpx.maps[0])[pixels],
        0.5,
        rtol=1e-12,
    )


def test_galactic_output_frame_keeps_the_galactic_basis(galactic_iqu: str) -> None:
    sky = load_fits_image(
        galactic_iqu,
        representation="healpix_map",
        nside=64,
        resampling="interpolate",
        resolution_limit=0.2,
        output_frame="galactic",
        polarization_reference="frame_north",
        frequencies=FREQ,
        precision=P,
    )
    hpx = sky.healpix
    assert hpx is not None and hpx.coordinate_frame == "galactic"
    assert hpx.tangent_polarization_frame is not None
    assert hpx.tangent_polarization_frame.coordinate_frame == "galactic"
    q = np.asarray(hpx.q_maps[0])
    u = np.asarray(hpx.u_maps[0])
    pixels = np.flatnonzero(np.hypot(q, u) > 1e-6)
    np.testing.assert_allclose(
        0.5 * np.arctan2(u[pixels], q[pixels]), math.radians(20.0), atol=1e-13
    )
    # 'native' is the same Galactic map.
    native = load_fits_image(
        galactic_iqu,
        representation="healpix_map",
        nside=64,
        resampling="interpolate",
        resolution_limit=0.2,
        output_frame="native",
        polarization_reference="frame_north",
        frequencies=FREQ,
        precision=P,
    )
    assert native.healpix is not None
    np.testing.assert_array_equal(native.healpix.q_maps, hpx.q_maps)


def test_point_route_rotates_galactic_qu_at_each_source(galactic_iqu: str) -> None:
    sky = load_fits_image(
        galactic_iqu,
        representation="point_sources",
        polarization_reference="frame_north",
        frequencies=FREQ,
        precision=P,
    )
    point = sky.point
    assert point is not None and point.ra_rad.size == 48 * 48
    pole_ra, pole_dec = _galactic_pole_icrs()
    expected = math.radians(20.0) + _north_pole_pa(
        point.ra_rad, point.dec_rad, pole_ra, pole_dec
    )
    stored = 0.5 * np.arctan2(point.stokes_u, point.stokes_q)
    np.testing.assert_allclose(_wrap(stored - expected), 0.0, atol=1e-10)
    # Positions are the pixel centres, transformed to ICRS by astropy.
    w = WCS(fits.getheader(galactic_iqu)).celestial
    yy, xx = np.mgrid[0:48, 0:48]
    world = w.pixel_to_world(xx.ravel(), yy.ravel()).icrs
    np.testing.assert_allclose(point.ra_rad, world.ra.rad, rtol=0, atol=1e-13)
    np.testing.assert_allclose(point.dec_rad, world.dec.rad, rtol=0, atol=1e-13)


@pytest.mark.parametrize(
    "radesys, equinox",
    [("FK5", 2000.0), ("FK4", 1950.0)],
)
def test_fk_frames_rotate_by_the_frame_north_angle(
    tmp_path: Path, radesys: str, equinox: float
) -> None:
    n = 24
    header = _header(
        ("RA---SIN", "DEC--SIN"),
        (150.0, 40.0),
        0.5,
        n,
        "K",
        stokes=3,
        extra={"RADESYS": radesys, "EQUINOX": equinox},
    )
    path = _write(tmp_path, f"{radesys}.fits", _iqu(n, 35.0), header)
    sky = load_fits_image(
        path,
        representation="point_sources",
        polarization_reference="frame_north",
        frequencies=FREQ,
        precision=P,
    )
    point = sky.point
    assert point is not None
    # Oracle: the FITS frame's North at each source, as the fourth-order
    # central difference of astropy's transform of the frame latitude
    # (steps of 1e-3 deg), projected on the ICRS North/East basis.
    w = WCS(header).celestial
    yy, xx = np.mgrid[0:n, 0:n]
    lon, lat = w.wcs_pix2world(xx.ravel(), yy.ravel(), 0)
    frame = w.pixel_to_world(0, 0).frame.replicate_without_data()
    h = 1e-3

    def icrs_vector(dlat: float) -> np.ndarray:
        c = SkyCoord(lon, lat + dlat, unit="deg", frame=frame).icrs
        return np.asarray(c.cartesian.xyz.value).T

    d = (
        -icrs_vector(2 * h)
        + 8 * icrs_vector(h)
        - 8 * icrs_vector(-h)
        + icrs_vector(-2 * h)
    ) / (12 * h)
    here = SkyCoord(lon, lat, unit="deg", frame=frame).icrs
    ra, dec = here.ra.rad, here.dec.rad
    east = np.stack([-np.sin(ra), np.cos(ra), np.zeros_like(ra)], -1)
    north = np.stack(
        [-np.sin(dec) * np.cos(ra), -np.sin(dec) * np.sin(ra), np.cos(dec)], -1
    )
    pa = np.arctan2(np.sum(d * east, -1), np.sum(d * north, -1))
    expected = math.radians(35.0) + pa
    stored = 0.5 * np.arctan2(point.stokes_u, point.stokes_q)
    np.testing.assert_allclose(_wrap(stored - expected), 0.0, atol=1e-10)
    if radesys == "FK4":
        # B1950 North is turned by the precession since 1950: far from zero.
        assert np.min(np.abs(pa)) > 1e-3


def test_icrs_control_is_the_plain_bilinear_reprojection(tmp_path: Path) -> None:
    """An RA/Dec ICRS image under ``interpolate`` is exactly reproject's
    bilinear sample of each plane (the parent's behaviour, unchanged)."""
    from reproject import reproject_to_healpix

    n = 32
    header = _header(("RA---SIN", "DEC--SIN"), (30.0, -30.0), 1.0, n, "K", stokes=3)
    data = _iqu(n, 10.0)
    rng = np.random.default_rng(3)
    data = data * (1.0 + 0.1 * rng.standard_normal((3, n, n)))
    path = _write(tmp_path, "icrs.fits", data, header)
    sky = load_fits_image(
        path,
        representation="healpix_map",
        nside=16,
        resampling="interpolate",
        resolution_limit=0.2,
        polarization_reference="frame_north",
        frequencies=FREQ,
        precision=P,
    )
    w = WCS(header).celestial
    for index, maps in enumerate(
        (sky.healpix.maps, sky.healpix.q_maps, sky.healpix.u_maps)
    ):
        expected, _ = reproject_to_healpix(
            (data[index], w), "icrs", nside=16, order="bilinear"
        )
        expected = np.where(np.isfinite(expected), expected, 0.0)
        np.testing.assert_array_equal(np.asarray(maps[0]), expected)


def test_polarized_image_in_a_frame_without_exact_rotation_is_refused(
    tmp_path: Path,
) -> None:
    """ITRS (TLON/TLAT) has no matrix-chain transform to ICRS."""
    n = 16
    extra = {"DATE-OBS": "2025-01-01T00:00:00"}
    header = _header(
        ("TLON-CAR", "TLAT-CAR"), (20.0, -30.0), 1.0, n, "K", stokes=3, extra=extra
    )
    path = _write(tmp_path, "itrs.fits", _iqu(n, 10.0), header)
    with pytest.raises(ValueError, match="no exact rotation|not a chain"):
        load_fits_image(
            path,
            representation="healpix_map",
            nside=16,
            resampling="interpolate",
            resolution_limit=0.1,
            output_frame="icrs",
            polarization_reference="frame_north",
            frequencies=FREQ,
            precision=P,
        )
    with pytest.raises(ValueError, match="no exact rotation|not a chain"):
        load_fits_image(
            path,
            representation="point_sources",
            polarization_reference="frame_north",
            frequencies=FREQ,
            precision=P,
        )
    # The same image unpolarized loads: positions transform exactly.
    unpolarized = _write(tmp_path, "itrs_i.fits", _iqu(n, 10.0, p=0.0), header)
    sky = load_fits_image(
        unpolarized,
        representation="point_sources",
        frequencies=FREQ,
        precision=P,
    )
    assert sky.point is not None and sky.point.ra_rad.size == n * n


def test_output_frame_is_required_for_a_non_icrs_image(galactic_iqu: str) -> None:
    with pytest.raises(ValueError, match="output_frame is required"):
        load_fits_image(
            galactic_iqu,
            representation="healpix_map",
            nside=64,
            resampling="interpolate",
            resolution_limit=0.2,
            polarization_reference="frame_north",
            frequencies=FREQ,
            precision=P,
        )


def test_output_frame_native_is_refused_for_an_fk5_image(tmp_path: Path) -> None:
    header = _header(
        ("RA---SIN", "DEC--SIN"),
        (10.0, 10.0),
        1.0,
        8,
        "K",
        extra={"RADESYS": "FK5", "EQUINOX": 2000.0},
    )
    path = _write(tmp_path, "fk5.fits", np.ones((8, 8)), header)
    with pytest.raises(ValueError, match="native.*ICRS or Galactic"):
        load_fits_image(
            path,
            representation="healpix_map",
            nside=16,
            resampling="interpolate",
            resolution_limit=0.1,
            output_frame="native",
            frequencies=FREQ,
            precision=P,
        )


def test_polarization_reference_is_required_and_refused_when_unpolarized(
    galactic_iqu: str, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="polarization_reference is required"):
        load_fits_image(
            galactic_iqu,
            representation="point_sources",
            frequencies=FREQ,
            precision=P,
        )
    header = _header(("RA---SIN", "DEC--SIN"), (10.0, 10.0), 1.0, 8, "K")
    path = _write(tmp_path, "i.fits", np.ones((8, 8)), header)
    with pytest.raises(ValueError, match="no linear polarization"):
        load_fits_image(
            path,
            representation="point_sources",
            polarization_reference="frame_north",
            frequencies=FREQ,
            precision=P,
        )


def _tan_vertical_pa(header: fits.Header, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Closed-form PA of the +y axis of an ICRS TAN image (no LONPOLE change).

    The gnomonic point of intermediate coordinates (xi east, eta north, in
    radians) is ``normalize(P + xi E0 + eta N0)`` with ``P, E0, N0`` the
    reference direction and its East/North; the derivative along +y is
    ``a E0 + b N0`` minus its radial part, (a, b) the intermediate step of
    one pixel along y.
    """
    ra0, dec0 = math.radians(header["CRVAL1"]), math.radians(header["CRVAL2"])
    p = np.array(
        [math.cos(dec0) * math.cos(ra0), math.cos(dec0) * math.sin(ra0), math.sin(dec0)]
    )
    e0 = np.array([-math.sin(ra0), math.cos(ra0), 0.0])
    n0 = np.cross(p, e0)
    pc = np.array(
        [
            [header.get("PC1_1", 1.0), header.get("PC1_2", 0.0)],
            [header.get("PC2_1", 0.0), header.get("PC2_2", 1.0)],
        ]
    )
    cdelt = np.radians([header["CDELT1"], header["CDELT2"]])
    offset = np.stack([x + 1 - header["CRPIX1"], y + 1 - header["CRPIX2"]])
    inter = cdelt[:, None] * (pc @ offset)  # FITS: CDELT after PC
    # Intermediate x (CDELT1 sign included) grows to the East.
    xi, eta = inter[0], inter[1]
    a, b = cdelt * (pc @ np.array([0.0, 1.0]))
    r = p[None] + xi[:, None] * e0[None] + eta[:, None] * n0[None]
    r /= np.linalg.norm(r, axis=1)[:, None]
    t = a * e0[None] + b * n0[None]
    lon = np.arctan2(r[:, 1], r[:, 0])
    lat = np.arcsin(r[:, 2])
    east = np.stack([-np.sin(lon), np.cos(lon), np.zeros_like(lon)], -1)
    north = np.stack(
        [-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)], -1
    )
    return np.arctan2(np.sum(t * east, -1), np.sum(t * north, -1))


def test_image_vertical_angle_matches_the_gnomonic_closed_form() -> None:
    theta = math.radians(25.0)
    pc = np.array(
        [[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]]
    )
    header = _header(("RA---TAN", "DEC--TAN"), (80.0, -50.0), 0.5, 64, "K", pc=pc)
    w = WCS(header).celestial
    x = np.array([31.5, 0.0, 63.0, 10.0, 50.0])
    y = np.array([31.5, 0.0, 63.0, 55.0, 3.0])
    measured = image_vertical_position_angle(w, x, y)
    np.testing.assert_allclose(
        _wrap(measured - _tan_vertical_pa(header, x, y)), 0.0, atol=1e-10
    )


def test_image_vertical_reference_rotates_by_the_image_axis(tmp_path: Path) -> None:
    theta = math.radians(25.0)
    pc = np.array(
        [[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]]
    )
    n = 32
    header = _header(
        ("RA---TAN", "DEC--TAN"), (80.0, -50.0), 0.5, n, "K", stokes=3, pc=pc
    )
    path = _write(tmp_path, "rot.fits", _iqu(n, 15.0), header)
    sky = load_fits_image(
        path,
        representation="point_sources",
        polarization_reference="image_vertical",
        frequencies=FREQ,
        precision=P,
    )
    point = sky.point
    assert point is not None
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float64)
    expected = math.radians(15.0) + _tan_vertical_pa(header, xx.ravel(), yy.ravel())
    stored = 0.5 * np.arctan2(point.stokes_u, point.stokes_q)
    np.testing.assert_allclose(_wrap(stored - expected), 0.0, atol=1e-10)
    # frame_north on the same image leaves the angle at 15 deg.
    north = load_fits_image(
        path,
        representation="point_sources",
        polarization_reference="frame_north",
        frequencies=FREQ,
        precision=P,
    ).point
    np.testing.assert_allclose(
        0.5 * np.arctan2(north.stokes_u, north.stokes_q), math.radians(15.0), atol=1e-14
    )


def test_north_through_west_image_is_converted_before_the_rotation(
    galactic_iqu: str, tmp_path: Path
) -> None:
    """A COSMO-sense image (U negated) declared north_through_west loads as
    the IAU image does; negating U after the rotation would leave a 4x angle
    error."""
    data = fits.getdata(galactic_iqu)
    cosmo = data.copy()
    cosmo[2] = -cosmo[2]
    path = _write(tmp_path, "cosmo.fits", cosmo, fits.getheader(galactic_iqu))
    common = {
        "representation": "point_sources",
        "polarization_reference": "frame_north",
        "frequencies": FREQ,
        "precision": P,
    }
    iau = load_fits_image(galactic_iqu, **common).point
    west = load_fits_image(
        path, polarization_position_angle="north_through_west", **common
    ).point
    np.testing.assert_array_equal(west.stokes_q, iau.stokes_q)
    np.testing.assert_array_equal(west.stokes_u, iau.stokes_u)


def test_frame_north_angle_at_healpix_centres_near_the_poles() -> None:
    """Galactic North in the ICRS basis, at HEALPix pixel centres within a
    few degrees of the ICRS and the Galactic poles."""
    nside = 256
    pole_ra, pole_dec = _galactic_pole_icrs()
    gal_pole = SkyCoord(ra=pole_ra, dec=pole_dec, unit="rad", frame="icrs")
    pixels = np.concatenate(
        [
            hp.query_disc(nside, hp.ang2vec(0.0, 90.0, lonlat=True), math.radians(2.0)),
            hp.query_disc(
                nside,
                hp.ang2vec(gal_pole.ra.deg, gal_pole.dec.deg, lonlat=True),
                math.radians(2.0),
            ),
        ]
    )
    ra, dec = hp.pix2ang(nside, pixels, lonlat=True)
    icrs = SkyCoord(ra, dec, unit="deg", frame=ICRS())
    galactic = icrs.galactic
    angle, reason = frame_north_position_angle(
        galactic.frame, np.deg2rad(ra), np.deg2rad(dec)
    )
    assert reason is None and angle is not None
    expected = _north_pole_pa(np.deg2rad(ra), np.deg2rad(dec), pole_ra, pole_dec)
    # The angle towards a nearby pole is ill conditioned: allow rounding
    # scaled by the inverse distance to it.
    distance = icrs.separation(gal_pole).rad
    tolerance = 1e-13 / np.minimum(distance, np.cos(np.deg2rad(dec)) + 1e-300)
    error = np.abs(_wrap(np.mod(angle - expected + np.pi, 2 * np.pi) - np.pi))
    assert np.all(error <= np.maximum(tolerance, 1e-12))


def test_provenance_note_reads_the_wcs_frame(galactic_iqu: str) -> None:
    """The parent wrote 'source frame ICRS' for a Galactic image (RADESYS
    absent)."""
    sky = load_fits_image(
        galactic_iqu,
        representation="point_sources",
        polarization_reference="frame_north",
        frequencies=FREQ,
        precision=P,
    )
    notes = sky.provenance.notes
    assert notes is not None
    assert "source frame galactic" in notes
    assert "polarization_reference=frame_north" in notes


# --------------------------------------------------------------------------- #
# Row 88: routes, statements, resolution limit, solid angles
# --------------------------------------------------------------------------- #


def _compact_image(tmp_path: Path, *, offset_pixels: float = 0.0) -> tuple[str, float]:
    """A 2 arcmin Jy/beam Gaussian of 1 Jy, centred on a nside-128 pixel."""
    beam = 2.0 / 60.0
    centre_ra, centre_dec = hp.pix2ang(
        128, hp.ang2pix(128, 45.0, -30.0, lonlat=True), lonlat=True
    )
    width = math.degrees(hp.nside2resol(128))
    centre_ra = float(centre_ra) + offset_pixels * width / math.cos(
        math.radians(centre_dec)
    )
    n = 128
    cdelt = beam / 5
    header = _header(
        ("RA---SIN", "DEC--SIN"),
        (centre_ra, float(centre_dec)),
        cdelt,
        n,
        "Jy/beam",
        extra={"BMAJ": beam, "BMIN": beam, "BPA": 0.0},
    )
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float64)
    sigma = (beam / cdelt) / math.sqrt(8 * math.log(2))
    data = np.exp(-0.5 * ((xx - (n - 1) / 2) ** 2 + (yy - (n - 1) / 2) ** 2) / sigma**2)
    path = _write(tmp_path, f"compact_{offset_pixels}.fits", data, header)
    beam_sr = math.pi * math.radians(beam) ** 2 / (4 * math.log(2))
    true_flux = float(np.sum(data / beam_sr * _sin_pixel_areas(cdelt, n)))
    return path, true_flux


@pytest.mark.parametrize("resampling", ["interpolate", "flux_conserving"])
def test_resolution_limit_refuses_a_compact_image_under_both_methods(
    tmp_path: Path, resampling: str
) -> None:
    path, _ = _compact_image(tmp_path)
    limit = RESOLUTION_LIMIT_STARTING_VALUES[resampling]
    with pytest.raises(ValueError) as error:
        load_fits_image(
            path,
            representation="healpix_map",
            nside=128,
            resampling=resampling,
            beam_convolved=True,
            frequencies=FREQ,
            precision=P,
        )
    message = str(error.value)
    # The smallest power-of-two NSIDE whose pixel width is BMIN / limit.
    bmin = math.radians(2.0 / 60.0)
    passing = 1
    while bmin / math.sqrt(hp.nside2pixarea(passing)) < limit:
        passing *= 2
    assert f"nside {passing} would pass" in message
    gib = 12 * passing**2 * 8 / 2**30
    assert f"{gib:.4g} GiB" in message
    assert "representation: point_sources" in message
    assert f"resolution_limit is {limit:g}" in message


def test_the_named_nside_passes(tmp_path: Path) -> None:
    beam = 8.0
    n = 32
    header = _header(
        ("RA---SIN", "DEC--SIN"),
        (10.0, 10.0),
        2.0,
        n,
        "Jy/beam",
        extra={"BMAJ": beam, "BMIN": beam},
    )
    path = _write(tmp_path, "wide.fits", np.ones((n, n)), header)
    common = {
        "representation": "healpix_map",
        "resampling": "interpolate",
        "beam_convolved": True,
        "frequencies": FREQ,
        "precision": P,
    }
    with pytest.raises(ValueError, match=r"nside (\d+) would pass") as error:
        load_fits_image(path, nside=4, **common)
    passing = int(str(error.value).split("nside ")[2].split(" ")[0])
    sky = load_fits_image(path, nside=passing, **common)
    assert sky.healpix is not None and sky.healpix.nside == passing
    limit = RESOLUTION_LIMIT_STARTING_VALUES["interpolate"]
    assert f"resolution_limit={limit:g}" in sky.provenance.notes
    with pytest.raises(ValueError, match="would pass"):
        load_fits_image(path, nside=passing // 2, **common)


@pytest.mark.parametrize("offset", [0.0, 0.25, 0.5])
def test_flux_conserving_conserves_compact_flux(tmp_path: Path, offset: float) -> None:
    """The parent recovered 157.67 Jy on a pixel centre and 2e-53 Jy half a
    pixel away (interpolation at nside 128); the deposit keeps the image's flux,
    the brightness times each pixel's exact SIN solid angle."""
    path, true_flux = _compact_image(tmp_path, offset_pixels=offset)
    sky = load_fits_image(
        path,
        representation="healpix_map",
        nside=128,
        resampling="flux_conserving",
        resolution_limit=1e-3,
        beam_convolved=True,
        frequencies=FREQ,
        precision=P,
    )
    total = float(np.sum(_kelvin_to_jy(sky.healpix.maps[0], 128)))
    assert total == pytest.approx(true_flux, rel=1e-11)
    points = load_fits_image(
        path,
        representation="point_sources",
        beam_convolved=True,
        frequencies=FREQ,
        precision=P,
    )
    assert float(np.sum(points.point.flux)) == pytest.approx(true_flux, rel=1e-11)


def test_jy_beam_needs_the_beam_convolved_statement(tmp_path: Path) -> None:
    path, _ = _compact_image(tmp_path)
    common = {"representation": "point_sources", "frequencies": FREQ, "precision": P}
    with pytest.raises(ValueError, match="beam_convolved: true"):
        load_fits_image(path, **common)
    with pytest.raises(ValueError, match="must be true"):
        load_fits_image(path, beam_convolved=False, **common)
    header = _header(("RA---SIN", "DEC--SIN"), (10.0, 10.0), 1.0, 8, "Jy/sr")
    other = _write(tmp_path, "jysr.fits", np.ones((8, 8)), header)
    with pytest.raises(ValueError, match="applies only to a Jy/beam image"):
        load_fits_image(other, beam_convolved=True, **common)
    sky = load_fits_image(path, beam_convolved=True, **common)
    assert "beam_convolved=true" in sky.provenance.notes


def test_route_fields_are_required_and_refused(tmp_path: Path) -> None:
    header = _header(("RA---SIN", "DEC--SIN"), (10.0, 10.0), 1.0, 8, "K")
    path = _write(tmp_path, "k.fits", np.ones((8, 8)), header)
    with pytest.raises(ValueError, match="requires nside"):
        load_fits_image(
            path,
            representation="healpix_map",
            resampling="interpolate",
            frequencies=FREQ,
            precision=P,
        )
    with pytest.raises(ValueError, match="requires resampling"):
        load_fits_image(
            path, representation="healpix_map", nside=16, frequencies=FREQ, precision=P
        )
    with pytest.raises(ValueError, match="does not take nside, resampling"):
        load_fits_image(
            path,
            representation="point_sources",
            nside=16,
            resampling="interpolate",
            frequencies=FREQ,
            precision=P,
        )
    with pytest.raises(ValueError, match="representation must be one of"):
        load_fits_image(path, representation="pixels", frequencies=FREQ, precision=P)  # type: ignore[arg-type]


def test_jy_pixel_uses_each_pixels_solid_angle(tmp_path: Path) -> None:
    """Medium finding 47: a SIN Jy/pixel image of a uniform 1 Jy/sr sky. The
    parent divided by the reference pixel's area and recovered 1.0638 Jy/sr at
    20 deg and 1.1527 Jy/sr at 30 deg off the centre."""
    n, cdelt = 401, 0.2
    header = _header(("RA---SIN", "DEC--SIN"), (0.0, 0.0), cdelt, n, "Jy/pixel")
    areas = _sin_pixel_areas(cdelt, n)
    path = _write(tmp_path, "jypix.fits", areas.copy(), header)
    sky = load_fits_image(
        path,
        representation="healpix_map",
        nside=256,
        resampling="interpolate",
        resolution_limit=0.5,
        frequencies=FREQ,
        precision=P,
    )
    jy_per_sr = np.asarray(sky.healpix.maps[0]) / rayleigh_jeans_kelvin_per_jansky(
        float(FREQ[0]), 1.0, dtype=np.float64
    )
    for dec in (0.0, 20.0, 30.0):
        pix = hp.ang2pix(256, 0.0, dec, lonlat=True)
        assert jy_per_sr[pix] == pytest.approx(1.0, rel=1e-10)
    points = load_fits_image(
        path, representation="point_sources", frequencies=FREQ, precision=P
    )
    np.testing.assert_array_equal(np.sort(points.point.flux), np.sort(areas.ravel()))


def test_pixel_solid_angles_match_closed_forms() -> None:
    """Largest relative error measured: SIN 1.3e-11 (0.003 deg pixels),
    6e-12 (0.2 and 1 deg pixels, out to 60 deg); CAR 8e-13."""
    for n, cdelt in ((513, 0.003), (301, 0.2), (61, 1.0)):
        header = _header(("RA---SIN", "DEC--SIN"), (10.0, -30.0), cdelt, n, "K")
        w = WCS(header).celestial
        measured = pixel_solid_angles(w, (n, n))
        np.testing.assert_allclose(measured, _sin_pixel_areas(cdelt, n), rtol=5e-11)
    for cdelt in (1.0, 0.1):
        nlat = int(round(160 / cdelt))
        w = WCS(naxis=2)
        w.wcs.ctype = ["GLON-CAR", "GLAT-CAR"]
        w.wcs.crval = [0.0, 0.0]
        w.wcs.crpix = [10.5, (nlat + 1) / 2]
        w.wcs.cdelt = [-cdelt, cdelt]
        measured = pixel_solid_angles(w, (nlat, 20))
        lat_low = np.deg2rad((np.arange(nlat) - (nlat - 1) / 2 - 0.5) * cdelt)
        exact = np.deg2rad(cdelt) * (
            np.sin(lat_low + np.deg2rad(cdelt)) - np.sin(lat_low)
        )
        np.testing.assert_allclose(
            measured, np.repeat(exact[:, None], 20, 1), rtol=5e-12
        )


# --------------------------------------------------------------------------- #
# Row 88: the starting values of the resolution limit, against visibilities
# --------------------------------------------------------------------------- #


def _visibility_error(
    tmp_path: Path,
    *,
    resampling: str,
    ratio: float,
    position: tuple[float, float],
    nside: int = 256,
) -> float:
    """Largest |V_hpx - V_points| / S over baselines |b| <= 1 / BMIN.

    A Gaussian beam image (48 pixels per FWHM, 6 FWHM across) centred at
    ``position`` (ICRS degrees) is loaded on the HEALPix route and compared
    with its own pixels as point sources, by a direct sum written here.
    """
    beam = ratio * math.sqrt(hp.nside2pixarea(nside))
    beam_deg = math.degrees(beam)
    oversample = 48
    n = 6 * oversample
    ra0, dec0 = position
    header = _header(
        ("RA---SIN", "DEC--SIN"),
        (ra0, dec0),
        beam_deg / oversample,
        n,
        "Jy/sr",
        extra={"BMAJ": beam_deg, "BMIN": beam_deg},
    )
    w = WCS(header).celestial
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float64)
    lon, lat = w.wcs_pix2world(xx, yy, 0)
    s_img = np.stack(
        [
            np.cos(np.radians(lat)) * np.cos(np.radians(lon)),
            np.cos(np.radians(lat)) * np.sin(np.radians(lon)),
            np.sin(np.radians(lat)),
        ],
        -1,
    ).reshape(-1, 3)
    src = np.array(
        [
            math.cos(math.radians(dec0)) * math.cos(math.radians(ra0)),
            math.cos(math.radians(dec0)) * math.sin(math.radians(ra0)),
            math.sin(math.radians(dec0)),
        ]
    )
    sigma = beam / math.sqrt(8 * math.log(2))
    image = np.exp(-0.5 * (np.arccos(np.clip(s_img @ src, -1, 1)) / sigma) ** 2)
    image = image.reshape(n, n)
    path = _write(tmp_path, f"g_{resampling}_{ratio}_{ra0}_{dec0}.fits", image, header)
    sky = load_fits_image(
        path,
        representation="healpix_map",
        nside=nside,
        resampling=resampling,
        resolution_limit=ratio * 0.999,
        frequencies=FREQ,
        precision=P,
    )
    jy = _kelvin_to_jy(sky.healpix.maps[0], nside)
    nz = np.flatnonzero(jy)
    s_hpx = np.array(hp.pix2vec(nside, nz)).T
    areas = _sin_pixel_areas(beam_deg / oversample, n).ravel()
    flux_ref = image.ravel() * areas
    total = flux_ref.sum()
    east = np.cross([0.0, 0.0, 1.0], src)
    if np.linalg.norm(east) < 1e-12:  # at a pole any tangent pair will do
        east = np.array([0.0, 1.0, 0.0])
    east /= np.linalg.norm(east)
    north = np.cross(src, east)
    baselines = np.array(
        [
            m * (math.cos(t) * north + math.sin(t) * east)
            for m in np.linspace(0, 1 / beam, 21)[1:]
            for t in np.radians(np.arange(0, 180, 7.5))
        ]
    )

    def vis(s: np.ndarray, flux: np.ndarray) -> np.ndarray:
        return (flux[:, None] * np.exp(-2j * np.pi * ((s - src) @ baselines.T))).sum(0)

    return float(np.max(np.abs(vis(s_hpx, jy[nz]) - vis(s_img, flux_ref))) / total)


#: The positions where the measured error is largest: the HEALPix poles for
#: ``interpolate``, an equatorial base-pixel vertex for ``flux_conserving``;
#: polar-cap seams and an ordinary position complete the sample.
_LIMIT_POSITIONS = {
    "north pole": (0.0, 90.0),
    "south pole": (0.0, -90.0),
    "dec -89.9": (200.0, -89.9),
    "equator vertex": (0.0, 0.0),
    "polar-cap vertex": (0.0, 41.8103),
    "polar seam": (0.0, 80.0),
    "dec -20": (123.0, -20.0),
}


@pytest.mark.slow
@pytest.mark.parametrize("resampling", ["interpolate", "flux_conserving"])
@pytest.mark.parametrize("position", list(_LIMIT_POSITIONS))
def test_starting_limit_keeps_visibility_error_below_1e3(
    tmp_path: Path, resampling: str, position: str
) -> None:
    ratio = RESOLUTION_LIMIT_STARTING_VALUES[resampling]
    error = _visibility_error(
        tmp_path,
        resampling=resampling,
        ratio=ratio,
        position=_LIMIT_POSITIONS[position],
    )
    assert error < 1e-3


@pytest.mark.slow
def test_flux_conserving_deposit_has_no_seam_moire(tmp_path: Path) -> None:
    """Assigning each sub-pixel whole to one HEALPix pixel gave 2.0e-3 here
    (and up to 4.6e-3 at ratio 24), not falling with the ratio; the bilinear
    deposit gives 2.9e-4."""
    error = _visibility_error(
        tmp_path,
        resampling="flux_conserving",
        ratio=48.0,
        position=(0.0, 80.0),
        nside=1024,
    )
    assert error < 6e-4


@pytest.mark.slow
def test_interpolate_at_ratio_3_fails_only_at_the_pole(tmp_path: Path) -> None:
    """Ratio 3 is below 1e-3 away from the poles but 4.8e-2 at a pole: the
    HEALPix pole, not the image, sets the ``interpolate`` starting value."""
    common = {"resampling": "interpolate", "ratio": 3.0}
    assert _visibility_error(tmp_path, position=(123.0, -20.0), **common) < 1e-3
    assert _visibility_error(tmp_path, position=(0.0, 90.0), **common) > 1e-2


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #


def _source(**fields: Any) -> dict[str, Any]:
    return {"kind": "fits_image", "filename": "image.fits", **fields}


def test_config_requires_representation_and_the_route_fields() -> None:
    from pydantic import ValidationError

    from radiosim.io.config import parse_sky_source_config

    with pytest.raises(ValidationError, match="representation"):
        parse_sky_source_config(_source(nside=64))
    with pytest.raises(ValidationError, match="requires nside and resampling"):
        parse_sky_source_config(_source(representation="healpix_map"))
    with pytest.raises(ValidationError, match="does not take nside, output_frame"):
        parse_sky_source_config(
            _source(representation="point_sources", nside=64, output_frame="icrs")
        )
    with pytest.raises(ValidationError):
        parse_sky_source_config(
            _source(
                representation="healpix_map",
                nside=64,
                resampling="interpolate",
                resolution_limit=0.0,
            )
        )
    healpix = parse_sky_source_config(
        _source(representation="healpix_map", nside=64, resampling="interpolate")
    )
    assert healpix.declared_healpix_frame() == "icrs"
    galactic = parse_sky_source_config(
        _source(
            representation="healpix_map",
            nside=64,
            resampling="flux_conserving",
            output_frame="galactic",
        )
    )
    assert galactic.declared_healpix_frame() == "galactic"
    points = parse_sky_source_config(_source(representation="point_sources"))
    assert points.declared_healpix_frame() is None


def test_config_hands_the_declared_sense_to_the_loader(tmp_path: Path) -> None:
    """A north_through_west declaration reaches the loader, and the
    declaration applied after loading is the canonical one (the loader has
    already converted U)."""
    from radiosim.io.config_resolution import ConfigurationSource, resolve_config
    from tests.fixtures.configs import valid_config_mapping

    (tmp_path / "image.fits").touch()
    declaration = {
        "coordinate_frame": "icrs",
        "position_angle": "north_through_west",
    }
    data = valid_config_mapping(
        tmp_path,
        sky_sources=[
            _source(
                representation="point_sources",
                polarization_reference="frame_north",
                tangent_polarization_frame=declaration,
            )
        ],
    )
    bundle = resolve_config(
        data,
        source=ConfigurationSource.for_mapping(
            base_dir=tmp_path, invocation_dir=tmp_path
        ),
    )
    request = bundle.runtime.sky_model.sources[0]
    assert request.options["polarization_position_angle"] == "north_through_west"
    assert request.options["polarization_reference"] == "frame_north"
    assert request.tangent_polarization_frame is not None
    assert request.tangent_polarization_frame["position_angle"] == "north_through_east"


@pytest.mark.parametrize("output_frame", ["icrs", "galactic"])
def test_region_crop_of_a_polarized_map_keeps_its_frame(
    galactic_iqu: str, output_frame: str
) -> None:
    """The canonical frame is attached after the crop (attaching it first
    made the crop fail with a native-identity mismatch)."""
    from radiosim.core.sky import SkyRegion

    region = SkyRegion.sky_circle(264.0, 35.0, 3.0)
    sky = load_fits_image(
        galactic_iqu,
        representation="healpix_map",
        nside=64,
        resampling="flux_conserving",
        resolution_limit=0.2,
        output_frame=output_frame,
        polarization_reference="frame_north",
        region=region,
        frequencies=FREQ,
        precision=P,
    )
    hpx = sky.healpix
    assert hpx is not None and hpx.is_sparse
    assert hpx.tangent_polarization_frame is not None
    assert hpx.tangent_polarization_frame.coordinate_frame == output_frame
    points = load_fits_image(
        galactic_iqu,
        representation="point_sources",
        polarization_reference="frame_north",
        frequencies=FREQ,
        precision=P,
    ).point
    cropped = load_fits_image(
        galactic_iqu,
        representation="point_sources",
        polarization_reference="frame_north",
        region=region,
        frequencies=FREQ,
        precision=P,
    ).point
    inside = region.contains(points.ra_rad, points.dec_rad)
    assert cropped.ra_rad.size == int(np.count_nonzero(inside)) > 100
