"""Tests for FITS sky loader edge cases."""

import numpy as np
import pytest
from astropy.io import fits

from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky import SkyRegion
from radiosim.core.sky.containers.constants import (
    flux_density_to_brightness_temp,
    rayleigh_jeans_factor,
)
from radiosim.core.sky.loaders.fits import load_fits_image
from radiosim.core.sky.support.brightness import healpix_flux_row_to_brightness_temp


def test_slice_to_brightness_temp_planck_keeps_empty_and_rejects_negative():
    omega_pixel = 0.25
    hp_map = np.array([0.0, 3.0], dtype=np.float64)
    converted = healpix_flux_row_to_brightness_temp(
        hp_map,
        freq_hz=100e6,
        omega_pixel=omega_pixel,
        is_stokes_i=True,
        is_flux_unit=True,
        brightness_conversion="planck",
    )
    expected = np.zeros_like(hp_map)
    expected[1] = flux_density_to_brightness_temp(
        hp_map[1] * omega_pixel,
        100e6,
        omega_pixel,
        method="planck",
    )
    np.testing.assert_allclose(converted, expected)

    # A negative Stokes-I surface brightness has no Planck temperature; it is
    # rejected rather than silently zeroed.
    with pytest.raises(ValueError, match="brightness_conversion='planck'"):
        healpix_flux_row_to_brightness_temp(
            np.array([-2.0, 0.0, 3.0], dtype=np.float64),
            freq_hz=100e6,
            omega_pixel=omega_pixel,
            is_stokes_i=True,
            is_flux_unit=True,
            brightness_conversion="planck",
        )


def test_slice_to_brightness_temp_rayleigh_jeans_keeps_negative_stokes_i():
    hp_map = np.array([-2.0, 0.0, 3.0], dtype=np.float64)
    omega_pixel = 0.25
    converted = healpix_flux_row_to_brightness_temp(
        hp_map,
        freq_hz=100e6,
        omega_pixel=omega_pixel,
        is_stokes_i=True,
        is_flux_unit=True,
        brightness_conversion="rayleigh-jeans",
    )
    expected = (
        hp_map
        * omega_pixel
        / rayleigh_jeans_factor(100e6, omega_pixel, dtype=np.float64)
    )
    np.testing.assert_allclose(converted, expected, rtol=1e-14)


def test_slice_to_brightness_temp_uses_rayleigh_jeans_for_polarization():
    hp_map = np.array([-2.0, 0.0, 3.0], dtype=np.float64)
    omega_pixel = 0.25
    converted = healpix_flux_row_to_brightness_temp(
        hp_map,
        freq_hz=100e6,
        omega_pixel=omega_pixel,
        is_stokes_i=False,
        is_flux_unit=True,
        brightness_conversion="planck",
    )
    expected = (hp_map * omega_pixel) / rayleigh_jeans_factor(
        100e6, omega_pixel, dtype=np.float64
    )
    np.testing.assert_allclose(converted, expected)


def test_fits_loader_missing_file_has_actionable_error(tmp_path):
    missing = tmp_path / "missing.fits"

    with pytest.raises(OSError, match="Could not open FITS image file"):
        load_fits_image(
            str(missing),
            representation="healpix_map",
            nside=1,
            resampling="interpolate",
            precision=PrecisionConfig.double(),
        )


def test_fits_loader_stokes_i_only_avoids_polarization_allocations(
    monkeypatch, tmp_path
):
    import reproject

    from radiosim.core.sky.support import allocation as _allocation

    def fake_reproject_to_healpix(image_and_wcs, frame, nside, **kwargs):
        image_2d, _wcs = image_and_wcs
        npix = 12 * nside**2
        return np.full(npix, image_2d[0, 0], dtype=np.float64), np.ones(npix)

    allocations: list[str] = []
    real_allocate_cube = _allocation.allocate_cube

    def spy_allocate_cube(shape, dtype, scratch, name):
        allocations.append(name)
        return real_allocate_cube(shape, dtype, scratch, name)

    monkeypatch.setattr(reproject, "reproject_to_healpix", fake_reproject_to_healpix)
    monkeypatch.setattr(_allocation, "allocate_cube", spy_allocate_cube)

    data = np.ones((2, 2), dtype=np.float64)
    hdu = fits.PrimaryHDU(data)
    header = hdu.header
    header["CTYPE1"] = "RA---TAN"
    header["CTYPE2"] = "DEC--TAN"
    header["RESTFRQ"] = 100e6
    header["BUNIT"] = "Jy/pixel"

    fits_path = tmp_path / "stokes_i_only.fits"
    hdu.writeto(fits_path)

    sky = load_fits_image(
        str(fits_path),
        representation="healpix_map",
        nside=1,
        resampling="interpolate",
        resolution_limit=1e-3,
        brightness_conversion="planck",
        precision=PrecisionConfig.double(),
    )

    assert allocations == ["i_maps"]
    assert sky.healpix is not None
    assert sky.healpix.q_maps is None
    assert sky.healpix.u_maps is None
    assert sky.healpix.v_maps is None


def test_fits_loader_region_filter_returns_sparse_healpix(monkeypatch, tmp_path):
    import reproject

    def fake_reproject_to_healpix(image_and_wcs, frame, nside, **kwargs):
        assert kwargs.get("nested", False) is False
        npix = 12 * nside**2
        return np.arange(npix, dtype=np.float64), np.ones(npix)

    monkeypatch.setattr(reproject, "reproject_to_healpix", fake_reproject_to_healpix)

    data = np.ones((2, 2), dtype=np.float64)
    hdu = fits.PrimaryHDU(data)
    header = hdu.header
    header["CTYPE1"] = "RA---TAN"
    header["CTYPE2"] = "DEC--TAN"
    header["RESTFRQ"] = 100e6
    header["BUNIT"] = "K"

    fits_path = tmp_path / "region_filtered.fits"
    hdu.writeto(fits_path)

    sky = load_fits_image(
        str(fits_path),
        representation="healpix_map",
        nside=4,
        resampling="interpolate",
        resolution_limit=1e-3,
        region=SkyRegion.sky_circle(180.0, -30.0, 20.0),
        precision=PrecisionConfig.double(),
    )

    assert sky.healpix is not None
    assert sky.healpix.is_sparse
    assert sky.healpix.n_pixels < sky.healpix.full_n_pixels


def test_fits_loader_can_return_nested_healpix_order(monkeypatch, tmp_path):
    """The loader resamples in RING order and returns NEST when asked."""
    import healpy as hp
    import reproject

    calls: list[bool] = []

    def fake_reproject_to_healpix(image_and_wcs, frame, nside, **kwargs):
        calls.append(kwargs.get("nested", False))
        npix = hp.nside2npix(nside)
        return np.arange(npix, dtype=np.float64), np.ones(npix)

    monkeypatch.setattr(reproject, "reproject_to_healpix", fake_reproject_to_healpix)

    data = np.ones((2, 2), dtype=np.float64)
    hdu = fits.PrimaryHDU(data)
    header = hdu.header
    header["CTYPE1"] = "RA---TAN"
    header["CTYPE2"] = "DEC--TAN"
    header["RESTFRQ"] = 100e6
    header["BUNIT"] = "K"

    fits_path = tmp_path / "nested.fits"
    hdu.writeto(fits_path)

    sky = load_fits_image(
        str(fits_path),
        representation="healpix_map",
        nside=4,
        resampling="interpolate",
        resolution_limit=1e-3,
        nested=True,
        precision=PrecisionConfig.double(),
    )

    assert calls == [False]
    assert sky.healpix is not None
    assert sky.healpix.is_nested
    ring = np.arange(hp.nside2npix(4), dtype=np.float64)
    np.testing.assert_array_equal(sky.healpix.maps[0], hp.reorder(ring, r2n=True))


def test_fits_loader_preserves_signed_polarized_stokes(monkeypatch, tmp_path):
    import reproject

    def fake_reproject_to_healpix(image_and_wcs, frame, nside, **kwargs):
        image_2d, _wcs = image_and_wcs
        npix = 12 * nside**2
        return np.full(npix, image_2d[0, 0], dtype=np.float64), np.ones(npix)

    monkeypatch.setattr(reproject, "reproject_to_healpix", fake_reproject_to_healpix)

    data = np.zeros((4, 1, 2, 2), dtype=np.float64)
    data[0, 0] = 1.0
    data[1, 0] = -0.5
    data[2, 0] = 0.25
    data[3, 0] = -0.125

    hdu = fits.PrimaryHDU(data)
    header = hdu.header
    header["CTYPE1"] = "RA---TAN"
    header["CTYPE2"] = "DEC--TAN"
    header["CTYPE3"] = "FREQ"
    header["CTYPE4"] = "STOKES"
    header["CRVAL1"] = 0.0
    header["CRVAL2"] = 0.0
    header["CRVAL3"] = 100e6
    header["CRVAL4"] = 1.0
    header["CRPIX1"] = 1.0
    header["CRPIX2"] = 1.0
    header["CRPIX3"] = 1.0
    header["CRPIX4"] = 1.0
    header["CDELT1"] = 1.0
    header["CDELT2"] = 1.0
    header["CDELT3"] = 1.0
    header["CDELT4"] = 1.0
    header["CUNIT3"] = "Hz"
    header["BUNIT"] = "Jy/pixel"

    fits_path = tmp_path / "signed_stokes.fits"
    hdu.writeto(fits_path)

    sky = load_fits_image(
        str(fits_path),
        representation="healpix_map",
        nside=1,
        resampling="interpolate",
        resolution_limit=1e-3,
        polarization_reference="frame_north",
        brightness_conversion="planck",
        precision=PrecisionConfig.double(),
    )

    assert sky.healpix.q_maps is not None
    assert sky.healpix.u_maps is not None
    assert sky.healpix.v_maps is not None
    assert np.all(sky.healpix.q_maps[0] < 0)
    assert np.all(sky.healpix.u_maps[0] > 0)
    assert np.all(sky.healpix.v_maps[0] < 0)


def _uniform_fits(tmp_path, *, bunit, value, cdelt_deg=2.0):
    """Write a uniform 16x16 TAN image and return its path."""
    data = np.broadcast_to(np.asarray(value, dtype=np.float64), (16, 16)).copy()
    hdu = fits.PrimaryHDU(data)
    h = hdu.header
    h["CTYPE1"] = "RA---TAN"
    h["CTYPE2"] = "DEC--TAN"
    h["CRVAL1"] = 0.0
    h["CRVAL2"] = 0.0
    h["CRPIX1"] = 8.0
    h["CRPIX2"] = 8.0
    h["CDELT1"] = -cdelt_deg
    h["CDELT2"] = cdelt_deg
    h["RESTFRQ"] = 100e6
    h["BUNIT"] = bunit
    path = tmp_path / f"uniform_{bunit.replace('/', '_')}.fits"
    hdu.writeto(path)
    return str(path)


def _tan_pixel_solid_angles(cdelt_deg: float, crpix: float, n: int) -> np.ndarray:
    """Exact solid angles of a TAN image's pixels (independent oracle).

    The gnomonic area element is ``dx dy / (1 + x^2 + y^2)^(3/2)`` (x, y in
    radians); its x-integral is closed form and the y-integral is done by
    40-point Gauss-Legendre quadrature, exact to rounding for one pixel.
    """
    c = np.deg2rad(cdelt_deg)
    nodes, weights = np.polynomial.legendre.leggauss(40)
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float64)
    x1 = c * (xx + 1 - crpix - 0.5)
    x2 = x1 + c
    y1 = c * (yy + 1 - crpix - 0.5)
    y2 = y1 + c
    total = np.zeros((n, n))
    for node, weight in zip(nodes, weights, strict=True):
        y = 0.5 * (y1 + y2) + 0.5 * (y2 - y1) * node
        a2 = 1.0 + y * y
        # integral of dx / (a2 + x^2)^(3/2) = x / (a2 sqrt(a2 + x^2))
        inner = x2 / (a2 * np.sqrt(a2 + x2 * x2)) - x1 / (a2 * np.sqrt(a2 + x1 * x1))
        total += 0.5 * (y2 - y1) * weight * inner
    return total


def test_fits_jy_pixel_and_jy_sr_are_physically_consistent(tmp_path):
    """A Jy/pixel image and the physically-identical Jy/sr image must produce
    the same HEALPix map: Jy/pixel is divided by each pixel's own projected
    solid angle before reprojection, not by the reference pixel's.

    The Jy/pixel values are the brightness times the exact TAN pixel solid
    angle, which falls as ``cos(theta)**3`` away from the reference point (8%
    by 16 deg); the parent divided every pixel by the reference pixel's area
    and failed at about 8e-2.
    """
    cdelt_deg = 2.0
    pixel_area_sr = _tan_pixel_solid_angles(cdelt_deg, 8.0, 16)

    brightness = 7.0  # Jy/sr
    common = {
        "representation": "healpix_map",
        "nside": 16,
        "resampling": "interpolate",
        "resolution_limit": 0.5,
        "brightness_conversion": "rayleigh-jeans",
        "precision": PrecisionConfig.double(),
    }
    jy_sr = load_fits_image(
        _uniform_fits(tmp_path, bunit="Jy/sr", value=brightness, cdelt_deg=cdelt_deg),
        **common,
    )
    jy_pixel = load_fits_image(
        _uniform_fits(
            tmp_path,
            bunit="Jy/pixel",
            value=brightness * pixel_area_sr,  # same physical sky
            cdelt_deg=cdelt_deg,
        ),
        **common,
    )

    m_sr = jy_sr.healpix.maps[0]
    m_pix = jy_pixel.healpix.maps[0]
    covered = (m_sr != 0) & (m_pix != 0)
    assert covered.sum() > 10
    np.testing.assert_allclose(m_pix[covered], m_sr[covered], rtol=1e-10)
