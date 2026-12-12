"""Pixel geometry of a WCS image: solid angles, directions, image axes.

Private helpers of the ``fits_image`` loader (:mod:`.fits`).

Every function works from the image's celestial WCS alone, through
``wcs_pix2world`` evaluated on a grid of pixel coordinates; no projection
is special-cased. Unit vectors are formed in the image's own frame, from its
longitude and latitude.

Per-pixel solid angle
    ``Omega_ij`` is the integral over pixel ``(i, j)`` of the area element
    ``|r . (dr/dx x dr/dy)|`` of the map from pixel coordinates to the unit
    sphere. Each pixel is split into ``c x c`` cells of side at most 0.1 deg
    (``c`` from the larger pixel side at the reference pixel); the area element
    is evaluated at the cells' Simpson nodes, with fourth-order central
    differences of step half a cell, and integrated with the composite
    two-dimensional Simpson rule. Against the exact integral of the SIN area
    element ``dx dy / cos(theta)`` (Calabretta & Greisen 2002, ``theta`` the
    angle from the reference point) and the exact solid angle of a CAR
    latitude band, the largest relative pixel error measured is listed in the
    tests (``test_sky_fits_image_routes.py``). A pixel any of whose grid nodes
    falls outside the projection's valid region (``NaN`` world coordinates)
    has solid angle ``NaN``.

Image vertical axis
    The position angle of the image's ``+y`` pixel axis (increasing second
    pixel coordinate) at a pixel position, measured North through East in the
    image frame's tangent basis there, from a fourth-order central difference
    of step half a pixel along ``y``.
"""

from __future__ import annotations

import importlib
from typing import Any

import numpy as np
import numpy.typing as npt

#: Image rows processed per block by :func:`pixel_solid_angles` (divided by
#: its cells per pixel axis).
_SOLID_ANGLE_BLOCK_ROWS = 256

#: Largest side (degrees) of one Simpson cell in :func:`pixel_solid_angles`.
_SOLID_ANGLE_CELL_DEG = 0.1

#: Sub-pixels per HEALPix pixel width along each image axis in the
#: flux-conserving deposit (see :func:`flux_deposit_operator`). The bilinear
#: deposit varies smoothly with a sub-pixel's position, so the result does not
#: depend on this count once a sub-pixel is at most half a HEALPix pixel wide
#: (measured: 2 and 4 agree to 7% of the error on the worst cases).
SUBPIXELS_PER_HEALPIX_PIXEL = 2

#: Image pixels processed per block by :func:`flux_deposit_operator`.
_BINNING_BLOCK_PIXELS = 1 << 18


def unit_vectors(
    lon_deg: npt.ArrayLike, lat_deg: npt.ArrayLike
) -> npt.NDArray[np.float64]:
    """Unit vectors (last axis 3) of longitudes and latitudes in degrees."""
    lon = np.deg2rad(np.asarray(lon_deg, dtype=np.float64))
    lat = np.deg2rad(np.asarray(lat_deg, dtype=np.float64))
    cos_lat = np.cos(lat)
    return np.stack((cos_lat * np.cos(lon), cos_lat * np.sin(lon), np.sin(lat)), -1)


def _pixel_unit_vectors(
    wcs: Any, x: npt.ArrayLike, y: npt.ArrayLike
) -> npt.NDArray[np.float64]:
    """Unit vectors of 0-based pixel coordinates ``(x, y)``; ``NaN`` if invalid."""
    lon, lat = wcs.wcs_pix2world(x, y, 0)
    return unit_vectors(lon, lat)


def _fourth_order_derivative(
    plus2: np.ndarray,
    plus1: np.ndarray,
    minus1: np.ndarray,
    minus2: np.ndarray,
    h: float,
) -> np.ndarray:
    return (-plus2 + 8.0 * plus1 - 8.0 * minus1 + minus2) / (12.0 * h)


def _composite_simpson_weights(cells: int) -> npt.NDArray[np.float64]:
    """Composite Simpson weights of ``2 * cells + 1`` nodes over one pixel."""
    weights = np.ones(2 * cells + 1)
    weights[1:-1:2] = 4.0
    weights[2:-1:2] = 2.0
    return weights / (6.0 * cells)


def solid_angle_cells(wcs: Any) -> int:
    """Simpson cells per pixel axis used by :func:`pixel_solid_angles`.

    One cell per started ``_SOLID_ANGLE_CELL_DEG`` of the larger pixel side at
    the reference pixel, so the cell side is at most that angle.
    """
    wcs_utils: Any = importlib.import_module("astropy.wcs.utils")
    scales = np.asarray(wcs_utils.proj_plane_pixel_scales(wcs), dtype=np.float64)
    largest = float(np.max(np.abs(scales)))
    return max(1, int(np.ceil(largest / _SOLID_ANGLE_CELL_DEG)))


def pixel_solid_angles(wcs: Any, shape: tuple[int, int]) -> npt.NDArray[np.float64]:
    """Solid angle (sr) of every pixel of a 2-D image, shape ``(ny, nx)``.

    ``wcs`` is the image's celestial WCS. See the module docstring for the
    method and its accuracy.
    """
    ny, nx = shape
    cells = solid_angle_cells(wcs)
    step = 1.0 / (2 * cells)
    per_pixel = 2 * cells
    # Grid nodes x_g = -0.5 + g * step for g = -2 .. per_pixel * nx + 2: every
    # pixel edge and Simpson node, plus two padding nodes on each side for the
    # fourth-order differences.
    gx = -0.5 + np.arange(-2, per_pixel * nx + 3) * step
    weights = _composite_simpson_weights(cells)
    rows_per_block = max(1, _SOLID_ANGLE_BLOCK_ROWS // cells)
    out = np.empty((ny, nx), dtype=np.float64)
    for row0 in range(0, ny, rows_per_block):
        row1 = min(ny, row0 + rows_per_block)
        gy = -0.5 + np.arange(per_pixel * row0 - 2, per_pixel * row1 + 3) * step
        grid_x, grid_y = np.meshgrid(gx, gy)
        vectors = _pixel_unit_vectors(wcs, grid_x, grid_y)
        dx = _fourth_order_derivative(
            vectors[2:-2, 4:],
            vectors[2:-2, 3:-1],
            vectors[2:-2, 1:-3],
            vectors[2:-2, :-4],
            step,
        )
        dy = _fourth_order_derivative(
            vectors[4:, 2:-2],
            vectors[3:-1, 2:-2],
            vectors[1:-3, 2:-2],
            vectors[:-4, 2:-2],
            step,
        )
        centre = vectors[2:-2, 2:-2]
        density = np.abs(np.einsum("...i,...i->...", centre, np.cross(dx, dy)))
        # Pixel (j, i) of this block spans density nodes
        # per_pixel * j .. per_pixel * (j + 1) along each axis.
        rows = row1 - row0
        block = np.zeros((rows, nx), dtype=np.float64)
        for a, weight_a in enumerate(weights):
            for b, weight_b in enumerate(weights):
                block += (
                    weight_a
                    * weight_b
                    * density[
                        a : a + per_pixel * rows : per_pixel,
                        b : b + per_pixel * nx : per_pixel,
                    ]
                )
        out[row0:row1] = block
    return out


def image_vertical_position_angle(
    wcs: Any, x: npt.NDArray[np.float64], y: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Position angle of the image ``+y`` axis at pixel coordinates ``(x, y)``.

    Measured North through East in the image frame's tangent basis at each
    position; ``NaN`` where the projection is invalid nearby.
    """
    h = 0.5
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    lon, lat = wcs.wcs_pix2world(x, y, 0)
    lon_rad = np.deg2rad(np.asarray(lon, dtype=np.float64))
    lat_rad = np.deg2rad(np.asarray(lat, dtype=np.float64))
    derivative = _fourth_order_derivative(
        _pixel_unit_vectors(wcs, x, y + 2 * h),
        _pixel_unit_vectors(wcs, x, y + h),
        _pixel_unit_vectors(wcs, x, y - h),
        _pixel_unit_vectors(wcs, x, y - 2 * h),
        h,
    )
    north = np.stack(
        (
            -np.sin(lat_rad) * np.cos(lon_rad),
            -np.sin(lat_rad) * np.sin(lon_rad),
            np.cos(lat_rad),
        ),
        axis=-1,
    )
    east = np.stack((-np.sin(lon_rad), np.cos(lon_rad), np.zeros_like(lon_rad)), -1)
    return np.asarray(
        np.arctan2(
            np.einsum("...i,...i->...", derivative, east),
            np.einsum("...i,...i->...", derivative, north),
        ),
        dtype=np.float64,
    )


def subpixels_per_axis(image_pixel_rad: float, healpix_pixel_rad: float) -> int:
    """Sub-pixels per image axis in :func:`flux_deposit_operator`.

    The smallest ``k`` whose sub-pixel side, ``image_pixel_rad / k``, is at
    most ``healpix_pixel_rad / SUBPIXELS_PER_HEALPIX_PIXEL``.
    """
    return max(
        1,
        int(np.ceil(SUBPIXELS_PER_HEALPIX_PIXEL * image_pixel_rad / healpix_pixel_rad)),
    )


def flux_deposit_operator(
    wcs: Any,
    shape: tuple[int, int],
    *,
    to_target: Any,
    nside: int,
    subpixels: int,
    valid: npt.NDArray[np.bool_],
) -> Any:
    """Sparse ``(npix, ny * nx)`` operator that deposits image-pixel flux on
    RING HEALPix pixels.

    Each image pixel is split into ``subpixels x subpixels`` equal parts in
    pixel coordinates. Each part carries ``1 / subpixels**2`` of the pixel's
    flux, shared among the four HEALPix pixels (RING order, ``nside``) around
    the part's centre with healpy's bilinear interpolation weights
    (``get_interp_weights``): the transpose of bilinear interpolation. The
    four weights sum to 1, so column sums are 1 for ``valid`` pixels whose
    parts all fall inside the projection (up to rounding) and the operator
    moves flux without creating any. A part whose centre falls outside the
    projection is dropped. Invalid pixels (``valid`` false) have empty
    columns.

    Assigning each part whole to the pixel that contains it instead (nearest
    grid point) quantizes every HEALPix pixel's share of the image to whole
    parts; along HEALPix base-pixel seams that error is coherent and was
    measured at up to 4.6e-3 of the flux in long-baseline visibilities, not
    falling monotonically with resolution. The bilinear deposit has no such
    term; its error is the smoothing of the deposit window.

    ``to_target(lon_deg, lat_deg)`` maps image-frame longitudes and latitudes
    (degrees) to the target frame's ``(lon_deg, lat_deg)``.
    """
    sparse: Any = importlib.import_module("scipy.sparse")

    from ..support.healpy import lazy_healpy as hp

    ny, nx = shape
    npix = int(hp.nside2npix(nside))
    flat_valid = np.flatnonzero(np.asarray(valid, dtype=bool).ravel())
    offsets = (np.arange(subpixels) + 0.5) / subpixels - 0.5
    weight = 1.0 / subpixels**2
    blocks: list[Any] = []
    for start in range(0, flat_valid.size, _BINNING_BLOCK_PIXELS):
        columns = flat_valid[start : start + _BINNING_BLOCK_PIXELS]
        y0 = (columns // nx).astype(np.float64)
        x0 = (columns % nx).astype(np.float64)
        rows_list: list[np.ndarray] = []
        cols_list: list[np.ndarray] = []
        weights_list: list[np.ndarray] = []
        for dy in offsets:
            for dx in offsets:
                lon, lat = wcs.wcs_pix2world(x0 + dx, y0 + dy, 0)
                target_lon, target_lat = to_target(
                    np.asarray(lon, dtype=np.float64), np.asarray(lat, dtype=np.float64)
                )
                finite = np.isfinite(target_lon) & np.isfinite(target_lat)
                pix, shares = hp.get_interp_weights(
                    nside, target_lon[finite], target_lat[finite], lonlat=True
                )
                rows_list.append(np.asarray(pix, dtype=np.int64).ravel())
                cols_list.append(np.tile(columns[finite], 4))
                weights_list.append(
                    weight * np.asarray(shares, dtype=np.float64).ravel()
                )
        rows = np.concatenate(rows_list)
        cols = np.concatenate(cols_list)
        blocks.append(
            sparse.csr_matrix(
                (np.concatenate(weights_list), (rows, cols)), shape=(npix, ny * nx)
            )
        )
    if not blocks:
        return sparse.csr_matrix((npix, ny * nx), dtype=np.float64)
    total = blocks[0]
    for block in blocks[1:]:
        total = total + block
    return total.tocsr()


#: Image samples per footprint-pixel width in :func:`image_coverage_mask`.
_COVERAGE_SAMPLES_PER_PIXEL = 4


def image_coverage_mask(
    wcs: Any,
    seen: npt.NDArray[np.bool_],
    *,
    to_icrs: Any,
    from_icrs: Any,
    nside: int,
) -> npt.NDArray[np.bool_]:
    """RING mask of the ICRS HEALPix pixels an image covers.

    ``seen`` marks the image pixels (shape ``(ny, nx)``) that hold a value. A
    HEALPix pixel is covered when either

    * its centre lies inside the image (up to the outer edges of the border
      pixels) and one of the up to four image pixels around it is ``seen``; or
    * a sample of a ``seen`` image pixel falls in it. The samples are at most a
      quarter of a HEALPix pixel width apart at the reference pixel, which
      covers an image smaller than one HEALPix pixel.

    ``to_icrs`` and ``from_icrs`` map (longitude, latitude) in degrees between
    the image frame and ICRS.
    """
    from ..support.healpy import lazy_healpy as hp

    wcs_utils: Any = importlib.import_module("astropy.wcs.utils")
    ny, nx = seen.shape
    npix = int(hp.nside2npix(nside))
    covered = np.zeros(npix, dtype=bool)

    # HEALPix centres on the image.
    ra, dec = hp.pix2ang(nside, np.arange(npix), lonlat=True)
    lon, lat = from_icrs(
        np.asarray(ra, dtype=np.float64), np.asarray(dec, dtype=np.float64)
    )
    x, y = (
        np.asarray(value, dtype=np.float64) for value in wcs.wcs_world2pix(lon, lat, 0)
    )
    with np.errstate(invalid="ignore"):
        inside = (x >= -0.5) & (x <= nx - 0.5) & (y >= -0.5) & (y <= ny - 0.5)
    index = np.flatnonzero(inside)
    # A direction the projection cannot show may still get a pixel position.
    back = np.einsum(
        "...i,...i->...",
        _pixel_unit_vectors(wcs, x[index], y[index]),
        unit_vectors(lon[index], lat[index]),
    )
    index = index[back > np.cos(hp.nside2resol(nside))]
    for x_round in (np.floor, np.ceil):
        for y_round in (np.floor, np.ceil):
            column = np.clip(x_round(x[index]), 0, nx - 1).astype(np.int64)
            row = np.clip(y_round(y[index]), 0, ny - 1).astype(np.int64)
            covered[index[seen[row, column]]] = True

    # Image samples on the HEALPix grid.
    scales = np.abs(np.asarray(wcs_utils.proj_plane_pixel_scales(wcs), dtype=float))
    spacing = np.degrees(hp.nside2resol(nside)) / _COVERAGE_SAMPLES_PER_PIXEL
    stride = max(1, int(spacing // float(np.max(scales))))
    rows = np.array(sorted({*range(0, ny, stride), ny - 1}), dtype=np.int64)
    columns = np.array(sorted({*range(0, nx, stride), nx - 1}), dtype=np.int64)
    picked = seen[np.ix_(rows, columns)]
    at_row, at_column = np.nonzero(picked)
    x0, y0 = columns[at_column].astype(np.float64), rows[at_row].astype(np.float64)
    parts = max(1, int(np.ceil(float(np.max(scales)) / spacing))) if stride == 1 else 1
    offsets = (np.arange(parts) + 0.5) / parts - 0.5
    for dy in offsets:
        for dx in offsets:
            sample_lon, sample_lat = (
                np.asarray(value, dtype=np.float64)
                for value in wcs.wcs_pix2world(x0 + dx, y0 + dy, 0)
            )
            valid = np.isfinite(sample_lon) & np.isfinite(sample_lat)
            sample_ra, sample_dec = to_icrs(sample_lon[valid], sample_lat[valid])
            covered[hp.ang2pix(nside, sample_ra, sample_dec, lonlat=True)] = True
    return covered
