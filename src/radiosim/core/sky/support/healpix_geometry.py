"""Shared HEALPix geometry helpers.

Consolidates the pieces of geometry that were duplicated across the sky
package:

* :func:`pixel_solid_angle` — the ``4π / npix`` pixel-area expression
  inlined in ``subtraction.py``, ``region.py``, and ``convert.py``
  (spec item B2).
* :func:`point_to_pixel_tangent_angle` — the Q/U rotation from a point
  source's own tangent basis to that of the pixel it is binned into, shared by
  ``operations/convert.py`` and ``combine/healpix.py``.
* :func:`gnomonic_rotate` — the tangent-plane (gnomonic) projection
  written inline in ``operations/subtraction.py`` (spec item B4). The
  convention is preserved bit-for-bit from
  ``subtraction._gnomonic_patch_coords``.
* :func:`ring_ordered_row` — the dense RING-ordered scatter of sparse
  values used by the pyradiosky / skyh5 HEALPix loaders (spec item B8).
* :func:`pyradiosky_hpx_order` / :func:`ordering_from_hpx_order` — the
  translation between ``HealpixData.ordering`` (``ring`` / ``nest``) and
  pyradiosky's ``hpx_order`` vocabulary (``ring`` / ``nested``).
* :func:`require_integer_hpx_inds` / :func:`validate_hpx_inds` /
  :func:`require_one_row_per_hpx_ind` — the checks both skyh5 loaders apply to
  a file's stored ``Header/hpx_inds``.
"""

from __future__ import annotations

import gc

import numpy as np

from ..containers.constants import SYNCHROTRON_SPECTRAL_INDEX
from .healpy import lazy_healpy as hp

#: Clamp floor for the angular-distance cosine in the gnomonic projection.
#: Preserved verbatim from ``subtraction._gnomonic_patch_coords`` so the
#: extracted helper reproduces the original convention exactly.
_GNOMONIC_COS_C_FLOOR: float = 1e-12

#: ``HealpixData.ordering`` -> pyradiosky ``hpx_order``. pyradiosky (and the
#: skyh5 header) spell NEST as ``"nested"`` and reject ``"nest"``.
_PYRADIOSKY_HPX_ORDER: dict[str, str] = {"ring": "ring", "nest": "nested"}


def pyradiosky_hpx_order(ordering: str) -> str:
    """Return the pyradiosky ``hpx_order`` for a ``HealpixData.ordering``."""
    try:
        return _PYRADIOSKY_HPX_ORDER[ordering]
    except KeyError:
        raise ValueError(
            f"HEALPix ordering must be 'ring' or 'nest', got {ordering!r}."
        ) from None


def ordering_from_hpx_order(hpx_order: str | None) -> str:
    """Return the ``HealpixData.ordering`` for a pyradiosky ``hpx_order``.

    ``None`` is RING, pyradiosky's own default for a missing value.
    """
    if hpx_order is None:
        return "ring"
    value = str(hpx_order).lower()
    for ordering, spelled in _PYRADIOSKY_HPX_ORDER.items():
        if value == spelled:
            return ordering
    raise ValueError(
        f"pyradiosky hpx_order must be 'ring' or 'nested', got {hpx_order!r}."
    )


def require_integer_hpx_inds(hpx_inds: np.ndarray, *, source: str) -> None:
    """Reject a stored ``hpx_inds`` whose dtype is not an integer type.

    ``source`` names the loader and file and starts the error message.
    """
    if hpx_inds.dtype.kind not in "iu":
        raise ValueError(
            f"{source} Header/hpx_inds has "
            f"dtype {hpx_inds.dtype}; HEALPix pixel indices must be "
            "integers."
        )


def validate_hpx_inds(
    hpx_inds: np.ndarray,
    *,
    nside: int,
    hpx_order: str,
    source: str,
) -> None:
    """Reject a stored ``hpx_inds`` that cannot place every row on one pixel.

    Every stored Stokes row is placed at the pixel its ``hpx_inds`` entry
    names, so the array must be 1-D, non-empty, inside ``[0, npix)`` in the
    file's own ``hpx_order`` and free of duplicates. A full-length array that
    passes these checks is therefore a permutation of ``arange(npix)``. An
    array that fails is rejected rather than loaded: a duplicate or
    out-of-range entry would silently drop, overwrite or wrap a pixel.

    ``source`` names the loader and file and starts every error message.
    """
    npix = hp.nside2npix(nside)
    where = f"{source} Header/hpx_inds"
    if hpx_inds.ndim != 1:
        raise ValueError(f"{where} must be 1-D; got shape {hpx_inds.shape}.")
    if hpx_inds.size == 0:
        raise ValueError(f"{where} is empty; the file stores no HEALPix pixels.")
    lo, hi = int(hpx_inds.min()), int(hpx_inds.max())
    if lo < 0 or hi >= npix:
        raise ValueError(
            f"{where} must lie within [0, {npix}) for nside={nside} "
            f"({hpx_order}); got range [{lo}, {hi}]."
        )
    unique = np.unique(hpx_inds)
    if unique.size != hpx_inds.size:
        values, counts = np.unique(hpx_inds, return_counts=True)
        repeated = values[counts > 1]
        shown = ", ".join(str(int(v)) for v in repeated[:5])
        more = "" if repeated.size <= 5 else f" and {repeated.size - 5} more"
        kind = (
            "is full-length but not a permutation of the pixel grid"
            if hpx_inds.size >= npix
            else "has duplicate pixels"
        )
        raise ValueError(
            f"{where} {kind}: {hpx_inds.size} entries name {unique.size} "
            f"distinct pixels of {npix} (repeated: {shown}{more})."
        )


def require_one_row_per_hpx_ind(
    n_components: int, n_hpx_inds: int, *, source: str
) -> None:
    """Reject a file whose Stokes pixel axis and ``hpx_inds`` differ in length.

    Row ``j`` is placed at pixel ``hpx_inds[j]``, so each entry needs exactly
    one row. ``source`` names the loader and file and starts the message.
    """
    if n_components != n_hpx_inds:
        raise ValueError(
            f"{source} Data/stokes holds "
            f"{n_components} components but Header/hpx_inds has "
            f"{n_hpx_inds} entries; they must match one to one."
        )


def scale_flux_power_law(
    flux_jy: float,
    from_freq_hz: float | None,
    to_freq_hz: float | None,
    alpha: float = SYNCHROTRON_SPECTRAL_INDEX,
) -> float:
    """Scale a flux density between reference frequencies with a power law."""
    if from_freq_hz is None or to_freq_hz is None:
        return float(flux_jy)
    if from_freq_hz <= 0.0 or to_freq_hz <= 0.0:
        return float(flux_jy)
    return float(flux_jy) * (float(to_freq_hz) / float(from_freq_hz)) ** float(alpha)


def pixel_solid_angle(nside: int) -> float:
    """Return the HEALPix pixel solid angle in steradians.

    Equals ``4π / npix`` with ``npix = 12 * nside**2`` — the single shared
    definition replacing the inline ``4 * np.pi / npix`` expression that
    appeared at several call sites.

    Parameters
    ----------
    nside : int
        HEALPix NSIDE resolution.

    Returns
    -------
    float
        Solid angle subtended by one pixel, in steradians.
    """
    return float(4.0 * np.pi / (12.0 * int(nside) ** 2))


def point_to_pixel_tangent_angle(
    ra_rad: np.ndarray,
    dec_rad: np.ndarray,
    ipix: np.ndarray,
    nside: int,
    *,
    coordinate_frame: str,
    nest: bool,
) -> np.ndarray:
    """Return the Q/U rotation angle from each source to its pixel centre.

    A source's Q/U are written in the ICRS North/East basis at its own
    position, a map pixel's in the map frame's basis at the pixel centre. The
    angle is that of the source's North, rotated into the map frame at the
    source position and parallel-transported along the great circle to the
    centre of pixel ``ipix``, measured North through East there. It is the
    ``angle`` of
    :func:`~radiosim.core.polarization_transport.transport_linear_stokes`.

    Parameters
    ----------
    ra_rad, dec_rad : np.ndarray
        ICRS source coordinates in radians, shape ``(N,)``. The right
        ascension names the basis of a source exactly at a pole.
    ipix : np.ndarray
        Pixel index of each source in the map's own frame and ordering.
    nside : int
        HEALPix NSIDE of the map.
    coordinate_frame : {"icrs", "galactic"}
        Frame of the map's pixel grid.
    nest : bool
        True for a NEST-ordered ``ipix``.

    Returns
    -------
    np.ndarray
        Angles in radians, float64, shape ``(N,)``.
    """
    from radiosim.core.apparent_tangents import spherical_tangent_basis
    from radiosim.core.polarization_transport import (
        great_circle_transport_angle,
        icrs_to_galactic_coordinates,
        icrs_to_galactic_tangent_angle,
    )

    lon_rad, lat_rad = ra_rad, dec_rad
    frame_angle: np.ndarray | float = 0.0
    if coordinate_frame == "galactic":
        lon_rad, lat_rad = icrs_to_galactic_coordinates(ra_rad, dec_rad)
        frame_angle = icrs_to_galactic_tangent_angle(ra_rad, dec_rad)
    theta, phi = hp.pix2ang(nside, ipix, nest=nest)
    source, _, source_north = spherical_tangent_basis(lon_rad, lat_rad)
    centre, centre_east, centre_north = spherical_tangent_basis(phi, np.pi / 2 - theta)
    return frame_angle + great_circle_transport_angle(
        source, source_north, centre, centre_north, centre_east
    )


def close_memmap(arr: np.ndarray) -> None:
    """Flush and release a NumPy memmap without directly closing ``arr._mmap``.

    NumPy does not expose a public close method on ``memmap``.  The least
    private cleanup path is to flush the memmap and drop references to the
    mapping-owning object so the mmap finalizer can run.  This is intended for
    exception cleanup where the array will not be returned to callers.
    """
    if not isinstance(arr, np.memmap):
        return
    arr.flush()
    root: np.ndarray = arr
    while isinstance(getattr(root, "base", None), np.ndarray):
        root = root.base
    if isinstance(root, np.memmap):
        root.flush()
    _ = gc.collect()


def gnomonic_rotate(
    ra_rad: np.ndarray,
    dec_rad: np.ndarray,
    ra0_rad: float,
    dec0_rad: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Gnomonic (tangent-plane) ``(x, y)`` projection in radians.

    Projects sky coordinates ``(ra_rad, dec_rad)`` onto the tangent plane
    at the point ``(ra0_rad, dec0_rad)``. The convention is identical to
    the one previously inlined as ``subtraction._gnomonic_patch_coords``
    (which projected via HEALPix pixel longitudes/latitudes): here
    ``ra``/``dec`` play the roles of the pixel longitude (``phi``) and
    latitude (``π/2 − θ``) respectively.

    Parameters
    ----------
    ra_rad, dec_rad : np.ndarray
        Right ascension and declination of each point (radians).
    ra0_rad, dec0_rad : float
        Right ascension and declination of the tangent point (radians).

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Tangent-plane ``(x, y)`` coordinates in radians.
    """
    lat0 = dec0_rad
    lat = dec_rad
    dlon = ra_rad - ra0_rad

    cos_c = np.sin(lat0) * np.sin(lat) + np.cos(lat0) * np.cos(lat) * np.cos(dlon)
    cos_c = np.where(cos_c <= _GNOMONIC_COS_C_FLOOR, _GNOMONIC_COS_C_FLOOR, cos_c)
    x = np.cos(lat) * np.sin(dlon) / cos_c
    y = (np.cos(lat0) * np.sin(lat) - np.sin(lat0) * np.cos(lat) * np.cos(dlon)) / cos_c
    return x, y


def ring_ordered_row(
    values: np.ndarray,
    hpx_inds: np.ndarray,
    npix: int,
    fill: float = 0.0,
) -> np.ndarray:
    """Scatter sparse ``values`` into a dense RING-ordered length-``npix`` row.

    Reproduces the dense-scatter branch of the loaders' ``_ring_ordered_row``
    (``full = np.zeros(npix); full[pix] = row``), generalised with an
    explicit ``fill`` value for the unobserved pixels.

    Parameters
    ----------
    values : np.ndarray
        Stored values, one per sparse pixel index (file order).
    hpx_inds : np.ndarray
        RING-ordered HEALPix pixel index for each entry of ``values``.
    npix : int
        Length of the dense output row (``12 * nside**2``).
    fill : float, default 0.0
        Value written to pixels absent from ``hpx_inds``.

    Returns
    -------
    np.ndarray
        Dense length-``npix`` row (float64, or the values' dtype when it is
        wider) with ``values`` scattered at ``hpx_inds`` and ``fill`` elsewhere.
    """
    row = np.asarray(values)
    row = row.astype(np.result_type(np.float64, row.dtype), copy=False)
    full = np.full(int(npix), fill, dtype=row.dtype)
    full[np.asarray(hpx_inds)] = row
    return full


def ordered_row(
    values: np.ndarray,
    *,
    builder_handles_scatter: bool,
    pix: np.ndarray | None,
    npix: int,
    is_nested: bool,
) -> np.ndarray:
    """Map a stored Stokes row into the RING-ordered dense layout the builder expects.

    Single shared replacement for the two ``_ring_ordered_row`` closures that
    were duplicated in the pyradiosky and skyh5 HEALPix loaders (spec item B8).
    The branch precedence is, in order:

    1. **builder** — when ``builder_handles_scatter`` is true the downstream
       ``build_healpix_from_stokes_cube`` performs the sparse scatter itself
       (it is handed ``hpx_inds``), so the stored row is returned unchanged.
    2. **pix** — otherwise, when an explicit RING-ordered pixel-index array
       ``pix`` is given, the row is densely scattered via
       :func:`ring_ordered_row` (``full[pix] = row``).
    3. **nest** — otherwise, when the input is NEST-ordered, it is reordered to
       RING with ``healpy.reorder(..., n2r=True)``.
    4. **passthrough** — otherwise the row is already dense and RING-ordered and
       is returned as-is.

    Parameters
    ----------
    values : np.ndarray
        Stored Stokes values for one channel (file order).
    builder_handles_scatter : bool
        True when the downstream cube builder owns the sparse scatter
        (``builder_hpx_inds is not None`` at the call site).
    pix : np.ndarray, optional
        RING-ordered HEALPix pixel index for each stored value, or ``None``.
        Used only when ``builder_handles_scatter`` is false.
    npix : int
        Length of the dense output row (``12 * nside**2``).
    is_nested : bool
        Whether a dense input row is NEST-ordered (reordered to RING when so).

    Returns
    -------
    np.ndarray
        The row in the RING-ordered layout the cube builder consumes (float64,
        or the values' dtype when it is wider).
    """
    row = np.asarray(values)
    row = row.astype(np.result_type(np.float64, row.dtype), copy=False)
    if builder_handles_scatter:
        return row
    if pix is not None:
        return ring_ordered_row(row, pix, npix)
    if is_nested:
        return hp.reorder(row, n2r=True)
    return row
