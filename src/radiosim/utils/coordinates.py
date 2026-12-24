"""Coordinate-system helpers for RA/Dec, sidereal time, contour extraction,
and polyline wrapping.

Pure numpy (with a lazy ``matplotlib.pyplot`` import inside
``extract_contour_segments``).  No radiosim imports — safe to use from any
layer without creating cycles.
"""

from __future__ import annotations

import numpy as np

SIDEREAL_DAY_SECONDS = 86164.0905
SIDEREAL_DEG_PER_SECOND = 360.0 / SIDEREAL_DAY_SECONDS


def normalize_ra_deg(ra_deg: np.ndarray | float) -> np.ndarray | float:
    """Normalise right ascension to ``[-180, 180]`` degrees."""
    arr = np.asarray(ra_deg, dtype=float)
    norm = ((arr + 180.0) % 360.0) - 180.0
    if np.isscalar(ra_deg):
        return float(norm)
    return norm


def wrap_ra_deg(ra_deg: np.ndarray | float) -> np.ndarray | float:
    """Wrap right ascension to ``[0, 360)`` degrees."""
    arr = np.asarray(ra_deg, dtype=float) % 360.0
    if np.isscalar(ra_deg):
        return float(arr)
    return arr


def ra_deg_to_sidereal_hours(ra_deg: np.ndarray | float) -> np.ndarray | float:
    """Convert wrapped RA to sidereal hours in ``[-12, 12]``."""
    hours = normalize_ra_deg(ra_deg) / 15.0
    if np.isscalar(ra_deg):
        return float(hours)
    return hours


def axis_from_ra_deg(ra_deg: np.ndarray | float, x_axis: str) -> np.ndarray | float:
    """Map RA degrees to a plot x-axis."""
    if x_axis == "ra":
        return normalize_ra_deg(ra_deg)
    if x_axis == "lst":
        return ra_deg_to_sidereal_hours(ra_deg)
    raise ValueError(f"Unknown x_axis={x_axis!r}")


def circular_interval_width_deg(start_deg: float, end_deg: float) -> float:
    """Angular width from start to end on a wrapped circle."""
    width = wrap_ra_deg(end_deg) - wrap_ra_deg(start_deg)
    if width < 0:
        width += 360.0
    return float(width)


def unwrap_interval_end_deg(start_deg: float, end_deg: float) -> float:
    """Return an end angle unwrapped to be >= start."""
    width = circular_interval_width_deg(start_deg, end_deg)
    return float(start_deg + width)


def grid_extent(axis_values: np.ndarray) -> tuple[float, float]:
    """Return ``(start, width)`` using cell edges for a uniform 1-D grid."""
    if len(axis_values) == 1:
        return float(axis_values[0] - 0.5), 1.0
    step = float(axis_values[1] - axis_values[0])
    start = float(axis_values[0] - step / 2.0)
    width = float(step * len(axis_values))
    return start, width


def _local_components(
    ra_deg: np.ndarray | float,
    dec_deg: np.ndarray | float,
    origin_ra_deg: np.ndarray | float,
    origin_dec_deg: np.ndarray | float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return a direction's unit vector along the origin's east, north and up.

    The differences are taken in degrees, where they are exact for nearby
    directions, and north is written without subtracting two nearly equal
    products, so all three components keep their relative precision as the
    direction approaches the origin, its antipode, or a pole.
    """
    delta_ra = np.asarray(ra_deg, dtype=float) - np.asarray(origin_ra_deg, dtype=float)
    delta_ra = np.deg2rad(delta_ra - 360.0 * np.round(delta_ra / 360.0))
    delta_dec = np.deg2rad(
        np.asarray(dec_deg, dtype=float) - np.asarray(origin_dec_deg, dtype=float)
    )
    sum_dec = np.deg2rad(
        np.asarray(dec_deg, dtype=float) + np.asarray(origin_dec_deg, dtype=float)
    )
    dec = np.deg2rad(dec_deg)
    origin_dec = np.deg2rad(origin_dec_deg)
    east = np.cos(dec) * np.sin(delta_ra)
    near = np.cos(dec) * np.sin(origin_dec)
    # Measure the turn in right ascension from the closer of the origin's two
    # meridians: sin(dec -+ dec0) is then the whole of north on it.
    half = np.abs(delta_ra) / 2.0
    north = np.where(
        half <= np.pi / 4.0,
        np.sin(delta_dec) + 2.0 * near * np.sin(half) ** 2,
        np.sin(sum_dec) - 2.0 * near * np.cos(half) ** 2,
    )
    up = np.sin(dec) * np.sin(origin_dec) + np.cos(dec) * np.cos(origin_dec) * np.cos(
        delta_ra
    )
    return east, north, up


def angular_separation_deg(
    ra1_deg: np.ndarray | float,
    dec1_deg: np.ndarray | float,
    ra2_deg: np.ndarray | float,
    dec2_deg: np.ndarray | float,
) -> np.ndarray:
    """Great-circle separation in degrees, in ``[0, 180]``.

    The angle is an ``atan2`` of the sine and the cosine of the separation, so
    it stays accurate near 0 and near 180 degrees, where the cosine alone
    cannot resolve less than a few milliarcseconds.
    """
    east, north, up = _local_components(ra2_deg, dec2_deg, ra1_deg, dec1_deg)
    return np.rad2deg(np.arctan2(np.hypot(east, north), up))


def radec_to_za_az(
    ra_deg: np.ndarray,
    dec_deg: np.ndarray,
    zenith_ra_deg: float,
    zenith_dec_deg: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert RA/Dec coordinates to zenith angle and azimuth.

    Both are in radians; azimuth runs from north through east in ``[0, 2 pi)``
    and is 0 at the exact zenith.  At a site on a pole, where every direction is
    south or north, azimuth is the limit of a site approaching the pole along
    the meridian ``zenith_ra_deg``, the local sidereal time: at the south pole
    ``ra - zenith_ra``, at the north pole ``180 deg - (ra - zenith_ra)``.
    """
    east, north, up = _local_components(ra_deg, dec_deg, zenith_ra_deg, zenith_dec_deg)
    za_rad = np.arctan2(np.hypot(east, north), up)
    az_rad = np.arctan2(east, north) % (2.0 * np.pi)
    # A tiny negative azimuth rounds to 2 pi in the modulo.
    az_rad = np.where(az_rad >= 2.0 * np.pi, 0.0, az_rad)
    return za_rad, az_rad


def extract_contour_segments(
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    values: np.ndarray,
    levels: list[float],
) -> tuple[tuple[np.ndarray, ...], ...]:
    """Extract contour segments from a regular 2-D grid."""
    import matplotlib.pyplot as plt

    x_mesh, y_mesh = np.meshgrid(x_grid, y_grid)
    fig, ax = plt.subplots()
    contours: list[tuple[np.ndarray, ...]] = []
    try:
        for level in levels:
            cs = ax.contour(x_mesh, y_mesh, values, levels=[level])
            segments: list[np.ndarray] = []
            if hasattr(cs, "get_paths"):
                for path in cs.get_paths():
                    # ``Path.vertices`` is an ndarray (the stub says ArrayLike);
                    # asarray returns that same array.
                    vertices = np.asarray(path.vertices)
                    if len(vertices) > 1:
                        segments.append(vertices.copy())
            elif hasattr(cs, "collections"):
                for collection in cs.collections:
                    for path in collection.get_paths():
                        if len(path.vertices) > 1:
                            segments.append(path.vertices.copy())
            contours.append(tuple(segments))
    finally:
        plt.close(fig)
    return tuple(contours)


def split_wrapped_path(
    x_values: np.ndarray,
    y_values: np.ndarray,
    boundary: float,
) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    """Split a polyline when it jumps across a wrapped axis."""
    if len(x_values) <= 1:
        return ((x_values, y_values),)

    jumps = np.where(np.abs(np.diff(x_values)) > boundary)[0]
    if len(jumps) == 0:
        return ((x_values, y_values),)

    segments: list[tuple[np.ndarray, np.ndarray]] = []
    start = 0
    for jump in jumps:
        stop = jump + 1
        if stop - start > 1:
            segments.append((x_values[start:stop], y_values[start:stop]))
        start = stop
    if len(x_values) - start > 1:
        segments.append((x_values[start:], y_values[start:]))
    return tuple(segments)
