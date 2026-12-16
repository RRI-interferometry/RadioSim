"""Independent oracle for moving linear polarization along a great circle.

Built from Rodrigues' rotation formula and plain vectors, without any RadioSim
import, so it can judge the package's own transport.
"""

from __future__ import annotations

import healpy as hp
import numpy as np


def _position_north_east(lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, ...]:
    position = np.stack(
        (np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)), axis=-1
    )
    north = np.stack(
        (-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)), axis=-1
    )
    east = np.stack((-np.sin(lon), np.cos(lon), np.zeros_like(lon)), axis=-1)
    return position, north, east


def moved_polarization(
    linear: np.ndarray,
    lon: np.ndarray,
    lat: np.ndarray,
    target_lon: np.ndarray,
    target_lat: np.ndarray,
) -> np.ndarray:
    """Return ``Q + iU`` after its direction is carried to the target point.

    The unit vector along the polarization, ``cos(chi) N + sin(chi) E``, is
    rotated rigidly about the normal of the great circle from source to target,
    by the arc between them, and its position angle is read there.
    """
    linear = np.asarray(linear, dtype=complex)
    source, north, east = _position_north_east(lon, lat)
    target, target_north, target_east = _position_north_east(target_lon, target_lat)
    normal = np.cross(source, target)
    sine = np.linalg.norm(normal, axis=-1, keepdims=True)
    cosine = np.sum(source * target, axis=-1, keepdims=True)
    axis = normal / np.where(sine == 0.0, 1.0, sine)
    chi = 0.5 * np.angle(linear)[..., None]
    direction = np.cos(chi) * north + np.sin(chi) * east
    moved = (
        direction * cosine
        + np.cross(np.broadcast_to(axis, direction.shape), direction) * sine
        + axis * np.sum(axis * direction, axis=-1, keepdims=True) * (1.0 - cosine)
    )
    angle = np.arctan2(
        np.sum(moved * target_east, axis=-1), np.sum(moved * target_north, axis=-1)
    )
    return np.abs(linear) * np.exp(2j * angle)


def at_pixel_centre(
    linear: np.ndarray, lon: np.ndarray, lat: np.ndarray, nside: int
) -> np.ndarray:
    """``Q + iU`` of each source in the basis of its RING pixel's centre."""
    theta, phi = hp.pix2ang(nside, hp.ang2pix(nside, np.pi / 2 - lat, lon))
    return moved_polarization(linear, lon, lat, phi, np.pi / 2 - theta)
