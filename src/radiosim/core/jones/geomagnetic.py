"""Ionospheric Faraday rotation from the slant TEC and a geomagnetic field model.

The rotation measure of a cold magnetized column is

    RM = K_F Int n_e B_par dl,   K_F = e^3 / (8 pi^2 eps_0 m_e^2 c^3)
                                     = 2.6312e-13 rad m^-2 per (m^-3 T m),

with ``B_par`` the component of the field **along the direction of propagation,
positive toward the observer**.  With every electron on the thin shell of the
``Z`` term the integral is a product at one point:

    RM = K_F sTEC B_par(pierce point).

A positive ``RM`` raises the IAU position angle (North through East) by
``RM lambda^2``, the sense of the sky model's source rotation measures and of the
``F`` matrix of ``Z``.  In the northern hemisphere the field points down, toward
an observer looking up, so the ionospheric ``RM`` near zenith is positive there
and negative in the south.

The field model
---------------
IGRF-14: the potential

    V = a sum_{n=1}^{13} (a/r)^(n+1) sum_{m=0}^{n}
        (g_nm cos m phi + h_nm sin m phi) P_nm(cos theta)

with Schmidt semi-normalized ``P_nm``, ``a = 6371.2 km`` and geocentric
``(r, theta, phi)``; ``B = -grad V``.  The coefficients are IAGA's own table
(``geomagnetic_data/igrf14coeffs.txt``, checked against its SHA-256 on every
load).  Between the five-year epochs they are linear in decimal year, and after
2025.0 they follow the table's secular variation to 2030.0, which is how the
IGRF is defined.  The table is not extrapolated outside 1900.0 to 2030.0.

``B_phi`` is summed over ``P_nm / sin(theta)``, which has its own recursion, so no
term is divided by ``sin(theta)`` and the poles need no special case.

Where the field is read
-----------------------
``geocentric``
    The Earth of the thin-shell mapping itself: a sphere of the shell's base
    radius, the site at its geocentric latitude, the antenna's East, North and
    Up about the geocentric vertical.  The pierce point is at the radius
    ``R + h``.
``geodetic``
    The WGS84 Earth: the antenna at its true position, its East, North and Up
    about the ellipsoid's normal, and the pierce point where the true ray
    reaches the height ``h`` above the ellipsoid.

The two differ by the flattening: up to 0.19 degrees in latitude and in the
direction of the vertical, and up to 14 km in radius.

References
----------
IAGA Working Group V-MOD (2024), IGRF-14, doi:10.5281/zenodo.14218973.
Thompson, Moran & Swenson (2017), 3rd ed., Section 13.3 -- Faraday rotation.
Sotomayor-Beltran et al. (2013), A&A 552, A58 -- thin-shell ionospheric RM.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any, Final, Literal, TypeAlias

import numpy as np
import numpy.typing as npt

from radiosim.core.jones.ionex import (
    WGS84_FLATTENING,
    WGS84_SEMI_MAJOR_AXIS_M,
    site_ecef_frame,
)
from radiosim.core.jones.plasma import FARADAY_CONSTANT_RAD_PER_T, TECU_PER_M2

__all__ = [
    "GEOMAGNETIC_FARADAY_CONVENTION",
    "IGRF14_SHA256",
    "IGRF_REFERENCE_RADIUS_M",
    "GaussCoefficients",
    "PierceCoordinates",
    "ResolvedGeomagneticFaraday",
    "SlantChoice",
    "decimal_year",
    "field_ecef_nt",
    "igrf14",
    "rotation_measure_rad_m2",
]

#: The convention literal of the derived rotation, recorded in the term's config.
GEOMAGNETIC_FARADAY_CONVENTION: Final[str] = "radiosim.ionosphere.faraday-from-tec.v1"

#: SHA-256 of IAGA's unmodified ``igrf14coeffs.txt``.
IGRF14_SHA256: Final[str] = (
    "8f8d88403028fc4ee92c4f38d97b46e0a87e2cfc496045b43c9e26c1d6b0903c"
)

#: ``a`` of the IGRF potential, in metres.
IGRF_REFERENCE_RADIUS_M: Final[float] = 6_371_200.0

_IGRF14_PATH: Final[Path] = (
    Path(__file__).with_name("geomagnetic_data") / "igrf14coeffs.txt"
)

#: The frame in which the pierce point is found; see the module docstring.
PierceCoordinates: TypeAlias = Literal["geocentric", "geodetic"]

#: Which slant factor multiplies the vertical column in ``RM``.
SlantChoice: TypeAlias = Literal["screen_slant_mapping", "thin_shell"]


@dataclass(frozen=True, eq=False)
class GaussCoefficients:
    """Schmidt semi-normalized Gauss coefficients at a set of epochs.

    Parameters
    ----------
    epochs
        Decimal years, strictly increasing.
    g_nt, h_nt
        ``(n_epoch, N + 1, N + 1)`` arrays indexed ``[epoch, n, m]``, in nT.
        Linear in decimal year between epochs.
    """

    epochs: npt.NDArray[np.float64]
    g_nt: npt.NDArray[np.float64]
    h_nt: npt.NDArray[np.float64]

    def __post_init__(self) -> None:
        epochs = np.array(self.epochs, dtype=np.float64)
        g = np.array(self.g_nt, dtype=np.float64)
        h = np.array(self.h_nt, dtype=np.float64)
        if epochs.ndim != 1 or epochs.size < 1 or bool(np.any(np.diff(epochs) <= 0.0)):
            raise ValueError("GaussCoefficients epochs must be strictly increasing")
        if g.ndim != 3 or g.shape[0] != epochs.size or g.shape[1] != g.shape[2]:
            raise ValueError("GaussCoefficients g_nt must be (n_epoch, N + 1, N + 1)")
        if h.shape != g.shape or not bool(
            np.isfinite(g).all() and np.isfinite(h).all()
        ):
            raise ValueError("GaussCoefficients h_nt must match g_nt, all finite")
        for name, array in (("epochs", epochs), ("g_nt", g), ("h_nt", h)):
            array.setflags(write=False)
            object.__setattr__(self, name, array)

    def at(
        self, year: float
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Return ``(g, h)`` at a decimal year inside the epochs."""
        epochs = self.epochs
        value = float(year)
        if not float(epochs[0]) <= value <= float(epochs[-1]):
            raise ValueError(
                f"decimal year {value} is outside the geomagnetic model, "
                f"{float(epochs[0])} to {float(epochs[-1])}; it is not extrapolated"
            )
        if epochs.size == 1:
            return self.g_nt[0], self.h_nt[0]
        low = min(
            int(np.searchsorted(epochs, value, side="right")) - 1, epochs.size - 2
        )
        weight = (value - float(epochs[low])) / float(epochs[low + 1] - epochs[low])
        return (
            (1.0 - weight) * self.g_nt[low] + weight * self.g_nt[low + 1],
            (1.0 - weight) * self.h_nt[low] + weight * self.h_nt[low + 1],
        )


@lru_cache(maxsize=1)
def igrf14() -> GaussCoefficients:
    """Return the IGRF-14 coefficients, 1900.0 to 2030.0.

    The last epoch, 2030.0, is the 2025.0 column plus five years of the table's
    secular variation (degrees 1 to 8; zero above).
    """
    raw = _IGRF14_PATH.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != IGRF14_SHA256:
        raise RuntimeError(
            f"{_IGRF14_PATH} has SHA-256 {digest}, not the official IGRF-14 table's"
        )
    rows = [line.split() for line in raw.decode("ascii").splitlines()]
    header = next(row for row in rows if row[:1] == ["g/h"])
    epochs = [float(value) for value in header[3:-1]]
    size = 14
    g = np.zeros((len(epochs) + 1, size, size), dtype=np.float64)
    h = np.zeros_like(g)
    for row in rows:
        if row[:1] not in (["g"], ["h"]):
            continue
        n, m = int(row[1]), int(row[2])
        values = [float(value) for value in row[3:]]
        target = g if row[0] == "g" else h
        target[:-1, n, m] = values[:-1]
        target[-1, n, m] = values[-2] + 5.0 * values[-1]
    return GaussCoefficients(
        epochs=np.array([*epochs, epochs[-1] + 5.0]), g_nt=g, h_nt=h
    )


def decimal_year(time_mjd: float) -> float:
    """Return the decimal year of a UTC Modified Julian Date.

    ``year + (t - start of year) / (length of the year)``, the IGRF's own time
    argument.  Days are 86400 s long here: a leap second is 3e-8 year.
    """
    moment = datetime(1858, 11, 17) + timedelta(days=float(time_mjd))
    start = datetime(moment.year, 1, 1)
    length = datetime(moment.year + 1, 1, 1) - start
    return moment.year + (moment - start) / length


def field_ecef_nt(
    g_nt: npt.NDArray[np.float64],
    h_nt: npt.NDArray[np.float64],
    position_ecef_m: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Return ``B = -grad V`` at Earth-fixed positions, in nT.

    Parameters
    ----------
    g_nt, h_nt
        ``(N + 1, N + 1)`` Gauss coefficients indexed ``[n, m]``.
    position_ecef_m
        ``(..., 3)`` geocentric Cartesian positions, in metres.

    Returns
    -------
    ndarray
        ``(..., 3)`` field components on the same Cartesian axes.
    """
    position = np.asarray(position_ecef_m, dtype=np.float64)
    x, y, z = position[..., 0], position[..., 1], position[..., 2]
    axial = np.hypot(x, y)
    radius = np.hypot(axial, z)
    cosine, sine = z / radius, axial / radius
    longitude = np.arctan2(y, x)
    order = g_nt.shape[0] - 1
    ratio = IGRF_REFERENCE_RADIUS_M / radius

    b_r = np.zeros_like(radius)
    b_theta = np.zeros_like(radius)
    b_phi = np.zeros_like(radius)
    powers = [ratio ** (n + 2) for n in range(order + 1)]
    # ``legendre[n]`` is P_n0 for m = 0 and P_nm / sin(theta) for m >= 1, by the
    # standard forward recursion in degree at fixed order.
    sectoral = np.ones_like(radius)
    for m in range(order + 1):
        if m >= 2:
            sectoral = math.sqrt((2 * m - 1) / (2 * m)) * sine * sectoral
        legendre: list[npt.NDArray[np.float64]] = [np.zeros_like(radius)] * (order + 1)
        legendre[m] = sectoral
        for n in range(m + 1, order + 1):
            value = (2 * n - 1) * cosine * legendre[n - 1]
            if n - 2 >= m:
                value = value - math.sqrt((n - 1) * (n - 1) - m * m) * legendre[n - 2]
            legendre[n] = value / math.sqrt(n * n - m * m)
        cos_m, sin_m = np.cos(m * longitude), np.sin(m * longitude)
        for n in range(max(m, 1), order + 1):
            g, h = float(g_nt[n, m]), float(h_nt[n, m])
            if g == 0.0 and h == 0.0:
                continue
            even = g * cos_m + h * sin_m
            if m == 0:
                b_r += powers[n] * (n + 1) * even * legendre[n]
                # dP_n0/dtheta = (n cos P_n0 - n P_(n-1)0) / sin, written below
                # without the division, as -sqrt(n (n + 1) / 2) P_n1.
                continue
            b_r += powers[n] * (n + 1) * even * legendre[n] * sine
            slope = n * cosine * legendre[n]
            if n - 1 >= m:
                slope = slope - math.sqrt(n * n - m * m) * legendre[n - 1]
            b_theta -= powers[n] * even * slope
            b_phi += powers[n] * m * (g * sin_m - h * cos_m) * legendre[n]
        if m == 1:
            for n in range(1, order + 1):
                zonal = float(g_nt[n, 0])
                b_theta += (
                    powers[n]
                    * zonal
                    * math.sqrt(n * (n + 1) / 2.0)
                    * legendre[n]
                    * sine
                )
    cos_l, sin_l = np.cos(longitude), np.sin(longitude)
    horizontal = b_r * sine + b_theta * cosine
    return np.stack(
        [
            horizontal * cos_l - b_phi * sin_l,
            horizontal * sin_l + b_phi * cos_l,
            b_r * cosine - b_theta * sine,
        ],
        axis=-1,
    )


def rotation_measure_rad_m2(
    slant_tec_tecu: Any, field_toward_observer_nt: Any
) -> npt.NDArray[np.float64]:
    """Return ``K_F sTEC B_par`` in rad m^-2, for TECU and nT."""
    column = np.asarray(slant_tec_tecu, dtype=np.float64) * TECU_PER_M2
    field = np.asarray(field_toward_observer_nt, dtype=np.float64) * 1.0e-9
    measure: npt.NDArray[np.float64] = FARADAY_CONSTANT_RAD_PER_T * column * field
    return measure


def _ellipsoid_height_and_normal(
    position: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return the WGS84 height and the outward unit normal at ECEF positions.

    The geodetic latitude is the fixed point of
    ``tan(phi) = (z + e^2 N(phi) sin(phi)) / p``, iterated to convergence; each
    step gains a factor of about ``e^2 = 0.0067``.
    """
    e2 = WGS84_FLATTENING * (2.0 - WGS84_FLATTENING)
    axial = np.hypot(position[..., 0], position[..., 1])
    z = position[..., 2]
    latitude = np.arctan2(z, axial * (1.0 - e2))
    for _ in range(10):
        sine = np.sin(latitude)
        prime = WGS84_SEMI_MAJOR_AXIS_M / np.sqrt(1.0 - e2 * sine**2)
        latitude = np.arctan2(z + e2 * prime * sine, axial)
    sine, cosine = np.sin(latitude), np.cos(latitude)
    prime = WGS84_SEMI_MAJOR_AXIS_M / np.sqrt(1.0 - e2 * sine**2)
    # Valid at every latitude, unlike ``p / cos(phi) - N``.
    height = axial * cosine + z * sine - prime * (1.0 - e2 * sine**2)
    longitude = np.arctan2(position[..., 1], position[..., 0])
    normal = np.stack(
        [cosine * np.cos(longitude), cosine * np.sin(longitude), sine], axis=-1
    )
    return height, normal


class ResolvedGeomagneticFaraday:
    """The resolved ``jones.Z.faraday_from_tec`` block.

    Parameters
    ----------
    coefficients, field_model
        The Gauss coefficients and the name that identifies them.
    fixed_decimal_year
        The one epoch of the field, or ``None`` to read it at each sample's date.
    pierce_coordinates
        ``geocentric`` or ``geodetic``; see the module docstring.
    field_height_m
        The height of the layer at which the field is read, in metres.
    base_radius_m
        The radius of the ``geocentric`` sphere the height is measured from: the
        screen's own.
    slant_tec
        ``screen_slant_mapping`` or ``thin_shell``.
    latitude_deg, longitude_deg, height_m
        The array reference position, WGS84 geodetic.
    antenna_positions_enu_m
        ``(n_antenna_rows, 3)`` topocentric positions, in metres.
    """

    def __init__(
        self,
        *,
        coefficients: GaussCoefficients,
        field_model: str,
        fixed_decimal_year: float | None,
        pierce_coordinates: PierceCoordinates,
        field_height_m: float,
        base_radius_m: float,
        slant_tec: SlantChoice,
        latitude_deg: float,
        longitude_deg: float,
        height_m: float,
        antenna_positions_enu_m: Any,
    ) -> None:
        height = float(field_height_m)
        radius = float(base_radius_m)
        if not (math.isfinite(height) and height > 0.0):
            raise ValueError("field_height_m must be positive")
        if not (math.isfinite(radius) and radius > 0.0):
            raise ValueError("base_radius_m must be positive")
        enu = np.array(antenna_positions_enu_m, dtype=np.float64)
        if enu.ndim != 2 or enu.shape[1] != 3 or not bool(np.isfinite(enu).all()):
            raise ValueError("antenna_positions_enu_m must be finite, (n, 3)")
        self._coefficients = coefficients
        self._field_model = str(field_model)
        self._fixed_year = (
            None if fixed_decimal_year is None else float(fixed_decimal_year)
        )
        if self._fixed_year is not None:
            _ = coefficients.at(self._fixed_year)
        self._pierce_coordinates: PierceCoordinates = pierce_coordinates
        self._field_height_m = height
        self._base_radius_m = radius
        self._slant_tec: SlantChoice = slant_tec
        origin, axes = site_ecef_frame(
            latitude_deg=latitude_deg, longitude_deg=longitude_deg, height_m=height_m
        )
        if pierce_coordinates == "geocentric":
            geocentric_latitude = math.degrees(
                math.atan2(float(origin[2]), math.hypot(origin[0], origin[1]))
            )
            # The axes of a frame whose vertical is the geocentric radius.
            _, axes = site_ecef_frame(
                latitude_deg=geocentric_latitude,
                longitude_deg=longitude_deg,
                height_m=0.0,
            )
            origin = radius * axes[2]
        self._axes = axes
        self._antennas_ecef_m: npt.NDArray[np.float64] = origin + enu @ axes
        self._axes.setflags(write=False)
        self._antennas_ecef_m.setflags(write=False)

    @property
    def slant_tec(self) -> SlantChoice:
        """Which slant factor the rotation measure uses."""
        return self._slant_tec

    @property
    def n_antenna_rows(self) -> int:
        """The number of antenna rows the pierce points are known for."""
        return int(self._antennas_ecef_m.shape[0])

    def _rays(self, alt_rad: Any, az_rad: Any) -> npt.NDArray[np.float64]:
        altitude = np.asarray(alt_rad, dtype=np.float64)
        azimuth = np.asarray(az_rad, dtype=np.float64)
        cosine = np.cos(altitude)
        enu = np.stack(
            [cosine * np.sin(azimuth), cosine * np.cos(azimuth), np.sin(altitude)],
            axis=-1,
        )
        return enu @ self._axes

    def pierce_points_ecef_m(
        self, row: int, alt_rad: Any, az_rad: Any
    ) -> npt.NDArray[np.float64]:
        """Return the Earth-fixed positions at which the field is read."""
        ray = self._rays(alt_rad, az_rad)
        origin = self._antennas_ecef_m[row]
        along = ray @ origin
        radius = self._base_radius_m + self._field_height_m
        if self._pierce_coordinates == "geodetic":
            # Start on the sphere through the layer above the antenna.
            radius = float(np.linalg.norm(origin)) + self._field_height_m
        distance = -along + np.sqrt(along**2 + radius**2 - float(origin @ origin))
        point = origin + distance[..., None] * ray
        if self._pierce_coordinates == "geodetic":
            for _ in range(8):
                height, normal = _ellipsoid_height_and_normal(point)
                rate = np.sum(normal * ray, axis=-1)
                distance = distance + (self._field_height_m - height) / rate
                point = origin + distance[..., None] * ray
        return point

    def field_toward_observer_nt(
        self, row: int, alt_rad: Any, az_rad: Any, time_mjd: float
    ) -> npt.NDArray[np.float64]:
        """Return ``B_par`` per direction in nT, positive toward the observer."""
        year = decimal_year(time_mjd) if self._fixed_year is None else self._fixed_year
        g, h = self._coefficients.at(year)
        field = field_ecef_nt(g, h, self.pierce_points_ecef_m(row, alt_rad, az_rad))
        # The ray points from the observer to the source; propagation is opposite.
        return -np.sum(field * self._rays(alt_rad, az_rad), axis=-1)

    def as_config(self) -> dict[str, object]:
        """Return the JSON-safe record of the derived rotation."""
        return {
            "convention": GEOMAGNETIC_FARADAY_CONVENTION,
            "field_model": self._field_model,
            "field_epoch": (
                "observation_time" if self._fixed_year is None else self._fixed_year
            ),
            "pierce_point_coordinates": self._pierce_coordinates,
            "field_height_m": self._field_height_m,
            "base_radius_m": self._base_radius_m,
            "slant_tec": self._slant_tec,
        }
