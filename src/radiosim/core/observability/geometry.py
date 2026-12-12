"""Observability-specific geometry helpers tied to ``BeamSkyProjection``.

Every sky direction the observability planner and the drift-scan lightcurve
compare with the beam goes through one transform: Astropy's pressure-zero
``ICRS -> AltAz`` at the sample's UTC instant and the resolved site, the
transform both direct-sum solvers use.  The zenith of an instant is the
inverse image of ``alt = 90 deg`` under that transform, so it carries
precession, nutation, polar motion, aberration and the difference between
geodetic and astronomical latitude, instead of reading the apparent sidereal
time and the geodetic latitude as ICRS coordinates.  The callers run it under
the pinned IERS table (:func:`radiosim.core.iers.pinned_earth_orientation`).

Beam displays and the half-power footprint are relative to the beam's true
peak over the visible hemisphere (:func:`reference_beam_peak_power`), not to
the largest value a display grid happens to sample.

General coordinate-system helpers (``wrap_ra_deg``, ``angular_separation_deg``,
``split_wrapped_path``, etc.) live in :mod:`radiosim.utils.coordinates`.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from importlib import import_module
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np

from radiosim.core.beam import (
    BeamDisplayNormalizationError,
    BeamSystem,
    NonFiniteBeamResponseError,
)
from radiosim.core.instrument import AntennaId, ResolvedEarthLocation
from radiosim.core.jones.beam.projection import BeamSkyProjection

if TYPE_CHECKING:
    from radiosim.backends.base import ArrayBackend

#: Mean sidereal days per UT1 day; seeds the LST anchoring search only.
_SIDEREAL_RATE = 1.002737909350795
_LST_ANCHOR_TOLERANCE_HOURS = 1e-10


def _evaluate_reference_power(
    *,
    beam_system: BeamSystem,
    reference_antenna: AntennaId,
    zenith_angle_rad: np.ndarray,
    azimuth_rad: np.ndarray,
    frequency_hz: float,
    time_mjd: float,
    backend: ArrayBackend | None = None,
) -> np.ndarray:
    """Evaluate canonical unpolarized power as ``0.5 trace(J J^H)``."""
    if type(beam_system) is not BeamSystem:
        raise TypeError("beam_system must be an exact BeamSystem")
    if type(reference_antenna) is not AntennaId:
        raise TypeError("reference_antenna must be an exact AntennaId")
    if type(frequency_hz) is not float or not np.isfinite(frequency_hz):
        raise TypeError("frequency_hz must be an exact finite float")
    if type(time_mjd) is not float or not np.isfinite(time_mjd):
        raise TypeError("time_mjd must be an exact finite float")

    za = np.asarray(zenith_angle_rad, dtype=np.float64)
    az = np.asarray(azimuth_rad, dtype=np.float64)
    if za.shape != az.shape:
        raise ValueError("zenith_angle_rad and azimuth_rad must have matching shapes")
    if not np.all(np.isfinite(za)) or not np.all(np.isfinite(az)):
        raise NonFiniteBeamResponseError(
            "Observability directions must contain only finite angles."
        )

    altitude = np.pi / 2.0 - za
    jones = beam_system.evaluate_jones(
        reference_antenna,
        altitude_rad=altitude.reshape(-1),
        azimuth_rad=az.reshape(-1),
        frequency_hz=frequency_hz,
        time_mjd=time_mjd,
        backend=backend,
    )
    host_jones = np.asarray(jones)
    expected_shape = (za.size, 2, 2)
    if host_jones.shape != expected_shape:
        raise NonFiniteBeamResponseError(
            "BeamSystem returned Jones shape "
            f"{host_jones.shape}; expected {expected_shape}."
        )
    if not np.all(np.isfinite(host_jones)):
        raise NonFiniteBeamResponseError(
            "BeamSystem returned a non-finite observability Jones response."
        )
    power = 0.5 * np.sum(np.abs(host_jones) ** 2, axis=(-2, -1))
    power = np.asarray(power, dtype=np.float64)
    power[altitude.reshape(-1) < 0.0] = 0.0
    if not np.all(np.isfinite(power)):
        raise NonFiniteBeamResponseError(
            "Canonical observability beam power is non-finite."
        )
    return power.reshape(za.shape)


def _earth_location(location: ResolvedEarthLocation) -> Any:
    if type(location) is not ResolvedEarthLocation:
        raise TypeError("location must be an exact ResolvedEarthLocation")
    u: Any = import_module("astropy.units")
    coordinates: Any = import_module("astropy.coordinates")
    return coordinates.EarthLocation.from_geodetic(
        location.longitude_deg * u.deg,
        location.latitude_deg * u.deg,
        location.height_m * u.m,
    )


def _altaz_frame(location: ResolvedEarthLocation, utc_mjd: float | np.ndarray) -> Any:
    u: Any = import_module("astropy.units")
    coordinates: Any = import_module("astropy.coordinates")
    time_module: Any = import_module("astropy.time")
    return coordinates.AltAz(
        obstime=time_module.Time(utc_mjd, format="mjd", scale="utc"),
        location=_earth_location(location),
        pressure=0.0 * u.hPa,
    )


def topocentric_za_az(
    ra_deg: np.ndarray,
    dec_deg: np.ndarray,
    *,
    location: ResolvedEarthLocation,
    utc_mjd: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return zenith angle and azimuth (radians) of ICRS directions at one instant.

    Astropy's pressure-zero ``ICRS -> AltAz`` at UTC MJD ``utc_mjd`` and the
    resolved site.  Azimuth runs from North through East, the convention
    :meth:`radiosim.core.beam.BeamSystem.evaluate_jones` reads.
    """
    if type(utc_mjd) is not float or not math.isfinite(utc_mjd):
        raise TypeError("utc_mjd must be an exact finite float")
    u: Any = import_module("astropy.units")
    coordinates: Any = import_module("astropy.coordinates")
    ra = np.asarray(ra_deg, dtype=np.float64)
    dec = np.asarray(dec_deg, dtype=np.float64)
    if ra.shape != dec.shape:
        raise ValueError("ra_deg and dec_deg must have matching shapes")
    icrs = coordinates.SkyCoord(
        ra=ra.reshape(-1) * u.deg,
        dec=dec.reshape(-1) * u.deg,
        frame="icrs",
    )
    horizontal = icrs.transform_to(_altaz_frame(location, utc_mjd))
    za = (np.pi / 2.0) - np.asarray(horizontal.alt.rad, dtype=np.float64)
    az = np.asarray(horizontal.az.rad, dtype=np.float64) % (2.0 * np.pi)
    return za.reshape(ra.shape), az.reshape(ra.shape)


def zenith_icrs_deg(
    *,
    location: ResolvedEarthLocation,
    utc_mjd: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the ICRS RA in ``[-180, 180)`` and Dec of the zenith, in degrees.

    The zenith of each instant is the ICRS direction whose pressure-zero
    ``AltAz`` altitude is exactly 90 degrees at the resolved site.
    """
    u: Any = import_module("astropy.units")
    coordinates: Any = import_module("astropy.coordinates")
    instants = np.atleast_1d(np.asarray(utc_mjd, dtype=np.float64))
    if instants.ndim != 1 or not np.all(np.isfinite(instants)):
        raise ValueError("utc_mjd must be a finite one-dimensional array")
    zenith = coordinates.SkyCoord(
        az=np.zeros(instants.shape) * u.deg,
        alt=np.full(instants.shape, 90.0) * u.deg,
        frame=_altaz_frame(location, instants),
    ).transform_to(coordinates.ICRS())
    ra = (np.asarray(zenith.ra.deg, dtype=np.float64) + 180.0) % 360.0 - 180.0
    dec = np.asarray(zenith.dec.deg, dtype=np.float64)
    return ra, dec


def apparent_lst_hours(
    *,
    location: ResolvedEarthLocation,
    utc_mjd: np.ndarray,
) -> np.ndarray:
    """Return the local apparent sidereal time, in hours, of each UTC instant."""
    time_module: Any = import_module("astropy.time")
    instants = np.atleast_1d(np.asarray(utc_mjd, dtype=np.float64))
    times = time_module.Time(
        instants,
        format="mjd",
        scale="utc",
        location=_earth_location(location),
    )
    return np.asarray(times.sidereal_time("apparent").hour, dtype=np.float64) % 24.0


def anchor_lst_hours_to_utc_mjd(
    lst_hours: np.ndarray,
    *,
    location: ResolvedEarthLocation,
    not_before_utc_mjd: float,
) -> np.ndarray:
    """Return the first UTC instant, at or after an epoch, with each apparent LST.

    An LST alone does not fix the ICRS position of the zenith: precession moves
    it by about 50 arcseconds a year.  Each LST sample is therefore placed at
    the first UTC instant at or after ``not_before_utc_mjd`` at which the local
    apparent sidereal time equals it, so every sample lies within one sidereal
    day after that epoch.  The search stops at ``1e-10`` hours of sidereal time.
    """
    if type(not_before_utc_mjd) is not float or not math.isfinite(not_before_utc_mjd):
        raise TypeError("not_before_utc_mjd must be an exact finite float")
    targets = np.atleast_1d(np.asarray(lst_hours, dtype=np.float64))
    if targets.ndim != 1 or not np.all(np.isfinite(targets)):
        raise ValueError("lst_hours must be a finite one-dimensional array")
    epoch_lst = float(
        apparent_lst_hours(location=location, utc_mjd=np.array([not_before_utc_mjd]))[0]
    )
    ahead_hours = (targets - epoch_lst) % 24.0
    instants = not_before_utc_mjd + ahead_hours / (24.0 * _SIDEREAL_RATE)
    for _iteration in range(8):
        error = (
            (targets - apparent_lst_hours(location=location, utc_mjd=instants) + 12.0)
            % 24.0
        ) - 12.0
        instants = instants + error / (24.0 * _SIDEREAL_RATE)
        if np.all(np.abs(error) <= _LST_ANCHOR_TOLERANCE_HOURS):
            break
    else:
        raise ValueError("LST anchoring did not converge")
    instants = np.where(
        instants < not_before_utc_mjd,
        instants + 1.0 / _SIDEREAL_RATE,
        instants,
    )
    return np.asarray(instants, dtype=np.float64)


def _reference_feature_scale_rad(
    beam_system: BeamSystem,
    reference_antenna: AntennaId,
    frequency_hz: float,
) -> float | None:
    handler_id = dict(beam_system.state.assignment_handler_ids).get(reference_antenna)
    if handler_id is None:
        return None
    handler = {value.handler_id: value for value in beam_system.state.handlers}[
        handler_id
    ]
    for value, scale in handler.voltage_feature_scale_by_frequency:
        if value == frequency_hz and math.isfinite(scale) and scale > 0.0:
            return float(scale)
    return None


def _tangent_directions(
    centre_za: float,
    centre_az: float,
    offsets: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Map tangent-plane offsets (radians) about a direction to (za, az)."""
    centre = np.array(
        [
            math.sin(centre_za) * math.sin(centre_az),
            math.sin(centre_za) * math.cos(centre_az),
            math.cos(centre_za),
        ]
    )
    reference = (
        np.array([0.0, 1.0, 0.0]) if abs(centre[2]) > 0.9 else np.array([0.0, 0.0, 1.0])
    )
    first = np.cross(reference, centre)
    first /= np.linalg.norm(first)
    second = np.cross(centre, first)
    vectors = (
        centre[None, :]
        + offsets[:, 0:1] * first[None, :]
        + offsets[:, 1:2] * second[None, :]
    )
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    za = np.arccos(np.clip(vectors[:, 2], -1.0, 1.0))
    az = np.arctan2(vectors[:, 0], vectors[:, 1]) % (2.0 * np.pi)
    return za, az


def reference_beam_peak_power(
    *,
    beam_system: BeamSystem,
    reference_antenna: AntennaId,
    frequency_hz: float,
    time_mjd: float,
) -> float:
    """Return the largest ``0.5 trace(J J^H)`` found on the visible hemisphere.

    The search samples the hemisphere on a 1-degree (zenith angle, azimuth)
    grid and, when the reference handler states a voltage feature scale ``s``,
    a tangent-plane grid about the zenith of spacing ``s / 4`` and half-width
    ``20 s`` (at most 201 samples a side, at most 89 degrees).  The zenith and
    the five largest samples of each grid seed a Nelder-Mead refinement in the
    tangent plane of the seed.  The result is the largest power any evaluation
    returned.  A main lobe narrower than both grids and away from the zenith
    can be missed.
    """
    optimize: Any = import_module("scipy.optimize")

    def power(za: np.ndarray, az: np.ndarray) -> np.ndarray:
        return _evaluate_reference_power(
            beam_system=beam_system,
            reference_antenna=reference_antenna,
            zenith_angle_rad=za,
            azimuth_rad=az,
            frequency_hz=frequency_hz,
            time_mjd=time_mjd,
        )

    za_axis = np.deg2rad(np.arange(0.0, 90.0 + 0.5, 1.0))
    az_axis = np.deg2rad(np.arange(0.0, 360.0, 1.0))
    za_mesh, az_mesh = np.meshgrid(za_axis, az_axis, indexing="ij")
    coarse_za = za_mesh.reshape(-1)
    coarse_az = az_mesh.reshape(-1)
    coarse = power(coarse_za, coarse_az)
    best = float(np.max(coarse))
    seeds: list[tuple[float, float, float]] = [(0.0, 0.0, math.radians(1.0))]
    for index in np.argsort(-coarse, kind="stable")[:5]:
        seeds.append(
            (float(coarse_za[index]), float(coarse_az[index]), math.radians(1.0))
        )

    scale = _reference_feature_scale_rad(beam_system, reference_antenna, frequency_hz)
    if scale is not None:
        half_width = min(20.0 * scale, math.radians(89.0))
        count = min(int(math.ceil(half_width / (scale / 4.0))), 100)
        axis = np.linspace(-half_width, half_width, 2 * count + 1)
        x_mesh, y_mesh = np.meshgrid(axis, axis, indexing="ij")
        offsets = np.stack([x_mesh.reshape(-1), y_mesh.reshape(-1)], axis=1)
        fine_za, fine_az = _tangent_directions(0.0, 0.0, offsets)
        fine = power(fine_za, fine_az)
        best = max(best, float(np.max(fine)))
        fine_step = float(axis[1] - axis[0])
        for index in np.argsort(-fine, kind="stable")[:5]:
            seeds.append((float(fine_za[index]), float(fine_az[index]), fine_step))

    for seed_za, seed_az, size in seeds:

        def negative(
            offset: np.ndarray,
            za0: float = seed_za,
            az0: float = seed_az,
        ) -> float:
            za, az = _tangent_directions(za0, az0, offset.reshape(1, 2))
            return -float(power(za, az)[0])

        result = optimize.minimize(
            negative,
            np.zeros(2),
            method="Nelder-Mead",
            options={
                "initial_simplex": np.array([[0.0, 0.0], [size, 0.0], [0.0, size]]),
                "xatol": 1e-11,
                "fatol": 1e-16,
                "maxiter": 4000,
            },
        )
        best = max(best, -float(result.fun))
    if not math.isfinite(best):
        raise NonFiniteBeamResponseError(
            "Observability beam peak search returned a non-finite power."
        )
    if best <= 0.0:
        raise BeamDisplayNormalizationError(
            "Selected observability reference beam has no positive power on the "
            "visible hemisphere."
        )
    return best


def compute_beam_power_on_full_sky_grid(
    beam_power_func: Callable[[np.ndarray, np.ndarray], np.ndarray],
    *,
    location: ResolvedEarthLocation,
    utc_mjd: float,
    ra_grid_deg: np.ndarray,
    dec_grid_deg: np.ndarray,
    max_za_deg: float = 90.0,
) -> BeamSkyProjection:
    """Evaluate a beam model on a full-sky ICRS RA/Dec grid at one instant.

    ``beam_power_func(za_rad, az_rad)`` receives the pressure-zero topocentric
    zenith angle and azimuth of every grid node (:func:`topocentric_za_az`).
    The projection records the ICRS zenith of the instant as its centre.
    """
    ra_mesh, dec_mesh = np.meshgrid(ra_grid_deg, dec_grid_deg)
    za_rad, az_rad = topocentric_za_az(
        ra_mesh,
        dec_mesh,
        location=location,
        utc_mjd=utc_mjd,
    )
    zenith_ra, zenith_dec = zenith_icrs_deg(
        location=location,
        utc_mjd=np.array([utc_mjd]),
    )
    power = np.array(beam_power_func(za_rad, az_rad), dtype=float, copy=True)
    if power.shape != za_rad.shape:
        raise ValueError("beam_power_func must return the input direction shape")
    power[za_rad > np.deg2rad(max_za_deg)] = np.nan
    with np.errstate(divide="ignore", invalid="ignore"):
        power_db = 10.0 * np.log10(np.where(np.isnan(power), np.nan, power + 1e-30))
    power_db[np.isnan(power)] = np.nan
    return BeamSkyProjection(
        ra_grid_deg=ra_grid_deg,
        dec_grid_deg=dec_grid_deg,
        power_db=power_db,
        zenith_ra_deg=float(zenith_ra[0]),
        zenith_dec_deg=float(zenith_dec[0]),
        max_za_deg=max_za_deg,
    )


def healpix_pixel_icrs_deg(
    *,
    nside: int,
    nest: bool,
    coordinate_frame: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the ICRS RA/Dec (degrees) of every pixel centre in stored order.

    ``nest`` and ``coordinate_frame`` are the map's own ordering and frame; a
    Galactic pixel centre ``(l, b)`` is converted to ICRS with Astropy.
    """
    hp: Any = import_module("healpy")
    if type(nside) is not int or not hp.isnsideok(nside):
        raise ValueError("nside must be a strict positive HEALPix NSIDE")
    if type(cast(object, nest)) is not bool:
        raise TypeError("nest must be an exact bool")
    theta, phi = hp.pix2ang(nside, np.arange(hp.nside2npix(nside)), nest=nest)
    lon_deg = np.degrees(phi)
    lat_deg = 90.0 - np.degrees(theta)
    if coordinate_frame == "icrs":
        return lon_deg, lat_deg
    if coordinate_frame == "galactic":
        u: Any = import_module("astropy.units")
        coordinates: Any = import_module("astropy.coordinates")
        icrs = coordinates.SkyCoord(
            l=lon_deg * u.deg,
            b=lat_deg * u.deg,
            frame="galactic",
        ).icrs
        return (
            np.asarray(icrs.ra.deg, dtype=np.float64),
            np.asarray(icrs.dec.deg, dtype=np.float64),
        )
    raise ValueError("coordinate_frame must be 'icrs' or 'galactic'")


def compute_beam_map_on_healpix(
    *,
    beam_system: BeamSystem,
    reference_antenna: AntennaId,
    nside: int,
    nest: bool,
    coordinate_frame: Literal["icrs", "galactic"],
    location: ResolvedEarthLocation,
    utc_mjd: float,
    frequency_hz: float,
    time_mjd: float,
    peak_power: float | None = None,
) -> np.ndarray:
    """Evaluate the canonical selected beam on every HEALPix pixel.

    Parameters
    ----------
    beam_system
        Canonical loaded beam service.
    reference_antenna
        Exact selected canonical antenna identity.
    nside, nest, coordinate_frame
        The map's HEALPix NSIDE, ordering (``True`` for NEST) and frame
        (``"icrs"`` or ``"galactic"``).  The returned map has that layout, so
        it multiplies a sky map of the same layout pixel by pixel.
    location, utc_mjd
        Resolved site and UTC instant (MJD) of the sky geometry: every pixel
        centre goes through the pressure-zero ``ICRS -> AltAz`` transform.
    frequency_hz
        Exact BeamSystem observation frequency.
    time_mjd
        Exact deterministic beam-evaluation time seam.
    peak_power
        The beam's true peak power (:func:`reference_beam_peak_power`), passed
        by a caller that evaluates many instants; searched here when ``None``.

    Returns
    -------
    np.ndarray
        Owned, finite, non-writeable float64 map of the power relative to the
        beam's true peak, zero below the horizon.
    """
    for name, value in (("utc_mjd", utc_mjd), ("time_mjd", time_mjd)):
        if type(value) is not float or not math.isfinite(value):
            raise TypeError(f"{name} must be an exact finite float")
    ra_deg, dec_deg = healpix_pixel_icrs_deg(
        nside=nside,
        nest=nest,
        coordinate_frame=coordinate_frame,
    )
    za_rad, az_rad = topocentric_za_az(
        ra_deg,
        dec_deg,
        location=location,
        utc_mjd=utc_mjd,
    )
    beam_map = _evaluate_reference_power(
        beam_system=beam_system,
        reference_antenna=reference_antenna,
        zenith_angle_rad=za_rad,
        azimuth_rad=az_rad,
        frequency_hz=frequency_hz,
        time_mjd=time_mjd,
    )
    beam_map = np.array(beam_map, dtype=np.float64, copy=True, order="C")
    beam_map[za_rad > np.pi / 2.0] = 0.0
    if not np.all(np.isfinite(beam_map)):
        raise NonFiniteBeamResponseError(
            "HEALPix beam display response contains non-finite values."
        )
    peak = (
        reference_beam_peak_power(
            beam_system=beam_system,
            reference_antenna=reference_antenna,
            frequency_hz=frequency_hz,
            time_mjd=time_mjd,
        )
        if peak_power is None
        else peak_power
    )
    if not math.isfinite(peak):
        raise NonFiniteBeamResponseError(
            "HEALPix beam display normalization peak is non-finite."
        )
    if peak <= 0.0:
        raise BeamDisplayNormalizationError(
            "HEALPix beam display has no finite positive normalization domain."
        )
    beam_map /= peak
    beam_map.setflags(write=False)
    return beam_map
