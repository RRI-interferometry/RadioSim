"""IONEX 1.x global TEC maps for the ``Z`` term.

A reader for the IONosphere map EXchange format (Schaer, Gurtner & Feltens
1998, "IONEX: The IONosphere Map EXchange Format Version 1"), written here
against the format tables of that document, and the interpolation it
recommends.  No external dependency.

What is read
------------
Two-dimensional TEC maps, and RMS maps when the file has them, on the
equidistant latitude/longitude grid of the header, at the epochs of the
``EPOCH OF CURRENT MAP`` records (UT, read as UTC).  Values are ``mI5`` fields
in units of ``10**k`` TECU, ``k`` from ``EXPONENT`` (default ``-1``; the record
may also appear inside the data section and holds until changed); ``9999`` is
"not available" and is kept as NaN.  Auxiliary data blocks are skipped.

Refused, with the reason: three-dimensional maps (``MAP DIMENSION 3`` or
``HGT1 != HGT2``), which are not a thin shell.

Height maps (``START OF HEIGHT MAP``; the standard's own two-dimensional example
carries them) give the single-layer height at each grid point as ``HGT1`` plus
the map value, in ``10**k`` km.  They are read: a file whose height maps are
zero everywhere describes the one shell at ``HGT1`` and is accepted, with the
maps' presence recorded; a non-zero or unavailable value describes a layer of
varying height, which this thin-shell term does not model, and is refused.

The ``MAPPING FUNCTION`` record (``COSZ``, ``QFAC``, ``NONE``, or absent) says
how the producer reduced slant to vertical TEC while *estimating* the maps; the
map values are vertical TEC under every value, so the record is read and
recorded but does not gate the file.  CODE's production maps, for example, say
``NONE`` and describe a modified single-layer mapping in their header text.
This term maps the vertical column to the line of sight with the thin-shell
``1 / cos z'`` at the file's own height in every case.

Interpolation (the standard's section "Application of IONEX TEC Maps")
--------------------------------------------------------------------
In time, with ``T_i <= t <= T_(i+1)``:

``nearest``
    ``E(b, l, t) = E_i(b, l)`` with ``|t - T_i|`` least (the earlier map on a tie).
``rotated_nearest``
    The nearest map, rotated: ``E_i(b, l + (t - T_i))``.
``linear``
    ``((T_(i+1) - t) E_i(b, l) + (t - T_i) E_(i+1)(b, l)) / (T_(i+1) - T_i)``.
``rotated_linear``
    The same weights on rotated maps, ``E_i(b, l'_i)`` and ``E_(i+1)(b, l'_(i+1))``
    with ``l'_i = l + (t - T_i)``: each map is turned about the polar axis by
    the Earth's rotation since its epoch, 360 degrees per day, which follows
    the ionosphere's attachment to the Sun.  The standard recommends this one.

In space, ``bilinear`` is the standard's 4-point formula
``(1-p)(1-q) E_00 + p(1-q) E_10 + q(1-p) E_01 + pq E_11``; ``nearest`` takes the
nearest grid point.  Longitude wraps when the grid spans the full circle.

Geometry
--------
The pierce point is on the file's single layer: a sphere of the file's
``BASE RADIUS`` ``R`` plus ``HGT1`` ``H``.  With ``z`` the zenith angle at the
antenna, ``sin z' = R sin z / (R + H)`` and the Earth-central angle is
``psi = z - z'``.  From the antenna's *geocentric* latitude ``b_a`` (the
standard tabulates geocentric latitude) and longitude ``l_a``::

    b_p = asin( sin b_a cos psi + cos b_a sin psi cos A )
    l_p = l_a + atan2( sin A sin psi cos b_a, cos psi - sin b_a sin b_p )

and the slant column is the vertical one times a required slant mapping:
``thin_shell``, ``1 / cos z'`` on that layer, or ``modified_single_layer``
(MSLM), ``1 / cos z''`` with ``sin z'' = R sin(alpha z) / (R + H_m)`` for a
configured ``H_m`` and ``alpha`` (CODE: 506.7 km and 0.9782).  The azimuth and
elevation are the solver's, measured to the geodetic vertical; the geocentric
and geodetic verticals differ by at most 0.19 degrees, which this thin-shell
model does not distinguish.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

import numpy as np
import numpy.typing as npt

__all__ = [
    "IONEX_CONVENTION",
    "WGS84_FLATTENING",
    "WGS84_SEMI_MAJOR_AXIS_M",
    "geocentric_antenna_coordinates",
    "IonexCoverageError",
    "IonexFile",
    "IonexFormatError",
    "ResolvedIonexTecModel",
    "interpolate_ionex",
    "ionex_pierce_point",
    "modified_single_layer_factor",
    "read_ionex",
]

#: The convention literal of the IONEX model, recorded in the term's config.
IONEX_CONVENTION: Final[str] = "radiosim.ionosphere.ionex-1.thin-shell.v1"

IonexTimeInterpolation = Literal[
    "nearest", "rotated_nearest", "linear", "rotated_linear"
]
IonexSpatialInterpolation = Literal["bilinear", "nearest"]

_NOT_AVAILABLE: Final[int] = 9999
_DEGREES_PER_SECOND: Final[float] = 360.0 / 86400.0
_GRID_TOLERANCE_DEG: Final[float] = 1e-6


class IonexFormatError(ValueError):
    """An IONEX file is malformed or uses a feature this reader refuses."""


class IonexCoverageError(ValueError):
    """A time or a pierce point lies outside what an IONEX file covers."""


def _label(line: str) -> str:
    return line[60:80].strip()


def _float_fields(text: str, starts: tuple[int, ...], width: int) -> list[float]:
    values: list[float] = []
    for start in starts:
        field = text[start : start + width].strip()
        values.append(float(field))
    return values


def _epoch_mjd(text: str, *, where: str) -> float:
    """Return the UTC MJD of a ``6I6`` epoch record."""
    try:
        year, month, day, hour, minute, second = (
            int(text[6 * k : 6 * k + 6]) for k in range(6)
        )
    except ValueError as exc:
        raise IonexFormatError(f"{where}: the epoch is not six integers") from exc
    # Days from 1858-11-17 by the proleptic Gregorian day count.
    from datetime import date

    days = (date(year, month, day) - date(1858, 11, 17)).days
    return days + (hour * 3600 + minute * 60 + second) / 86400.0


def _grid(
    start: float, stop: float, step: float, *, name: str
) -> npt.NDArray[np.float64]:
    if step == 0.0:
        raise IonexFormatError(f"{name}: the grid increment is zero")
    count = (stop - start) / step
    if count < 0 or abs(count - round(count)) > 1e-6:
        raise IonexFormatError(
            f"{name}: {start} to {stop} is not a whole number of {step} steps"
        )
    return start + step * np.arange(round(count) + 1, dtype=np.float64)


@dataclass(frozen=True, eq=False)
class IonexFile:
    """One parsed IONEX file.

    ``tec_tecu`` and ``rms_tecu`` are ``(n_maps, n_lat, n_lon)`` in TECU, NaN
    where the file has ``9999``; latitudes and longitudes are the header grid in
    file order; ``epochs_mjd`` are the map epochs as UTC Modified Julian Dates.
    """

    sha256: str
    version: str
    satellite_system: str
    mapping_function: str
    base_radius_m: float
    shell_height_m: float
    elevation_cutoff_deg: float | None
    latitudes_deg: npt.NDArray[np.float64]
    longitudes_deg: npt.NDArray[np.float64]
    epochs_mjd: npt.NDArray[np.float64]
    tec_tecu: npt.NDArray[np.float64]
    rms_tecu: npt.NDArray[np.float64] | None
    height_maps: bool = False

    @property
    def n_maps(self) -> int:
        return int(self.epochs_mjd.size)

    @property
    def wraps_in_longitude(self) -> bool:
        """``True`` when the longitude grid closes the circle."""
        step = float(self.longitudes_deg[1] - self.longitudes_deg[0])
        span = float(self.longitudes_deg[-1] - self.longitudes_deg[0])
        return (
            abs(abs(span + step) - 360.0) < _GRID_TOLERANCE_DEG
            or abs(abs(span) - 360.0) < _GRID_TOLERANCE_DEG
        )


def read_ionex(path: str | Path) -> IonexFile:
    """Read an IONEX 1.x file; see the module docstring for what is refused."""
    raw = Path(path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    try:
        text = raw.decode("ascii")
    except UnicodeDecodeError as exc:
        raise IonexFormatError(f"{path}: an IONEX file is ASCII text") from exc
    lines = [line.rstrip("\r\n") for line in text.splitlines()]
    lines = [line for line in lines if line.strip()]
    if not lines or _label(lines[0]) != "IONEX VERSION / TYPE":
        raise IonexFormatError(
            f"{path}: the first record must be 'IONEX VERSION / TYPE'"
        )
    first = lines[0]
    version = first[0:8].strip()
    if not version.startswith("1."):
        raise IonexFormatError(f"{path}: IONEX version {version!r} is not 1.x")
    if first[20:21] != "I":
        raise IonexFormatError(f"{path}: file type {first[20:21]!r} is not 'I'")
    system = first[40:43].strip()

    header: dict[str, str] = {}
    index = 1
    in_aux = False
    while index < len(lines):
        line = lines[index]
        label = _label(line)
        index += 1
        if label == "START OF AUX DATA":
            in_aux = True
            continue
        if label == "END OF AUX DATA":
            in_aux = False
            continue
        if in_aux or label in ("COMMENT", "DESCRIPTION"):
            continue
        if label == "END OF HEADER":
            break
        header[label] = line[:60]
    else:
        raise IonexFormatError(f"{path}: no 'END OF HEADER' record")

    def required(label: str) -> str:
        if label not in header:
            raise IonexFormatError(f"{path}: the header has no {label!r} record")
        return header[label]

    dimension = int(required("MAP DIMENSION")[0:6])
    if dimension != 2:
        raise IonexFormatError(
            f"{path}: MAP DIMENSION {dimension} is not a thin shell; only "
            "two-dimensional maps are read"
        )
    mapping = header.get("MAPPING FUNCTION")
    mapping_function = "absent" if mapping is None else mapping[2:6].strip()
    base_radius_km = float(required("BASE RADIUS")[0:8])
    hgt1, hgt2, dhgt = _float_fields(required("HGT1 / HGT2 / DHGT"), (2, 8, 14), 6)
    if hgt1 != hgt2 or dhgt != 0.0:
        raise IonexFormatError(
            f"{path}: HGT1/HGT2/DHGT {hgt1}/{hgt2}/{dhgt} is not a single layer"
        )
    lat1, lat2, dlat = _float_fields(required("LAT1 / LAT2 / DLAT"), (2, 8, 14), 6)
    lon1, lon2, dlon = _float_fields(required("LON1 / LON2 / DLON"), (2, 8, 14), 6)
    latitudes = _grid(lat1, lat2, dlat, name="LAT1 / LAT2 / DLAT")
    longitudes = _grid(lon1, lon2, dlon, name="LON1 / LON2 / DLON")
    exponent = int(header["EXPONENT"][0:6]) if "EXPONENT" in header else -1
    cutoff_text = header.get("ELEVATION CUTOFF")
    cutoff = None if cutoff_text is None else float(cutoff_text[0:8])

    maps: dict[str, dict[int, tuple[float | None, npt.NDArray[np.float64]]]] = {
        "TEC": {},
        "RMS": {},
        "HEIGHT": {},
    }
    n_lat, n_lon = latitudes.size, longitudes.size
    kind: str | None = None
    number = 0
    epoch: float | None = None
    grid: npt.NDArray[np.float64] | None = None
    filled: set[int] = set()
    while index < len(lines):
        line = lines[index]
        label = _label(line)
        index += 1
        if label == "END OF FILE":
            break
        if label == "EXPONENT":
            exponent = int(line[0:6])
            continue
        if label in ("START OF TEC MAP", "START OF RMS MAP", "START OF HEIGHT MAP"):
            kind = label.split()[2]
            number = int(line[0:6])
            epoch = None
            grid = np.full((n_lat, n_lon), np.nan, dtype=np.float64)
            filled = set()
            continue
        if label == "EPOCH OF CURRENT MAP":
            epoch = _epoch_mjd(line, where=f"{path} map {number}")
            continue
        if label in ("END OF TEC MAP", "END OF RMS MAP", "END OF HEIGHT MAP"):
            if kind is None or grid is None or int(line[0:6]) != number:
                raise IonexFormatError(f"{path}: unmatched {label!r} record")
            if len(filled) != n_lat:
                raise IonexFormatError(
                    f"{path}: {kind} map {number} has {len(filled)} of {n_lat} "
                    "latitude rows"
                )
            maps[kind][number] = (epoch, grid)
            kind, grid = None, None
            continue
        if label == "LAT/LON1/LON2/DLON/H":
            if grid is None:
                raise IonexFormatError(f"{path}: a data block outside a map")
            lat, b_lon1, b_lon2, b_dlon, _height = _float_fields(
                line, (2, 8, 14, 20, 26), 6
            )
            if (
                abs(b_lon1 - lon1) > _GRID_TOLERANCE_DEG
                or abs(b_lon2 - lon2) > _GRID_TOLERANCE_DEG
                or abs(b_dlon - dlon) > _GRID_TOLERANCE_DEG
            ):
                raise IonexFormatError(
                    f"{path}: a data block's longitudes differ from the header grid"
                )
            row_matches = np.flatnonzero(np.abs(latitudes - lat) < _GRID_TOLERANCE_DEG)
            if row_matches.size != 1:
                raise IonexFormatError(
                    f"{path}: latitude {lat} is not on the header grid"
                )
            values: list[int] = []
            while len(values) < n_lon:
                if index >= len(lines):
                    raise IonexFormatError(f"{path}: the file ends inside a data block")
                data = lines[index]
                index += 1
                for start in range(0, min(len(data), 80), 5):
                    field = data[start : start + 5].strip()
                    if field:
                        values.append(int(field))
            if len(values) != n_lon:
                raise IonexFormatError(
                    f"{path}: latitude {lat} has {len(values)} values, not {n_lon}"
                )
            row = np.asarray(values, dtype=np.float64)
            scaled = row * 10.0**exponent
            scaled[row == _NOT_AVAILABLE] = np.nan
            grid[int(row_matches[0])] = scaled
            filled.add(int(row_matches[0]))
            continue
        raise IonexFormatError(f"{path}: unexpected record {label!r} in the data")

    tec = maps["TEC"]
    if not tec:
        raise IonexFormatError(f"{path}: the file has no TEC map")
    numbers = sorted(tec)
    if numbers != list(range(1, len(numbers) + 1)):
        raise IonexFormatError(f"{path}: TEC maps are not numbered 1..n")
    epochs: list[float] = []
    for n in numbers:
        map_epoch = tec[n][0]
        if map_epoch is None:
            raise IonexFormatError(f"{path}: TEC map {n} has no EPOCH OF CURRENT MAP")
        epochs.append(map_epoch)
    epochs_array = np.asarray(epochs, dtype=np.float64)
    if np.any(np.diff(epochs_array) <= 0.0):
        raise IonexFormatError(f"{path}: TEC maps are not in strictly increasing time")
    if "# OF MAPS IN FILE" in header:
        declared = int(header["# OF MAPS IN FILE"][0:6])
        if declared != len(numbers):
            raise IonexFormatError(
                f"{path}: '# OF MAPS IN FILE' says {declared}, the file has "
                f"{len(numbers)} TEC maps"
            )
    rms_array = None
    if maps["RMS"]:
        if sorted(maps["RMS"]) != numbers:
            raise IonexFormatError(f"{path}: RMS maps do not match the TEC maps 1..n")
        rms_array = np.stack([maps["RMS"][n][1] for n in numbers])
        rms_array.setflags(write=False)
    for n, (_epoch, heights) in sorted(maps["HEIGHT"].items()):
        if not bool(np.all(heights == 0.0)):
            raise IonexFormatError(
                f"{path}: height map {n} holds a non-zero or unavailable value; a "
                "layer of varying height is not the single thin shell at HGT1 "
                "this term models"
            )
    tec_array = np.stack([tec[n][1] for n in numbers])
    for array in (latitudes, longitudes, epochs_array, tec_array):
        array.setflags(write=False)
    return IonexFile(
        sha256=digest,
        version=version,
        satellite_system=system,
        mapping_function=mapping_function,
        base_radius_m=1000.0 * base_radius_km,
        shell_height_m=1000.0 * hgt1,
        elevation_cutoff_deg=cutoff,
        latitudes_deg=latitudes,
        longitudes_deg=longitudes,
        epochs_mjd=epochs_array,
        tec_tecu=tec_array,
        rms_tecu=rms_array,
        height_maps=bool(maps["HEIGHT"]),
    )


#: The WGS84 ellipsoid, the datum of RadioSim's site coordinates.
WGS84_SEMI_MAJOR_AXIS_M: Final[float] = 6_378_137.0
WGS84_FLATTENING: Final[float] = 1.0 / 298.257223563


def site_ecef_frame(
    *, latitude_deg: float, longitude_deg: float, height_m: float
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return a WGS84 site's ECEF position and its East, North, Up axes (rows).

    The geodetic position goes to ECEF by the closed form
    ``((N + h) cos phi cos l, (N + h) cos phi sin l, (N (1 - e^2) + h) sin phi)``
    with ``N = a / sqrt(1 - e^2 sin^2 phi)``.
    """
    phi = math.radians(float(latitude_deg))
    lam = math.radians(float(longitude_deg))
    height = float(height_m)
    e2 = WGS84_FLATTENING * (2.0 - WGS84_FLATTENING)
    prime = WGS84_SEMI_MAJOR_AXIS_M / math.sqrt(1.0 - e2 * math.sin(phi) ** 2)
    origin = np.array(
        [
            (prime + height) * math.cos(phi) * math.cos(lam),
            (prime + height) * math.cos(phi) * math.sin(lam),
            (prime * (1.0 - e2) + height) * math.sin(phi),
        ],
        dtype=np.float64,
    )
    axes = np.array(
        [
            [-math.sin(lam), math.cos(lam), 0.0],
            [
                -math.sin(phi) * math.cos(lam),
                -math.sin(phi) * math.sin(lam),
                math.cos(phi),
            ],
            [
                math.cos(phi) * math.cos(lam),
                math.cos(phi) * math.sin(lam),
                math.sin(phi),
            ],
        ],
        dtype=np.float64,
    )
    return origin, axes


def _radial_axes(latitude_rad: float, longitude_rad: float) -> npt.NDArray[np.float64]:
    """Return the East, North and Up rows of the frame whose vertical is radial."""
    sin_lat, cos_lat = math.sin(latitude_rad), math.cos(latitude_rad)
    sin_lon, cos_lon = math.sin(longitude_rad), math.cos(longitude_rad)
    return np.array(
        [
            [-sin_lon, cos_lon, 0.0],
            [-sin_lat * cos_lon, -sin_lat * sin_lon, cos_lat],
            [cos_lat * cos_lon, cos_lat * sin_lon, sin_lat],
        ],
        dtype=np.float64,
    )


def geocentric_antenna_coordinates(
    *,
    latitude_deg: float,
    longitude_deg: float,
    height_m: float,
    positions_enu_m: Any,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return each antenna's geocentric latitude and longitude, in radians.

    Each antenna adds its ENU offset, rotated into ECEF, to the site's position
    (:func:`site_ecef_frame`).  The IONEX standard tabulates geocentric latitude.
    """
    origin, (east, north, up) = site_ecef_frame(
        latitude_deg=latitude_deg, longitude_deg=longitude_deg, height_m=height_m
    )
    enu = np.asarray(positions_enu_m, dtype=np.float64).reshape(-1, 3)
    ecef = origin + enu[:, 0:1] * east + enu[:, 1:2] * north + enu[:, 2:3] * up
    latitudes: npt.NDArray[np.float64] = np.arctan2(
        ecef[:, 2], np.hypot(ecef[:, 0], ecef[:, 1])
    )
    longitudes: npt.NDArray[np.float64] = np.arctan2(ecef[:, 1], ecef[:, 0])
    return latitudes, longitudes


def ionex_pierce_point(
    *,
    latitude_rad: float,
    longitude_rad: float,
    alt_rad: Any,
    az_rad: Any,
    base_radius_m: float,
    shell_height_m: float,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return pierce latitude, longitude (degrees) and the slant factor.

    ``latitude_rad`` is the antenna's geocentric latitude, and ``alt_rad`` and
    ``az_rad`` are the direction's at that antenna.  See the module docstring for
    the spherical formulas.
    """
    altitude = np.asarray(alt_rad, dtype=np.float64)
    azimuth = np.asarray(az_rad, dtype=np.float64)
    zenith = 0.5 * np.pi - altitude
    sine_shell = base_radius_m / (base_radius_m + shell_height_m) * np.sin(zenith)
    shell_zenith = np.arcsin(sine_shell)
    central = zenith - shell_zenith
    sin_lat = math.sin(latitude_rad)
    cos_lat = math.cos(latitude_rad)
    pierce_lat = np.arcsin(
        np.clip(
            sin_lat * np.cos(central) + cos_lat * np.sin(central) * np.cos(azimuth),
            -1.0,
            1.0,
        )
    )
    pierce_lon = longitude_rad + np.arctan2(
        np.sin(azimuth) * np.sin(central) * cos_lat,
        np.cos(central) - sin_lat * np.sin(pierce_lat),
    )
    slant = 1.0 / np.sqrt(1.0 - sine_shell**2)
    return np.degrees(pierce_lat), np.degrees(pierce_lon), slant


def modified_single_layer_factor(
    alt_rad: Any,
    *,
    base_radius_m: float,
    height_m: float,
    alpha: float,
) -> npt.NDArray[np.float64]:
    """Return the MSLM slant factor ``1 / sqrt(1 - (R sin(alpha z) / (R + H))^2)``."""
    zenith = 0.5 * np.pi - np.asarray(alt_rad, dtype=np.float64)
    sine = base_radius_m / (base_radius_m + height_m) * np.sin(alpha * zenith)
    factor: npt.NDArray[np.float64] = 1.0 / np.sqrt(1.0 - sine**2)
    return factor


def _spatial(
    grid: npt.NDArray[np.float64],
    ionex: IonexFile,
    lat_deg: npt.NDArray[np.float64],
    lon_deg: npt.NDArray[np.float64],
    method: IonexSpatialInterpolation,
) -> npt.NDArray[np.float64]:
    latitudes, longitudes = ionex.latitudes_deg, ionex.longitudes_deg
    dlat = float(latitudes[1] - latitudes[0]) if latitudes.size > 1 else 1.0
    dlon = float(longitudes[1] - longitudes[0])
    q = (lat_deg - latitudes[0]) / dlat
    p = (lon_deg - longitudes[0]) / dlon
    n_lat, n_lon = latitudes.size, longitudes.size
    if np.any((q < -1e-9) | (q > n_lat - 1 + 1e-9)):
        raise IonexCoverageError(
            f"a pierce point at latitude {float(np.max(np.abs(lat_deg))):.3f} lies "
            f"outside the map's latitudes {latitudes[0]} to {latitudes[-1]}"
        )
    q = np.clip(q, 0.0, n_lat - 1)
    columns = n_lon
    if ionex.wraps_in_longitude:
        period = round(360.0 / abs(dlon))
        p = np.mod(p, period)
        columns = period
    elif np.any((p < -1e-9) | (p > n_lon - 1 + 1e-9)):
        raise IonexCoverageError(
            f"a pierce point lies outside the map's longitudes {longitudes[0]} to "
            f"{longitudes[-1]}"
        )
    else:
        p = np.clip(p, 0.0, n_lon - 1)

    def column(index: npt.NDArray[np.int64]) -> npt.NDArray[np.int64]:
        return np.mod(index, columns) if ionex.wraps_in_longitude else index

    if method == "nearest":
        i = column(np.floor(p + 0.5).astype(np.int64))
        j = np.floor(q + 0.5).astype(np.int64)
        values = grid[j, i]
    else:
        i0 = np.floor(p).astype(np.int64)
        j0 = np.minimum(np.floor(q).astype(np.int64), max(n_lat - 2, 0))
        if not ionex.wraps_in_longitude:
            i0 = np.minimum(i0, n_lon - 2)
        fp = p - i0
        fq = q - j0
        i1 = column(i0 + 1)
        i0 = column(i0)
        j1 = np.minimum(j0 + 1, n_lat - 1)
        e00, e10, e01, e11 = grid[j0, i0], grid[j0, i1], grid[j1, i0], grid[j1, i1]
        values = (
            (1.0 - fp) * (1.0 - fq) * e00
            + fp * (1.0 - fq) * e10
            + fq * (1.0 - fp) * e01
            + fp * fq * e11
        )
    if np.any(np.isnan(values)):
        raise IonexCoverageError(
            "a pierce point needs a grid value the file marks as not available (9999)"
        )
    return values


def interpolate_ionex(
    ionex: IonexFile,
    lat_deg: Any,
    lon_deg: Any,
    time_mjd: float,
    *,
    time_interpolation: IonexTimeInterpolation,
    spatial_interpolation: IonexSpatialInterpolation,
    quantity: Literal["tec", "rms"] = "tec",
) -> npt.NDArray[np.float64]:
    """Return the map value at geocentric latitudes/longitudes and a UTC MJD."""
    maps = ionex.tec_tecu if quantity == "tec" else ionex.rms_tecu
    if maps is None:
        raise IonexCoverageError("the file has no RMS maps")
    latitude = np.asarray(lat_deg, dtype=np.float64)
    longitude = np.asarray(lon_deg, dtype=np.float64)
    epochs = ionex.epochs_mjd
    t = float(time_mjd)
    # Compare in seconds from the first epoch, where the map epochs are exact.
    seconds: npt.NDArray[np.float64] = np.asarray(
        np.rint((epochs - epochs[0]) * 86400.0 * 1e6) / 1e6, dtype=np.float64
    )
    elapsed = (t - float(epochs[0])) * 86400.0
    if elapsed < -1e-6 or elapsed > seconds[-1] + 1e-6:
        raise IonexCoverageError(
            f"time MJD {t} lies outside the maps, MJD {epochs[0]} to {epochs[-1]}"
        )
    elapsed = min(max(elapsed, 0.0), float(seconds[-1]))
    if seconds.size == 1:
        lower = 0
    else:
        lower = int(
            min(np.searchsorted(seconds, elapsed, side="right") - 1, seconds.size - 2)
        )
    rotated = time_interpolation in ("rotated_nearest", "rotated_linear")

    def at(map_index: int) -> npt.NDArray[np.float64]:
        shift = (
            _DEGREES_PER_SECOND * (elapsed - float(seconds[map_index]))
            if rotated
            else 0.0
        )
        return _spatial(
            maps[map_index], ionex, latitude, longitude + shift, spatial_interpolation
        )

    if seconds.size == 1:
        return at(0)
    upper = lower + 1
    if time_interpolation in ("nearest", "rotated_nearest"):
        nearest = (
            upper if elapsed - seconds[lower] > seconds[upper] - elapsed else lower
        )
        return at(nearest)
    span = float(seconds[upper] - seconds[lower])
    weight = (elapsed - float(seconds[lower])) / span
    return (1.0 - weight) * at(lower) + weight * at(upper)


@dataclass(frozen=True, eq=False)
class ResolvedIonexTecModel:
    """The resolved ``ionex`` vertical-TEC model of one ``jones.Z`` block.

    Parameters
    ----------
    ionex
        The parsed file.
    time_interpolation, spatial_interpolation
        The configured choices.
    antenna_latitudes_rad, antenna_longitudes_rad
        Geocentric latitude and longitude of each antenna row.
    reference_latitude_rad, reference_longitude_rad
        The same of the array reference position, where the directions handed to
        :meth:`slant_tec_tecu` are measured.
    mslm_height_m, mslm_alpha
        ``None`` for the thin shell; the MSLM height and ``alpha`` otherwise.
    """

    ionex: IonexFile
    time_interpolation: IonexTimeInterpolation
    spatial_interpolation: IonexSpatialInterpolation
    antenna_latitudes_rad: npt.NDArray[np.float64]
    antenna_longitudes_rad: npt.NDArray[np.float64]
    reference_latitude_rad: float
    reference_longitude_rad: float
    mslm_height_m: float | None = None
    mslm_alpha: float | None = None

    def __post_init__(self) -> None:
        if type(self.ionex) is not IonexFile:
            raise TypeError("ResolvedIonexTecModel ionex must be an IonexFile")
        if self.time_interpolation not in (
            "nearest",
            "rotated_nearest",
            "linear",
            "rotated_linear",
        ):
            raise ValueError(f"unknown time interpolation {self.time_interpolation!r}")
        if self.spatial_interpolation not in ("bilinear", "nearest"):
            raise ValueError(
                f"unknown spatial interpolation {self.spatial_interpolation!r}"
            )
        for name in ("antenna_latitudes_rad", "antenna_longitudes_rad"):
            array = np.array(getattr(self, name), dtype=np.float64, copy=True)
            if array.ndim != 1 or not bool(np.isfinite(array).all()):
                raise ValueError(f"ResolvedIonexTecModel {name} must be finite, 1-D")
            array.setflags(write=False)
            object.__setattr__(self, name, array)
        if self.antenna_latitudes_rad.shape != self.antenna_longitudes_rad.shape:
            raise ValueError("one latitude and one longitude per antenna row")
        for name in ("reference_latitude_rad", "reference_longitude_rad"):
            value = float(getattr(self, name))
            if not math.isfinite(value):
                raise ValueError(f"ResolvedIonexTecModel {name} must be finite")
            object.__setattr__(self, name, value)
        if (self.mslm_height_m is None) != (self.mslm_alpha is None):
            raise ValueError("the MSLM needs both a height and an alpha")
        if self.mslm_height_m is not None and self.mslm_alpha is not None:
            height, alpha = float(self.mslm_height_m), float(self.mslm_alpha)
            if not (math.isfinite(height) and height > 0.0):
                raise ValueError("the MSLM height must be positive")
            if not (math.isfinite(alpha) and 0.0 < alpha <= 1.0):
                raise ValueError("the MSLM alpha must be in (0, 1]")

    @property
    def is_uniform(self) -> bool:
        return False

    @property
    def is_zero(self) -> bool:
        """``True`` when every available TEC value of the file is zero."""
        values = self.ionex.tec_tecu
        return bool(np.all(values[np.isfinite(values)] == 0.0))

    @property
    def shell_height_m(self) -> float:
        return self.ionex.shell_height_m

    def antenna_tilt_rad(self, row: int) -> float:
        """Return the angle between an antenna's radius and the reference one."""
        own = _radial_axes(
            float(self.antenna_latitudes_rad[row]),
            float(self.antenna_longitudes_rad[row]),
        )[2]
        reference = _radial_axes(
            self.reference_latitude_rad, self.reference_longitude_rad
        )
        east, north, up = (float(value) for value in reference @ own)
        return math.atan2(math.hypot(east, north), up)

    def antenna_horizontal(
        self, row: int, alt_rad: Any, az_rad: Any
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Return a direction's altitude and azimuth at one antenna, radians.

        The same vector in the antenna's frame instead of the reference's, both
        with the vertical along the sphere's radius, which is the vertical the
        standard's formulas take.  The rays of two antennas are then parallel.
        """
        altitude = np.asarray(alt_rad, dtype=np.float64)
        azimuth = np.asarray(az_rad, dtype=np.float64)
        latitude = float(self.antenna_latitudes_rad[row])
        longitude = float(self.antenna_longitudes_rad[row])
        if (
            latitude == self.reference_latitude_rad
            and longitude == self.reference_longitude_rad
        ):
            return altitude, azimuth
        rotation = (
            _radial_axes(latitude, longitude)
            @ _radial_axes(self.reference_latitude_rad, self.reference_longitude_rad).T
        )
        cosine = np.cos(altitude)
        reference = np.stack(
            (cosine * np.sin(azimuth), cosine * np.cos(azimuth), np.sin(altitude)),
            axis=-1,
        )
        own = reference @ rotation.T
        east, north, up = own[..., 0], own[..., 1], own[..., 2]
        return np.arctan2(up, np.hypot(east, north)), np.arctan2(east, north)

    def slant_tec_tecu(
        self,
        row: int,
        alt_rad: Any,
        az_rad: Any,
        time_mjd: float,
        *,
        own_elevation: bool,
        thin_shell_factor: bool = False,
    ) -> npt.NDArray[np.float64]:
        """Return the slant column of one antenna row per direction, in TECU.

        ``alt_rad`` and ``az_rad`` are measured at the array reference position.
        The pierce point is always the antenna's own.  ``own_elevation`` takes
        the slant factor at the antenna's elevation, and otherwise at the
        reference one.
        ``thin_shell_factor`` multiplies the same vertical column by the thin
        shell's factor whatever the configured ``slant_mapping``.
        """
        own_altitude, own_azimuth = self.antenna_horizontal(row, alt_rad, az_rad)
        lat, lon, thin_shell = ionex_pierce_point(
            latitude_rad=float(self.antenna_latitudes_rad[row]),
            longitude_rad=float(self.antenna_longitudes_rad[row]),
            alt_rad=own_altitude,
            az_rad=own_azimuth,
            base_radius_m=self.ionex.base_radius_m,
            shell_height_m=self.ionex.shell_height_m,
        )
        factor_altitude = own_altitude if own_elevation else alt_rad
        vertical = interpolate_ionex(
            self.ionex,
            lat,
            lon,
            time_mjd,
            time_interpolation=self.time_interpolation,
            spatial_interpolation=self.spatial_interpolation,
        )
        if thin_shell_factor or self.mslm_height_m is None or self.mslm_alpha is None:
            if own_elevation:
                return vertical * thin_shell
            # ``alpha = 1`` at the shell's own height is the thin shell.
            return vertical * modified_single_layer_factor(
                factor_altitude,
                base_radius_m=self.ionex.base_radius_m,
                height_m=self.ionex.shell_height_m,
                alpha=1.0,
            )
        return vertical * modified_single_layer_factor(
            factor_altitude,
            base_radius_m=self.ionex.base_radius_m,
            height_m=self.mslm_height_m,
            alpha=self.mslm_alpha,
        )

    def as_config(self) -> dict[str, object]:
        """Return the JSON-safe record of the resolved maps."""
        ionex = self.ionex
        return {
            "kind": "ionex",
            "convention": IONEX_CONVENTION,
            "file_sha256": ionex.sha256,
            "version": ionex.version,
            "satellite_system": ionex.satellite_system,
            "mapping_function": ionex.mapping_function,
            "base_radius_m": ionex.base_radius_m,
            "shell_height_m": ionex.shell_height_m,
            "n_maps": ionex.n_maps,
            "first_epoch_mjd": float(ionex.epochs_mjd[0]),
            "last_epoch_mjd": float(ionex.epochs_mjd[-1]),
            "rms_maps": ionex.rms_tecu is not None,
            "height_maps": ionex.height_maps,
            "time_interpolation": self.time_interpolation,
            "spatial_interpolation": self.spatial_interpolation,
            "slant_mapping": (
                {"kind": "thin_shell"}
                if self.mslm_height_m is None
                else {
                    "kind": "modified_single_layer",
                    "height_m": self.mslm_height_m,
                    "alpha": self.mslm_alpha,
                }
            ),
        }
