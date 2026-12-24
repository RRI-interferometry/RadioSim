"""Shared case builders and metrics for the cross-simulator comparisons.

Not a test module (pytest collects ``test_*.py`` only).  Every comparison module
in this directory imports it by its bare name, which works because pytest's
default ``prepend`` import mode puts this directory on ``sys.path``.

Nothing here imports a reference simulator.  The helpers build one small case
in RadioSim through the public ``Simulator`` route and expose RadioSim's
*resolved* geometry (antenna ENU, two-part UTC instants, frequencies, baseline
order), so a reference code is always handed the numbers RadioSim actually
used, never a differently rounded copy of the inputs.

The Earth-rotation-angle floor of ``tests/support/era_floor.py`` enters none of
the bounds here: both sides run in one process on one ERFA build, a reference
that transforms directions itself (pyuvsim, matvis, fftvis, the closed-form
transport) reads the same two-part instants, and the codes with their own
sidereal time (OSKAR, eht-imaging) are handed directions inverted from
RadioSim's, so their rotation cancels.  CASA's parallactic angle is the one
independent rotation; its stated 1e-5 rad astrometry tolerance is about 1e8
times that floor.
"""

from __future__ import annotations

import contextlib
import functools
import json
import math
import os
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

#: The site every comparison uses (the existing pyuvsim module's site).
LATITUDE_DEG = -30.72152
LONGITUDE_DEG = 21.42830
HEIGHT_M = 1051.69
TELESCOPE_NAME = "CROSSVAL"

#: Unit roundoff of IEEE float64.
UNIT_ROUNDOFF = 2.0**-53

#: Speed of light, m/s (the value every code in the comparisons uses).
C_LIGHT = 299792458.0


def emit_metrics(case: str, metrics: dict) -> None:
    """Print one JSON line of measured metrics when ``RADIOSIM_CROSSVAL_METRICS=1``."""
    if os.environ.get("RADIOSIM_CROSSVAL_METRICS") == "1":
        print(json.dumps({"case": case, **metrics}, sort_keys=True, default=float))


@functools.cache
def _packaged_iers_table():
    from astropy.utils import iers
    from astropy_iers_data import IERS_A_FILE

    return iers.IERS_A.open(IERS_A_FILE)


@contextlib.contextmanager
def pinned_earth_orientation():
    """Use the Earth-orientation table RadioSim pins, for the reference side.

    RadioSim evaluates every ``ICRS -> AltAz`` transform under the
    ``finals2000A.all`` shipped in the installed ``astropy-iers-data`` package,
    with downloads off (``docs/user_guide/earth_orientation.rst``).  That table
    is an *input* shared by both codes, like the antenna positions: a reference
    transform evaluated under astropy's own ``IERS_Auto`` choice would differ by
    the two tables' UT1 difference (measured here: about 3e-11 rad of direction,
    1.3e-7 of a 1.4 km visibility).  Written with astropy's public API only,
    not with RadioSim's helper, so the reference side does not run RadioSim
    code.
    """
    from astropy.utils import iers

    with (
        iers.conf.set_temp("auto_download", False),
        iers.conf.set_temp("iers_degraded_accuracy", "error"),
        iers.earth_orientation_table.set(_packaged_iers_table()),
    ):
        yield


def earth_location():
    from astropy import units
    from astropy.coordinates import EarthLocation

    return EarthLocation.from_geodetic(
        lon=LONGITUDE_DEG * units.deg,
        lat=LATITUDE_DEG * units.deg,
        height=HEIGHT_M * units.m,
    )


def write_layout(path: Path, enu_m, diameter_m: float) -> Path:
    """Write ENU metres verbatim as a RadioSim layout file (round-trips bit-exactly)."""
    lines = ["Name    Number  BeamID  E       N       U       Diameter"]
    for index, (east, north, up) in enumerate(enu_m):
        lines.append(
            f"A{index:03d}   {index}   0   {float(east)!r}   {float(north)!r}   "
            f"{float(up)!r}   {float(diameter_m)!r}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def sources_above_horizon(
    start_time_iso: str,
    count: int,
    seed: int,
    min_altitude_deg: float,
) -> tuple[np.ndarray, np.ndarray]:
    """ICRS (ra, dec) in radians of ``count`` sources uniform in solid angle above an altitude.

    Drawn in AltAz at ``start_time_iso`` and transformed to ICRS with astropy,
    pressure 0 (no refraction), so every source is visible at the first sample.
    """
    from astropy import units
    from astropy.coordinates import AltAz, SkyCoord
    from astropy.time import Time

    rng = np.random.default_rng(seed)
    sin_alt = rng.uniform(math.sin(math.radians(min_altitude_deg)), 1.0, count)
    altitude = np.arcsin(sin_alt)
    azimuth = rng.uniform(0.0, 2.0 * np.pi, count)
    frame = AltAz(
        obstime=Time(start_time_iso, scale="utc"),
        location=earth_location(),
        pressure=0.0 * units.hPa,
    )
    with pinned_earth_orientation():
        icrs = SkyCoord(
            alt=altitude * units.rad, az=azimuth * units.rad, frame=frame
        ).transform_to("icrs")
    return np.asarray(icrs.ra.rad), np.asarray(icrs.dec.rad)


def write_point_skyh5(path: Path, ra_rad, dec_rad, stokes_jy, frequencies_hz):
    """Write a ``spectral_type='full'`` point catalogue; ``stokes_jy`` is ``(4, n_freq, n_src)``."""
    from astropy import units
    from astropy.coordinates import SkyCoord
    from pyradiosky import SkyModel

    ra_rad = np.asarray(ra_rad, dtype=np.float64)
    sky = SkyModel(
        name=np.array([f"S{index:03d}" for index in range(ra_rad.size)]),
        skycoord=SkyCoord(
            ra=ra_rad * units.rad,
            dec=np.asarray(dec_rad, dtype=np.float64) * units.rad,
            frame="icrs",
        ),
        stokes=np.asarray(stokes_jy, dtype=np.float64) * units.Jy,
        spectral_type="full",
        freq_array=np.asarray(frequencies_hz, dtype=np.float64) * units.Hz,
    )
    sky.write_skyh5(str(path), clobber=True)
    return SkyModel.from_file(str(path))


def write_unit_beamfits(path: Path) -> Path:
    """A BeamFITS whose E-field is identically 1: no beam difference can enter."""
    from pyuvdata import UVBeam

    azimuth = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
    zenith_angle = np.linspace(0.0, np.pi / 2.0, 5)
    frequencies = np.array([1.0e8, 1.4e8, 1.8e8, 2.2e8])
    data = np.zeros((2, 2, frequencies.size, zenith_angle.size, azimuth.size), complex)
    data[0, 0] = 1.0
    data[1, 1] = 1.0
    beam = UVBeam.new(
        telescope_name="crossval unit beam",
        data_normalization="peak",
        freq_array=frequencies,
        feed_name="crossval",
        feed_version="1",
        model_name="unit response",
        model_version="1",
        feed_array=np.array(["x", "y"]),
        x_orientation="east",
        mount_type="fixed",
        axis1_array=azimuth,
        axis2_array=zenith_angle,
        bandpass_array=np.ones(frequencies.size),
        data_array=data,
        history="crossval unit beam. ",
    )
    beam.write_beamfits(str(path), clobber=True)
    return path


def write_uvfits_array(
    path: Path, enu_m, mount_types, diameter_m: float, frequencies_hz
) -> Path:
    """Write a metadata-only UVFITS carrying the array and per-antenna mount types.

    A mount type reaches RadioSim's ``instrument:`` section only through a
    pyuvdata dataset source -- a layout file has no column for it.  The file
    stores ECEF, so the resolved ENU differs from ``enu_m`` by about 1e-10 m;
    every comparison reads the *resolved* positions back from the result.
    """
    from pyuvdata import UVData
    from pyuvdata.telescopes import Telescope
    from pyuvdata.utils import ECEF_from_ENU

    location = earth_location()
    geocentric = np.array([value.to_value("m") for value in location.geocentric])
    enu = np.asarray(enu_m, dtype=np.float64)
    positions = ECEF_from_ENU(enu, center_loc=location) - geocentric
    count = enu.shape[0]
    telescope = Telescope.new(
        name=TELESCOPE_NAME,
        location=location,
        antenna_names=[f"A{index:03d}" for index in range(count)],
        antenna_numbers=np.arange(count),
        antenna_positions=positions,
        instrument=TELESCOPE_NAME,
        mount_type=list(mount_types),
        feed_array=["x", "y"],
        feed_angle=[np.pi / 2, 0.0],
        antenna_diameters=np.full(count, diameter_m),
    )
    frequencies = np.asarray(frequencies_hz, dtype=np.float64)
    pairs = [(a, b) for a in range(count) for b in range(a + 1, count)]
    uvdata = UVData.new(
        freq_array=frequencies,
        # UVFITS wants evenly spaced channels whose width is their spacing;
        # only the telescope table of this file is ever read back.
        channel_width=np.full(
            frequencies.size,
            float(frequencies[1] - frequencies[0]) if frequencies.size > 1 else 1.0e6,
        ),
        polarization_array=np.array([-5, -6, -7, -8]),
        telescope=telescope,
        times=np.array([2460676.5, 2460676.50138889]),
        antpairs=pairs,
        do_blt_outer=True,
        integration_time=60.0,
        empty=True,
        phase_center_catalog={
            0: {"cat_name": "unprojected", "cat_type": "unprojected"}
        },
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        uvdata.write_uvfits(str(path), force_phase=True)
    return path


def base_mapping(
    *,
    layout: Path,
    diameter_m: float,
    skyh5: Path,
    start_time_iso: str,
    time_samples: int,
    cadence_s: float,
    frequencies_hz,
    channel_width_hz: float,
    output: Path,
    beams: dict,
) -> dict:
    """The config mapping every comparison starts from: cross-correlations, NumPy, offline."""
    frequencies = [float(value) for value in frequencies_hz]
    return {
        "instrument": {
            "source": {
                "kind": "layout_file",
                "path": str(layout),
                "format": "radiosim",
                "telescope_name": TELESCOPE_NAME,
            },
            "location": {
                "longitude_deg": LONGITUDE_DEG,
                "latitude_deg": LATITUDE_DEG,
                "height_m": HEIGHT_M,
            },
            "default_diameter_m": diameter_m,
        },
        "beams": beams,
        "baseline_selection": {"correlations": "cross"},
        "sky_model": {
            "flux_unit": "Jy",
            "sources": [{"kind": "pyradiosky_file", "filename": str(skyh5)}],
        },
        "obs_time": {
            "start_time": start_time_iso,
            "duration_seconds": time_samples * cadence_s,
            "time_step_seconds": cadence_s,
            "exposure_rule": "full_cadence",
        },
        "obs_frequency": {
            "mode": "explicit",
            "channel_frequencies_hz": frequencies,
            "channel_widths_hz": [channel_width_hz] * len(frequencies),
        },
        "visibility": {"sky_representation": "point_sources"},
        "execution": {"backend": "numpy", "offline": True},
        "workflow": {"save_results": False, "output_dir": str(output)},
    }


def run_radiosim(mapping: dict):
    from radiosim import Simulator

    simulator = Simulator.from_mapping(mapping)
    simulator.setup()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return simulator.run(progress=False)


@dataclass(frozen=True)
class ResolvedGeometry:
    """RadioSim's resolved array, instants, frequencies and baseline order."""

    numbers: np.ndarray  # antenna numbers, in resolved antenna order
    enu_m: np.ndarray  # (n_ant, 3), same order as ``numbers``
    pairs: np.ndarray  # (n_bl, 2) antenna numbers, RadioSim's baseline order
    jd1: np.ndarray
    jd2: np.ndarray
    frequencies_hz: np.ndarray

    def position(self, number: int) -> np.ndarray:
        return self.enu_m[int(np.flatnonzero(self.numbers == number)[0])]

    @property
    def baseline_enu_m(self) -> np.ndarray:
        """``x(ant2) - x(ant1)`` in ENU metres for every baseline, RadioSim's convention."""
        return np.array(
            [
                self.position(second) - self.position(first)
                for first, second in self.pairs
            ]
        )

    @property
    def index_pairs(self) -> np.ndarray:
        """The baseline pairs as row indices into ``enu_m``."""
        lookup = {int(number): index for index, number in enumerate(self.numbers)}
        return np.array([(lookup[int(a)], lookup[int(b)]) for a, b in self.pairs])


def resolved_geometry(result) -> ResolvedGeometry:
    antennas = list(result.instrument.antennas)
    numbers = np.array([int(antenna.id.number) for antenna in antennas])
    enu = np.array(
        [np.asarray(antenna.position_enu_m, dtype=np.float64) for antenna in antennas]
    )
    pairs = np.array(
        [
            (int(baseline.ant1.number), int(baseline.ant2.number))
            for baseline in result.selection.baselines
        ]
    )
    grid = result.time_grid
    return ResolvedGeometry(
        numbers=numbers,
        enu_m=enu,
        pairs=pairs,
        jd1=np.asarray(grid.utc_jd1, dtype=np.float64),
        jd2=np.asarray(grid.utc_jd2, dtype=np.float64),
        frequencies_hz=np.asarray(result.frequencies_hz, dtype=np.float64),
    )


def headline_relative(ours: np.ndarray, theirs: np.ndarray) -> float:
    """``max|ours - theirs| / max|theirs|`` over the whole cube (the audit's headline)."""
    return float(np.max(np.abs(ours - theirs)) / np.max(np.abs(theirs)))


def rho64(
    bmax_m: float, fmax_hz: float, source_count: int, s1_over_vmax: float
) -> float:
    """The audit's float64 floor of a direct-sum visibility, relative to ``max|V|``.

    ``u * (2*pi*|b|max/lambda + log2 N) * S1/max|V|``: one rounding of the
    fringe argument, whose size is ``2*pi*|b|/lambda`` radians, plus the
    pairwise-summation growth over ``N`` sources, both scaled by the summed
    source amplitude ``S1`` relative to the largest visibility.
    """
    wavelength = C_LIGHT / fmax_hz
    return (
        UNIT_ROUNDOFF
        * (2.0 * math.pi * bmax_m / wavelength + math.log2(max(source_count, 2)))
        * s1_over_vmax
    )


def carry_about_centre(
    position: np.ndarray,
    tangents: tuple[np.ndarray, ...],
    image: np.ndarray,
    centre: np.ndarray,
) -> tuple[np.ndarray, ...]:
    """Carry tangent vectors through a map that is radial about ``centre``.

    Light deflection by the Sun and aberration each move a direction along the
    great circle through it and one fixed centre (the Sun-to-observer vector,
    the observer's velocity), by an amount that depends only on the angle to
    that centre.  Such a map sends the unit tangent toward the centre, ``g``,
    and the one across it, ``h = s x g``, to positive multiples of the same pair
    at the image.  Its Jacobian is therefore diagonal in those two frames, and
    the rotation part of a diagonal map is zero: a tangent keeps its angle to
    the direction of the centre.  The arguments have a trailing axis of 3.
    """

    def frame(point: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        toward = centre - np.sum(centre * point, axis=-1, keepdims=True) * point
        toward /= np.linalg.norm(toward, axis=-1, keepdims=True)
        return toward, np.cross(point, toward)

    g_before, h_before = frame(position)
    g_after, h_after = frame(image)
    return tuple(
        np.sum(tangent * g_before, axis=-1, keepdims=True) * g_after
        + np.sum(tangent * h_before, axis=-1, keepdims=True) * h_after
        for tangent in tangents
    )


def celestial_pole_enu(time, location) -> np.ndarray:
    """The celestial pole of date in the site's East-North-Up axes.

    The third axis of CIRS through Astropy's CIRS-to-ITRS rotation and the
    site's geodetic axes.  No RadioSim code is called.
    """
    from astropy.coordinates.builtin_frames.intermediate_rotation_transforms import (
        cirs_to_itrs_mat,
    )

    x, y, z = np.asarray(cirs_to_itrs_mat(time))[..., :, 2].reshape(3)
    sin_lat, cos_lat = np.sin(location.lat.rad), np.cos(location.lat.rad)
    sin_lon, cos_lon = np.sin(location.lon.rad), np.cos(location.lon.rad)
    outward = cos_lon * x + sin_lon * y
    return np.array(
        [
            cos_lon * y - sin_lon * x,
            cos_lat * z - sin_lat * outward,
            cos_lat * outward + sin_lat * z,
        ]
    )


def hour_angle_and_dec_of_date(alt, az, time, location):
    """Hour angle and declination about the pole of date, and its altitude."""
    east, north, up = celestial_pole_enu(time, location)
    pole_altitude = np.arctan2(up, np.hypot(east, north))
    turned = az - np.arctan2(east, north)
    meridian = np.cos(pole_altitude) * np.sin(alt) - np.sin(pole_altitude) * np.cos(
        alt
    ) * np.cos(turned)
    side = -np.cos(alt) * np.sin(turned)
    polar = np.sin(pole_altitude) * np.sin(alt) + np.cos(pole_altitude) * np.cos(
        alt
    ) * np.cos(turned)
    return (
        np.arctan2(side, meridian),
        np.arctan2(polar, np.hypot(side, meridian)),
        float(pole_altitude),
    )


def closed_form_transport(ra_rad, dec_rad, time, location) -> np.ndarray:
    """The rotation part of the catalogue-to-operational tangent map, in closed form.

    Astropy's pressure-zero ``ICRS -> AltAz`` path for a direction with no
    distance is, step by step, ``erfa.ld`` (light deflection by the Sun,
    radial about the Sun-to-observer unit vector ``eh``), ``erfa.ab``
    (aberration, radial about the observer's velocity ``v``), the rotation
    ``bpn`` into CIRS and ``erfa.atioq``, which ``apco`` reduces to a rotation
    (its diurnal-aberration term is switched off and the refraction constants
    are zero at zero pressure).  Catalogue North and East are carried through
    the two radial steps by :func:`carry_about_centre`, rotated with the
    points, and read in the operational pair about the celestial pole of date,
    the image of the CIRS third axis in East-North-Up.  The angle is
    ``atan2(c - b, a + d)`` of that 2x2 map: the rotation part, whose
    composition over the steps is additive up to the product of two shears
    (light deflection's is about 1e-8, so the product is below 1e-16).

    No difference quotient is taken: every quantity is an ERFA astrometry
    parameter, an ERFA image point, or a dot or cross product of unit vectors,
    so the floor is a few float64 ulps: on five sources at three epochs it
    agrees with RadioSim's exact-derivative angle to 1.3e-15 rad (about 12 u).
    No RadioSim code is called.  ``time`` is one astropy ``Time``; the result
    has the shape of ``ra_rad``.
    """
    import erfa
    from astropy import units as u
    from astropy.coordinates import AltAz
    from astropy.coordinates.erfa_astrom import erfa_astrom

    frame = AltAz(obstime=time, location=location, pressure=0.0 * u.hPa)
    astrom = erfa_astrom.get().apco(frame)
    assert float(astrom["diurab"]) == 0.0
    assert float(astrom["refa"]) == 0.0 and float(astrom["refb"]) == 0.0

    ra = np.asarray(ra_rad, dtype=np.float64)
    dec = np.asarray(dec_rad, dtype=np.float64)
    position = erfa.s2c(ra, dec)
    north = np.stack(
        (-np.sin(dec) * np.cos(ra), -np.sin(dec) * np.sin(ra), np.cos(dec)), axis=-1
    )
    east = np.stack((-np.sin(ra), np.cos(ra), np.zeros_like(ra)), axis=-1)

    deflected = erfa.ld(1.0, position, position, astrom["eh"], astrom["em"], 1e-6)
    north, east = carry_about_centre(
        position, (north, east), deflected, np.asarray(astrom["eh"])
    )
    aberrated = erfa.ab(deflected, astrom["v"], astrom["em"], astrom["bm1"])
    velocity = np.asarray(astrom["v"]) / np.linalg.norm(astrom["v"])
    north, east = carry_about_centre(deflected, (north, east), aberrated, velocity)

    # CIRS -> East-North-Up, read off atioq for the three CIRS axes.  With
    # diurab = 0 and no refraction atioq is a rotation, so its columns are the
    # images of the axes.
    axes_ra, axes_dec = erfa.c2s(np.eye(3))
    azimuth, zenith_distance, *_ = erfa.atioq(axes_ra, axes_dec, astrom)
    cirs_to_enu = np.stack(
        (
            np.sin(zenith_distance) * np.sin(azimuth),
            np.sin(zenith_distance) * np.cos(azimuth),
            np.cos(zenith_distance),
        ),
        axis=0,
    )
    rotation = cirs_to_enu @ np.asarray(astrom["bpn"])
    point, north, east = (vector @ rotation.T for vector in (aberrated, north, east))

    pole = cirs_to_enu[:, 2]
    operational_north = pole - (point @ pole)[:, None] * point
    operational_north /= np.linalg.norm(operational_north, axis=-1, keepdims=True)
    operational_east = np.cross(operational_north, point)
    a = np.sum(north * operational_north, axis=-1)
    c = np.sum(north * operational_east, axis=-1)
    b = np.sum(east * operational_north, axis=-1)
    d = np.sum(east * operational_east, axis=-1)
    return np.arctan2(c - b, a + d)
