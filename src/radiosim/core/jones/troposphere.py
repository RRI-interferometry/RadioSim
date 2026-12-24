"""The tropospheric term (T).

``T_p(s, nu, t)`` carries the neutral atmosphere's two effects in one
antenna-side factor -- excess path delay and opacity attenuation -- and both are
scalars times the identity::

    T_p(s, nu) = a_opacity(s, nu) * exp( -2 pi i nu tau_trop(s) ) * I2

    tau_trop(s)      = ( ZHD m_h(el) + ZWD m_w(el) ) / c
    a_opacity(s, nu) = exp( -( tau_h(nu) m_h(el) + tau_w(nu) m_w(el) ) / 2 )

so ``T`` commutes with every other term.  That is stated *and* tested rather
than assumed.  ``m_h`` and ``m_w`` are the configured mapping functions, the
same ones for the delay and the opacity.

The factor of two in the opacity exponent
-----------------------------------------
It is deliberate, and it is the single easiest sign-class error in this term.
``T`` is a **voltage** Jones matrix while the opacities ``tau`` are defined on
**power**, so the voltage attenuation is ``exp(-tau m / 2)`` per antenna and the
visibility of a baseline of two identical antennas is scaled by ``exp(-tau m)``.
Invariant I10 pins exactly that product.

The delay is non-dispersive
---------------------------
``tau_trop`` does not depend on frequency, so the phase ``-2 pi nu tau`` is
exactly **linear in frequency** -- which is what distinguishes ``T`` from ``Z``,
whose phase goes as ``1/nu``.  What distinguishes it from ``Kd``, whose phase is
also linear in frequency, is that ``tau_trop`` depends on the *direction*
through the elevation while an instrumental delay is one number per feed.  A
three-way discrimination test asserts all of that in
``tests/unit/test_jones/test_troposphere.py``.

Heights and surface weather
---------------------------
Every height here is the antenna's **own**: its ENU offset carried to the WGS84
ellipsoid through the reference position's frame, not the site height plus the
Up offset (the tangent plane leaves the ellipsoid by ``d^2 / (2 R)``, 7.8 m at
10 km).  The resolved instrument carries ellipsoidal heights; the Saastamoinen
and Niell formulae want heights above mean sea level, so ``jones.T`` takes the
site's geoid undulation ``N`` and reads ``H = h - N``.  RadioSim ships no geoid
model, and the field is required wherever a height above sea level is read.

The surface weather (total pressure, temperature, relative humidity) is given
at the reference position and carried to each antenna: the temperature by the
configured lapse rate, the pressure by the barometric formula of the US
Standard Atmosphere 1976 at that lapse rate, and the vapour pressure from the
relative humidity, held fixed, at the antenna's temperature, by the configured
saturation formula (ITU-R P.453-14 over water or ice, or Bolton 1980).

Elevation and latitude
----------------------
``jones.T.antenna_geometry`` states whose elevation the mapping functions read
and whose latitude the Niell and Saastamoinen formulae do: each antenna's own
(``per_antenna``), or the array reference position's for every antenna
(``array_reference``).  The second one is refused for directions at which it can
move an antenna's slant delay, or its slant opacity, by more than
``jones.T.array_reference_tolerance``: the mapping functions fall with elevation,
and an antenna's own elevation lies within the tilt ``theta`` of its vertical of
the reference one, so the largest error is the one at ``el - theta``
(:meth:`TroposphereJones.shared_delay_error_bound_m`).

Zenith delays
-------------
``ZHD``, the zenith hydrostatic delay, is either configured directly or computed
by the Saastamoinen formula in the Davis et al. (1985) form::

    ZHD = 0.0022768 P / (1 - 0.00266 cos(2 lat) - 0.00028 H_km)

from each antenna's own total pressure ``P`` in hPa and height ``H`` above mean
sea level.  The pressure lapse matters: 100 m of height is about 12 hPa and
27 mm of dry delay, against the 0.065 mm the ``H_km`` term alone gives.
``ZWD`` is configured directly or computed by Saastamoinen's wet formula,
``ZWD = 0.002277 (1255 / T + 0.05) e``.

Mapping functions
-----------------
``simple`` is the flat-atmosphere ``1 / sin(el)``.  ``niell`` is the Niell (1996)
three-term continued fraction with its published coefficients, latitude- and
season-dependent for the hydrostatic component and latitude-dependent for the
wet one, including the published height correction.  Each hydrostatic
coefficient is ``xi_avg - xi_amp cos(2 pi (doy - 28) / 365.25)`` with the
amplitude subtracted, so the mapping function peaks in the local winter (day
28 in the north, half a year later in the south).  Both diverge at the
horizon, which is why a direction below ``minimum_elevation_deg`` is **rejected**
rather than allowed to produce an unbounded delay (R13).

Opacity
-------
The zenith opacity is resolved once per antenna and channel
(:class:`ZenithOpacityTable`) by one of two models:

* ``itu_r_p676_12_annex2`` -- ITU-R P.676: the Annex 1 line-by-line specific
  attenuation and the P.676-12 Annex 2 equivalent heights, at each antenna's
  own weather (:mod:`radiosim.core.jones.gaseous_absorption`).  Oxygen is
  mapped by ``m_h`` and water vapour by ``m_w``.  Refused outside 1-350 GHz,
  within 0.5 GHz of a line centre, above 10 km and below 5 degrees elevation,
  the Recommendation's own limits.
* ``per_channel`` -- one zenith opacity per channel, written out, mapped by the
  component the user names.

Emission -- the sky brightness the absorbing gas adds -- is not modelled: ``T``
removes power and adds none.

Delay and opacity are one term with two sub-blocks, not two classes: the model
is a field, not a subclass.  Stochastic turbulent screens are out of scope.

References
----------
Saastamoinen (1972), in *The Use of Artificial Satellites for Geodesy*,
Geophys. Monogr. Ser. 15, 247 -- the zenith hydrostatic and wet delays; Davis et
al. (1985), Radio Sci. 20, 1593 -- the hydrostatic constant 0.0022768.
Niell (1996), J. Geophys. Res. 101, 3227, Tables 3 and 4 -- the mapping
functions and their coefficients.  His printed eqs. (4) and (5) carry
misprints, noted in the header of RTKLIB's ``tropmapf()`` (``rtkcmn.c``: "original
JGR paper of [5] has bugs in eq.(4) and (5)"); the corrected forms used here are
the ones Foelsche & Kirchengast (2002), GRL 29(10), 1473, eqs. 9-10 print, and
Mangum & Wallace (2015), PASP 127, 74 (arXiv:1411.1617) discuss eq. (4).
Recommendation ITU-R P.453-14 (08/2019), eq. (9) -- saturation vapour pressure.
Bolton (1980), Mon. Wea. Rev. 108, 1046, eq. (10).
U.S. Standard Atmosphere, 1976 (NOAA/NASA/USAF) -- the barometric formula.
Recommendation ITU-R P.676-12 (08/2019) -- gaseous attenuation.
Thompson, Moran & Swenson (2017), *Interferometry and Synthesis in Radio
Astronomy*, 3rd ed., Sections 13.1-13.2.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Final, Literal

import numpy as np
import numpy.typing as npt
from typing_extensions import override

from radiosim.core.jones import gaseous_absorption as absorption
from radiosim.core.jones.base import JonesTerm
from radiosim.core.jones_errors import (
    InvalidJonesConfigError,
    require_finite_jones_block,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from radiosim.core.jones.antenna_geometry import (
        AntennaLocalFrames,
        SharedArrayGeometry,
    )
    from radiosim.core.jones.directions import DirectionBatch

__all__ = [
    "AntennaSurfaceMeteorology",
    "MAPPING_FUNCTIONS",
    "NIELL_HEIGHT_CORRECTION",
    "NIELL_LATITUDES_DEG",
    "NIELL_PHASE_DAY_OF_YEAR",
    "SATURATION_VAPOUR_PRESSURE_FORMULAS",
    "SPEED_OF_LIGHT_M_PER_S",
    "TroposphereJones",
    "ZenithOpacityTable",
    "antenna_surface_meteorology",
    "day_of_year_from_mjd",
    "itu_r_p676_zenith_opacity_table",
    "niell_mapping_function",
    "pressure_at_height_hpa",
    "saastamoinen_zenith_hydrostatic_delay_m",
    "saastamoinen_zenith_wet_delay_m",
    "saturation_vapour_pressure_hpa",
    "simple_mapping_function",
    "temperature_at_height_k",
    "wgs84_ellipsoidal_height_m",
]

#: The speed of light in vacuum, in metres per second.
#:
#: Written out rather than imported from
#: ``radiosim.core.sky.containers.constants``, which holds the same exact value:
#: importing anything from ``radiosim.core.sky`` pulls that package's whole
#: ``__init__`` chain -- loaders, and through them a network client library --
#: into every import of ``radiosim.core.jones``, and
#: ``tests/unit/test_core/test_tier3_beam_cleanup.py`` pins the Jones package's
#: freedom from exactly that.  Importing it from a *sibling term* instead would
#: make the troposphere depend on the ionosphere for no physical reason, so the
#: value is written here as well.  That is safe because ``c`` is *defined* to be
#: this integer by the SI rather than measured, and both copies are asserted
#: equal to the canonical one in this module's tests.
SPEED_OF_LIGHT_M_PER_S: Final[float] = 299_792_458.0

#: The lowest elevation at which the bounds of the ``array_reference`` error read
#: Niell's hydrostatic function at a negative height.  They need the function to
#: fall with elevation and to be convex, as ``1 / sin(el)`` is.  At a height of
#: zero or more it is, from 0.005 degrees up.  Below sea level its height correction
#: is negative and diverges, and it is convex only above 0.31 degrees at -500 m and
#: 0.40 degrees at -1000 m (measured over latitude and season in steps of 0.005
#: degrees).
_NIELL_BELOW_SEA_LEVEL_FLOOR_RAD: Final[float] = math.radians(0.4)

#: The two mapping-function names the schema accepts, in the documented
#: order.
MAPPING_FUNCTIONS: Final[tuple[str, ...]] = ("simple", "niell")

#: The tabular latitudes of Niell (1996) Tables 3 and 4, in degrees.
NIELL_LATITUDES_DEG: Final[tuple[float, ...]] = (15.0, 30.0, 45.0, 60.0, 75.0)

#: Niell (1996) Table 3, hydrostatic: the annual **average** of ``a``, ``b``,
#: ``c`` at each tabular latitude.
NIELL_HYDROSTATIC_AVERAGE: Final[tuple[tuple[float, ...], ...]] = (
    (1.2769934e-3, 1.2683230e-3, 1.2465397e-3, 1.2196049e-3, 1.2045996e-3),
    (2.9153695e-3, 2.9152299e-3, 2.9288445e-3, 2.9022565e-3, 2.9024912e-3),
    (62.610505e-3, 62.837393e-3, 63.721774e-3, 63.824265e-3, 64.258455e-3),
)

#: Niell (1996) Table 3, hydrostatic: the seasonal **amplitude** of ``a``, ``b``,
#: ``c``.  Zero at 15 degrees, where the seasons do not swing the profile.
NIELL_HYDROSTATIC_AMPLITUDE: Final[tuple[tuple[float, ...], ...]] = (
    (0.0, 1.2709626e-5, 2.6523662e-5, 3.4000452e-5, 4.1202191e-5),
    (0.0, 2.1414979e-5, 3.0160779e-5, 7.2562722e-5, 11.723375e-5),
    (0.0, 9.0128400e-5, 4.3497037e-5, 84.795348e-5, 170.37206e-5),
)

#: Niell (1996) Table 3, height correction: ``(a_ht, b_ht, c_ht)``.
NIELL_HEIGHT_CORRECTION: Final[tuple[float, float, float]] = (2.53e-5, 5.49e-3, 1.14e-3)

#: Niell (1996) Table 4, wet: ``a``, ``b``, ``c`` at each tabular latitude.  The
#: wet mapping function has no seasonal term, because water vapour is not in
#: hydrostatic equilibrium and its distribution is not predictable from the
#: season the way the dry profile is.
NIELL_WET: Final[tuple[tuple[float, ...], ...]] = (
    (5.8021897e-4, 5.6794847e-4, 5.8118019e-4, 5.9727542e-4, 6.1641693e-4),
    (1.4275268e-3, 1.5138625e-3, 1.4572752e-3, 1.5007428e-3, 1.7599082e-3),
    (4.3472961e-2, 4.6729510e-2, 4.3908931e-2, 4.4626982e-2, 5.4736038e-2),
)

#: The adopted phase of the seasonal sinusoid: day of year 28, the value Niell
#: obtained when all the radiosonde data were fitted together.
NIELL_PHASE_DAY_OF_YEAR: Final[float] = 28.0

#: The length of the sinusoid's year, in days, as published.
NIELL_YEAR_DAYS: Final[float] = 365.25

#: Saastamoinen (1972): the zenith hydrostatic delay per hPa of surface
#: pressure, in metres, before the latitude and height correction.
SAASTAMOINEN_COEFFICIENT_M_PER_HPA: Final[float] = 0.0022768


def day_of_year_from_mjd(mjd: float) -> float:
    """Return the fractional day of year for a Modified Julian Date.

    Written out with the Fliegel-Van Flandern calendar algorithm rather than
    built on astropy, because it is called once per ``(time, frequency)`` step
    per antenna inside the solver's loops and an astropy ``Time`` construction
    there would cost more than the whole mapping function.  The result is
    compared against astropy in ``tests/unit/test_jones/test_troposphere.py``,
    which is what makes the shortcut checkable rather than merely fast.

    Parameters
    ----------
    mjd : float
        Modified Julian Date (UTC), whole part and fraction.

    Returns
    -------
    float
        ``1.0`` at midnight on 1 January, carrying the fraction of the day, so
        the seasonal sinusoid is continuous across a day boundary.
    """
    whole = math.floor(float(mjd))
    fraction = float(mjd) - whole
    julian_day_number = int(whole) + 2400001
    year, _month, _day = _civil_from_julian_day_number(julian_day_number)
    january_first = _julian_day_number(year, 1, 1)
    return float(julian_day_number - january_first + 1) + fraction


def _civil_from_julian_day_number(julian_day_number: int) -> tuple[int, int, int]:
    """Return ``(year, month, day)`` for a Julian day number (Gregorian)."""
    remainder = julian_day_number + 68569
    century = (4 * remainder) // 146097
    remainder -= (146097 * century + 3) // 4
    year_in_century = (4000 * (remainder + 1)) // 1461001
    remainder += 31 - (1461 * year_in_century) // 4
    month_index = (80 * remainder) // 2447
    day = remainder - (2447 * month_index) // 80
    remainder = month_index // 11
    month = month_index + 2 - 12 * remainder
    year = 100 * (century - 49) + year_in_century + remainder
    return int(year), int(month), int(day)


def _julian_day_number(year: int, month: int, day: int) -> int:
    """Return the Julian day number of a Gregorian calendar date.

    The published form writes the January/February shift as the integer division
    ``(month - 14) / 12``, which is ``-1`` for those two months and ``0``
    otherwise only under C's truncation.  Python's ``//`` floors, so the shift is
    written out rather than divided: a silent off-by-one here would move the day
    of year by one and the seasonal term with it.
    """
    shift = -1 if month <= 2 else 0
    return (
        (1461 * (year + 4800 + shift)) // 4
        + (367 * (month - 2 - 12 * shift)) // 12
        - (3 * ((year + 4900 + shift) // 100)) // 4
        + day
        - 32075
    )


def _sine_above_horizon(function_name: str, alt_rad: Any) -> npt.NDArray[np.float64]:
    """Return ``sin(el)``, refusing a direction at or below the horizon.

    A mapping function is the ratio of a slant path to the zenith path, and no
    slant path leaves the antenna at or below the horizon.  The formulae do not
    notice: ``1 / sin(el)`` changes sign there, and Niell's continued fraction
    runs on through the horizon with finite positive values before it changes
    sign further down, so a wrong number would look like a real one.

    The accepted range is ``0 < alt_rad < pi``: every elevation whose sine is
    positive, read on the first turn.  An altitude computed from horizontal
    coordinates never exceeds ``pi / 2``; a value between ``pi / 2`` and ``pi``
    is a direction past the zenith, ``pi - alt_rad`` above the horizon on the
    opposite azimuth, as an over-the-top mount reports it.  Every quantity here
    depends on the elevation only through ``sin(alt_rad)``, which takes the same
    value at both readings, so such a value maps to the right number and is
    accepted.

    Both solvers mask with a strict ``alt > 0`` before they build a
    ``DirectionBatch``, so no run reaches this refusal; it is for a caller that
    does not go through a solver.
    """
    elevation = np.asarray(alt_rad, dtype=np.float64)
    above = (elevation > 0.0) & (elevation < np.pi)
    if not bool(above.all()):
        worst = float(elevation[~above].flat[0])
        raise ValueError(
            f"{function_name} is defined only above the horizon "
            f"(0 < alt_rad < pi); got alt_rad={worst!r} "
            f"({math.degrees(worst)!r} deg)"
        )
    return np.sin(elevation)


#: The largest finite ``float64``.  ``1 / sin(el)`` passes it once
#: ``sin(el) < 1 / FLOAT64_MAX``, about 5.6e-309.
FLOAT64_MAX = float(np.finfo(np.float64).max)


def _refuse_overflow(
    function_name: str, alt_rad: Any, values: Any, quantity: str, cause: str
) -> None:
    """Raise ``OverflowError`` when a mapping value is not a finite ``float64``.

    Just above the horizon the flat-atmosphere term ``1 / sin(el)`` and Niell's
    hydrostatic height correction, which grows like ``H / sin(el)``, exceed the
    largest ``float64`` (about 1.8e308).  The value is then not representable,
    and an ``inf`` passed on would surface downstream as a ``nan`` that reads
    like a defect in the caller.
    """
    mapping = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(mapping)
    if bool(finite.all()):
        return
    elevation = np.broadcast_to(np.asarray(alt_rad, dtype=np.float64), mapping.shape)
    first = float(elevation[~finite].flat[0])
    raise OverflowError(
        f"{function_name} at alt_rad={first!r} ({math.degrees(first)!r} deg): "
        f"{quantity} has no float64 value, its magnitude being above "
        f"{FLOAT64_MAX!r}, because {cause} diverges at the horizon."
    )


_FLAT_CAUSE = "the flat-atmosphere mapping 1 / sin(el)"
_HEIGHT_CAUSE = "Niell's hydrostatic height correction (1 / sin(el) - f_ht) H_km"


def _flat_mapping(sine_elevation: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Return ``1 / sin(el)``, ``inf`` where it passes the ``float64`` range."""
    with np.errstate(over="ignore"):
        return 1.0 / sine_elevation


def simple_mapping_function(alt_rad: Any) -> npt.NDArray[np.float64]:
    """Return the flat-atmosphere mapping ``1 / sin(el)``.

    The elementary model, offered because it is the one whose behaviour a reader
    can verify by hand, and because it is the limit the Niell function is
    compared against at high elevation.

    Raises
    ------
    ValueError
        A direction at or below the horizon, or a ``nan``.
    OverflowError
        A direction so close to the horizon (``sin(el)`` below about 5.6e-309)
        that ``1 / sin(el)`` exceeds the largest ``float64``.
    """
    mapping = _flat_mapping(_sine_above_horizon("simple_mapping_function", alt_rad))
    _refuse_overflow(
        "simple_mapping_function", alt_rad, mapping, "the mapping", _FLAT_CAUSE
    )
    return mapping


def _continued_fraction(
    sine_elevation: npt.NDArray[np.float64],
    a: Any,
    b: Any,
    c: Any,
) -> npt.NDArray[np.float64]:
    """Return Niell's normalized three-term continued fraction.

    This is his eq. (4) in its corrected form, the Marini fraction normalised to
    one at zenith as Foelsche & Kirchengast (2002) eq. 9 and RTKLIB's ``mapf()``
    write it: the JGR print of eq. (4) has a misprint (RTKLIB's note; Mangum &
    Wallace 2015).
    """
    numerator = 1.0 + a / (1.0 + b / (1.0 + c))
    denominator = sine_elevation + a / (sine_elevation + b / (sine_elevation + c))
    return numerator / denominator


def _interpolate_in_latitude(table: tuple[float, ...], latitude_deg: float) -> float:
    """Linearly interpolate one tabular coefficient at a site latitude.

    Niell tabulates by *absolute* latitude and does not extrapolate: outside
    ``[15, 75]`` the nearest tabular value is used, which is his own prescription
    and is why a polar or equatorial site is defined at all.
    """
    return float(
        np.interp(
            abs(float(latitude_deg)),
            NIELL_LATITUDES_DEG,
            table,
        )
    )


def _seasonal_coefficient(
    average: tuple[float, ...],
    amplitude: tuple[float, ...],
    *,
    latitude_deg: float,
    day_of_year: float,
) -> float:
    """Return one hydrostatic coefficient at a latitude and a day of year.

    ``xi(phi, t) = xi_avg(phi) - xi_amp(phi) cos(2 pi (t - 28) / 365.25)``, with
    half a year added to the phase in the southern hemisphere -- Niell's own
    treatment of the inverted seasons, adopted because no southern radiosonde
    data entered the fit.  Half a year is ``365.25 / 2 = 182.625`` days, half
    the sinusoid's own period, so that the two hemispheres are antisymmetric in
    time (Estefan & Sovers 1994, p. 28, of Niell's assumption); RTKLIB and GNSSTk
    use it too.  Schueler (2001, eq. 3-92) and Orekit round it to a whole day,
    183 (day 211), which is not antisymmetric and changes the mapping function
    by at most 5.6e-4 in absolute terms (3.8e-5 of its value) at 3 degrees
    elevation (poleward of 75 degrees, where the amplitudes are largest).

    The amplitude is **subtracted**, although Niell's eq. (5) as printed in JGR
    (p. 3234) adds it.  The printed plus sign is a recognised misprint: RTKLIB's
    ``tropmapf()`` header notes that the original paper "has bugs in eq.(4) and
    (5)", Foelsche & Kirchengast (2002) eq. 10 prints the corrected minus sign
    with day 28 as "the winter extremum", and Niell's own Fig. 2 shows the
    ray-traced 5-degree hydrostatic function largest in winter, which only the
    minus sign reproduces.  The tabulated amplitudes are positive, and a larger
    coefficient gives a *smaller* mapping function, so the minus sign puts the
    coefficients at their minimum and the mapping function at its maximum on
    day 28, when the cold, compressed atmosphere has its smallest scale height.
    The printed plus sign would swap the northern winter and summer.
    """
    phase_day = NIELL_PHASE_DAY_OF_YEAR
    if latitude_deg < 0.0:
        phase_day += 0.5 * NIELL_YEAR_DAYS
    seasonal = math.cos(
        2.0 * math.pi * (float(day_of_year) - phase_day) / NIELL_YEAR_DAYS
    )
    return _interpolate_in_latitude(
        average, latitude_deg
    ) - seasonal * _interpolate_in_latitude(amplitude, latitude_deg)


def niell_mapping_function(
    alt_rad: Any,
    *,
    component: Literal["hydrostatic", "wet"],
    latitude_deg: float,
    height_m: float = 0.0,
    day_of_year: float = NIELL_PHASE_DAY_OF_YEAR,
) -> npt.NDArray[np.float64]:
    """Return the Niell (1996) mapping function for one component.

    Parameters
    ----------
    alt_rad : array_like
        Direction elevations in radians, every one above the horizon.  Niell
        (1996) gives his functions for elevations down to 3 degrees; nothing here
        stops at 3 degrees, which is what ``minimum_elevation_deg`` is for.
    component : {"hydrostatic", "wet"}
        Which of the two published tables to use.  They are different functions
        of different arguments, not two scalings of one function: the wet one has
        no seasonal term and no height correction, because water vapour is not in
        hydrostatic equilibrium.
    latitude_deg : float
        The site's geodetic latitude.  Its sign selects the seasonal phase; its
        magnitude interpolates the tables.
    height_m : float
        The site's height above mean sea level, in metres.  Used only by the
        hydrostatic component's published height correction, which is linear in
        the height.  It is applied to a negative height as well, as RTKLIB's
        ``nmf()`` and GNSSTk apply it; Orekit replaces a negative height by zero,
        which neither Estefan & Sovers (1994, eqs. 53-55) nor Schueler (2001,
        eqs. 3-93 and 3-94) prescribes.
    day_of_year : float
        Fractional day of year, from :func:`day_of_year_from_mjd`.  Ignored by
        the wet component.

    Returns
    -------
    ndarray
        ``float64`` mapping factors, ``1`` at zenith for both components.

    Raises
    ------
    ValueError
        An unknown component, a direction at or below the horizon, or a ``nan``.
    OverflowError
        A hydrostatic value whose height correction exceeds the largest
        ``float64``: with a non-zero height, ``sin(el)`` below about
        ``|H_km| / 1.8e308``.  Without a height correction, and for the wet
        component, the continued fraction stays finite down to the horizon.
    """
    sine_elevation = _sine_above_horizon("niell_mapping_function", alt_rad)
    mapping = _niell_from_sine(
        sine_elevation,
        component=component,
        latitude_deg=latitude_deg,
        height_m=height_m,
        day_of_year=day_of_year,
    )
    _refuse_overflow(
        "niell_mapping_function", alt_rad, mapping, "the mapping", _HEIGHT_CAUSE
    )
    return mapping


def _niell_from_sine(
    sine_elevation: npt.NDArray[np.float64],
    *,
    component: str,
    latitude_deg: float,
    height_m: float = 0.0,
    day_of_year: float = NIELL_PHASE_DAY_OF_YEAR,
) -> npt.NDArray[np.float64]:
    """Return the Niell mapping at ``sin(el)``; ``+-inf`` where it overflows.

    The height correction is evaluated as ``(1 / sin(el) - f_ht) H_km``.  Where
    ``1 / sin(el)`` itself overflows, it is evaluated again as
    ``H_km / sin(el) - f_ht H_km``, which stays finite whenever the correction
    does: at 1 m and ``sin(el) = 1e-309`` the correction is 1e306, which the
    first form loses to ``inf``.  The second form runs only on those
    directions, so every other value keeps the first form's rounding.
    """
    if component == "wet":
        coefficients = tuple(
            _interpolate_in_latitude(table, latitude_deg) for table in NIELL_WET
        )
        return _continued_fraction(sine_elevation, *coefficients)
    if component != "hydrostatic":
        raise ValueError(f"component must be 'hydrostatic' or 'wet', got {component!r}")
    coefficients = tuple(
        _seasonal_coefficient(
            average,
            amplitude,
            latitude_deg=latitude_deg,
            day_of_year=day_of_year,
        )
        for average, amplitude in zip(
            NIELL_HYDROSTATIC_AVERAGE, NIELL_HYDROSTATIC_AMPLITUDE, strict=True
        )
    )
    mapping = _continued_fraction(sine_elevation, *coefficients)
    height_km = float(height_m) / 1000.0
    if height_km == 0.0:
        return mapping
    height_mapping = _continued_fraction(sine_elevation, *NIELL_HEIGHT_CORRECTION)
    with np.errstate(over="ignore", invalid="ignore"):
        correction = (_flat_mapping(sine_elevation) - height_mapping) * height_km
        overflowed = ~np.isfinite(correction)
        if bool(overflowed.any()):
            correction = np.where(
                overflowed,
                height_km / sine_elevation - height_mapping * height_km,
                correction,
            )
    return mapping + correction


def saastamoinen_zenith_hydrostatic_delay_m(
    *,
    surface_pressure_hpa: float,
    latitude_deg: float,
    height_m: float,
) -> float:
    """Return the Saastamoinen (1972) zenith hydrostatic delay, in metres.

    ``ZHD = 0.0022768 P_0 / (1 - 0.00266 cos(2 lat) - 0.00028 h_km)``.  About
    2.3070 m for standard sea-level pressure at mid latitude (45 degrees, where
    the ``cos(2 lat)`` correction vanishes exactly), which is the number to
    compare any implementation of this formula against --
    ``tests/unit/test_jones/test_troposphere.py`` asserts exactly this value.
    """
    gravity_correction = (
        1.0
        - 0.00266 * math.cos(2.0 * math.radians(float(latitude_deg)))
        - 0.00028 * (float(height_m) / 1000.0)
    )
    return (
        SAASTAMOINEN_COEFFICIENT_M_PER_HPA
        * float(surface_pressure_hpa)
        / gravity_correction
    )


#: Saastamoinen (1972): the wet zenith delay coefficient, in metres per hPa,
#: in ``ZWD = 0.002277 (1255 / T + 0.05) e``.
SAASTAMOINEN_WET_COEFFICIENT_M_PER_HPA: Final[float] = 0.002277


def saastamoinen_zenith_wet_delay_m(
    *, temperature_k: float, vapour_pressure_hpa: float
) -> float:
    """Return the Saastamoinen (1972) zenith wet delay, in metres.

    ``ZWD = 0.002277 (1255 / T + 0.05) e`` with the surface temperature ``T``
    in kelvin and the water-vapour partial pressure ``e`` in hPa: the wet part
    of Saastamoinen's total zenith delay, without the gravity factor that
    Davis et al. (1985) attach to the hydrostatic part only (the form RTKLIB's
    ``tropmodel()`` evaluates).  About 0.100 m for ``T = 288.15 K`` and
    ``e = 10 hPa``.
    """
    temperature = float(temperature_k)
    vapour = float(vapour_pressure_hpa)
    if not (temperature > 0.0 and vapour >= 0.0):
        raise ValueError(
            "saastamoinen_zenith_wet_delay_m needs T > 0 and e >= 0; got "
            f"T={temperature!r}, e={vapour!r}"
        )
    return (
        SAASTAMOINEN_WET_COEFFICIENT_M_PER_HPA * (1255.0 / temperature + 0.05) * vapour
    )


#: The saturation vapour pressure formulae the ``jones.T`` schema names, in
#: the documented order.  No default: which one a run uses is stated.
SATURATION_VAPOUR_PRESSURE_FORMULAS: Final[tuple[str, ...]] = (
    "itu_r_p453_water",
    "itu_r_p453_ice",
    "bolton_1980",
)

#: Each formula's published validity range, in degrees Celsius, both ends
#: included: P.453-14 eq. (9) "valid between -40 to +50" over water and
#: "-80 to 0" over ice; Bolton (1980) eq. (10), stated to 0.1 % for
#: ``-30 <= T <= 35`` degrees Celsius.
SATURATION_VALIDITY_CELSIUS: Final[dict[str, tuple[float, float]]] = {
    "itu_r_p453_water": (-40.0, 50.0),
    "itu_r_p453_ice": (-80.0, 0.0),
    "bolton_1980": (-30.0, 35.0),
}

#: P.453-14 eq. (9) coefficients ``(a, b, c, d)`` and the enhancement-factor
#: constants ``(k0, k1, k2)`` of ``EF = 1 + 1e-4 (k0 + P (k1 + k2 t^2))``.
_P453_COEFFICIENTS: Final[
    dict[str, tuple[tuple[float, float, float, float], tuple[float, float, float]]]
] = {
    "itu_r_p453_water": ((6.1121, 18.678, 257.14, 234.5), (7.2, 0.0320, 5.9e-6)),
    "itu_r_p453_ice": ((6.1115, 23.036, 279.82, 333.7), (2.2, 0.0383, 6.4e-6)),
}


def saturation_vapour_pressure_hpa(
    *, temperature_k: float, total_pressure_hpa: float, formula: str
) -> float:
    """Return the saturation vapour pressure ``e_s`` in hPa.

    ``itu_r_p453_water`` / ``itu_r_p453_ice``: Recommendation ITU-R P.453-14
    eq. (9), ``e_s = EF a exp((b - t / d) t / (t + c))`` with the enhancement
    factor ``EF``, which reads the total pressure.  ``bolton_1980``: Bolton
    (1980), Mon. Wea. Rev. 108, 1046, eq. (10), ``e_s = 6.112 exp(17.67 t /
    (t + 243.5))``, which does not.  ``t`` is in degrees Celsius.

    Raises
    ------
    ValueError
        An unknown formula, or a temperature outside the formula's published
        range (the formula is not extrapolated).
    """
    if formula not in SATURATION_VAPOUR_PRESSURE_FORMULAS:
        raise ValueError(
            f"saturation vapour pressure formula must be one of "
            f"{SATURATION_VAPOUR_PRESSURE_FORMULAS}, got {formula!r}"
        )
    celsius = float(temperature_k) - 273.15
    low, high = SATURATION_VALIDITY_CELSIUS[formula]
    if not (low <= celsius <= high):
        raise ValueError(
            f"the {formula} saturation vapour pressure is published for "
            f"{low} to {high} degrees Celsius; got {celsius!r} degrees Celsius "
            f"({float(temperature_k)!r} K)"
        )
    if formula == "bolton_1980":
        return 6.112 * math.exp(17.67 * celsius / (celsius + 243.5))
    (a, b, c, d), (k0, k1, k2) = _P453_COEFFICIENTS[formula]
    enhancement = 1.0 + 1e-4 * (k0 + float(total_pressure_hpa) * (k1 + k2 * celsius**2))
    return enhancement * a * math.exp((b - celsius / d) * celsius / (celsius + c))


#: US Standard Atmosphere 1976 constants of the barometric formula: standard
#: gravity (m s^-2), the molar mass of dry air (kg mol^-1) and the 1976 value
#: of the universal gas constant (J mol^-1 K^-1).
STANDARD_GRAVITY_M_PER_S2: Final[float] = 9.80665
DRY_AIR_MOLAR_MASS_KG_PER_MOL: Final[float] = 0.0289644
GAS_CONSTANT_US1976_J_PER_MOL_K: Final[float] = 8.31432


def temperature_at_height_k(
    *,
    reference_temperature_k: float,
    lapse_rate_k_per_km: float,
    height_above_reference_m: float,
) -> float:
    """Return ``T = T_ref - L dH`` for a constant lapse rate ``L``."""
    return float(reference_temperature_k) - float(lapse_rate_k_per_km) * (
        float(height_above_reference_m) / 1000.0
    )


def pressure_at_height_hpa(
    *,
    reference_pressure_hpa: float,
    reference_temperature_k: float,
    lapse_rate_k_per_km: float,
    height_above_reference_m: float,
) -> float:
    """Return the hydrostatic pressure ``dH`` metres above a reference level.

    The barometric formula of a layer with constant lapse rate ``L`` (the US
    Standard Atmosphere 1976 form)::

        P = P_ref (T / T_ref) ^ (g0 M / (R L)),   T = T_ref - L dH
        P = P_ref exp(-g0 M dH / (R T_ref))        for L = 0

    with constant gravity, so ``dH`` is read as a geometric height difference
    (the standard atmosphere tabulates geopotential height; the two differ by
    ``dH^2 / R_earth``, 4 mm over 100 m).  ``L`` may be negative (an
    inversion).
    """
    lapse_k_per_m = float(lapse_rate_k_per_km) / 1000.0
    reference_temperature = float(reference_temperature_k)
    rise = float(height_above_reference_m)
    gravity_ratio = (
        STANDARD_GRAVITY_M_PER_S2
        * DRY_AIR_MOLAR_MASS_KG_PER_MOL
        / (GAS_CONSTANT_US1976_J_PER_MOL_K)
    )
    if lapse_k_per_m == 0.0:
        return float(reference_pressure_hpa) * math.exp(
            -gravity_ratio * rise / reference_temperature
        )
    temperature = reference_temperature - lapse_k_per_m * rise
    if not temperature > 0.0:
        raise ValueError(
            f"a lapse rate of {float(lapse_rate_k_per_km)!r} K/km over "
            f"{rise!r} m takes {reference_temperature!r} K to {temperature!r} K"
        )
    # ``(T / T_ref)^(g0 M / (R L))`` evaluated as ``exp(k log1p(-L dH / T_ref))``:
    # for a small lapse the exponent is large and the base within rounding of
    # one, and the plain power would lose ``k * eps`` (1.7e-8 at 1e-7 K/km);
    # ``log1p`` keeps the product correct to a few ulps and the isothermal
    # branch its limit.
    return float(reference_pressure_hpa) * math.exp(
        (gravity_ratio / lapse_k_per_m)
        * math.log1p(-lapse_k_per_m * rise / reference_temperature)
    )


#: The WGS84 ellipsoid: semi-major axis (m) and flattening.
WGS84_SEMI_MAJOR_AXIS_M: Final[float] = 6_378_137.0
WGS84_FLATTENING: Final[float] = 1.0 / 298.257223563


def wgs84_ellipsoidal_height_m(geocentric_m: Any) -> npt.NDArray[np.float64]:
    """Return the WGS84 ellipsoidal height of geocentric ``(n, 3)`` positions.

    Heikkinen's (1982) exact closed-form conversion, as Zhu (1994), IEEE Trans.
    Aerosp. Electron. Syst. 30, 957, writes it: no iteration, and correct to
    well below a millimetre at any height near the Earth's surface.  Checked
    against pyuvdata's ``LatLonAlt_from_XYZ`` in the resolution tests.
    """
    xyz = np.atleast_2d(np.asarray(geocentric_m, dtype=np.float64))
    a = WGS84_SEMI_MAJOR_AXIS_M
    b = a * (1.0 - WGS84_FLATTENING)
    e2 = WGS84_FLATTENING * (2.0 - WGS84_FLATTENING)
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    p = np.hypot(x, y)
    big_f = 54.0 * b * b * z * z
    g = p * p + (1.0 - e2) * z * z - e2 * (a * a - b * b)
    c = e2 * e2 * big_f * p * p / (g * g * g)
    s = np.cbrt(1.0 + c + np.sqrt(c * c + 2.0 * c))
    k = s + 1.0 + 1.0 / s
    big_p = big_f / (3.0 * k * k * g * g)
    q = np.sqrt(1.0 + 2.0 * e2 * e2 * big_p)
    r0 = -(big_p * e2 * p) / (1.0 + q) + np.sqrt(
        0.5 * a * a * (1.0 + 1.0 / q)
        - big_p * (1.0 - e2) * z * z / (q * (1.0 + q))
        - 0.5 * big_p * p * p
    )
    u = np.hypot(p - e2 * r0, z)
    v = np.sqrt((p - e2 * r0) ** 2 + (1.0 - e2) * z * z)
    return u * (1.0 - b * b / (a * v))


class ZenithOpacityTable:
    """The resolved zenith opacity of every antenna row at every channel.

    The opacity is on **power** and split by the mapping function that
    carries it to a slant path: ``hydrostatic`` is mapped by the hydrostatic
    mapping function, ``wet`` by the wet one.  ITU-R P.676 fills both (oxygen
    and water vapour); a ``per_channel`` table fills the one the user named.

    Parameters
    ----------
    model
        The configured opacity model's name, recorded in the term's config.
    frequencies_hz
        ``(n_freq,)`` channel centres; a lookup at a channel whose frequency is
        not this exact value is refused.
    hydrostatic, wet
        ``(n_rows, n_freq)`` non-negative zenith opacities.
    """

    def __init__(
        self,
        *,
        model: str,
        frequencies_hz: Any,
        hydrostatic: Any,
        wet: Any,
    ) -> None:
        frequencies = np.array(frequencies_hz, dtype=np.float64, copy=True)
        if frequencies.ndim != 1 or frequencies.size < 1:
            raise ValueError("ZenithOpacityTable frequencies_hz must be 1-D, non-empty")
        tables: list[npt.NDArray[np.float64]] = []
        for name, values in (("hydrostatic", hydrostatic), ("wet", wet)):
            table = np.array(values, dtype=np.float64, copy=True, order="C")
            if table.ndim != 2 or table.shape[1] != frequencies.size:
                raise ValueError(
                    f"ZenithOpacityTable {name} must be (n_rows, {frequencies.size}), "
                    f"got {table.shape}"
                )
            if not bool(np.isfinite(table).all()) or bool((table < 0.0).any()):
                raise ValueError(
                    f"ZenithOpacityTable {name} must be finite and non-negative; a "
                    "negative opacity would amplify"
                )
            table.setflags(write=False)
            tables.append(table)
        if tables[0].shape != tables[1].shape:
            raise ValueError("ZenithOpacityTable hydrostatic and wet shapes differ")
        frequencies.setflags(write=False)
        self.model: str = str(model)
        self.frequencies_hz: npt.NDArray[np.float64] = frequencies
        self.hydrostatic: npt.NDArray[np.float64] = tables[0]
        self.wet: npt.NDArray[np.float64] = tables[1]

    @property
    def rows(self) -> int:
        """The number of antenna rows."""
        return int(self.hydrostatic.shape[0])

    @property
    def is_zero(self) -> bool:
        """``True`` when every entry of both tables is exactly zero."""
        return not bool(np.any(self.hydrostatic != 0.0) or np.any(self.wet != 0.0))

    @property
    def varies_with_frequency(self) -> bool:
        """``True`` when some row's opacity differs between two channels."""
        return bool(
            np.any(self.hydrostatic != self.hydrostatic[:, :1])
            or np.any(self.wet != self.wet[:, :1])
        )

    def at(self, row: int, freq_idx: int, frequency_hz: float) -> tuple[float, float]:
        """Return ``(tau_h, tau_w)`` for one row at one resolved channel."""
        index = int(freq_idx)
        if not 0 <= index < self.frequencies_hz.size:
            raise IndexError(
                f"the troposphere's opacity table has {self.frequencies_hz.size} "
                f"channels; channel {index} is out of range"
            )
        if float(self.frequencies_hz[index]) != float(frequency_hz):
            raise ValueError(
                f"channel {index} of the troposphere's opacity table is at "
                f"{float(self.frequencies_hz[index])!r} Hz, not {float(frequency_hz)!r} Hz"
            )
        return float(self.hydrostatic[row, index]), float(self.wet[row, index])


class AntennaSurfaceMeteorology:
    """Each antenna row's total pressure, temperature and vapour pressure.

    Built by :func:`antenna_surface_meteorology` from one reference
    measurement; every array is ``(n_rows,)`` and read-only.
    """

    def __init__(
        self,
        *,
        total_pressure_hpa: Any,
        temperature_k: Any,
        vapour_pressure_hpa: Any,
    ) -> None:
        def frozen(values: Any) -> npt.NDArray[np.float64]:
            array = np.array(values, dtype=np.float64, copy=True)
            array.setflags(write=False)
            return array

        self.total_pressure_hpa: npt.NDArray[np.float64] = frozen(total_pressure_hpa)
        self.temperature_k: npt.NDArray[np.float64] = frozen(temperature_k)
        self.vapour_pressure_hpa: npt.NDArray[np.float64] = frozen(vapour_pressure_hpa)

    @property
    def dry_pressure_hpa(self) -> npt.NDArray[np.float64]:
        """``p = P - e``, the dry-air pressure ITU-R P.676 reads."""
        return self.total_pressure_hpa - self.vapour_pressure_hpa


def antenna_surface_meteorology(
    *,
    pressure_hpa: float,
    temperature_k: float,
    relative_humidity_percent: float,
    saturation_vapour_pressure: str,
    temperature_lapse_rate_k_per_km: float,
    heights_above_reference_m: Any,
) -> AntennaSurfaceMeteorology:
    """Carry one reference measurement to every antenna's own height.

    ``T_i = T - L dH_i``; ``P_i`` from :func:`pressure_at_height_hpa`; the
    relative humidity is held fixed and ``e_i = RH e_s(T_i, P_i) / 100``, the
    reading RTKLIB's ``tropmodel()`` uses for a station off its reference
    height.  ``dH_i`` is the antenna's ellipsoidal height minus the reference
    position's; a constant geoid undulation cancels in the difference.

    Raises
    ------
    ValueError
        A temperature that leaves the saturation formula's published range at
        some antenna, or a lapse that takes it to or below 0 K.
    """
    rises = np.asarray(heights_above_reference_m, dtype=np.float64)
    pressures: list[float] = []
    temperatures: list[float] = []
    vapours: list[float] = []
    for rise in rises:
        temperature = temperature_at_height_k(
            reference_temperature_k=temperature_k,
            lapse_rate_k_per_km=temperature_lapse_rate_k_per_km,
            height_above_reference_m=float(rise),
        )
        pressure = pressure_at_height_hpa(
            reference_pressure_hpa=pressure_hpa,
            reference_temperature_k=temperature_k,
            lapse_rate_k_per_km=temperature_lapse_rate_k_per_km,
            height_above_reference_m=float(rise),
        )
        saturation = saturation_vapour_pressure_hpa(
            temperature_k=temperature,
            total_pressure_hpa=pressure,
            formula=saturation_vapour_pressure,
        )
        vapour = float(relative_humidity_percent) / 100.0 * saturation
        if not vapour < pressure:
            raise ValueError(
                f"the vapour pressure {vapour!r} hPa is not below the total "
                f"pressure {pressure!r} hPa"
            )
        pressures.append(pressure)
        temperatures.append(temperature)
        vapours.append(vapour)
    return AntennaSurfaceMeteorology(
        total_pressure_hpa=pressures,
        temperature_k=temperatures,
        vapour_pressure_hpa=vapours,
    )


def itu_r_p676_zenith_opacity_table(
    *,
    meteorology: AntennaSurfaceMeteorology,
    orthometric_heights_m: Any,
    frequencies_hz: Any,
    water_vapour: Literal["surface_density", "integrated_water_vapour"],
    integrated_water_vapour_kg_per_m2: float | None,
) -> ZenithOpacityTable:
    """Return the ITU-R P.676-12 Annex 2 zenith opacity of every row and channel.

    Oxygen goes to the ``hydrostatic`` table and water vapour to the ``wet``
    one.  Each row is evaluated at its own surface conditions; with the
    integrated-water-vapour method the one column is read at every antenna,
    with that antenna's height above mean sea level as the station height.

    Raises
    ------
    ValueError
        A channel outside the Recommendation's range (see
        :func:`~radiosim.core.jones.gaseous_absorption.refuse_outside_annex2_range`)
        or an antenna above 10 km.
    """
    frequencies = np.asarray(frequencies_hz, dtype=np.float64)
    frequency_ghz = absorption.refuse_outside_annex2_range(
        frequencies / 1e9, context="jones.T.opacity itu_r_p676_12_annex2"
    )
    heights = np.asarray(orthometric_heights_m, dtype=np.float64)
    limit_km = absorption.ANNEX2_MAXIMUM_STATION_HEIGHT_KM
    if bool((heights / 1000.0 > limit_km).any()):
        raise ValueError(
            "jones.T.opacity itu_r_p676_12_annex2 is stated for earth stations up "
            f"to {limit_km} km above mean sea level; an antenna is at "
            f"{float(heights.max())!r} m"
        )
    oxygen_rows: list[npt.NDArray[np.float64]] = []
    water_rows: list[npt.NDArray[np.float64]] = []
    for row in range(heights.size):
        oxygen_db, water_db = absorption.zenith_attenuation_db(
            frequency_ghz,
            dry_pressure_hpa=float(meteorology.dry_pressure_hpa[row]),
            vapour_pressure_hpa=float(meteorology.vapour_pressure_hpa[row]),
            temperature_k=float(meteorology.temperature_k[row]),
            water_vapour=water_vapour,
            integrated_water_vapour_kg_per_m2=integrated_water_vapour_kg_per_m2,
            station_height_km=float(heights[row]) / 1000.0,
        )
        oxygen_rows.append(oxygen_db * absorption.DB_TO_POWER_OPACITY)
        water_rows.append(water_db * absorption.DB_TO_POWER_OPACITY)
    return ZenithOpacityTable(
        model="itu_r_p676_12_annex2",
        frequencies_hz=frequencies,
        hydrostatic=oxygen_rows,
        wet=water_rows,
    )


def _per_row_table(field: str, values: Any, rows: int) -> npt.NDArray[np.float64]:
    """Return a validated, read-only ``(rows,)`` float array."""
    table = np.array(values, dtype=np.float64, copy=True, order="C")
    if table.shape != (rows,):
        raise ValueError(
            f"TroposphereJones {field} must have one entry per antenna row, got "
            f"{table.shape} for {rows} rows"
        )
    if not bool(np.isfinite(table).all()):
        raise ValueError(f"TroposphereJones {field} must be finite")
    table.setflags(write=False)
    return table


class TroposphereJones(JonesTerm):
    """Tropospheric delay and opacity ``T``.

    Constructed only by
    :func:`~radiosim.core.jones_terms.resolve_jones_terms`, from a validated
    ``jones.T`` block plus the resolved instrument's latitude, antenna heights
    and channels.

    Parameters
    ----------
    zenith_hydrostatic_delay_m, zenith_wet_delay_m : ndarray
        ``(n_antenna_rows,)`` zenith delays in metres, in solver antenna-row
        order.  They are per antenna and not per array because the
        Saastamoinen formulae read each antenna's own pressure, temperature,
        humidity and height.
    mapping_function : {"simple", "niell"}
        Which mapping function family carries both the delay and the opacity
        from zenith to the slant path.
    latitude_deg : float
        The array reference position's geodetic latitude, for the Niell tables.
    orthometric_heights_m : ndarray or None
        ``(n_antenna_rows,)`` heights above mean sea level (the geoid) in
        metres, for the Niell hydrostatic height correction.  Required with
        ``niell``; ``None`` with ``simple``, which reads no height.
    opacity : ZenithOpacityTable or None
        The resolved zenith power opacity per antenna row and channel, split
        into a hydrostatic-mapped and a wet-mapped part.  ``None`` is no
        opacity at all, which is the case in which ``T`` is unitary.
    minimum_elevation_deg : float
        The elevation below which the mapping function is refused (R13).  ``0``
        accepts every direction the horizon mask passes.
    local_frames : AntennaLocalFrames, optional
        Each antenna row's own horizon frame and latitude (``per_antenna``
        geometry).  ``None`` evaluates every row at the array reference
        position (``array_reference``).
    shared_geometry : SharedArrayGeometry, optional
        The error an ``array_reference`` document accepts; excludes
        ``local_frames``.  ``None`` with no ``local_frames`` checks nothing.
    own_zenith_hydrostatic_delay_m : ndarray, optional
        With ``shared_geometry``, the zenith hydrostatic delays at the antennas'
        own latitudes, where the model reads one; ``zenith_hydrostatic_delay_m``
        when absent.

    Raises
    ------
    ValueError
        A shape mismatch, an unknown mapping function, a missing height for
        ``niell``, or a minimum elevation outside ``[0, 90)``.
    """

    def __init__(
        self,
        *,
        zenith_hydrostatic_delay_m: npt.NDArray[np.float64],
        zenith_wet_delay_m: npt.NDArray[np.float64],
        mapping_function: str,
        latitude_deg: float,
        orthometric_heights_m: npt.NDArray[np.float64] | None,
        opacity: ZenithOpacityTable | None,
        minimum_elevation_deg: float,
        local_frames: AntennaLocalFrames | None = None,
        shared_geometry: SharedArrayGeometry | None = None,
        own_zenith_hydrostatic_delay_m: npt.NDArray[np.float64] | None = None,
    ) -> None:
        hydrostatic = np.array(
            zenith_hydrostatic_delay_m, dtype=np.float64, copy=True, order="C"
        )
        if hydrostatic.ndim != 1 or hydrostatic.size < 1:
            raise ValueError(
                "TroposphereJones zenith_hydrostatic_delay_m must have one entry "
                f"per antenna row, got shape {hydrostatic.shape}"
            )
        rows = int(hydrostatic.size)
        if not bool(np.isfinite(hydrostatic).all()):
            raise ValueError(
                "TroposphereJones zenith_hydrostatic_delay_m must be finite"
            )
        hydrostatic.setflags(write=False)
        if mapping_function not in MAPPING_FUNCTIONS:
            raise ValueError(
                f"TroposphereJones mapping_function must be one of "
                f"{MAPPING_FUNCTIONS}, got {mapping_function!r}"
            )
        latitude = float(latitude_deg)
        if not math.isfinite(latitude) or not -90.0 <= latitude <= 90.0:
            raise ValueError("TroposphereJones latitude_deg must be in [-90, 90]")
        if opacity is not None and opacity.rows != rows:
            raise ValueError(
                f"TroposphereJones opacity has {opacity.rows} antenna rows, the "
                f"zenith delays {rows}"
            )
        minimum_elevation = float(minimum_elevation_deg)
        if not math.isfinite(minimum_elevation) or not 0.0 <= minimum_elevation < 90.0:
            raise ValueError(
                "TroposphereJones minimum_elevation_deg must be in [0, 90)"
            )
        self._zenith_hydrostatic_delay_m = hydrostatic
        self._zenith_wet_delay_m = _per_row_table(
            "zenith_wet_delay_m", zenith_wet_delay_m, rows
        )
        if orthometric_heights_m is None:
            if mapping_function == "niell":
                raise ValueError(
                    "TroposphereJones needs orthometric_heights_m with the niell "
                    "mapping function, whose hydrostatic part has a height "
                    "correction"
                )
            self._heights_m = None
        else:
            self._heights_m = _per_row_table(
                "orthometric_heights_m", orthometric_heights_m, rows
            )
        if local_frames is not None and local_frames.n_antenna_rows != rows:
            raise ValueError(
                f"TroposphereJones local_frames has {local_frames.n_antenna_rows} "
                f"antenna rows, the zenith delays {rows}"
            )
        if shared_geometry is not None and (
            local_frames is not None or shared_geometry.frames.n_antenna_rows != rows
        ):
            raise ValueError(
                "TroposphereJones shared_geometry needs one row per antenna row and "
                "no local_frames"
            )
        self._local_frames = local_frames
        self._shared_geometry = shared_geometry
        self._own_zenith_hydrostatic_delay_m = (
            hydrostatic
            if own_zenith_hydrostatic_delay_m is None
            else _per_row_table(
                "own_zenith_hydrostatic_delay_m", own_zenith_hydrostatic_delay_m, rows
            )
        )
        self._mapping_function = str(mapping_function)
        self._latitude_deg = latitude
        self._opacity = opacity
        self._minimum_elevation_deg = minimum_elevation

    # ------------------------------------------------------------------ shape

    @property
    @override
    def name(self) -> str:
        return "T"

    @property
    @override
    def term_status(self) -> str:
        """``"implemented"``: ``T`` carries the exact mathematics."""
        return "implemented"

    @property
    def mapping_function(self) -> str:
        """The resolved mapping function name."""
        return self._mapping_function

    @property
    def antenna_geometry(self) -> str:
        """``per_antenna`` or ``array_reference``."""
        return "array_reference" if self._local_frames is None else "per_antenna"

    @property
    def shared_geometry(self) -> SharedArrayGeometry | None:
        """The error an ``array_reference`` document accepts, or ``None``."""
        return self._shared_geometry

    @property
    def opacity(self) -> ZenithOpacityTable | None:
        """The resolved zenith opacity table, or ``None`` for no opacity."""
        return self._opacity

    @property
    def orthometric_heights_m(self) -> npt.NDArray[np.float64] | None:
        """One height above mean sea level per antenna row, or ``None``."""
        return self._heights_m

    @property
    def minimum_elevation_deg(self) -> float:
        """The elevation floor below which R13 refuses to evaluate."""
        return self._minimum_elevation_deg

    @property
    def zenith_hydrostatic_delay_m(self) -> npt.NDArray[np.float64]:
        """One zenith hydrostatic delay per antenna row, read-only."""
        return self._zenith_hydrostatic_delay_m

    @property
    def zenith_wet_delay_m(self) -> npt.NDArray[np.float64]:
        """One zenith wet delay per antenna row, read-only."""
        return self._zenith_wet_delay_m

    @property
    @override
    def is_direction_dependent(self) -> bool:
        """``True``: both the mapping function and the opacity read the elevation."""
        return True

    @property
    @override
    def is_time_dependent(self) -> bool:
        """``True``: a direction's elevation changes with time, and so does its delay."""
        return True

    @property
    @override
    def is_frequency_dependent(self) -> bool:
        """``True`` for any non-zero zenith delay or a channel-varying opacity.

        The delay is a phase slope in frequency.  The opacity is chromatic under
        ITU-R P.676 and under a ``per_channel`` table whose values differ; a
        ``per_channel`` table with one value at every channel really is
        achromatic, and with no delay ``T`` then reports ``False`` rather than a
        vacuous ``True``.
        """
        return self._has_delay or (
            self._opacity is not None and self._opacity.varies_with_frequency
        )

    @property
    def _has_delay(self) -> bool:
        return bool(
            np.any(self._zenith_hydrostatic_delay_m != 0.0)
            or np.any(self._zenith_wet_delay_m != 0.0)
        )

    @property
    def _has_opacity(self) -> bool:
        return self._opacity is not None and not self._opacity.is_zero

    @override
    def is_diagonal(self) -> bool:
        """``True`` always: ``T`` is a scalar times ``I2`` by construction."""
        return True

    @override
    def is_scalar(self) -> bool:
        """``True`` always: both factors multiply the identity."""
        return True

    @override
    def is_unitary(self) -> bool:
        """``True`` only with the opacity disabled.

        This is the flag that separates ``T`` from every other propagation term: an absorbing atmosphere removes power, so ``T T^H = |a|^2 I2``
        with ``|a| < 1``, and a term that claimed unitarity here would be
        claiming the sky is brighter than the correlator sees.
        """
        return not self._has_opacity

    def is_identity(self) -> bool:
        """``True`` when both zenith delays and the opacity are exactly zero.

        R7's condition verbatim: a transparent atmosphere of zero excess path
        cannot change the visibilities at any frequency, direction or time.
        """
        return not self._has_delay and not self._has_opacity

    # --------------------------------------------------------------- physics

    def antenna_altitude_rad(
        self, antenna_idx: int, directions: DirectionBatch
    ) -> npt.NDArray[np.float64]:
        """Return the elevations this antenna's mapping functions read, radians."""
        row = self._require_row(antenna_idx)
        if self._local_frames is None:
            return directions.alt_rad
        return self._local_frames.horizontal(row, directions)[0]

    def _row_latitude_deg(self, row: int) -> float:
        """Return the latitude this antenna's Niell coefficients are read at."""
        if self._local_frames is None:
            return self._latitude_deg
        return math.degrees(float(self._local_frames.latitudes_rad[row]))

    def reject_low_elevation(
        self, directions: DirectionBatch, antenna_idx: int | None = None
    ) -> None:
        """Raise R13 when a direction below the configured floor reaches ``T``.

        Raised at evaluation and not at resolution, because the condition R13
        states -- "a direction survives the horizon mask below
        ``minimum_elevation_deg``" -- is a statement about directions, and the
        first direction exists only when the solver resolves one for a
        ``(time, frequency)`` step.  Both mapping functions grow without bound as
        ``el -> 0``, and RadioSim refuses rather than writing an unbounded delay
        into a visibility.

        With ``per_antenna`` geometry the elevation is the antenna's own, and a
        direction above the array reference's horizon can be at or below an
        antenna's, where there is no slant path: refused at every floor.
        """
        if self._local_frames is not None and antenna_idx is not None:
            self._reject_low_antenna_elevation(directions, int(antenna_idx))
            return
        if self._minimum_elevation_deg <= 0.0 or directions.n_dir == 0:
            return
        lowest_deg = math.degrees(float(np.min(directions.alt_rad)))
        if lowest_deg >= self._minimum_elevation_deg:
            return
        raise InvalidJonesConfigError(
            f"jones.T.minimum_elevation_deg={self._minimum_elevation_deg} excludes "
            f"no direction, but the mapping function diverges below "
            f"{self._minimum_elevation_deg} deg; raise the minimum elevation or the "
            "horizon mask."
        )

    def _reject_low_antenna_elevation(
        self, directions: DirectionBatch, row: int
    ) -> None:
        """R13 at one antenna's own elevation."""
        if directions.n_dir == 0:
            return
        lowest_deg = math.degrees(
            float(np.min(self.antenna_altitude_rad(row, directions)))
        )
        if lowest_deg > 0.0 and lowest_deg >= self._minimum_elevation_deg:
            return
        raise InvalidJonesConfigError(
            f"jones.T.minimum_elevation_deg={self._minimum_elevation_deg} excludes "
            f"no direction, but one is at {lowest_deg:.6g} deg at antenna row {row} "
            "(antenna_geometry 'per_antenna'), and the mapping function diverges at "
            "that antenna's horizon; remove the sources that low from the sky, or "
            "lower the minimum elevation if it is above 0 there."
        )

    def _shared_error_bound(
        self,
        row: int,
        lowest_rad: float,
        time_mjd: float,
        *,
        hydrostatic: tuple[float, float],
        wet: float,
    ) -> float:
        """Return the largest error of ``w_h m_h + w_w m_w`` at ``lowest_rad``.

        ``hydrostatic`` is ``w_h`` at the antenna's own latitude and at the
        reference's.  Both mapping functions fall with elevation, so over the own
        elevations ``[el - theta, el + theta]`` each part is farthest from the
        reference value at one of the two ends; the parts are added without their
        signs.  ``inf`` where the own elevation can be at or below the horizon, or,
        for Niell's function below sea level, within 0.4 degrees of it.
        """
        shared = self._shared_geometry
        if shared is None:
            raise ValueError("only a term with shared_geometry has this bound")
        tilt = shared.frames.tilt_rad(row)
        low = lowest_rad - tilt
        height_m = 0.0 if self._heights_m is None else float(self._heights_m[row])
        niell = self._mapping_function == "niell"
        if low <= (
            _NIELL_BELOW_SEA_LEVEL_FLOOR_RAD if niell and height_m < 0.0 else 0.0
        ):
            return math.inf
        ends = np.array([low, min(lowest_rad + tilt, 0.5 * math.pi)])
        own_latitude = math.degrees(float(shared.frames.latitudes_rad[row]))
        day_of_year = day_of_year_from_mjd(time_mjd)

        def largest(component: Literal["hydrostatic", "wet"], own: float, ref: float):
            def mapping(altitude: Any, latitude_deg: float) -> Any:
                if not niell:
                    return simple_mapping_function(altitude)
                return niell_mapping_function(
                    altitude,
                    component=component,
                    latitude_deg=latitude_deg,
                    height_m=height_m,
                    day_of_year=day_of_year,
                )

            reference = ref * mapping(np.array([lowest_rad]), self._latitude_deg)
            return float(np.max(np.abs(own * mapping(ends, own_latitude) - reference)))

        own_weight, reference_weight = hydrostatic
        return largest("hydrostatic", own_weight, reference_weight) + largest(
            "wet", wet, wet
        )

    def shared_delay_error_bound_m(
        self, antenna_idx: int, lowest_rad: float, time_mjd: float
    ) -> float:
        """Return the largest slant-delay error ``array_reference`` can make, in m.

        For one antenna, over every azimuth of a direction at elevation
        ``lowest_rad`` at the reference.  The bound falls with elevation, so the
        lowest direction of a batch covers the batch.
        """
        row = self._require_row(antenna_idx)
        return self._shared_error_bound(
            row,
            lowest_rad,
            time_mjd,
            hydrostatic=(
                float(self._own_zenith_hydrostatic_delay_m[row]),
                float(self._zenith_hydrostatic_delay_m[row]),
            ),
            wet=float(self._zenith_wet_delay_m[row]),
        )

    def shared_opacity_error_bound(
        self,
        antenna_idx: int,
        lowest_rad: float,
        time_mjd: float,
        *,
        freq_idx: int,
        frequency_hz: float,
    ) -> float:
        """Return the largest slant-opacity error ``array_reference`` can make.

        The opacity is on power, in nepers, as configured; see
        :meth:`shared_delay_error_bound_m`.
        """
        row = self._require_row(antenna_idx)
        if self._opacity is None:
            return 0.0
        hydrostatic, wet = self._opacity.at(row, freq_idx, frequency_hz)
        return self._shared_error_bound(
            row,
            lowest_rad,
            time_mjd,
            hydrostatic=(hydrostatic, hydrostatic),
            wet=wet,
        )

    def reject_shared_geometry(
        self,
        antenna_idx: int,
        directions: DirectionBatch,
        *,
        freq_idx: int,
        frequency_hz: float,
        time_mjd: float,
        time_idx: int,
    ) -> None:
        """Refuse directions the stated ``array_reference`` tolerance does not cover.

        Raised at evaluation, like :meth:`reject_low_elevation` and for the same
        reason: the bound belongs to directions.
        """
        shared = self._shared_geometry
        if shared is None or directions.n_dir == 0:
            return
        lowest = float(np.min(directions.alt_rad))
        unbounded_where = (
            "a direction can be too close to that antenna's own horizon, or below "
            "it, for the mapping function"
        )
        reason = shared.violation(
            antenna_idx,
            lambda row: self.shared_delay_error_bound_m(row, lowest, time_mjd),
            tolerance="slant_delay_m",
            quantity="slant delay",
            unit=" m",
            unbounded_where=unbounded_where,
            time_idx=time_idx,
        )
        if reason is None and self._opacity is not None:
            reason = shared.violation(
                antenna_idx,
                lambda row: self.shared_opacity_error_bound(
                    row,
                    lowest,
                    time_mjd,
                    freq_idx=freq_idx,
                    frequency_hz=frequency_hz,
                ),
                tolerance="slant_opacity",
                quantity="slant opacity",
                unit="",
                unbounded_where=unbounded_where,
                time_idx=time_idx,
            )
        if reason is not None:
            raise InvalidJonesConfigError(reason)

    def mapping_factors(
        self,
        alt_rad: Any,
        *,
        antenna_idx: int,
        time_mjd: float,
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Return ``(m_h, m_w)`` for one antenna over a set of its elevations.

        Public because the two factors are what the invariant tests compare
        against the published Niell values and the ``1/sin(el)`` limit.
        """
        row = self._require_row(antenna_idx)
        if self._mapping_function == "simple":
            simple = simple_mapping_function(alt_rad)
            return simple, simple
        day_of_year = day_of_year_from_mjd(time_mjd)
        assert self._heights_m is not None
        hydrostatic = niell_mapping_function(
            alt_rad,
            component="hydrostatic",
            latitude_deg=self._row_latitude_deg(row),
            height_m=float(self._heights_m[row]),
            day_of_year=day_of_year,
        )
        wet = niell_mapping_function(
            alt_rad,
            component="wet",
            latitude_deg=self._row_latitude_deg(row),
            day_of_year=day_of_year,
        )
        return hydrostatic, wet

    def delay_s(
        self,
        antenna_idx: int,
        directions: DirectionBatch,
        time_mjd: float,
    ) -> npt.NDArray[np.float64]:
        """Return this antenna's excess tropospheric delay per direction, in seconds.

        ``(ZHD m_h + ZWD m_w) / c``.  Frequency-free by construction: the neutral
        atmosphere's excess path is non-dispersive at radio wavelengths, and that
        is the property the three-way delay discrimination test rests on.

        Raises
        ------
        ValueError
            A direction at or below the horizon, or a ``nan`` elevation.
        OverflowError
            A delay larger than the largest ``float64`` (1.8e308 s), which needs
            ``sin(el)`` below about 4.3e-317 for a 2.3 m zenith delay.
        """
        row = self._require_row(antenna_idx)
        altitude = self.antenna_altitude_rad(row, directions)
        delay = self._delay_seconds(row, altitude, time_mjd)
        _refuse_overflow(
            "TroposphereJones.delay_s",
            altitude,
            delay,
            "the slant delay",
            self._mapping_cause,
        )
        return delay

    @property
    def _mapping_cause(self) -> str:
        """Name the part of the mapping that diverges at the horizon."""
        return _FLAT_CAUSE if self._mapping_function == "simple" else _HEIGHT_CAUSE

    def _delay_seconds(
        self, row: int, alt_rad: Any, time_mjd: float
    ) -> npt.NDArray[np.float64]:
        """Return ``(ZHD m_h + ZWD m_w) / c``; ``+-inf`` only where it overflows.

        Below ``sin(el)`` of about 5.6e-309 a mapping factor can pass the
        largest ``float64`` while the delay in seconds does not: ``2.3 m / (c
        sin(el))`` is 7.7e301 s at 1e-310 rad.  The sum then comes out ``inf``,
        or ``nan`` for a component with a zero zenith delay (``0 * inf``).  On
        those directions only, the delay is formed again with the diverging part
        divided out last,
        ``(ZHD A_h + ZWD A_w) / c + ((ZHD B_h + ZWD B_w) / c) / sin(el)``, where
        each mapping is ``A + B / sin(el)``: ``A = 0, B = 1`` for the flat
        mapping, ``A = f_h - f_ht H_km, B = H_km`` for Niell's hydrostatic one,
        and ``A = f_w, B = 0`` for the wet one.  A zero zenith delay then
        contributes exactly zero.  Every other direction keeps the plain sum and
        its rounding.
        """
        return self._mapped_sum(
            row,
            alt_rad,
            time_mjd,
            hydrostatic_weight=float(self._zenith_hydrostatic_delay_m[row]),
            wet_weight=float(self._zenith_wet_delay_m[row]),
            divisor=SPEED_OF_LIGHT_M_PER_S,
        )

    def _mapped_sum(
        self,
        row: int,
        alt_rad: Any,
        time_mjd: float,
        *,
        hydrostatic_weight: float,
        wet_weight: float,
        divisor: float,
    ) -> npt.NDArray[np.float64]:
        """Return ``(w_h m_h + w_w m_w) / divisor`` with the near-horizon rewrite.

        The one evaluation both slant quantities share: the delay is
        ``(ZHD m_h + ZWD m_w) / c`` and the opacity exponent is
        ``(tau_h m_h + tau_w m_w) / 2``, each carried from zenith by the
        configured mapping functions.  Where the plain sum is not a finite
        ``float64`` it is formed again as
        ``(w_h A_h + w_w A_w) / divisor + ((w_h B_h + w_w B_w) / divisor) / sin(el)``
        (see :meth:`_delay_seconds`).
        """
        mapping_name = f"{self._mapping_function}_mapping_function"
        sine_elevation = _sine_above_horizon(mapping_name, alt_rad)
        hydrostatic_m = float(hydrostatic_weight)
        wet_m = float(wet_weight)
        day_of_year = NIELL_PHASE_DAY_OF_YEAR
        height_km = 0.0
        if self._mapping_function == "simple":
            simple = _flat_mapping(sine_elevation)
            hydrostatic = wet = simple
        else:
            assert self._heights_m is not None
            height_km = float(self._heights_m[row]) / 1000.0
            day_of_year = day_of_year_from_mjd(time_mjd)
            hydrostatic = _niell_from_sine(
                sine_elevation,
                component="hydrostatic",
                latitude_deg=self._row_latitude_deg(row),
                height_m=float(self._heights_m[row]),
                day_of_year=day_of_year,
            )
            wet = _niell_from_sine(
                sine_elevation,
                component="wet",
                latitude_deg=self._row_latitude_deg(row),
                day_of_year=day_of_year,
            )
        with np.errstate(over="ignore", invalid="ignore"):
            excess_path_m = hydrostatic_m * hydrostatic + wet_m * wet
            delay = excess_path_m / divisor
            overflowed = ~np.isfinite(delay)
            if not bool(overflowed.any()):
                return delay
            if self._mapping_function == "simple":
                finite_part = np.zeros(sine_elevation.shape, dtype=np.float64)
                inverse_sine_m = hydrostatic_m + wet_m
            else:
                zero_height = _niell_from_sine(
                    sine_elevation,
                    component="hydrostatic",
                    latitude_deg=self._row_latitude_deg(row),
                    day_of_year=day_of_year,
                )
                height_mapping = _continued_fraction(
                    sine_elevation, *NIELL_HEIGHT_CORRECTION
                )
                finite_part = (
                    hydrostatic_m * (zero_height - height_mapping * height_km)
                    + wet_m * wet
                )
                inverse_sine_m = hydrostatic_m * height_km
            near_horizon = (
                finite_part / divisor + (inverse_sine_m / divisor) / sine_elevation
            )
            return np.where(overflowed, near_horizon, delay)

    def opacity_attenuation(
        self,
        antenna_idx: int,
        directions: DirectionBatch,
        *,
        freq_idx: int,
        frequency_hz: float,
        time_mjd: float,
    ) -> npt.NDArray[np.float64]:
        """Return the **voltage** attenuation ``exp(-(tau_h m_h + tau_w m_w) / 2)``.

        One factor of two, stated once: the zenith opacities are on power and
        this is a voltage Jones matrix, so a baseline of two identical antennas
        is scaled by ``exp(-(tau_h m_h + tau_w m_w))`` in visibility amplitude.

        The airmasses are the configured mapping functions, the same ones that
        carry the delay: ``1 / sin el`` for both parts under ``simple`` (ITU-R
        P.676-12 eq. 40, the cosecant law), and Niell's hydrostatic and wet
        functions under ``niell``.  The opacities are this antenna's at this
        channel, from the resolved :class:`ZenithOpacityTable`.

        Just above the horizon an airmass can pass the largest ``float64``; the
        exponent is then formed with the diverging part divided out last, and
        the factor is the exact limit ``0`` unless the opacity is small enough
        for that quotient to stay finite.

        Raises
        ------
        ValueError
            A direction at or below the horizon, or a ``nan`` elevation, whether
            or not an opacity is set.  Below the horizon ``sin el`` is negative
            and the factor would be a gain (152 at -0.57 degrees for
            ``tau_0 = 0.1``).  A channel whose frequency is not the table's.
        """
        row = self._require_row(antenna_idx)
        altitude = self.antenna_altitude_rad(row, directions)
        _ = _sine_above_horizon("TroposphereJones.opacity_attenuation", altitude)
        if not self._has_opacity:
            return np.ones(directions.n_dir, dtype=np.float64)
        assert self._opacity is not None
        hydrostatic, wet = self._opacity.at(row, freq_idx, frequency_hz)
        half_exponent = self._mapped_sum(
            row,
            altitude,
            time_mjd,
            hydrostatic_weight=0.5 * hydrostatic,
            wet_weight=0.5 * wet,
            divisor=1.0,
        )
        with np.errstate(over="ignore", invalid="ignore"):
            return np.exp(-half_exponent)

    def _require_row(self, antenna_idx: int) -> int:
        row = int(antenna_idx)
        if row < 0 or row >= self._zenith_hydrostatic_delay_m.size:
            raise IndexError(
                f"TroposphereJones has {self._zenith_hydrostatic_delay_m.size} "
                f"antenna rows; row {row} is out of range."
            )
        return row

    @override
    def compute_jones_batch(
        self,
        *,
        antenna_idx: int,
        directions: DirectionBatch,
        frequency_hz: float,
        freq_idx: int,
        time_mjd: float,
        time_idx: int,
        backend: Any,
        dtype: Any,
    ) -> Any:
        """Return this antenna's ``(n_dir, 2, 2)`` tropospheric matrices.

        Direction-dependent, so the return is one matrix per direction.
        ``time_mjd`` is read here and not only through the
        direction batch, because the Niell hydrostatic coefficients carry a
        seasonal term and the day of year is not recoverable from a set of
        elevations.

        All arithmetic runs on the host over ``float64`` arrays and no device
        value is read back.  The one branch on array values is the near-horizon
        case below, on host values.

        Just above the horizon the slant delay or its phase ``2 pi nu tau`` can
        pass the largest ``float64``.  The matrix is returned wherever the phase
        is a finite ``float64``.  Where it is not and the opacity factor has
        underflowed to exactly ``0``, the matrix is ``0`` -- its correctly
        rounded value whatever the phase.  Where it is not and the factor is not
        ``0``, ``OverflowError`` names the cause, rather than letting ``inf``
        become a ``nan`` that the finiteness check would report as a defect in
        the term.

        Raises
        ------
        ValueError
            A ``frequency_hz`` that is ``inf`` or ``nan``, or a direction at or
            below the horizon.
        OverflowError
            A delay phase with no ``float64`` value where the opacity factor
            is not ``0``.
        """
        frequency = float(frequency_hz)
        if not math.isfinite(frequency):
            raise ValueError(
                "TroposphereJones.compute_jones_batch needs a finite "
                f"frequency_hz; got {frequency!r}"
            )
        row = self._require_row(antenna_idx)
        self.reject_low_elevation(directions, row)
        self.reject_shared_geometry(
            row,
            directions,
            freq_idx=freq_idx,
            frequency_hz=frequency,
            time_mjd=time_mjd,
            time_idx=time_idx,
        )
        altitude = self.antenna_altitude_rad(row, directions)
        attenuation = self.opacity_attenuation(
            row,
            directions,
            freq_idx=freq_idx,
            frequency_hz=frequency,
            time_mjd=time_mjd,
        )
        # The slant delay depends on the step, not the channel (row P1).
        delay = directions.memoized(
            ("T_delay_seconds", id(self), row, float(time_mjd)),
            lambda: (self, self._delay_seconds(row, altitude, time_mjd)),
        )[1]
        with np.errstate(over="ignore", invalid="ignore"):
            argument = -2j * np.pi * frequency * delay
        unrepresentable = ~np.isfinite(argument)
        if bool(unrepresentable.any()):
            opaque = attenuation == 0.0
            _refuse_overflow(
                "TroposphereJones.compute_jones_batch",
                altitude,
                np.where(unrepresentable & ~opaque, np.inf, 0.0),
                "the delay phase 2 pi nu tau",
                self._mapping_cause,
            )
            argument = np.where(unrepresentable, 0.0, argument)
        scalar = attenuation * np.exp(argument)
        block = np.zeros((scalar.size, 2, 2), dtype=np.complex128)
        block[:, 0, 0] = scalar
        block[:, 1, 1] = scalar
        require_finite_jones_block(self.name, block)
        return backend.xp.array(block, dtype=dtype)

    @override
    def get_config(self) -> dict[str, Any]:
        """Include the resolved atmosphere in the term's record."""
        config = super().get_config()
        config["zenith_hydrostatic_delay_m"] = [
            float(value) for value in self._zenith_hydrostatic_delay_m
        ]
        config["zenith_wet_delay_m"] = [
            float(value) for value in self._zenith_wet_delay_m
        ]
        config["mapping_function"] = self._mapping_function
        config["antenna_geometry"] = self.antenna_geometry
        if self._shared_geometry is not None:
            config["array_reference_tolerance"] = dict(self._shared_geometry.tolerances)
        config["latitude_deg"] = self._latitude_deg
        config["orthometric_heights_m"] = (
            None if self._heights_m is None else [float(h) for h in self._heights_m]
        )
        if self._opacity is None:
            config["opacity"] = None
        else:
            config["opacity"] = {
                "model": self._opacity.model,
                "frequencies_hz": [float(f) for f in self._opacity.frequencies_hz],
                "hydrostatic_zenith_opacity": self._opacity.hydrostatic.tolist(),
                "wet_zenith_opacity": self._opacity.wet.tolist(),
            }
        config["minimum_elevation_deg"] = self._minimum_elevation_deg
        return config
