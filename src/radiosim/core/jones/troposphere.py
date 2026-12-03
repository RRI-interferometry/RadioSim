"""The tropospheric term (T).

``T_p(s, nu, t)`` carries the neutral atmosphere's two effects in one
antenna-side factor -- excess path delay and opacity attenuation -- and both are
scalars times the identity::

    T_p(s, nu) = a_opacity(s) * exp( -2 pi i nu tau_trop(s) ) * I2

    tau_trop(s) = ( ZHD m_h(el) + ZWD m_w(el) ) / c
    a_opacity(s) = exp( -tau_0 / (2 sin el) )

so ``T`` commutes with every other term.  That is stated *and* tested rather
than assumed.

The factor of two in the opacity exponent
-----------------------------------------
It is deliberate, and it is the single easiest sign-class error in this term.
``T`` is a **voltage** Jones matrix while the opacity ``tau_0`` is defined on
**power**, so the voltage attenuation is ``exp(-tau/2)`` per antenna and the
visibility of a baseline of two identical antennas is scaled by ``exp(-tau)``.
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

Zenith delays
-------------
``ZHD``, the zenith hydrostatic delay, is either configured directly or computed
by the Saastamoinen formula::

    ZHD = 0.0022768 P_0 / (1 - 0.00266 cos(2 lat) - 0.00028 h_km)

with the surface pressure ``P_0`` in hPa, the site's geodetic latitude, and the
antenna's height above sea level in kilometres -- both of which the resolved
instrument already carries.  ``ZWD``, the zenith wet delay, is configured
directly and has **no** model: every credible wet model needs humidity and
temperature profiles RadioSim does not have, and inventing one would be a
configuration surface with nothing behind it.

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

RadioSim models the zenith opacity as one configured number per run: a
frequency-dependent ``tau_0(nu)`` would need an atmospheric absorption model,
which is an atmospheric data ingestion that is out of scope.  The number is applied at
every channel, and the docstring says so rather than the field pretending
otherwise.

Delay and opacity are one term with two sub-blocks, not two classes: the model
is a field, not a subclass.  Stochastic turbulent screens are out
of scope.

References
----------
Saastamoinen (1972), in *The Use of Artificial Satellites for Geodesy*,
Geophys. Monogr. Ser. 15, 247 -- the zenith hydrostatic delay.
Niell (1996), J. Geophys. Res. 101, 3227, Tables 3 and 4 -- the mapping
functions and their coefficients.  His printed eqs. (4) and (5) carry
misprints, noted in the header of RTKLIB's ``tropmapf()`` (``rtkcmn.c``: "original
JGR paper of [5] has bugs in eq.(4) and (5)"); the corrected forms used here are
the ones Foelsche & Kirchengast (2002), GRL 29(10), 1473, eqs. 9-10 print, and
Mangum & Wallace (2015), PASP 127, 74 (arXiv:1411.1617) discuss eq. (4).
Thompson, Moran & Swenson (2017), *Interferometry and Synthesis in Radio
Astronomy*, 3rd ed., Sections 13.1-13.2.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Final, Literal

import numpy as np
import numpy.typing as npt

from radiosim.core.jones.base import JonesTerm
from radiosim.core.jones_errors import (
    InvalidJonesConfigError,
    require_finite_jones_block,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from radiosim.core.jones.directions import DirectionBatch

__all__ = [
    "MAPPING_FUNCTIONS",
    "NIELL_HEIGHT_CORRECTION",
    "NIELL_LATITUDES_DEG",
    "NIELL_PHASE_DAY_OF_YEAR",
    "SPEED_OF_LIGHT_M_PER_S",
    "TroposphereJones",
    "day_of_year_from_mjd",
    "niell_mapping_function",
    "saastamoinen_zenith_hydrostatic_delay_m",
    "simple_mapping_function",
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
        The site's height above sea level, in metres.  Used only by the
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
    ``jones.T`` block plus the resolved instrument's latitude and antenna
    heights.

    Parameters
    ----------
    zenith_hydrostatic_delay_m, zenith_wet_delay_m : ndarray
        ``(n_antenna_rows,)`` zenith delays in metres, in solver antenna-row
        order.  They are per antenna and not per array because the Saastamoinen
        formula reads each antenna's own height.
    mapping_function : {"simple", "niell"}
        Which mapping function both components use.
    latitude_deg : float
        The array's geodetic latitude, for the Niell tables.
    heights_m : ndarray
        ``(n_antenna_rows,)`` heights above sea level in metres, for the Niell
        hydrostatic height correction.
    zenith_opacity : float or None
        The dimensionless zenith opacity on **power**.  ``None`` is no opacity
        at all, which is the case in which ``T`` is unitary.
    minimum_elevation_deg : float
        The elevation below which the mapping function is refused (R13).  ``0``
        accepts every direction the horizon mask passes.

    Raises
    ------
    ValueError
        A shape mismatch, an unknown mapping function, a negative opacity, or a
        minimum elevation outside ``[0, 90)``.
    """

    def __init__(
        self,
        *,
        zenith_hydrostatic_delay_m: npt.NDArray[np.float64],
        zenith_wet_delay_m: npt.NDArray[np.float64],
        mapping_function: str,
        latitude_deg: float,
        heights_m: npt.NDArray[np.float64],
        zenith_opacity: float | None,
        minimum_elevation_deg: float,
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
        opacity = None if zenith_opacity is None else float(zenith_opacity)
        if opacity is not None and (not math.isfinite(opacity) or opacity < 0.0):
            raise ValueError(
                "TroposphereJones zenith_opacity must be non-negative; a negative "
                "opacity would amplify"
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
        self._heights_m = _per_row_table("heights_m", heights_m, rows)
        self._mapping_function = str(mapping_function)
        self._latitude_deg = latitude
        self._zenith_opacity = opacity
        self._minimum_elevation_deg = minimum_elevation

    # ------------------------------------------------------------------ shape

    @property
    def name(self) -> str:
        return "T"

    @property
    def term_status(self) -> str:
        """``"implemented"``: ``T`` carries the exact mathematics."""
        return "implemented"

    @property
    def mapping_function(self) -> str:
        """The resolved mapping function name."""
        return self._mapping_function

    @property
    def zenith_opacity(self) -> float | None:
        """The resolved zenith opacity on power, or ``None`` for no opacity."""
        return self._zenith_opacity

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
    def is_direction_dependent(self) -> bool:
        """``True``: both the mapping function and the opacity read the elevation."""
        return True

    @property
    def is_time_dependent(self) -> bool:
        """``True``: a direction's elevation changes with time, and so does its delay."""
        return True

    @property
    def is_frequency_dependent(self) -> bool:
        """``True`` for any non-zero zenith delay, and ``False`` for opacity alone.

        The delay is a phase slope in frequency; the opacity, as RadioSim models
        it, is one number for the whole band.  A ``T`` configured with opacity
        only really is achromatic, so claiming chromaticity for it would be a
        false ``True`` -- the vacuous-flag failure mode.
        """
        return self._has_delay

    @property
    def _has_delay(self) -> bool:
        return bool(
            np.any(self._zenith_hydrostatic_delay_m != 0.0)
            or np.any(self._zenith_wet_delay_m != 0.0)
        )

    @property
    def _has_opacity(self) -> bool:
        return self._zenith_opacity is not None and self._zenith_opacity != 0.0

    def is_diagonal(self) -> bool:
        """``True`` always: ``T`` is a scalar times ``I2`` by construction."""
        return True

    def is_scalar(self) -> bool:
        """``True`` always: both factors multiply the identity."""
        return True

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

    def reject_low_elevation(self, directions: DirectionBatch) -> None:
        """Raise R13 when a direction below the configured floor reaches ``T``.

        Raised at evaluation and not at resolution, because the condition R13
        states -- "a direction survives the horizon mask below
        ``minimum_elevation_deg``" -- is a statement about directions, and the
        first direction exists only when the solver resolves one for a
        ``(time, frequency)`` step.  Both mapping functions grow without bound as
        ``el -> 0``, and RadioSim refuses rather than writing an unbounded delay
        into a visibility.
        """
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

    def mapping_factors(
        self,
        alt_rad: Any,
        *,
        antenna_idx: int,
        time_mjd: float,
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Return ``(m_h, m_w)`` for one antenna over a set of elevations.

        Public because the two factors are what the invariant tests compare
        against the published Niell values and the ``1/sin(el)`` limit.
        """
        row = self._require_row(antenna_idx)
        if self._mapping_function == "simple":
            simple = simple_mapping_function(alt_rad)
            return simple, simple
        day_of_year = day_of_year_from_mjd(time_mjd)
        hydrostatic = niell_mapping_function(
            alt_rad,
            component="hydrostatic",
            latitude_deg=self._latitude_deg,
            height_m=float(self._heights_m[row]),
            day_of_year=day_of_year,
        )
        wet = niell_mapping_function(
            alt_rad,
            component="wet",
            latitude_deg=self._latitude_deg,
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
        delay = self._delay_seconds(row, directions.alt_rad, time_mjd)
        _refuse_overflow(
            "TroposphereJones.delay_s",
            directions.alt_rad,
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
        mapping_name = f"{self._mapping_function}_mapping_function"
        sine_elevation = _sine_above_horizon(mapping_name, alt_rad)
        hydrostatic_m = float(self._zenith_hydrostatic_delay_m[row])
        wet_m = float(self._zenith_wet_delay_m[row])
        height_km = float(self._heights_m[row]) / 1000.0
        day_of_year = NIELL_PHASE_DAY_OF_YEAR
        if self._mapping_function == "simple":
            simple = _flat_mapping(sine_elevation)
            hydrostatic = wet = simple
        else:
            day_of_year = day_of_year_from_mjd(time_mjd)
            hydrostatic = _niell_from_sine(
                sine_elevation,
                component="hydrostatic",
                latitude_deg=self._latitude_deg,
                height_m=float(self._heights_m[row]),
                day_of_year=day_of_year,
            )
            wet = _niell_from_sine(
                sine_elevation,
                component="wet",
                latitude_deg=self._latitude_deg,
                day_of_year=day_of_year,
            )
        with np.errstate(over="ignore", invalid="ignore"):
            excess_path_m = hydrostatic_m * hydrostatic + wet_m * wet
            delay = excess_path_m / SPEED_OF_LIGHT_M_PER_S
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
                    latitude_deg=self._latitude_deg,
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
                finite_part / SPEED_OF_LIGHT_M_PER_S
                + (inverse_sine_m / SPEED_OF_LIGHT_M_PER_S) / sine_elevation
            )
            return np.where(overflowed, near_horizon, delay)

    def opacity_attenuation(
        self,
        directions: DirectionBatch,
    ) -> npt.NDArray[np.float64]:
        """Return the **voltage** attenuation ``exp(-tau_0 / (2 sin el))``.

        One factor of two, stated once: ``tau_0`` is a power opacity and this is
        a voltage Jones matrix, so a baseline of two identical antennas is scaled
        by ``exp(-tau_0 / sin el)`` in visibility amplitude.

        Just above the horizon the airmass ``1 / sin el`` passes the largest
        ``float64``; the exponent is then evaluated as ``(tau_0 / 2) / sin el``,
        and the factor is the exact limit ``0`` unless ``tau_0`` is small enough
        for that quotient to stay finite.

        Raises
        ------
        ValueError
            A direction at or below the horizon, or a ``nan`` elevation, whether
            or not an opacity is set.  Below the horizon ``sin el`` is negative
            and the factor would be a gain (152 at -0.57 degrees for
            ``tau_0 = 0.1``).
        """
        sine_elevation = _sine_above_horizon(
            "TroposphereJones.opacity_attenuation", directions.alt_rad
        )
        if not self._has_opacity:
            return np.ones(directions.n_dir, dtype=np.float64)
        assert self._zenith_opacity is not None
        airmass = _flat_mapping(sine_elevation)
        with np.errstate(over="ignore", invalid="ignore"):
            exponent = -0.5 * self._zenith_opacity * airmass
            overflowed = ~np.isfinite(airmass)
            if bool(overflowed.any()):
                exponent = np.where(
                    overflowed, -(0.5 * self._zenith_opacity) / sine_elevation, exponent
                )
        return np.exp(exponent)

    def _require_row(self, antenna_idx: int) -> int:
        row = int(antenna_idx)
        if row < 0 or row >= self._zenith_hydrostatic_delay_m.size:
            raise IndexError(
                f"TroposphereJones has {self._zenith_hydrostatic_delay_m.size} "
                f"antenna rows; row {row} is out of range."
            )
        return row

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
        self.reject_low_elevation(directions)
        row = self._require_row(antenna_idx)
        attenuation = self.opacity_attenuation(directions)
        delay = self._delay_seconds(row, directions.alt_rad, time_mjd)
        with np.errstate(over="ignore", invalid="ignore"):
            argument = -2j * np.pi * frequency * delay
        unrepresentable = ~np.isfinite(argument)
        if bool(unrepresentable.any()):
            opaque = attenuation == 0.0
            _refuse_overflow(
                "TroposphereJones.compute_jones_batch",
                directions.alt_rad,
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
        config["latitude_deg"] = self._latitude_deg
        config["zenith_opacity"] = self._zenith_opacity
        config["minimum_elevation_deg"] = self._minimum_elevation_deg
        return config
