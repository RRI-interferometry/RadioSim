"""The ionospheric term (Z).

``Z_p(s, nu, t)`` carries both ionospheric effects in one factor: the
dispersive phase from the total electron content along the line of sight, and
the ionospheric Faraday rotation of the same column::

    Z_p(s, nu) = exp( i phi_TEC ) * F( psi_F )

    phi_TEC = +2 pi k_TEC * sTEC(s) / nu,   k_TEC = K 1e16 / c Hz TECU^-1
    psi_F   = RM_ion * lambda^2

    F(a) = [[ cos a, -sin a ],
            [ sin a,  cos a ]]

The dispersive half is a **scalar** phase -- it multiplies the identity, so it
commutes and does not touch polarization -- and it scales exactly as
``1 / nu``.  The Faraday half is a real rotation and scales exactly as
``1 / nu^2`` through ``lambda^2``.  Both are direction-dependent, the first
through the slant mapping and the second only when it is derived from the column
(see below).

The sign of the dispersive phase
--------------------------------
A cold, magnetized plasma has phase refractive index
``n = 1 - K N_e / nu^2 < 1`` (SI, ``N_e`` in electrons m^-3) with
``K = e^2 / (8 pi^2 eps_0 m_e) = 40.308193``
(:mod:`radiosim.core.jones.plasma`), so the carrier's excess *phase* path through a column ``TEC`` is negative,
``L_phase = -K TEC / nu^2``, while the excess *group* path is
``+K TEC / nu^2``: the ionosphere advances the phase and delays the group
(Thompson, Moran & Swenson 2017, 3rd ed., Chapter 14).  RadioSim maps a delay ``tau``
to ``exp(-2 pi i nu tau)`` everywhere -- ``Kd``, ``T``, ``Rc`` and the
geometric ``K = exp(-2 pi i b.s / lambda)`` with ``b = x_q - x_p`` all do --
so the phase delay ``tau = L_phase / c`` becomes

    exp(-2 pi i nu L_phase / c) = exp(+2 pi i k_TEC sTEC / nu),

a **positive** phase for a positive column.  Its group delay
``-(1/2 pi) d(phi_TEC)/d nu = +k_TEC sTEC / nu^2`` is positive, as a group
delay through a plasma must be.

The observable consequence is the direction of refraction.  Under a column that
grows toward East, ``V_pq`` on a baseline with ``b`` pointing East acquires
``phi_p - phi_q = -2 pi k_TEC (sTEC_q - sTEC_p) / nu < 0``, which is exactly the
geometric phase of a source displaced East by
``K dTEC/dx / nu^2`` radians.  The wavefront is advanced where the column
is larger, so it tilts as if it came from that side: sources appear displaced
**toward higher TEC** (37 arcsec per 0.01 TECU km^-1 at 150 MHz).

The slant mapping
-----------------
``sTEC`` is the *slant* electron column toward the direction, obtained from the
configured vertical column by the standard thin-shell mapping at shell height
``h``::

    sTEC(s) = VTEC * 1 / cos( arcsin( R_E cos(el) / (R_E + h) ) )

with ``R_E = 6371 km``.  The factor is bounded -- about ``3.14`` at the horizon
for ``h = 350 km`` -- so ``Z`` does not diverge the way ``T``'s ``1/sin(el)``
does; what fails near the horizon is the thin-shell *approximation* itself,
which is why ``minimum_elevation_deg`` guards this term too (rejection R13,
adapted for the physics: see :meth:`IonosphereJones.reject_low_elevation`).

Two vertical-TEC models are offered.  ``constant`` is one number for the whole
array, which produces an antenna-common but direction-varying phase, so the
dispersive half alone changes no visibility at any field width.  ``gradient``
adds a linear gradient in topocentric East and North, which is the minimal
model that makes the phase differ between antennas.

Where the gradient is evaluated
-------------------------------
"``g`` TECU per kilometre" has three readings, and a document must name one
(``evaluated_at``):

``pierce_point_shell``
    ``VTEC = V_0 + g . x`` with ``x`` the arc on the shell, ``(R_E + h) gamma``,
    from the array reference's vertical to the antenna's own pierce point.
``pierce_point_ground_projected``
    The same point, with the arc projected to the ground, ``R_E gamma``: the
    same number is a column gradient ``(R_E + h) / R_E`` times weaker.
``antenna``
    ``VTEC = V_0 + g . b`` with ``b`` the antenna's own East and North offset:
    the column over each antenna, the same for every direction before the slant
    factor (the isoplanatic reading).

The pierce points of two antennas looking the same way are *not* a baseline
apart.  Parallel rays a distance ``b`` apart cross the shell ``b`` apart at
zenith but ``b cos(z) / cos(z')`` apart along the azimuth at zenith angle ``z``,
so :func:`pierce_point_offset_m` intersects each antenna's own ray with the
shell in three dimensions.  For ``h = 350 km``, a gradient of (0.05, 0.03)
TECU/km and an eastward 100 m baseline observed due East, the ``antenna``
reading's differential column exceeds the shell reading's by 0.67 % at 70
degrees elevation, 5 % at 45 and 33 % at 20, and the ground-projected one is
5.2 % below the shell one at every elevation.

Whose slant factor
------------------
The pierce points are each antenna's own under every configuration.  The slant
*factor* follows ``jones.Z.antenna_geometry``.  ``per_antenna`` takes it at the
angle between the direction and the shell's normal at the antenna's own pierce
point (:func:`antenna_slant_factor`); ``array_reference`` uses the formula above
at the reference elevation for every antenna, and is refused for directions at
which that can move an antenna's slant column by more than
``jones.Z.array_reference_tolerance.slant_tec_tecu``
(:meth:`IonosphereJones.shared_slant_error_bound_tecu`).

An antenna on or above the shell
--------------------------------
An antenna's offset ``(E, N, U)`` puts it at the distance
``sqrt(E^2 + N^2 + (R_E + U)^2)`` from the Earth's centre, the frame of
:func:`pierce_point_offset_m`; its height above the sphere the shell is on is
that distance less ``R_E`` (:func:`antenna_sphere_height_m`).  An East offset of
1300 km with ``U = 0`` is 131 km above that sphere; an antenna on the ground
there has ``U`` of about -134 km.  ``per_antenna`` refuses an antenna whose
height is at or above the shell's: its rays to the sky leave the shell's sphere
without crossing it.  ``array_reference`` keeps its bound for such an antenna
wherever the line along the ray from that antenna meets the sphere (behind it),
the crossing :func:`antenna_slant_factor` would read, and has no bound for the
directions where it can miss.

The two readings of ``RM_ion``
------------------------------
``faraday``
    ``RM_ion`` is given directly in rad m^-2, per array or per antenna, and is
    used as written: it is *the* line-of-sight rotation measure, one number for
    every direction and time, not a vertical one waiting to be mapped.  This is
    where a value computed elsewhere goes, with ``RMextract`` (Mevius 2018) for
    example.
``faraday_from_tec``
    ``RM_ion(s, t) = K_F sTEC(s, t) B_par(s, t)`` per antenna and direction, with
    ``sTEC`` this term's own slant column, whatever model it comes from, and
    ``B_par`` the IGRF-14 field at the pierce point along the line of sight,
    positive toward the observer (:mod:`radiosim.core.jones.geomagnetic`).

A block carries one or the other, never both.

Why ``F`` is the transpose of the receptor rotation ``R``
---------------------------------------------------------
``R(a) = [[cos a, sin a], [-sin a, cos a]]`` -- the rotation ``C``, ``P`` and
the receptor mathematics use -- rotates the *frame*, so it *decreases* the
observed polarization angle by ``a``.  Faraday rotation rotates the *field*, so
it *increases* the observed angle by ``psi_F``, and the matrix that does that is
``R(a)^T = F(a)``.  The sign is not free: the sky model already rotates a
source's own ``(Q, U)`` by ``+RM_src (lambda^2 - lambda_ref^2)``
(``core/sky/containers/spectral.py``), and the two
rotations to *add* rather than to fight, which fixes ``F`` and not ``R`` here.

``Z`` owns *ionospheric* Faraday rotation only.  A source's intrinsic rotation
measure belongs to the sky model and is applied there, inside the solver's
frequency loop; the two live in different objects and different frames, they
compose, and they cannot be configured twice by accident.

Turbulent screens, frozen flow and IONEX maps
---------------------------------------------
Two further vertical-TEC models make the column a function of time and of a
random realisation.  ``turbulent`` adds a seeded von Karman or Kolmogorov
fluctuation, evaluated exactly at each pierce point, and may drift with
frozen flow from an absolute UTC epoch
(:mod:`radiosim.core.jones.ionosphere_screens`).  ``ionex`` reads the vertical
column from IONEX 1.x global maps, with the file's own shell
(:mod:`radiosim.core.jones.ionex`).  Both read ``time_mjd``; the ``constant``
and ``gradient`` models do not, unless the gradient drifts.  Translating a linear
gradient adds a uniform column, which cancels in every correlation through the
dispersive phase but rotates the polarization of every antenna alike when the
rotation measure is derived from the column; so a gradient takes a ``drift``
exactly with ``faraday_from_tec``.

References
----------
Thompson, Moran & Swenson (2017), *Interferometry and Synthesis in Radio
Astronomy*, 3rd ed., Section 13.3 and eq. 13.128 -- the dispersive phase and the
``40.308 TEC / nu^2`` excess path.
Intema et al. (2009), A&A 501, 1185 -- the thin-shell pierce-point model.
Mevius et al. (2016), Radio Sci. 51, 927 -- LOFAR ionospheric rotation measures.
Sotomayor-Beltran et al. (2013), A&A 552, A58 -- ``RMextract`` conventions.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, Literal, TypeAlias, cast

import numpy as np
import numpy.typing as npt

from radiosim.core.jones.base import JonesTerm
from radiosim.core.jones.geomagnetic import (
    ResolvedGeomagneticFaraday,
    rotation_measure_rad_m2,
)
from radiosim.core.jones.ionex import ResolvedIonexTecModel
from radiosim.core.jones.ionosphere_screens import (
    ResolvedFrozenFlow,
    ResolvedTurbulentTecModel,
)
from radiosim.core.jones.plasma import (
    SPEED_OF_LIGHT_M_PER_S,
    TEC_PHASE_CONSTANT_HZ_PER_TECU,
)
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
    "EARTH_RADIUS_M",
    "GradientPoint",
    "SPEED_OF_LIGHT_M_PER_S",
    "TEC_PHASE_CONSTANT_HZ_PER_TECU",
    "IonosphereJones",
    "ResolvedTecModel",
    "antenna_slant_factor",
    "antenna_sphere_height_m",
    "faraday_angle_rad",
    "pierce_point_offset_m",
    "slant_factor",
]

#: The mean Earth radius the thin-shell mapping is built on, in metres
EARTH_RADIUS_M: Final[float] = 6_371_000.0


def antenna_sphere_height_m(antenna_positions_enu_m: Any) -> npt.NDArray[np.float64]:
    """Return each antenna's height above the sphere the thin shell is on, metres.

    ``sqrt(E^2 + N^2 + (R_E + U)^2) - R_E`` for topocentric offsets ``(E, N, U)``
    from the array reference: the frame of :func:`pierce_point_offset_m`, whose
    third axis is the reference vertical, so a horizontal offset raises an antenna
    above the sphere unless its ``U`` is negative enough to follow the curvature.
    An antenna at or above the shell height has no ray that crosses the shell.
    """
    positions = np.asarray(antenna_positions_enu_m, dtype=np.float64).reshape(-1, 3)
    radius = np.sqrt(
        positions[:, 0] ** 2
        + positions[:, 1] ** 2
        + (EARTH_RADIUS_M + positions[:, 2]) ** 2
    )
    return np.asarray(radius - EARTH_RADIUS_M, dtype=np.float64)


#: The readings of a TEC gradient per kilometre; see the module docstring.
GradientPoint: TypeAlias = Literal[
    "antenna", "pierce_point_ground_projected", "pierce_point_shell"
]


def slant_factor(alt_rad: Any, *, shell_height_m: float) -> npt.NDArray[np.float64]:
    """Return the thin-shell slant factor for each direction.

    ``1 / cos(arcsin(R_E cos(el) / (R_E + h)))``, evaluated as
    ``1 / sqrt(1 - x^2)`` because ``cos(arcsin x) = sqrt(1 - x^2)`` exactly and
    the round trip through two transcendental functions is both slower and less
    accurate.

    Parameters
    ----------
    alt_rad : array_like
        Direction altitudes in radians.  Only ``|el| <= pi/2`` is meaningful; the
        factor is symmetric in the sign of the altitude.
    shell_height_m : float
        The thin shell's height above the surface, in metres.

    Returns
    -------
    ndarray
        ``float64`` factors, ``1`` at zenith and about ``3.14`` at the horizon
        for the default 350 km shell.  Always finite: the shell is above the
        surface, so the argument of the square root is bounded away from zero.
    """
    altitude = np.asarray(alt_rad, dtype=np.float64)
    ratio = EARTH_RADIUS_M / (EARTH_RADIUS_M + float(shell_height_m))
    sine_shell_zenith = ratio * np.cos(altitude)
    return 1.0 / np.sqrt(1.0 - sine_shell_zenith**2)


def antenna_slant_factor(
    alt_rad: Any,
    az_rad: Any,
    *,
    shell_height_m: float,
    antenna_position_enu_m: Any,
) -> npt.NDArray[np.float64]:
    """Return the thin-shell slant factor along one antenna's own ray.

    The antenna stands at ``o = (E, N, R_E + U)`` and its ray runs along the
    direction's unit vector ``s``, the frame and the ray of
    :func:`pierce_point_offset_m`.  The ray meets the sphere of radius
    ``R_E + h`` at the zenith angle ``z'`` with ``sin z' = |o x s| / (R_E + h)``,
    and the factor is ``1 / cos z'``.  At the reference position this is
    :func:`slant_factor`.

    Parameters
    ----------
    alt_rad, az_rad : array_like
        Direction altitude and azimuth at the array reference position, radians.
    shell_height_m : float
        The thin shell's height above the surface, in metres.
    antenna_position_enu_m : array_like
        The antenna's topocentric East, North and Up, in metres.
    """
    altitude = np.asarray(alt_rad, dtype=np.float64)
    azimuth = np.asarray(az_rad, dtype=np.float64)
    cosine = np.cos(altitude)
    ray_east = cosine * np.sin(azimuth)
    ray_north = cosine * np.cos(azimuth)
    ray_up = np.sin(altitude)
    east0, north0, up0 = (float(value) for value in antenna_position_enu_m)
    radius0 = EARTH_RADIUS_M + up0
    moment = np.sqrt(
        (north0 * ray_up - radius0 * ray_north) ** 2
        + (radius0 * ray_east - east0 * ray_up) ** 2
        + (east0 * ray_north - north0 * ray_east) ** 2
    )
    sine_shell_zenith = moment / (EARTH_RADIUS_M + float(shell_height_m))
    return 1.0 / np.sqrt(1.0 - sine_shell_zenith**2)


def _slant_factor_range(
    zenith_rad: npt.NDArray[np.float64],
    tilt_rad: float,
    *,
    radius_ratio: float,
    alpha: float,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return the extreme slant factors within ``tilt_rad`` of a zenith distance.

    The factor is ``1 / sqrt(1 - (radius_ratio sin(alpha z))^2)``, which rises to
    ``z = pi / (2 alpha)`` and falls beyond it.
    """

    def factor(zenith: Any) -> npt.NDArray[np.float64]:
        return 1.0 / np.sqrt(1.0 - (radius_ratio * np.sin(alpha * zenith)) ** 2)

    low = np.maximum(zenith_rad - tilt_rad, 0.0)
    high = zenith_rad + tilt_rad
    peak = 0.5 * math.pi / alpha
    return (
        np.minimum(factor(low), factor(high)),
        factor(np.clip(peak, low, high)),
    )


#: The outward rounding of a slant factor, per ``1 + F^2``, in units of the
#: ``float64`` epsilon.  ``1 / sqrt(1 - x^2)`` has the condition number ``F^2 - 1``
#: in ``x``, so near a ray tangent to the shell a computed factor can be short of
#: the exact one by a few ``eps F^2``: at most 0.45 ``eps F^2`` in the
#: 60-digit comparison of the work note for row A8 (factors up to 22 500).
_FACTOR_ROUNDING: Final[float] = 4.0 * float(np.finfo(np.float64).eps)


def _rounded(
    factor: npt.NDArray[np.float64], direction: float
) -> npt.NDArray[np.float64]:
    """Return a slant factor moved up (``+1``) or down (``-1``) by its rounding."""
    return factor * (1.0 + direction * _FACTOR_ROUNDING * (1.0 + factor * factor))


def _misses_shell(
    zenith_rad: npt.NDArray[np.float64],
    tilt_rad: float,
    *,
    radius_ratio: float,
    alpha: float,
) -> npt.NDArray[np.bool_]:
    """Return where a zenith distance within ``tilt_rad`` can miss the shell.

    The ray misses where ``radius_ratio sin(alpha z) >= 1``, which a ratio below
    one never reaches.  ``sin(alpha z)`` is largest over the interval at the
    point nearest ``z = pi / (2 alpha)``, the point :func:`_slant_factor_range`
    takes the largest factor at.
    """
    low = np.maximum(zenith_rad - tilt_rad, 0.0)
    high = zenith_rad + tilt_rad
    nearest = np.clip(0.5 * math.pi / alpha, low, high)
    return np.asarray(radius_ratio * np.sin(alpha * nearest) >= 1.0)


def pierce_point_offset_m(
    alt_rad: Any,
    az_rad: Any,
    *,
    shell_height_m: float,
    antenna_position_enu_m: Any = (0.0, 0.0, 0.0),
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return the ground-projected ``(east, north)`` arc to a pierce point.

    The antenna stands at ``(E, N, R_E + U)`` in the frame centred on the
    Earth with its third axis through the array reference position, and its ray
    runs along the direction's own unit vector -- the same vector for every
    antenna, because the source is at infinity.  The ray meets the sphere of
    radius ``R_E + h`` at an Earth-centred angle ``gamma`` from the reference
    vertical; the return is ``R_E gamma`` split into its East and North parts.
    Multiply by ``(R_E + h) / R_E`` for the arc on the shell.

    At the reference position this is the textbook ``gamma = z - z'`` with
    ``sin z' = R_E sin(z) / (R_E + h)``.  Azimuth is measured North through
    East.

    Parameters
    ----------
    alt_rad, az_rad : array_like
        Direction altitude and azimuth at the array reference position, radians.
    shell_height_m : float
        The thin shell's height above the surface, in metres.
    antenna_position_enu_m : array_like
        The antenna's topocentric East, North and Up, in metres; the array
        reference position by default.
    """
    altitude = np.asarray(alt_rad, dtype=np.float64)
    azimuth = np.asarray(az_rad, dtype=np.float64)
    cosine = np.cos(altitude)
    ray_east = cosine * np.sin(azimuth)
    ray_north = cosine * np.cos(azimuth)
    ray_up = np.sin(altitude)
    east0, north0, up0 = (float(value) for value in antenna_position_enu_m)
    radius0 = EARTH_RADIUS_M + up0
    height = float(shell_height_m)
    shell_radius = EARTH_RADIUS_M + height
    along = east0 * ray_east + north0 * ray_north + radius0 * ray_up
    # |origin|^2 - shell_radius^2, with the difference of squares factored.
    below = (up0 - height) * (radius0 + shell_radius) + east0**2 + north0**2
    distance = -along + np.sqrt(along * along - below)
    east = east0 + distance * ray_east
    north = north0 + distance * ray_north
    up = radius0 + distance * ray_up
    horizontal = np.hypot(east, north)
    # gamma / sin(gamma) -> 1 overhead, where the bearing is undefined.
    overhead = horizontal == 0.0
    arc_per_metre = np.where(
        overhead,
        1.0 / shell_radius,
        np.arctan2(horizontal, up) / np.where(overhead, 1.0, horizontal),
    )
    return (
        EARTH_RADIUS_M * arc_per_metre * east,
        EARTH_RADIUS_M * arc_per_metre * north,
    )


def faraday_angle_rad(rotation_measure_rad_m2: float, frequency_hz: float) -> float:
    """Return ``RM lambda^2`` in radians, the ionospheric rotation angle.

    Public because it is the closed form the invariant tests compare against and
    because it is the quantity a reader of a resolved ``Z`` actually wants: the
    ``lambda^2`` law is the whole observational signature of Faraday rotation.
    """
    wavelength_m = SPEED_OF_LIGHT_M_PER_S / float(frequency_hz)
    return float(rotation_measure_rad_m2) * wavelength_m * wavelength_m


@dataclass(frozen=True, slots=True)
class ResolvedTecModel:
    """The resolved vertical-TEC model of one ``jones.Z`` block.

    Parameters
    ----------
    vertical_tec_tecu
        The vertical column at the array reference position, in TECU.
        Non-negative: a negative electron column is rejected at resolution (R9).
    gradient_east_tecu_per_km, gradient_north_tecu_per_km
        The linear gradient of the vertical column with topocentric East and
        North offset, in TECU per kilometre.  Both zero is the ``constant``
        model.
    evaluated_at
        The offset the gradient multiplies (:data:`GradientPoint`); required with
        a gradient, and ``None`` without one.
    drift
        Optional frozen-flow drift of a gradient, in the plane its offsets are
        measured in.

    Notes
    -----
    The gradient is a *local linear expansion*, and RadioSim does not clamp it:
    far enough from the reference position a steep gradient extrapolates the
    vertical column through zero, which is a column no ionosphere has.  The
    honest reading of such a configuration is that the model has been used
    outside its validity, and :meth:`vertical_tec_tecu` reports what was
    configured rather than silently flooring it -- a floor would make one
    document mean different things at different field widths.
    """

    vertical_tec_tecu: float
    gradient_east_tecu_per_km: float = 0.0
    gradient_north_tecu_per_km: float = 0.0
    evaluated_at: GradientPoint | None = None
    drift: ResolvedFrozenFlow | None = None

    def __post_init__(self) -> None:
        for name in (
            "vertical_tec_tecu",
            "gradient_east_tecu_per_km",
            "gradient_north_tecu_per_km",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value):
                raise ValueError(f"ResolvedTecModel {name} must be finite")
            object.__setattr__(self, name, value)
        if self.is_uniform:
            if self.evaluated_at is not None:
                raise ValueError("ResolvedTecModel evaluated_at needs a gradient")
            if self.drift is not None:
                raise ValueError("ResolvedTecModel drift needs a gradient")
        elif self.evaluated_at not in (
            "antenna",
            "pierce_point_ground_projected",
            "pierce_point_shell",
        ):
            raise ValueError(
                "ResolvedTecModel evaluated_at must be 'antenna', "
                "'pierce_point_ground_projected' or 'pierce_point_shell' with a "
                f"gradient, not {self.evaluated_at!r}"
            )

    @property
    def is_uniform(self) -> bool:
        """``True`` when no gradient is configured: one column for the array."""
        return (
            self.gradient_east_tecu_per_km == 0.0
            and self.gradient_north_tecu_per_km == 0.0
        )

    @property
    def is_zero(self) -> bool:
        """``True`` when the model is identically zero everywhere."""
        return self.vertical_tec_tecu == 0.0 and self.is_uniform

    def vertical_tec_tecu_at(
        self,
        east_m: Any,
        north_m: Any,
        *,
        time_mjd: float | None = None,
    ) -> npt.NDArray[np.float64]:
        """Return the vertical column at topocentric offsets, in TECU.

        The offsets are those :attr:`evaluated_at` names; the caller forms them.
        ``time_mjd`` is required with a drift.
        """
        east = np.asarray(east_m, dtype=np.float64)
        north = np.asarray(north_m, dtype=np.float64)
        if self.drift is not None:
            if time_mjd is None:
                raise ValueError("a drifting gradient needs time_mjd")
            shift_east, shift_north = self.drift.displacement_m(float(time_mjd))
            east, north = east - shift_east, north - shift_north
        east_km = east / 1000.0
        north_km = north / 1000.0
        return (
            self.vertical_tec_tecu
            + self.gradient_east_tecu_per_km * east_km
            + self.gradient_north_tecu_per_km * north_km
        )


class IonosphereJones(JonesTerm):
    """Ionospheric dispersive phase and Faraday rotation ``Z``.

    Constructed only by
    :func:`~radiosim.core.jones_terms.resolve_jones_terms`, from a validated
    ``jones.Z`` block plus the resolved instrument's antenna positions.

    Parameters
    ----------
    tec_model : ResolvedTecModel, ResolvedTurbulentTecModel or ResolvedIonexTecModel
        The vertical-TEC model, already resolved and range-checked.  An IONEX
        model brings its own shell (the file's base radius and height), and
        ``shell_height_m`` must equal the file's height.
    antenna_positions_enu_m : ndarray
        ``(n_antenna_rows, 3)`` topocentric East, North, Up positions in metres,
        in solver antenna-row order.  Used by every screen whose column differs
        between antennas -- but required either way, because a term that
        accepted the positions only sometimes would have two shapes.
    shell_height_m : float
        The thin shell's height above the surface, in metres.  Positive.
    rotation_measures_rad_m2 : ndarray
        ``(n_antenna_rows,)`` ionospheric rotation measure per antenna, in
        rad m^-2.  All zero disables the configured Faraday rotation.
    minimum_elevation_deg : float
        The elevation below which this run declines to trust the thin-shell
        mapping (R13).  ``0`` accepts every direction the horizon mask passes.
    geomagnetic_faraday : ResolvedGeomagneticFaraday, optional
        Derives the rotation measure from the slant column and a field model
        instead.  Exclusive with nonzero ``rotation_measures_rad_m2``.
    local_frames : AntennaLocalFrames, optional
        Each antenna row's own horizon frame (``per_antenna`` geometry), read for
        the elevation floor; the slant factor is then the antenna's own.
        ``None`` uses the array reference's elevation for both
        (``array_reference``).
    shared_geometry : SharedArrayGeometry, optional
        The error an ``array_reference`` document accepts; excludes
        ``local_frames``.  ``None`` with no ``local_frames`` checks nothing.

    Raises
    ------
    ValueError
        A shape mismatch, a non-positive shell height, a non-finite value, or a
        minimum elevation outside ``[0, 90)``.
    """

    def __init__(
        self,
        *,
        tec_model: ResolvedTecModel | ResolvedTurbulentTecModel | ResolvedIonexTecModel,
        antenna_positions_enu_m: npt.NDArray[np.float64],
        shell_height_m: float,
        rotation_measures_rad_m2: npt.NDArray[np.float64],
        minimum_elevation_deg: float,
        geomagnetic_faraday: ResolvedGeomagneticFaraday | None = None,
        local_frames: AntennaLocalFrames | None = None,
        shared_geometry: SharedArrayGeometry | None = None,
    ) -> None:
        if type(tec_model) not in (
            ResolvedTecModel,
            ResolvedTurbulentTecModel,
            ResolvedIonexTecModel,
        ):
            raise TypeError(
                "IonosphereJones tec_model must be a ResolvedTecModel, a "
                "ResolvedTurbulentTecModel or a ResolvedIonexTecModel"
            )
        positions = np.array(
            antenna_positions_enu_m, dtype=np.float64, copy=True, order="C"
        )
        if positions.ndim != 2 or positions.shape[1] != 3 or positions.shape[0] < 1:
            raise ValueError(
                "IonosphereJones antenna_positions_enu_m must have shape "
                f"(n_antenna_rows, 3), got {positions.shape}"
            )
        if not bool(np.isfinite(positions).all()):
            raise ValueError("IonosphereJones antenna_positions_enu_m must be finite")
        rotation_measures = np.array(
            rotation_measures_rad_m2, dtype=np.float64, copy=True, order="C"
        )
        if rotation_measures.shape != (positions.shape[0],):
            raise ValueError(
                "IonosphereJones rotation_measures_rad_m2 must have one entry per "
                f"antenna row, got {rotation_measures.shape} for "
                f"{positions.shape[0]} rows"
            )
        if not bool(np.isfinite(rotation_measures).all()):
            raise ValueError("IonosphereJones rotation_measures_rad_m2 must be finite")
        height = float(shell_height_m)
        if not math.isfinite(height) or height <= 0.0:
            raise ValueError("IonosphereJones shell_height_m must be positive")
        if type(tec_model) is ResolvedIonexTecModel:
            if tec_model.antenna_latitudes_rad.shape != (positions.shape[0],):
                raise ValueError(
                    "IonosphereJones IONEX model must have one antenna row per "
                    "position row"
                )
            if height != tec_model.shell_height_m:
                raise ValueError(
                    "IonosphereJones shell_height_m must be the IONEX file's height"
                )
        elif local_frames is not None:
            above = np.flatnonzero(antenna_sphere_height_m(positions) >= height)
            if above.size:
                raise ValueError(
                    "IonosphereJones per_antenna geometry has no ray through the "
                    f"shell from antenna rows {above.tolist()}, which stand on or "
                    "above it"
                )
        minimum_elevation = float(minimum_elevation_deg)
        if not math.isfinite(minimum_elevation) or not 0.0 <= minimum_elevation < 90.0:
            raise ValueError("IonosphereJones minimum_elevation_deg must be in [0, 90)")
        if geomagnetic_faraday is not None:
            if bool(np.any(rotation_measures != 0.0)):
                raise ValueError(
                    "IonosphereJones takes configured rotation measures or a "
                    "geomagnetic field model, not both"
                )
            if geomagnetic_faraday.n_antenna_rows != positions.shape[0]:
                raise ValueError(
                    "IonosphereJones geomagnetic_faraday must have one antenna row "
                    "per position row"
                )
        if (
            local_frames is not None
            and local_frames.n_antenna_rows != positions.shape[0]
        ):
            raise ValueError(
                "IonosphereJones local_frames must have one antenna row per position row"
            )
        if shared_geometry is not None and (
            local_frames is not None
            or shared_geometry.frames.n_antenna_rows != positions.shape[0]
        ):
            raise ValueError(
                "IonosphereJones shared_geometry needs one row per position row and "
                "no local_frames"
            )
        positions.setflags(write=False)
        rotation_measures.setflags(write=False)
        self._local_frames = local_frames
        self._shared_geometry = shared_geometry
        self._tec_model = tec_model
        self._positions_enu_m = positions
        self._shell_height_m = height
        self._rotation_measures_rad_m2 = rotation_measures
        self._minimum_elevation_deg = minimum_elevation
        self._geomagnetic_faraday = geomagnetic_faraday
        # One cached slant column per antenna row and solver thread, keyed by
        # the direction batch object itself (held, so its identity cannot be
        # reused) and the time: the solver builds one batch per time step and
        # evaluates every channel against it, and a screen's column does not
        # depend on frequency.  Thread-local because solver workers are
        # threads sharing this term.
        self._slant_cache = threading.local()

    # ------------------------------------------------------------------ shape

    @property
    def name(self) -> str:
        return "Z"

    @property
    def term_status(self) -> str:
        """``"implemented"``: ``Z`` carries the exact mathematics."""
        return "implemented"

    @property
    def tec_model(
        self,
    ) -> ResolvedTecModel | ResolvedTurbulentTecModel | ResolvedIonexTecModel:
        """The resolved vertical-TEC model."""
        return self._tec_model

    @property
    def antenna_geometry(self) -> str:
        """``per_antenna`` or ``array_reference``."""
        return "array_reference" if self._local_frames is None else "per_antenna"

    @property
    def shared_geometry(self) -> SharedArrayGeometry | None:
        """The error an ``array_reference`` document accepts, or ``None``."""
        return self._shared_geometry

    @property
    def shell_height_m(self) -> float:
        """The thin shell's height above the surface, in metres."""
        return self._shell_height_m

    @property
    def antennas_on_or_above_shell(self) -> tuple[int, ...]:
        """The antenna rows at or above the shell (:func:`antenna_sphere_height_m`).

        Always empty for an IONEX map, which puts every antenna on the file's
        sphere, and for ``per_antenna``, which refuses such a row.
        """
        if isinstance(self._tec_model, ResolvedIonexTecModel):
            return ()
        heights = antenna_sphere_height_m(self._positions_enu_m)
        return tuple(
            int(row) for row in np.flatnonzero(heights >= self._shell_height_m)
        )

    @property
    def rotation_measures_rad_m2(self) -> npt.NDArray[np.float64]:
        """One ionospheric rotation measure per antenna row, read-only."""
        return self._rotation_measures_rad_m2

    @property
    def geomagnetic_faraday(self) -> ResolvedGeomagneticFaraday | None:
        """The field model the rotation measure is derived from, if any."""
        return self._geomagnetic_faraday

    @property
    def minimum_elevation_deg(self) -> float:
        """The elevation floor below which R13 refuses to evaluate."""
        return self._minimum_elevation_deg

    @property
    def is_direction_dependent(self) -> bool:
        """``True``: the slant column varies with elevation across the field."""
        return True

    @property
    def is_time_dependent(self) -> bool:
        """``True``: a direction's elevation, and so its column, changes with time."""
        return True

    @property
    def is_frequency_dependent(self) -> bool:
        """``True``: ``1/nu`` in the phase and ``1/nu^2`` in the rotation.

        Computed from the resolved numbers rather than hard-coded, so the claim
        is false exactly when the term carries neither effect -- which R7 makes
        unreachable from a document.
        """
        return not self._tec_model.is_zero or self._has_faraday

    @property
    def _has_faraday(self) -> bool:
        if self._geomagnetic_faraday is not None:
            return not self._tec_model.is_zero
        return bool(np.any(self._rotation_measures_rad_m2 != 0.0))

    def is_diagonal(self) -> bool:
        """``True`` only without Faraday rotation, where ``Z`` is a scalar phase.

        A real rotation is diagonal only at angle zero, and the angle is zero at
        every frequency exactly when every rotation measure is.
        """
        return not self._has_faraday

    def is_scalar(self) -> bool:
        """``True`` under the same condition: ``exp(i phi) I2`` is scalar."""
        return not self._has_faraday

    def is_unitary(self) -> bool:
        """``True`` always: a scalar phase times a real rotation is unitary.

        This is the flag that is a genuine constant for ``Z``.  The ionosphere
        delays and rotates the field; it does not absorb it, which is the
        physical difference from ``T``'s opacity.
        """
        return True

    def is_identity(self) -> bool:
        """``True`` when the column and every rotation measure are exactly zero.

        R7's condition verbatim: with no electrons there is no phase and no
        rotation at any frequency, direction or time, so the term cannot change
        the visibilities and configuring it is a mistake rather than a no-op.
        """
        return self._tec_model.is_zero and not self._has_faraday

    # --------------------------------------------------------------- physics

    def reject_low_elevation(
        self, directions: DirectionBatch, antenna_idx: int | None = None
    ) -> None:
        """Raise R13 when a direction below the configured floor reaches ``Z``.

        The rejection is raised **here**, at evaluation, and not at resolution:
        the condition R13 names -- "a direction survives the horizon mask below
        ``minimum_elevation_deg``" -- is a statement about directions, and no
        direction exists until the solver has resolved one for a
        ``(time, frequency)`` step.  Config validation can and does check
        every part of the configuration that is decidable without a sky; this
        part is not one of them.

        The message is R13's, with its final clause adapted to what is true of
        ``Z``: the thin-shell factor is bounded at the horizon, so it does not
        *diverge* the way ``T``'s ``1/sin(el)`` does -- what fails below a few
        degrees is the thin-shell approximation itself.  This is the same bounded,
        named adaptation already granted to R5 for a term without feeds,
        and not a licence to reword a rejection in general.

        With ``per_antenna`` geometry the elevation is the antenna's own.  With a
        floor of ``0`` a direction just below that antenna's horizon is still
        evaluated: the ray's crossing of the shell is defined there, and the
        horizon mask is the solver's, at the array reference position.
        """
        if self._minimum_elevation_deg <= 0.0 or directions.n_dir == 0:
            return
        if self._local_frames is not None and antenna_idx is not None:
            row = int(antenna_idx)
            altitude = self._local_frames.horizontal(row, directions)[0]
            lowest_deg = math.degrees(float(np.min(altitude)))
            if lowest_deg >= self._minimum_elevation_deg:
                return
            raise InvalidJonesConfigError(
                f"jones.Z.minimum_elevation_deg={self._minimum_elevation_deg} "
                f"excludes no direction, but one is at {lowest_deg:.6g} deg at "
                f"antenna row {row} (antenna_geometry 'per_antenna'), and the "
                "thin-shell mapping function is not trusted below the minimum; "
                "remove the sources that low from the sky or lower the minimum "
                "elevation."
            )
        lowest_deg = math.degrees(float(np.min(directions.alt_rad)))
        if lowest_deg >= self._minimum_elevation_deg:
            return
        raise InvalidJonesConfigError(
            f"jones.Z.minimum_elevation_deg={self._minimum_elevation_deg} excludes "
            f"no direction, but the thin-shell mapping function is not valid below "
            f"{self._minimum_elevation_deg} deg; raise the minimum elevation or the "
            "horizon mask."
        )

    def slant_tec_tecu(
        self,
        antenna_idx: int,
        directions: DirectionBatch,
        *,
        time_mjd: float | None = None,
    ) -> npt.NDArray[np.float64]:
        """Return this antenna's slant electron column per direction, in TECU.

        Public because it is the quantity the invariant tests compare against the
        transcribed closed form, and because a diagnostic of an ionospheric
        screen wants the column rather than the matrix.

        ``time_mjd`` (UTC Modified Julian Date) is required exactly when the
        screen varies with time; a static screen ignores it.
        """
        row = self._require_row(antenna_idx)
        model = self._tec_model
        time_key = None if time_mjd is None else float(time_mjd)
        if isinstance(model, ResolvedIonexTecModel):
            if time_key is None:
                raise ValueError(
                    "IonosphereJones.slant_tec_tecu needs time_mjd for IONEX maps"
                )
            return model.slant_tec_tecu(
                row,
                directions.alt_rad,
                directions.az_rad,
                time_key,
                own_elevation=self._local_frames is not None,
            )
        cache: dict[int, tuple[object, float | None, npt.NDArray[np.float64]]] | None
        cache = None
        if isinstance(model, ResolvedTurbulentTecModel):
            cache = cast(
                "dict[int, tuple[object, float | None, npt.NDArray[np.float64]]] | None",
                getattr(self._slant_cache, "rows", None),
            )
            if cache is None:
                cache = {}
                self._slant_cache.rows = cache
            cached = cache.get(row)
            if cached is not None and cached[0] is directions and cached[1] == time_key:
                return cached[2]
        altitude = np.asarray(directions.alt_rad, dtype=np.float64)
        vertical: npt.NDArray[np.float64]
        if model.is_uniform:
            vertical = np.full(
                altitude.shape, model.vertical_tec_tecu, dtype=np.float64
            )
        elif isinstance(model, ResolvedTecModel) and model.evaluated_at == "antenna":
            over_antenna = model.vertical_tec_tecu_at(
                self._positions_enu_m[row, 0],
                self._positions_enu_m[row, 1],
                time_mjd=time_key,
            )
            vertical = np.full(altitude.shape, float(over_antenna), dtype=np.float64)
        else:
            east, north = pierce_point_offset_m(
                altitude,
                directions.az_rad,
                shell_height_m=self._shell_height_m,
                antenna_position_enu_m=self._positions_enu_m[row],
            )
            shell_scale = (EARTH_RADIUS_M + self._shell_height_m) / EARTH_RADIUS_M
            if isinstance(model, ResolvedTurbulentTecModel):
                vertical = model.vertical_tec_tecu_at(
                    east, north, shell_scale=shell_scale, time_mjd=time_key
                )
            else:
                if model.evaluated_at == "pierce_point_shell":
                    east, north = shell_scale * east, shell_scale * north
                vertical = model.vertical_tec_tecu_at(east, north, time_mjd=time_key)
        factor = (
            slant_factor(altitude, shell_height_m=self._shell_height_m)
            if self._local_frames is None
            else antenna_slant_factor(
                altitude,
                directions.az_rad,
                shell_height_m=self._shell_height_m,
                antenna_position_enu_m=self._positions_enu_m[row],
            )
        )
        slant: npt.NDArray[np.float64] = vertical * factor
        if cache is not None:
            _ = slant.setflags(write=False)
            cache[row] = (directions, time_key, slant)
        return slant

    def dispersive_phase_rad(
        self,
        antenna_idx: int,
        directions: DirectionBatch,
        frequency_hz: float,
        *,
        time_mjd: float | None = None,
    ) -> npt.NDArray[np.float64]:
        """Return ``+2 pi k_TEC sTEC / nu`` per direction, in radians.

        Positive for a positive column.  Every RadioSim propagation term maps a
        delay ``tau`` to ``exp(-2 pi i nu tau)`` -- the geometric phase's own
        ``exp(-2 pi i b.s)`` sign -- and the plasma's excess *phase* path is
        negative (``n < 1``: a phase advance, with a positive group delay), so
        the phase it produces is positive.
        """
        return self._dispersive_phase_rad(
            self.slant_tec_tecu(antenna_idx, directions, time_mjd=time_mjd),
            frequency_hz,
        )

    @staticmethod
    def _dispersive_phase_rad(
        slant_tecu: npt.NDArray[np.float64], frequency_hz: float
    ) -> npt.NDArray[np.float64]:
        return (
            2.0
            * math.pi
            * TEC_PHASE_CONSTANT_HZ_PER_TECU
            * slant_tecu
            / float(frequency_hz)
        )

    def shared_slant_error_bound_tecu(
        self,
        antenna_idx: int,
        directions: DirectionBatch,
        *,
        time_mjd: float | None = None,
        slant_tecu: npt.NDArray[np.float64] | None = None,
    ) -> float:
        """Return the largest slant-column error ``array_reference`` can make, TECU.

        Over the batch, for one antenna, whatever the azimuths.  The pierce point,
        and so the vertical column, is the antenna's own under both choices; the
        slant factor alone differs.  It depends on the zenith distance at the
        antenna, which lies within the tilt ``theta`` of the reference one, and
        the bound takes its extremes over that interval, times each direction's
        own vertical column.  ``theta`` is the angle between the radii of the
        sphere the screen is on, not between the WGS84 normals.

        ``inf`` where the antenna's own zenith distance can reach a ray that
        misses the shell's sphere, which only an antenna on or above the shell
        can (:func:`antenna_sphere_height_m`); for such an antenna the other
        directions keep a finite bound, measured against the crossing behind it
        that :func:`antenna_slant_factor` reads.  ``nan`` where a direction or a
        column is.

        A rotation measure derived from the column with ``slant_tec: thin_shell``
        reads a second slant factor; the bound covers both.

        ``slant_tecu`` is this antenna's :meth:`slant_tec_tecu` when the caller has
        it already.
        """
        if self._shared_geometry is None:
            raise ValueError("only a term with shared_geometry has this bound")
        row = self._require_row(antenna_idx)
        if directions.n_dir == 0:
            return 0.0
        slant = (
            self.slant_tec_tecu(row, directions, time_mjd=time_mjd)
            if slant_tecu is None
            else slant_tecu
        )
        zenith = 0.5 * math.pi - np.asarray(directions.alt_rad, dtype=np.float64)
        model = self._tec_model
        # (reference ratio, own ratio, alpha) of each slant factor in use.
        factors: list[tuple[float, float, float]]
        if isinstance(model, ResolvedIonexTecModel):
            tilt = model.antenna_tilt_rad(row)
            base = model.ionex.base_radius_m
            thin = base / (base + self._shell_height_m)
            factors = [(thin, thin, 1.0)]
            if model.mslm_height_m is not None and model.mslm_alpha is not None:
                layer = base / (base + model.mslm_height_m)
                single = (layer, layer, model.mslm_alpha)
                geomagnetic = self._geomagnetic_faraday
                factors = (
                    [single, *factors]
                    if geomagnetic is not None and geomagnetic.slant_tec == "thin_shell"
                    else [single]
                )
        else:
            east, north, up = (float(value) for value in self._positions_enu_m[row])
            horizontal, radius = math.hypot(east, north), EARTH_RADIUS_M + up
            tilt = math.atan2(horizontal, radius)
            shell = EARTH_RADIUS_M + self._shell_height_m
            factors = [
                (EARTH_RADIUS_M / shell, math.hypot(horizontal, radius) / shell, 1.0)
            ]
        vertical: npt.NDArray[np.float64] | None = None
        errors: list[npt.NDArray[np.float64]] = []
        for reference_ratio, own_ratio, alpha in factors:
            reference, _ = _slant_factor_range(
                zenith, 0.0, radius_ratio=reference_ratio, alpha=alpha
            )
            if vertical is None:
                vertical = np.abs(slant) / reference
            if tilt == 0.0 and own_ratio == reference_ratio:
                # The reference position itself: one factor, so no error to round.
                errors.append(np.zeros_like(zenith))
                continue
            missed = _misses_shell(zenith, tilt, radius_ratio=own_ratio, alpha=alpha)
            # A ratio of one or more gives ``nan`` or ``inf`` factors exactly
            # where ``missed`` holds; those directions are replaced below.
            with np.errstate(invalid="ignore", divide="ignore"):
                low, high = _slant_factor_range(
                    zenith, tilt, radius_ratio=own_ratio, alpha=alpha
                )
                error = vertical * np.maximum(
                    _rounded(high, 1.0) - _rounded(reference, -1.0),
                    _rounded(reference, 1.0) - _rounded(low, -1.0),
                )
            # ``inf`` wins over a ``nan`` column there: the pierce point of a ray
            # that misses the shell is itself ``nan``.
            errors.append(np.where(missed, math.inf, error))
        # ``np.max`` keeps a ``nan``; Python's ``max`` can drop one.
        return float(np.max(errors))

    def reject_shared_geometry(
        self,
        antenna_idx: int,
        directions: DirectionBatch,
        *,
        time_mjd: float,
        time_idx: int,
        slant_tecu: npt.NDArray[np.float64],
    ) -> None:
        """Refuse directions the stated ``array_reference`` tolerance does not cover.

        Raised at evaluation, like :meth:`reject_low_elevation` and for the same
        reason: the bound belongs to directions.
        """
        shared = self._shared_geometry
        if shared is None:
            return
        asked = int(antenna_idx)
        above = set(self.antennas_on_or_above_shell)

        def remedy_of(row: int, bound: float) -> str | None:
            if row not in above:
                return None
            refuses = "'per_antenna' refuses an antenna on or above the shell"
            if math.isinf(bound):
                return (
                    f"{refuses}: correct that antenna's position, or raise the "
                    "shell above it."
                )
            return f"State a larger tolerance; {refuses}."

        reason = shared.violation(
            asked,
            lambda row: self.shared_slant_error_bound_tecu(
                row,
                directions,
                time_mjd=time_mjd,
                slant_tecu=slant_tecu if row == asked else None,
            ),
            tolerance="slant_tec_tecu",
            quantity="slant column",
            unit=" TECU",
            unbounded_where=(
                "that antenna stands on or above the ionosphere's shell "
                f"({self._shell_height_m / 1e3:.6g} km), and a ray from it to one "
                "of these directions can miss the shell"
            ),
            remedy_of=remedy_of,
            time_idx=time_idx,
        )
        if reason is not None:
            raise InvalidJonesConfigError(reason)

    def faraday_angle_rad(self, antenna_idx: int, frequency_hz: float) -> float:
        """Return this antenna's configured ``RM lambda^2`` angle, in radians.

        One number, so only for a configured rotation measure; a derived one
        differs by direction and time (:meth:`rotation_measure_rad_m2`).
        """
        row = self._require_row(antenna_idx)
        if self._geomagnetic_faraday is not None:
            raise ValueError(
                "this Z derives its rotation measure from the slant TEC; it has no "
                "single angle per antenna, use rotation_measure_rad_m2"
            )
        return faraday_angle_rad(
            float(self._rotation_measures_rad_m2[row]), frequency_hz
        )

    def rotation_measure_rad_m2(
        self,
        antenna_idx: int,
        directions: DirectionBatch,
        *,
        time_mjd: float | None = None,
    ) -> npt.NDArray[np.float64]:
        """Return this antenna's ionospheric rotation measure per direction.

        The configured number in every direction, or ``K_F sTEC B_par``.  The
        derived value needs ``time_mjd`` (UTC Modified Julian Date).
        """
        row = self._require_row(antenna_idx)
        geomagnetic = self._geomagnetic_faraday
        if geomagnetic is None:
            return np.full(
                np.shape(directions.alt_rad),
                float(self._rotation_measures_rad_m2[row]),
                dtype=np.float64,
            )
        if time_mjd is None:
            raise ValueError("a rotation measure derived from the TEC needs time_mjd")
        time_key = float(time_mjd)
        # Cached like the slant column, and for the same reason: the solver asks
        # once per channel for a value that does not depend on frequency.
        cache = cast(
            "dict[int, tuple[object, float, npt.NDArray[np.float64]]] | None",
            getattr(self._slant_cache, "rotation_measures", None),
        )
        if cache is None:
            cache = {}
            self._slant_cache.rotation_measures = cache
        cached = cache.get(row)
        if cached is not None and cached[0] is directions and cached[1] == time_key:
            return cached[2]
        model = self._tec_model
        if (
            isinstance(model, ResolvedIonexTecModel)
            and geomagnetic.slant_tec == "thin_shell"
        ):
            slant = model.slant_tec_tecu(
                row,
                directions.alt_rad,
                directions.az_rad,
                time_key,
                own_elevation=self._local_frames is not None,
                thin_shell_factor=True,
            )
        else:
            slant = self.slant_tec_tecu(row, directions, time_mjd=time_key)
        measure = rotation_measure_rad_m2(
            slant,
            geomagnetic.field_toward_observer_nt(
                row, directions.alt_rad, directions.az_rad, time_key
            ),
        )
        _ = measure.setflags(write=False)
        cache[row] = (directions, time_key, measure)
        return measure

    def _require_row(self, antenna_idx: int) -> int:
        row = int(antenna_idx)
        if row < 0 or row >= self._positions_enu_m.shape[0]:
            raise IndexError(
                f"IonosphereJones has {self._positions_enu_m.shape[0]} antenna rows; "
                f"row {row} is out of range."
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
        """Return this antenna's ``(n_dir, 2, 2)`` ionospheric matrices.

        Direction-dependent, so the return is one matrix per direction.
        The geometry's time dependence enters through the direction batch's own
        altitudes rather than through ``time_mjd``: the batch is what the solver
        resolved at this step, and re-deriving the geometry from the clock would
        be a second, silently divergent copy of it.  ``time_mjd`` is read only
        by a screen that itself changes with time (frozen-flow drift, IONEX maps)
        and by the geomagnetic field model, and only as an absolute UTC time.

        All trigonometry runs on the host over the batch's ``float64`` arrays; no
        array value is branched on and no device value is read back.
        """
        self.reject_low_elevation(directions, self._require_row(antenna_idx))
        slant = self.slant_tec_tecu(antenna_idx, directions, time_mjd=time_mjd)
        self.reject_shared_geometry(
            antenna_idx,
            directions,
            time_mjd=time_mjd,
            time_idx=time_idx,
            slant_tecu=slant,
        )
        phase = self._dispersive_phase_rad(slant, frequency_hz)
        phasor = np.exp(1j * phase)
        cosine: float | npt.NDArray[np.float64]
        sine: float | npt.NDArray[np.float64]
        if self._geomagnetic_faraday is None:
            angle = self.faraday_angle_rad(antenna_idx, frequency_hz)
            cosine = math.cos(angle)
            sine = math.sin(angle)
        else:
            angles = self.rotation_measure_rad_m2(
                antenna_idx, directions, time_mjd=time_mjd
            ) * faraday_angle_rad(1.0, frequency_hz)
            cosine = np.cos(angles)
            sine = np.sin(angles)
        block = np.empty((phase.size, 2, 2), dtype=np.complex128)
        block[:, 0, 0] = phasor * cosine
        block[:, 0, 1] = -phasor * sine
        block[:, 1, 0] = phasor * sine
        block[:, 1, 1] = phasor * cosine
        require_finite_jones_block(self.name, block)
        return backend.xp.array(block, dtype=dtype)

    def get_config(self) -> dict[str, Any]:
        """Include the resolved screen parameters in the term's record."""
        config = super().get_config()
        model = self._tec_model
        if isinstance(model, ResolvedIonexTecModel):
            config["tec_screen"] = model.as_config()
        elif isinstance(model, ResolvedTecModel):
            config["vertical_tec_tecu"] = model.vertical_tec_tecu
            config["gradient_east_tecu_per_km"] = model.gradient_east_tecu_per_km
            config["gradient_north_tecu_per_km"] = model.gradient_north_tecu_per_km
            if model.evaluated_at is not None:
                config["gradient_evaluated_at"] = model.evaluated_at
            if model.drift is not None:
                config["gradient_drift"] = model.drift.as_config()
        else:
            config["vertical_tec_tecu"] = model.vertical_tec_tecu
            config["tec_screen"] = model.as_config()
        config["antenna_geometry"] = self.antenna_geometry
        if self._shared_geometry is not None:
            config["array_reference_tolerance"] = dict(self._shared_geometry.tolerances)
        config["shell_height_m"] = self._shell_height_m
        config["rotation_measures_rad_m2"] = [
            float(value) for value in self._rotation_measures_rad_m2
        ]
        if self._geomagnetic_faraday is not None:
            config["faraday_from_tec"] = self._geomagnetic_faraday.as_config()
        config["minimum_elevation_deg"] = self._minimum_elevation_deg
        return config
