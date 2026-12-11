"""Time-variable and turbulent ionospheric screens for the ``Z`` term.

This module holds the parts of ``Z`` that make the electron column a function
of time and of a random realisation, kept apart from
:mod:`radiosim.core.jones.ionosphere` so that the static term reads as before.

Frozen flow
-----------
A frozen-flow screen is a pattern fixed in its own frame that translates
rigidly with a velocity ``v``.  Its value at screen position ``x`` and time
``t`` is the value of the static pattern at

    x - v (t - t_ref)

where ``t_ref`` is a configured absolute UTC epoch.  The elapsed time
``t - t_ref`` is an SI-second interval computed by astropy from the UTC
Modified Julian Date the solver passes, so a leap second inside the interval
is counted, and the value at one absolute time does not depend on which other
times a run holds.

A drift is offered on the turbulent screen and not on the linear gradient:
translating a linear gradient adds a uniform column, which is common to every
antenna for a given direction and cancels exactly in every correlation (measured
on the parent workload: a relative cube change of 1.4e-12, round-off).  That
reason holds only while the Faraday rotation is configured apart from the
column: when the rotation measure is derived from the slant TEC (queue row 21),
the uniform column change rotates the polarization of every antenna alike, which
polarized visibilities do see, and the refusal must be revisited.

The turbulent screen
--------------------
A Gaussian random vertical-TEC fluctuation ``dTEC(x)`` with the isotropic power
spectrum, in angular wavenumber ``kappa`` (rad m^-1),

    Phi(kappa) = A (kappa^2 + kappa_0^2)^(-11/6)

``kappa_0 = 2 pi / L_0`` for a von Karman outer scale ``L_0``; ``kappa_0 = 0``
for the Kolmogorov law, whose wavenumbers then start at ``2 pi / L_max`` for a
configured largest scale.  With the convention

    D(r) = < (dTEC(x + r) - dTEC(x))^2 > = 2 Int d^2kappa Phi (1 - cos kappa.r)

the pure power law gives ``D(r) = K_D A r^(5/3)`` with
``K_D = 4 pi Int_0^inf x^(-8/3) (1 - J0(x)) dx = -4 pi 2^(-8/3) Gamma(-5/6) /
Gamma(11/6) = 14.0534``.  Every strength sets ``A`` through that inertial-range
law (it is the amplitude, not the realised value at a finite outer scale):

``r0``
    Fried's coherence length of the *phase* at a reference frequency through
    the vertical column, ``D_phi(r) = 6.8839 (r / r0)^(5/3)`` with
    ``6.8839 = 2 [(24/5) Gamma(6/5)]^(5/6)``.  The phase is
    ``phi = 2 pi k_TEC TEC / nu``, so ``A = 6.8839 r0^(-5/3) / K_D *
    (nu_ref / (2 pi k_TEC))^2``.
``diffractive_scale``
    The separation at which the phase structure function at the reference
    frequency is one rad^2, ``D_phi(r) = (r / r_diff)^(5/3)`` (the LOFAR
    convention of Mevius et al. 2016).
``differential_tec_rms``
    The rms TEC difference ``sqrt(D(b))`` of two points a separation ``b``
    apart, in TECU.

The realisation
---------------
A finite sum of Fourier modes, evaluated exactly at every pierce point, so the
screen has no grid and no interpolation:

    dTEC(x) = sum_m sigma_m (g_m cos(kappa_m . x) + h_m sin(kappa_m . x))

The wavenumber plane is cut into log-spaced radial bins (16 per decade) from the
lowest wavenumber to ``2 pi / 1 m``, each cut into 8 equal angular sectors.  One
mode per cell: ``sigma_m^2`` is the exact spectral weight of the cell,
``g_m, h_m`` are independent standard normals, and ``kappa_m`` is drawn inside
the cell with density proportional to ``Phi(kappa) d^2kappa`` (closed-form
inverse CDF).  For that draw ``E[sigma^2 cos(kappa.r)]`` is the cell's exact
integral, so the ensemble structure function equals the continuous one over the
modelled band, with no quadrature bias.  What a finite mode count costs is
ergodicity: one realisation's spatial average of ``(dTEC(x+r)-dTEC(x))^2`` is not
exactly ``D(r)``, only its ensemble mean is.

Outside the band the screen lacks structure, and both cuts make ``D(r)`` fall
*short* of the pure law.  To leading order the relative shortfall is

    (3 pi / K_D) (kappa_low r)^(1/3) + (12 pi / (5 K_D)) (kappa_high r)^(-5/3)
    = 0.6706 (kappa_low r)^(1/3) + 0.5365 (kappa_high r)^(-5/3)

with ``kappa_high = 2 pi / 1 m`` and, for the Kolmogorov law,
``kappa_low = 2 pi / L_max`` (from ``1 - J0(x) ~ x^2 / 4`` below the band and
``~ 1`` above it).  The first term is large: with ``L_max = 1e8 m`` the
structure function is 2.7 % short at 1 km and 7.2 % short at 20 km; with
``L_max = 1e6 m``, 12.4 % short at 1 km.  It shrinks only as ``L_max^(-1/3)``:
1 % at 20 km needs ``L_max`` near ``1e12 m``, which costs a few hundred more
modes because the bins are logarithmic.  (The two-term form agrees with the
exact band-limited quadrature to 1e-4.)  A von Karman screen has no low cut
(its band reaches ``kappa = 0``), so only the 1 m term applies to it.

Every random number comes from Philox4x32-10 (the counter-based generator of
:mod:`radiosim.core.noise`) under this screen's own key, the first 64 bits of
``SHA-256(b"radiosim.ionosphere.turbulent-screen.v1" || seed as 8 big-endian
bytes)``, with counter ``(bin, sector, draw, 0)``.  The modes are therefore a
function of the seed and the spectrum alone: not of the backend, the worker
count, the antennas or the times of a run.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Any, Final, Literal

import numpy as np
import numpy.typing as npt

from radiosim.core.noise import philox4x32_10

__all__ = [
    "FROZEN_FLOW_CONVENTION",
    "KOLMOGOROV_PHASE_CONSTANT",
    "STRUCTURE_FUNCTION_CONSTANT",
    "TURBULENT_SCREEN_CONVENTION",
    "ResolvedFrozenFlow",
    "TurbulentScreen",
    "screen_velocity_east_north",
    "turbulent_screen_key",
]

#: The convention literal of the drift model, recorded in the term's config.
FROZEN_FLOW_CONVENTION: Final[str] = "radiosim.ionosphere.frozen-flow.v1"


def _empty_elapsed_cache() -> dict[float, float]:
    return {}


def screen_velocity_east_north(
    *,
    speed_m_per_s: float,
    azimuth_deg: float,
    azimuth_names: Literal["toward", "from"],
) -> tuple[float, float]:
    """Return the ``(east, north)`` screen velocity for a speed and an azimuth.

    Azimuth is measured from North through East.  ``toward`` names the direction
    the screen moves to, so the velocity is ``s (sin a, cos a)``; ``from``
    names the direction it comes from, so the velocity is ``-s (sin a, cos a)``.
    """
    speed = float(speed_m_per_s)
    azimuth = math.radians(float(azimuth_deg))
    sign = 1.0 if azimuth_names == "toward" else -1.0
    return sign * speed * math.sin(azimuth), sign * speed * math.cos(azimuth)


@dataclass(frozen=True, slots=True)
class ResolvedFrozenFlow:
    """The resolved frozen-flow drift of one screen.

    Parameters
    ----------
    velocity_east_m_per_s, velocity_north_m_per_s
        The screen velocity in the screen's own plane, metres per second.  Not
        both zero.
    reference_epoch_utc
        The ISO 8601 UTC epoch at which the screen is undisplaced.
    """

    velocity_east_m_per_s: float
    velocity_north_m_per_s: float
    reference_epoch_utc: str
    _elapsed_cache: dict[float, float] = field(
        default_factory=_empty_elapsed_cache, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        east = float(self.velocity_east_m_per_s)
        north = float(self.velocity_north_m_per_s)
        if not (math.isfinite(east) and math.isfinite(north)):
            raise ValueError("ResolvedFrozenFlow velocity must be finite")
        if east == 0.0 and north == 0.0:
            raise ValueError("ResolvedFrozenFlow velocity must not be zero")
        object.__setattr__(self, "velocity_east_m_per_s", east)
        object.__setattr__(self, "velocity_north_m_per_s", north)
        # Parse once, so a malformed epoch fails at construction.
        _ = self._reference_time()

    def _reference_time(self) -> Any:
        """Return the reference epoch as an astropy ``Time`` (untyped library)."""
        from astropy.time import Time  # pyright: ignore[reportMissingTypeStubs]

        time_class: Any = Time
        return time_class(self.reference_epoch_utc, format="isot", scale="utc")

    def elapsed_seconds(self, time_mjd: float) -> float:
        """Return ``t - t_ref`` in SI seconds for a UTC Modified Julian Date."""
        key = float(time_mjd)
        cached = self._elapsed_cache.get(key)
        if cached is not None:
            return cached
        from astropy.time import Time  # pyright: ignore[reportMissingTypeStubs]

        time_class: Any = Time
        interval: Any = (
            time_class(key, format="mjd", scale="utc") - self._reference_time()
        )
        elapsed = float(interval.to_value("s"))
        self._elapsed_cache[key] = elapsed
        return elapsed

    def displacement_m(self, time_mjd: float) -> tuple[float, float]:
        """Return the screen's ``(east, north)`` displacement ``v (t - t_ref)``."""
        elapsed = self.elapsed_seconds(time_mjd)
        return (
            self.velocity_east_m_per_s * elapsed,
            self.velocity_north_m_per_s * elapsed,
        )

    def as_config(self) -> dict[str, object]:
        """Return the JSON-safe record of the drift."""
        return {
            "convention": FROZEN_FLOW_CONVENTION,
            "velocity_east_m_per_s": self.velocity_east_m_per_s,
            "velocity_north_m_per_s": self.velocity_north_m_per_s,
            "reference_epoch_utc": self.reference_epoch_utc,
        }


# ----------------------------------------------------------------- turbulence

#: The convention literal of the turbulent screen and its mode construction.
TURBULENT_SCREEN_CONVENTION: Final[str] = (
    "radiosim.ionosphere.turbulent-screen.philox-fourier-modes.v1"
)

#: ``K_D``: ``D(r) = K_D A r^(5/3)`` for ``Phi = A kappa^(-11/3)`` under
#: ``D(r) = 2 Int d^2kappa Phi (1 - cos kappa.r)``.
STRUCTURE_FUNCTION_CONSTANT: Final[float] = (
    -4.0
    * math.pi
    * 2.0 ** (-8.0 / 3.0)
    * math.gamma(-5.0 / 6.0)
    / math.gamma(11.0 / 6.0)
)

#: Fried's constant: ``D_phi(r) = 6.8839 (r / r0)^(5/3)``.
KOLMOGOROV_PHASE_CONSTANT: Final[float] = 2.0 * (
    (24.0 / 5.0) * math.gamma(6.0 / 5.0)
) ** (5.0 / 6.0)

#: The smallest scale the mode sum models, in metres: wavenumbers stop at
#: ``2 pi / 1 m``.  Below a metre the TEC structure function of any realistic
#: screen is far below a milliradian of phase at radio frequencies.
SMALLEST_SCALE_M: Final[float] = 1.0

#: Radial bins per decade of wavenumber, and angular sectors per bin.
BINS_PER_DECADE: Final[int] = 16
SECTORS_PER_BIN: Final[int] = 8

#: A von Karman screen's log bins start this factor below ``kappa_0``; one
#: further bin ``[0, kappa_0 / 100]`` holds the flat part of the spectrum.
_VON_KARMAN_START_FACTOR: Final[float] = 0.01

#: Directions evaluated per block; bounds the ``(points, modes)`` work array.
_POINTS_PER_BLOCK: Final[int] = 4096

#: The phase constant ``k_TEC`` in Hz per TECU, duplicated from
#: :mod:`radiosim.core.jones.ionosphere` (which imports this module) and
#: asserted equal there in the tests.
_TEC_PHASE_CONSTANT_HZ_PER_TECU: Final[float] = 40.308e16 / 299_792_458.0


def turbulent_screen_key(seed: int) -> tuple[int, int]:
    """Return the two 32-bit Philox key words of a turbulent screen's seed."""
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("seed must be an integer in [0, 2**63)")
    digest = hashlib.sha256(
        b"radiosim.ionosphere.turbulent-screen.v1" + seed.to_bytes(8, "big")
    ).digest()
    return (
        int.from_bytes(digest[0:4], "little"),
        int.from_bytes(digest[4:8], "little"),
    )


def _uniform53(
    high: npt.NDArray[Any], low: npt.NDArray[Any]
) -> npt.NDArray[np.float64]:
    """Return 53-bit uniforms in ``[0, 1)`` from two 32-bit words."""
    integer = (high >> np.uint64(5)) * np.uint64(1 << 26) + (low >> np.uint64(6))
    return integer.astype(np.float64) * (1.0 / 9007199254740992.0)


def tec_structure_amplitude(
    strength: Literal["r0", "diffractive_scale", "differential_tec_rms"],
    *,
    length_m: float,
    reference_frequency_hz: float | None = None,
    rms_tecu: float | None = None,
) -> float:
    """Return ``A`` of ``Phi = A kappa^(-11/3)`` for a vertical-TEC screen.

    ``A`` is in TECU^2 m^(-1/3) (``Phi`` per unit of ``d^2kappa`` in rad^2 m^-2).

    Parameters
    ----------
    strength
        ``r0`` (``length_m`` is ``r0`` at ``reference_frequency_hz``),
        ``diffractive_scale`` (``length_m`` is ``r_diff`` at
        ``reference_frequency_hz``) or ``differential_tec_rms`` (``rms_tecu`` at
        the separation ``length_m``).
    """
    length = float(length_m)
    if not (math.isfinite(length) and length > 0.0):
        raise ValueError("length_m must be positive and finite")
    if strength in ("r0", "diffractive_scale"):
        if reference_frequency_hz is None:
            raise ValueError(f"{strength} needs reference_frequency_hz")
        frequency = float(reference_frequency_hz)
        if not (math.isfinite(frequency) and frequency > 0.0):
            raise ValueError("reference_frequency_hz must be positive and finite")
        constant = KOLMOGOROV_PHASE_CONSTANT if strength == "r0" else 1.0
        phase_amplitude = (
            constant * length ** (-5.0 / 3.0) / STRUCTURE_FUNCTION_CONSTANT
        )
        tecu_per_rad = frequency / (2.0 * math.pi * _TEC_PHASE_CONSTANT_HZ_PER_TECU)
        return phase_amplitude * tecu_per_rad**2
    if rms_tecu is None:
        raise ValueError("differential_tec_rms needs rms_tecu")
    rms = float(rms_tecu)
    if not (math.isfinite(rms) and rms > 0.0):
        raise ValueError("rms_tecu must be positive and finite")
    return rms**2 / (STRUCTURE_FUNCTION_CONSTANT * length ** (5.0 / 3.0))


class TurbulentScreen:
    """One seeded realisation of a von Karman or Kolmogorov TEC screen.

    Parameters
    ----------
    amplitude
        ``A`` of the inertial-range spectrum, from :func:`tec_structure_amplitude`.
    outer_scale
        ``von_karman``: ``length_m`` is ``L_0`` and ``kappa_0 = 2 pi / L_0``.
        ``kolmogorov``: ``kappa_0 = 0`` and ``length_m`` is the largest scale
        modelled, ``L_max``, so the wavenumbers start at ``2 pi / L_max``.
    length_m
        ``L_0`` or ``L_max``, in metres; above :data:`SMALLEST_SCALE_M`.
    seed
        The realisation's seed, an integer in ``[0, 2**63)``.

    The modes are drawn once, at construction; the instance is read-only.
    """

    def __init__(
        self,
        *,
        amplitude: float,
        outer_scale: Literal["von_karman", "kolmogorov"],
        length_m: float,
        seed: int,
    ) -> None:
        amplitude_value = float(amplitude)
        if not (math.isfinite(amplitude_value) and amplitude_value > 0.0):
            raise ValueError("TurbulentScreen amplitude must be positive and finite")
        length = float(length_m)
        if not (math.isfinite(length) and length > SMALLEST_SCALE_M):
            raise ValueError(
                f"TurbulentScreen length_m must exceed the smallest modelled scale "
                f"{SMALLEST_SCALE_M} m"
            )
        kappa_high = 2.0 * math.pi / SMALLEST_SCALE_M
        if outer_scale == "von_karman":
            kappa_0 = 2.0 * math.pi / length
            start = _VON_KARMAN_START_FACTOR * kappa_0
        else:
            kappa_0 = 0.0
            start = 2.0 * math.pi / length
        n_log = math.ceil(BINS_PER_DECADE * math.log10(kappa_high / start))
        edges = start * 10.0 ** (np.arange(n_log + 1) / BINS_PER_DECADE)
        if outer_scale == "von_karman":
            edges = np.concatenate([[0.0], edges])
        self._amplitude = amplitude_value
        self._outer_scale = outer_scale
        self._length_m = length
        self._seed = int(seed)
        self._kappa_0 = kappa_0
        self._edges = edges
        self._draw_modes(turbulent_screen_key(int(seed)))

    def _draw_modes(self, key: tuple[int, int]) -> None:
        n_bins = self._edges.size - 1
        sectors = SECTORS_PER_BIN
        bins = np.repeat(np.arange(n_bins, dtype=np.uint64), sectors)
        sector = np.tile(np.arange(sectors, dtype=np.uint64), n_bins)
        zero = np.zeros_like(bins)
        w0, w1, w2, w3 = philox4x32_10((bins, sector, zero, zero), key)
        u_magnitude = _uniform53(w0, w1)
        u_angle = _uniform53(w2, w3)
        w0, w1, w2, w3 = philox4x32_10((bins, sector, zero + np.uint64(1), zero), key)
        u_radial = _uniform53(w0, w1)
        u_direction = _uniform53(w2, w3)

        kappa_0_sq = self._kappa_0**2
        lower = self._edges[:-1][bins.astype(np.int64)]
        upper = self._edges[1:][bins.astype(np.int64)]
        power_lower = (lower**2 + kappa_0_sq) ** (-5.0 / 6.0)
        power_upper = (upper**2 + kappa_0_sq) ** (-5.0 / 6.0)
        # Int over the cell of (kappa^2 + kappa_0^2)^(-11/6) kappa dkappa dtheta.
        weight = (2.0 * math.pi / sectors) * 0.6 * (power_lower - power_upper)
        sigma = np.sqrt(self._amplitude * weight)
        # Radius with density proportional to the spectrum inside the cell.
        power = power_lower - u_radial * (power_lower - power_upper)
        kappa = np.sqrt(np.maximum(power ** (-6.0 / 5.0) - kappa_0_sq, 0.0))
        theta = 2.0 * math.pi * (sector.astype(np.float64) + u_direction) / sectors
        # Box-Muller pair: two independent standard normals per mode.
        radius = np.sqrt(-2.0 * np.log1p(-u_magnitude))
        self._kappa_east = kappa * np.sin(theta)
        self._kappa_north = kappa * np.cos(theta)
        self._cos_amplitude = sigma * radius * np.cos(2.0 * math.pi * u_angle)
        self._sin_amplitude = sigma * radius * np.sin(2.0 * math.pi * u_angle)
        self._variance = float(np.sum(sigma**2))
        for array in (
            self._kappa_east,
            self._kappa_north,
            self._cos_amplitude,
            self._sin_amplitude,
        ):
            array.setflags(write=False)

    @property
    def n_modes(self) -> int:
        """The number of Fourier modes in the realisation."""
        return int(self._kappa_east.size)

    @property
    def amplitude(self) -> float:
        """``A`` of the inertial-range spectrum."""
        return self._amplitude

    @property
    def seed(self) -> int:
        """The realisation's seed."""
        return self._seed

    @property
    def outer_scale(self) -> dict[str, object]:
        """The outer-scale choice: its kind and its length in metres."""
        return {"kind": self._outer_scale, "length_m": self._length_m}

    @property
    def kappa_0(self) -> float:
        """``2 pi / L_0`` for von Karman, ``0`` for Kolmogorov."""
        return self._kappa_0

    @property
    def wavenumber_range(self) -> tuple[float, float]:
        """The lowest and highest modelled wavenumber edge, rad m^-1."""
        return float(self._edges[0]), float(self._edges[-1])

    @property
    def ensemble_variance_tecu2(self) -> float:
        """The ensemble variance of the screen over its modelled band."""
        return self._variance

    def modes(self) -> dict[str, npt.NDArray[np.float64]]:
        """Return the read-only mode arrays (for diagnostics and tests)."""
        return {
            "kappa_east": self._kappa_east,
            "kappa_north": self._kappa_north,
            "cos_amplitude": self._cos_amplitude,
            "sin_amplitude": self._sin_amplitude,
        }

    def delta_tec_tecu(self, east_m: Any, north_m: Any) -> npt.NDArray[np.float64]:
        """Return the screen's TEC fluctuation at screen positions, in TECU."""
        east = np.asarray(east_m, dtype=np.float64)
        north = np.asarray(north_m, dtype=np.float64)
        east, north = np.broadcast_arrays(east, north)
        flat_east = east.reshape(-1)
        flat_north = north.reshape(-1)
        out = np.empty(flat_east.size, dtype=np.float64)
        for start in range(0, flat_east.size, _POINTS_PER_BLOCK):
            stop = min(start + _POINTS_PER_BLOCK, flat_east.size)
            phase = np.multiply.outer(flat_east[start:stop], self._kappa_east)
            phase += np.multiply.outer(flat_north[start:stop], self._kappa_north)
            out[start:stop] = np.cos(phase) @ self._cos_amplitude + (
                np.sin(phase) @ self._sin_amplitude
            )
        return out.reshape(east.shape)


@dataclass(frozen=True, slots=True, eq=False)
class ResolvedTurbulentTecModel:
    """The resolved ``turbulent`` vertical-TEC model of one ``jones.Z`` block.

    Parameters
    ----------
    vertical_tec_tecu
        The background vertical column, in TECU, to which the fluctuation is
        added.  Non-negative (R9); the sum may dip below zero where a strong
        screen is used outside its validity, and is reported as configured.
    screen
        The realisation.
    screen_plane
        ``ground_projected``: the screen lives in the plane the ``gradient``
        model uses, the ground projection of the pierce points (antenna ENU
        position plus ``R_E (z - z')`` along the azimuth).  ``shell``: the
        screen lives on the shell, whose arcs are ``(R_E + h) / R_E`` times
        longer; its lengths (``r0``, scales, separation) and its drift velocity
        are measured there.
    drift
        Optional frozen-flow drift, in the screen's plane.
    strength
        The strength as configured, for the record.
    """

    vertical_tec_tecu: float
    screen: TurbulentScreen
    screen_plane: Literal["ground_projected", "shell"]
    drift: ResolvedFrozenFlow | None
    strength: dict[str, object]

    def __post_init__(self) -> None:
        value = float(self.vertical_tec_tecu)
        if not math.isfinite(value):
            raise ValueError(
                "ResolvedTurbulentTecModel vertical_tec_tecu must be finite"
            )
        object.__setattr__(self, "vertical_tec_tecu", value)
        if type(self.screen) is not TurbulentScreen:
            raise TypeError(
                "ResolvedTurbulentTecModel screen must be a TurbulentScreen"
            )
        if self.screen_plane not in ("ground_projected", "shell"):
            raise ValueError("screen_plane must be 'ground_projected' or 'shell'")
        if self.drift is not None and type(self.drift) is not ResolvedFrozenFlow:
            raise TypeError(
                "ResolvedTurbulentTecModel drift must be a ResolvedFrozenFlow"
            )

    @property
    def is_uniform(self) -> bool:
        """``False``: a turbulent column differs between pierce points."""
        return False

    @property
    def is_zero(self) -> bool:
        """``False``: a configured strength is positive."""
        return False

    @property
    def is_time_variable(self) -> bool:
        """``True`` when the screen drifts."""
        return self.drift is not None

    def vertical_tec_tecu_at(
        self,
        east_m: Any,
        north_m: Any,
        *,
        shell_scale: float,
        time_mjd: float | None,
    ) -> npt.NDArray[np.float64]:
        """Return the vertical column at ground-projected pierce points, in TECU.

        ``shell_scale`` is ``(R_E + h) / R_E``; it multiplies the coordinates
        when the screen lives on the shell.  ``time_mjd`` is required with a
        drift.
        """
        scale = float(shell_scale) if self.screen_plane == "shell" else 1.0
        east = np.asarray(east_m, dtype=np.float64) * scale
        north = np.asarray(north_m, dtype=np.float64) * scale
        if self.drift is not None:
            if time_mjd is None:
                raise ValueError("a drifting turbulent screen needs time_mjd")
            shift_east, shift_north = self.drift.displacement_m(float(time_mjd))
            east = east - shift_east
            north = north - shift_north
        return self.vertical_tec_tecu + self.screen.delta_tec_tecu(east, north)

    def as_config(self) -> dict[str, object]:
        """Return the JSON-safe record of the resolved screen."""
        low, high = self.screen.wavenumber_range
        record: dict[str, object] = {
            "kind": "turbulent",
            "convention": TURBULENT_SCREEN_CONVENTION,
            "vertical_tec_tecu": self.vertical_tec_tecu,
            "strength": dict(self.strength),
            "outer_scale": self.screen.outer_scale,
            "seed": self.screen.seed,
            "spectrum_amplitude": self.screen.amplitude,
            "kappa_0_rad_per_m": self.screen.kappa_0,
            "wavenumber_range_rad_per_m": [low, high],
            "n_modes": self.screen.n_modes,
            "screen_plane": self.screen_plane,
        }
        if self.drift is not None:
            record["drift"] = self.drift.as_config()
        return record
