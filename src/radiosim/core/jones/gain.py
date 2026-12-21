"""The complex electronic gain term (G).

``G_p`` is the per-antenna, per-feed complex voltage gain of the receiving
chain downstream of the feed::

    G_p(t) = g_el(el_ref(t)) * diag( g_p0(t), g_p1(t) )

    g_pf(t) = (1 + a_pf) * exp(i phi_pf) * s_pf(t)

with ``a_pf`` a fractional amplitude error, ``phi_pf`` a phase error in radians,
``f in {0, 1}`` the feed index **in the antenna's own receptor basis** (``G``
sits correlator-side of ``C``, so it is defined per feed index and not per
``x``/``y``), and ``s(t)`` an exactly reproducible time model.

It absorbs what used to be three separate classes: a time
model is a ``time_model`` field and an elevation gain curve is an
``elevation_curve`` field, because both multiply the same diagonal matrix.

The time model
--------------
``s(t)`` is one of three closed forms, none of which draws a random number, so
two runs of the same configuration produce the same gains bit for bit::

    constant      s = 1
    linear_drift  s(t) = 1 + rate * dt          (dt in hours from the first sample)
    sinusoidal    s(t) = 1 + depth * sin(2 pi dt / period + phase)

``t0`` is the **first sample of the resolved time grid**, fixed once at
resolution, so ``s`` does not depend on which time block a worker thread happens
to evaluate.  A ``per_antenna`` entry may give one feed its own ``s_pf``.

``dt`` at a run sample is taken from the grid's **two-part** UTC Julian date,
``((jd1 - jd1_0) + (jd2 - jd2_0)) * 24``, not from a one-part float MJD
difference: one-part MJDs near 60000 carry about 0.3 microsecond of rounding
each, and their difference was measured off by up to 3.2e-7 s on an 8-hour,
1-second grid (8.8e-11 in ``s`` at ``rate_per_hour = 1``).  A time that is not
a run sample (a plot of the gain track) still uses the one-part difference.

Random and file-read factors
----------------------------
Three optional factors extend the closed form; each is present only when its
block is configured::

    g_pf(t, nu) = (1 + a_pf) exp(i phi_pf) s_pf(t) g_el
                  * (1 + sigma_a u_a,pf(t)) exp(i sigma_phi u_phi,pf(t))
                  * T_pf(t, nu)

``scatter`` adds seeded static draws to ``a_pf`` and ``phi_pf`` (they are
folded into ``base_gains`` at resolution).  ``fluctuation`` multiplies by a
unit-variance Gaussian process ``u`` with a stated correlation time
(:class:`~radiosim.core.jones.draws.UnitProcess`): stationary for
``squared_exponential`` and for ``ornstein_uhlenbeck`` under
``sampling: exact``, piecewise constant on ``tau / 16`` cells of absolute time
under ``sampling: slot_hold``.  ``table`` multiplies by
values read from a file (:mod:`radiosim.core.jones.gain_table`).  Every draw is
counter-addressed by the antenna number, the feed and (for the process) the
absolute time, so it is the same on every backend, worker count, baseline
selection, antenna subset and time subset.

The elevation gain curve, and what it currently means
-----------------------------------------------------
``g_el(el) = sum_k c_k el^k`` is a polynomial in the elevation of the *pointing
centre* -- a direction-independent quantity, which is why enabling it does not
make ``G`` a DDE.

The curve is evaluated at the elevation the resolver is given, which defaults
to that of the zenith-drift phase centre
(:class:`~radiosim.core.phase_center.PhaseCenter`, ``altitude_rad = pi/2``
exactly), so the pointing elevation is **90 degrees at every time sample** and
the curve evaluates to a single constant for the whole run.  A tracked phase
centre does not change this: phasing to a moving direction is a correlator
choice, and the beam does not track, so the pointing stays at the zenith and
``G`` stays the constant ``g_el(90)``.  It is a real, non-identity gain -- a
voltage factor, multiplying each antenna's voltage by ``g_el(90)`` and so
every visibility by ``g_el(90)**2`` (measured: ``elevation_curve: [1.1]``
scales the fixture cube by 1.21 to 4e-16) -- but it does not vary, and it will
not until the pointing itself can move.  This is said here, in
:meth:`GainJones.is_time_dependent`, and in the user guide, rather than left for
a user to discover from a flat plot: an elevation *curve* that never moves is
the kind of thing that reads as working when it is merely well defined.

References
----------
Hamaker, Bregman & Sault (1996), A&AS 117, 137 -- the ``G`` factorization of the
measurement equation.
Smirnov (2011), A&A 527, A106 (Paper I), Section 6.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import numpy.typing as npt
from typing_extensions import override

from radiosim.core.jones.base import JonesTerm
from radiosim.core.jones_errors import require_finite_jones_block

if TYPE_CHECKING:
    from collections.abc import Mapping

    from radiosim.core.jones.directions import DirectionBatch
    from radiosim.core.jones.draws import UnitProcess
    from radiosim.core.jones.gain_table import ResolvedGainTable

__all__ = ["GainJones", "ResolvedGainFluctuation", "ResolvedGainTimeModel"]

#: Hours per day, for the MJD-to-hours conversion the time model is written in.
_HOURS_PER_DAY = 24.0


@dataclass(frozen=True, slots=True)
class ResolvedGainTimeModel:
    """One resolved, closed-form gain time model ``s(t)``.

    A single frozen record rather than three classes: the three kinds share one
    signature and one evaluation site, and a discriminated ``kind`` keeps the
    provenance snapshot flat.

    Parameters
    ----------
    kind
        ``"constant"``, ``"linear_drift"`` or ``"sinusoidal"``.
    rate_per_hour
        Fractional drift per hour; used by ``linear_drift`` only.
    depth, period_hours, phase_rad
        Sinusoid amplitude, period in hours, and phase at ``t0``; used by
        ``sinusoidal`` only.
    """

    kind: Literal["constant", "linear_drift", "sinusoidal"]
    rate_per_hour: float = 0.0
    depth: float = 0.0
    period_hours: float = 1.0
    phase_rad: float = 0.0

    @property
    def is_constant(self) -> bool:
        """``True`` when ``s(t) == 1`` for every ``t``."""
        if self.kind == "constant":
            return True
        if self.kind == "linear_drift":
            return self.rate_per_hour == 0.0
        return self.depth == 0.0

    def factor(self, hours_since_reference: float) -> float:
        """Return ``s(t)`` for a time offset in hours from ``t0``."""
        if self.kind == "constant":
            return 1.0
        if self.kind == "linear_drift":
            return 1.0 + self.rate_per_hour * hours_since_reference
        return 1.0 + self.depth * math.sin(
            2.0 * math.pi * hours_since_reference / self.period_hours + self.phase_rad
        )

    def minimum(self, first_hours: float, last_hours: float) -> float:
        """Return the smallest ``s(t)`` on the closed interval ``[first, last]``.

        The exact extremum of the closed form, not a sample: ``s`` is a
        continuous gain and a zero crossing between two integrations is still
        a crossing.  ``linear_drift`` is monotone, so its minimum is at an end.
        ``sinusoidal`` reaches ``1 - |depth|`` when the interval contains a
        phase where ``depth * sin`` is at its most negative, otherwise its
        minimum is at an end.
        """
        ends = min(self.factor(first_hours), self.factor(last_hours))
        if self.kind != "sinusoidal" or self.depth == 0.0:
            return ends
        scale = 2.0 * math.pi / self.period_hours
        low = scale * first_hours + self.phase_rad
        high = scale * last_hours + self.phase_rad
        # depth * sin is most negative at sin = -1 for depth > 0, +1 for depth < 0.
        target = 1.5 * math.pi if self.depth > 0.0 else 0.5 * math.pi
        turns = math.ceil((low - target) / (2.0 * math.pi))
        if target + 2.0 * math.pi * turns <= high:
            return min(ends, 1.0 - abs(self.depth))
        return ends


@dataclass(frozen=True, slots=True)
class ResolvedGainFluctuation:
    """The stochastic factor ``(1 + sigma_a u_a(t)) exp(i sigma_phi u_phi(t))``.

    ``u_a`` is the process's first output (``z0``) and ``u_phi`` its second
    (``z1``), both unit-variance; see :class:`~radiosim.core.jones.draws.UnitProcess`.
    """

    process: UnitProcess
    amplitude_sigma: float
    phase_sigma_rad: float
    antenna_numbers: tuple[int, ...]

    def factors(self, times_mjd: Any) -> npt.NDArray[np.complex128]:
        """Return the ``(n_antenna_rows, 2, n_time)`` complex factors."""
        return self.amplitude_factors_and_factors(times_mjd)[1]

    def amplitude_factors_and_factors(
        self, times_mjd: Any
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.complex128]]:
        """Return ``1 + sigma_a u_a`` and the complex factors, both ``(rows, 2, n_time)``.

        The real amplitude factor is returned separately because its sign is
        lost in the complex product's modulus, and a negative one is refused.
        """
        amplitude, phase = self.process.evaluate(times_mjd, self.antenna_numbers)
        amplitude_factor = np.asarray(
            1.0 + self.amplitude_sigma * amplitude, dtype=np.float64
        )
        return amplitude_factor, np.asarray(
            amplitude_factor * np.exp(1j * (self.phase_sigma_rad * phase)),
            dtype=np.complex128,
        )


class GainJones(JonesTerm):
    """Complex electronic gains ``G``.

    Constructed only by
    :func:`~radiosim.core.jones_terms.resolve_jones_terms`, from a validated
    ``jones.G`` block: the term never parses configuration and never chooses a
    default, so there is exactly one place a gain value can come from.

    Parameters
    ----------
    base_gains : ndarray
        ``(n_antenna_rows, 2)`` complex ``(1 + a) exp(i phi)`` per feed, in
        solver antenna-row order.
    time_model : ResolvedGainTimeModel
        The resolved ``s(t)``.
    reference_time_mjd : float
        ``t0``: the first sample of the resolved time grid.
    elevation_gain : float
        The resolved ``g_el(el_ref)``.  ``1.0`` when no elevation curve is
        configured.  See the module docstring for why this is one number and not
        a function of time under the zenith-drift phase convention.
    feed_time_models : mapping, optional
        ``(row, feed) -> ResolvedGainTimeModel`` replacing ``time_model`` for
        that feed.
    fluctuation : ResolvedGainFluctuation, optional
        The stochastic time factor.
    table : ResolvedGainTable, optional
        The file-read factor.
    times_mjd, frequencies_hz : array, optional
        The run's time samples and channel centres.  When given, the
        fluctuation and table factors are precomputed on that grid; any other
        time or frequency is evaluated on demand.
    elapsed_hours : array, optional
        ``t - t0`` in hours at each of ``times_mjd``, formed from the grid's
        two-part Julian date.  Used for the time models at those samples; any
        other time falls back to ``(time_mjd - reference_time_mjd) * 24``.
    """

    def __init__(
        self,
        *,
        base_gains: npt.NDArray[np.complex128],
        time_model: ResolvedGainTimeModel,
        reference_time_mjd: float,
        elevation_gain: float = 1.0,
        feed_time_models: Mapping[tuple[int, int], ResolvedGainTimeModel] | None = None,
        fluctuation: ResolvedGainFluctuation | None = None,
        table: ResolvedGainTable | None = None,
        times_mjd: Any = None,
        frequencies_hz: Any = None,
        elapsed_hours: Any = None,
    ) -> None:
        gains = np.array(base_gains, dtype=np.complex128, copy=True, order="C")
        if gains.ndim != 2 or gains.shape[1] != 2 or gains.shape[0] < 1:
            raise ValueError(
                "GainJones base_gains must have shape (n_antenna_rows, 2), got "
                f"{gains.shape}"
            )
        if not bool(np.isfinite(gains).all()):
            raise ValueError("GainJones base_gains must be finite")
        if type(time_model) is not ResolvedGainTimeModel:
            raise TypeError("GainJones time_model must be a ResolvedGainTimeModel")
        gains.setflags(write=False)
        self._base_gains = gains
        self._time_model = time_model
        self._reference_time_mjd = float(reference_time_mjd)
        self._elevation_gain = float(elevation_gain)
        if not math.isfinite(self._elevation_gain):
            raise ValueError("GainJones elevation_gain must be finite")
        overrides = dict(feed_time_models or {})
        for (row, feed), model in overrides.items():
            if not 0 <= row < gains.shape[0] or feed not in (0, 1):
                raise ValueError(
                    f"GainJones feed_time_models key {(row, feed)} is out of range"
                )
            if type(model) is not ResolvedGainTimeModel:
                raise TypeError(
                    "GainJones feed_time_models values must be ResolvedGainTimeModel"
                )
        self._feed_time_models = overrides
        self._fluctuation = fluctuation
        self._table = table
        self._fluctuation_by_time: dict[float, npt.NDArray[np.complex128]] = {}
        self._table_by_time: dict[float, int] = {}
        self._table_by_frequency: dict[float, int] = {}
        self._table_grid: npt.NDArray[np.complex128] | None = None
        self._elapsed_hours_by_time: dict[float, float] = {}
        self._fluctuation_amplitude_grid: npt.NDArray[np.float64] | None = None
        if elapsed_hours is not None:
            if times_mjd is None:
                raise ValueError("GainJones elapsed_hours needs times_mjd")
            hours = np.asarray(elapsed_hours, dtype=np.float64).reshape(-1)
            samples = np.asarray(times_mjd, dtype=np.float64).reshape(-1)
            if hours.shape != samples.shape or not bool(np.isfinite(hours).all()):
                raise ValueError(
                    "GainJones elapsed_hours must be finite, one per times_mjd"
                )
            self._elapsed_hours_by_time = {
                float(time): float(value)
                for time, value in zip(samples, hours, strict=True)
            }
        if times_mjd is not None:
            times = np.asarray(times_mjd, dtype=np.float64).reshape(-1)
            if fluctuation is not None:
                amplitudes, values = fluctuation.amplitude_factors_and_factors(times)
                amplitudes.setflags(write=False)
                self._fluctuation_amplitude_grid = amplitudes
                self._fluctuation_by_time = {
                    float(time): np.array(values[:, :, index], copy=True)
                    for index, time in enumerate(times)
                }
            if table is not None and frequencies_hz is not None:
                frequencies = np.asarray(frequencies_hz, dtype=np.float64).reshape(-1)
                grid = table.evaluate(times, frequencies)
                if not bool(np.isfinite(grid).all()):
                    raise ValueError("GainJones table resolved a non-finite gain")
                grid.setflags(write=False)
                self._table_grid = grid
                self._table_by_time = {
                    float(time): index for index, time in enumerate(times)
                }
                self._table_by_frequency = {
                    float(value): index for index, value in enumerate(frequencies)
                }

    @property
    def fluctuation(self) -> ResolvedGainFluctuation | None:
        """The resolved stochastic time factor, if configured."""
        return self._fluctuation

    @property
    def fluctuation_amplitude_grid(self) -> npt.NDArray[np.float64] | None:
        """``1 + sigma_a u_a`` on the run grid, ``(rows, 2, n_time)``, if precomputed."""
        return self._fluctuation_amplitude_grid

    @property
    def table(self) -> ResolvedGainTable | None:
        """The resolved file-read factor, if configured."""
        return self._table

    def _time_factors(self, hours: float) -> npt.NDArray[np.float64]:
        """Return ``s_pf(t)`` as an ``(n_antenna_rows, 2)`` array."""
        scale = np.full(
            self._base_gains.shape, self._time_model.factor(hours), dtype=np.float64
        )
        for (row, feed), model in self._feed_time_models.items():
            scale[row, feed] = model.factor(hours)
        return scale

    def _fluctuation_at(self, time_mjd: float) -> npt.NDArray[np.complex128]:
        assert self._fluctuation is not None
        cached = self._fluctuation_by_time.get(float(time_mjd))
        if cached is not None:
            return cached
        return self._fluctuation.factors(np.asarray([float(time_mjd)]))[:, :, 0]

    def _table_at(
        self, time_mjd: float, frequency_hz: float | None
    ) -> npt.NDArray[np.complex128]:
        assert self._table is not None
        if frequency_hz is None:
            if self._table.has_frequency_axis:
                raise ValueError(
                    "this G has a frequency-dependent table; give frequency_hz"
                )
            frequency_hz = 1.0  # any value: every grid is * on frequency
        if self._table_grid is not None:
            t_index = self._table_by_time.get(float(time_mjd))
            f_index = self._table_by_frequency.get(float(frequency_hz))
            if t_index is not None and f_index is not None:
                return self._table_grid[:, :, t_index, f_index]
        return self._table.evaluate(
            np.asarray([float(time_mjd)]), np.asarray([float(frequency_hz)])
        )[:, :, 0, 0]

    @property
    @override
    def name(self) -> str:
        return "G"

    @property
    @override
    def term_status(self) -> str:
        """``"implemented"``: ``G`` carries the exact mathematics."""
        return "implemented"

    @property
    @override
    def is_direction_dependent(self) -> bool:
        """``False``.

        Every factor is per antenna, per feed, per time -- including the
        elevation curve, which is a polynomial in the *pointing* elevation and
        therefore one number for the whole sky at a given time.
        """
        return False

    @property
    @override
    def is_time_dependent(self) -> bool:
        """``True`` only when the resolved time model actually varies.

        The elevation gain does not enter this answer.  The pointing elevation
        is constant (the beam does not track, whatever the phase centre), so a
        configured
        elevation curve is a constant factor and claiming time dependence for it
        would be a claim the numbers do not support.  A per-feed time model, a
        fluctuation process, or a table with a time axis each make it ``True``.
        """
        return (
            not self._all_time_models_constant()
            or self._fluctuation is not None
            or (self._table is not None and self._table.has_time_axis)
        )

    @property
    @override
    def is_frequency_dependent(self) -> bool:
        """``True`` only for a file-read table with a frequency axis.

        Structure across the band is otherwise ``B``'s job, not ``G``'s; a
        calibration table read into ``G`` may carry it.
        """
        return self._table is not None and self._table.has_frequency_axis

    def _all_time_models_constant(self) -> bool:
        """``True`` when the model each feed actually uses is constant.

        The array-wide model counts only if some feed has no override: a
        drifting array model that every feed replaces with ``constant`` drifts
        nowhere.
        """
        if not all(model.is_constant for model in self._feed_time_models.values()):
            return False
        every_feed_overridden = len(self._feed_time_models) == self._base_gains.size
        return every_feed_overridden or self._time_model.is_constant

    @override
    def is_diagonal(self) -> bool:
        """``True`` always: ``G`` is ``diag(g_0, g_1)`` by construction."""
        return True

    @override
    def is_scalar(self) -> bool:
        """``True`` only when both feeds of every antenna carry the same gain.

        The array-wide time and elevation factors are common to both feeds, so
        they cannot break scalarity and cannot create it either.  A per-feed
        time model, the fluctuation (independent per feed) and a table can, so
        their presence is answered conservatively: a per-feed model or a
        fluctuation makes this ``False``, and a table must match feed by feed on
        the precomputed run grid.
        """
        if self._feed_time_models or self._fluctuation is not None:
            return False
        if self._table is not None:
            if self._table_grid is None:
                return False
            if not np.array_equal(self._table_grid[:, 0], self._table_grid[:, 1]):
                return False
        return bool(np.array_equal(self._base_gains[:, 0], self._base_gains[:, 1]))

    @override
    def is_unitary(self) -> bool:
        """``True`` only when every resolved gain has unit modulus at every time.

        A pure phase error is unitary; any amplitude error, any non-constant
        time model, and any elevation gain other than exactly ``1`` breaks it.
        ``G`` is therefore **not** unitary in general, and it says so:
        a term that attenuates cannot preserve power.  The condition is written
        conservatively so that a numerical sweep can confirm it: a per-feed
        time model, a fluctuation or a table also makes it ``False``.
        """
        if (
            self._elevation_gain != 1.0
            or not self._all_time_models_constant()
            or self._fluctuation is not None
            or self._table is not None
        ):
            return False
        return bool(np.all(np.abs(self._base_gains) == 1.0))

    def is_identity(self) -> bool:
        """``True`` when this term is exactly ``I2`` for every antenna and time.

        The rejection R7 asks this of the *resolved numbers* and never of the
        configuration text, so that two differently written blocks that both
        resolve to unity are both caught.  A non-constant time model is enough
        to make the answer ``False`` even when the base gains are unity: such a
        term is unity only at ``t0``.  A fluctuation is never the identity (its
        block refuses zero variance), and a table is the identity only when
        every value on the precomputed run grid is exactly ``1``.
        """
        if (
            self._elevation_gain != 1.0
            or not self._all_time_models_constant()
            or self._fluctuation is not None
        ):
            return False
        if self._table is not None and (
            self._table_grid is None or not bool(np.all(self._table_grid == 1.0))
        ):
            return False
        return bool(np.all(self._base_gains == 1.0 + 0.0j))

    def gains_at_time(
        self, time_mjd: float, frequency_hz: float | None = None
    ) -> npt.NDArray[np.complex128]:
        """Return the ``(n_antenna_rows, 2)`` complex gains at one time.

        Public because it is the closed form the invariant tests compare
        against, and because a caller that wants to plot the gain track should
        not have to build a Jones block to get it.  ``frequency_hz`` is needed
        only when a table has a frequency axis.
        """
        hours = self._elapsed_hours_by_time.get(float(time_mjd))
        if hours is None:
            hours = (float(time_mjd) - self._reference_time_mjd) * _HOURS_PER_DAY
        if self._feed_time_models:
            gains = self._base_gains * (
                self._time_factors(hours) * self._elevation_gain
            )
        else:
            scale = self._time_model.factor(hours) * self._elevation_gain
            gains = self._base_gains * scale
        if self._fluctuation is not None:
            gains = gains * self._fluctuation_at(time_mjd)
        if self._table is not None:
            gains = gains * self._table_at(time_mjd, frequency_hz)
        return np.asarray(gains, dtype=np.complex128)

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
        """Return this antenna's ``(1, 2, 2)`` gain matrix on the backend device.

        Direction-independent, so ``directions`` is accepted and ignored, and
        the return is the mandated ``(1, 2, 2)`` broadcast form.  ``frequency_hz``
        matters only to a table with a frequency axis; ``freq_idx`` is ignored.

        The two complex numbers are computed on the host from Python floats --
        no array value is branched on and no device value is read back -- and
        the block is finiteness-checked before it crosses to the backend, so a
        ``nan`` is attributed to ``G`` rather than found later in the cube.
        """
        row = int(antenna_idx)
        if row < 0 or row >= self._base_gains.shape[0]:
            raise IndexError(
                f"GainJones has gains for {self._base_gains.shape[0]} antenna rows; "
                f"row {row} is out of range."
            )
        gain_0, gain_1 = self.gains_at_time(time_mjd, float(frequency_hz))[row]
        block = np.zeros((1, 2, 2), dtype=np.complex128)
        block[0, 0, 0] = gain_0
        block[0, 1, 1] = gain_1
        require_finite_jones_block(self.name, block)
        return backend.xp.array(block, dtype=dtype)
