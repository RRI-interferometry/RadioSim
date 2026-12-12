"""Baseline-dependent Jones terms (closure errors, smearing).

Some RIME terms are baseline-dependent (not per-antenna) and cannot be
represented as per-antenna Jones matrices. These are:

- ``M_pq``: per-baseline multiplicative closure errors
- ``Q_spq``: time and bandwidth smearing decorrelation factors

They apply to visibilities by Hadamard (element-wise) multiplication rather than
through the matrix chain, which is why they descend from
:class:`JonesBaselineTerm` and not from
:class:`~radiosim.core.jones.base.JonesTerm`, and why
:meth:`~radiosim.core.jones.chain.JonesChain.add_term` rejects them by type.

The two attachment points
-------------------------
Both already exist in the compiled kernel's signature, which is why this needs
no kernel redesign:

===========  ==============  ===================================================
Term         Factor shape    Where it attaches
===========  ==============  ===================================================
``Q``        ``(B, n_dir)``  multiplied into the kernel's ``envelope`` argument,
                             beside the Gaussian morphology envelope
``M``        ``(B, 2, 2)``   multiplied elementwise into the kernel's
                             ``(B, 2, 2)`` return, before the output cast
===========  ==============  ===================================================

Which of the two a term uses is *declared*, by :attr:`hadamard_target`, rather
than inferred: a solver has to dispatch on something, and inferring it from
``is_direction_dependent`` would turn a statement about physics into the wiring.
:func:`evaluate_baseline_factors` is the one place either factor is computed, so
that a baseline term cannot reach the point solver and silently not the diffuse
one -- the same reason as for ``evaluate_antenna_jones``.

References
----------
Bridle & Schwab (1999), in *Synthesis Imaging in Radio Astronomy II*, ASP Conf.
Ser. 180, 371 -- the time and bandwidth smearing expressions ``Q`` implements.
Thompson, Moran & Swenson (2017), 3rd ed., Sections 6.4 and 10.3-10.4 -- the
smearing envelopes and the closure relations, which ``M`` breaks and every
per-antenna term preserves.
Smirnov (2011), A&A 527, A106, Sections 1.6 and 7 -- baseline-dependent errors
as the residual that closure quantities cannot absorb.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import numpy.typing as npt

from radiosim.core.jones_errors import JonesEvaluationError

if TYPE_CHECKING:
    from radiosim.core.jones.directions import DirectionBatch
    from radiosim.core.jones.ionosphere import IonosphereJones
    from radiosim.core.jones.troposphere import TroposphereJones

__all__ = [
    "BASELINE_FACTOR_TARGETS",
    "BaselineFactors",
    "BaselineMultiplicativeJones",
    "JonesBaselineTerm",
    "NonGeometricDelays",
    "SmearingFactorJones",
    "apparent_sky_motion_enu",
    "evaluate_baseline_factors",
]

_SPEED_OF_LIGHT_M_S = 299_792_458.0
_ASTRONOMICAL_UNIT_M = 149_597_870_700.0
#: Steps (s) of the two central differences combined by Richardson
#: extrapolation; the truncation left is ``O((omega h)^4)``, below 1e-17.
_MOTION_STEPS_S = (1.0, 2.0)


def apparent_sky_motion_enu(
    sample_times_mjd: Any,
    *,
    longitude_rad: float,
    latitude_rad: float,
    height_m: float,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """How apparent directions move in a site's ENU frame, per sample.

    Returns ``(omega, beta_dot)``, each ``(T, 3)`` in ENU (East, North, Up):

    * ``omega`` (rad/s) is the angular velocity of the GCRS-to-ENU rotation
      ``M(t)``, read from ``dM/dt M^T``. ``M`` is ERFA's IAU 2006/2000A
      celestial-to-terrestrial matrix (``c2t06a``: frame bias, precession,
      nutation, the Earth rotation angle and polar motion) followed by the
      site's geodetic ENU basis, so ``omega`` turns about the CIP at the
      Earth-rotation-angle rate and carries the precession-nutation rate.
    * ``beta_dot`` (1/s) is ``M d(beta)/dt``, where ``beta`` is the observer's
      barycentric velocity over ``c`` in GCRS (Earth from ``epv00`` plus the
      site's geocentric velocity), the velocity aberration uses.

    A direction ``s`` then moves as ``ds/dt = omega x s + beta_dot -
    (beta_dot . s) s`` (first order in ``beta``). Both are taken by central
    differences of 1 s and 2 s combined by Richardson extrapolation, under the
    pinned IERS table, so they follow the transform the solvers use for the
    directions themselves (Astropy ``AltAz``, pressure 0).
    """
    from importlib import import_module

    from radiosim.core.iers import pinned_earth_orientation

    # Untyped libraries, held as ``Any`` (the repository's pattern for them).
    erfa: Any = import_module("erfa")
    u: Any = import_module("astropy.units")
    coordinates: Any = import_module("astropy.coordinates")
    time_module: Any = import_module("astropy.time")
    iers: Any = import_module("astropy.utils.iers")
    EarthLocation: Any = coordinates.EarthLocation
    Time: Any = time_module.Time
    TimeDelta: Any = time_module.TimeDelta

    times = np.asarray(sample_times_mjd, dtype=np.float64).reshape(-1)
    sin_lon, cos_lon = math.sin(longitude_rad), math.cos(longitude_rad)
    sin_lat, cos_lat = math.sin(latitude_rad), math.cos(latitude_rad)
    itrs_to_enu = np.array(
        [
            [-sin_lon, cos_lon, 0.0],
            [-sin_lat * cos_lon, -sin_lat * sin_lon, cos_lat],
            [cos_lat * cos_lon, cos_lat * sin_lon, sin_lat],
        ]
    )
    location = EarthLocation.from_geodetic(
        longitude_rad * u.rad, latitude_rad * u.rad, height_m * u.m
    )
    h1, h2 = _MOTION_STEPS_S
    offsets = np.array([-h2, -h1, 0.0, h1, h2])
    with pinned_earth_orientation():
        centre = Time(times, format="mjd", scale="utc")
        grid = centre[:, None] + TimeDelta(offsets[None, :], format="sec")
        tt, ut1, tdb = grid.tt, grid.ut1, grid.tdb
        xp, yp = iers.earth_orientation_table.get().pm_xy(grid)
        gcrs_to_itrs = erfa.c2t06a(
            tt.jd1, tt.jd2, ut1.jd1, ut1.jd2, xp.to_value(u.rad), yp.to_value(u.rad)
        )
        _, earth_bary = erfa.epv00(tdb.jd1, tdb.jd2)
        _, site_velocity = location.get_gcrs_posvel(grid)
    gcrs_to_enu = np.einsum("ij,tojk->toik", itrs_to_enu, gcrs_to_itrs)
    beta = (
        np.asarray(earth_bary["v"]) * (_ASTRONOMICAL_UNIT_M / 86_400.0)
        + np.moveaxis(site_velocity.xyz.to_value(u.m / u.s), 0, -1)
    ) / _SPEED_OF_LIGHT_M_S

    def derivative(values: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        near = (values[:, 3] - values[:, 1]) / (2.0 * h1)
        far = (values[:, 4] - values[:, 0]) / (2.0 * h2)
        return (4.0 * near - far) / 3.0

    rotation = gcrs_to_enu[:, 2]
    generator = np.einsum("tij,tkj->tik", derivative(gcrs_to_enu), rotation)
    skew = 0.5 * (generator - np.swapaxes(generator, 1, 2))
    omega = np.stack([skew[:, 2, 1], skew[:, 0, 2], skew[:, 1, 0]], axis=-1)
    beta_dot = np.einsum("tij,tj->ti", rotation, derivative(beta))
    return omega.astype(np.float64), beta_dot.astype(np.float64)


def _direction_rate(
    east: Any,
    north: Any,
    up: Any,
    omega: Sequence[float],
    beta_dot: Sequence[float],
) -> tuple[Any, Any, Any]:
    """``ds/dt = omega x s + beta_dot - (beta_dot . s) s`` for ``s = (l, m, n)``."""
    wx, wy, wz = (float(value) for value in omega)
    bx, by, bz = (float(value) for value in beta_dot)
    along = bx * east + by * north + bz * up
    return (
        wy * up - wz * north + bx - along * east,
        wz * east - wx * up + by - along * north,
        wx * north - wy * east + bz - along * up,
    )


#: The two points a baseline factor may attach to, and the only two values
#: :attr:`JonesBaselineTerm.hadamard_target` may take.
BASELINE_FACTOR_TARGETS: tuple[str, ...] = ("envelope", "correlation")


class JonesBaselineTerm(ABC):
    """Abstract base for per-BASELINE (not per-antenna) RIME terms.

    These terms cannot be added to JonesChain (which expects per-antenna terms,
    and rejects these by type). They apply to visibilities directly via
    element-wise multiplication:

        V_pq_corrected = M_pq ⊙ V_pq_original

    where ⊙ denotes Hadamard (element-wise) product.

    This is a separate abstraction from JonesTerm because baseline-dependent
    effects fundamentally differ from antenna effects.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Short name identifier (e.g., 'M', 'Q')."""

    @property
    @abstractmethod
    def is_direction_dependent(self) -> bool:
        """True if effect varies across the sky (DDE)."""

    @property
    @abstractmethod
    def hadamard_target(self) -> Literal["envelope", "correlation"]:
        """Which of the two attachment points this term's factor belongs to.

        ``"envelope"`` for a real ``(B, n_dir)`` scalar attenuation, which the
        solver multiplies into the compiled kernel's ``envelope`` argument;
        ``"correlation"`` for a complex ``(B, 2, 2)`` factor, which it multiplies
        elementwise into the kernel's output.

        Abstract, so a new baseline term cannot omit it and be quietly applied
        in the wrong place.
        """

    @property
    @abstractmethod
    def term_status(self) -> str:
        """``"implemented"`` once this term's physics exists.

        The baseline-path counterpart of
        :attr:`~radiosim.core.jones.base.JonesTerm.term_status`, but abstract:
        no class inherited the ``"planned"`` default this property used to
        carry, so a new baseline term must state its status itself.  Both
        ``M`` and ``Q`` declare ``"implemented"``.
        """

    @abstractmethod
    def compute_baseline_factor(
        self,
        *,
        baseline_pairs: Sequence[tuple[int, int]],
        baseline_uvw_wavelengths: Any,
        directions: DirectionBatch,
        frequency_hz: float,
        freq_idx: int,
        time_mjd: float,
        time_idx: int,
        backend: Any,
        dtype: Any,
    ) -> Any:
        """Return this term's Hadamard factor for every selected baseline.

        The baseline-path counterpart of
        :meth:`~radiosim.core.jones.base.JonesTerm.compute_jones_batch`, batched
        over both baselines and directions for the same reason:
        ``Q``'s factor is
        direction-dependent, and one Python call per direction cannot carry a
        HEALPix pixel batch.

        Parameters
        ----------
        baseline_pairs : sequence of (int, int)
            The selected baselines as ordered antenna **numbers**, in
            selected-baseline order -- the order of the returned leading axis.
            Numbers rather than rows, because ``M`` is configured by antenna
            number and matching the configuration to the wrong pair is exactly
            the defect this argument exists to prevent.
        baseline_uvw_wavelengths : array
            ``(B, 3)`` baseline vectors in wavelengths at ``frequency_hz``,
            already in the backend's array domain -- the same array the
            geometric phase is computed from.
        directions : DirectionBatch
            Every direction for this ``(time, frequency)`` step.
        frequency_hz, time_mjd : float
            Physical frequency and time.
        freq_idx, time_idx : int
            The corresponding grid indices.  A term that reads a per-channel or
            per-sample resolved quantity indexes it with these, and checks the
            physical value against the grid it was resolved with.
        backend : ArrayBackend
            The backend to compute through.
        dtype : dtype
            The dtype the factor must be returned in: the resolved **real**
            dtype for an ``"envelope"`` term and the resolved **complex** dtype
            for a ``"correlation"`` one.  Passed in and never chosen by the term.

        Returns
        -------
        array
            ``(B, n_dir)`` real for an ``"envelope"`` term, or ``(B, 2, 2)``
            complex for a ``"correlation"`` one, to be applied elementwise --
            never composed into the matrix chain.

        Notes
        -----
        ``@abstractmethod``: ``M`` and ``Q`` both implement it, so the contract is
        enforced at construction.
        """


@dataclass(frozen=True, slots=True)
class BaselineFactors:
    """The two Hadamard factors for one ``(time, frequency)`` step.

    Each is ``None`` when no configured term declares that target, which lets a
    solver skip optional baseline-factor multiplication when the run configured
    no baseline term at all.
    """

    envelope: Any = None
    correlation: Any = None

    @property
    def is_empty(self) -> bool:
        return self.envelope is None and self.correlation is None


def _require_envelope_factor(
    name: str,
    factor: Any,
    *,
    n_baselines: int,
    n_dir: int,
) -> Any:
    """Return ``factor`` after checking it is the kernel's ``envelope`` shape.

    Shape only, deliberately, and not the full ``isfinite().all()`` that
    :func:`~radiosim.core.jones_errors.require_finite_jones_block` runs on a
    Jones block.  The difference is where the array lives: every ``JonesTerm``
    builds its matrices on the host and hands them across once, so that
    reduction is free, while a baseline factor is computed *through the backend*
    over device-resident baseline coordinates, and reducing it here would force
    a device synchronization inside the frequency loop for every step of every
    run.  Both terms validate their inputs at construction instead, where the
    check runs once and on the host, and neither can produce a non-finite value
    from finite inputs.
    """
    shape = getattr(factor, "shape", None)
    if shape != (n_baselines, n_dir):
        raise JonesEvaluationError(
            f"baseline term {name!r} returned an envelope factor of shape "
            f"{shape}; an 'envelope' target must return (n_baselines, n_dir) = "
            f"{(n_baselines, n_dir)}."
        )
    return factor


def _require_correlation_factor(name: str, factor: Any, *, n_baselines: int) -> Any:
    """Return ``factor`` after checking it is the kernel's output shape."""
    shape = getattr(factor, "shape", None)
    if shape != (n_baselines, 2, 2):
        raise JonesEvaluationError(
            f"baseline term {name!r} returned a correlation factor of shape "
            f"{shape}; a 'correlation' target must return (n_baselines, 2, 2) = "
            f"{(n_baselines, 2, 2)}."
        )
    return factor


def evaluate_baseline_factors(
    terms: Sequence[JonesBaselineTerm],
    *,
    baseline_pairs: Sequence[tuple[int, int]],
    baseline_uvw_wavelengths: Any,
    directions: DirectionBatch,
    frequency_hz: float,
    freq_idx: int,
    time_mjd: float,
    time_idx: int,
    backend: Any,
    real_dtype: Any,
    complex_dtype: Any,
    phase_center_enu: Any = None,
) -> BaselineFactors:
    """Evaluate every baseline term for one ``(time, frequency)`` step.

    The one place either Hadamard factor is computed, for the same reason as
    :func:`~radiosim.core.jones.evaluate.evaluate_antenna_jones`: two
    solvers with two copies of this could disagree -- a term
    that corrupts point sources and silently leaves the diffuse sky clean.

    Parameters
    ----------
    terms : sequence of JonesBaselineTerm
        The resolved inventory's ``baseline_terms``, in canonical order.  An
        empty sequence returns an empty :class:`BaselineFactors` without
        touching the backend.
    real_dtype, complex_dtype : dtype
        The resolved dtypes handed to an ``"envelope"`` and a ``"correlation"``
        term respectively.
    phase_center_enu : sequence of three floats, optional
        A tracked phase centre's ENU unit vector at this step, handed to
        :class:`SmearingFactorJones` (whose residual delay and fringe rate are
        measured from it) and to no other term.  ``None`` is zenith drift.

    Returns
    -------
    BaselineFactors
        The product of all envelope factors and the product of all correlation
        factors, each ``None`` when no term declares that target.  Products are
        formed in term order, so the floating-point result is reproducible.
    """
    envelope: Any = None
    correlation: Any = None
    n_baselines = len(baseline_pairs)
    for term in terms:
        target = term.hadamard_target
        if target not in BASELINE_FACTOR_TARGETS:
            raise JonesEvaluationError(
                f"baseline term {term.name!r} declares hadamard_target "
                f"{target!r}, which is not one of {BASELINE_FACTOR_TARGETS}."
            )
        tracked: dict[str, Any] = (
            {"phase_center_enu": phase_center_enu}
            if phase_center_enu is not None and isinstance(term, SmearingFactorJones)
            else {}
        )
        factor = term.compute_baseline_factor(
            **tracked,
            baseline_pairs=tuple(baseline_pairs),
            baseline_uvw_wavelengths=baseline_uvw_wavelengths,
            directions=directions,
            frequency_hz=frequency_hz,
            freq_idx=freq_idx,
            time_mjd=time_mjd,
            time_idx=time_idx,
            backend=backend,
            dtype=real_dtype if target == "envelope" else complex_dtype,
        )
        if target == "envelope":
            factor = _require_envelope_factor(
                term.name,
                factor,
                n_baselines=n_baselines,
                n_dir=directions.n_dir,
            )
            envelope = factor if envelope is None else envelope * factor
        else:
            factor = _require_correlation_factor(
                term.name, factor, n_baselines=n_baselines
            )
            correlation = factor if correlation is None else correlation * factor
    return BaselineFactors(envelope=envelope, correlation=correlation)


def _read_only_array(name: str, values: Any, dtype: Any) -> npt.NDArray[Any]:
    """Return one owned, finite, read-only array of ``dtype``."""
    array = np.array(values, dtype=dtype, copy=True, order="C")
    if not bool(np.all(np.isfinite(array))):
        raise ValueError(f"{name} must be finite")
    array.setflags(write=False)
    return array


class BaselineMultiplicativeJones(JonesBaselineTerm):
    """Per-baseline multiplicative closure error ``M_pq``.

    ``V_pq -> M_pq (*) V_pq``: one complex ``2x2`` of multiplicative errors per
    baseline, applied by Hadamard product to the contracted correlation matrix.

    ``M`` is the one term in this package that is **not** expressible as any
    product of per-antenna Jones matrices, and that is its defining property
    rather than a limitation.  Every antenna-based term -- a gain, a bandpass, a
    leakage -- cancels identically in the closure phase of a triangle, because
    each antenna appears once conjugated and once not; a per-baseline factor does
    not, so it changes the closure phase by ``arg(M_01) + arg(M_12) - arg(M_02)``
    and no set of antenna gains can reproduce it.  That is what separates
    matrix-chain terms from baseline-dependent Hadamard terms.

    Constructed only by
    :func:`~radiosim.core.jones_terms.resolve_jones_terms`, from a validated
    ``jones.M`` block resolved against the run's own baseline selection: a
    ``per_baseline`` entry naming a pair the selection does not contain is
    rejected (R14) rather than ignored.

    Parameters
    ----------
    baseline_pairs : tuple of (int, int)
        The selected baselines as ordered antenna numbers, in selected-baseline
        order.  Retained so that evaluation can refuse a solver whose baselines
        are not the ones this term was resolved against.
    matrices : ndarray
        ``(B, 2, 2)`` complex errors in that same order.  Every entry is a
        multiplicative factor on the correlation of the same name, so the
        neutral matrix is **all ones**: a baseline named by neither an override
        nor an array-wide default carries ``[[1, 1], [1, 1]]``, and a zero
        anywhere nulls that correlation rather than leaving it alone.

    Raises
    ------
    ValueError
        A shape that does not match ``baseline_pairs``, a matrix that is not
        ``2x2``, or a non-finite entry.

    References
    ----------
    Smirnov (2011), A&A 527, A106, Sections 1.6 and 7; Thompson, Moran &
    Swenson (2017), 3rd ed., Section 10.3.
    """

    def __init__(
        self,
        *,
        baseline_pairs: Sequence[tuple[int, int]],
        matrices: Any,
    ) -> None:
        pairs = tuple((int(first), int(second)) for first, second in baseline_pairs)
        if not pairs:
            raise ValueError("baseline_pairs must be nonempty")
        if len(set(pairs)) != len(pairs):
            raise ValueError("baseline_pairs must be unique")
        array = _read_only_array("matrices", matrices, np.complex128)
        if array.shape != (len(pairs), 2, 2):
            raise ValueError(
                f"matrices must have shape {(len(pairs), 2, 2)}, got {array.shape}"
            )
        self._baseline_pairs = pairs
        self._matrices = array

    @property
    def name(self) -> str:
        return "M"

    @property
    def is_direction_dependent(self) -> bool:
        return False

    @property
    def hadamard_target(self) -> Literal["envelope", "correlation"]:
        return "correlation"

    @property
    def term_status(self) -> str:
        return "implemented"

    @property
    def baseline_pairs(self) -> tuple[tuple[int, int], ...]:
        """The ordered antenna-number pairs this term was resolved against."""
        return self._baseline_pairs

    @property
    def matrices(self) -> npt.NDArray[np.complex128]:
        """The resolved ``(B, 2, 2)`` errors, read-only, in selection order."""
        return self._matrices

    def is_identity(self) -> bool:
        """``True`` when every resolved matrix is exactly **ones** (rejection R7).

        Ones, not ``I2``.  The neutral element of a Hadamard product is the
        all-ones matrix; ``I2`` is the neutral element of a *matrix* product, and
        under ``(*)`` it would null both cross-hand correlations rather than
        leave the visibility alone.  Writing the identity here would therefore
        have made the one configuration a user is most likely to copy -- a
        diagonal-looking ``[[1.02, 0], [0, 0.98]]`` -- into a silent
        cross-hand killer that R7 then called "exactly the identity".
        """
        return bool(np.all(self._matrices == 1.0))

    def compute_baseline_factor(
        self,
        *,
        baseline_pairs: Sequence[tuple[int, int]],
        baseline_uvw_wavelengths: Any,
        directions: DirectionBatch,
        frequency_hz: float,
        freq_idx: int,
        time_mjd: float,
        time_idx: int,
        backend: Any,
        dtype: Any,
    ) -> Any:
        """Return the ``(B, 2, 2)`` closure errors, in the caller's dtype.

        Direction-independent: a correlator's per-baseline error does not depend
        on where the array is looking, so the same matrix multiplies the whole
        contracted block rather than each direction's contribution.  That is
        also why it can be applied *after* the sum over directions at all.
        """
        pairs = tuple((int(first), int(second)) for first, second in baseline_pairs)
        if pairs != self._baseline_pairs:
            raise JonesEvaluationError(
                "Jones term 'M' was resolved against baselines "
                f"{self._baseline_pairs} but was evaluated for {pairs}; a "
                "closure error must not be applied to a baseline it was not "
                "configured for."
            )
        return backend.asarray(self._matrices, dtype=dtype)

    def get_config(self) -> dict[str, Any]:
        """Return this term's record, including the resolved errors."""
        return {
            "name": self.name,
            "term_status": self.term_status,
            "is_direction_dependent": self.is_direction_dependent,
            "hadamard_target": self.hadamard_target,
            "baseline_pairs": [list(pair) for pair in self._baseline_pairs],
            "matrices": [
                [[[float(value.real), float(value.imag)] for value in row] for row in m]
                for m in self._matrices
            ],
        }


@dataclass(frozen=True, slots=True, eq=False)
class NonGeometricDelays:
    """The non-geometric delays a run's bandwidth envelope includes.

    ``jones.Q.bandwidth_delay_terms`` resolved: each source is the delay of one
    of the run's own chain terms, so the envelope and the fringe phase cannot
    describe two different delays.  Every source gives one delay per antenna
    (common to both feeds) and possibly per direction, positive for a late
    signal, as in ``exp(-2 pi i nu tau)``.

    Parameters
    ----------
    antenna_numbers : tuple of int
        Antenna numbers in solver row order, to find a baseline's two rows.
    instrumental_delay_s : ndarray or None
        ``(n_antenna_rows,)`` delay of ``Kd``, one per antenna.
    troposphere : TroposphereJones or None
        The run's ``T``: its slant delay.
    ionosphere : IonosphereJones or None
        The run's ``Z``: its group delay ``+k_TEC sTEC / nu^2`` at the channel
        centre.  The curvature of ``1/nu`` across the channel and the Faraday
        rotation are not part of it.
    """

    antenna_numbers: tuple[int, ...]
    instrumental_delay_s: npt.NDArray[np.float64] | None = None
    troposphere: TroposphereJones | None = None
    ionosphere: IonosphereJones | None = None

    def __post_init__(self) -> None:
        if not self.term_names:
            raise ValueError("NonGeometricDelays needs at least one delay source")
        if self.instrumental_delay_s is not None:
            table = _read_only_array(
                "instrumental_delay_s", self.instrumental_delay_s, np.float64
            )
            if table.shape != (len(self.antenna_numbers),):
                raise ValueError("instrumental_delay_s must have one entry per antenna")
            object.__setattr__(self, "instrumental_delay_s", table)

    @property
    def term_names(self) -> tuple[str, ...]:
        """The chain terms whose delays are included, in chain order."""
        sources = (
            ("Kd", self.instrumental_delay_s),
            ("T", self.troposphere),
            ("Z", self.ionosphere),
        )
        return tuple(name for name, source in sources if source is not None)

    def antenna_delay_s(
        self,
        row: int,
        directions: DirectionBatch,
        *,
        frequency_hz: float,
        time_mjd: float,
    ) -> npt.NDArray[np.float64]:
        """Return one antenna's summed delay per direction, ``(n_dir,)``."""
        from radiosim.core.jones.ionosphere import TEC_PHASE_CONSTANT_HZ_PER_TECU

        delay = np.zeros(directions.n_dir, dtype=np.float64)
        if self.instrumental_delay_s is not None:
            delay = delay + float(self.instrumental_delay_s[row])
        if self.troposphere is not None:
            delay = delay + self.troposphere.delay_s(row, directions, time_mjd)
        if self.ionosphere is not None:
            slant_tecu = self.ionosphere.slant_tec_tecu(
                row, directions, time_mjd=time_mjd
            )
            delay = delay + (
                TEC_PHASE_CONSTANT_HZ_PER_TECU * slant_tecu / float(frequency_hz) ** 2
            )
        return delay

    def baseline_delay_s(
        self,
        baseline_pairs: Sequence[tuple[int, int]],
        directions: DirectionBatch,
        *,
        frequency_hz: float,
        time_mjd: float,
    ) -> npt.NDArray[np.float64]:
        """Return ``tau_p - tau_q`` per baseline and direction, ``(B, n_dir)``.

        The difference has the sign of ``J_p ... J_q^H``: it adds to the
        geometric residual delay.  It is exactly zero on an autocorrelation.
        """
        rows = {number: row for row, number in enumerate(self.antenna_numbers)}
        delays: dict[int, npt.NDArray[np.float64]] = {}
        for number in sorted({int(a) for pair in baseline_pairs for a in pair}):
            if number not in rows:
                raise JonesEvaluationError(
                    "Jones term 'Q' was resolved against antennas "
                    f"{self.antenna_numbers} but was evaluated for antenna {number}."
                )
            delays[number] = self.antenna_delay_s(
                rows[number], directions, frequency_hz=frequency_hz, time_mjd=time_mjd
            )
        return np.stack(
            [
                delays[int(first)] - delays[int(second)]
                for first, second in baseline_pairs
            ]
        )


class SmearingFactorJones(JonesBaselineTerm):
    """Time and bandwidth smearing decorrelation ``Q_spq``.

    Two real envelopes, both ``sinc``, multiplied into the kernel's ``envelope``
    argument::

        Q_pqs = sinc(pi dnu tau_res) * sinc(pi dt nu_f)

    with ``sinc(x) = sin(x)/x``, evaluated as ``numpy.sinc``, whose argument is
    already divided by ``pi`` and whose value at zero is exactly ``1``.

    The bandwidth envelope is the top-hat channel average of a phase linear in
    frequency, so it is exact for non-dispersive delays.  The time envelope is
    first-order: it takes the fringe rate at the sample centre as constant over
    the integration.  Only the fringe phase is averaged: the beam, the source
    spectrum and every other term keep their value at the channel and sample
    centre.

    The residual delay
    ------------------
    ``tau_res`` is the delay the correlator has **not** removed, measured from
    the phase centre rather than from the array's reference antenna::

        tau_res = ( u l + v m + w (n - 1) ) / nu

    which is exactly the argument of the kernel's own phase
    (``core/jones/geometric.py``) divided by ``nu``.  Written as ``b.s/c`` -- the
    the naive form -- it would not vanish at the phase centre, and
    the bandwidth envelope would decorrelate a source the correlator is perfectly
    phased to.

    The non-geometric delays
    ------------------------
    ``Kd``, ``X``, ``Rc``, ``T`` and ``Z`` also put a frequency slope on the
    visibility phase.  Whether that slope decorrelates the channel depends on
    what the term stands for: a delay of the signal before it is channelized
    does, a per-channel phase error applied after the correlator does not.
    ``non_geometric_delays`` is that choice.  ``None`` leaves every one of them
    out; otherwise the named terms' delays join the bandwidth envelope::

        tau_res -> tau_res + tau_p(s) - tau_q(s)

    Only a delay common to an antenna's two feeds can be included (``T``, the
    dispersive half of ``Z``, and a ``Kd`` with equal feeds), because this
    factor is one real number per baseline and direction, shared by the four
    correlations.  A cross-hand delay, feeds with different ``Kd`` and the
    reflection of ``Rc`` would need one factor per correlation.  None of these
    delays enters the time envelope.

    The fringe rate
    ---------------
    RadioSim's baselines are constant ENU vectors and its phase centre is the
    fixed zenith, so the whole time dependence of the phase is the motion of
    the apparent direction ``s`` in ENU, and in cycles per second
    ``nu_f = (u, v, w) . ds/dt``. The motion is the one the solvers' own
    directions follow (Astropy ``AltAz`` under the pinned IERS table), from
    :func:`apparent_sky_motion_enu`::

        ds/dt = omega x s + beta_dot - (beta_dot . s) s

    ``omega`` turns about the Celestial Intermediate Pole at the
    Earth-rotation-angle rate, so polar motion is included (the pole sits
    1.6e-6 to 2.2e-6 rad from the geodetic site pole ``(0, cos lat, sin lat)``
    on the three dates measured below), with the precession-nutation rate;
    ``beta_dot`` is the drift of velocity aberration, mostly the site's
    rotation (diurnal aberration, ``|beta| = 1.3e-6`` at the default test
    site). The earlier rigid rotation about the geodetic site pole at a fixed
    ``7.2921150e-5 rad/s`` left out both and missed Astropy's direction rates
    by up to 3.4e-6 of ``omega`` (largest ``|ds/dt|`` error, 376 to 380 sources above
    20 deg altitude at each of 2025-01-01T00:00, 2025-06-15T13:30 and
    2026-03-01T06:00 UTC, latitude -30.72 deg). Light deflection by the Sun is
    not differentiated, and it sets how closely this law meets those rates
    (4th-order central differences of the Astropy directions): 1.8e-10 of
    ``omega`` on the first date, when the Sun is below the horizon; on the
    other two, 6.0e-10 for sources more than 30 deg from the Sun, 1.4e-8 beyond
    5 deg, and 4.9e-7 for the nearest source sampled, 0.8 deg away.

    A tracked phase centre
    ----------------------
    With a tracked centre ``s0(t)`` (``phase_center_enu``) the correlator
    removes ``b.s0`` instead of ``b.z``, so the residual delay is
    ``b.(s - s0) / c`` and, because ``s0`` moves by the same law as any
    apparent direction, the residual fringe rate is ``b.(ds/dt - ds0/dt)``
    with both rates from the expression above. A source at the centre then has
    both envelopes exactly ``1`` on every baseline, which is what tracking
    means.

    Consequences worth stating, because they are asserted rather than assumed:
    both envelopes are ``<= 1``; the bandwidth envelope is
    exactly ``1`` at the phase centre and on a zero-length baseline; the time
    envelope is ``1`` at the phase centre only for a baseline with no East-West
    component, because a drift-scan array's zenith source really does move
    through its own phase centre during an integration; and beyond the first
    sinc zero the exact top-hat average changes sign, which is the real
    behaviour of an average and is not clamped away.

    ``dnu`` and ``dt`` are not parameters of the term
    -------------------------------------------------
    They come from the resolved observation configuration -- the per-channel
    ``ResolvedFrequencyConfig.channel_widths_hz`` and the per-sample
    ``ObservationTimeGrid.integration_time_seconds`` -- because a smearing
    bandwidth that disagreed with the one the same run publishes in its own
    result would be a fabrication.  The term therefore carries
    both grids, indexes them with ``freq_idx``/``time_idx``, and refuses a call
    whose physical frequency or time does not match the grid entry that index
    names.

    Parameters
    ----------
    bandwidth_smearing, time_smearing : bool
        Which envelopes are active.  At least one must be (rejection R16).
    channel_frequencies_hz, channel_widths_hz : ndarray
        ``(F,)`` resolved channel centres and their declared widths.
    integration_time_s, sample_times_mjd : ndarray
        ``(T,)`` resolved integration times and sample centres (UTC MJD).
    longitude_rad, latitude_rad, height_m : float
        The array's geodetic (WGS84) site, for the fringe rate. The motion of
        the sky in its ENU frame is evaluated once per sample here, under the
        pinned IERS table.
    non_geometric_delays : NonGeometricDelays or None
        The chain terms whose delays the bandwidth envelope includes, or
        ``None`` for the geometric delay alone.  Required, with no default.

    Raises
    ------
    ValueError
        Neither envelope enabled, a mismatched or empty grid, a non-positive
        width or integration time, a non-finite value, or non-geometric delays
        without the bandwidth envelope that would read them.

    References
    ----------
    Bridle & Schwab (1999), ASP Conf. Ser. 180, 371; Thompson, Moran & Swenson
    (2017), 3rd ed., Section 6.4.
    """

    def __init__(
        self,
        *,
        bandwidth_smearing: bool,
        time_smearing: bool,
        channel_frequencies_hz: Any,
        channel_widths_hz: Any,
        integration_time_s: Any,
        sample_times_mjd: Any,
        longitude_rad: float,
        latitude_rad: float,
        height_m: float,
        non_geometric_delays: NonGeometricDelays | None,
    ) -> None:
        if type(bandwidth_smearing) is not bool or type(time_smearing) is not bool:
            raise TypeError("bandwidth_smearing and time_smearing must be booleans")
        if not (bandwidth_smearing or time_smearing):
            raise ValueError(
                "SmearingFactorJones requires at least one smearing kind; an "
                "envelope of ones is indistinguishable from no term at all"
            )
        if non_geometric_delays is not None and not bandwidth_smearing:
            raise ValueError(
                "non_geometric_delays enter the bandwidth envelope only; "
                "bandwidth_smearing is False"
            )
        frequencies = _read_only_array(
            "channel_frequencies_hz", channel_frequencies_hz, np.float64
        )
        widths = _read_only_array("channel_widths_hz", channel_widths_hz, np.float64)
        integrations = _read_only_array(
            "integration_time_s", integration_time_s, np.float64
        )
        times = _read_only_array("sample_times_mjd", sample_times_mjd, np.float64)
        for name, array in (
            ("channel_frequencies_hz", frequencies),
            ("channel_widths_hz", widths),
            ("integration_time_s", integrations),
            ("sample_times_mjd", times),
        ):
            if array.ndim != 1 or array.size == 0:
                raise ValueError(f"{name} must be a nonempty one-dimensional array")
        if widths.size != frequencies.size:
            raise ValueError(
                "channel_widths_hz must have one entry per channel frequency"
            )
        if integrations.size != times.size:
            raise ValueError("integration_time_s must have one entry per time sample")
        if not bool(np.all(frequencies > 0.0)):
            raise ValueError("channel_frequencies_hz must be positive")
        if not bool(np.all(widths > 0.0)):
            raise ValueError("channel_widths_hz must be positive")
        if not bool(np.all(integrations > 0.0)):
            raise ValueError("integration_time_s must be positive")
        latitude = float(latitude_rad)
        longitude = float(longitude_rad)
        height = float(height_m)
        if not (
            math.isfinite(latitude)
            and math.isfinite(longitude)
            and math.isfinite(height)
        ):
            raise ValueError("longitude_rad, latitude_rad and height_m must be finite")

        self._bandwidth_smearing = bandwidth_smearing
        self._time_smearing = time_smearing
        self._channel_frequencies_hz = frequencies
        self._channel_widths_hz = widths
        self._integration_time_s = integrations
        self._sample_times_mjd = times
        self._latitude_rad = latitude
        self._longitude_rad = longitude
        self._height_m = height
        self._non_geometric_delays = non_geometric_delays
        self._sky_angular_velocity_enu: npt.NDArray[np.float64] | None = None
        self._aberration_drift_enu: npt.NDArray[np.float64] | None = None
        if time_smearing:
            omega, beta_dot = apparent_sky_motion_enu(
                times,
                longitude_rad=longitude,
                latitude_rad=latitude,
                height_m=height,
            )
            omega.setflags(write=False)
            beta_dot.setflags(write=False)
            self._sky_angular_velocity_enu = omega
            self._aberration_drift_enu = beta_dot

    @property
    def name(self) -> str:
        return "Q"

    @property
    def is_direction_dependent(self) -> bool:
        return True

    @property
    def hadamard_target(self) -> Literal["envelope", "correlation"]:
        return "envelope"

    @property
    def term_status(self) -> str:
        return "implemented"

    @property
    def bandwidth_smearing(self) -> bool:
        return self._bandwidth_smearing

    @property
    def time_smearing(self) -> bool:
        return self._time_smearing

    @property
    def non_geometric_delays(self) -> NonGeometricDelays | None:
        """The delay sources beyond the geometry, or ``None``."""
        return self._non_geometric_delays

    @property
    def channel_frequencies_hz(self) -> npt.NDArray[np.float64]:
        return self._channel_frequencies_hz

    @property
    def channel_widths_hz(self) -> npt.NDArray[np.float64]:
        return self._channel_widths_hz

    @property
    def integration_time_s(self) -> npt.NDArray[np.float64]:
        return self._integration_time_s

    @property
    def latitude_rad(self) -> float:
        return self._latitude_rad

    def _channel_width(self, freq_idx: int, frequency_hz: float) -> float:
        index = int(freq_idx)
        if index < 0 or index >= self._channel_frequencies_hz.size:
            raise JonesEvaluationError(
                f"Jones term 'Q' was resolved against "
                f"{self._channel_frequencies_hz.size} channels; channel index "
                f"{index} is out of range."
            )
        expected = float(self._channel_frequencies_hz[index])
        if abs(float(frequency_hz) - expected) > 1e-6 * expected:
            raise JonesEvaluationError(
                f"Jones term 'Q' was resolved with channel {index} at "
                f"{expected} Hz but was evaluated at {float(frequency_hz)} Hz; "
                "the smearing bandwidth must be the one the run declares for "
                "the channel being computed."
            )
        return float(self._channel_widths_hz[index])

    def _integration(self, time_idx: int, time_mjd: float) -> float:
        index = int(time_idx)
        if index < 0 or index >= self._sample_times_mjd.size:
            raise JonesEvaluationError(
                f"Jones term 'Q' was resolved against "
                f"{self._sample_times_mjd.size} time samples; time index "
                f"{index} is out of range."
            )
        expected = float(self._sample_times_mjd[index])
        # One millisecond, in days: far tighter than any cadence RadioSim
        # supports and far looser than the float64 round trip through Astropy.
        if abs(float(time_mjd) - expected) > 1.2e-8:
            raise JonesEvaluationError(
                f"Jones term 'Q' was resolved with sample {index} at MJD "
                f"{expected} but was evaluated at MJD {float(time_mjd)}; the "
                "smearing integration time must be the one the run declares for "
                "the sample being computed."
            )
        return float(self._integration_time_s[index])

    def compute_baseline_factor(
        self,
        *,
        baseline_pairs: Sequence[tuple[int, int]],
        baseline_uvw_wavelengths: Any,
        directions: DirectionBatch,
        frequency_hz: float,
        freq_idx: int,
        time_mjd: float,
        time_idx: int,
        backend: Any,
        dtype: Any,
        phase_center_enu: Any = None,
    ) -> Any:
        """Return the ``(B, n_dir)`` real smearing envelope.

        ``phase_center_enu`` is a tracked phase centre's ENU unit vector
        ``s0`` at this step, or ``None`` for the fixed zenith; see the class
        docstring for what changes.

        Everything here runs through the backend over the same baseline
        coordinates the geometric phase uses, so the envelope never crosses the
        host boundary and no array value is branched on.  The host-side
        quantities are this channel's width and this sample's integration time,
        Python floats read from the resolved grids, and the non-geometric
        delays, formed on the host in ``float64`` like the chain terms they
        come from and handed across once.
        """
        xp = backend.xp
        uvw = baseline_uvw_wavelengths
        bl_u = uvw[:, 0:1]
        bl_v = uvw[:, 1:2]
        bl_w = uvw[:, 2:3]
        dir_l = backend.asarray(directions.dir_l, dtype=dtype)
        dir_m = backend.asarray(directions.dir_m, dtype=dtype)
        dir_n = backend.asarray(directions.dir_n, dtype=dtype)

        factor: Any = None
        if self._bandwidth_smearing:
            width_hz = self._channel_width(freq_idx, frequency_hz)
            if phase_center_enu is None:
                residual = bl_u * dir_l + bl_v * dir_m + bl_w * (dir_n - 1.0)
            else:
                l0, m0, n0 = (float(value) for value in phase_center_enu)
                residual = (
                    bl_u * (dir_l - l0) + bl_v * (dir_m - m0) + bl_w * (dir_n - n0)
                )
            residual_delay_s = residual / float(frequency_hz)
            if self._non_geometric_delays is not None:
                residual_delay_s = residual_delay_s + backend.asarray(
                    self._non_geometric_delays.baseline_delay_s(
                        baseline_pairs,
                        directions,
                        frequency_hz=float(frequency_hz),
                        time_mjd=float(time_mjd),
                    ),
                    dtype=dtype,
                )
            factor = xp.sinc(width_hz * residual_delay_s)
        if self._time_smearing:
            integration_s = self._integration(time_idx, time_mjd)
            assert self._sky_angular_velocity_enu is not None
            assert self._aberration_drift_enu is not None
            omega = self._sky_angular_velocity_enu[int(time_idx)]
            beta_dot = self._aberration_drift_enu[int(time_idx)]
            rate_e, rate_n, rate_u = _direction_rate(
                dir_l, dir_m, dir_n, omega, beta_dot
            )
            if phase_center_enu is not None:
                # The centre moves by the same law, so the residual rate is
                # that of ``s - s0``.
                l0, m0, n0 = (float(value) for value in phase_center_enu)
                rate0_e, rate0_n, rate0_u = _direction_rate(l0, m0, n0, omega, beta_dot)
                rate_e = rate_e - rate0_e
                rate_n = rate_n - rate0_n
                rate_u = rate_u - rate0_u
            fringe_rate_hz = bl_u * rate_e + bl_v * rate_n + bl_w * rate_u
            time_factor = xp.sinc(integration_s * fringe_rate_hz)
            factor = time_factor if factor is None else factor * time_factor
        return xp.asarray(factor, dtype=dtype)

    def get_config(self) -> dict[str, Any]:
        """Return this term's record, including the grids it smears over."""
        return {
            "name": self.name,
            "term_status": self.term_status,
            "is_direction_dependent": self.is_direction_dependent,
            "hadamard_target": self.hadamard_target,
            "bandwidth_smearing": self._bandwidth_smearing,
            "time_smearing": self._time_smearing,
            "bandwidth_delay_terms": (
                []
                if self._non_geometric_delays is None
                else list(self._non_geometric_delays.term_names)
            ),
            "channel_widths_hz": [float(value) for value in self._channel_widths_hz],
            "integration_time_s": [float(value) for value in self._integration_time_s],
            "longitude_rad": self._longitude_rad,
            "latitude_rad": self._latitude_rad,
            "height_m": self._height_m,
        }
