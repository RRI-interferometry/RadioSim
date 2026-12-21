"""The polarization leakage term (D).

``D_p`` carries the cross-coupling between an antenna's two feed chains::

    D_p(nu) = [[ 1,          d_p0(nu) ],
               [ d_p1(nu),   1        ]]

so that the two chain voltages are ``v_0 = e_0 + d_p0 e_1`` and
``v_1 = e_1 + d_p1 e_0``.  ``d_p0`` is the leakage of feed 1's signal into feed
0's chain and ``d_p1`` the converse.  Both are dimensionless and complex;
``|d| ~ 0.01-0.05`` is typical of a well built receiver.

This is the Conway & Kronberg (1969) D-term form that Thompson, Moran & Swenson
(2017, Chapter 4) use, and the matrix a CASA ``Dgen``, ``Dfgen`` or ``DfLLS``
table applies (``[[1, c0], [c1, 1]]``).  The lower-left entry carries no
conjugate and no minus sign.  What a typed ``d`` means is set by
``jones.value_convention``: under ``casa_disk`` the two parameters of such a
CASA table are written here unchanged when ``D`` is used alone or with ``G``
(measured through RadioSim's Measurement Set); CASA's linearised ``D``/``Df``
types, ``D`` combined with ``X``, and AIPS or MIRIAD solutions are not
covered by that statement.  ``docs/user_guide/jones_terms.rst`` gives the
measured mappings.

``D`` sits **correlator-side of ``C``**, so it is defined per feed *index* 0/1 in the antenna's own
receptor basis and not per ``x``/``y``.  That placement is a physical claim, not
a convention: leakage is a property of the receiving hardware, which lives in
the receptor's own frame.

It is implemented with one ``d_terms`` field whose three kinds subsume what
used to be three classes:

``explicit``
    complex ``d0`` and ``d1`` per antenna;
``ixr``
    an intrinsic cross-polarization ratio in dB, realized as the Hermitian
    leakage ``d0 = |d| e^{i phi}``, ``d1 = d0^*`` with
    ``|d| = 1 / sqrt(IXR_lin)`` and ``IXR_lin = 10^(IXR_dB/10)``;
``frequency_polynomial``
    ``d(nu)`` as a complex polynomial in normalized frequency, which is what the
    deleted frequency-dependent leakage class was; ``docs/migration_guide.md``
    names it.

There is no separate Mueller class -- a Mueller matrix is a derived 4x4 view of
this same 2x2 Jones -- and no separate frequency-dependent class, because ``D``
is frequency-capable by construction.  Beam squint is a *beam* property and is
routed to the beam subsystem rather than modelled as a direction-dependent
D-term, which would create the second beam pathway, which is not allowed.

The IXR realization, and why it is written this way
---------------------------------------------------
Carozzi & Woan (2011) define the intrinsic cross-polarization ratio of a Jones
matrix from its singular values ``sigma_max >= sigma_min``: with the condition
number ``kappa = sigma_max / sigma_min``,
``IXR = ((kappa + 1)/(kappa - 1))^2``.  It is a property of the antenna's
*whole* 2x2 matrix, invariant under any unitary factor on either side, so a
leakage that is a scaled unitary -- ``d1 = -d0^*``, which is
``sqrt(1 + |d|^2)`` times an SU(2) rotation -- has ``kappa = 1`` and infinite
IXR: it rotates ``(Q, U, V)`` and moves no total power into the cross hands.

``kind: ixr`` therefore builds the Hermitian matrix
``D = [[1, d], [d^*, 1]]``, whose eigenvalues ``1 +- |d|`` are its singular
values.  Then ``kappa = (1 + |d|)/(1 - |d|)``, ``(kappa + 1)/(kappa - 1) =
1/|d|`` and::

    IXR = 1 / |d|^2     exactly, for every phase phi,

so ``|d| = 1/sqrt(IXR_lin)``: ``IXR_dB = -20 log10 |d|``, 20 dB is
``|d| = 0.1`` and 30 dB about ``0.032``.  The phase ``phi`` does not change
the realized IXR; it sets which linear combination of the two feeds leaks.
Because the IXR is an antenna property, an antenna whose two feeds do not both
come from the same ``ixr`` specification is rejected at resolution rather than
given a matrix whose realized IXR differs from the configured one.

What ``D`` does to a visibility
-------------------------------
``V_pq -> D_p V_pq D_q^H`` in native-feed coordinates before ``H``.  In the
matched scalar-beam oracle the homogeneous default-linear receptors use
``C=P`` on both antennas and matching ``linear_xy`` output makes ``H=I2``.  An
unpolarized source then gives a leakage-free cell ``c I2``, and the corrupted
cell is ``c D_p D_q^H``, whose cross hands are exactly

    V_01 = c (d_p0 + d_q1^*),      V_10 = c (d_p1 + d_q0^*)

where ``c=I/2`` in the normalized unit-response case -- the classic
instrumental-polarization result (Thompson, Moran & Swenson 2017, Chapter 4),
here exact rather than first order.  The parallel hands pick up the
second-order ``c (1 + d_p0 d_q0^*)`` and ``c (1 + d_p1 d_q1^*)``.  For an
``ixr`` array (every antenna the same Hermitian ``D``) that is
``V_01 / V_00 = 2 d / (1 + |d|^2)``.

References
----------
Conway & Kronberg (1969), MNRAS 142, 11 -- the ``v = e + d e_other`` D-term form.
Thompson, Moran & Swenson (2017), *Interferometry and Synthesis in Radio
Astronomy*, 3rd ed., Chapter 4 -- instrumental polarization and the
cross-hand response ``(d_p + d_q^*) I``.
Hamaker, Bregman & Sault (1996), A&AS 117, 137 -- the Jones-matrix measurement
equation the ``D`` factor sits in.
Smirnov (2011), A&A 527, A106 (Paper I), Section 6.4.
CASA 6.7.6 ``Dgen``/``Dfgen``/``DfLLS`` and ``D``/``Df`` tables, measured
against this term (``docs/user_guide/jones_terms.rst``).
Carozzi & Woan (2011), "A fundamental figure of merit for radio
polarimeters", IEEE Trans. Antennas Propag. 59, 2058 -- the IXR.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
from typing_extensions import override

from radiosim.core.jones.base import JonesTerm
from radiosim.core.jones_errors import require_finite_jones_block

if TYPE_CHECKING:
    from radiosim.core.jones.directions import DirectionBatch

__all__ = [
    "LeakageCoefficient",
    "PolarizationLeakageJones",
    "leakage_from_ixr_db",
    "leakage_pair_from_ixr_db",
]


@dataclass(frozen=True, slots=True)
class LeakageCoefficient:
    """One feed's resolved leakage ``d(nu)``, as a polynomial in normalized ``nu``.

    All three configured kinds resolve to this one shape.  ``explicit`` and
    ``ixr`` produce a single coefficient -- a frequency-flat ``d`` -- and
    ``frequency_polynomial`` produces as many as were written.  Collapsing the
    three to one evaluation path is what lets the term, the flags, the
    provenance snapshot and the invariant sweep treat them identically instead
    of branching on a kind at every call.

    Parameters
    ----------
    coefficients
        Complex coefficients ``c_k``, lowest order first, of
        ``d(nu) = sum_k c_k x^k`` with ``x = (nu - nu_ref) / nu_scale``.
    reference_frequency_hz, scale_frequency_hz
        The resolved ``nu_ref`` and ``nu_scale``.  Both are resolved values, not
        optional inputs: the channel-centre midpoint and half-span defaults are
        applied once, at resolution, so this class has no notion of
        "unspecified".  They
        are irrelevant for a single coefficient and default to a normalization
        that is exactly the identity on ``nu``.
    """

    coefficients: tuple[complex, ...]
    reference_frequency_hz: float = 0.0
    scale_frequency_hz: float = 1.0

    def __post_init__(self) -> None:
        if not self.coefficients:
            raise ValueError("LeakageCoefficient needs at least one coefficient")
        if not all(np.isfinite(complex(value)) for value in self.coefficients):
            raise ValueError("LeakageCoefficient coefficients must be finite")
        if not self.scale_frequency_hz > 0.0:
            raise ValueError("LeakageCoefficient scale_frequency_hz must be positive")

    @property
    def is_zero(self) -> bool:
        """``True`` when ``d(nu) = 0`` at every frequency."""
        return all(value == 0.0 for value in self.coefficients)

    @property
    def is_frequency_dependent(self) -> bool:
        """``True`` when any coefficient beyond the constant term is non-zero."""
        return any(value != 0.0 for value in self.coefficients[1:])

    def evaluate(self, frequencies_hz: Any) -> npt.NDArray[np.complex128]:
        """Return ``d(nu)`` for an array of frequencies, in ``complex128``."""
        normalized = (
            np.asarray(frequencies_hz, dtype=np.float64) - self.reference_frequency_hz
        ) / self.scale_frequency_hz
        # Horner from the highest order down: one multiply-add per coefficient,
        # and the same association order every run, so the result is
        # reproducible bit for bit.
        value = np.full(normalized.shape, self.coefficients[-1], dtype=np.complex128)
        for coefficient in reversed(self.coefficients[:-1]):
            value = value * normalized + coefficient
        return value

    def at(self, frequency_hz: float) -> complex:
        """Return ``d(nu)`` at one frequency, as a Python ``complex``."""
        if len(self.coefficients) == 1:
            return self.coefficients[0]
        return complex(self.evaluate(np.asarray([float(frequency_hz)]))[0])

    def snapshot(self) -> dict[str, Any]:
        """Return a fresh JSON-safe record of this coefficient, for provenance."""
        return {
            "coefficients": [
                [float(value.real), float(value.imag)] for value in self.coefficients
            ],
            "reference_frequency_hz": float(self.reference_frequency_hz),
            "scale_frequency_hz": float(self.scale_frequency_hz),
        }


def leakage_from_ixr_db(ixr_db: float, phase_rad: float = 0.0) -> complex:
    """Return feed 0's ``d = |d| exp(i phi)`` for an intrinsic cross-polarization ratio.

    ``|d| = 1 / sqrt(10^(IXR_dB/10))``, equivalently ``IXR_dB = -20 log10 |d|``.
    This is only the *feed 0* value: the antenna's realized IXR equals
    ``ixr_db`` because feed 1 carries the conjugate, which makes ``D``
    Hermitian -- use :func:`leakage_pair_from_ixr_db` for the pair.  See the
    module docstring for the derivation from Carozzi & Woan (2011).
    """
    magnitude = 10.0 ** (-float(ixr_db) / 20.0)
    return complex(
        magnitude * np.cos(float(phase_rad)), magnitude * np.sin(float(phase_rad))
    )


def leakage_pair_from_ixr_db(
    ixr_db: float, phase_rad: float = 0.0
) -> tuple[complex, complex]:
    """Return the ``(d0, d1)`` pair whose ``D`` has exactly the requested IXR.

    ``d0 = |d| exp(i phi)`` and ``d1 = d0^*``, so ``D = [[1, d], [d^*, 1]]`` is
    Hermitian with singular values ``1 +- |d|`` and Carozzi & Woan IXR
    ``1/|d|^2 = 10^(IXR_dB/10)`` for every ``phi``.  The single conversion both
    the resolution step and the documentation quote.
    """
    feed_0 = leakage_from_ixr_db(ixr_db, phase_rad)
    return feed_0, feed_0.conjugate()


class PolarizationLeakageJones(JonesTerm):
    """Polarization leakage D-terms ``D``.

    Constructed only by
    :func:`~radiosim.core.jones_terms.resolve_jones_terms`, from a validated
    ``jones.D`` block: the term never parses configuration and never chooses a
    default, so there is exactly one place a leakage value can come from.

    Parameters
    ----------
    d_terms : tuple of tuple of LeakageCoefficient
        One ``(feed 0, feed 1)`` pair per solver antenna row, in row order.
    """

    def __init__(
        self,
        *,
        d_terms: tuple[tuple[LeakageCoefficient, LeakageCoefficient], ...],
    ) -> None:
        if not d_terms:
            raise ValueError("PolarizationLeakageJones needs at least one antenna row")
        for pair in d_terms:
            if len(pair) != 2 or any(
                type(item) is not LeakageCoefficient for item in pair
            ):
                raise TypeError(
                    "PolarizationLeakageJones d_terms must be one (feed 0, feed 1) "
                    "pair of LeakageCoefficient per antenna row"
                )
        self._d_terms = tuple((pair[0], pair[1]) for pair in d_terms)
        self._all_coefficients = tuple(
            coefficient for pair in self._d_terms for coefficient in pair
        )

    @property
    @override
    def name(self) -> str:
        return "D"

    @property
    @override
    def term_status(self) -> str:
        """``"implemented"``: ``D`` carries the exact mathematics."""
        return "implemented"

    @property
    @override
    def is_direction_dependent(self) -> bool:
        """``False``: receiver cross-coupling is the same for every direction.

        A leakage that varied across the beam is *beam squint*, which belongs to
        the beam subsystem; modelling it here would create a second
        beam pathway.
        """
        return False

    @property
    @override
    def is_time_dependent(self) -> bool:
        """``False``: RadioSim models leakage as a static receiver property."""
        return False

    @property
    @override
    def is_frequency_dependent(self) -> bool:
        """``True`` only when some resolved ``d(nu)`` actually varies.

        Asked of the resolved coefficients rather than of the configured kind, so
        a ``frequency_polynomial`` written with a single constant coefficient is
        correctly reported as flat.
        """
        return any(
            coefficient.is_frequency_dependent for coefficient in self._all_coefficients
        )

    def _is_zero(self) -> bool:
        return all(coefficient.is_zero for coefficient in self._all_coefficients)

    @override
    def is_diagonal(self) -> bool:
        """``True`` only for a zero leakage, which is exactly ``I2``.

        Computed from the resolved numbers rather than hard-coded ``False``: a
        hard-coded flag is a vacuous claim, and
        the zero case really is diagonal.  R7 makes it unreachable from a
        document, so in practice this is ``False``.
        """
        return self._is_zero()

    @override
    def is_scalar(self) -> bool:
        """``True`` only for a zero leakage; see :meth:`is_diagonal`."""
        return self._is_zero()

    @override
    def is_unitary(self) -> bool:
        """``True`` only for a zero leakage.

        ``D`` is non-unitary for any non-zero ``d``:
        ``D D^H = [[1 + |d_0|^2, d_0 + d_1^*], [d_1 + d_0^*, 1 + |d_1|^2]]``,
        which is ``I2`` only when both vanish.  (It is a *scaled* unitary when
        ``d_1 = -d_0^*``; that special case has infinite IXR and moves no power
        between the chains, which is why ``kind: ixr`` never produces it.)
        """
        return self._is_zero()

    def is_identity(self) -> bool:
        """``True`` when this term is exactly ``I2`` at every frequency.

        The rejection R7 asks this of the *resolved numbers* and never of the
        configuration text, so that an explicit zero, an all-zero polynomial and
        an omitted field are all caught as the same no-op.
        """
        return self._is_zero()

    def d_terms_at_frequency(self, frequency_hz: float) -> npt.NDArray[np.complex128]:
        """Return the ``(n_antenna_rows, 2)`` complex leakages at one frequency.

        Public because it is the closed form the invariant tests compare against,
        and because a caller inspecting a resolved leakage should not have to
        build a Jones block to read it.
        """
        values = np.empty((len(self._d_terms), 2), dtype=np.complex128)
        for row, pair in enumerate(self._d_terms):
            for feed, coefficient in enumerate(pair):
                values[row, feed] = coefficient.at(frequency_hz)
        return values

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
        """Return this antenna's ``(1, 2, 2)`` leakage matrix on the device.

        Direction- and time-independent, so ``directions``, ``time_mjd`` and
        ``time_idx`` are accepted and ignored, and the return is the mandated
        ``(1, 2, 2)`` broadcast form.  The lookup is keyed on
        ``frequency_hz``, the physical value, rather than on ``freq_idx``: a term
        that trusted the index would silently return the wrong channel if it were
        ever evaluated against a different grid.
        """
        row = int(antenna_idx)
        if row < 0 or row >= len(self._d_terms):
            raise IndexError(
                f"PolarizationLeakageJones has leakages for {len(self._d_terms)} "
                f"antenna rows; row {row} is out of range."
            )
        feed_0, feed_1 = self._d_terms[row]
        block = np.zeros((1, 2, 2), dtype=np.complex128)
        block[0, 0, 0] = 1.0
        block[0, 1, 1] = 1.0
        block[0, 0, 1] = feed_0.at(frequency_hz)
        block[0, 1, 0] = feed_1.at(frequency_hz)
        require_finite_jones_block(self.name, block)
        return backend.xp.array(block, dtype=dtype)
