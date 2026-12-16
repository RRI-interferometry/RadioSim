r"""The scalar baseline transfer ``B_lm`` and its rigid-rotation law.

The reference-phase response is built from *the same* Jones and fringe
factors as the direct RIME,

.. math::

    K^X_{pqfc}(\hat n)=
    \left[J_{p,\theta\phi}(\hat n)P^X_{\theta\phi}
    J^H_{q,\theta\phi}(\hat n)\right]_c
    K_{pq}(\hat n)M_{pq}(\hat n)Q_{pq}(\hat n)H(\hat n),

with the existing geometric phase ``K`` at its established sign, the
baseline closure factor ``M``, ``Q``'s bandwidth smearing, and the
strict horizon factor

.. math::

    H(\hat n)=\mathbf 1[\operatorname{alt}(\hat n)>0].

Equality is excluded, matching both maintained direct solvers: no epsilon, beam
cutoff, or half-weight at the horizon is allowed, and ``H`` is part of the
transfer function rather than an after-the-fact time mask.  Every m-mode cube
therefore has ``C = 4`` in the exact resolved matrix order.

The scalar transfer this module builds is

.. math:: B^I_{pqfc,lm}=\int K^I_{pqfc}\,Y_{lm}\,d\Omega,

with the harmonic placed *unconjugated* against the conjugated sky expansion
``a_lm = integral(I conj(Y_lm) dOmega)``, so ``v = sum_lm B_lm a_lm`` reproduces
``integral(K I dOmega)`` exactly.  The rigid group composition then
gives ``B_lm(alpha) = B_lm(0) exp(+i m alpha)``.

Quadrature note
---------------
A kernel without the horizon is integrated on the **iso-Gauss** grid
(:func:`quadrature_grid`): ``3 * nside`` Gauss-Legendre colatitude rings about
the celestial pole, each carrying ``4 * nside`` uniform azimuths from
``phi = 0``, for exactly the ``12 * nside**2`` nodes the declared
``quadrature_nside`` names.  A uniform-azimuth ring kills every ``m != 0``
response exactly, which an irregular grid does not, and a smooth kernel
converges faster than any power of ``nside``.

A kernel with the strict horizon is integrated on the half sphere above it
(:func:`horizon_quadrature_grid`), with as many nodes.  On the iso-Gauss grid
the horizon would be a great circle tilted by the site's colatitude, crossing
every ring between two latitudes, and the rule would converge only as the nodes
on either side of the step balance: one unpolarized source under a short dipole
at ``lmax`` 16 moved by 0.05 to 0.08 Jy of 0.55 between ``nside`` 8 and 16 there,
and by less than 4e-8 Jy on the half sphere.

:func:`build_scalar_baseline_transfer` builds single transfers about a zenith
pole for tests, where the horizon is the equator of the iso-Gauss grid.  There
``3 * nside`` is even for every supported ``nside``, so no node lands on the
equator and the visible hemisphere carries exactly half the weight.  An
equal-area HEALPix pixel-centre sum cannot do that: its visible-area error is
exactly ``1/(3 * nside)``, because its equatorial ring lies on the horizon.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy as np

from radiosim.core.mmode.frame import strict_horizon_visible
from radiosim.core.mmode.harmonics import (
    field_columns,
    packed_conjugate_harmonics,
    packed_polarized_conjugate_harmonics,
    polarized_packed_block_table,
    scalar_packed_block_table,
)
from radiosim.core.mmode.types import (
    PolarizedPackedCube,
    PolarizedPackedTable,
    ScalarPackedCube,
    ScalarPackedTable,
)

__all__ = [
    "FRINGE_CONVENTION",
    "PolarizedBaselineTransfer",
    "ScalarBaselineTransfer",
    "bridged_stokes_matrices",
    "build_polarized_baseline_transfer",
    "build_scalar_baseline_transfer",
    "horizon_quadrature_grid",
    "quadrature_grid",
    "receptor_component_matrices",
    "receptor_row_indices",
    "resolved_chain_matrices",
    "resolved_receptor_matrices",
    "resolved_reporting_matrices",
]

#: ``K`` is the *existing* geometric phase at its established sign, so
#: the m-mode transfer introduces no second fringe convention.
FRINGE_CONVENTION: Final = "existing_geometric_phase_v1"

#: Every m-mode cube has exactly four correlations.
N_CORRELATIONS: Final = 4

_SPEED_OF_LIGHT_M_PER_S: Final[float] = 299792458.0


def _require_quadrature_nside(nside: int) -> int:
    resolution = int(nside)
    if resolution < 2 or resolution & (resolution - 1):
        raise ValueError("quadrature_nside must be a power of two, at least 2")
    return resolution


def quadrature_grid(nside: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the **iso-Gauss** grid directions and weights.

    A transfer grid of resolution ``nside`` has ``3 * nside`` Gauss-Legendre
    colatitude rings -- the nodes and weights of the ``3 * nside``-point rule in
    ``z = cos(theta)`` on ``[-1, 1]`` -- each carrying ``4 * nside`` uniformly
    spaced azimuths starting at ``phi = 0``, for exactly ``12 * nside**2``
    nodes.  A node's quadrature weight is its Gauss-Legendre weight times
    ``2 * pi / (4 * nside)``.

    ``3 * nside`` is even for every accepted ``nside``, so no node lies on the
    equator, a horizon that coincides with the equator leaves exactly half the
    total weight above it, and the uniform azimuths annihilate every ``m != 0`` mode of an azimuthally constant
    integrand exactly.  Equal-area HEALPix pixel-centre quadrature is rejected
    as a transfer quadrature: its equatorial ring sits *on* the horizon, and its
    visible-area error under the strict ``alt > 0`` factor is exactly
    ``1/(3 * nside)`` -- ``2.08e-2`` at ``nside = 16``.

    Node enumeration is ring-major from the north pole, then ascending azimuth
    index.  Directions are returned as ``(East, North, Up)`` components, which
    are the direction cosines ``(l, m, n)`` the existing geometric phase
    consumes.
    """
    resolution = _require_quadrature_nside(nside)
    ring_count = 3 * resolution
    azimuth_count = 4 * resolution
    nodes, node_weights = np.polynomial.legendre.leggauss(ring_count)
    # ``leggauss`` returns ascending ``z``; the canonical enumeration is
    # ring-major *from the north pole*, so the rings are taken in descending
    # ``z`` -- ascending colatitude.
    descending = np.argsort(-nodes, kind="stable")
    nodes = nodes[descending]
    node_weights = node_weights[descending]
    azimuths = (
        2.0 * math.pi * np.arange(azimuth_count, dtype=np.float64) / azimuth_count
    )
    sin_theta = np.sqrt(np.maximum(0.0, 1.0 - nodes * nodes))
    up = np.repeat(nodes, azimuth_count)
    radial = np.repeat(sin_theta, azimuth_count)
    phi = np.tile(azimuths, ring_count)
    directions = np.stack((radial * np.cos(phi), radial * np.sin(phi), up), axis=-1)
    weights = np.repeat(node_weights, azimuth_count) * (2.0 * math.pi / azimuth_count)
    return directions, weights


def horizon_quadrature_grid(nside: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the directions and weights of the sky above the horizon.

    ``3 * nside`` Gauss-Legendre rings in the elevation sine on ``[0, 1]``, each
    with ``4 * nside`` uniform azimuths: as many nodes as
    :func:`quadrature_grid`, all strictly above the horizon, as terrestrial
    ``(East, North, Up)`` components.

    The strict horizon factor is a step at an edge of this domain, not inside
    it.  The kernel above the horizon is smooth up to that edge, so the rule
    converges faster than any power of the ring count.  On
    :func:`quadrature_grid`, whose rings are circles about the celestial pole,
    the horizon is a tilted great circle that crosses the rings, and the rule
    converges only as fast as the nodes on either side of a step balance.
    """
    resolution = _require_quadrature_nside(nside)
    ring_count = 3 * resolution
    azimuth_count = 4 * resolution
    nodes, node_weights = np.polynomial.legendre.leggauss(ring_count)
    up = np.repeat(0.5 * (nodes + 1.0), azimuth_count)
    radial = np.sqrt((1.0 - up) * (1.0 + up))
    phi = np.tile(
        2.0 * math.pi * np.arange(azimuth_count, dtype=np.float64) / azimuth_count,
        ring_count,
    )
    weights = np.repeat(0.5 * node_weights, azimuth_count) * (
        2.0 * math.pi / azimuth_count
    )
    return np.stack((radial * np.cos(phi), radial * np.sin(phi), up), axis=-1), weights


def _scalar_beam_response(
    directions: np.ndarray, *, beam: str, diameter_m: float, frequency_hz: float
) -> np.ndarray:
    """Return the scalar voltage response ``e`` of one antenna on the grid."""
    if beam == "unit":
        return np.ones(directions.shape[0], dtype=np.complex128)
    if beam == "heterogeneous":
        from radiosim.core.jones.beam.analytic.aperture import (
            airy_voltage_pattern,
            compute_u_beam,
        )

        theta = np.arccos(np.clip(directions[:, 2], -1.0, 1.0))
        u_beam = compute_u_beam(theta, float(diameter_m), float(frequency_hz))
        return np.asarray(airy_voltage_pattern(u_beam), dtype=np.complex128)
    raise ValueError(f"unsupported transfer beam {beam!r}")


@dataclass(frozen=True, slots=True)
class ScalarBaselineTransfer:
    """One baseline's scalar transfer cube and the grid it was built on."""

    table: ScalarPackedTable
    blm: ScalarPackedCube
    quadrature_directions_enu: np.ndarray
    quadrature_weights: np.ndarray
    horizon_mask: np.ndarray
    fringe: np.ndarray
    correlation_labels: tuple[str, str, str, str]
    per_antenna_beam_identities: tuple[str, str]
    baseline_enu_m: tuple[float, float, float]
    frequency_hz: float

    @property
    def fringe_convention(self) -> str:
        """Return the existing geometric-phase convention identifier."""
        return FRINGE_CONVENTION

    def correlation_index(self, label: str) -> int:
        """Return the row-major index of one resolved correlation label."""
        return self.correlation_labels.index(str(label))

    def at_relative_phase(self, relative_phase_rad: float) -> ScalarBaselineTransfer:
        """Return ``B_lm(alpha) = B_lm(0) exp(+i m alpha)``.

        The ``T(alpha) = T(0) R3(alpha)`` makes this exact rather than
        approximate: the whole instrument is rigid in the terrestrial frame and
        the sky rotates by one parameter about the retained polar axis.
        """
        alpha = float(relative_phase_rad)
        values = np.array(self.blm.values, copy=True)
        for row in self.table.block_rows:
            order = int(row["m"])
            start = int(row["value_start"])
            stop = int(row["value_stop"])
            values[:, :, :, start:stop] *= complex(
                math.cos(order * alpha), math.sin(order * alpha)
            )
        return ScalarBaselineTransfer(
            table=self.table,
            blm=ScalarPackedCube(table=self.table, values=values),
            quadrature_directions_enu=self.quadrature_directions_enu,
            quadrature_weights=self.quadrature_weights,
            horizon_mask=self.horizon_mask,
            fringe=self.fringe,
            correlation_labels=self.correlation_labels,
            per_antenna_beam_identities=self.per_antenna_beam_identities,
            baseline_enu_m=self.baseline_enu_m,
            frequency_hz=self.frequency_hz,
        )


def build_scalar_baseline_transfer(
    *,
    beam: str,
    baseline_enu_m: Sequence[float],
    frequency_hz: float,
    lmax: int,
    mmax: int,
    quadrature_nside: int,
    antenna_diameters_m: Sequence[float] = (14.0, 14.0),
    correlation_labels: Sequence[str] = ("XX", "XY", "YX", "YY"),
    table: ScalarPackedTable | None = None,
) -> ScalarBaselineTransfer:
    """Build the Stokes-``I`` scalar transfer ``B_lm`` of one baseline.

    Parameters
    ----------
    beam : str
        ``"unit"`` for the analytic identity response, or ``"heterogeneous"``
        for a per-antenna uniformly illuminated circular aperture.
    baseline_enu_m : sequence of float
        The baseline vector in metres, as ``(East, North, Up)``.
    frequency_hz : float
        The channel frequency.
    lmax, mmax, quadrature_nside : int
        The declared truncation dimensions.
    antenna_diameters_m : sequence of float
        The two antenna diameters, used only by the heterogeneous beam.
    correlation_labels : sequence of str
        The resolved row-major correlation labels; exactly four are required.
    table : ScalarPackedTable, optional
        Reuse an already built block table instead of rebuilding it.

    Returns
    -------
    ScalarBaselineTransfer
        The ``(baseline, frequency, correlation, packed_value)`` cube together
        with the quadrature grid, horizon mask and fringe it was built from.
    """
    from radiosim.backends import get_backend
    from radiosim.core.jones import geometric_phase

    labels = tuple(str(label) for label in correlation_labels)
    if len(labels) != N_CORRELATIONS:
        raise ValueError(
            "an m-mode transfer cube has exactly four correlations; "
            "an omitted cross-hand is a rejection, not a supported subset"
        )
    resolved = (
        table if table is not None else scalar_packed_block_table(lmax=lmax, mmax=mmax)
    )
    directions, weights = quadrature_grid(quadrature_nside)

    # ``H`` is part of the transfer function, equality at the horizon
    # is excluded, and the predicate is the one shared code object the direct
    # oracles invoke -- never a re-derivation of the same formula.
    horizon = strict_horizon_visible(directions[:, 2])

    baseline = np.asarray(baseline_enu_m, dtype=np.float64).reshape(1, 3)
    wavelength = _SPEED_OF_LIGHT_M_PER_S / float(frequency_hz)
    fringe = np.asarray(
        geometric_phase(
            uvw_wavelengths=baseline / wavelength,
            dir_l=directions[:, 0],
            dir_m=directions[:, 1],
            dir_n=directions[:, 2],
            backend=get_backend("numpy"),
        ),
        dtype=np.complex128,
    )

    diameters = tuple(float(value) for value in antenna_diameters_m)
    if len(diameters) != 2:
        raise ValueError("a baseline has exactly two antenna diameters")
    responses = [
        _scalar_beam_response(
            directions, beam=beam, diameter_m=diameter, frequency_hz=frequency_hz
        )
        for diameter in diameters
    ]
    identities = tuple(
        "unit_response_v1"
        if beam == "unit"
        else f"circular_aperture_uniform_illumination_v1:diameter_m={diameter!r}"
        for diameter in diameters
    )

    # ``P^I`` is the Stokes-I coherency ``(1/2) I_2`` (CLAUDE-normative half
    # factor), and both Jones matrices are the scalar response times ``I_2`` in
    # the scalar subset, so only the two parallel hands respond.
    coherency = np.zeros((N_CORRELATIONS, directions.shape[0]), dtype=np.complex128)
    scalar_product = 0.5 * responses[0] * np.conjugate(responses[1])
    coherency[0] = scalar_product
    coherency[3] = scalar_product

    integrand = coherency * fringe[0][None, :] * horizon[None, :].astype(np.float64)

    # ``B_lm = integral(K Y_lm dOmega)``: the harmonic is unconjugated here,
    # against the conjugated sky expansion, so ``sum_lm B_lm a_lm`` reproduces
    # ``integral(K I dOmega)``.
    theta = np.arccos(np.clip(directions[:, 2], -1.0, 1.0))
    phi = np.arctan2(directions[:, 1], directions[:, 0]) % (2.0 * math.pi)
    harmonics = np.conjugate(packed_conjugate_harmonics(resolved, theta, phi))

    packed = np.empty(
        (1, 1, N_CORRELATIONS, resolved.packed_value_count), dtype=np.complex128
    )
    weighted = integrand * weights[None, :]
    for index in range(N_CORRELATIONS):
        packed[0, 0, index] = weighted[index] @ harmonics

    return ScalarBaselineTransfer(
        table=resolved,
        blm=ScalarPackedCube(table=resolved, values=packed),
        quadrature_directions_enu=directions,
        quadrature_weights=weights,
        horizon_mask=horizon,
        fringe=fringe,
        correlation_labels=(labels[0], labels[1], labels[2], labels[3]),
        per_antenna_beam_identities=(identities[0], identities[1]),
        baseline_enu_m=(
            float(baseline[0, 0]),
            float(baseline[0, 1]),
            float(baseline[0, 2]),
        ),
        frequency_hz=float(frequency_hz),
    )


# ---------------------------------------------------------------------------
# Polarized baseline transfer
# ---------------------------------------------------------------------------


#: Shaw's four ``(theta, phi)``-basis brightness component matrices.  ``P^V``
#: carries the *opposite* matrix sign from RadioSim's ``P^V_RS`` in one unchanged
#: ordered basis, which is exactly what the bridge reconciles: after
#: ``D`` the physical IAU ``V`` field has the same sign.
_SHAW_COMPONENTS: Final[dict[str, np.ndarray]] = {
    "I": 0.5 * np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.complex128),
    "Q": 0.5 * np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128),
    "U": 0.5 * np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128),
    "V": 0.5 * np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128),
}


def receptor_row_indices(correlation_labels: Sequence[str]) -> dict[str, int]:
    r"""Return each receptor label's row index in the ``2 x 2`` coherency.

    The four correlations are in the existing row-major receptor-product order
    ``(00, 01, 10, 11)``, so the first label's leading character names receptor
    row ``0`` and the last label's leading character names row ``1``.  Deriving
    the pair from the resolved labels is what lets the same code serve
    ``("XX", "XY", "YX", "YY")`` and ``("RR", "RL", "LR", "LL")`` -- a
    hard-coded ``X``/``Y`` table silently rejects the circular basis the
    accepted receptor contracts support.
    """
    labels = tuple(str(label) for label in correlation_labels)
    if len(labels) != N_CORRELATIONS:
        raise ValueError(
            "an m-mode correlation set has exactly four row-major labels; "
            "an omitted cross-hand is a rejection, not a supported subset"
        )
    first, second = labels[0][0], labels[-1][0]
    if first == second:
        raise ValueError(
            f"correlation labels {labels} do not name two distinct receptors"
        )
    return {first: 0, second: 1}


def bridged_stokes_matrices() -> dict[str, np.ndarray]:
    r"""Return ``D P^X D`` -- Shaw's brightness matrices in the RadioSim basis.

    The bridge is ``J_{\theta\phi} = J_{NE} D`` with
    ``D = diag(-1, 1)``, so the reference-phase response

    .. math::

        K^X=\bigl[J_{p,\theta\phi}P^X_{\theta\phi}J^H_{q,\theta\phi}\bigr]_c

    is exactly ``[J_{p,NE} (D P^X D) J^H_{q,NE}]_c``.  These four matrices are
    therefore the *only* place the Shaw convention enters a kernel built from
    RadioSim ``(North, East)`` Jones matrices, and they are the one shared code
    object both the production kernel and the fixture composition consume.

    ``D`` is its own inverse and its own conjugate transpose, so the bridge is
    applied on both sides of the same matrix rather than as a fitted sign.

    Examples
    --------
    >>> import numpy as np
    >>> bridged = bridged_stokes_matrices()
    >>> bool(np.array_equal(bridged["I"], 0.5 * np.eye(2)))
    True
    >>> bool(np.array_equal(bridged["U"], 0.5 * np.array([[0.0, -1.0], [-1.0, 0.0]])))
    True
    """
    from radiosim.core.polarization import shaw_basis_bridge

    bridge = np.asarray(shaw_basis_bridge(), dtype=np.complex128)
    return {
        name: bridge @ matrix @ bridge.conj().T
        for name, matrix in _SHAW_COMPONENTS.items()
    }


def resolved_receptor_matrices(
    *, receptors: Any, instrument: Any, native_feeds: bool = False
) -> tuple[Any, ...]:
    r"""Return each solver antenna row's constant sky-basis receptor matrix.

    The canonical chain is ``J_p = H_p ... C_p E_p P_p ...``; an antenna's
    ``(North, East)`` Jones matrix is ``J_{p,NE} = M_p E_p(\hat n) B_p(\hat n)``,
    with ``B_p`` the solver's per-direction frame map for a receptor fixed to
    the ground (identity for one that follows the sky) and the **constant**

    .. math:: M_p = H_p C_p .

    Both factors come from the maintained direct-RIME code objects --
    :func:`~radiosim.core.jones.receptor.receptor_matrix` and
    :func:`~radiosim.core.jones.receptor.basis_transform_matrix` -- so a
    receptor, feed-rotation or output-basis change cannot mean one thing to the
    direct solver and another to the m-mode kernel.

    These cells are anchored to the direct RIME's own basis: they are
    constant coefficients acting in the celestial tangent basis of each
    direction.

    Parameters
    ----------
    receptors : ResolvedReceptorSet
        The resolved array-wide receptor inventory and its one ``output_basis``.
    instrument : SolverInstrumentView
        The solver view whose antenna row order indexes the returned tuple.
    native_feeds : bool, optional
        Stop at the native feeds: return ``C_p`` without ``H_p``, for a run
        whose ``Q`` multiplies each product of two native feeds by its own
        channel average (:func:`resolved_reporting_matrices` is then applied
        after that factor).
    """
    from radiosim.core.jones.receptor import basis_transform_matrix, receptor_matrix

    by_number = {
        identifier.number: resolved
        for identifier, resolved in receptors.receptor_by_antenna.items()
    }
    matrices: list[np.ndarray] = []
    for number in instrument.antenna_numbers:
        resolved = by_number[int(number)]
        config = receptor_matrix(resolved.basis, float(resolved.feed_rotation_rad))
        if native_feeds:
            matrices.append(np.asarray(config, dtype=np.complex128))
            continue
        transform = basis_transform_matrix(resolved.basis, receptors.output_basis)
        matrices.append(np.asarray(transform @ config, dtype=np.complex128))
    return tuple(matrices)


def resolved_reporting_matrices(*, receptors: Any, instrument: Any) -> tuple[Any, ...]:
    """Return each antenna row's basis transform ``H_p``, or ``()`` if all are ``I``.

    The matrices of the direct solver's own
    :class:`~radiosim.core.jones.receptor.BasisTransformJones`, the same ones
    :func:`~radiosim.core.visibility.reporting_basis_transform` applies to a
    contracted block of native-feed products.
    """
    from radiosim.core.jones.receptor import BasisTransformJones

    matrices = tuple(
        np.asarray(matrix, dtype=np.complex128)
        for matrix in BasisTransformJones(
            receptors=receptors, instrument=instrument
        ).matrices
    )
    if all(bool(np.all(matrix == np.eye(2))) for matrix in matrices):
        return ()
    return matrices


def resolved_chain_matrices(
    *,
    receptors: Any,
    instrument: Any,
    terms: Sequence[Any],
    frequencies_hz: np.ndarray,
    time_mjd: float,
    native_feeds: bool = False,
) -> tuple[np.ndarray, ...]:
    r"""Return each antenna row's ``H_p (...) C_p`` product at every channel.

    The configured direction-independent chain terms (``G B Rc Kd X D``) sit
    between the basis transform ``H`` and the receptor matrix ``C``, so with any
    of them the constant factor of an antenna depends on the channel:

    .. math:: M_p(\nu) = H_p\,(G B R_c K_d X D)_p(\nu)\,C_p .

    The product is the direct solver's own chain,
    :func:`~radiosim.core.jones.evaluate.evaluate_antenna_jones` over a
    :class:`~radiosim.core.jones.chain.JonesChain` in ``CANONICAL_CHAIN_ORDER``,
    evaluated at the run's first sample.  The caller has refused every term that
    varies with time.

    Parameters
    ----------
    receptors : ResolvedReceptorSet
        The resolved array-wide receptor inventory and its one ``output_basis``.
    instrument : SolverInstrumentView
        The solver view whose antenna row order indexes the returned tuple.
    terms : sequence of JonesTerm
        The configured direction-independent chain terms.
    frequencies_hz : ndarray
        The run's channel centres.
    time_mjd : float
        The run's first sample, UTC Modified Julian Date.
    native_feeds : bool, optional
        Leave ``H`` out, as the direct solver's chain does when ``Q`` smears
        the products of two native feeds differently.

    Returns
    -------
    tuple of ndarray
        One ``(F, 2, 2)`` ``complex128`` array per antenna row.
    """
    from radiosim.backends.numpy_backend import NumPyBackend
    from radiosim.core.jones.chain import JonesChain
    from radiosim.core.jones.directions import DirectionBatch
    from radiosim.core.jones.evaluate import evaluate_antenna_jones
    from radiosim.core.jones.receptor import BasisTransformJones, ReceptorConfigJones
    from radiosim.core.jones_terms import CANONICAL_CHAIN_ORDER

    by_letter: dict[str, Any] = {
        "C": ReceptorConfigJones(receptors=receptors, instrument=instrument),
        **{str(term.name): term for term in terms},
    }
    if not native_feeds:
        by_letter["H"] = BasisTransformJones(receptors=receptors, instrument=instrument)
    if any(by_letter[letter].is_direction_dependent for letter in by_letter):
        raise ValueError("a direction-dependent term has no constant chain matrix")
    backend = NumPyBackend()
    chain = JonesChain(backend)
    for letter in CANONICAL_CHAIN_ORDER:
        if letter in by_letter:
            chain.add_term(by_letter[letter])
    # No term of this chain reads the direction; the evaluator needs a batch.
    zenith = DirectionBatch.from_horizontal(
        alt_rad=np.array([math.pi / 2.0]),
        az_rad=np.zeros(1),
        dir_l=np.zeros(1),
        dir_m=np.zeros(1),
        dir_n=np.ones(1),
        latitude_rad=0.0,
        local_sidereal_time_rad=0.0,
    )
    rows = range(len(instrument.antenna_numbers))
    frequencies = np.asarray(frequencies_hz, dtype=np.float64)
    matrices = np.empty((len(rows), frequencies.size, 2, 2), dtype=np.complex128)
    for index in range(frequencies.size):
        evaluated = evaluate_antenna_jones(
            chain=chain,
            antenna_rows=tuple(rows),
            directions=zenith,
            frequency_hz=float(frequencies[index]),
            freq_idx=index,
            time_mjd=float(time_mjd),
            time_idx=0,
            backend=backend,
            dtype=np.complex128,
        )
        for row in rows:
            matrices[row, index] = np.asarray(evaluated[row], dtype=np.complex128)[0]
    matrices.setflags(write=False)
    return tuple(matrices[row] for row in rows)


def receptor_component_matrices(
    correlation_labels: Sequence[str],
) -> dict[str, np.ndarray]:
    r"""Return ``M P^X M^H`` for the four Stokes components, ``M = C D``.

    The east-X receptor permutation sits **inside**
    ``J_NE`` and bridges to Shaw's basis with ``J_thetaphi = J_NE D``; the
    receptor matrix ``C`` maps the IAU ``(North, East)`` sky basis to the
    resolved receptor pair.  Composing the two gives ``M = C D``, and the
    component matrices the transfer integrand needs are ``M P^X M^H``.

    These are **constant** matrices in the celestial tangent basis, which is the
    basis the spin expansions use, and this is anchored to the
    direct RIME: the coherency is built in the celestial North/East
    tangent basis and the direction-independent chain terms right-multiply it
    as constants there.  These matrices describe receptors that follow the
    sky; a receptor fixed to the ground adds the solver's per-direction frame
    map.

    For the east-X linear pair this reproduces the convention that positive IAU
    ``Q`` produces negative ``XX-YY`` for east X, and it is
    derived here rather than tabulated so a receptor or bridge change cannot
    silently leave a hard-coded matrix behind.

    Examples
    --------
    >>> import numpy as np
    >>> matrices = receptor_component_matrices(("XX", "XY", "YX", "YY"))
    >>> bool(np.allclose(matrices["Q"], 0.5 * np.array([[-1.0, 0.0], [0.0, 1.0]])))
    True
    """
    from radiosim.core.polarization_basis import basis_for_correlations

    basis = basis_for_correlations(tuple(str(label) for label in correlation_labels))
    if basis == "linear_xy":
        # East-X: ``P`` maps ``(North, East)`` to ``(X = east, Y = north)``.
        receptor = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    elif basis == "circular_rl":
        receptor = np.array(
            [[1.0, 1.0j], [1.0, -1.0j]], dtype=np.complex128
        ) / math.sqrt(2.0)
    else:  # pragma: no cover - the table has exactly two bases
        raise ValueError(f"unsupported correlation basis {basis!r}")
    return {
        name: receptor @ matrix @ receptor.conj().T
        for name, matrix in bridged_stokes_matrices().items()
    }


@dataclass(frozen=True, slots=True)
class PolarizedBaselineTransfer:
    """One baseline's full-Stokes transfer cube and the grid it was built on."""

    table: PolarizedPackedTable
    blm: PolarizedPackedCube
    quadrature_directions_enu: np.ndarray
    quadrature_weights: np.ndarray
    horizon_mask: np.ndarray
    fringe: np.ndarray
    correlation_labels: tuple[str, str, str, str]
    per_antenna_beam_identities: tuple[str, str]
    baseline_enu_m: tuple[float, float, float]
    frequency_hz: float

    @property
    def fringe_convention(self) -> str:
        """Return the existing geometric-phase convention identifier."""
        return FRINGE_CONVENTION

    def correlation_index(self, label: str) -> int:
        """Return the row-major index of one resolved correlation label."""
        return self.correlation_labels.index(str(label))

    def coefficient(
        self,
        baseline: int,
        frequency: int,
        correlation: int,
        field: str,
        degree: int,
        order: int,
    ) -> complex:
        """Return one ``B^X_lm`` cell of the retained cube."""
        return self.blm.coefficient(
            baseline, frequency, correlation, field, degree, order
        )

    def at_relative_phase(self, relative_phase_rad: float) -> PolarizedBaselineTransfer:
        """Return ``B^X_lm(alpha) = B^X_lm(0) exp(+i m alpha)`` for every field.

        The ``T(alpha) = T(0) R3(alpha)`` makes this exact rather than
        approximate for all four fields alike: the whole instrument is rigid in
        the terrestrial frame and the sky rotates by one parameter about the
        retained polar axis, which multiplies every signed-``m`` block by the
        same scalar regardless of its spin.
        """
        alpha = float(relative_phase_rad)
        values = np.array(self.blm.values, copy=True)
        for row in self.table.block_rows:
            start, stop = int(row["value_start"]), int(row["value_stop"])
            if stop <= start:
                continue
            values[:, :, :, start:stop] *= complex(
                math.cos(int(row["m"]) * alpha), math.sin(int(row["m"]) * alpha)
            )
        return PolarizedBaselineTransfer(
            table=self.table,
            blm=PolarizedPackedCube(table=self.table, values=values),
            quadrature_directions_enu=self.quadrature_directions_enu,
            quadrature_weights=self.quadrature_weights,
            horizon_mask=self.horizon_mask,
            fringe=self.fringe,
            correlation_labels=self.correlation_labels,
            per_antenna_beam_identities=self.per_antenna_beam_identities,
            baseline_enu_m=self.baseline_enu_m,
            frequency_hz=self.frequency_hz,
        )


def build_polarized_baseline_transfer(
    *,
    beam: str,
    baseline_enu_m: Sequence[float],
    frequency_hz: float,
    lmax: int,
    mmax: int,
    quadrature_nside: int,
    antenna_diameters_m: Sequence[float] = (14.0, 14.0),
    correlation_labels: Sequence[str] = ("XX", "XY", "YX", "YY"),
    table: PolarizedPackedTable | None = None,
    horizon_free: bool = False,
) -> PolarizedBaselineTransfer:
    r"""Build the full-Stokes transfer ``B^X_lm`` of one baseline.

    The reference-phase response is built from *the same* Jones and
    fringe factors as the direct RIME and then expands it in **conjugate**
    harmonics on the transfer side:

    .. math::

        B^I_{pqfc,lm}=\int K^I Y_{lm}\,d\Omega,\qquad
        B^V_{pqfc,lm}=\int K^V Y_{lm}\,d\Omega,

    .. math::

        B^{(+2)}_{pqfc,lm}=\int(K^Q-iK^U)\,{}_{-2}Y_{lm}\,d\Omega,\qquad
        B^{(-2)}_{pqfc,lm}=\int(K^Q+iK^U)\,{}_{+2}Y_{lm}\,d\Omega.

    The horizon factor ``H = 1[alt > 0]`` is part of the transfer function, and
    it is applied through :func:`radiosim.core.mmode.frame.strict_horizon_visible`
    -- the one shared code object the private direct oracles
    invoke too, never a re-derivation of the same formula.

    The receptor cells are the constant celestial-tangent-basis matrices of
    :func:`receptor_component_matrices`; no tangent transport enters, per
    the direct-RIME anchoring for the identity-``P`` scope.

    Parameters
    ----------
    horizon_free : bool
        The tier-1a ablation.  When true, **every** horizon truncation
        is removed and the beam is sampled at its exact even continuation
        ``abs(alt)`` -- an aperture pattern depends on the zenith angle through
        the even ``sin(theta) = cos(alt)`` -- while the fringe, entire in the
        direction cosines, stays on the true direction.  Removing the explicit
        ``H`` factor alone is insufficient, because the resolved beam applies its
        own below-horizon cut.  The result is a tier-1 internal and never a
        result.
    """
    from radiosim.backends import get_backend
    from radiosim.core.jones import geometric_phase

    labels = tuple(str(label) for label in correlation_labels)
    if len(labels) != N_CORRELATIONS:
        raise ValueError(
            "an m-mode transfer cube has exactly four correlations; "
            "an omitted cross-hand is a rejection, not a supported subset"
        )
    resolved = (
        table
        if table is not None
        else polarized_packed_block_table(lmax=lmax, mmax=mmax)
    )
    directions, weights = quadrature_grid(quadrature_nside)

    # ``H`` is part of the transfer function and the predicate is the
    # one shared code object the direct oracles invoke.
    horizon = strict_horizon_visible(directions[:, 2])
    horizon_weight = (
        np.ones(directions.shape[0], dtype=np.float64)
        if horizon_free
        else horizon.astype(np.float64)
    )

    baseline = np.asarray(baseline_enu_m, dtype=np.float64).reshape(1, 3)
    wavelength = _SPEED_OF_LIGHT_M_PER_S / float(frequency_hz)
    fringe = np.asarray(
        geometric_phase(
            uvw_wavelengths=baseline / wavelength,
            dir_l=directions[:, 0],
            dir_m=directions[:, 1],
            dir_n=directions[:, 2],
            backend=get_backend("numpy"),
        ),
        dtype=np.complex128,
    )

    diameters = tuple(float(value) for value in antenna_diameters_m)
    if len(diameters) != 2:
        raise ValueError("a baseline has exactly two antenna diameters")
    # The tier-1a ablation samples the beam on ``abs(alt)``, its
    # unique smooth even continuation, rather than on the true direction.
    beam_directions = directions
    if horizon_free:
        beam_directions = np.array(directions, copy=True)
        beam_directions[:, 2] = np.abs(beam_directions[:, 2])
    responses = [
        _scalar_beam_response(
            beam_directions, beam=beam, diameter_m=diameter, frequency_hz=frequency_hz
        )
        for diameter in diameters
    ]
    identities = tuple(
        "unit_response_v1"
        if beam == "unit"
        else f"circular_aperture_uniform_illumination_v1:diameter_m={diameter!r}"
        for diameter in diameters
    )

    components = receptor_component_matrices(labels)
    scalar_product = responses[0] * np.conjugate(responses[1])
    common = scalar_product * fringe[0] * horizon_weight

    theta = np.arccos(np.clip(directions[:, 2], -1.0, 1.0))
    phi = np.arctan2(directions[:, 1], directions[:, 0]) % (2.0 * math.pi)
    # ``B_lm`` expands the transfer in *unconjugated* harmonics against the
    # conjugated sky expansion, so ``sum_lm B_lm a_lm`` reproduces the integral.
    harmonics = np.conjugate(packed_polarized_conjugate_harmonics(resolved, theta, phi))

    rows = receptor_row_indices(labels)
    packed = np.zeros(
        (1, 1, N_CORRELATIONS, resolved.packed_value_count), dtype=np.complex128
    )
    columns = {name: field_columns(resolved, name) for name in resolved.field_order}
    for index, label in enumerate(labels):
        row, column = rows[label[0]], rows[label[1]]
        cell = {
            name: complex(matrix[row][column]) for name, matrix in components.items()
        }
        kernel = {
            "I": cell["I"],
            "V": cell["V"],
            "+2": cell["Q"] - 1j * cell["U"],
            "-2": cell["Q"] + 1j * cell["U"],
        }
        for name in resolved.field_order:
            selected = columns[name]
            if selected.size == 0:
                continue
            weighted = (common * weights) * kernel[name]
            packed[0, 0, index, selected] = weighted @ harmonics[:, selected]

    return PolarizedBaselineTransfer(
        table=resolved,
        blm=PolarizedPackedCube(table=resolved, values=packed),
        quadrature_directions_enu=directions,
        quadrature_weights=weights,
        horizon_mask=horizon,
        fringe=fringe,
        correlation_labels=(labels[0], labels[1], labels[2], labels[3]),
        per_antenna_beam_identities=(identities[0], identities[1]),
        baseline_enu_m=(
            float(baseline[0, 0]),
            float(baseline[0, 1]),
            float(baseline[0, 2]),
        ),
        frequency_hz=float(frequency_hz),
    )
