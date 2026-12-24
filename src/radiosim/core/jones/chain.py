"""Jones chain manager for combining multiple Jones terms.

The JonesChain class manages the ordered chain of per-antenna Jones matrices and
composes them over one direction batch at a time.  It does not contract
baselines: that is the compiled kernel's job (``core/contraction.py``), and the
duplicate per-source contraction this module used to carry had no production
caller.
"""

import functools
from typing import TYPE_CHECKING, Any

from typing_extensions import override

from radiosim.core.jones.base import JonesTerm
from radiosim.core.jones.baseline_errors import JonesBaselineTerm

if TYPE_CHECKING:
    from radiosim.core.jones.directions import DirectionBatch
    from radiosim.core.jones.evaluate import JonesTermMemo


class JonesChain:
    """Manages the ordered chain of per-antenna Jones matrices.

    The chain composes ``terms[0] @ terms[1] @ ... @ terms[-1]``: terms are
    stored left-to-right and iterated in reverse, so the **last** term added is
    the sky-side factor applied first to the incoming signal and the **first**
    term added is the correlator-side factor applied last.

    The canonical factorization, leftmost nearest the correlator:

        J_total = H @ G @ B @ Rc @ Kd @ X @ D @ C @ E @ P @ T @ Z

    with ``K`` applied separately, so the canonical add order is that same
    left-to-right list.  ``H`` is leftmost because the reporting-basis change
    happens at the correlator; ``C`` sits between the sky-side
    direction-dependent terms (``E``, ``P``, ``T``, ``Z``) and the
    electronics-side direction-independent ones (``D``, ``X``, ``Kd``, ``Rc``,
    ``B``, ``G``), because leakage, delays and gains are defined in the
    receptor's own basis.  ``K`` is applied separately as a scalar phase because
    it needs baseline coordinates.

    ``Rc``, ``Kd`` and ``X`` sit among ``G`` and ``B`` because all five are
    diagonal in the same basis and therefore commute: their *mutual* order is
    fixed so that the chain has one shape, one provenance string and
    one test, and is explicitly a convention rather than a physical claim.  The
    placements that *are* physical: ``D`` correlator-side of ``C``, ``E``
    between ``C`` and the atmosphere, ``P`` sky-side of both, and ``T`` and
    ``Z`` sky-side of everything.  ``M`` and ``Q`` are not chain terms at all
    (they multiply finished visibilities elementwise).

    ``P`` sits sky-side of the receptor; the alternative order
    ``J = H G B D P C E T Z`` would put the field rotation correlator-side of it.
    A field rotation acts on the incoming
    field in the *linear* topocentric frame, and the receptor is
    ``C = M(basis) R(chi)``, so the physical composite is
    ``M(basis) R(chi_p + alpha_p) = C R(alpha_p)``: ``R(alpha_p)`` belongs
    sky-side of ``C``, where ``alpha_p=eta_p psi_p+nasmyth_p el``.
    Under the alternative order a circular receptor would see a real 2x2 rotation
    of the ``(R, L)`` pair, when the correct effect --
    ``S R(alpha_p) S^H`` -- is a pair of opposite phases.  The native linear matrix is ``P``
    rather than ``I2``, so the reversed placement is distinguishable for both
    native bases.

    Order matters because the canonical chain contains non-commuting neighbours;
    its tests use explicit numerical witnesses rather than infer commutation
    from term names.

    Notes:
        Only ``JonesTerm`` subclasses may be added here, and ``add_term``
        enforces it.  Baseline-dependent terms (``JonesBaselineTerm`` --
        currently M and Q) operate on finished visibilities via Hadamard
        multiplication and are applied by the solver, not by this chain.

    Example:
        The terms and the direction batch come from the solver, so this is
        illustrative rather than executed:

        .. code-block:: python

            from radiosim.backends import get_backend

            backend = get_backend("numpy")
            chain = JonesChain(backend)

            # Add terms correlator-side first; the last added is applied first
            chain.add_term(basis_transform_term)  # H
            chain.add_term(receptor_config_term)  # C
            chain.add_term(primary_beam_term)  # E, supplied by the solver

            # Compute this antenna's Jones over one whole direction batch
            J = chain.compute_antenna_jones_batch(
                antenna_idx=0,
                directions=direction_batch,
                frequency_hz=1.5e8,
                freq_idx=0,
                time_mjd=60000.0,
                time_idx=0,
                dtype=complex_dtype,
            )
    """

    def __init__(self, backend: Any):
        """Initialize Jones chain.

        Args:
            backend: ArrayBackend instance for device placement
        """
        self.backend = backend
        self.terms: list[JonesTerm] = []

    def add_term(self, term: JonesTerm, position: str = "append") -> None:
        """Add a per-antenna Jones term to the chain.

        Args:
            term: JonesTerm instance to add.  Must be a subclass of
                ``JonesTerm``.  ``JonesBaselineTerm`` instances (M, Q)
                cannot be added here — they must be applied separately
                via Hadamard multiplication on the finished visibility.
            position: Where to insert the term:
                - "append"  : Add to end / sky side (default)
                - "prepend" : Add to beginning / correlator side
                - int       : Insert at specific index

        Raises:
            TypeError: ``term`` is a ``JonesBaselineTerm`` (M, Q), or is not a
                ``JonesTerm`` at all.  Rejecting at the point of the mistake avoids an
                ``AttributeError`` deep inside evaluation.

        Example:
            .. code-block:: python

                chain.add_term(troposphere_jones)  # append (sky side)
                chain.add_term(gain_jones, position="prepend")  # correlator side
                chain.add_term(leakage_jones, position=2)  # at index 2
        """
        if isinstance(term, JonesBaselineTerm):
            raise TypeError(
                f"{type(term).__name__} is a JonesBaselineTerm and cannot be added "
                "to a JonesChain: baseline-dependent terms multiply finished "
                "visibilities elementwise and are applied by the solver, not "
                "composed into the per-antenna matrix chain."
            )
        if not isinstance(term, JonesTerm):
            raise TypeError(
                f"{type(term).__name__} is not a JonesTerm; only JonesTerm "
                "subclasses may be added to a JonesChain."
            )
        if position == "append":
            self.terms.append(term)
        elif position == "prepend":
            self.terms.insert(0, term)
        elif isinstance(position, int):
            self.terms.insert(position, term)
        else:
            raise ValueError(
                f"Invalid position '{position}'. "
                f"Use 'append', 'prepend', or integer index."
            )

    def get_term(self, name: str) -> JonesTerm | None:
        """Get Jones term by name.

        Args:
            name: Short name of term (e.g., 'K', 'E', 'G', 'F',
                  'Kd', 'ff', 'X', 'DF', 'GAINCURVE', etc.)

        Returns:
            JonesTerm instance if found, None otherwise
        """
        for term in self.terms:
            if term.name == name:
                return term
        return None

    def compute_antenna_jones_batch(
        self,
        *,
        antenna_idx: int,
        directions: "DirectionBatch",
        frequency_hz: float,
        freq_idx: int,
        time_mjd: float,
        time_idx: int,
        dtype: Any,
        memo: "JonesTermMemo | None" = None,
        products: "dict[tuple[int, int], tuple[Any, Any, Any]] | None" = None,
    ) -> Any:
        """Compose every term for one antenna over one direction batch.

        Applies the terms in reverse storage order, so the **last** term added
        is the sky-side factor applied first and the **first** term added is the
        correlator-side factor applied last::

            J_total = terms[0] @ terms[1] @ ... @ terms[-1]

        Parameters
        ----------
        antenna_idx : int
            Antenna row in the solver instrument view.
        directions : DirectionBatch
            The directions for this ``(time, frequency)`` step.
        frequency_hz, time_mjd : float
            Physical frequency and time.
        freq_idx, time_idx : int
            The corresponding grid indices.
        dtype : dtype
            The resolved complex dtype.  It seeds the identity and is handed to
            every term, so the composed product honours ``PrecisionConfig``
            instead of a literal ``np.complex128`` seed.
        memo : JonesTermMemo, optional
            A solver call's store of the values that do not change between the
            calls it makes (:class:`~radiosim.core.jones.evaluate.JonesTermMemo`):
            the identity seed, and each direction-independent term's matrix at
            the times and channels it does not depend on.  The memo returns the
            very array the first evaluation produced, so the product is the same
            arithmetic on the same operands, and it is only a saving.  ``None``
            evaluates every factor here.
        products : dict, optional
            With ``memo``, the products already formed in this cell (one channel
            of one time step) for other antennas; an antenna whose factors are
            the same arrays reuses them (:meth:`JonesTermMemo.product`).

        Returns
        -------
        array
            ``(n_dir, 2, 2)`` when any term is direction-dependent, otherwise
            ``(1, 2, 2)``.  The seed is ``(1, 2, 2)``, so a chain of purely
            direction-independent terms stays ``(1, 2, 2)`` all the way through
            and broadcasts once, at the end, against the direction-dependent
            factors -- never ``n_dir`` copies of one constant matrix.
        """
        if not self.terms or memo is None:
            J_total = self.backend.batch_eye((1,), 2, dtype=dtype)
        else:
            # Shared, never returned: the first product below is a new array.
            J_total = memo.seed(self.backend, dtype)

        if not self.terms:
            return J_total

        for term in reversed(self.terms):
            evaluate = functools.partial(
                term.compute_jones_batch,
                antenna_idx=antenna_idx,
                directions=directions,
                frequency_hz=frequency_hz,
                freq_idx=freq_idx,
                time_mjd=time_mjd,
                time_idx=time_idx,
                backend=self.backend,
                dtype=dtype,
            )
            J_term = (
                evaluate()
                if memo is None
                else memo.term_value(
                    term,
                    antenna_idx=antenna_idx,
                    directions=directions,
                    frequency_hz=frequency_hz,
                    freq_idx=freq_idx,
                    time_idx=time_idx,
                    dtype=dtype,
                    evaluate=evaluate,
                )
            )
            if memo is None or products is None:
                J_total = self.backend.matmul(J_term, J_total)
            else:
                J_total = memo.product(products, J_term, J_total, self.backend.matmul)

        return J_total

    def get_config(self) -> dict[str, Any]:
        """Get full chain configuration.

        Returns:
            Dictionary with chain configuration
        """
        return {
            "num_terms": len(self.terms),
            "term_order": [term.name for term in self.terms],
            "terms": {term.name: term.get_config() for term in self.terms},
        }

    def clear(self) -> None:
        """Remove all terms from chain."""
        self.terms.clear()

    def __len__(self) -> int:
        """Number of Jones terms in chain."""
        return len(self.terms)

    @override
    def __repr__(self) -> str:
        """String representation of chain."""
        if not self.terms:
            return "JonesChain(empty)"
        term_names = [term.name for term in self.terms]
        return f"JonesChain({' @ '.join(term_names)})"

    def __iter__(self):
        """Iterate over terms."""
        return iter(self.terms)
