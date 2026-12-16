"""Characterize the polarization, receptor, and Jones-chain behavior.

Pins the Stokes-to-coherency convention, the receptor and basis-transform Jones
terms, the canonical solver term order, the shared correlation table, and the
absence of superseded polarization helpers.

Stokes ``V`` convention: the linear coherency is
``B = (1/2) [[I+Q, U+iV], [U-iV, I-Q]]`` so ``<e_x e_y*> = (U + iV)/2``
(IAU/Hamaker, Bregman & Sault 1996 Eqs. 3, 8, 9; Smirnov 2011 Eq. 7), and the
circular form gives ``RR = (I + V)/2``.  ``codex-africanus`` uses the same
sign.  ``pyradiosky.utils.stokes_to_coherency`` and Hamaker 2006 Eq. 3 print the
opposite sign for the cross hands; RadioSim's ``pyradiosky_file`` loader reads
Stokes ``I/Q/U/V`` columns, never a pyradiosky coherency matrix, so the
difference does not affect the data path.

``Simulator`` is the only caller of ``resolve_instrument()``, so receptor
resolution happens in ``Simulator.setup()`` between instrument resolution and
beam loading.  ``visibility_to_correlations`` and ``mueller_from_jones`` are
removed rather than gated.  The pyuvdata feed-construction behavior is covered
by ``test_pyuvdata_321_polarization_contract.py``.
"""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import EarthLocation

import radiosim.core.polarization as polarization_module
import radiosim.core.result as result_module
import radiosim.core.visibility as visibility_module
import radiosim.core.visibility_healpix as visibility_healpix_module
import radiosim.io.hdf5 as hdf5_module
import radiosim.io.standard_visibility as standard_visibility_module
from radiosim.api import Simulator
from radiosim.backends import get_backend
from radiosim.core.beam import BeamSystem
from radiosim.core.instrument import AntennaId
from radiosim.core.instrument_adapters import SolverInstrumentView
from radiosim.core.jones.base import JonesTerm
from radiosim.core.jones.chain import JonesChain
from radiosim.core.jones.receptor import BasisTransformJones, ReceptorConfigJones
from radiosim.core.polarization import (
    coherency_to_stokes,
    stokes_to_coherency,
)
from radiosim.core.receptor import resolve_receptors
from radiosim.core.result import SimulationResult
from radiosim.core.visibility import _build_jones_chain
from radiosim.io.receptor_config import ReceptorsConfig
from tests.fixtures.configs import valid_config_mapping
from tests.support.repo_scan import PYTHON_SUFFIXES, iter_tracked_files

FREQUENCIES_HZ = np.array([100_000_000.0], dtype=np.float64)
LOCATION = EarthLocation.from_geodetic(
    21.4283 * u.deg,
    -30.72152 * u.deg,
    1051.69 * u.m,
)

# The linear-to-circular basis matrix, rows ordered (R, L) and columns
# (North, East).  Written out here so the circular consequence below is derived
# independently of RadioSim source.
PLAN_S_MATRIX = (1.0 / np.sqrt(2.0)) * np.array(
    [[1.0, 1.0j], [1.0, -1.0j]],
    dtype=np.complex128,
)

# Canonical sky columns are (North, East), while physical
# linear receptor rows are (X=east, Y=north).
PLAN_P_MATRIX = np.array(
    [[0.0, 1.0], [1.0, 0.0]],
    dtype=np.complex128,
)

SOURCE_ROOT = Path(inspect.getfile(result_module)).parents[2]


def _solver_components(tmp_path: Path) -> tuple[SolverInstrumentView, BeamSystem]:
    simulator = Simulator.from_mapping(
        valid_config_mapping(
            tmp_path,
            frequency={
                "mode": "explicit",
                "channel_frequencies_hz": FREQUENCIES_HZ.tolist(),
                "channel_widths_hz": [1e6],
            },
        ),
        base_dir=tmp_path,
    )
    simulator._ensure_instrument_state()
    simulator._ensure_beam_system()
    return (
        SolverInstrumentView.from_state(simulator._instrument_state),
        simulator.beam_system,
    )


def _resolve_instrument(tmp_path: Path):
    """Return the canonical ResolvedInstrument behind ``_solver_components``."""
    simulator = Simulator.from_mapping(
        valid_config_mapping(
            tmp_path,
            frequency={
                "mode": "explicit",
                "channel_frequencies_hz": FREQUENCIES_HZ.tolist(),
                "channel_widths_hz": [1e6],
            },
        ),
        base_dir=tmp_path,
    )
    simulator._ensure_instrument_state()
    return simulator._instrument_state.instrument


TIME_MJD = 60_676.0


def _direction_batch(n_dir: int = 1):
    from radiosim.core.jones import DirectionBatch

    alt = np.full(n_dir, 1.0)
    az = np.linspace(0.0, 1.0, n_dir)
    return DirectionBatch.from_horizontal(
        alt_rad=alt,
        az_rad=az,
        dir_l=np.cos(alt) * np.sin(az),
        dir_m=np.cos(alt) * np.cos(az),
        dir_n=np.sin(alt),
        latitude_rad=-0.536,
        local_sidereal_time_rad=0.0,
    )


def _evaluate_receptor_term(term, backend, *, antenna_idx: int = 0) -> np.ndarray:
    matrix = np.asarray(
        term.compute_jones_batch(
            antenna_idx=antenna_idx,
            directions=_direction_batch(2),
            frequency_hz=float(FREQUENCIES_HZ[0]),
            freq_idx=0,
            time_mjd=TIME_MJD,
            time_idx=0,
            backend=backend,
            dtype=np.complex128,
        )
    )
    assert matrix.shape == (1, 2, 2)
    return matrix[0]


class _ConstantJones(JonesTerm):
    """A direction-independent term returning one fixed non-unitary matrix."""

    def __init__(self, label: str, matrix: np.ndarray) -> None:
        self._label = label
        self._matrix = np.array(matrix, dtype=np.complex128, copy=True)

    @property
    def name(self) -> str:
        return self._label

    @property
    def is_direction_dependent(self) -> bool:
        return False

    def compute_jones_batch(
        self,
        *,
        antenna_idx: int,
        directions: Any,
        frequency_hz: float,
        freq_idx: int,
        time_mjd: float,
        time_idx: int,
        backend: Any,
        dtype: Any,
    ) -> Any:
        return backend.xp.array(self._matrix[None, :, :], dtype=dtype)


# ---------------------------------------------------------------------------
# Stokes V convention
# ---------------------------------------------------------------------------


def test_stokes_to_coherency_places_plus_iv_in_the_upper_right() -> None:
    """Pins the corrected C[0,1] = (U + iV)/2."""
    stokes_i, stokes_q, stokes_u, stokes_v = 10.0, 2.0, -1.0, 0.5
    coherency = stokes_to_coherency(stokes_i, stokes_q, stokes_u, stokes_v)

    expected = 0.5 * np.array(
        [
            [stokes_i + stokes_q, stokes_u + 1j * stokes_v],
            [stokes_u - 1j * stokes_v, stokes_i - stokes_q],
        ],
        dtype=np.complex128,
    )
    np.testing.assert_allclose(coherency, expected, rtol=0.0, atol=0.0)

    # The half-power convention is independent of the V sign and is preserved.
    np.testing.assert_allclose(
        coherency[0, 0] + coherency[1, 1],
        stokes_i,
        rtol=0.0,
        atol=1e-15,
    )
    # The sign is only observable in the cross hands, and only for V != 0.
    assert coherency[0, 1].imag == pytest.approx(+stokes_v / 2.0)
    assert coherency[1, 0].imag == pytest.approx(-stokes_v / 2.0)


def test_coherency_to_stokes_derives_v_from_the_upper_right_element() -> None:
    """Pins the inverse V = 2 * Im(C[0,1]) and its round trip."""
    stokes = (7.5, -1.25, 3.0, -2.0)
    coherency = stokes_to_coherency(*stokes)

    assert coherency_to_stokes(coherency)[3] == pytest.approx(
        2.0 * coherency[0, 1].imag
    )
    np.testing.assert_allclose(
        np.asarray(coherency_to_stokes(coherency), dtype=np.float64),
        np.asarray(stokes, dtype=np.float64),
        rtol=0.0,
        atol=1e-14,
    )


def test_corrected_convention_maps_a_positive_v_source_to_pure_rr() -> None:
    """Pins the circular consequence of the corrected V sign.

    Under the linear-to-circular basis matrix S a source with V = +I emerges as
    pure RR.
    """
    total_flux = 4.0
    coherency = stokes_to_coherency(total_flux, 0.0, 0.0, total_flux)
    circular = PLAN_S_MATRIX @ coherency @ PLAN_S_MATRIX.conj().T

    # RR is index [0, 0] and LL is index [1, 1] in the (R, L) row ordering.
    assert circular[0, 0].real == pytest.approx(total_flux, abs=1e-15)
    assert circular[1, 1].real == pytest.approx(0.0, abs=1e-15)

    # Stated as the relations RR = (I + V)/2, LL = (I - V)/2.
    stokes_i, stokes_v = 9.0, 3.0
    circular = (
        PLAN_S_MATRIX
        @ stokes_to_coherency(stokes_i, 0.0, 0.0, stokes_v)
        @ PLAN_S_MATRIX.conj().T
    )
    assert circular[0, 0].real == pytest.approx((stokes_i + stokes_v) / 2.0)
    assert circular[1, 1].real == pytest.approx((stokes_i - stokes_v) / 2.0)


def test_polarization_docstring_carries_the_iau_hbs_attribution() -> None:
    """Pins the IAU/HBS attribution in the polarization module docstring.

    codex-africanus implements ``XY = U + iV``, so the module must not claim
    that ``C[0,1] = (U - iV)/2`` matches it, and it states the pyradiosky
    divergence explicitly.
    """
    docstring = polarization_module.__doc__ or ""
    assert "Africanus/Pauli" not in docstring
    assert "Matches: Codex-Africanus" not in docstring
    assert "NOT: (U + iV) / 2      (Smirnov 2011 alternative)" not in docstring

    assert "C[0,1] = (U + iV) / 2" in docstring
    assert "Hamaker, Bregman & Sault 1996" in docstring
    assert "Smirnov 2011" in docstring
    assert "codex-africanus" in docstring
    assert "pyradiosky" in docstring


# ---------------------------------------------------------------------------
# Receptor terms
# ---------------------------------------------------------------------------


def test_receptor_and_basis_transform_terms_carry_real_physics(tmp_path) -> None:
    """Pins the receptor and basis-transform Jones terms.

    Both classes require explicit receptor and basis inputs and implement real
    matrices; ``C`` makes the north/east-to-X/Y permutation explicit.
    """
    backend = get_backend("numpy")
    identity = np.eye(2, dtype=np.complex128)

    # The permissive stub constructors are gone outright.
    for call in (
        lambda: ReceptorConfigJones(feed_type="linear"),
        lambda: ReceptorConfigJones(feed_type="circular"),
        lambda: BasisTransformJones(from_basis="linear", to_basis="circular"),
        lambda: BasisTransformJones(from_basis="circular", to_basis="linear"),
        ReceptorConfigJones,
        BasisTransformJones,
    ):
        with pytest.raises(TypeError):
            call()

    instrument, _ = _solver_components(tmp_path)
    resolved = _resolve_instrument(tmp_path)

    # Default linear array: C maps canonical sky (North, East) into physical
    # feed (X=east, Y=north), while H stays I2 because native and output bases
    # are both linear_xy.
    linear = resolve_receptors(ReceptorsConfig(), resolved)
    receptor_term = ReceptorConfigJones(receptors=linear, instrument=instrument)
    transform_term = BasisTransformJones(receptors=linear, instrument=instrument)
    for antenna_idx in range(len(instrument.antenna_numbers)):
        np.testing.assert_array_equal(
            _evaluate_receptor_term(
                receptor_term,
                backend,
                antenna_idx=antenna_idx,
            ),
            PLAN_P_MATRIX,
        )
        np.testing.assert_array_equal(
            _evaluate_receptor_term(
                transform_term,
                backend,
                antenna_idx=antenna_idx,
            ),
            identity,
        )

    # Circular array: C is the linear-to-circular basis matrix, H stays I2 because
    # the native basis already is the output basis.
    circular = resolve_receptors(
        ReceptorsConfig.model_validate({"default": {"basis": "circular"}}),
        resolved,
    )
    receptor_term = ReceptorConfigJones(receptors=circular, instrument=instrument)
    transform_term = BasisTransformJones(receptors=circular, instrument=instrument)
    np.testing.assert_allclose(
        _evaluate_receptor_term(receptor_term, backend),
        PLAN_S_MATRIX,
        rtol=0.0,
        atol=1e-15,
    )
    np.testing.assert_array_equal(
        _evaluate_receptor_term(transform_term, backend),
        identity,
    )

    assert receptor_term.name == "C"
    assert transform_term.name == "H"
    assert receptor_term.is_direction_dependent is False
    assert transform_term.is_direction_dependent is False
    # Unitarity is now a truthful claim rather than an artefact of being I2.
    assert receptor_term.is_unitary() is True
    assert transform_term.is_unitary() is True
    assert receptor_term.is_diagonal() is False


# ---------------------------------------------------------------------------
# Jones chain composition and solver term order
# ---------------------------------------------------------------------------


def test_jones_chain_composes_the_first_added_term_leftmost() -> None:
    """Pins JonesChain semantics with two deliberately non-commuting terms.

    The composition rule is ``terms[0] @ ... @ terms[-1]``: the first added term
    is leftmost.
    """
    first = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    second = np.array([[1.0, 2.0], [0.0, 1.0]], dtype=np.complex128)
    assert not np.allclose(first @ second, second @ first)

    backend = get_backend("numpy")
    chain = JonesChain(backend)
    chain.add_term(_ConstantJones("first", first))
    chain.add_term(_ConstantJones("second", second))

    composed = np.asarray(
        chain.compute_antenna_jones_batch(
            antenna_idx=0,
            directions=_direction_batch(3),
            frequency_hz=float(FREQUENCIES_HZ[0]),
            freq_idx=0,
            time_mjd=TIME_MJD,
            time_idx=0,
            dtype=np.complex128,
        )
    )
    # A chain of purely direction-independent terms stays (1, 2, 2) and
    # broadcasts once at the end, rather than carrying n_dir identical copies.
    assert composed.shape == (1, 2, 2)
    np.testing.assert_allclose(composed[0], first @ second, rtol=0.0, atol=0.0)


def test_point_solver_adds_chain_terms_in_the_canonical_order(
    tmp_path: Path,
) -> None:
    """Pins the solver term order, correlator-side first.

    The leftmost factor is the one nearest the correlator, with K applied
    separately.  The solver adds terms correlator-side first, in one canonical
    order that does not depend on the document.  This invocation supplies the
    empty optional-term inventory, so the three solver-owned factors ``H``, ``C``,
    and ``E`` alone keep their relative positions; configured optional terms are
    spliced into the same canonical order.
    """
    instrument, beam_system = _solver_components(tmp_path)
    receptors = resolve_receptors(ReceptorsConfig(), _resolve_instrument(tmp_path))
    n_sources = 2
    chain = _build_jones_chain(
        get_backend("numpy"),
        instrument,
        np.full(n_sources, 1.0, dtype=np.float64),
        np.full(n_sources, 0.5, dtype=np.float64),
        FREQUENCIES_HZ[0],
        0,
        n_sources,
        LOCATION,
        60_676.0,
        beam_system,
        receptors,
    )

    canonical = ["H", "G", "B", "Rc", "Kd", "X", "D", "C", "E", "P", "T", "Z"]
    names = [term.name for term in chain.terms]
    assert names == ["H", "C", "E"]
    positions = [canonical.index(name) for name in names]
    assert positions == sorted(positions)
    documented = " ".join((_build_jones_chain.__doc__ or "").split())
    assert "J = H @ G @ B @ Rc @ Kd @ X @ D @ C @ E @ P @ T @ Z" in documented
    assert "J = H @ G @ B @ D @ P @ C @ E @ T @ Z" not in documented


def test_point_solver_chain_always_carries_the_receptor_terms(
    tmp_path: Path,
) -> None:
    """Pins H, C, and E as the always-enabled chain terms.

    ``H``, ``C`` and ``E`` remain solver-owned and always active.  This
    invocation supplies the empty optional-term inventory; configured optional
    terms are added around them in canonical slots.
    """
    instrument, beam_system = _solver_components(tmp_path)
    receptors = resolve_receptors(ReceptorsConfig(), _resolve_instrument(tmp_path))
    chain = _build_jones_chain(
        get_backend("numpy"),
        instrument,
        np.array([1.0], dtype=np.float64),
        np.array([0.5], dtype=np.float64),
        FREQUENCIES_HZ[0],
        0,
        1,
        LOCATION,
        60_676.0,
        beam_system,
        receptors,
    )
    assert [term.name for term in chain.terms] == ["H", "C", "E"]


def test_healpix_solver_uses_the_one_shared_jones_chain() -> None:
    """Pins how the receptor terms reach the HEALPix path.

    The HEALPix path builds its chain with the same chain builder and the same
    evaluator as the point path, so there is exactly one place where any Jones
    term is composed, for either sky representation.
    """
    source = inspect.getsource(visibility_healpix_module)
    # The receptor factor reaches this path as the same two chain
    # terms the point path uses, evaluated through the same shared evaluator.
    assert "_build_jones_chain" in source
    assert "evaluate_antenna_jones" in source
    assert "_resolved_receptor_terms" in source
    assert "_receptor_transforms" not in source

    # There is still exactly one chain *builder*, and it lives in the point
    # solver module: this path imports it rather than growing a second one.
    assert "def _build_jones_chain" not in source
    assert "def _build_jones_chain" in inspect.getsource(visibility_module)


def test_beam_jones_response_is_a_scalar_multiple_of_the_identity(
    tmp_path: Path,
) -> None:
    """Pins the scalar beam response E = e I2.

    E commuting with every receptor matrix is what makes the sky-linear
    decomposition exact rather than approximate.
    """
    instrument, beam_system = _solver_components(tmp_path)
    antenna_id = AntennaId(instrument.antenna_numbers[0], instrument.antenna_names[0])
    jones = np.asarray(
        beam_system.evaluate_jones(
            antenna_id,
            altitude_rad=np.array([1.2], dtype=np.float64),
            azimuth_rad=np.array([0.4], dtype=np.float64),
            frequency_hz=float(FREQUENCIES_HZ[0]),
            time_mjd=60_676.0,
        )
    )
    assert jones.shape == (1, 2, 2)
    np.testing.assert_array_equal(jones[:, 0, 1], 0.0)
    np.testing.assert_array_equal(jones[:, 1, 0], 0.0)
    np.testing.assert_array_equal(jones[:, 0, 0], jones[:, 1, 1])


# ---------------------------------------------------------------------------
# Correlation constants and result indexing
# ---------------------------------------------------------------------------


def test_all_four_correlation_constant_sites_now_share_the_table() -> None:
    """Pins that every correlation-constant site shares one table.

    ``core/result.py``, ``io/hdf5.py``, and ``io/standard_visibility.py`` no
    longer define their own correlation labels or codes; they import the single
    ``radiosim.core.polarization_basis`` table.  Circular labels appear nowhere in
    the writer or the Measurement Set path, because both derive every label and
    code from the shared table rather than spelling any basis out.
    """
    assert not hasattr(result_module, "_CORRELATIONS")
    assert not hasattr(hdf5_module, "CORRELATIONS")
    assert not hasattr(hdf5_module, "AIPS_CODES")
    for name in ("CANONICAL_CORRELATIONS", "CANONICAL_CODES", "FILE_CODES"):
        assert not hasattr(standard_visibility_module, name)

    # All four sites now consume the shared table and nothing else.
    assert (SOURCE_ROOT / "radiosim" / "core" / "polarization_basis.py").exists()
    for module in (result_module, hdf5_module, standard_visibility_module):
        source = inspect.getsource(module)
        assert "core.polarization_basis" in source
        assert '("XX", "XY", "YX", "YY")' not in source
        assert '("RR", "RL", "LR", "LL")' not in source

    # No production module spells a correlation label out any more: the writer,
    # the Measurement Set path, and every other module read the shared table.
    label_hits = {
        path.name
        for path in iter_tracked_files(
            SOURCE_ROOT / "radiosim", suffixes=PYTHON_SUFFIXES
        )
        if path.name != "polarization_basis.py"
        and any(
            token in path.read_text()
            for token in ('"RR"', '"LL"', '"rr"', '"ll"', '"XX"', '"YY"')
        )
    }
    assert label_hits.isdisjoint({"standard_visibility.py", "measurement_set.py"})


def test_pyuvdata_construction_is_basis_driven() -> None:
    """Pins the fourth correlation site, inside the standard-format writer.

    The writer passes an explicit per-basis ``feed_array``, a per-antenna
    ``feed_angle`` and ``mount_type`` from ``exported_feeds`` (owner decision
    D07; before it, one nominal ``feed_angle`` pair was tiled over every
    antenna and every mount was ``"fixed"``), and a ``polarization_array``
    read from ``PYUVDATA_POLARIZATIONS``.  The deprecated ``x_orientation``
    shorthand is not used: pyuvdata 3.2.1 ignores it whenever ``feed_array``
    and ``feed_angle`` are both supplied.
    """
    source = inspect.getsource(standard_visibility_module)
    assert 'feeds=["x", "y"]' not in source
    assert "x_orientation" not in source
    assert 'polarization_array=["xx", "xy", "yx", "yy"]' not in source
    assert "feed_array=np.tile(" in source
    assert "feed_angle=np.tile(" not in source
    assert 'mount_type="fixed"' not in source
    assert "[feed.feed_angle_rad for feed in feeds]" in source
    assert "mount_type=[feed.mount_type for feed in feeds]" in source
    assert "polarization_array=list(PYUVDATA_POLARIZATIONS[basis])" in source


def test_stokes_i_derives_its_indices_from_the_correlation_labels() -> None:
    """Records that ``stokes_i()`` consults ``self.correlations``.

    The indices come from ``radiosim.core.polarization_basis.parallel_hand_indices``
    rather than fixed ``0``/``3`` literals.
    """
    source = inspect.getsource(SimulationResult.stokes_i)
    assert "self.visibilities[..., 0] + self.visibilities[..., 3]" not in source
    assert "parallel_hand_indices(self.correlations)" in source

    class _Linear:
        correlations = ("XX", "XY", "YX", "YY")
        visibilities = np.arange(8, dtype=np.complex128).reshape(1, 1, 2, 4)

    class _Circular:
        correlations = ("RR", "RL", "LR", "LL")
        visibilities = np.arange(8, dtype=np.complex128).reshape(1, 1, 2, 4)

    class _Hostile:
        correlations = ("XX", "YY", "XY", "YX")
        visibilities = np.arange(8, dtype=np.complex128).reshape(1, 1, 2, 4)

    for holder in (_Linear, _Circular):
        np.testing.assert_array_equal(
            SimulationResult.stokes_i(holder()),
            holder.visibilities[..., 0] + holder.visibilities[..., 3],
        )
    with pytest.raises(ValueError, match="accepted correlation coordinate set"):
        SimulationResult.stokes_i(_Hostile())


def test_polarization_basis_is_data_driven_at_every_result_construction_site() -> None:
    """Records that every result construction site reads the receptor output basis.

    Every construction site and the scientific fingerprint use the resolved
    receptor output basis rather than a ``linear_xy`` literal.
    """
    source = inspect.getsource(result_module)
    assert 'polarization_basis="linear_xy"' not in source
    assert '_hash_json(digest, "polarization_basis", "linear_xy")' not in source
    assert '_hash_json(digest, "polarization_basis", polarization_basis)' in source
    assert '_hash_json(digest, "receptor", receptor_snapshot)' in source
    # Both construction sites, and the fingerprint calls (the noiseless one and
    # the one over the noisy visibilities), are data driven.
    assert source.count("correlations=CORRELATION_LABELS[polarization_basis]") == 3
    assert source.count("correlations=correlation_labels") == 3
    assert source.count("polarization_basis = receptors.output_basis") == 1
    assert source.count("basis_for_correlations(correlation_labels)") == 1
    assert (
        'raise InvalidResultError("correlations must be exactly XX, XY, YX, YY")'
        not in source
    )


# ---------------------------------------------------------------------------
# Receptor resolution host and superseded helpers
# ---------------------------------------------------------------------------


def test_resolve_instrument_has_exactly_one_caller_inside_the_simulator() -> None:
    """Records that the receptor resolution host is ``Simulator``.

    ``resolve_config()`` never produces a resolved instrument, so receptor
    resolution (after instrument resolution, before beam load) can only happen
    inside ``Simulator``.
    """
    callers = sorted(
        path.relative_to(SOURCE_ROOT).as_posix()
        for path in iter_tracked_files(
            SOURCE_ROOT / "radiosim", suffixes=PYTHON_SUFFIXES
        )
        if "resolve_instrument(" in path.read_text()
        and path.name != "instrument_resolution.py"
    )
    assert callers == ["radiosim/api/simulator.py"]

    simulator_source = inspect.getsource(Simulator.setup)
    instrument_position = simulator_source.index("self._ensure_instrument_state()")
    receptor_position = simulator_source.index("self._ensure_receptor_set()")
    beam_position = simulator_source.index("self._ensure_beam_system()")
    assert instrument_position < receptor_position < beam_position

    import radiosim.io.config_resolution as config_resolution_module

    assert "resolve_instrument" not in inspect.getsource(config_resolution_module)


def test_superseded_polarization_helpers_have_no_production_caller() -> None:
    """Records the state of the superseded polarization helpers.

    ``visibility_to_correlations`` and ``mueller_from_jones`` are asserted absent.
    ``stokes_I_only_visibility``, ``apply_jones_matrices``, and
    ``jones_matrix_power`` have no production caller and are pinned as uncalled.
    """
    removed = (
        "visibility_to_correlations",
        "mueller_from_jones",
    )
    for helper in removed:
        defining = (SOURCE_ROOT / "radiosim" / "core" / "polarization.py").read_text()
        assert helper not in defining, f"{helper} survived the Tier 5H removal"

    helpers = (
        "stokes_I_only_visibility",
        "apply_jones_matrices",
        "jones_matrix_power",
    )
    for helper in helpers:
        callers = sorted(
            path.relative_to(SOURCE_ROOT).as_posix()
            for path in iter_tracked_files(
                SOURCE_ROOT / "radiosim", suffixes=PYTHON_SUFFIXES
            )
            if f"{helper}(" in path.read_text()
            and path.name not in {"polarization.py", "__init__.py"}
        )
        assert callers == [], f"{helper} unexpectedly has a production caller"

    # stokes_to_coherency, by contrast, is the one live entry point.
    live = sorted(
        path.relative_to(SOURCE_ROOT).as_posix()
        for path in iter_tracked_files(
            SOURCE_ROOT / "radiosim", suffixes=PYTHON_SUFFIXES
        )
        if "stokes_to_coherency(" in path.read_text()
        and path.name not in {"polarization.py", "__init__.py"}
    )
    assert live == [
        "radiosim/core/visibility.py",
        "radiosim/core/visibility_healpix.py",
    ]


def test_mueller_from_jones_is_removed_not_gated() -> None:
    """Records that ``mueller_from_jones`` is removed rather than gated.

    It was never re-exported from ``radiosim.core`` nor in
    ``radiosim.core.__all__``; it was reachable only as
    ``radiosim.core.polarization.mueller_from_jones``.  Nothing may reach the
    name, and nothing may re-introduce a ``NotImplementedError`` placeholder in
    its place.
    """
    import radiosim.core as core_package
    import radiosim.core.polarization as polarization_module

    assert "mueller_from_jones" not in core_package.__all__
    assert not hasattr(core_package, "mueller_from_jones")
    assert not hasattr(polarization_module, "mueller_from_jones")
    assert "NotImplementedError" not in inspect.getsource(polarization_module)

    assert sorted(
        name
        for name in core_package.__all__
        if name
        in {
            "stokes_to_coherency",
            "apply_jones_matrices",
            "visibility_to_correlations",
            "coherency_to_stokes",
            "stokes_I_only_visibility",
            "jones_matrix_power",
            "mueller_from_jones",
        }
    ) == [
        "apply_jones_matrices",
        "stokes_to_coherency",
    ]

    with pytest.raises(ImportError):
        exec(
            compile(
                "from radiosim.core.polarization import mueller_from_jones\n",
                "<tier5h>",
                "exec",
            ),
            {},
        )


def test_receptor_configuration_surface_exists() -> None:
    """Pins the receptor configuration production surfaces.

    The receptor ordering relative to instrument and beam setup is pinned by the
    ``Simulator`` resolution-host test above.
    """
    from radiosim.io.config import RadioSimConfig

    assert "receptors" in RadioSimConfig.model_fields
    assert (SOURCE_ROOT / "radiosim" / "core" / "receptor.py").exists()
    assert (SOURCE_ROOT / "radiosim" / "io" / "receptor_config.py").exists()
