"""``jones.value_convention``: which domain typed complex Jones values are written in.

``casa_disk`` values are used as typed.  ``pyuvdata`` values are the complex
conjugate of the internal ones: the pyuvdata ``UVData`` domain (UVH5, hera_sim)
holds ``conj(V_internal)``, and ``conj(J_p B J_q^H) = conj(J_p) conj(B)
conj(J_q)^H``, so a value written there enters the internal chain conjugated.

Every oracle here is the ``2x2`` algebra written out in the test: the clean cube
(no optional term) is corrupted by hand with the matrices the convention says
the typed numbers mean, ``V_pq -> J_p V_pq J_q^H`` (or ``M o V`` for ``M``).
Nothing here asks RadioSim which conjugate to apply.
"""

from __future__ import annotations

import cmath
from typing import Any

import numpy as np
import pytest

from tests.unit.test_core.test_jones_resolution import (
    resolve_for,
    solver_components_with_jones,
)
from tests.unit.test_jones.test_leakage import _cube, _selected_pairs

#: Per-antenna typed values, keyed by antenna number.  Distinct per antenna and
#: per feed so that a conjugate applied on the wrong side, or a feed swap, cannot
#: cancel on any baseline.
_GAIN = {0: ((0.07, 0.4), (-0.05, -1.1)), 1: ((0.12, 2.3), (0.03, 0.6))}
_LEAKAGE = {0: (0.04 + 0.02j, -0.01 + 0.03j), 1: (-0.02 - 0.05j, 0.06 + 0.01j)}
_CROSSHAND = {0: 0.45, 1: -1.2}
_BANDPASS = {
    0: ((1.0 + 0.1j, 0.05 - 0.2j), (0.9 - 0.3j, -0.1 + 0.05j)),
    1: ((1.1 + 0.2j, -0.15 + 0.1j), (0.95 + 0.0j, 0.2 + 0.3j)),
}
_REFERENCE_HZ = 1.0e8
_SCALE_HZ = 2.0e7


def _pair(value: complex) -> list[float]:
    return [value.real, value.imag]


def _gain_block() -> dict[str, Any]:
    return {
        "per_antenna": [
            {
                "antenna": antenna,
                "feed": feed,
                "amplitude_error": amplitude,
                "phase_error_rad": phase,
            }
            for antenna, feeds in _GAIN.items()
            for feed, (amplitude, phase) in enumerate(feeds)
        ]
    }


def _bandpass_model(coefficients: tuple[complex, complex]) -> dict[str, Any]:
    return {
        "kind": "polynomial",
        "coefficients": [_pair(value) for value in coefficients],
        "reference_frequency_hz": _REFERENCE_HZ,
        "scale_frequency_hz": _SCALE_HZ,
    }


def _bandpass_block() -> dict[str, Any]:
    return {
        "model": _bandpass_model(_BANDPASS[0][0]),
        "per_antenna": [
            {"antenna": antenna, "feed": feed, "model": _bandpass_model(coefficients)}
            for antenna, feeds in _BANDPASS.items()
            for feed, coefficients in enumerate(feeds)
        ],
    }


def _leakage_block() -> dict[str, Any]:
    return {
        "d_terms": {"kind": "explicit", "d0": 0.0, "d1": 0.0},
        "per_antenna": [
            {
                "antenna": antenna,
                "feed": feed,
                "d_term": {"kind": "explicit", "d": _pair(value)},
            }
            for antenna, values in _LEAKAGE.items()
            for feed, value in enumerate(values)
        ],
    }


def _crosshand_block(delay_s: float = 0.0) -> dict[str, Any]:
    return {
        "delay_s": delay_s,
        "reference_frequency_hz": 0.0,
        "per_antenna": [
            {"antenna": antenna, "phase_rad": phase}
            for antenna, phase in _CROSSHAND.items()
        ],
    }


_BLOCKS = {
    "G": _gain_block,
    "B": _bandpass_block,
    "D": _leakage_block,
    "X": _crosshand_block,
}


def _typed_matrices(letter: str, frequencies: np.ndarray) -> dict[int, np.ndarray]:
    """Return ``{antenna: (F, 2, 2)}``: the matrices the typed numbers denote as written."""
    count = frequencies.size
    matrices: dict[int, np.ndarray] = {}
    for antenna in (0, 1):
        matrix = np.zeros((count, 2, 2), dtype=np.complex128)
        if letter == "G":
            for feed, (amplitude, phase) in enumerate(_GAIN[antenna]):
                matrix[:, feed, feed] = (1.0 + amplitude) * cmath.exp(1j * phase)
        elif letter == "B":
            x = (frequencies - _REFERENCE_HZ) / _SCALE_HZ
            for feed, (c0, c1) in enumerate(_BANDPASS[antenna]):
                matrix[:, feed, feed] = c0 + c1 * x
        elif letter == "D":
            d0, d1 = _LEAKAGE[antenna]
            matrix[:] = np.array([[1.0, d0], [d1, 1.0]])
        else:
            matrix[:] = np.diag([1.0, cmath.exp(1j * _CROSSHAND[antenna])])
        matrices[antenna] = matrix
    return matrices


def _corrupted(
    clean: np.ndarray,
    pairs: list[tuple[int, int]],
    matrices: dict[int, np.ndarray],
) -> np.ndarray:
    """``J_p V_pq J_q^H`` cell by cell, frequency by frequency."""
    expected = np.empty_like(clean)
    for baseline, (row_p, row_q) in enumerate(pairs):
        expected[:, baseline] = np.einsum(
            "fij,tfjk,flk->tfil",
            matrices[row_p],
            clean[:, baseline],
            matrices[row_q].conjugate(),
        )
    return expected


def _frequencies(tmp_path) -> np.ndarray:
    return np.asarray(solver_components_with_jones(tmp_path, None)[4], dtype=np.float64)


@pytest.mark.parametrize("letter", sorted(_BLOCKS))
def test_pyuvdata_values_enter_the_chain_conjugated(tmp_path, letter: str) -> None:
    """``pyuvdata``: the typed matrix is ``conj(J)``, so the internal factor is ``J``'s conjugate."""
    clean = _cube(tmp_path, None)
    pairs = _selected_pairs(tmp_path)
    frequencies = _frequencies(tmp_path)
    corrupted = _cube(
        tmp_path, {"value_convention": "pyuvdata", letter: _BLOCKS[letter]()}
    )

    typed = _typed_matrices(letter, frequencies)
    internal = {antenna: matrix.conjugate() for antenna, matrix in typed.items()}
    np.testing.assert_allclose(
        corrupted, _corrupted(clean, pairs, internal), rtol=1e-12, atol=1e-15
    )


@pytest.mark.parametrize("letter", sorted(_BLOCKS))
def test_casa_disk_values_enter_the_chain_as_typed(tmp_path, letter: str) -> None:
    """``casa_disk``: the typed matrix is the internal factor itself."""
    clean = _cube(tmp_path, None)
    pairs = _selected_pairs(tmp_path)
    frequencies = _frequencies(tmp_path)
    corrupted = _cube(
        tmp_path, {"value_convention": "casa_disk", letter: _BLOCKS[letter]()}
    )

    np.testing.assert_allclose(
        corrupted,
        _corrupted(clean, pairs, _typed_matrices(letter, frequencies)),
        rtol=1e-12,
        atol=1e-15,
    )


@pytest.mark.parametrize("letter", sorted(_BLOCKS))
def test_the_two_conventions_give_different_visibilities(tmp_path, letter: str) -> None:
    """The effect of the field: one set of typed numbers, two different runs."""
    block = _BLOCKS[letter]()
    as_casa = _cube(tmp_path, {"value_convention": "casa_disk", letter: block})
    as_pyuvdata = _cube(tmp_path, {"value_convention": "pyuvdata", letter: block})

    scale = float(np.max(np.abs(as_casa)))
    assert float(np.max(np.abs(as_pyuvdata - as_casa))) / scale > 1e-3


def test_a_pyuvdata_cross_hand_delay_is_not_negated(tmp_path) -> None:
    """``X`` under ``pyuvdata`` negates ``phase_rad`` only.

    ``delay_s`` is a delay in seconds and is read in the internal convention
    under either setting, exactly as ``Kd.delay_s`` is, so the internal factor
    is ``diag(1, exp(i (-phi + 2 pi nu tau)))`` -- not the plain conjugate of
    the typed ``X``, which would also negate ``tau``.
    """
    delay = 3.0e-9
    clean = _cube(tmp_path, None)
    pairs = _selected_pairs(tmp_path)
    frequencies = _frequencies(tmp_path)
    corrupted = _cube(
        tmp_path,
        {"value_convention": "pyuvdata", "X": _crosshand_block(delay_s=delay)},
    )

    internal = {}
    for antenna, phase in _CROSSHAND.items():
        matrix = np.zeros((frequencies.size, 2, 2), dtype=np.complex128)
        matrix[:, 0, 0] = 1.0
        matrix[:, 1, 1] = np.exp(1j * (-phase + 2.0 * np.pi * frequencies * delay))
        internal[antenna] = matrix
    np.testing.assert_allclose(
        corrupted, _corrupted(clean, pairs, internal), rtol=1e-12, atol=1e-15
    )


def test_a_pyuvdata_closure_error_enters_conjugated_entry_by_entry(tmp_path) -> None:
    """``M`` under ``pyuvdata``: ``V_pq -> conj(M_pq) o V_pq``, same key, same correlation."""
    pairs = _selected_pairs(tmp_path)
    cross = next(pair for pair in pairs if pair[0] != pair[1])
    typed = np.array(
        [[1.02 + 0.03j, 0.97 - 0.05j], [1.01 + 0.04j, 0.96 - 0.02j]],
        dtype=np.complex128,
    )
    clean = _cube(tmp_path, None)
    corrupted = _cube(
        tmp_path,
        {
            "value_convention": "pyuvdata",
            "M": {
                "per_baseline": [
                    {
                        "antennas": list(cross),
                        "matrix": [[_pair(entry) for entry in row] for row in typed],
                    }
                ]
            },
        },
    )

    expected = clean.copy()
    slot = pairs.index(cross)
    expected[:, slot] = typed.conjugate() * clean[:, slot]
    np.testing.assert_allclose(corrupted, expected, rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("backend_name", ["dask", "jax"])
def test_a_pyuvdata_run_has_backend_parity(tmp_path, backend_name: str) -> None:
    """Every governed term under ``pyuvdata`` at once, against the NumPy reference."""
    from radiosim.core.visibility import calculate_visibility
    from tests.characterization.test_tier6_current_behavior import (
        WORKLOAD_LOCATION,
        WORKLOAD_TIME_GRID,
        _workload_point_sources,
    )
    from tests.unit.test_jones.test_backend_parity import assert_backend_parity

    pairs = _selected_pairs(tmp_path)
    cross = next(pair for pair in pairs if pair[0] != pair[1])
    jones = {
        "value_convention": "pyuvdata",
        **{letter: build() for letter, build in _BLOCKS.items()},
        "M": {
            "per_baseline": [
                {
                    "antennas": list(cross),
                    "matrix": [[[1.02, 0.03], [0.97, -0.05]], [[1.01, 0.04], 1.0]],
                }
            ]
        },
    }
    instrument, beam_system, receptors, jones_terms, frequencies = (
        solver_components_with_jones(tmp_path, jones)
    )
    sources = _workload_point_sources(polarized=True, gaussian=False)

    def build(backend):
        return calculate_visibility(
            instrument=instrument,
            beam_system=beam_system,
            source_arrays=sources,
            location=WORKLOAD_LOCATION,
            time_grid=WORKLOAD_TIME_GRID,
            frequencies=frequencies,
            backend=backend,
            receptors=receptors,
            jones_terms=jones_terms,
        )

    assert_backend_parity(build, backend_name=backend_name)


# ---------------------------------------------------------------------------
# The record
# ---------------------------------------------------------------------------


def test_the_record_keeps_the_typed_values_and_names_their_convention(
    tmp_path,
) -> None:
    """Snapshots hold the values as written; only complex blocks carry the label."""
    jones = {
        "value_convention": "pyuvdata",
        "G": {"phase_error_rad": 0.3},
        "Kd": {"reference_frequency_hz": 0.0, "delay_s": 2.0e-9},
        "M": {"matrix": [[1.02, 0.98], [0.98, 1.01]]},
    }
    from radiosim.core.jones_terms import VALUE_CONVENTION_SNAPSHOT_KEY

    resolved = resolve_for(tmp_path, jones)
    snapshots = resolved.provenance.term_snapshots

    assert resolved.value_convention == "pyuvdata"
    assert snapshots["G"][VALUE_CONVENTION_SNAPSHOT_KEY] == "pyuvdata"
    assert snapshots["G"]["phase_error_rad"] == 0.3
    # Kd is outside the convention and M is real here: neither carries the label.
    assert VALUE_CONVENTION_SNAPSHOT_KEY not in snapshots["Kd"]
    assert VALUE_CONVENTION_SNAPSHOT_KEY not in snapshots["M"]


def test_the_convention_enters_the_jones_fingerprint(tmp_path) -> None:
    """The same typed numbers under the two settings are two different runs."""
    block = {"G": {"phase_error_rad": 0.3}}
    as_casa = resolve_for(tmp_path, {"value_convention": "casa_disk", **block})
    as_pyuvdata = resolve_for(tmp_path, {"value_convention": "pyuvdata", **block})

    assert as_casa.value_convention == "casa_disk"
    assert as_pyuvdata.value_convention == "pyuvdata"
    assert as_casa.provenance.jones_sha256 != as_pyuvdata.provenance.jones_sha256


def test_a_run_with_no_complex_value_records_no_convention(tmp_path) -> None:
    """Real-only blocks need no field, record none, and keep their bare snapshots."""
    jones = {
        "G": {"amplitude_error": 0.05, "phase_error_rad": 0.0},
        "D": {"d_terms": {"kind": "ixr", "ixr_db": 20.0}},
        "X": {"reference_frequency_hz": 0.0, "delay_s": 1.0e-9},
    }
    from radiosim.core.jones_terms import VALUE_CONVENTION_SNAPSHOT_KEY

    resolved = resolve_for(tmp_path, jones)

    assert resolved.value_convention is None
    for letter, snapshot in resolved.provenance.term_snapshots.items():
        assert VALUE_CONVENTION_SNAPSHOT_KEY not in snapshot, letter
