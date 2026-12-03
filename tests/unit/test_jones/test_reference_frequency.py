"""The required ``reference_frequency_hz`` of ``Kd`` and ``X`` (queue row 136).

``Kd_p(nu) = diag(exp(-2 pi i (nu - nu_ref) tau_p0), exp(-2 pi i (nu - nu_ref) tau_p1))``
and ``X_p(nu) = diag(1, exp(i (phi_p + 2 pi (nu - nu_ref) tau_p)))``, as CASA's
``K`` and ``KCROSS`` solutions are referenced to a frequency.  Every oracle is
the ``2x2`` algebra written out here and applied to the clean cube by hand.
"""

from __future__ import annotations

import cmath
import math
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from radiosim.io.config import RadioSimConfig
from tests.fixtures.configs import valid_config_mapping
from tests.unit.test_core.test_jones_resolution import (
    resolve_for,
    solver_components_with_jones,
)
from tests.unit.test_jones.test_leakage import _cube, _selected_pairs

_KD = {0: (2.0e-9, -3.5e-9), 1: (-1.0e-9, 4.0e-9)}
_X = {0: (0.45, 1.5e-9), 1: (-1.2, -2.5e-9)}


def _frequencies(tmp_path) -> np.ndarray:
    return np.asarray(solver_components_with_jones(tmp_path, None)[4], dtype=np.float64)


def _kd_block(reference: float) -> dict[str, Any]:
    return {
        "reference_frequency_hz": reference,
        "per_antenna": [
            {"antenna": antenna, "feed": feed, "delay_s": delay}
            for antenna, delays in _KD.items()
            for feed, delay in enumerate(delays)
        ],
    }


def _x_block(reference: float) -> dict[str, Any]:
    return {
        "reference_frequency_hz": reference,
        "per_antenna": [
            {"antenna": antenna, "phase_rad": phase, "delay_s": delay}
            for antenna, (phase, delay) in _X.items()
        ],
    }


def _kd_matrices(frequencies: np.ndarray, reference: float) -> dict[int, np.ndarray]:
    matrices = {}
    for antenna, delays in _KD.items():
        matrix = np.zeros((frequencies.size, 2, 2), dtype=np.complex128)
        for feed, delay in enumerate(delays):
            matrix[:, feed, feed] = np.exp(
                -2j * np.pi * (frequencies - reference) * delay
            )
        matrices[antenna] = matrix
    return matrices


def _x_matrices(
    frequencies: np.ndarray, reference: float, phase_sign: float = 1.0
) -> dict[int, np.ndarray]:
    matrices = {}
    for antenna, (phase, delay) in _X.items():
        matrix = np.zeros((frequencies.size, 2, 2), dtype=np.complex128)
        matrix[:, 0, 0] = 1.0
        matrix[:, 1, 1] = np.exp(
            1j * (phase_sign * phase + 2.0 * np.pi * (frequencies - reference) * delay)
        )
        matrices[antenna] = matrix
    return matrices


def _corrupted(clean, pairs, matrices) -> np.ndarray:
    expected = np.empty_like(clean)
    for baseline, (p, q) in enumerate(pairs):
        expected[:, baseline] = np.einsum(
            "fij,tfjk,flk->tfil",
            matrices[p],
            clean[:, baseline],
            matrices[q].conjugate(),
        )
    return expected


@pytest.mark.parametrize("reference_index", [0, -1])
def test_kd_phase_is_referenced_to_the_configured_frequency(
    tmp_path, reference_index: int
) -> None:
    frequencies = _frequencies(tmp_path)
    reference = float(frequencies[reference_index])
    clean = _cube(tmp_path, None)
    corrupted = _cube(tmp_path, {"Kd": _kd_block(reference)})

    expected = _corrupted(
        clean, _selected_pairs(tmp_path), _kd_matrices(frequencies, reference)
    )
    np.testing.assert_allclose(corrupted, expected, rtol=1e-12, atol=1e-15)
    # At the reference channel the delays add no phase at all.
    channel = reference_index % frequencies.size
    np.testing.assert_allclose(
        corrupted[:, :, channel], clean[:, :, channel], rtol=1e-12, atol=1e-15
    )


@pytest.mark.parametrize("reference_index", [0, -1])
def test_x_phase_is_the_in_band_phase_at_the_reference(
    tmp_path, reference_index: int
) -> None:
    frequencies = _frequencies(tmp_path)
    reference = float(frequencies[reference_index])
    clean = _cube(tmp_path, None)
    corrupted = _cube(
        tmp_path, {"value_convention": "casa_disk", "X": _x_block(reference)}
    )

    expected = _corrupted(
        clean, _selected_pairs(tmp_path), _x_matrices(frequencies, reference)
    )
    np.testing.assert_allclose(corrupted, expected, rtol=1e-12, atol=1e-15)


def test_pyuvdata_negates_the_x_phase_and_keeps_the_delay_and_reference(
    tmp_path,
) -> None:
    """``phase_rad`` is a phase; ``delay_s`` and ``reference_frequency_hz`` are not."""
    frequencies = _frequencies(tmp_path)
    reference = float(frequencies[-1])
    clean = _cube(tmp_path, None)
    corrupted = _cube(
        tmp_path, {"value_convention": "pyuvdata", "X": _x_block(reference)}
    )

    expected = _corrupted(
        clean,
        _selected_pairs(tmp_path),
        _x_matrices(frequencies, reference, phase_sign=-1.0),
    )
    np.testing.assert_allclose(corrupted, expected, rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("letter", ["Kd", "X"])
def test_the_reference_changes_the_visibilities(tmp_path, letter: str) -> None:
    """Effect: the same delays referenced to two frequencies are two runs."""
    frequencies = _frequencies(tmp_path)
    blocks = {"Kd": _kd_block, "X": _x_block}
    extra = {"value_convention": "casa_disk"} if letter == "X" else {}
    at_zero = _cube(tmp_path, {**extra, letter: blocks[letter](0.0)})
    in_band = _cube(tmp_path, {**extra, letter: blocks[letter](float(frequencies[0]))})

    scale = float(np.max(np.abs(at_zero)))
    assert float(np.max(np.abs(in_band - at_zero))) / scale > 1e-3


@pytest.mark.parametrize("backend_name", ["dask", "jax"])
def test_a_referenced_kd_and_x_have_backend_parity(tmp_path, backend_name: str) -> None:
    from radiosim.core.visibility import calculate_visibility
    from tests.characterization.test_tier6_current_behavior import (
        WORKLOAD_LOCATION,
        WORKLOAD_TIME_GRID,
        _workload_point_sources,
    )
    from tests.unit.test_jones.test_backend_parity import assert_backend_parity

    reference = float(_frequencies(tmp_path)[0])
    jones = {
        "value_convention": "casa_disk",
        "Kd": _kd_block(reference),
        "X": _x_block(reference),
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
# The field: required, refused by name, recorded
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("letter", "block"),
    [
        ("Kd", {"delay_s": 2.0e-9}),
        ("X", {"delay_s": 2.0e-9}),
        # Required even when no delay is set: the owner's rule is "whenever X
        # or Kd is set".
        ("X", {"phase_rad": 0.3}),
    ],
)
def test_a_block_without_a_reference_is_refused_by_name(
    tmp_path, letter: str, block: dict[str, Any]
) -> None:
    data = valid_config_mapping(tmp_path)
    data["jones"] = {letter: block}
    if letter == "X" and "phase_rad" in block:
        data["jones"]["value_convention"] = "casa_disk"

    with pytest.raises(ValidationError) as caught:
        RadioSimConfig.model_validate(data)

    errors = caught.value.errors()
    assert [(error["loc"], error["type"]) for error in errors] == [
        (("jones", letter, "reference_frequency_hz"), "missing")
    ]


@pytest.mark.parametrize(
    ("value", "error_type"),
    [
        (-1.0, "greater_than_equal"),
        (float("inf"), "finite_number"),
        (float("nan"), "finite_number"),
        ("1.0e+8", "float_type"),
        (None, "float_type"),
    ],
)
@pytest.mark.parametrize("letter", ["Kd", "X"])
def test_a_reference_that_is_not_a_finite_non_negative_frequency_is_refused(
    tmp_path, letter: str, value: Any, error_type: str
) -> None:
    data = valid_config_mapping(tmp_path)
    data["jones"] = {letter: {"delay_s": 2.0e-9, "reference_frequency_hz": value}}

    with pytest.raises(ValidationError) as caught:
        RadioSimConfig.model_validate(data)

    assert [(error["loc"], error["type"]) for error in caught.value.errors()] == [
        (("jones", letter, "reference_frequency_hz"), error_type)
    ]


@pytest.mark.parametrize("value", [-1.0, math.inf, math.nan])
def test_the_terms_refuse_an_invalid_reference(value: float) -> None:
    from radiosim.core.jones.crosshand import CrosshandJones
    from radiosim.core.jones.delay import DelayJones

    with pytest.raises(ValueError, match="reference_frequency_hz"):
        DelayJones(delays_s=np.full((1, 2), 1.0e-9), reference_frequency_hz=value)
    with pytest.raises(ValueError, match="reference_frequency_hz"):
        CrosshandJones(
            phases_rad=np.array([0.1]),
            delays_s=np.array([1.0e-9]),
            reference_frequency_hz=value,
        )


def test_the_phasors_are_zero_phase_at_the_reference() -> None:
    from radiosim.core.jones.crosshand import CrosshandJones
    from radiosim.core.jones.delay import DelayJones

    delay = DelayJones(
        delays_s=np.array([[2.0e-9, -3.0e-9]]), reference_frequency_hz=1.5e8
    )
    cross = CrosshandJones(
        phases_rad=np.array([0.7]),
        delays_s=np.array([4.0e-9]),
        reference_frequency_hz=1.5e8,
    )

    assert delay.reference_frequency_hz == 1.5e8
    np.testing.assert_array_equal(delay.phasors_at_frequency(1.5e8), [[1.0, 1.0]])
    assert cross.phasors_at_frequency(1.5e8)[0] == cmath.exp(0.7j)
    # One megahertz above: -2 pi * 1e6 * tau, and phi + 2 pi * 1e6 * tau.
    np.testing.assert_allclose(
        delay.phasors_at_frequency(1.51e8)[0],
        np.exp(-2j * np.pi * 1.0e6 * np.array([2.0e-9, -3.0e-9])),
        rtol=1e-12,
    )
    assert cross.phasors_at_frequency(1.51e8)[0] == pytest.approx(
        cmath.exp(1j * (0.7 + 2.0 * math.pi * 1.0e6 * 4.0e-9)), rel=1e-12
    )


def test_the_reference_is_recorded_and_enters_the_fingerprint(tmp_path) -> None:
    at_zero = resolve_for(
        tmp_path, {"Kd": {"delay_s": 2.0e-9, "reference_frequency_hz": 0.0}}
    )
    in_band = resolve_for(
        tmp_path, {"Kd": {"delay_s": 2.0e-9, "reference_frequency_hz": 1.0e8}}
    )

    assert in_band.provenance.term_snapshots["Kd"]["reference_frequency_hz"] == 1.0e8
    assert at_zero.provenance.term_snapshots["Kd"]["reference_frequency_hz"] == 0.0
    assert at_zero.provenance.jones_sha256 != in_band.provenance.jones_sha256
