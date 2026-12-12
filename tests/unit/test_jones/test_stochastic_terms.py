"""Seeded draws, per-feed time models and gain processes in G, B and Kd.

Every resolved value is compared with the written closed form evaluated on
draws from the independent oracle in ``test_jones_draws``; nothing here reads a
value back from the code under test to build its own expectation.
"""

from __future__ import annotations

import cmath
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from radiosim.core.jones.bandpass import BandpassJones
from radiosim.core.jones.delay import DelayJones
from radiosim.core.jones.gain import GainJones
from radiosim.core.visibility import calculate_visibility
from radiosim.io.config_resolution import ConfigSchemaError
from tests.characterization.test_tier6_current_behavior import (
    WORKLOAD_LOCATION,
    WORKLOAD_TIME_GRID,
    _workload_point_sources,
)
from tests.unit.test_core.test_jones_resolution import (
    resolve_for,
    solver_components_with_jones,
)
from tests.unit.test_jones.test_backend_parity import assert_backend_parity
from tests.unit.test_jones.test_jones_draws import _normal_pair_oracle


def _layout(tmp_path: Path, numbers: tuple[int, ...], name: str) -> dict[str, Any]:
    layout = tmp_path / f"{name}.txt"
    rows = ["Name Number BeamID E N U Diameter"]
    for number in numbers:
        rows.append(f"ANT{number} {number} 0 {14.0 * number} {3.0 * number} 0.0 14.0")
    layout.write_text("\n".join(rows) + "\n")
    return {"instrument": {"source": {"path": str(layout)}}}


def _term(resolved, letter: str):
    return next(term for term in resolved.chain_terms if term.name == letter)


# ---------------------------------------------------------------------------
# G scatter
# ---------------------------------------------------------------------------

_G_SCATTER = {"seed": 271828, "amplitude_sigma": 0.07, "phase_sigma_rad": 0.4}


def test_g_scatter_matches_the_closed_form_on_oracle_draws(tmp_path) -> None:
    numbers = (0, 3, 8)
    resolved = resolve_for(
        tmp_path,
        {
            "G": {
                "amplitude_error": 0.01,
                "phase_error_rad": 0.2,
                "scatter": _G_SCATTER,
                "per_antenna": [{"antenna": 3, "feed": 1, "amplitude_error": -0.05}],
            },
            "value_convention": "casa_disk",
        },
        **_layout(tmp_path, numbers, "three"),
    )
    term = _term(resolved, "G")
    assert isinstance(term, GainJones)
    gains = term.gains_at_time(60676.0)
    for row, number in enumerate(numbers):
        for feed in (0, 1):
            z0, z1 = _normal_pair_oracle(_G_SCATTER["seed"], "G", 0, number, feed, 0)
            amplitude = -0.05 if (number, feed) == (3, 1) else 0.01
            expected = (1.0 + amplitude + 0.07 * z0) * cmath.exp(1j * (0.2 + 0.4 * z1))
            assert abs(gains[row, feed] - expected) <= 4e-16 * abs(expected)


def test_g_scatter_of_an_antenna_survives_removing_another(tmp_path) -> None:
    """Antenna 8's gain is the same whether antenna 3 is in the run or not."""
    block = {"G": {"scatter": _G_SCATTER}}
    full = _term(resolve_for(tmp_path, block, **_layout(tmp_path, (0, 3, 8), "a")), "G")
    part = _term(resolve_for(tmp_path, block, **_layout(tmp_path, (0, 8), "b")), "G")
    np.testing.assert_array_equal(
        part.gains_at_time(60676.0)[1], full.gains_at_time(60676.0)[2]
    )
    np.testing.assert_array_equal(
        part.gains_at_time(60676.0)[0], full.gains_at_time(60676.0)[0]
    )


def test_the_seed_is_required_and_recorded(tmp_path) -> None:
    with pytest.raises(ConfigSchemaError, match="seed"):
        resolve_for(tmp_path, {"G": {"scatter": {"amplitude_sigma": 0.1}}})
    resolved = resolve_for(tmp_path, {"G": {"scatter": _G_SCATTER}})
    snapshot = resolved.provenance.term_snapshots["G"]
    assert snapshot["scatter"]["seed"] == _G_SCATTER["seed"]
    assert snapshot["draw_generator"] == (
        "radiosim.jones-draws.philox4x32-10.box-muller.v1"
    )


def test_a_different_seed_changes_the_fingerprint(tmp_path) -> None:
    one = resolve_for(tmp_path, {"G": {"scatter": _G_SCATTER}})
    two = resolve_for(tmp_path, {"G": {"scatter": {**_G_SCATTER, "seed": 1}}})
    assert one.provenance.jones_sha256 != two.provenance.jones_sha256


@pytest.mark.parametrize(
    "block",
    [
        {"G": {"scatter": {"seed": 1}}},
        {"G": {"scatter": {"seed": 1, "amplitude_sigma": 0.0, "phase_sigma_rad": 0.0}}},
        {
            "G": {
                "fluctuation": {
                    "kind": "ornstein_uhlenbeck",
                    "sampling": "exact",
                    "seed": 1,
                    "correlation_time_hours": 1.0,
                }
            }
        },
        {
            "B": {
                "model": {"kind": "polynomial", "coefficients": [1.1]},
                "scatter": {
                    "seed": 1,
                    "draw": "real",
                    "coefficient_sigmas": [0.0, 0.0],
                    "reference_frequency_hz": 1e8,
                    "scale_frequency_hz": 1e6,
                },
            }
        },
        {
            "Kd": {
                "reference_frequency_hz": 0.0,
                "scatter": {"seed": 1, "delay_sigma_s": 0.0},
            }
        },
    ],
)
def test_a_stochastic_block_with_zero_variance_is_refused(tmp_path, block) -> None:
    """Refused for its variance, not as an unknown key."""
    with pytest.raises(
        ConfigSchemaError,
        match="draws nothing|is a constant|at least one positive|greater than 0",
    ) as caught:
        resolve_for(tmp_path, block)
    assert "Extra inputs" not in str(caught.value)


@pytest.mark.parametrize(
    ("fluctuation", "message"),
    [
        (
            {"kind": "ornstein_uhlenbeck"},
            "ornstein_uhlenbeck fluctuation needs sampling: slot_hold",
        ),
        (
            {"kind": "squared_exponential", "sampling": "exact"},
            "sampling applies to ornstein_uhlenbeck only",
        ),
        (
            {"kind": "ornstein_uhlenbeck", "sampling": "linear"},
            "slot_hold",
        ),
    ],
)
def test_the_process_sampling_choice_is_required_for_ou_only(
    tmp_path, fluctuation, message
) -> None:
    block = {
        "seed": 1,
        "correlation_time_hours": 1.0,
        "amplitude_sigma": 0.1,
        **fluctuation,
    }
    with pytest.raises(ConfigSchemaError, match=message) as caught:
        resolve_for(tmp_path, {"G": {"fluctuation": block}})
    assert "Extra inputs" not in str(caught.value)


def test_exact_and_slot_hold_sampling_agree_on_nodes_and_differ_between(
    tmp_path,
) -> None:
    """tau = 16 s puts the nodes on whole seconds of absolute time.

    The fixture's 1 s grid then lands on nodes, where both readings give the
    node value; half a second later only ``exact`` moves inside the cell.
    """
    slot = _term(resolve_for(tmp_path, {"G": {"fluctuation": _FLUCTUATION}}), "G")
    exact = _term(
        resolve_for(
            tmp_path, {"G": {"fluctuation": {**_FLUCTUATION, "sampling": "exact"}}}
        ),
        "G",
    )
    node = slot._reference_time_mjd
    assert (node * 86400.0) % 1.0 == 0.0
    np.testing.assert_array_equal(exact.gains_at_time(node), slot.gains_at_time(node))
    inside = node + 0.5 / 86400.0
    # slot_hold holds the node value through the cell, up to weight rounding.
    np.testing.assert_allclose(
        slot.gains_at_time(inside), slot.gains_at_time(node), rtol=1e-14
    )
    moved = np.abs(exact.gains_at_time(inside) - exact.gains_at_time(node))
    assert np.all(moved > 1e-6)


def test_the_sampling_choice_enters_the_fingerprint(tmp_path) -> None:
    slot = resolve_for(tmp_path, {"G": {"fluctuation": _FLUCTUATION}})
    exact = resolve_for(
        tmp_path, {"G": {"fluctuation": {**_FLUCTUATION, "sampling": "exact"}}}
    )
    assert slot.provenance.jones_sha256 != exact.provenance.jones_sha256


def test_a_seed_outside_the_carried_range_is_refused(tmp_path) -> None:
    with pytest.raises(ConfigSchemaError, match="seed"):
        resolve_for(tmp_path, {"G": {"scatter": {**_G_SCATTER, "seed": 2**63}}})


# ---------------------------------------------------------------------------
# Per-feed time models
# ---------------------------------------------------------------------------


def test_a_per_feed_time_model_replaces_the_array_model_for_that_feed(
    tmp_path,
) -> None:
    resolved = resolve_for(
        tmp_path,
        {
            "G": {
                "amplitude_error": 0.1,
                "time_model": {"kind": "linear_drift", "rate_per_hour": 0.5},
                "per_antenna": [
                    {
                        "antenna": 1,
                        "feed": 0,
                        "time_model": {
                            "kind": "sinusoidal",
                            "depth": 0.2,
                            "period_hours": 3.0,
                            "phase_rad": 0.7,
                        },
                    }
                ],
            }
        },
    )
    term = _term(resolved, "G")
    assert term.is_time_dependent
    reference = term._reference_time_mjd
    time = reference + 1.75 / 24.0
    # The definition measures dt from the two MJDs, so the oracle does too.
    hours = (time - reference) * 24.0
    gains = term.gains_at_time(time)
    drift = 1.0 + 0.5 * hours
    sine = 1.0 + 0.2 * math.sin(2.0 * math.pi * hours / 3.0 + 0.7)
    np.testing.assert_allclose(gains[0], [1.1 * drift, 1.1 * drift], rtol=1e-12)
    np.testing.assert_allclose(gains[1], [1.1 * sine, 1.1 * drift], rtol=1e-12)


def test_every_feed_overridden_to_constant_is_the_identity(tmp_path) -> None:
    from radiosim.core.jones_errors import IdentityJonesTermError

    with pytest.raises(IdentityJonesTermError):
        resolve_for(
            tmp_path,
            {
                "G": {
                    "time_model": {"kind": "linear_drift", "rate_per_hour": 0.5},
                    "per_antenna": [
                        {"antenna": a, "feed": f, "time_model": {"kind": "constant"}}
                        for a in (0, 1)
                        for f in (0, 1)
                    ],
                }
            },
        )


# ---------------------------------------------------------------------------
# G fluctuation through the resolver
# ---------------------------------------------------------------------------

_FLUCTUATION = {
    "kind": "ornstein_uhlenbeck",
    "sampling": "slot_hold",
    "seed": 31,
    "correlation_time_hours": 16.0 / 3600.0,
    "amplitude_sigma": 0.05,
    "phase_sigma_rad": 0.3,
}


def _time_override(duration_seconds: float) -> dict[str, Any]:
    return {
        "obs_time": {
            "start_time": "2025-01-01T00:00:00",
            "duration_seconds": duration_seconds,
            "time_step_seconds": 1.0,
            "exposure_rule": "full_cadence",
        }
    }


def test_a_fluctuation_on_a_time_subset_gives_the_same_gains(tmp_path) -> None:
    from tests.unit.test_core.test_jones_resolution import simulator_for

    long_sim = simulator_for(
        tmp_path, {"G": {"fluctuation": _FLUCTUATION}}, **_time_override(6.0)
    )
    times = np.asarray(
        long_sim._resolved.observation.time_grid.as_astropy().mjd, dtype=np.float64
    )
    assert times.size == 6
    long_term = _term(
        resolve_for(
            tmp_path, {"G": {"fluctuation": _FLUCTUATION}}, **_time_override(6.0)
        ),
        "G",
    )
    short_term = _term(
        resolve_for(
            tmp_path, {"G": {"fluctuation": _FLUCTUATION}}, **_time_override(2.0)
        ),
        "G",
    )
    for time in times[:2]:
        np.testing.assert_array_equal(
            short_term.gains_at_time(float(time)), long_term.gains_at_time(float(time))
        )
    # And the precomputed grid is what the solver reads: a cache hit, not a
    # recomputation, for each run sample.
    assert set(long_term._fluctuation_by_time) == {float(t) for t in times}


def test_a_fluctuation_value_is_the_written_factor(tmp_path) -> None:
    from radiosim.core.jones.draws import UnitProcess

    term = _term(resolve_for(tmp_path, {"G": {"fluctuation": _FLUCTUATION}}), "G")
    time = term._reference_time_mjd
    amplitude, phase = UnitProcess(
        kind="ornstein_uhlenbeck",
        correlation_time_s=16.0,
        seed=31,
        term="G",
        stream=1,
        sampling="slot_hold",
    ).evaluate(np.array([time]), (0, 1))
    expected = (1.0 + 0.05 * amplitude[:, :, 0]) * np.exp(1j * 0.3 * phase[:, :, 0])
    np.testing.assert_allclose(term.gains_at_time(time), expected, rtol=1e-15)
    assert term.is_time_dependent
    assert not term.is_identity()
    assert not term.is_scalar()
    assert not term.is_unitary()


# ---------------------------------------------------------------------------
# B scatter
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("draw", ["complex", "real"])
def test_b_scatter_matches_the_closed_form_on_oracle_draws(tmp_path, draw) -> None:
    sigmas = [0.04, 0.02, 0.01]
    nu_ref, nu_scale = 1.01e8, 2.0e6
    resolved = resolve_for(
        tmp_path,
        {
            "B": {
                "model": {"kind": "polynomial", "coefficients": [1.0, 0.1]},
                "scatter": {
                    "seed": 77,
                    "draw": draw,
                    "coefficient_sigmas": sigmas,
                    "reference_frequency_hz": nu_ref,
                    "scale_frequency_hz": nu_scale,
                },
            }
        },
        **_layout(tmp_path, (2, 5), "pair"),
    )
    term = _term(resolved, "B")
    assert isinstance(term, BandpassJones)
    for frequency in (1.0e8, 1.01e8, 1.02e8):
        responses = term.responses_at_frequency(frequency)
        # The written base polynomial: x over the band 100-102 MHz.
        x_band = (frequency - 1.01e8) / 1.0e6
        base = 1.0 + 0.1 * x_band
        x = (frequency - nu_ref) / nu_scale
        for row, number in enumerate((2, 5)):
            for feed in (0, 1):
                perturbation = 1.0 + 0.0j
                for order, sigma in enumerate(sigmas):
                    z0, z1 = _normal_pair_oracle(77, "B", 0, number, feed, order)
                    if draw == "complex":
                        coefficient = sigma * complex(z0, z1) / math.sqrt(2.0)
                    else:
                        coefficient = complex(sigma * z0, 0.0)
                    perturbation += coefficient * x**order
                expected = base * perturbation
                assert abs(responses[row, feed] - expected) <= 1e-15 * abs(expected)
                if draw == "real":
                    assert responses[row, feed].imag == 0.0


def test_b_scatter_of_an_antenna_survives_removing_another(tmp_path) -> None:
    block = {
        "B": {
            "model": {"kind": "polynomial", "coefficients": [1.0]},
            "scatter": {
                "seed": 9,
                "draw": "complex",
                "coefficient_sigmas": [0.1, 0.1],
                "reference_frequency_hz": 1e8,
                "scale_frequency_hz": 1e6,
            },
        }
    }
    full = _term(resolve_for(tmp_path, block, **_layout(tmp_path, (0, 4, 6), "a")), "B")
    part = _term(resolve_for(tmp_path, block, **_layout(tmp_path, (6,), "b")), "B")
    np.testing.assert_array_equal(
        part.responses_at_frequency(1.01e8)[0], full.responses_at_frequency(1.01e8)[2]
    )


# ---------------------------------------------------------------------------
# Kd scatter
# ---------------------------------------------------------------------------


def test_kd_scatter_matches_the_closed_form_on_oracle_draws(tmp_path) -> None:
    sigma = 3.0e-9
    nu_ref = 1.0e8
    numbers = (1, 4)
    resolved = resolve_for(
        tmp_path,
        {
            "Kd": {
                "delay_s": 1.0e-9,
                "reference_frequency_hz": nu_ref,
                "scatter": {"seed": 5, "delay_sigma_s": sigma},
            }
        },
        **_layout(tmp_path, numbers, "pair"),
    )
    term = _term(resolved, "Kd")
    assert isinstance(term, DelayJones)
    frequency = 1.02e8
    phasors = term.phasors_at_frequency(frequency)
    for row, number in enumerate(numbers):
        for feed in (0, 1):
            z0, _ = _normal_pair_oracle(5, "Kd", 0, number, feed, 0)
            delay = 1.0e-9 + sigma * z0
            expected = cmath.exp(-2j * math.pi * (frequency - nu_ref) * delay)
            assert abs(phasors[row, feed] - expected) < 1e-13


# ---------------------------------------------------------------------------
# Effect on the visibilities and backend parity
# ---------------------------------------------------------------------------


def _cube(tmp_path, jones, backend=None, **overrides) -> np.ndarray:
    from radiosim.backends import get_backend

    instrument, beam_system, receptors, jones_terms, frequencies = (
        solver_components_with_jones(tmp_path, jones, **overrides)
    )
    chosen = backend or get_backend("numpy")
    return chosen.to_numpy(
        calculate_visibility(
            instrument=instrument,
            beam_system=beam_system,
            source_arrays=_workload_point_sources(polarized=True, gaussian=False),
            location=WORKLOAD_LOCATION,
            time_grid=WORKLOAD_TIME_GRID,
            frequencies=frequencies,
            backend=chosen,
            receptors=receptors,
            jones_terms=jones_terms,
        )
    )


_B_SCATTER = {
    "seed": 3,
    "draw": "complex",
    "coefficient_sigmas": [0.05, 0.05],
    "reference_frequency_hz": 1.01e8,
    "scale_frequency_hz": 1.0e6,
}

_EFFECT_CASES: dict[str, tuple[dict[str, Any] | None, dict[str, Any]]] = {
    "G scatter": (None, {"G": {"scatter": _G_SCATTER}}),
    "G fluctuation": (None, {"G": {"fluctuation": _FLUCTUATION}}),
    "G per-feed time model": (
        {"G": {"amplitude_error": 0.1}},
        {
            "G": {
                "amplitude_error": 0.1,
                "per_antenna": [
                    {
                        "antenna": 1,
                        "feed": 0,
                        "time_model": {"kind": "linear_drift", "rate_per_hour": 3600.0},
                    }
                ],
            }
        },
    ),
    "B scatter": (
        {"B": {"model": {"kind": "polynomial", "coefficients": [1.0, 0.1]}}},
        {
            "B": {
                "model": {"kind": "polynomial", "coefficients": [1.0, 0.1]},
                "scatter": _B_SCATTER,
            }
        },
    ),
    "Kd scatter": (
        {"Kd": {"delay_s": 1e-9, "reference_frequency_hz": 0.0}},
        {
            "Kd": {
                "delay_s": 1e-9,
                "reference_frequency_hz": 0.0,
                "scatter": {"seed": 4, "delay_sigma_s": 5e-9},
            }
        },
    ),
}


@pytest.mark.parametrize("case", sorted(_EFFECT_CASES))
def test_each_new_mode_changes_the_visibilities(tmp_path, case: str) -> None:
    before, after = _EFFECT_CASES[case]
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    baseline = _cube(tmp_path / "a", before)
    perturbed = _cube(tmp_path / "b", after)
    scale = float(np.max(np.abs(baseline)))
    assert scale > 0.0
    assert float(np.max(np.abs(perturbed - baseline))) / scale > 1e-3


_PARITY_JONES: dict[str, Any] = {
    "G": {
        "amplitude_error": 0.02,
        "scatter": _G_SCATTER,
        "fluctuation": _FLUCTUATION,
        "per_antenna": [
            {
                "antenna": 0,
                "feed": 1,
                "time_model": {"kind": "linear_drift", "rate_per_hour": 100.0},
            }
        ],
    },
    "B": {
        "model": {"kind": "polynomial", "coefficients": [1.0, 0.1]},
        "scatter": _B_SCATTER,
    },
    "Kd": {
        "delay_s": 1e-9,
        "reference_frequency_hz": 1e8,
        "scatter": {"seed": 4, "delay_sigma_s": 5e-9},
    },
}


@pytest.mark.parametrize("backend_name", ["dask", "jax"])
def test_the_new_modes_have_backend_parity(tmp_path, backend_name: str) -> None:
    def build(backend):
        return _cube(tmp_path, _PARITY_JONES, backend=backend)

    assert_backend_parity(build, backend_name=backend_name)
