"""Correlated thermal noise: covariance between products, and strong sources.

The oracle is Isserlis' theorem for a correlator averaging ``N`` samples of
Gaussian voltages with receptor coherence ``R``, written out here entry by
entry: ``E[n_ij n_kl*] = R_ik R_jl* / N`` and ``E[n_ij n_kl] = R_il R_jk* / N``.
"""

from __future__ import annotations

import dataclasses
import itertools
import math
from typing import Any

import numpy as np
import pytest

from radiosim.core.jones.receptor import basis_transform_matrix
from radiosim.core.noise import (
    NOISE_GENERATOR,
    NoiseResolutionError,
    ThermalNoisePlan,
    build_noise_plan,
    complex_unit_normals,
    resolve_receiver,
)
from radiosim.io.noise_config import NoiseConfig
from tests.unit.test_core.test_noise import _reference_normal

CORRELATED = ("baseline_covariance", "array_covariance")
ANTENNAS = (2, 5, 9)
PAIRS = tuple(itertools.combinations_with_replacement(ANTENNAS, 2))
#: Per-receptor SEFDs in Jy, all different.
SEFD = {2: (300.0, 500.0), 5: (400.0, 700.0), 9: (360.0, 440.0)}
WIDTH_HZ = 2.0
TAU_S = 4.0
SAMPLES = WIDTH_HZ * TAU_S


def _config(model: str, **overrides: Any) -> NoiseConfig:
    data: dict[str, Any] = {
        "seed": 20261212,
        "generator": NOISE_GENERATOR,
        "model": model,
        "receiver": {
            "sefd_per_receptor_jy": {
                "antennas": {n: {"x": x, "y": y} for n, (x, y) in SEFD.items()}
            }
        },
        "sky_temperature": "run_autocorrelations",
        "autocorrelations": "noise_and_receiver_bias",
        "store_noiseless": True,
        "weights_export": "sample_count",
    }
    data.update(overrides)
    return NoiseConfig.model_validate(data)


def _plan(
    config: NoiseConfig,
    *,
    times: int,
    channels: int,
    pairs: tuple[tuple[int, int], ...] = PAIRS,
    output_basis: str = "linear_xy",
    internal: dict[tuple[int, int], np.ndarray] | None = None,
) -> ThermalNoisePlan:
    receiver = resolve_receiver(
        config.receiver,
        antenna_numbers=ANTENNAS,
        receptor_feeds=[("x", "y")] * len(ANTENNAS),
        native_is_output_basis=[output_basis == "linear_xy"] * len(ANTENNAS),
        frequencies_hz=1.0e8 + 1.0e6 * np.arange(channels),
        output_transforms=(
            None
            if config.model == "independent"
            else [basis_transform_matrix("linear", output_basis)] * len(ANTENNAS)
        ),
    )
    return build_noise_plan(
        config,
        receiver=receiver,
        pairs=pairs,
        channel_widths_hz=np.full(channels, WIDTH_HZ),
        integration_time_seconds=np.full(times, TAU_S),
        internal_coherences=internal,
    )


def _sky_coherence() -> np.ndarray:
    """A 6x6 receptor coherence of three polarized modes, in Jy.

    Comparable to the receiver power, so every covariance is large.
    """
    rng = np.random.default_rng(11)
    modes = 8.0 * (rng.normal(size=(6, 3)) + 1j * rng.normal(size=(6, 3)))
    return modes @ modes.conj().T


def _cube(
    sky: np.ndarray,
    times: int,
    channels: int,
    pairs: tuple[tuple[int, int], ...] = PAIRS,
) -> np.ndarray:
    index = {number: 2 * position for position, number in enumerate(ANTENNAS)}
    blocks = np.stack(
        [sky[index[p] : index[p] + 2, index[q] : index[q] + 2] for p, q in pairs]
    )
    return np.broadcast_to(
        blocks[None, :, None], (times, len(pairs), channels, 2, 2)
    ).copy()


def _bias(receiver: np.ndarray) -> np.ndarray:
    """The deterministic receiver power of every published product, flattened."""
    index = {number: 2 * position for position, number in enumerate(ANTENNAS)}
    out = np.zeros((len(PAIRS), 4), dtype=np.complex128)
    for row, (p, q) in enumerate(PAIRS):
        if p == q:
            block = receiver[index[p] : index[p] + 2, index[q] : index[q] + 2]
            out[row] = block.reshape(4)
    return out.reshape(-1)


def _assert_moments(samples: np.ndarray, total: np.ndarray, model: str) -> None:
    """Compare both second moments of every two products with Isserlis' theorem.

    ``samples`` is ``(cell, product)`` with the products of ``PAIRS`` in row
    order.  Each deviation is measured in its own standard error, which for
    Gaussian draws is ``sqrt((v_i v_j + |other moment|^2) / cells)``.  With
    200 000 cells and 2 x 300 distinct entries, 5.5 standard errors is passed by
    chance with a probability above ``1 - 5e-5``.
    """
    cells = samples.shape[0]
    labels = [
        (pair, 2 * ANTENNAS.index(pair[0]) + a, 2 * ANTENNAS.index(pair[1]) + b)
        for pair in PAIRS
        for a in range(2)
        for b in range(2)
    ]
    size = len(labels)
    hermitian = np.zeros((size, size), dtype=np.complex128)
    plain = np.zeros((size, size), dtype=np.complex128)
    for m, (pair_m, i, j) in enumerate(labels):
        for n, (pair_n, k, l) in enumerate(labels):  # noqa: E741
            if model == "baseline_covariance" and pair_m != pair_n:
                continue
            hermitian[m, n] = total[i, k] * np.conj(total[j, l]) / SAMPLES
            plain[m, n] = total[i, l] * np.conj(total[j, k]) / SAMPLES
    variance = np.diag(hermitian).real
    product = np.outer(variance, variance)
    for expected, other, measured in (
        (hermitian, plain, samples.T @ samples.conj() / cells),
        (plain, hermitian, samples.T @ samples / cells),
    ):
        error = np.sqrt((product + np.abs(other) ** 2) / cells)
        assert np.max(np.abs(measured - expected) / error) < 5.5
        # The draws resolve what is being tested: the median covariance of two
        # different products of one baseline stands far above its error.
        off = [
            abs(expected[m, n]) / error[m, n]
            for m in range(size)
            for n in range(size)
            if m != n and labels[m][0] == labels[n][0]
        ]
        assert np.median(off) > 30.0


@pytest.mark.parametrize("output_basis", ["linear_xy", "circular_rl"])
@pytest.mark.parametrize("model", CORRELATED)
def test_every_covariance_matches_isserlis_theorem(
    model: str, output_basis: str
) -> None:
    """200 000 cells against the closed form, every product with every other.

    In the circular case the linear receptors are unequal, so the reported
    receiver power itself is correlated between R and L.
    """
    times, channels = 400, 500
    sky = _sky_coherence()
    receiver = np.diag([value / 2.0 for number in ANTENNAS for value in SEFD[number]])
    if output_basis == "circular_rl":
        transform = np.kron(np.eye(3), basis_transform_matrix("linear", output_basis))
        receiver = transform @ receiver @ transform.conj().T
    realisation = _plan(
        _config(model), times=times, channels=channels, output_basis=output_basis
    ).realise(_cube(sky, times, channels))
    samples = realisation.noise.transpose(0, 2, 1, 3).reshape(times * channels, -1)
    samples = samples - _bias(receiver)
    _assert_moments(samples, sky + receiver, model)


@pytest.mark.parametrize("model", CORRELATED)
def test_the_strong_source_term_splits_the_real_and_imaginary_parts(
    model: str,
) -> None:
    """``Var(Re) = (P_p P_q + Re V^2) / 2N``; the independent model has no split."""
    times, channels = 400, 500
    flux = 900.0  # an unpolarized source at the phase centre, I/2 per product
    sky = flux * np.kron(np.ones((3, 3)), np.eye(2)).astype(np.complex128)
    cube = _cube(sky, times, channels)
    cross = PAIRS.index((2, 5))
    power = [flux + SEFD[2][0] / 2.0, flux + SEFD[5][0] / 2.0]
    cells = times * channels
    variances = {}
    for name in (model, "independent"):
        noise = _plan(_config(name), times=times, channels=channels).realise(cube).noise
        xx = noise[:, cross, :, 0]
        variances[name] = (np.mean(xx.real**2), np.mean(xx.imag**2))
    expected = [
        (power[0] * power[1] + sign * flux**2) / (2.0 * SAMPLES) for sign in (1, -1)
    ]
    tolerance = 5.0 * math.sqrt(2.0 / cells)
    np.testing.assert_allclose(variances[model], expected, rtol=tolerance)
    even = power[0] * power[1] / (2.0 * SAMPLES)
    np.testing.assert_allclose(variances["independent"], [even, even], rtol=tolerance)
    # The two models differ by far more than the tolerance.
    assert expected[0] / even > 1.6 and expected[1] / even < 0.4


@pytest.mark.parametrize("model", CORRELATED)
def test_without_the_sky_the_correlated_models_are_the_independent_one(
    model: str,
) -> None:
    """With a diagonal coherence ``L W L^H`` is ``sqrt(P) W sqrt(P)``."""
    cube = _cube(_sky_coherence(), 5, 4)
    plain, drawn = (
        _plan(_config(name, sky_temperature="excluded"), times=5, channels=4).realise(
            cube
        )
        for name in ("independent", model)
    )
    np.testing.assert_allclose(drawn.noise, plain.noise, rtol=1e-14, atol=0.0)
    np.testing.assert_array_equal(drawn.sigma, plain.sigma)


@pytest.mark.parametrize("model", CORRELATED)
def test_the_marginal_sigma_is_the_independent_models(model: str) -> None:
    cube = _cube(_sky_coherence(), 2, 3)
    plain, drawn = (
        _plan(_config(name), times=2, channels=3).realise(cube)
        for name in ("independent", model)
    )
    np.testing.assert_array_equal(drawn.sigma, plain.sigma)


def test_an_array_seeing_one_dominant_source_has_one_common_noise() -> None:
    """``R = v v^H`` gives ``n_ij = g v_i v_j*`` with one real ``g`` per cell.

    The self-noise of an unresolved source is the fluctuation of its own power,
    the same on every baseline once the source's visibility is divided out.
    The receiver is ``1e-12`` of the source here, which bounds the rest by
    about its square root.
    """
    rng = np.random.default_rng(3)
    voltage = np.exp(2j * np.pi * rng.random(6)) * 2.0e7
    sky = np.outer(voltage, voltage.conj())
    noise = (
        _plan(_config("array_covariance"), times=3, channels=4)
        .realise(_cube(sky, 3, 4))
        .noise
    )
    unit = _cube(sky, 3, 4).reshape(3, len(PAIRS), 4, 4)
    ratio = noise / unit
    common = ratio[:, :1, :, :1]
    assert np.all(np.abs(common) > 1e-3)
    np.testing.assert_allclose(ratio, np.broadcast_to(common, ratio.shape), atol=2e-5)
    assert np.max(np.abs(ratio.imag)) < 2e-5


def test_array_noise_does_not_depend_on_the_selection() -> None:
    """A subset with the missing pairs solved internally draws the same noise."""
    sky = _sky_coherence()
    full = _plan(_config("array_covariance"), times=3, channels=4).realise(
        _cube(sky, 3, 4)
    )
    kept = ((2, 9), (5, 5))
    cube = _cube(sky, 3, 4)
    internal = {
        pair: cube[:, index] for index, pair in enumerate(PAIRS) if pair not in kept
    }
    part = _plan(
        _config("array_covariance"), times=3, channels=4, pairs=kept, internal=internal
    ).realise(_cube(sky, 3, 4, kept))
    rows = [PAIRS.index(pair) for pair in kept]
    np.testing.assert_array_equal(part.noise, full.noise[:, rows])
    np.testing.assert_array_equal(part.sigma, full.sigma[:, rows])
    assert part.record["internal_autocorrelation_antennas"] == [2, 9]
    assert part.record["covariance"]["internal_pair_count"] == 4


@pytest.mark.parametrize("model", CORRELATED)
def test_correlated_autos_stay_hermitian(model: str) -> None:
    noise = (
        _plan(_config(model), times=3, channels=4)
        .realise(_cube(_sky_coherence(), 3, 4))
        .noise
    )
    for index, (p, q) in enumerate(PAIRS):
        if p == q:
            assert np.all(noise[:, index, :, [0, 3]].imag == 0.0)
            np.testing.assert_array_equal(
                noise[:, index, :, 2], noise[:, index, :, 1].conj()
            )


@pytest.mark.parametrize("model", CORRELATED)
def test_bias_only_autos_carry_the_reported_receiver_power(model: str) -> None:
    """Linear receptors reported as R and L: the bias is ``H diag(SEFD/2) H^H``.

    The unrotated ``y`` receptor points north and ``x`` east, so a power excess
    in ``y`` is positive Stokes Q and ``RL = LR = (P_y - P_x) / 2``.
    """
    realisation = _plan(
        _config(model, autocorrelations="receiver_bias_only"),
        times=2,
        channels=2,
        output_basis="circular_rl",
    ).realise(_cube(_sky_coherence(), 2, 2))
    x, y = SEFD[2]
    auto = realisation.noise[:, PAIRS.index((2, 2))]
    np.testing.assert_allclose(auto[..., [0, 3]], (x + y) / 4.0, rtol=1e-14)
    np.testing.assert_allclose(auto[..., [1, 2]], (y - x) / 4.0, rtol=1e-14)
    assert np.all(realisation.sigma[:, PAIRS.index((2, 2))] == 0.0)
    assert np.all(realisation.sigma[:, PAIRS.index((2, 5))] > 0.0)


def test_the_auxiliary_lane_is_its_own_counter_range() -> None:
    """Lane 1 is the reference generator at antenna word ``p + 2**30``."""
    drawn = complex_unit_normals(7, 3, 4, 5, 6, 2, lane=1)
    assert complex(drawn) == pytest.approx(
        _reference_normal(7, 3, 4, 5 + 2**30, 6, 2), rel=1e-14
    )
    assert complex(drawn) != complex(complex_unit_normals(7, 3, 4, 5, 6, 2))
    with pytest.raises(ValueError, match="lane"):
        complex_unit_normals(7, 3, 4, 5, 6, 2, lane=2)


@pytest.mark.parametrize("model", CORRELATED)
def test_a_visibility_above_its_powers_is_refused(model: str) -> None:
    """No voltages have such a coherence, so no noise can be drawn for it."""
    cube = _cube(_sky_coherence(), 2, 2)
    cube[:, PAIRS.index((2, 5))] *= 50.0
    with pytest.raises(NoiseResolutionError) as error:
        _plan(_config(model), times=2, channels=2).realise(cube)
    assert error.value.code == "noise_coherence_not_positive"


def test_a_plan_refuses_missing_coherences_and_a_mismatched_receiver() -> None:
    with pytest.raises(ValueError, match="internal coherences are missing"):
        _plan(_config("array_covariance"), times=2, channels=2, pairs=((2, 5),))
    plan = _plan(_config("baseline_covariance"), times=2, channels=2)
    with pytest.raises(ValueError, match="output_transforms"):
        dataclasses.replace(plan, config=_config("independent"))


def test_the_record_names_what_is_correlated() -> None:
    records = {
        model: _plan(_config(model), times=2, channels=2).record()
        for model in ("independent", *CORRELATED)
    }
    assert "covariance" not in records["independent"]
    for model in CORRELATED:
        assert records[model]["covariance"] == {
            "scheme": "radiosim.noise.receptor-wishart.v1",
            "within_baseline": True,
            "between_baselines": model == "array_covariance",
            "internal_pair_count": 0,
        }
