"""The counter-addressed generator and the stochastic time processes.

The oracle here is an independent scalar transcription of Philox4x32-10, the
SHA-256 key rule and the Box-Muller step, anchored on Random123's published
known-answer vector, so a draw is checked against code that shares nothing
with :mod:`radiosim.core.jones.draws` but the written definition.

Statistical checks state their sample size and tolerance: a mean within
``5 / sqrt(n)``, a variance within ``5 sqrt(2 / n)``, a correlation within
``5 / sqrt(n)`` plus any stated approximation allowance.
"""

from __future__ import annotations

import hashlib
import math

import numpy as np
import pytest

from radiosim.core.jones.draws import (
    JONES_DRAW_GENERATOR,
    UnitProcess,
    draw_key,
    standard_normal_pair,
)

_MASK = 0xFFFFFFFF


def _philox_oracle(counter: tuple[int, int, int, int], key: tuple[int, int]):
    c0, c1, c2, c3 = counter
    k0, k1 = key
    for round_index in range(10):
        if round_index:
            k0 = (k0 + 0x9E3779B9) & _MASK
            k1 = (k1 + 0xBB67AE85) & _MASK
        p0 = 0xD2511F53 * c0
        p1 = 0xCD9E8D57 * c2
        c0, c1, c2, c3 = (
            ((p1 >> 32) ^ c1 ^ k0) & _MASK,
            p1 & _MASK,
            ((p0 >> 32) ^ c3 ^ k1) & _MASK,
            p0 & _MASK,
        )
    return c0, c1, c2, c3


def _normal_pair_oracle(
    seed: int, term: str, stream: int, antenna: int, feed: int, index: int
) -> tuple[float, float]:
    digest = hashlib.sha256(
        b"radiosim.jones.draws.v1" + term.encode() + b"\x00" + seed.to_bytes(8, "big")
    ).digest()
    key = (
        int.from_bytes(digest[0:4], "little"),
        int.from_bytes(digest[4:8], "little"),
    )
    w = _philox_oracle((2 * stream + feed, antenna, index & _MASK, index >> 32), key)
    scale = 2.0**-53
    u1 = ((w[0] >> 5) * 2**26 + (w[1] >> 6)) * scale + 0.5 * scale
    u2 = ((w[2] >> 5) * 2**26 + (w[3] >> 6)) * scale
    radius = math.sqrt(-2.0 * math.log(u1))
    return radius * math.cos(2.0 * math.pi * u2), radius * math.sin(2.0 * math.pi * u2)


def test_the_oracle_reproduces_the_random123_known_answer() -> None:
    """Random123 ``philox4x32_10`` KAT: zero counter, zero key."""
    assert _philox_oracle((0, 0, 0, 0), (0, 0)) == (
        0x6627E8D5,
        0xE169C58D,
        0xBC57AC4C,
        0x9B00DBD8,
    )


@pytest.mark.parametrize(
    ("seed", "term", "stream", "antenna", "feed", "index"),
    [
        (0, "G", 0, 0, 0, 0),
        (12345, "G", 1, 7, 1, 2**40 + 3),
        (2**62, "B", 0, 1023, 0, 5),
        (99, "Kd", 0, 2**31, 1, 0),
    ],
)
def test_a_draw_equals_the_independent_oracle(
    seed: int, term: str, stream: int, antenna: int, feed: int, index: int
) -> None:
    z0, z1 = standard_normal_pair(
        seed, term, stream=stream, antenna=antenna, feed=feed, index=index
    )
    expected = _normal_pair_oracle(seed, term, stream, antenna, feed, index)
    # cos/sin/log may differ from the C library by an ulp; nothing wider.
    np.testing.assert_allclose([float(z0), float(z1)], expected, rtol=1e-14)


def test_the_key_domain_differs_by_term_and_from_the_noise_stage() -> None:
    from radiosim.core.noise import noise_key

    keys = {draw_key(5, "G"), draw_key(5, "B"), draw_key(5, "Kd"), noise_key(5)}
    assert len(keys) == 4
    assert JONES_DRAW_GENERATOR.startswith("radiosim.jones-draws.philox4x32-10")


def test_the_draws_are_standard_normal() -> None:
    """n = 2 x 100000: mean, variance and the z0-z1 correlation."""
    count = 100_000
    z0, z1 = standard_normal_pair(
        2024,
        "G",
        stream=0,
        antenna=np.arange(count) % 50_000,
        feed=0,
        index=np.arange(count) // 50_000,
    )
    for sample in (z0, z1):
        assert abs(float(np.mean(sample))) < 5.0 / math.sqrt(count)
        assert abs(float(np.var(sample)) - 1.0) < 5.0 * math.sqrt(2.0 / count)
        # Fourth moment of a normal is 3; its sample sd is sqrt(96/n).
        assert abs(float(np.mean(sample**4)) - 3.0) < 5.0 * math.sqrt(96.0 / count)
    assert abs(float(np.corrcoef(z0, z1)[0, 1])) < 5.0 / math.sqrt(count)


def test_a_draw_depends_only_on_its_own_counter() -> None:
    """The same counter gives the same value inside any batch shape."""
    full0, full1 = standard_normal_pair(
        3,
        "Kd",
        stream=0,
        antenna=np.arange(10)[:, None],
        feed=np.arange(2)[None, :],
        index=0,
    )
    one0, one1 = standard_normal_pair(3, "Kd", stream=0, antenna=7, feed=1, index=0)
    assert float(full0[7, 1]) == float(one0)
    assert float(full1[7, 1]) == float(one1)


@pytest.mark.parametrize("seed", [-1, 2**63, 1.0, True])
def test_an_out_of_range_seed_is_refused(seed) -> None:
    with pytest.raises(ValueError, match="seed"):
        draw_key(seed, "G")


# ---------------------------------------------------------------------------
# Time processes
# ---------------------------------------------------------------------------

_T0_MJD = 60000.0
#: tau = 16 s puts the lattice step at exactly 1 s.
_TAU_S = 16.0
_REALISATIONS = 10_000


def _process(kind: str) -> UnitProcess:
    return UnitProcess(
        kind=kind,  # type: ignore[arg-type]
        correlation_time_s=_TAU_S,
        seed=11,
        term="G",
        stream=1,
    )


def _samples(kind: str, lags_s: list[float]) -> tuple[np.ndarray, np.ndarray]:
    times = _T0_MJD + np.asarray(lags_s) / 86400.0
    first, second = _process(kind).evaluate(times, tuple(range(_REALISATIONS)))
    # Rows and feeds are independent realisations: 2 x 10000 = 20000.
    return first.reshape(-1, len(lags_s)), second.reshape(-1, len(lags_s))


@pytest.mark.parametrize("kind", ["ornstein_uhlenbeck", "squared_exponential"])
def test_a_process_has_zero_mean_and_unit_variance(kind: str) -> None:
    first, second = _samples(kind, [0.0, 37.25])
    count = first.shape[0]
    for sample in (first, second):
        for column in range(sample.shape[1]):
            values = sample[:, column]
            assert abs(float(np.mean(values))) < 5.0 / math.sqrt(count)
            assert abs(float(np.var(values)) - 1.0) < 5.0 * math.sqrt(2.0 / count)


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        ("ornstein_uhlenbeck", lambda lag: math.exp(-abs(lag) / _TAU_S)),
        (
            "squared_exponential",
            lambda lag: math.exp(-(lag**2) / (2.0 * _TAU_S**2)),
        ),
    ],
)
def test_a_process_has_its_stated_correlation_function(kind: str, expected) -> None:
    """Sample correlation at lags 1, 4, 16 and 32 s against the closed form.

    n = 20000 realisations; tolerance ``5 / sqrt(n) = 0.035``.  For OU the
    lags are lattice multiples, where the definition gives the closed form
    exactly; for SE the measured lattice and truncation error is at most
    3.3e-16, far below the tolerance.
    """
    lags = [0.0, 1.0, 4.0, 16.0, 32.0]
    first, _ = _samples(kind, lags)
    count = first.shape[0]
    for column, lag in enumerate(lags[1:], start=1):
        measured = float(np.corrcoef(first[:, 0], first[:, column])[0, 1])
        assert abs(measured - expected(lag)) < 5.0 / math.sqrt(count), (lag, measured)


@pytest.mark.parametrize("kind", ["ornstein_uhlenbeck", "squared_exponential"])
def test_a_time_subset_reproduces_the_same_values_bit_for_bit(kind: str) -> None:
    every = _T0_MJD + np.arange(40) * (3.0 / 86400.0)
    subset_index = np.array([5, 6, 17, 39])
    antennas = (0, 4, 9)
    full_first, full_second = _process(kind).evaluate(every, antennas)
    part_first, part_second = _process(kind).evaluate(every[subset_index], antennas)
    np.testing.assert_array_equal(part_first, full_first[:, :, subset_index])
    np.testing.assert_array_equal(part_second, full_second[:, :, subset_index])


def test_an_antenna_subset_reproduces_the_same_values_bit_for_bit() -> None:
    times = _T0_MJD + np.arange(5) / 86400.0
    full, _ = _process("ornstein_uhlenbeck").evaluate(times, (0, 1, 2))
    part, _ = _process("ornstein_uhlenbeck").evaluate(times, (2, 0))
    np.testing.assert_array_equal(part[0], full[2])
    np.testing.assert_array_equal(part[1], full[0])


def test_the_two_process_outputs_and_the_two_feeds_are_independent() -> None:
    first, second = _process("ornstein_uhlenbeck").evaluate(
        np.array([_T0_MJD]), tuple(range(_REALISATIONS))
    )
    count = 2 * _REALISATIONS
    assert abs(float(np.corrcoef(first.ravel(), second.ravel())[0, 1])) < 5.0 / (
        math.sqrt(count)
    )
    assert abs(float(np.corrcoef(first[:, 0, 0], first[:, 1, 0])[0, 1])) < 5.0 / (
        math.sqrt(_REALISATIONS)
    )


def test_a_process_value_matches_its_written_definition() -> None:
    """One OU value rebuilt from the oracle draws and the written kernel."""
    tau = 160.0
    time_mjd = _T0_MJD + 12.3456 / 86400.0
    value, _ = UnitProcess(
        kind="ornstein_uhlenbeck",
        correlation_time_s=tau,
        seed=4,
        term="G",
        stream=1,
    ).evaluate(np.array([time_mjd]), (3,))
    q = time_mjd * 86400.0 / (tau / 16.0)
    lattice = range(math.ceil(q - 640), math.floor(q) + 1)
    weights = [math.exp(-(q - n) / 16.0) for n in lattice]
    draws = [_normal_pair_oracle(4, "G", 1, 3, 0, n)[0] for n in lattice]
    expected = sum(w * z for w, z in zip(weights, draws, strict=True)) / math.sqrt(
        sum(w * w for w in weights)
    )
    assert abs(float(value[0, 0, 0]) - expected) < 1e-12
