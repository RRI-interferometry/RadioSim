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


#: Every process reading: OU under both samplings, and SE (no sampling).
_VARIANTS = ["ou_slot_hold", "ou_exact", "squared_exponential"]


def _process(variant: str) -> UnitProcess:
    kind, sampling = {
        "ou_slot_hold": ("ornstein_uhlenbeck", "slot_hold"),
        "ou_exact": ("ornstein_uhlenbeck", "exact"),
        "squared_exponential": ("squared_exponential", None),
    }[variant]
    return UnitProcess(
        kind=kind,  # type: ignore[arg-type]
        correlation_time_s=_TAU_S,
        seed=11,
        term="G",
        stream=1,
        sampling=sampling,  # type: ignore[arg-type]
    )


def _samples(variant: str, lags_s: list[float]) -> tuple[np.ndarray, np.ndarray]:
    times = _T0_MJD + np.asarray(lags_s) / 86400.0
    first, second = _process(variant).evaluate(times, tuple(range(_REALISATIONS)))
    # Rows and feeds are independent realisations: 2 x 10000 = 20000.
    return first.reshape(-1, len(lags_s)), second.reshape(-1, len(lags_s))


@pytest.mark.parametrize("variant", _VARIANTS)
def test_a_process_has_zero_mean_and_unit_variance(variant: str) -> None:
    first, second = _samples(variant, [0.0, 37.25])
    count = first.shape[0]
    for sample in (first, second):
        for column in range(sample.shape[1]):
            values = sample[:, column]
            assert abs(float(np.mean(values))) < 5.0 / math.sqrt(count)
            assert abs(float(np.var(values)) - 1.0) < 5.0 * math.sqrt(2.0 / count)


def _ou(lag: float) -> float:
    return math.exp(-abs(lag) / _TAU_S)


@pytest.mark.parametrize(
    ("variant", "lags", "expected"),
    [
        # Node-aligned lags: slot_hold is exact there.
        ("ou_slot_hold", [0.0, 1.0, 4.0, 16.0, 32.0], _ou),
        # Off-node lags inside one cell and across cells.
        ("ou_exact", [0.0, 0.5, 0.9375, 4.25, 16.0, 32.75], _ou),
        (
            "squared_exponential",
            [0.0, 0.5, 4.25, 16.0, 32.75],
            lambda lag: math.exp(-(lag**2) / (2.0 * _TAU_S**2)),
        ),
    ],
)
def test_a_process_has_its_stated_correlation_function(
    variant: str, lags: list[float], expected
) -> None:
    """Sample correlation against the closed form.

    n = 20000 realisations; tolerance ``5 / sqrt(n) = 0.035``.  For
    ``slot_hold`` the lags are lattice multiples, where the definition gives the
    closed form exactly; ``exact`` and SE are exact at every lag (see the
    linear-form test below for the deterministic check).
    """
    first, _ = _samples(variant, lags)
    count = first.shape[0]
    for column, lag in enumerate(lags[1:], start=1):
        measured = float(np.corrcoef(first[:, 0], first[:, column])[0, 1])
        assert abs(measured - expected(lag)) < 5.0 / math.sqrt(count), (lag, measured)


@pytest.mark.parametrize("variant", _VARIANTS)
def test_a_time_subset_reproduces_the_same_values_bit_for_bit(variant: str) -> None:
    # 1.3 s steps put most samples between nodes (the lattice step is 1 s).
    every = _T0_MJD + np.arange(40) * (1.3 / 86400.0)
    subset_index = np.array([5, 6, 17, 39])
    antennas = (0, 4, 9)
    full_first, full_second = _process(variant).evaluate(every, antennas)
    part_first, part_second = _process(variant).evaluate(every[subset_index], antennas)
    np.testing.assert_array_equal(part_first, full_first[:, :, subset_index])
    np.testing.assert_array_equal(part_second, full_second[:, :, subset_index])


def test_an_antenna_subset_reproduces_the_same_values_bit_for_bit() -> None:
    times = _T0_MJD + np.arange(5) / 86400.0
    times = times + 0.4 / 86400.0
    full, _ = _process("ou_exact").evaluate(times, (0, 1, 2))
    part, _ = _process("ou_exact").evaluate(times, (2, 0))
    np.testing.assert_array_equal(part[0], full[2])
    np.testing.assert_array_equal(part[1], full[0])


def test_the_two_process_outputs_and_the_two_feeds_are_independent() -> None:
    first, second = _process("ou_slot_hold").evaluate(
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
        sampling="slot_hold",
    ).evaluate(np.array([time_mjd]), (3,))
    q = time_mjd * 86400.0 / (tau / 16.0)
    lattice = range(math.ceil(q - 640), math.floor(q) + 1)
    weights = [math.exp(-(q - n) / 16.0) for n in lattice]
    draws = [_normal_pair_oracle(4, "G", 1, 3, 0, n)[0] for n in lattice]
    expected = sum(w * z for w, z in zip(weights, draws, strict=True)) / math.sqrt(
        sum(w * w for w in weights)
    )
    assert abs(float(value[0, 0, 0]) - expected) < 1e-12


def _node_value_oracle(seed: int, antenna: int, feed: int, node: int, tau: float):
    lattice = range(node - 640, node + 1)
    weights = [math.exp(-(node - n) / 16.0) for n in lattice]
    draws = [_normal_pair_oracle(seed, "G", 1, antenna, feed, n)[0] for n in lattice]
    return sum(w * z for w, z in zip(weights, draws, strict=True)) / math.sqrt(
        sum(w * w for w in weights)
    )


def test_an_exact_ou_value_matches_its_written_bridge() -> None:
    """One ``exact`` value rebuilt from the oracle draws and the written bridge.

    ``q = k + 0.625 = k + 0.101b``: three levels.  Level ``l`` draws index
    ``l * 2**56 + numerator``; ``b = 1`` keeps the right half.
    """
    tau = 16.0  # h = 1 s, so q is the time in seconds
    node = 60000 * 86400
    q = node + 0.625
    value, _ = UnitProcess(
        kind="ornstein_uhlenbeck",
        correlation_time_s=tau,
        seed=4,
        term="G",
        stream=1,
        sampling="exact",
    ).evaluate(np.array([q / 86400.0]), (3,))
    assert (q / 86400.0) * 86400.0 == q
    left = _node_value_oracle(4, 3, 0, node, tau)
    right = _node_value_oracle(4, 3, 0, node + 1, tau)
    numerator = node
    for level, bit in enumerate((1, 0, 1), start=1):
        midpoint = 2 * numerator + 1
        half_width = 2.0**-level / 16.0
        r = math.exp(-half_width)
        z = _normal_pair_oracle(4, "G", 1, 3, 0, (level << 56) | midpoint)[0]
        m = r * (left + right) / (1 + r * r) + math.sqrt((1 - r * r) / (1 + r * r)) * z
        if bit:
            left, numerator = m, midpoint
        else:
            right, numerator = m, 2 * numerator
    assert abs(float(value[0, 0, 0]) - left) < 1e-12


def _bridge_form(q: float) -> dict[tuple, float]:
    """``u(q)`` as an exact linear form over nodes and bridge draws."""
    k = math.floor(q)
    fraction = q - k
    left: dict[tuple, float] = {("node", k): 1.0}
    right: dict[tuple, float] = {("node", k + 1): 1.0}
    numerator, level = k, 0
    while fraction != 0.0:
        level += 1
        midpoint = 2 * numerator + 1
        half_width = 2.0**-level / 16.0
        r = math.exp(-half_width)
        middle: dict[tuple, float] = {}
        for side in (left, right):
            for key, coefficient in side.items():
                middle[key] = middle.get(key, 0.0) + r / (1 + r * r) * coefficient
        middle[("bridge", level, midpoint)] = math.sqrt((1 - r * r) / (1 + r * r))
        fraction *= 2.0
        if fraction >= 1.0:
            fraction -= 1.0
            left, numerator = middle, midpoint
        else:
            right, numerator = middle, 2 * numerator
    return left


def _node_covariance(lag: int) -> float:
    lag = abs(lag)
    if lag > 640:
        return 0.0
    ratio = math.exp(-1.0 / 16.0)
    norm = sum(ratio ** (2 * x) for x in range(641))
    return sum(ratio**x * ratio ** (x + lag) for x in range(641 - lag)) / norm


def _form_covariance(first: dict, second: dict) -> float:
    total = 0.0
    for key, coefficient in first.items():
        if key[0] == "node":
            for other, other_coefficient in second.items():
                if other[0] == "node":
                    total += (
                        coefficient
                        * other_coefficient
                        * _node_covariance(other[1] - key[1])
                    )
        elif key in second:
            total += coefficient * second[key]
    return total


def test_exact_ou_has_the_ou_correlation_at_every_phase_and_lag() -> None:
    """Deterministic: the covariance of the construction's linear forms.

    7 phases x 129 lags in ``[0, 4 tau]`` near MJD 60000, lattice units
    (``tau = 16``).  The measured worst case on 21 x 1025 is 1.0e-15.
    """
    base = 60000 * 86400.0
    worst = 0.0
    for phase in range(7):
        start = base + phase / 7.0
        first = _bridge_form(start)
        first_variance = _form_covariance(first, first)
        assert abs(first_variance - 1.0) < 1e-14
        for step in range(129):
            end = start + 64.0 * step / 128.0
            second = _bridge_form(end)
            correlation = _form_covariance(first, second) / math.sqrt(
                first_variance * _form_covariance(second, second)
            )
            worst = max(worst, abs(correlation - math.exp(-abs(end - start) / 16.0)))
    assert worst < 1e-14


def test_slot_hold_is_constant_on_each_cell_of_absolute_time() -> None:
    """The documented staircase: one value per ``tau / 16`` cell from MJD 0."""
    cell_start = _T0_MJD  # 60000 days is a whole number of 1 s cells
    inside = cell_start + np.array([0.1, 0.5, 0.9375]) / 86400.0
    following = cell_start + 1.0 / 86400.0
    process = _process("ou_slot_hold")
    values, _ = process.evaluate(inside, (0, 1))
    # Constant up to the rounding of the per-time weights (measured 4.5e-16).
    for column in (1, 2):
        np.testing.assert_allclose(values[:, :, column], values[:, :, 0], rtol=1e-14)
    after, _ = process.evaluate(np.array([following]), (0, 1))
    assert np.all(np.abs(after[:, :, 0] - values[:, :, 0]) > 1e-6)


def test_an_ou_process_needs_a_sampling_choice() -> None:
    with pytest.raises(ValueError, match="needs sampling"):
        UnitProcess(
            kind="ornstein_uhlenbeck",
            correlation_time_s=1.0,
            seed=1,
            term="G",
            stream=1,
            sampling=None,
        )
    with pytest.raises(ValueError, match="no sampling choice"):
        UnitProcess(
            kind="squared_exponential",
            correlation_time_s=1.0,
            seed=1,
            term="G",
            stream=1,
            sampling="exact",
        )


@pytest.mark.parametrize(
    ("kind", "sampling"),
    [
        ("squared_exponential", None),
        ("ornstein_uhlenbeck", "slot_hold"),
        ("ornstein_uhlenbeck", "exact"),
    ],
)
def test_a_value_is_the_same_in_a_short_run_and_a_long_run_at_50_antennas(
    kind, sampling
) -> None:
    """Row 59: every window is summed contiguously, whatever lattice surrounds it.

    On ``be386f8`` numpy laid a large draw array out index-axis first (from 26
    antennas for one 641-point window), so a window's sum ran strided in one
    run and contiguously in another: a squared-exponential value at the same
    time differed by 1.8e-15 between a 2-sample and a 12-hour run.
    """
    from radiosim.core.jones.draws import UnitProcess

    antennas = tuple(range(50))
    process = UnitProcess(
        kind=kind,
        correlation_time_s=900.0,
        seed=7,
        term="G",
        stream=1,
        sampling=sampling,
    )
    long_times = 60676.0 + np.arange(4320) * 10.0 / 86400.0
    if sampling == "exact":
        long_times = long_times[::90]  # keep the per-sample bridge cheap
    short = process.evaluate(long_times[:2], antennas)
    full = process.evaluate(long_times, antennas)
    for part in (0, 1):
        np.testing.assert_array_equal(
            short[part].view(np.uint64), full[part][:, :, :2].view(np.uint64)
        )


def test_the_exact_bridge_draws_are_independent_per_feed_and_antenna() -> None:
    """Row 59: the bridge innovation at a mid-cell time, recovered exactly.

    With ``tau = 16 s`` the cell is 1 s, so a time whose lattice coordinate is
    ``k + 1/2`` is one bridge level from its nodes:
    ``u = s (x + y) + spread z`` with ``s = r / (1 + r^2)``,
    ``spread = sqrt((1 - r^2) / (1 + r^2))``, ``r = exp(-1/32)``.  Solving for
    ``z`` gives the level-1 draw itself.  A bridge that ignored the feed (feed
    1 reusing feed 0's draw) gives correlation 1 between the two feeds' ``z``;
    the row-19 tests did not notice that mutant, because their independence
    checks sit on nodes.
    """
    from radiosim.core.jones.draws import UnitProcess

    process = UnitProcess(
        kind="ornstein_uhlenbeck",
        correlation_time_s=16.0,
        seed=31,
        term="G",
        stream=1,
        sampling="exact",
    )
    assert process.lattice_step_s == 1.0
    target = 60676.0 * 86400.0 + 1234.5
    time = target / 86400.0
    while time * 86400.0 != target:
        time = float(np.nextafter(time, np.inf if time * 86400.0 < target else 0.0))
    antennas = tuple(range(600))
    u0, u1 = process.evaluate(np.array([time]), antennas)
    x0, x1 = process._lattice_values(np.array([target - 0.5]), antennas)
    y0, y1 = process._lattice_values(np.array([target + 0.5]), antennas)
    r = math.exp(-1.0 / 32.0)
    mean_scale = r / (1.0 + r * r)
    spread = math.sqrt(-math.expm1(-2.0 / 32.0) / (1.0 + r * r))
    for u, x, y in ((u0, x0, y0), (u1, x1, y1)):
        z = (u[:, :, 0] - mean_scale * (x[:, :, 0] + y[:, :, 0])) / spread
        assert 0.8 < float(np.var(z)) < 1.2
        feeds = float(np.corrcoef(z[:, 0], z[:, 1])[0, 1])
        neighbours = float(np.corrcoef(z[:-1, 0], z[1:, 0])[0, 1])
        # 600 pairs: one standard error is 0.041, so 0.25 is six of them.
        assert abs(feeds) < 0.25, feeds
        assert abs(neighbours) < 0.25, neighbours
