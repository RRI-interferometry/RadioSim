"""Thermal noise: generator, closed-form statistics, autos, receiver tables, config.

The closed-form checks use RadioSim's ``sum`` convention: a receptor's noise
power is ``SEFD/2``, so a cross-correlation has ``E|n|^2 = SEFD^2 / (4 N)``
with ``N = dnu * tau``, and Stokes I (``XX + YY``) has the textbook
``SEFD / sqrt(2 N)`` complex sigma.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError
from scipy import stats

from radiosim.core.noise import (
    BOLTZMANN_J_PER_K,
    NOISE_GENERATOR,
    OSKAR_NOISE_GENERATOR,
    NoiseResolutionError,
    ResolvedReceiver,
    ThermalNoisePlan,
    build_noise_plan,
    complex_unit_normals,
    noise_key,
    philox4x32_10,
    resolve_receiver,
)
from radiosim.io.config import RadioSimConfig, collect_semantic_issues
from radiosim.io.noise_config import (
    NoiseConfig,
    PerReceptorValueConfig,
    ReceiverConfig,
    ReceiverTableConfig,
)
from tests.fixtures.configs import valid_config_mapping

SEFD = 400.0


def _noise_config(**overrides: Any) -> NoiseConfig:
    data: dict[str, Any] = {
        "seed": 20261208,
        "generator": NOISE_GENERATOR,
        "model": "independent",
        "receiver": {"sefd_per_receptor_jy": SEFD},
        "sky_temperature": "excluded",
        "autocorrelations": "noise_and_receiver_bias",
        "store_noiseless": True,
        "weights_export": "sample_count",
    }
    data.update(overrides)
    return NoiseConfig.model_validate(data)


def _plan(
    config: NoiseConfig,
    *,
    pairs: list[tuple[int, int]],
    antennas: tuple[int, ...] = (0, 1, 2),
    widths: np.ndarray | None = None,
    tau: np.ndarray | None = None,
    channels: int = 3,
    times: int = 4,
    internal: dict[int, np.ndarray] | None = None,
) -> ThermalNoisePlan:
    frequencies = 1.0e8 + 1.0e6 * np.arange(channels)
    return build_noise_plan(
        config,
        receiver=_resolve(config.receiver, antennas, frequencies),
        pairs=pairs,
        channel_widths_hz=np.full(channels, 1.0e5) if widths is None else widths,
        integration_time_seconds=np.full(times, 10.0) if tau is None else tau,
        internal_autocorrelations=internal,
    )


def _resolve(
    receiver: ReceiverConfig,
    antennas: tuple[int, ...],
    frequencies: Any,
    *,
    feeds: tuple[str, str] = ("x", "y"),
    native: bool = True,
) -> ResolvedReceiver:
    """Resolve a receiver for linear antennas reported in their own basis."""
    return resolve_receiver(
        receiver,
        antenna_numbers=antennas,
        receptor_feeds=[feeds] * len(antennas),
        native_is_output_basis=[native] * len(antennas),
        frequencies_hz=np.asarray(frequencies, dtype=np.float64),
    )


def _cube(times: int, baselines: int, channels: int) -> np.ndarray:
    return np.zeros((times, baselines, channels, 2, 2), dtype=np.complex128)


# ------------------------------------------------------------------ generator


@pytest.mark.parametrize(
    ("counter", "key", "expected"),
    [
        # Random123 philox4x32_10 known-answer vectors.
        ((0, 0, 0, 0), (0, 0), (0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8)),
        (
            (0xFFFFFFFF,) * 4,
            (0xFFFFFFFF, 0xFFFFFFFF),
            (0x408F276D, 0x41C83B0E, 0xA20BC7C6, 0x6D5451FD),
        ),
        (
            (0x243F6A88, 0x85A308D3, 0x13198A2E, 0x03707344),
            (0xA4093822, 0x299F31D0),
            (0xD16CFE09, 0x94FDCCEB, 0x5001E420, 0x24126EA1),
        ),
    ],
)
def test_philox4x32_10_matches_the_random123_known_answers(
    counter: tuple[int, ...], key: tuple[int, int], expected: tuple[int, ...]
) -> None:
    words = philox4x32_10([np.array(word) for word in counter], key)
    assert tuple(int(word) for word in words) == expected


def test_the_seed_key_is_pinned() -> None:
    assert noise_key(0) == (420020834, 2600683035)
    assert noise_key(20261208) == (1497200882, 4102919491)
    with pytest.raises(ValueError):
        noise_key(-1)


def test_a_draw_depends_only_on_its_cell() -> None:
    times = np.arange(5)[:, None, None]
    channels = np.arange(7)[None, :, None]
    products = np.arange(4)[None, None, :]
    block = complex_unit_normals(3, times, channels, 4, 9, products)
    single = complex_unit_normals(3, 2, 5, 4, 9, 1)
    assert block[2, 5, 1] == single
    assert complex_unit_normals(4, 2, 5, 4, 9, 1) != single
    assert complex_unit_normals(3, 2, 5, 9, 4, 1) != single


def test_complex_normals_are_circular_unit_gaussians() -> None:
    z = complex_unit_normals(11, np.arange(400_000), 0, 1, 2, 0)
    m = z.size
    assert abs(np.mean(np.abs(z) ** 2) - 1.0) < 5.0 / math.sqrt(m)
    assert abs(np.var(z.real) - 0.5) < 5.0 / math.sqrt(m)
    assert abs(np.var(z.imag) - 0.5) < 5.0 / math.sqrt(m)
    assert abs(np.mean(z.real * z.imag)) < 5.0 / math.sqrt(m)
    # KS on the standardised parts and on |z|^2 ~ Exp(1).
    assert stats.kstest(z.real * math.sqrt(2.0), "norm").pvalue > 1e-3
    assert stats.kstest(z.imag * math.sqrt(2.0), "norm").pvalue > 1e-3
    assert stats.kstest(np.abs(z) ** 2, "expon").pvalue > 1e-3


def _reference_philox4x32_10(
    counter: tuple[int, int, int, int], key: tuple[int, int]
) -> tuple[int, int, int, int]:
    """Random123 ``philox4x32`` with 10 rounds in plain Python integers."""
    mask = 0xFFFFFFFF
    c0, c1, c2, c3 = counter
    k0, k1 = key
    for round_index in range(10):
        if round_index:
            k0 = (k0 + 0x9E3779B9) & mask
            k1 = (k1 + 0xBB67AE85) & mask
        product0 = 0xD2511F53 * c0
        product1 = 0xCD9E8D57 * c2
        c0, c1, c2, c3 = (
            ((product1 >> 32) ^ c1 ^ k0) & mask,
            product1 & mask,
            ((product0 >> 32) ^ c3 ^ k1) & mask,
            product0 & mask,
        )
    return c0, c1, c2, c3


def _reference_normal(
    seed: int, time_index: int, channel_index: int, p: int, q: int, product: int
) -> complex:
    """One draw of the generator, written from its definition in plain floats.

    The key is the first eight bytes of ``SHA-256(b"radiosim.noise.v1" ||
    seed)`` as two little-endian words; the counter is ``(t, f, p, 4q + k)``;
    two 53-bit uniforms, the first shifted by half an ulp; then
    ``z = sqrt(-log u1) * exp(2 pi i u2)``, which has ``E|z|^2 = 1``.
    """
    import cmath
    import hashlib

    digest = hashlib.sha256(b"radiosim.noise.v1" + seed.to_bytes(8, "big")).digest()
    key = (
        int.from_bytes(digest[0:4], "little"),
        int.from_bytes(digest[4:8], "little"),
    )
    w0, w1, w2, w3 = _reference_philox4x32_10(
        (time_index, channel_index, p, 4 * q + product), key
    )
    u1 = ((w0 >> 5) * 2**26 + (w1 >> 6) + 0.5) / 2**53
    u2 = ((w2 >> 5) * 2**26 + (w3 >> 6)) / 2**53
    return math.sqrt(-math.log(u1)) * cmath.exp(2j * math.pi * u2)


@pytest.mark.parametrize(
    "cell",
    [
        (0, 0, 0, 0, 0, 0),
        (20261208, 0, 0, 0, 1, 0),
        (20261208, 3, 7, 1, 2, 3),
        (7, 4095, 1023, 511, 1022, 2),
        (2**63 - 1, 0xFFFFFFFF, 0xFFFFFFFF, 2**30 - 1, 2**30 - 1, 3),
    ],
)
def test_complex_normals_match_a_plain_float_box_muller_reference(
    cell: tuple[int, int, int, int, int, int],
) -> None:
    """Known answers for the normal draws, from an independent reference.

    The reference shares no code with the generator: Philox in Python
    integers, the uniforms and Box-Muller in Python floats.  The two transforms
    are algebraically equal but round differently (``sqrt(-2 log u) /
    sqrt(2)`` against ``sqrt(-log u)``), so they agree to a few ulps.
    """
    expected = _reference_normal(*cell)
    seed, time_index, channel_index, p, q, product = cell
    drawn = complex(
        complex_unit_normals(seed, time_index, channel_index, p, q, product)
    )
    assert abs(drawn.real - expected.real) <= 4e-15 * max(1.0, abs(expected))
    assert abs(drawn.imag - expected.imag) <= 4e-15 * max(1.0, abs(expected))


def test_the_reference_philox_matches_the_vectorised_one() -> None:
    rng = np.random.default_rng(3)
    counters = rng.integers(0, 2**32, size=(64, 4), dtype=np.uint64)
    key = (0x9E3779B9, 0x12345678)
    words = philox4x32_10([counters[:, i] for i in range(4)], key)
    for row in range(counters.shape[0]):
        reference = _reference_philox4x32_10(
            tuple(int(value) for value in counters[row]),  # type: ignore[arg-type]
            key,
        )
        assert tuple(int(word[row]) for word in words) == reference


def test_draws_are_uncorrelated_across_every_counter_field() -> None:
    """Covariance across seed, time, channel, antenna p, antenna q, product."""
    t = np.arange(16)[:, None, None, None, None]
    f = np.arange(8)[None, :, None, None, None]
    p = np.array([0, 2, 7, 11])[None, None, :, None, None]
    q = np.arange(1, 5)[None, None, None, :, None]
    k = np.arange(4)[None, None, None, None, :]
    z = np.stack(
        [complex_unit_normals(seed, t, f, p, q, k) for seed in (5, 6, 2**40 + 3)]
    )
    for axis in range(z.ndim):
        moved = np.moveaxis(z, axis, 0).reshape(z.shape[axis], -1)
        covariance = (moved @ moved.conj().T) / moved.shape[1]
        off = covariance - np.diag(np.diag(covariance))
        assert np.max(np.abs(off)) < 6.0 / math.sqrt(moved.shape[1])
    # The pseudo-covariance E[z z] vanishes too: the draws are circular.
    flat = z.reshape(-1)
    assert abs(np.mean(flat * flat)) < 6.0 / math.sqrt(flat.size)


# ----------------------------------------------------------- closed form, crosses


def test_cross_variance_matches_the_sum_convention_radiometer_equation() -> None:
    times, channels = 2000, 3
    plan = _plan(_noise_config(), pairs=[(0, 1), (0, 2)], times=times)
    realisation = plan.realise(_cube(times, 2, channels))
    n = 1.0e5 * 10.0
    expected = SEFD**2 / (4.0 * n)
    noise = realisation.noise
    for product in range(4):
        cells = noise[:, :, :, product].ravel()
        m = cells.size
        assert abs(np.mean(np.abs(cells) ** 2) / expected - 1.0) < 5.0 * math.sqrt(
            1.0 / m
        )
        # Equal real and imaginary split, uncorrelated parts.
        assert abs(np.var(cells.real) / (expected / 2) - 1.0) < 6.0 * math.sqrt(2.0 / m)
        assert abs(np.var(cells.imag) / (expected / 2) - 1.0) < 6.0 * math.sqrt(2.0 / m)
        assert abs(np.mean(cells.real * cells.imag)) / (expected / 2) < 6.0 / math.sqrt(
            m
        )
    np.testing.assert_allclose(realisation.sigma, math.sqrt(expected), rtol=1e-15)
    # Stokes I in the sum convention: XX + YY has the textbook dual-polarization
    # sensitivity SEFD / sqrt(2 N).
    stokes = (noise[..., 0] + noise[..., 3]).ravel()
    assert abs(
        math.sqrt(np.mean(np.abs(stokes) ** 2)) / (SEFD / math.sqrt(2.0 * n)) - 1.0
    ) < 5.0 / math.sqrt(stokes.size)
    # Chi-square: sum of |n|^2 / (sigma^2/2) over cells is chi2 with 2m dof.
    cells = noise[:, :, :, 1].ravel()
    statistic = float(np.sum(np.abs(cells) ** 2) / (expected / 2.0))
    dof = 2 * cells.size
    assert stats.chi2.sf(statistic, dof) > 1e-4
    assert stats.chi2.cdf(statistic, dof) > 1e-4


def test_sigma_scales_with_each_channel_width_and_integration_time() -> None:
    widths = np.array([1.0e5, 4.0e5, 9.0e5])
    tau = np.array([1.0, 4.0])
    plan = _plan(
        _noise_config(bandwidth_factor=0.5),
        pairs=[(0, 1)],
        widths=widths,
        tau=tau,
        times=2,
    )
    sigma = plan.realise(_cube(2, 1, 3)).sigma
    expected = SEFD / (2.0 * np.sqrt(0.5 * tau[:, None] * widths[None, :]))
    for product in range(4):
        np.testing.assert_allclose(sigma[:, 0, :, product], expected, rtol=1e-15)


def test_noise_on_a_baseline_does_not_depend_on_the_selection() -> None:
    full = _plan(_noise_config(), pairs=[(0, 0), (0, 1), (0, 2), (1, 2)])
    subset = _plan(_noise_config(), pairs=[(1, 2)])
    a = full.realise(_cube(4, 4, 3)).noise[:, 3]
    b = subset.realise(_cube(4, 1, 3)).noise[:, 0]
    assert np.array_equal(a, b)


def test_noise_is_independent_across_baselines() -> None:
    times = 3000
    plan = _plan(_noise_config(), pairs=[(0, 1), (0, 2), (1, 2)], times=times)
    noise = plan.realise(_cube(times, 3, 3)).noise
    flat = np.moveaxis(noise, 1, 0).reshape(3, -1)
    covariance = flat @ flat.conj().T / flat.shape[1]
    scale = covariance[0, 0].real
    off = covariance - np.diag(np.diag(covariance))
    assert np.max(np.abs(off)) / scale < 6.0 / math.sqrt(flat.shape[1])


# --------------------------------------------------------------- autocorrelations


def test_noise_and_receiver_bias_autos_follow_the_wishart_moments() -> None:
    times = 4000
    plan = _plan(_noise_config(), pairs=[(1, 1)], times=times, channels=2)
    realisation = plan.realise(_cube(times, 1, 2))
    noise = realisation.noise[:, 0]
    n = 1.0e5 * 10.0
    power = SEFD / 2.0
    for hand in (0, 3):
        values = noise[:, :, hand]
        assert np.all(values.imag == 0.0)
        assert abs(np.mean(values.real) / power - 1.0) < 6.0 * (
            power / math.sqrt(n)
        ) / (power * math.sqrt(values.size))
        assert abs(np.var(values.real) / (power**2 / n) - 1.0) < 6.0 * math.sqrt(
            2.0 / values.size
        )
    assert np.array_equal(noise[:, :, 2], np.conj(noise[:, :, 1]))
    cross_hand = noise[:, :, 1].ravel()
    assert abs(np.mean(np.abs(cross_hand) ** 2) / (power**2 / n) - 1.0) < 6.0 / (
        math.sqrt(cross_hand.size)
    )
    np.testing.assert_allclose(realisation.sigma[:, 0], power / math.sqrt(n))


def test_receiver_bias_only_autos_carry_the_bias_and_no_noise() -> None:
    plan = _plan(
        _noise_config(autocorrelations="receiver_bias_only"),
        pairs=[(1, 1), (1, 2)],
    )
    realisation = plan.realise(_cube(4, 2, 3))
    auto = realisation.noise[:, 0]
    assert np.all(auto[..., 0] == SEFD / 2.0)
    assert np.all(auto[..., 3] == SEFD / 2.0)
    assert np.all(auto[..., 1] == 0.0) and np.all(auto[..., 2] == 0.0)
    assert np.all(realisation.sigma[:, 0] == 0.0)
    assert np.all(realisation.sigma[:, 1] > 0.0)


# ---------------------------------------------------------------- sky Tsys


def test_sky_temperature_uses_each_antennas_auto_and_the_geometric_mean() -> None:
    config = _noise_config(sky_temperature="run_autocorrelations")
    pairs = [(0, 0), (0, 1), (1, 1)]
    plan = _plan(config, pairs=pairs, antennas=(0, 1), times=2, channels=2)
    cube = _cube(2, 3, 2)
    cube[:, 0, :, 0, 0] = 100.0
    cube[:, 0, :, 1, 1] = 300.0
    cube[:, 2, :, 0, 0] = 50.0
    cube[:, 2, :, 1, 1] = 50.0
    sigma = plan.realise(cube).sigma
    n = 1.0e6
    p0 = np.array([100.0, 300.0]) + SEFD / 2
    p1 = np.array([50.0, 50.0]) + SEFD / 2
    expected = np.sqrt(np.outer(p0, p1).ravel() / n)
    np.testing.assert_allclose(sigma[:, 1], np.broadcast_to(expected, (2, 2, 4)))


def test_internal_autos_give_the_same_noise_as_published_ones() -> None:
    config = _noise_config(sky_temperature="run_autocorrelations")
    powers = {0: np.full((2, 2, 2), 80.0), 1: np.full((2, 2, 2), 20.0)}
    internal = _plan(
        config, pairs=[(0, 1)], antennas=(0, 1), times=2, channels=2, internal=powers
    )
    published = _plan(
        config, pairs=[(0, 0), (0, 1), (1, 1)], antennas=(0, 1), times=2, channels=2
    )
    cube = _cube(2, 3, 2)
    cube[:, 0, :, 0, 0] = cube[:, 0, :, 1, 1] = 80.0
    cube[:, 2, :, 0, 0] = cube[:, 2, :, 1, 1] = 20.0
    a = internal.realise(_cube(2, 1, 2))
    b = published.realise(cube)
    assert np.array_equal(a.noise[:, 0], b.noise[:, 1])
    assert internal.record()["internal_autocorrelation_antennas"] == [0, 1]


def test_a_plan_refuses_missing_internal_autos() -> None:
    with pytest.raises(ValueError, match="internal autocorrelations"):
        _plan(_noise_config(sky_temperature="run_autocorrelations"), pairs=[(0, 1)])


def test_a_nonpositive_system_power_is_refused() -> None:
    plan = _plan(
        _noise_config(sky_temperature="run_autocorrelations"),
        pairs=[(0, 0)],
        antennas=(0,),
    )
    cube = _cube(4, 1, 3)
    cube[..., 0, 0] = -SEFD
    with pytest.raises(NoiseResolutionError, match="nonpositive"):
        plan.realise(cube)


# ----------------------------------------------------------- receiver tables


def _receiver(**fields: Any) -> ReceiverConfig:
    return ReceiverConfig.model_validate(fields)


def test_receiver_temperature_and_area_give_the_sefd() -> None:
    receiver = _resolve(
        _receiver(t_rx_k=50.0, effective_area_m2=150.0),
        (0, 1),
        np.array([1e8]),
    )
    expected = 2 * BOLTZMANN_J_PER_K * 50.0 / 150.0 / 1e-26
    assert receiver.sefd_per_receptor_jy is not None
    assert receiver.sefd_per_receptor_jy.shape == (2, 1, 2)
    np.testing.assert_allclose(receiver.sefd_per_receptor_jy, expected, rtol=1e-15)
    assert receiver.to_snapshot()["quantity"] == "t_rx_k"


def test_inline_tables_resolve_per_antenna_and_per_frequency() -> None:
    receiver = _resolve(
        _receiver(
            sefd_per_receptor_jy={
                "default": 400.0,
                "antennas": {
                    3: {"frequencies_hz": [1e8, 2e8], "values": [500.0, 700.0]}
                },
                "interpolation": "linear",
            }
        ),
        (1, 3),
        np.array([1e8, 1.5e8, 2e8]),
    )
    assert receiver.sefd_per_receptor_jy is not None
    for receptor in (0, 1):
        np.testing.assert_array_equal(
            receiver.sefd_per_receptor_jy[..., receptor],
            [[400.0] * 3, [500.0, 600.0, 700.0]],
        )
    assert not receiver.per_receptor


def test_a_file_table_resolves_like_the_inline_form(tmp_path: Path) -> None:
    table = tmp_path / "sefd.csv"
    table.write_text(
        "# per-antenna SEFD\n"
        "antenna_number,frequency_hz,value\n"
        "*,*,400\n"
        "3,1e8,500\n"
        "3,2e8,700\n"
    )
    receiver = _resolve(
        _receiver(sefd_per_receptor_jy={"file": str(table), "interpolation": "exact"}),
        (1, 3),
        np.array([1e8, 2e8]),
    )
    assert receiver.sefd_per_receptor_jy is not None
    for receptor in (0, 1):
        np.testing.assert_array_equal(
            receiver.sefd_per_receptor_jy[..., receptor],
            [[400.0, 400.0], [500.0, 700.0]],
        )


@pytest.mark.parametrize(
    ("text", "code"),
    [
        ("antenna,frequency_hz,value\n*,*,1\n", "noise_table_header"),
        ("antenna_number,frequency_hz,value\n3,*,1\n3,1e8,2\n", "noise_table_mixed"),
        (
            "antenna_number,frequency_hz,value\n3,1e8,1\n3,1e8,2\n",
            "noise_table_duplicate",
        ),
        ("antenna_number,frequency_hz,value\n*,*,-4\n", "noise_table_value"),
        ("antenna_number,frequency_hz,value\n9,*,4\n", "noise_table_unknown_antenna"),
    ],
)
def test_a_malformed_file_table_is_refused(
    tmp_path: Path, text: str, code: str
) -> None:
    table = tmp_path / "bad.csv"
    table.write_text(text)
    with pytest.raises(NoiseResolutionError) as error:
        _resolve(
            _receiver(
                sefd_per_receptor_jy={"file": str(table), "interpolation": "exact"}
            ),
            (3,),
            np.array([1e8]),
        )
    assert error.value.code == code


@pytest.mark.parametrize(
    ("table", "frequencies", "code"),
    [
        ({"antennas": {0: 400.0}}, [1e8], "noise_table_antenna_missing"),
        (
            {
                "default": {"frequencies_hz": [1e8, 2e8], "values": [1.0, 2.0]},
                "interpolation": "linear",
            },
            [2.5e8],
            "noise_table_extrapolation",
        ),
        (
            {
                "default": {"frequencies_hz": [1e8, 2e8], "values": [1.0, 2.0]},
                "interpolation": "exact",
            },
            [1.5e8],
            "noise_table_channel_missing",
        ),
    ],
)
def test_a_table_that_does_not_cover_the_run_is_refused(
    table: dict[str, Any], frequencies: list[float], code: str
) -> None:
    with pytest.raises(NoiseResolutionError) as error:
        _resolve(
            _receiver(sefd_per_receptor_jy=table),
            (0, 1),
            np.array(frequencies),
        )
    assert error.value.code == code


# ------------------------------------------------------------- strict config


@pytest.mark.parametrize(
    "missing",
    [
        "seed",
        "generator",
        "model",
        "receiver",
        "sky_temperature",
        "store_noiseless",
        "weights_export",
    ],
)
def test_every_required_noise_choice_has_no_default(missing: str) -> None:
    data = _noise_config().model_dump(mode="python")
    del data[missing]
    with pytest.raises(ValidationError):
        NoiseConfig.model_validate(data)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("seed", True),
        ("seed", -1),
        ("seed", 2**63),
        ("seed", 1.0),
        ("store_noiseless", "yes"),
        ("generator", "oskar.philox2x32.v1"),
        ("model", "covariance"),
        ("bandwidth_factor", 0.0),
        ("enabled", False),
    ],
)
def test_bad_noise_values_are_refused(field: str, value: object) -> None:
    data = _noise_config().model_dump(mode="python")
    data[field] = value
    with pytest.raises(ValidationError):
        NoiseConfig.model_validate(data)


@pytest.mark.parametrize(
    "receiver",
    [
        {},
        {"sefd_per_receptor_jy": 400.0, "t_rx_k": 50.0},
        {"t_rx_k": 50.0},
        {"sefd_per_receptor_jy": 400.0, "effective_area_m2": 10.0},
        {"sefd_per_receptor_jy": {"default": 400.0, "interpolation": "linear"}},
        {
            "sefd_per_receptor_jy": {
                "default": {"frequencies_hz": [1e8], "values": [1.0]}
            }
        },
        {"sefd_per_receptor_jy": {"file": "a.csv"}},
        {"sefd_per_receptor_jy": {"default": 1.0, "file": "a.csv"}},
        {
            "sefd_per_receptor_jy": {
                "default": {"frequencies_hz": [2e8, 1e8], "values": [1.0, 2.0]},
                "interpolation": "linear",
            }
        },
    ],
)
def test_contradictory_receiver_inputs_are_refused(receiver: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        ReceiverConfig.model_validate(receiver)


def _document(tmp_path: Path, correlations: str, **noise: Any) -> RadioSimConfig:
    data = _noise_config().model_dump(mode="python")
    data.update(noise)
    data = {key: value for key, value in data.items() if value is not None}
    mapping = valid_config_mapping(
        tmp_path, baseline_selection={"correlations": correlations}
    )
    mapping["noise"] = data
    return RadioSimConfig.model_validate(mapping)


def _codes(config: RadioSimConfig) -> set[str]:
    return {issue.code for issue in collect_semantic_issues(config)}


def test_autocorrelations_are_required_exactly_when_autos_are_published(
    tmp_path: Path,
) -> None:
    assert "noise_autocorrelations_required" in _codes(
        _document(tmp_path, "all", autocorrelations=None)
    )
    assert "noise_autocorrelations_unused" in _codes(_document(tmp_path, "cross"))
    assert not _codes(_document(tmp_path, "cross", autocorrelations=None))
    assert not _codes(_document(tmp_path, "auto"))


def test_inverse_variance_with_noiseless_autos_is_refused(tmp_path: Path) -> None:
    config = _document(
        tmp_path,
        "all",
        autocorrelations="receiver_bias_only",
        weights_export="inverse_variance",
    )
    assert "noise_inverse_variance_without_auto_noise" in _codes(config)


def test_an_absent_noise_section_stays_out_of_the_document_dump(
    tmp_path: Path,
) -> None:
    config = RadioSimConfig.model_validate(valid_config_mapping(tmp_path))
    assert "noise" not in config.model_dump(mode="json")
    noisy = _document(tmp_path, "cross", autocorrelations=None)
    assert noisy.model_dump(mode="json")["noise"]["seed"] == 20261208


# ------------------------------------------------- inline antenna keys, the guide

_GUIDE = (
    Path(__file__).resolve().parents[3] / "docs" / "user_guide" / "thermal_noise.rst"
)


def _yaml_blocks(path: Path) -> list[str]:
    """Return the body of every ``.. code-block:: yaml`` in ``path``, dedented."""
    import textwrap

    lines = path.read_text(encoding="utf-8").splitlines()
    blocks: list[str] = []
    index = 0
    while index < len(lines):
        if lines[index].strip() != ".. code-block:: yaml":
            index += 1
            continue
        index += 1
        body: list[str] = []
        while index < len(lines) and (
            not lines[index].strip() or lines[index].startswith(" ")
        ):
            body.append(lines[index])
            index += 1
        blocks.append(textwrap.dedent("\n".join(body)).strip("\n") + "\n")
    return blocks


def _noise_yaml_text(block: str, complete: str) -> str:
    """Return a whole ``noise:`` section for one guide block.

    A block that shows only ``receiver:`` replaces the receiver of the guide's
    complete section; everything else is the complete section as written.
    """
    import textwrap

    if block.startswith("noise:"):
        return block
    assert block.startswith("receiver:")
    kept: list[str] = []
    skipping = False
    for line in complete.splitlines():
        if line == "  receiver:":
            skipping = True
            kept.append(textwrap.indent(block.rstrip("\n"), "  "))
            continue
        if skipping and line.startswith("    "):
            continue
        skipping = False
        kept.append(line)
    return "\n".join(kept) + "\n"


def test_every_yaml_block_of_the_thermal_noise_guide_loads(tmp_path: Path) -> None:
    """Each guide example loads from YAML text and from the parsed mapping."""
    import yaml

    from radiosim.api.simulator import Simulator
    from radiosim.io.config import load_config
    from radiosim.io.yaml_loader import safe_load

    blocks = _yaml_blocks(_GUIDE)
    assert len(blocks) == 6
    sections = [block for block in blocks if block.startswith("noise:")]
    # The OSKAR example, then the complete section the receiver blocks go into.
    assert [safe_load(block)["noise"]["generator"] for block in sections] == [
        OSKAR_NOISE_GENERATOR,
        NOISE_GENERATOR,
    ]
    complete = sections[-1]
    (tmp_path / "receiver_temperature.csv").write_text(
        "antenna_number,frequency_hz,value\n*,*,50\n3,1.0e8,62\n3,2.0e8,58\n",
        encoding="utf-8",
    )
    base = valid_config_mapping(tmp_path)
    for position, block in enumerate(blocks):
        parsed = safe_load(block)
        assert isinstance(parsed, dict)
        noise_text = _noise_yaml_text(block, complete)
        noise = safe_load(noise_text)["noise"]
        # Through a YAML document, as a user writes it.
        document = tmp_path / f"guide-{position}.yaml"
        document.write_text(
            yaml.safe_dump(base, sort_keys=False) + noise_text, encoding="utf-8"
        )
        from_yaml = load_config(document).runtime.noise
        assert from_yaml is not None
        # Through the parsed mapping, integer antenna keys and all.
        from_mapping = Simulator.from_mapping(
            {**base, "noise": noise}, base_dir=tmp_path
        ).config.noise
        assert from_mapping == from_yaml
        sefd = from_yaml.receiver.sefd_per_receptor_jy
        if block.startswith("receiver:") and "3: 450.0" in block:
            assert isinstance(sefd, ReceiverTableConfig)
            assert sorted(sefd.antennas) == [3, 5]
            assert sefd.antennas[3] == 450.0
        if block.startswith("receiver:") and "x: 380.0" in block:
            assert isinstance(sefd, ReceiverTableConfig)
            assert sefd.antennas[3] == PerReceptorValueConfig(x=380.0, y=455.0)
            assert isinstance(sefd.antennas[5], PerReceptorValueConfig)
        if block.startswith("receiver:") and "{x: 400.0, y: 430.0}" in block:
            assert sefd == PerReceptorValueConfig(x=400.0, y=430.0)


def _inline_mapping(tmp_path: Path, antennas: dict[object, object]) -> dict[str, Any]:
    mapping = valid_config_mapping(tmp_path)
    mapping["noise"] = {
        "seed": 1,
        "generator": NOISE_GENERATOR,
        "model": "independent",
        "receiver": {"sefd_per_receptor_jy": {"default": 400.0, "antennas": antennas}},
        "sky_temperature": "excluded",
        "autocorrelations": "noise_and_receiver_bias",
        "store_noiseless": False,
        "weights_export": "sample_count",
    }
    return mapping


@pytest.mark.parametrize("antennas", [{1: 450.0}, {"1": 450.0}, {0: 380.0, "1": 450.0}])
def test_inline_antenna_keys_load_as_integers(
    tmp_path: Path, antennas: dict[object, object]
) -> None:
    from radiosim.api.simulator import Simulator

    noise = Simulator.from_mapping(
        _inline_mapping(tmp_path, antennas), base_dir=tmp_path
    ).config.noise
    assert noise is not None
    table = noise.receiver.sefd_per_receptor_jy
    assert not isinstance(table, float) and table is not None
    assert all(type(key) is int for key in table.antennas)
    assert table.antennas[1] == 450.0


@pytest.mark.parametrize(
    ("antennas", "error", "code"),
    [
        ({1: 450.0, "1": 460.0}, "parse", "duplicate_antenna_key"),
        ({True: 450.0}, "parse", "invalid_antenna_key"),
        ({1.0: 450.0}, "parse", "invalid_antenna_key"),
        ({"01": 450.0}, "schema", None),
        ({"+1": 450.0}, "schema", None),
        ({" 1": 450.0}, "schema", None),
        ({"1.0": 450.0}, "schema", None),
        ({-1: 450.0}, "schema", None),
        ({2**30: 450.0}, "schema", None),
    ],
)
def test_non_canonical_or_repeated_antenna_keys_are_refused(
    tmp_path: Path, antennas: dict[object, object], error: str, code: str | None
) -> None:
    from radiosim.api.simulator import Simulator
    from radiosim.io.config_resolution import ConfigParseError, ConfigSchemaError

    expected = ConfigParseError if error == "parse" else ConfigSchemaError
    with pytest.raises(expected) as caught:
        Simulator.from_mapping(_inline_mapping(tmp_path, antennas), base_dir=tmp_path)
    if code is not None:
        assert code in {issue.code for issue in caught.value.issues}


def test_the_model_refuses_two_keys_for_one_antenna() -> None:
    from radiosim.io.noise_config import ReceiverTableConfig

    with pytest.raises(ValidationError, match="more than once"):
        ReceiverTableConfig.model_validate(
            {"default": 400.0, "antennas": {3: 450.0, "3": 460.0}}
        )
    table = ReceiverTableConfig.model_validate({"antennas": {"3": 450.0}})
    assert table.antennas == {3: 450.0}
    # A JSON dump keys the table by text; it validates back to the same table.
    assert ReceiverTableConfig.model_validate(table.model_dump(mode="json")) == table


# ------------------------------------------------- separate receptor values

#: Two antennas whose four receptors all differ, in Jy.
RECEPTOR_SEFD = {0: (300.0, 500.0), 1: (400.0, 700.0)}


def _per_receptor_config(**overrides: Any) -> NoiseConfig:
    return _noise_config(
        receiver={
            "sefd_per_receptor_jy": {
                "antennas": {
                    number: {"x": x, "y": y} for number, (x, y) in RECEPTOR_SEFD.items()
                }
            }
        },
        **overrides,
    )


def test_each_product_uses_its_own_two_receptors() -> None:
    """``E|n_ab|^2 = S_pa S_qb / (4 N)`` with four different receptor SEFDs.

    The oracle is the radiometer equation evaluated by hand.  Each product
    has ``M = 2000 * 50 = 1e5`` cells; ``|n|^2`` is exponential (relative
    standard deviation 1), so the sample mean is held to ``5 / sqrt(M)``.
    A parallel-hand auto is real with variance ``P^2 / N``
    (``(n - bias)^2`` has relative standard deviation ``sqrt(2)``) and carries
    its own receptor's bias ``S/2``.
    """
    times, channels = 2000, 50
    plan = _plan(
        _per_receptor_config(),
        pairs=[(0, 1), (0, 0), (1, 1)],
        antennas=(0, 1),
        times=times,
        channels=channels,
    )
    realisation = plan.realise(_cube(times, 3, channels))
    n = 1.0e5 * 10.0
    m = times * channels
    tolerance = 5.0 / math.sqrt(m)
    products = ((0, 0), (0, 1), (1, 0), (1, 1))
    for index, (a, b) in enumerate(products):
        expected = RECEPTOR_SEFD[0][a] * RECEPTOR_SEFD[1][b] / (4.0 * n)
        cells = realisation.noise[:, 0, :, index].ravel()
        assert abs(np.mean(np.abs(cells) ** 2) / expected - 1.0) < tolerance
        np.testing.assert_allclose(
            realisation.sigma[:, 0, :, index], math.sqrt(expected), rtol=1e-15
        )
    # The four products of the cross baseline really differ: 300*400 against
    # 500*700 is a factor 2.9 in variance.
    assert len({float(realisation.sigma[0, 0, 0, k]) for k in range(4)}) == 4
    for baseline, antenna in ((1, 0), (2, 1)):
        x, y = RECEPTOR_SEFD[antenna]
        powers = (x / 2.0, y / 2.0)
        for index, hand in ((0, 0), (3, 1)):
            cells = realisation.noise[:, baseline, :, index].ravel()
            assert np.all(cells.imag == 0.0)
            centred = cells.real - powers[hand]
            assert abs(np.mean(centred**2) / (powers[hand] ** 2 / n) - 1.0) < (
                math.sqrt(2.0) * tolerance
            )
            assert abs(np.mean(centred)) < 5.0 * powers[hand] / math.sqrt(n * m)
        cross_hand = realisation.noise[:, baseline, :, 1].ravel()
        expected = powers[0] * powers[1] / n
        assert abs(np.mean(np.abs(cross_hand) ** 2) / expected - 1.0) < tolerance
        assert np.array_equal(
            realisation.noise[:, baseline, :, 2],
            np.conj(realisation.noise[:, baseline, :, 1]),
        )


def test_the_sky_power_adds_to_each_receptor_separately() -> None:
    plan = _plan(
        _per_receptor_config(sky_temperature="run_autocorrelations"),
        pairs=[(0, 0), (0, 1), (1, 1)],
        antennas=(0, 1),
    )
    cube = _cube(4, 3, 3)
    sky = {0: (20.0, 30.0), 1: (40.0, 50.0)}
    for baseline, antenna in ((0, 0), (2, 1)):
        cube[:, baseline, :, 0, 0] = sky[antenna][0]
        cube[:, baseline, :, 1, 1] = sky[antenna][1]
    realisation = plan.realise(cube)
    n = 1.0e5 * 10.0
    power = {
        antenna: tuple(
            sky[antenna][k] + RECEPTOR_SEFD[antenna][k] / 2.0 for k in (0, 1)
        )
        for antenna in (0, 1)
    }
    for index, (a, b) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
        np.testing.assert_allclose(
            realisation.sigma[:, 1, :, index],
            math.sqrt(power[0][a] * power[1][b] / n),
            rtol=1e-15,
        )


def test_shared_values_keep_the_two_dimensional_record() -> None:
    record = _plan(_noise_config(), pairs=[(0, 1)]).record()["receiver"]
    assert np.asarray(record["sefd_per_receptor_jy"]).shape == (3, 3)
    assert "receptor_values" not in record
    separate = _plan(_per_receptor_config(), pairs=[(0, 1)], antennas=(0, 1)).record()[
        "receiver"
    ]
    assert np.asarray(separate["sefd_per_receptor_jy"]).shape == (2, 3, 2)
    assert separate["receptor_values"] == "per_receptor"
    assert separate["receptor_feeds"] == [["x", "y"], ["x", "y"]]


def test_a_receptor_pair_and_a_shared_value_mix_per_antenna() -> None:
    receiver = _resolve(
        _receiver(
            t_rx_k={"default": 50.0, "antennas": {1: {"r": 40.0, "l": 60.0}}},
            effective_area_m2={"r": 100.0, "l": 200.0},
        ),
        (0, 1),
        [1e8],
        feeds=("r", "l"),
    )
    assert receiver.sefd_per_receptor_jy is not None
    k = 2.0 * BOLTZMANN_J_PER_K / 1e-26
    np.testing.assert_allclose(
        receiver.sefd_per_receptor_jy[:, 0, :],
        [[k * 50.0 / 100.0, k * 50.0 / 200.0], [k * 40.0 / 100.0, k * 60.0 / 200.0]],
        rtol=1e-15,
    )
    assert receiver.per_receptor


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ({"x": 400.0}, "a receptor pair gives exactly x and y"),
        ({"x": 400.0, "l": 300.0}, "a receptor pair gives exactly x and y"),
        (
            {"x": 400.0, "y": 300.0, "r": 200.0, "l": 100.0},
            "a receptor pair gives exactly x and y",
        ),
        (
            {"x": {"frequencies_hz": [1.0e8], "values": [4.0]}, "y": 3.0},
            "a receptor pair with a frequency table needs interpolation",
        ),
    ],
)
def test_a_half_or_mixed_receptor_pair_is_refused(
    value: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        _receiver(sefd_per_receptor_jy=value)


def test_a_pair_must_name_the_antennas_own_feeds() -> None:
    with pytest.raises(NoiseResolutionError) as error:
        _resolve(
            _receiver(sefd_per_receptor_jy={"x": 400.0, "y": 300.0}),
            (0,),
            [1e8],
            feeds=("r", "l"),
        )
    assert error.value.code == "noise_receptor_feed_mismatch"


def test_unequal_receptors_are_refused_on_an_antenna_reported_in_another_basis() -> (
    None
):
    with pytest.raises(NoiseResolutionError) as error:
        _resolve(
            _receiver(sefd_per_receptor_jy={"x": 400.0, "y": 300.0}),
            (0,),
            [1e8],
            native=False,
        )
    assert error.value.code == "noise_receptor_values_basis_transform"
    # Equal values through the pair form are the same physics as a shared
    # value and pass.
    _resolve(
        _receiver(sefd_per_receptor_jy={"x": 400.0, "y": 400.0}),
        (0,),
        [1e8],
        native=False,
    )


def test_a_file_table_with_a_receptor_column_resolves(tmp_path: Path) -> None:
    table = tmp_path / "sefd.csv"
    table.write_text(
        "antenna_number,receptor,frequency_hz,value\n"
        "*,*,*,400\n"
        "3,x,1e8,500\n"
        "3,x,2e8,700\n"
        "3,y,*,450\n"
    )
    receiver = _resolve(
        _receiver(sefd_per_receptor_jy={"file": str(table), "interpolation": "exact"}),
        (1, 3),
        [1e8, 2e8],
    )
    assert receiver.sefd_per_receptor_jy is not None
    np.testing.assert_array_equal(
        receiver.sefd_per_receptor_jy,
        [[[400.0, 400.0], [400.0, 400.0]], [[500.0, 450.0], [700.0, 450.0]]],
    )
    assert receiver.per_receptor


@pytest.mark.parametrize(
    ("rows", "code"),
    [
        ("3,*,*,1\n3,x,*,2\n", "noise_table_mixed_receptors"),
        ("3,x,*,1\n3,r,*,2\n", "noise_table_mixed_receptors"),
        ("3,x,*,1\n", "noise_table_receptor_missing"),
        ("3,z,*,1\n", "noise_table_row"),
        ("3,x,*,1\n3,x,*,2\n3,y,*,1\n", "noise_table_duplicate"),
    ],
)
def test_a_malformed_receptor_column_is_refused(
    tmp_path: Path, rows: str, code: str
) -> None:
    table = tmp_path / "bad.csv"
    table.write_text("antenna_number,receptor,frequency_hz,value\n" + rows)
    with pytest.raises(NoiseResolutionError) as error:
        _resolve(
            _receiver(
                sefd_per_receptor_jy={"file": str(table), "interpolation": "exact"}
            ),
            (3,),
            [1e8],
        )
    assert error.value.code == code


# ------------------------------------------------- the plan's own checks


def test_a_plan_refuses_a_generator_it_does_not_implement() -> None:
    config = _noise_config().model_copy(update={"generator": "oskar.philox2x32.v1"})
    receiver = _resolve(config.receiver, (0, 1), [1e8])
    with pytest.raises(NoiseResolutionError) as error:
        ThermalNoisePlan(
            config=config,
            receiver=receiver,
            pairs=((0, 1),),
            integration_time_seconds=np.ones(1),
            channel_widths_hz=np.ones(1),
            internal_autocorrelations={},
        )
    assert error.value.code == "noise_generator_unknown"


def test_a_plan_refuses_a_receiver_whose_beam_area_is_pending() -> None:
    config = _noise_config(
        receiver={"t_rx_k": 50.0, "effective_area_m2": "from_beam_solid_angle"}
    )
    receiver = _resolve(config.receiver, (0, 1), [1e8])
    assert not receiver.complete
    with pytest.raises(ValueError, match="not resolved"):
        build_noise_plan(
            config,
            receiver=receiver,
            pairs=[(0, 1)],
            channel_widths_hz=np.ones(1),
            integration_time_seconds=np.ones(1),
        )
