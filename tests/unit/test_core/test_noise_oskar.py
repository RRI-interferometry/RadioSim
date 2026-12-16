"""OSKAR's noise generator: reference draws, counter layout, sigma, refusals.

The reference table was written by OSKAR 2.12.3-dev (commit a31fa3eb, double
precision, CPU, macOS arm64), so this file needs no OSKAR.  The runs had four
stations with different rms, three channels, five times and blocks of two
channels and two times, with the only source below the horizon: the stored
values are the noise alone, in Jy, in OSKAR's own convention (twice RadioSim's).
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from radiosim.core.noise import (
    NOISE_GENERATOR,
    OSKAR_NOISE_GENERATOR,
    NoiseRealisation,
    NoiseUnsupportedError,
    build_noise_plan,
    oskar_draw_index,
    oskar_unit_normals,
    resolve_receiver,
)
from radiosim.io.config import RadioSimConfig, collect_semantic_issues
from radiosim.io.noise_config import NoiseConfig
from tests.fixtures.configs import valid_config_mapping

STATIONS = 4
TIMES = 5
BANDWIDTH_HZ = 9.7e4
TIME_AVERAGE_S = 8.0
SEED = 20261212
FREQUENCIES_HZ = np.array([1.00e8, 1.01e8, 1.02e8])
#: The rms OSKAR read for each station and channel.
RMS_JY = np.array(
    [[0.31 + 0.07 * s + 0.013 * c for c in range(3)] for s in range(STATIONS)]
)

#: (autocorrelations, time, channel, station 1, station 2, (Re XX, Im XX, ...
#: Im YY)).  The first mode is a tracking run with the bandwidth and time
#: average set; the second is a drift scan of the same settings.
OSKAR_NOISE: list[tuple[str, int, int, int, int, tuple[float, ...]]] = [
    (
        "oskar_noise_and_bias",
        0,
        0,
        0,
        1,
        (
            -0.3279758647640175,
            0.0839519858849834,
            -0.03102718133937271,
            -0.12313595015105873,
            0.07987291361414504,
            0.11036569241119015,
            -0.29878274183741255,
            0.2228552170605916,
        ),
    ),
    (
        "oskar_noise_and_bias",
        0,
        0,
        2,
        3,
        (
            0.4541283556451667,
            0.1609388323516,
            0.21989134038273966,
            0.18730332926251292,
            -0.39844613173465604,
            -0.597805834731966,
            0.39151988465430604,
            -0.5763893576227653,
        ),
    ),
    (
        "oskar_noise_and_bias",
        0,
        0,
        0,
        0,
        (
            545.3572141849274,
            0.0,
            0.7992378791736698,
            -0.8092341272060659,
            -0.18089492151997547,
            -0.9208536549999025,
            546.2858636080323,
            0.0,
        ),
    ),
    (
        "oskar_noise_and_bias",
        0,
        0,
        3,
        3,
        (
            916.1709688204454,
            0.0,
            -0.03140936710331406,
            -0.7112675959606121,
            0.26352906478807087,
            -0.11376636063061679,
            915.4752356487309,
            0.0,
        ),
    ),
    (
        "oskar_noise_and_bias",
        4,
        1,
        0,
        1,
        (
            -0.19815634852296513,
            0.27314345503821014,
            -0.23084556483717336,
            0.18190406199652503,
            -0.0013610027948345418,
            -0.5743518297170968,
            0.32804016575838346,
            0.5446337974485344,
        ),
    ),
    (
        "oskar_noise_and_bias",
        4,
        1,
        2,
        3,
        (
            -0.33458103414495116,
            -0.8179267625982033,
            -0.26909123726335665,
            0.020905289096940435,
            0.8502603943014148,
            0.17344720303977784,
            -0.2115809518018478,
            -0.013484914690712398,
        ),
    ),
    (
        "oskar_noise_and_bias",
        4,
        1,
        0,
        0,
        (
            569.2328318168479,
            0.0,
            -0.3903206771198937,
            0.08315823390040053,
            0.04003491723673142,
            0.004681244131462167,
            568.3782570622764,
            0.0,
        ),
    ),
    (
        "oskar_noise_and_bias",
        4,
        1,
        3,
        3,
        (
            940.7235884819863,
            0.0,
            0.24142760297671145,
            0.3910930533163338,
            -0.4982085050057657,
            -0.3556301189854122,
            938.1561543758176,
            0.0,
        ),
    ),
    (
        "oskar_noise_only",
        0,
        0,
        0,
        0,
        (
            -0.8061313445944749,
            0.0,
            0.7992378791736698,
            -0.8092341272060659,
            -0.18089492151997547,
            -0.9208536549999025,
            0.12251807851031778,
            0.0,
        ),
    ),
    (
        "oskar_noise_only",
        0,
        0,
        3,
        3,
        (
            0.026002125763251734,
            0.0,
            -0.03140936710331406,
            -0.7112675959606121,
            0.26352906478807087,
            -0.11376636063061679,
            -0.6697310459512419,
            0.0,
        ),
    ),
    (
        "oskar_noise_only",
        4,
        1,
        0,
        0,
        (
            0.16586211995876254,
            0.0,
            -0.3903206771198937,
            0.08315823390040053,
            0.04003491723673142,
            0.004681244131462167,
            -0.6887126346128106,
            0.0,
        ),
    ),
    (
        "oskar_noise_only",
        4,
        1,
        3,
        3,
        (
            1.6749976199370846,
            0.0,
            0.24142760297671145,
            0.3910930533163338,
            -0.4982085050057657,
            -0.3556301189854122,
            -0.892436486231686,
            0.0,
        ),
    ),
]


def _config(**overrides: Any) -> NoiseConfig:
    data: dict[str, Any] = {
        "seed": SEED,
        "generator": OSKAR_NOISE_GENERATOR,
        "model": "independent",
        "receiver": {"sefd_per_receptor_jy": 400.0},
        "sky_temperature": "excluded",
        "autocorrelations": "oskar_noise_and_bias",
        "store_noiseless": True,
        "weights_export": "sample_count",
    }
    data.update(overrides)
    return NoiseConfig.model_validate(data)


def _plan(
    config: NoiseConfig,
    *,
    antennas: tuple[int, ...],
    pairs: list[tuple[int, int]],
    frequencies: np.ndarray = FREQUENCIES_HZ,
    widths: np.ndarray | None = None,
    tau: np.ndarray | None = None,
    times: int = TIMES,
    feeds: tuple[str, str] = ("x", "y"),
    native: bool = True,
) -> Any:
    return build_noise_plan(
        config,
        receiver=resolve_receiver(
            config.receiver,
            antenna_numbers=antennas,
            receptor_feeds=[feeds] * len(antennas),
            native_is_output_basis=[native] * len(antennas),
            frequencies_hz=frequencies,
        ),
        pairs=pairs,
        channel_widths_hz=(
            np.full(frequencies.size, BANDWIDTH_HZ) if widths is None else widths
        ),
        integration_time_seconds=(
            np.full(times, TIME_AVERAGE_S) if tau is None else tau
        ),
        frequencies_hz=frequencies,
    )


def _realise(plan: Any) -> NoiseRealisation:
    shape = (
        plan.integration_time_seconds.size,
        len(plan.pairs),
        plan.channel_widths_hz.size,
        2,
        2,
    )
    return plan.realise(np.zeros(shape, dtype=np.complex128))


def _oskar_run(
    mode: str, antennas: tuple[int, ...], pairs: list[tuple[int, int]]
) -> NoiseRealisation:
    sefd = RMS_JY * math.sqrt(2.0 * BANDWIDTH_HZ * TIME_AVERAGE_S)
    table = {
        number: {
            "frequencies_hz": FREQUENCIES_HZ.tolist(),
            "values": sefd[index].tolist(),
        }
        for index, number in enumerate(antennas)
    }
    config = _config(
        autocorrelations=mode,
        receiver={
            "sefd_per_receptor_jy": {"antennas": table, "interpolation": "exact"}
        },
    )
    return _realise(_plan(config, antennas=antennas, pairs=pairs))


@pytest.mark.parametrize(
    "antennas",
    [(0, 1, 2, 3), (3, 17, 20, 41)],
    ids=["numbered_from_zero", "gapped_numbers"],
)
def test_the_noise_is_the_one_oskar_wrote(antennas: tuple[int, ...]) -> None:
    """Every stored OSKAR value, to eight units of float64 rounding.

    Measured on macOS arm64: at most 2 units in the last place.  The margin is
    for a C library whose log, sin or cos rounds another way.
    """
    pairs = [(p, q) for i, p in enumerate(antennas) for q in antennas[i:]]
    runs = {
        mode: _oskar_run(mode, antennas, pairs).noise
        for mode in ("oskar_noise_and_bias", "oskar_noise_only")
    }
    for mode, time, channel, first, second, values in OSKAR_NOISE:
        baseline = pairs.index((antennas[first], antennas[second]))
        ours = 2.0 * runs[mode][time, baseline, channel]
        np.testing.assert_allclose(
            np.stack([ours.real, ours.imag], axis=-1).ravel(),
            values,
            rtol=8.0 * np.finfo(np.float64).eps,
            atol=0.0,
        )


def test_the_draw_index_follows_oskars_loops() -> None:
    expected: dict[tuple[int, int], int] = {}
    for first in range(7):
        for second in range(first + 1, 7):
            expected[(first, second)] = len(expected)
    for station in range(7):
        expected[(station, station)] = len(expected)
    for (first, second), index in expected.items():
        assert oskar_draw_index(7, first, second) == index
    with pytest.raises(ValueError):
        oskar_draw_index(7, 3, 2)


def test_a_baselines_noise_does_not_depend_on_the_selection() -> None:
    antennas = (0, 1, 2, 3)
    pairs = [(p, q) for p in antennas for q in antennas[p:]]
    full = _oskar_run("oskar_noise_and_bias", antennas, pairs)
    some = _oskar_run("oskar_noise_and_bias", antennas, [(1, 3), (2, 2)])
    for position, pair in enumerate([(1, 3), (2, 2)]):
        assert np.array_equal(some.noise[:, position], full.noise[:, pairs.index(pair)])


def test_the_sigma_is_the_spread_of_what_is_drawn() -> None:
    """Over 40 000 cells, each product's spread is the recorded sigma.

    An autocorrelation's cross hands carry ``sqrt(2)`` times the radiometer
    equation's sigma, and its XY and YX are separate draws.
    """
    cells = 40_000
    sefd = 400.0
    plan = _plan(
        _config(autocorrelations="oskar_noise_only"),
        antennas=(0, 1),
        pairs=[(0, 0), (0, 1)],
        frequencies=np.array([1.0e8]),
        times=cells,
    )
    run = _realise(plan)
    noise, sigma = run.noise[:, :, 0], run.sigma[0, :, 0]
    base = 0.5 * sefd / math.sqrt(BANDWIDTH_HZ * TIME_AVERAGE_S)
    root = math.sqrt(2.0)
    np.testing.assert_allclose(
        sigma, base * np.array([[1.0, root, root, 1.0], [1.0] * 4]), rtol=1e-15
    )
    power = np.mean(np.abs(noise) ** 2, axis=0)
    # A real Gaussian's power has relative variance 2, a complex one's 1.
    assert np.all(np.abs(power / sigma**2 - 1.0) < 5.0 * math.sqrt(2.0 / cells))
    hands = np.mean(noise[:, 0, 1] * noise[:, 0, 2]) / (2.0 * base**2)
    assert abs(hands) < 5.0 / math.sqrt(cells)


def test_the_bias_is_root_two_times_radiosims() -> None:
    plan = _plan(_config(), antennas=(0, 1), pairs=[(0, 0)])
    quiet = _plan(
        _config(autocorrelations="oskar_noise_only"), antennas=(0, 1), pairs=[(0, 0)]
    )
    bias = _realise(plan).noise - _realise(quiet).noise
    np.testing.assert_allclose(bias[..., (0, 3)], math.sqrt(2.0) * 200.0, rtol=1e-14)
    assert np.all(bias[..., (1, 2)] == 0.0)


def test_unit_normals_refuse_what_oskars_counters_cannot_hold() -> None:
    with pytest.raises(ValueError, match="seed"):
        oskar_unit_normals(2**32, 0, 0)
    with pytest.raises(ValueError, match="counter"):
        oskar_unit_normals(1, 2**30, 0)
    with pytest.raises(ValueError, match="counter"):
        oskar_unit_normals(1, 0, 2**31)
    assert oskar_unit_normals(1, 2**30 - 1, 2**31 - 1).shape == (8,)


# -------------------------------------------------------------------- refusals

_CONFLICTS: list[tuple[dict[str, Any], str]] = [
    ({"model": "baseline_covariance"}, "noise_oskar_model"),
    ({"model": "array_covariance"}, "noise_oskar_model"),
    ({"sky_temperature": "run_autocorrelations"}, "noise_oskar_sky_temperature"),
    ({"autocorrelations": "noise_and_receiver_bias"}, "noise_oskar_autocorrelations"),
    ({"autocorrelations": "receiver_bias_only"}, "noise_oskar_autocorrelations"),
    ({"seed": 2**32}, "noise_oskar_seed"),
    (
        {"generator": NOISE_GENERATOR, "autocorrelations": "oskar_noise_and_bias"},
        "noise_autocorrelations_need_oskar_generator",
    ),
    (
        {"generator": NOISE_GENERATOR, "autocorrelations": "oskar_noise_only"},
        "noise_autocorrelations_need_oskar_generator",
    ),
]


@pytest.mark.parametrize(("overrides", "code"), _CONFLICTS)
def test_the_document_is_refused_when_oskar_has_no_such_run(
    tmp_path: Path, overrides: dict[str, Any], code: str
) -> None:
    def issues(noise: dict[str, Any]) -> list[str]:
        mapping = valid_config_mapping(tmp_path)
        mapping["baseline_selection"] = {"correlations": "all"}
        mapping["noise"] = noise
        config = RadioSimConfig.model_validate(mapping)
        return [
            issue.code
            for issue in collect_semantic_issues(config)
            if issue.path.startswith("noise")
        ]

    plain = _config().model_dump(mode="python", exclude_none=True)
    plain["receiver"] = {"sefd_per_receptor_jy": 400.0}
    assert issues(plain) == []
    assert issues({**plain, **overrides}) == [code]


@pytest.mark.parametrize(
    ("overrides", "code"), [c for c in _CONFLICTS if "model" not in c[0]]
)
def test_a_plan_refuses_the_same_choices(overrides: dict[str, Any], code: str) -> None:
    with pytest.raises(NoiseUnsupportedError) as error:
        _plan(_config(**overrides), antennas=(0, 1), pairs=[(0, 1)])
    assert error.value.code == code


@pytest.mark.parametrize("model", ["baseline_covariance", "array_covariance"])
def test_a_plan_refuses_a_correlated_model(model: str) -> None:
    with pytest.raises(NoiseUnsupportedError) as error:
        _plan(_config(model=model), antennas=(0, 1), pairs=[(0, 1)])
    assert error.value.code == "noise_oskar_model"


@pytest.mark.parametrize(
    ("receiver", "arguments", "code"),
    [
        (400.0, {"feeds": ("r", "l")}, "noise_oskar_receptor_basis"),
        (400.0, {"native": False}, "noise_oskar_receptor_basis"),
        ({"x": 400.0, "y": 401.0}, {}, "noise_oskar_receptor_values"),
        (
            400.0,
            {"frequencies": np.array([1.00e8, 1.01e8, 1.03e8])},
            "noise_oskar_frequency_grid",
        ),
        (400.0, {"widths": np.array([1e5, 1e5, 2e5])}, "noise_oskar_sample_size"),
        (
            400.0,
            {"tau": np.array([8.0, 8.0, 8.0, 8.0, 4.0])},
            "noise_oskar_sample_size",
        ),
    ],
)
def test_a_run_no_single_oskar_run_can_hold_is_refused(
    receiver: Any, arguments: dict[str, Any], code: str
) -> None:
    config = _config(receiver={"sefd_per_receptor_jy": receiver})
    with pytest.raises(NoiseUnsupportedError) as error:
        _plan(config, antennas=(0, 1), pairs=[(0, 1)], **arguments)
    assert error.value.code == code


def test_equal_values_given_per_receptor_pass() -> None:
    shared = _plan(_config(), antennas=(0, 1), pairs=[(0, 1)])
    paired = _plan(
        _config(receiver={"sefd_per_receptor_jy": {"x": 400.0, "y": 400.0}}),
        antennas=(0, 1),
        pairs=[(0, 1)],
    )
    assert np.array_equal(_realise(shared).noise, _realise(paired).noise)


def test_a_plan_needs_the_channel_frequencies() -> None:
    plan = _plan(_config(), antennas=(0, 1), pairs=[(0, 1)])
    with pytest.raises(ValueError, match="channel frequencies"):
        dataclasses.replace(plan, frequencies_hz=None)
