"""The channel axis of the one compiled contraction kernel (queue row 14).

The kernel takes every channel of a block at once. Five things are checked:

- the batched leaf against a sum written out source by source in Python, and
  against the same leaf applied to one channel at a time;
- the gather in front of it, with a different Jones matrix for every antenna:
  each baseline takes its own first and its own second antenna;
- both solvers under a block of one channel (one kernel call per channel, the
  schedule before the channel axis existed) and under the production block:
  bit-identical on NumPy and Dask ``whole_array``, within ``rtol = 1e-12`` on
  JAX, over the sky types, the optional terms, the receptors, a tracked phase
  centre and solver workers;
- the number of leaf calls, which the channel count no longer multiplies;
- the rule that picks the blocks.

That the production schedule reproduces the results from before the channel
axis is held by the golden digests in ``tests/characterization``.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import radiosim.core.contraction as contraction
from radiosim.api import Simulator
from radiosim.backends import get_backend
from radiosim.core.contraction import (
    _TARGET_CHANNEL_BLOCK_MATRICES,
    _TARGET_KERNEL_PAIRS,
    _TARGET_NUMPY_KERNEL_PAIRS,
    ChannelOperands,
    baseline_contraction,
    baseline_contraction_for,
    channel_blocks,
    contract_channel_block,
)
from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky import create_from_arrays
from radiosim.core.sky.operations import parallel
from tests.fixtures.configs import (
    HYBRID_SKY_SOURCES,
    backend_execution,
    valid_config_mapping,
    visibility_section,
)

N_CHANNELS = 5
RTOL = 1e-12


def _backend(name: str) -> Any:
    if name == "jax":
        pytest.importorskip("jax")
        return get_backend("jax", device="cpu")
    return get_backend(name, **({"chunks": "whole_array"} if name == "dask" else {}))


def _assert_parity(name: str, actual: np.ndarray, expected: np.ndarray) -> None:
    """Bytes on NumPy and Dask; 1e-12 of the largest value on JAX."""
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    if name == "jax":
        np.testing.assert_allclose(
            actual, expected, rtol=0.0, atol=RTOL * np.nanmax(np.abs(expected))
        )
    else:
        assert actual.tobytes() == expected.tobytes()


# -- the leaf ---------------------------------------------------------------


def _operands(
    n_baselines: int, n_channels: int, n_sources: int, *, polarized: bool, scalar: bool
) -> tuple[Any, ...]:
    rng = np.random.default_rng(20261212)

    def complex_normal(*shape: int) -> np.ndarray:
        return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)

    prefix = (n_baselines, n_channels, n_sources)
    return (
        complex_normal(*prefix, 2, 2),
        complex_normal(*prefix, 2, 2),
        complex_normal(*prefix[1:], 2, 2) if polarized else None,
        np.exp(1j * rng.uniform(-np.pi, np.pi, prefix)),
        1.0 if scalar else rng.uniform(0.1, 1.0, prefix),
        None if polarized else rng.uniform(0.1, 2.0, prefix[1:]),
    )


@pytest.mark.parametrize("name", ["numpy", "dask", "jax"])
@pytest.mark.parametrize("scalar", [True, False], ids=["no-envelope", "envelope"])
@pytest.mark.parametrize("polarized", [False, True], ids=["stokes-i", "coherency"])
def test_the_batched_kernel_is_the_written_out_sum(
    name: str, polarized: bool, scalar: bool
) -> None:
    n_baselines, n_channels, n_sources = 3, 4, 6
    operands = _operands(
        n_baselines, n_channels, n_sources, polarized=polarized, scalar=scalar
    )
    jones_p, jones_q, coherency, phase, envelope, stokes_i = operands
    expected = np.zeros((n_baselines, n_channels, 2, 2), dtype=np.complex128)
    for b, f, s, i, j in np.ndindex(n_baselines, n_channels, n_sources, 2, 2):
        weight = phase[b, f, s] * (1.0 if scalar else envelope[b, f, s])
        for k, m in np.ndindex(2, 2):
            if coherency is None:
                source = stokes_i[f, s] / 2.0 if k == m else 0.0
            else:
                source = coherency[f, s, k, m]
            expected[b, f, i, j] += (
                weight
                * jones_p[b, f, s, i, k]
                * source
                * np.conj(jones_q[b, f, s, j, m])
            )

    backend = _backend(name)
    actual = backend.to_numpy(
        baseline_contraction_for(backend)(
            *(
                value
                if value is None or isinstance(value, float)
                else backend.asarray(value)
                for value in operands
            )
        )
    )
    # 24 terms of order one per entry, each a few roundings.
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-13)


@pytest.mark.parametrize("polarized", [False, True], ids=["stokes-i", "coherency"])
@pytest.mark.parametrize(
    "shape", [(1, 1, 1), (1, 7, 1), (3, 2, 5), (4, 3, 257), (2, 9, 1000)]
)
def test_a_channel_in_a_batch_is_that_channel_alone(
    shape: tuple[int, int, int], polarized: bool
) -> None:
    """NumPy bits, at sizes around the SIMD widths and above them."""
    backend = get_backend("numpy")
    jones_p, jones_q, coherency, phase, envelope, stokes_i = _operands(
        *shape, polarized=polarized, scalar=False
    )
    batched = baseline_contraction(
        jones_p, jones_q, coherency, phase, envelope, stokes_i, backend=backend
    )
    for f in range(shape[1]):
        alone = baseline_contraction(
            jones_p[:, f],
            jones_q[:, f],
            None if coherency is None else coherency[f],
            phase[:, f],
            envelope[:, f],
            None if stokes_i is None else stokes_i[f],
            backend=backend,
        )
        assert batched[:, f].tobytes() == alone.tobytes()


@pytest.mark.parametrize("name", ["numpy", "dask", "jax"])
@pytest.mark.parametrize("polarized", [False, True], ids=["stokes-i", "coherency"])
def test_each_baseline_takes_its_own_two_antennas(
    monkeypatch: pytest.MonkeyPatch, name: str, polarized: bool
) -> None:
    """Every antenna differs, so a wrong, repeated or swapped one is visible.

    The solver cases below cannot see one: they compare two schedules that share
    the gather, so its error is on both sides.
    """
    pairs = ([0, 0, 2, 1, 3], [0, 1, 1, 3, 2])
    n_antennas, n_channels, n_sources = 4, 3, 6
    n_baselines = len(pairs[0])
    # Two baselines a leaf: the gather is offset by the chunk's start as well.
    target = 2 * n_channels * n_sources
    monkeypatch.setattr(contraction, "_TARGET_KERNEL_PAIRS", target)
    monkeypatch.setattr(contraction, "_TARGET_NUMPY_KERNEL_PAIRS", target)
    jones, _, coherency, _, _, stokes_i = _operands(
        n_antennas, n_channels, n_sources, polarized=polarized, scalar=True
    )
    rng = np.random.default_rng(14)
    uvw = rng.uniform(-3.0, 3.0, (n_channels, n_baselines, 3))
    directions = rng.uniform(-1.0, 1.0, (3, n_sources))
    envelope = rng.uniform(0.1, 1.0, (n_baselines, n_channels, n_sources))

    expected = np.zeros((n_channels, n_baselines, 2, 2), dtype=np.complex128)
    for f, b, s in np.ndindex(n_channels, n_baselines, n_sources):
        if coherency is None:
            source = stokes_i[f, s] / 2.0 * np.eye(2)
        else:
            source = coherency[f, s]
        fringe = np.exp(-2j * np.pi * (uvw[f, b] @ directions[:, s]))
        expected[f, b] += (
            envelope[b, f, s]
            * fringe
            * jones[pairs[0][b], f, s]
            @ source
            @ jones[pairs[1][b], f, s].conj().T
        )

    backend = _backend(name)
    xp = backend.xp
    phase_directions = backend.asarray(directions)
    blocks = contract_channel_block(
        baseline_contraction_for(backend),
        [
            ChannelOperands(
                jones=tuple(
                    backend.asarray(jones[antenna, f]) for antenna in range(n_antennas)
                ),
                coherency=None if coherency is None else backend.asarray(coherency[f]),
                stokes_i=None if stokes_i is None else backend.asarray(stokes_i[f]),
                uvw_wavelengths=backend.asarray(uvw[f]),
                envelope=backend.asarray(envelope[:, f]),
            )
            for f in range(n_channels)
        ],
        antenna_pairs=pairs,
        phase=lambda rows: xp.exp(-2j * np.pi * xp.matmul(rows, phase_directions)),
        backend=backend,
    )
    actual = np.stack([backend.to_numpy(block) for block in blocks])
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-12)


# -- the solvers ------------------------------------------------------------

_JONES: dict[str, Any] = {
    "value_convention": "casa_disk",
    "G": {"amplitude_error": 0.02},
    "B": {"model": {"kind": "polynomial", "coefficients": [1.0, 0.0, -0.05]}},
    "D": {"d_terms": {"kind": "explicit", "d0": [0.02, 0.0], "d1": [0.0, 0.02]}},
    "X": {"reference_frequency_hz": 0.0, "phase_rad": 0.35},
    "Rc": {"amplitude": 0.02, "cable_delay_s": 1.5e-7},
    "Kd": {"reference_frequency_hz": 0.0, "delay_s": 2.0e-9},
    "Z": {
        "antenna_geometry": "per_antenna",
        "tec": {
            "kind": "gradient",
            "vertical_tec_tecu": 40.0,
            "gradient_east_tecu_per_km": 0.6,
            "evaluated_at": "pierce_point_shell",
        },
        "minimum_elevation_deg": 0.0,
    },
    "T": {
        "antenna_geometry": "per_antenna",
        "zenith_delay": {"kind": "explicit"},
        "mapping_function": "simple",
        "minimum_elevation_deg": 0.0,
        "opacity": {
            "model": "per_channel",
            "zenith_opacity": [0.1 + 0.02 * f for f in range(N_CHANNELS)],
            "mapping_component": "hydrostatic",
        },
    },
    "M": {"matrix": [[[1.04, 0.0], [0.98, 0.02]], [[0.98, -0.02], [0.96, 0.0]]]},
    "Q": {
        "bandwidth_smearing": True,
        "time_smearing": True,
        "bandwidth_delay_terms": ["Rc", "Kd", "Z"],
    },
}
_TRACKED = {
    "phase_center": {
        "kind": "tracked",
        "name": "centre",
        "frame": "icrs",
        "ra_deg": 100.0,
        "dec_deg": -25.0,
    }
}
_FEED_PAIR = {
    "default": {
        "feeds": {
            "labels": "linear",
            "handedness": "iau",
            "first": {"orientation_deg": 88.0, "ellipticity_deg": 4.0},
            "second": {"orientation_deg": 3.0, "ellipticity_deg": -7.0},
        }
    }
}
_SINGLE_FEED = {
    "default": {
        "single_feed": {
            "label": "x",
            "handedness": "iau",
            "orientation_deg": 80.0,
            "ellipticity_deg": 5.0,
        }
    }
}
#: ``D``, ``X`` and an all-product ``M`` refuse a single feed.
_SINGLE_FEED_JONES = {
    key: value
    for key, value in _JONES.items()
    if key not in ("value_convention", "D", "X", "M")
}

_CASES: dict[str, dict[str, Any]] = {
    "point": {},
    "point-polarized-all-terms": {"polarized": True, "jones": _JONES},
    "point-single-precision": {
        "polarized": True,
        "jones": _JONES,
        "precision": "single",
    },
    "gaussian-flat": {
        "polarized": True,
        "jones": _JONES,
        "visibility": {"gaussian_source_model": "flat_envelope"},
    },
    "healpix": {"sky": "healpix_map"},
    "healpix-polarized-all-terms": {
        "sky": "healpix_map",
        "polarized": True,
        "jones": _JONES,
    },
    "hybrid-tracked-all-terms": {
        "sky": "hybrid",
        "polarized": True,
        "jones": _JONES,
        "visibility": _TRACKED,
    },
    "feed-pair": {"polarized": True, "jones": _JONES, "receptors": _FEED_PAIR},
    "single-feed": {
        "polarized": True,
        "jones": _SINGLE_FEED_JONES,
        "receptors": _SINGLE_FEED,
    },
    "workers": {"polarized": True, "jones": _JONES, "workers": 3},
}


def _document(
    root: Path,
    backend: str,
    *,
    sky: str = "point_sources",
    polarized: bool = False,
    jones: dict[str, Any] | None = None,
    receptors: dict[str, Any] | None = None,
    visibility: dict[str, Any] | None = None,
    precision: str = "double",
    workers: int = 1,
    n_channels: int = N_CHANNELS,
) -> dict[str, Any]:
    root.mkdir(parents=True, exist_ok=True)
    polarization = {
        "polarization_fraction": 0.3,
        "polarization_angle_deg": 20.0,
        "stokes_v_fraction": 0.05,
    }
    point = {
        "kind": "test_sources",
        "representation": "point_sources",
        "num_sources": 40,
        "distribution": "random",
        "dec_deg": -30.0,
        "dec_range_deg": 40.0,
        "seed": 3,
        "spectral_index": -0.7,
        "reference_frequency_hz": 1.5e8,
    }
    diffuse = {**HYBRID_SKY_SOURCES[1], "nside": 4, "num_sources": 20}
    sources = {
        "point_sources": [point],
        "healpix_map": [diffuse],
        "hybrid": [point, diffuse],
    }[sky]
    mapping = valid_config_mapping(
        root,
        sky_sources=[
            {**source, **(polarization if polarized else {})} for source in sources
        ],
        frequency={
            "mode": "explicit",
            "channel_frequencies_hz": [1.0e8 + 3.1e6 * f for f in range(n_channels)],
            "channel_widths_hz": [1e5] * n_channels,
        },
        execution={
            **backend_execution(backend),
            "precision": {"preset": precision},
            "sky_loading": {"executor": "thread", "max_workers": 1},
            "solver": {"workers": workers},
        },
        obs_time={
            "start_time": "2025-01-01T00:00:00",
            "duration_seconds": 1800.0,
            "time_step_seconds": 600.0,
            "exposure_rule": "full_cadence",
        },
    )
    Path(mapping["instrument"]["source"]["path"]).write_text(
        "Name Number BeamID E N U Diameter\n"
        "ANT0 0 0 0.0 0.0 0.0 14\n"
        "ANT1 1 0 213.7 -41.3 1.9 14\n"
        "ANT2 2 0 -87.1 640.2 -3.4 14\n"
        "ANT3 3 0 1504.6 911.8 12.7 14\n"
    )
    mapping["visibility"] = {**visibility_section(sky), **(visibility or {})}
    if sky == "hybrid":
        mapping["sky_model"]["assume_disjoint"] = True
    if polarized:
        mapping.setdefault("receptors", {})["frame"] = "celestial"
    if receptors is not None:
        mapping.setdefault("receptors", {}).update(receptors)
    if jones is not None:
        mapping["jones"] = copy.deepcopy(jones)
    return mapping


def _gaussian_sky(*_: Any) -> Any:
    rng = np.random.default_rng(8)
    n = 12
    major = np.where(np.arange(n) % 3 == 0, 0.0, rng.uniform(30.0, 200.0, n))
    return create_from_arrays(
        np.deg2rad(rng.uniform(60.0, 140.0, n)),
        np.deg2rad(rng.uniform(-60.0, 0.0, n)),
        rng.uniform(1.0, 3.0, n),
        stokes_q=rng.uniform(-0.2, 0.2, n),
        stokes_u=rng.uniform(-0.2, 0.2, n),
        stokes_v=rng.uniform(-0.05, 0.05, n),
        spectral_index=rng.uniform(-1.0, 0.0, n),
        reference_frequency=1e8,
        major_arcsec=major,
        minor_arcsec=0.3 * major,
        pa_deg=rng.uniform(0.0, 180.0, n),
        precision=PrecisionConfig.double(),
    )


@pytest.mark.parametrize("name", ["numpy", "dask", "jax"])
@pytest.mark.parametrize("case", _CASES)
def test_the_block_of_channels_does_not_change_a_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str, name: str
) -> None:
    if name == "jax":
        pytest.importorskip("jax")
    if case == "gaussian-flat":
        monkeypatch.setattr(parallel, "_run_one_loader", _gaussian_sky)

    def cube() -> np.ndarray:
        document = _document(tmp_path, name, **_CASES[case])
        return np.asarray(
            Simulator.from_mapping(document, base_dir=tmp_path)
            .run(progress=False)
            .visibilities
        )

    batched = cube()
    assert np.nanmax(np.abs(batched)) > 0.0
    # One channel per block, then blocks that leave a short last one.
    for size in (1, 2):
        for module in ("visibility", "visibility_healpix"):
            monkeypatch.setattr(
                f"radiosim.core.{module}.channel_blocks",
                lambda n, *, _size=size, **_: [
                    range(start, min(start + _size, n)) for start in range(0, n, _size)
                ],
            )
        _assert_parity(name, cube(), batched)


@pytest.mark.parametrize("sky", ["point_sources", "healpix_map"])
def test_the_channel_count_does_not_multiply_the_kernel_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sky: str
) -> None:
    """One leaf call per time step, whatever the number of channels.

    With a leaf target the run fits in: NumPy's own is smaller than 12 channels
    of this sky.
    """
    monkeypatch.setattr(contraction, "_TARGET_NUMPY_KERNEL_PAIRS", _TARGET_KERNEL_PAIRS)
    # Time steps share a call too; that has its own tests.
    monkeypatch.setattr(contraction, "time_block_limit", lambda *_, **__: 1)
    shapes: list[tuple[int, ...]] = []
    original = contraction.baseline_contraction

    def spy(jones_p: Any, *args: Any, **kwargs: Any) -> Any:
        shapes.append(tuple(jones_p.shape))
        return original(jones_p, *args, **kwargs)

    monkeypatch.setattr(contraction, "baseline_contraction", spy)
    for n_channels in (1, 12):
        shapes.clear()
        root = tmp_path / str(n_channels)
        document = _document(root, "numpy", sky=sky, n_channels=n_channels)
        result = Simulator.from_mapping(document, base_dir=root).run(progress=False)
        n_times, n_baselines, _, _ = result.visibilities.shape
        assert len(shapes) == n_times
        for shape in shapes:
            assert shape[:2] == (n_baselines, n_channels)
            assert shape[3:] == (2, 2)


# -- the blocks -------------------------------------------------------------


@pytest.mark.parametrize("has_envelope", [False, True])
@pytest.mark.parametrize(
    ("n_channels", "n_antennas", "n_baselines", "n_sources"),
    [
        (1, 2, 3, 1),
        (16, 37, 703, 1000),
        (1024, 128, 8256, 1000),
        (33, 5, 15, 131_073),
        (7, 4, 10, 40_000_000),
    ],
)
def test_channel_blocks_cover_every_channel_once_within_the_targets(
    n_channels: int,
    n_antennas: int,
    n_baselines: int,
    n_sources: int,
    has_envelope: bool,
) -> None:
    blocks = channel_blocks(
        n_channels,
        n_antennas=n_antennas,
        n_baselines=n_baselines,
        n_sources=n_sources,
        has_envelope=has_envelope,
    )
    assert [f for block in blocks for f in block] == list(range(n_channels))
    for block in blocks:
        held = n_antennas * n_sources + (
            n_baselines * n_sources // 8 if has_envelope else 0
        )
        assert len(block) == 1 or (
            len(block) * held <= _TARGET_CHANNEL_BLOCK_MATRICES
            and len(block) * n_sources <= _TARGET_KERNEL_PAIRS
        )


def test_a_small_run_is_one_block() -> None:
    assert channel_blocks(
        64, n_antennas=8, n_baselines=36, n_sources=100, has_envelope=True
    ) == [range(64)]


def test_the_block_and_leaf_sizes_follow_the_backend() -> None:
    """NumPy takes small leaves, JAX large ones, and Dask one channel a block."""
    sizes = {"n_antennas": 8, "n_baselines": 36, "n_sources": 1000}
    numpy_blocks = channel_blocks(
        64, **sizes, has_envelope=False, backend=get_backend("numpy")
    )
    jax_blocks = channel_blocks(
        64, **sizes, has_envelope=False, backend=get_backend("jax", device="cpu")
    )
    dask_blocks = channel_blocks(
        64,
        **sizes,
        has_envelope=False,
        backend=get_backend("dask", chunks="whole_array"),
    )
    assert len(numpy_blocks[0]) == _TARGET_NUMPY_KERNEL_PAIRS // 1000
    assert jax_blocks == channel_blocks(64, **sizes, has_envelope=False)
    assert dask_blocks == [range(channel, channel + 1) for channel in range(64)]


@pytest.mark.parametrize("target", [1, 700, 131_072])
def test_the_numpy_leaf_size_does_not_move_a_bit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, target: int
) -> None:
    document = _document(tmp_path, "numpy", sky="point_sources", n_channels=5)
    expected = Simulator.from_mapping(document, base_dir=tmp_path).run(progress=False)
    monkeypatch.setattr(contraction, "_TARGET_NUMPY_KERNEL_PAIRS", target)
    split = Simulator.from_mapping(document, base_dir=tmp_path).run(progress=False)
    assert (
        np.asarray(split.visibilities).tobytes()
        == np.asarray(expected.visibilities).tobytes()
    )
