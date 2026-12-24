"""Several time steps in one call of the compiled contraction kernel (queue row 15).

Consecutive time steps that fit one call of the kernel together are contracted
as one block. Checked here:

- a block of steps against a sum written out source by source in Python, with
  other directions, another phase centre and other Jones matrices at every step;
- a run against a closed form that tells the time steps apart: one source seen
  by identical antennas gives ``V_pq = V_pp exp(-2 pi i b.(s - z) / lambda)``,
  with ``s(t)`` from astropy;
- both solvers with one, two and all steps in a block, over the sky types, the
  optional terms, a tracked centre and solver workers: bit-identical on NumPy
  and Dask ``whole_array``, within ``rtol = 1e-12`` on JAX;
- a run whose visible source count changes and drops to nothing on the way;
- the rule that picks the blocks, and the joining of many arrays on JAX.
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
    ChannelOperands,
    GatheredRows,
    TimeStep,
    baseline_contraction_for,
    block_phase,
    contract_channel_block,
    time_block_limit,
    time_blocks,
)
from radiosim.core.iers import pinned_earth_orientation
from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky import create_from_arrays
from radiosim.core.sky.operations import parallel
from tests.unit.test_core.test_channel_batched_contraction import (
    _CASES,
    _assert_parity,
    _backend,
    _document,
    _gaussian_sky,
)

C_M_PER_S = 299_792_458.0


# -- the block --------------------------------------------------------------


@pytest.mark.parametrize("name", ["numpy", "dask", "jax"])
@pytest.mark.parametrize("tracked", [False, True], ids=["zenith", "tracked"])
def test_a_block_of_time_steps_is_the_written_out_sum(name: str, tracked: bool) -> None:
    """Everything differs between the steps, so a swapped or repeated one shows."""
    pairs = ([0, 0, 1, 2], [0, 1, 2, 0])
    n_times, n_channels, n_antennas, n_sources = 3, 2, 3, 5
    rng = np.random.default_rng(15)

    def complex_normal(*shape: int) -> np.ndarray:
        return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)

    jones = complex_normal(n_times, n_channels, n_antennas, n_sources, 2, 2)
    coherency = complex_normal(n_times, n_channels, n_sources, 2, 2)
    uvw = rng.uniform(-3.0, 3.0, (n_channels, len(pairs[0]), 3))
    directions = rng.uniform(-1.0, 1.0, (n_times, 3, n_sources))
    centres = (
        rng.uniform(-1.0, 1.0, (n_times, 3))
        if tracked
        else np.tile([0.0, 0.0, 1.0], (n_times, 1))
    )

    expected = np.zeros((n_times, n_channels, len(pairs[0]), 2, 2), dtype=complex)
    for t, f, b, s in np.ndindex(n_times, n_channels, len(pairs[0]), n_sources):
        offset = directions[t, :, s] - centres[t]
        expected[t, f, b] += (
            np.exp(-2j * np.pi * (uvw[f, b] @ offset))
            * jones[t, f, pairs[0][b], s]
            @ coherency[t, f, s]
            @ jones[t, f, pairs[1][b], s].conj().T
        )

    backend = _backend(name)
    steps = [
        TimeStep(
            n_sources=n_sources,
            dir_l=backend.asarray(directions[t, 0]),
            dir_m=backend.asarray(directions[t, 1]),
            dir_n=backend.asarray(directions[t, 2]),
            phase_center_enu=tuple(centres[t].tolist()) if tracked else None,
            channel_operands=lambda f, t=t: (
                ChannelOperands(
                    jones=tuple(backend.asarray(matrix) for matrix in jones[t, f]),
                    coherency=backend.asarray(coherency[t, f]),
                    stokes_i=None,
                    uvw_wavelengths=backend.asarray(uvw[f]),
                    envelope=1.0,
                ),
                None,
            ),
        )
        for t in range(n_times)
    ]
    blocks = contract_channel_block(
        baseline_contraction_for(backend),
        [step.channel_operands(f)[0] for step in steps for f in range(n_channels)],
        antenna_pairs=pairs,
        phase=block_phase(steps, n_channels, backend=backend, dtype=np.complex128),
        backend=backend,
    )
    actual = np.stack([backend.to_numpy(block) for block in blocks])
    np.testing.assert_allclose(
        actual.reshape(expected.shape), expected, rtol=0.0, atol=1e-12
    )


# -- the solvers ------------------------------------------------------------


def _steps_per_block(monkeypatch: pytest.MonkeyPatch, limit: int | None) -> list[int]:
    """Set the steps a block may hold, and record how many each block got.

    A step with nothing visible is recorded as 0. ``None`` keeps the solver's
    own rule.
    """
    sizes: list[int] = []
    if limit is not None:
        monkeypatch.setattr(contraction, "time_block_limit", lambda *_, **__: limit)

    def spy(*args: Any, **kwargs: Any) -> Any:
        for block in time_blocks(*args, **kwargs):
            sizes.append(0 if block is None else len(block))
            yield block

    for module in ("visibility", "visibility_healpix"):
        monkeypatch.setattr(f"radiosim.core.{module}.time_blocks", spy)
    return sizes


def _with_times(document: dict[str, Any], n_times: int, step_s: float) -> None:
    document["obs_time"] = {
        "start_time": "2025-01-01T00:00:00",
        "duration_seconds": n_times * step_s,
        "time_step_seconds": step_s,
        "exposure_rule": "full_cadence",
    }


def _cube(document: dict[str, Any], root: Path) -> np.ndarray:
    simulator = Simulator.from_mapping(copy.deepcopy(document), base_dir=root)
    return np.asarray(simulator.run(progress=False).visibilities)


@pytest.mark.parametrize("name", ["numpy", "dask", "jax"])
@pytest.mark.parametrize("case", _CASES)
def test_the_block_of_times_does_not_change_a_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str, name: str
) -> None:
    """Five steps: alone, in blocks of two with a short last one, and all at once."""
    if case == "gaussian-flat":
        monkeypatch.setattr(parallel, "_run_one_loader", _gaussian_sky)
    document = _document(tmp_path, name, **_CASES[case])
    _with_times(document, 5, 2.0)
    sizes = _steps_per_block(monkeypatch, 1)
    alone = _cube(document, tmp_path)
    assert set(sizes) == {1}
    assert np.nanmax(np.abs(alone)) > 0.0
    # The steps differ, so a block that returned them in another order shows.
    assert not np.array_equal(alone[0], alone[1], equal_nan=True)
    workers = _CASES[case].get("workers", 1)
    for limit, expected in ((2, [2, 2, 1]), (5, [5])):
        sizes = _steps_per_block(monkeypatch, limit)
        _assert_parity(name, _cube(document, tmp_path), alone)
        if workers == 1:
            # A hybrid sky runs both solvers, one after the other.
            assert sizes in (expected, expected * 2)
        else:
            # Shares of 2, 2 and 1 steps: a block never crosses a worker's.
            assert sorted(sizes) == [1, 2, 2]


def _point_sky(ra_deg: Any, dec_deg: Any) -> Any:
    n = len(ra_deg)
    return create_from_arrays(
        np.deg2rad(np.asarray(ra_deg, dtype=float)),
        np.deg2rad(np.asarray(dec_deg, dtype=float)),
        np.linspace(1.0, 2.0, n),
        spectral_index=np.zeros(n),
        reference_frequency=1e8,
        precision=PrecisionConfig.double(),
    )


@pytest.mark.parametrize("name", ["numpy", "dask", "jax"])
def test_each_time_step_carries_its_own_fringe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """The closed form of one source, with the direction at each time from astropy."""
    import astropy.units as u
    from astropy.coordinates import AltAz, SkyCoord

    ra_deg, dec_deg = 100.0, -25.0
    monkeypatch.setattr(
        parallel, "_run_one_loader", lambda *_: _point_sky([ra_deg], [dec_deg])
    )
    document = _document(tmp_path, name, n_channels=2)
    _with_times(document, 7, 300.0)
    sizes = _steps_per_block(monkeypatch, 3)
    simulator = Simulator.from_mapping(document, base_dir=tmp_path)
    result = simulator.run(progress=False)
    assert sizes == [3, 3, 1]
    cube = np.asarray(result.visibilities)

    with pinned_earth_orientation():
        altaz = SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg).transform_to(
            AltAz(obstime=result.time_grid.as_astropy(), location=simulator._location)
        )
        alt, az = altaz.alt.rad, altaz.az.rad
    offset = np.stack(
        [np.cos(alt) * np.sin(az), np.cos(alt) * np.cos(az), np.sin(alt) - 1.0]
    )
    assert np.all(alt > 0.0)
    antennas = [(b.ant1.number, b.ant2.number) for b in result.selection.baselines]
    auto = antennas.index((0, 0))
    vectors = np.asarray(simulator._solver_instrument_view.baseline_vectors_enu_m)
    wavenumber = np.asarray(result.frequencies_hz) / C_M_PER_S
    for b, vector in enumerate(vectors):
        fringe = np.exp(-2j * np.pi * np.outer(vector @ offset, wavenumber))
        # 1.5 km at 100 MHz is 500 turns, so 1e-10 is 3e-14 of the argument.
        np.testing.assert_allclose(
            cube[:, b], cube[:, auto] * fringe[:, :, None], rtol=0, atol=1e-10
        )
        if np.linalg.norm(vector) > 0.0:
            assert np.min(np.abs(np.diff(fringe, axis=0))) > 1e-3


@pytest.mark.parametrize("name", ["numpy", "dask", "jax"])
def test_a_block_ends_where_the_visible_sources_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """Sources set one after another until none is left, then the zero steps stay put."""
    # At the fixture site (latitude -30.7) these equatorial sources set during
    # the run; the last time steps have an empty sky.
    ra_deg = np.linspace(8.0, 44.0, 7)
    monkeypatch.setattr(
        parallel, "_run_one_loader", lambda *_: _point_sky(ra_deg, np.zeros(7))
    )
    document = _document(tmp_path, name, n_channels=2)
    _with_times(document, 24, 600.0)
    sizes = _steps_per_block(monkeypatch, 1)
    alone = _cube(document, tmp_path)
    visible = [size > 0 for size in sizes]
    assert any(visible) and not all(visible)
    np.testing.assert_array_equal(np.abs(alone).max(axis=(1, 2, 3)) > 0.0, visible)

    sizes = _steps_per_block(monkeypatch, 24)
    batched = _cube(document, tmp_path)
    # More than one block and fewer than one per step; none mixes source counts.
    assert 1 < sum(size > 0 for size in sizes) < sum(visible)
    assert sum(sizes) == sum(visible)
    _assert_parity(name, batched, alone)


@pytest.mark.parametrize("sky", ["point_sources", "healpix_map"])
def test_a_short_run_on_jax_is_one_kernel_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sky: str
) -> None:
    """The solver's own rule, on a run whose steps all fit one call."""
    pytest.importorskip("jax")
    shapes: list[tuple[int, ...]] = []

    def spied(backend: Any) -> Any:
        kernel = baseline_contraction_for(backend)

        def call(*operands: Any) -> Any:
            jones_p = operands[0]
            if isinstance(jones_p, GatheredRows):
                # JAX on a CPU hands the leaf the stacked Jones and its rows.
                shapes.append((len(jones_p.rows), *jones_p.values.shape[1:]))
            else:
                shapes.append(tuple(jones_p.shape))
            return kernel(*operands)

        return call

    for module in ("visibility", "visibility_healpix"):
        monkeypatch.setattr(f"radiosim.core.{module}.baseline_contraction_for", spied)
    document = _document(tmp_path, "jax", sky=sky, n_channels=3)
    _with_times(document, 4, 2.0)
    n_times, n_baselines, n_channels, _ = _cube(document, tmp_path).shape
    assert len(shapes) == 1
    assert shapes[0][:2] == (n_baselines, n_times * n_channels)


# -- the blocks -------------------------------------------------------------


def _step(n_sources: int) -> TimeStep:
    return TimeStep(n_sources, None, None, None, None, lambda _: (None, None))  # type: ignore[arg-type,return-value]


def test_blocks_keep_the_order_and_never_mix_source_counts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(contraction, "time_block_limit", lambda *_, **__: 2)
    counts = [5, 5, 5, 7, None, None, 7, 7, 5]
    steps = [None if count is None else _step(count) for count in counts]
    blocks = list(
        time_blocks(
            iter(steps),
            n_times=len(steps),
            n_channels=1,
            n_antennas=2,
            n_baselines=3,
            has_envelope=False,
            backend=get_backend("numpy"),
        )
    )
    assert [
        None if block is None else [step.n_sources for step in block]
        for block in blocks
    ] == [[5, 5], [5], [7], None, None, [7, 7], [5]]
    flat = [step for block in blocks for step in ([None] if block is None else block)]
    assert all(got is given for got, given in zip(flat, steps, strict=True))


def test_steps_are_prepared_no_further_ahead_than_one_block(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(contraction, "time_block_limit", lambda *_, **__: 2)
    prepared = 0

    def steps() -> Any:
        nonlocal prepared
        for _ in range(10):
            prepared += 1
            yield _step(4)

    blocks = time_blocks(
        steps(),
        n_times=10,
        n_channels=1,
        n_antennas=2,
        n_baselines=3,
        has_envelope=False,
        backend=get_backend("numpy"),
    )
    next(blocks)
    assert prepared == 3


@pytest.mark.parametrize("n_times", [1, 5, 60, 1000])
@pytest.mark.parametrize("has_envelope", [False, True])
@pytest.mark.parametrize("name", ["numpy", "jax"])
@pytest.mark.parametrize(
    ("n_channels", "n_antennas", "n_baselines", "n_sources"),
    [(1, 2, 3, 10), (4, 7, 28, 128), (16, 7, 28, 100), (2, 2, 1, 1), (8, 128, 8256, 1)],
)
def test_a_block_of_several_steps_fits_one_kernel_call(
    n_channels: int,
    n_antennas: int,
    n_baselines: int,
    n_sources: int,
    name: str,
    has_envelope: bool,
    n_times: int,
) -> None:
    sizes: dict[str, Any] = {
        "n_antennas": n_antennas,
        "n_baselines": n_baselines,
        "n_sources": n_sources,
        "has_envelope": has_envelope,
    }
    backend = _backend(name)
    limit = time_block_limit(n_channels, n_times=n_times, **sizes, backend=backend)
    triples = n_baselines * n_channels * n_sources
    assert 1 <= limit <= n_times
    assert limit == 1 or limit * triples <= contraction._leaf_pair_target(backend)
    # The memory estimate, which names no backend, covers both.
    assert limit <= time_block_limit(n_channels, n_times=n_times, **sizes)
    if limit > 1:
        # Then the channels of one step are one block as well.
        blocks = contraction.channel_blocks(n_channels, **sizes, backend=backend)
        assert blocks == [range(n_channels)]


def test_the_steps_of_a_block_follow_the_backend() -> None:
    """NumPy fills a leaf, JAX takes a divisor of the run up to 4, Dask one."""
    sizes: dict[str, Any] = {
        "n_antennas": 2,
        "n_baselines": 3,
        "n_sources": 10,
        "has_envelope": False,
    }

    def limit(name: str, n_times: int) -> int:
        return time_block_limit(1, n_times=n_times, **sizes, backend=_backend(name))

    assert [limit("dask", n) for n in (1, 60)] == [1, 1]
    assert [limit("numpy", n) for n in (1, 17, 1000)] == [1, 17, 4096 // 30]
    pytest.importorskip("jax")
    counts = (1, 2, 3, 4, 5, 6, 9, 10, 17, 60)
    assert [limit("jax", n) for n in counts] == [1, 2, 3, 4, 1, 3, 3, 2, 1, 4]


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("count", [1, 16, 17, 300])
def test_joining_in_groups_keeps_the_order(count: int, axis: int) -> None:
    pytest.importorskip("jax")
    backend = _backend("jax")
    arrays = [np.arange(6.0).reshape(2, 3) + 10.0 * k for k in range(count)]
    stacked = contraction._stack(backend, [backend.asarray(a) for a in arrays], axis)
    np.testing.assert_array_equal(
        backend.to_numpy(stacked), np.stack(arrays, axis=axis)
    )
    if axis == 0:
        entries = contraction._unstack(backend, stacked)
        assert len(entries) == count
        np.testing.assert_array_equal(
            np.stack([backend.to_numpy(entry) for entry in entries]), np.stack(arrays)
        )
