"""Protect published coordinates and science from public solver-input mutation."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from radiosim.api import Simulator
from radiosim.simulator.base import SkySolveRequest
from radiosim.simulator.rime import RIMESimulator
from tests.fixtures.configs import valid_config_mapping


@pytest.fixture
def simulator(tmp_path: Path) -> Simulator:
    """Use a visible source near RA 120 degrees and a nonzero fringe."""
    data = valid_config_mapping(
        tmp_path,
        frequency={
            "mode": "explicit",
            "channel_frequencies_hz": [100e6, 101e6, 102e6],
            "channel_widths_hz": [1e6, 1e6, 1e6],
        },
        obs_time={
            "start_time": "2025-01-01T00:00:00",
            "duration_seconds": 1.0,
            "time_step_seconds": 1.0,
            "exposure_rule": "full_cadence",
        },
        sky_sources=[
            {
                "kind": "test_sources",
                "num_sources": 3,
                "distribution": "uniform",
                "flux_min": 1.0,
                "flux_max": 3.0,
                "spectral_index": 0.0,
            }
        ],
    )
    return Simulator.from_mapping(data, base_dir=tmp_path)


def _try_scale(array: np.ndarray) -> None:
    """Exercise the old corruption path and continue to inspect its result."""
    try:
        array[:] *= 2
    except ValueError:
        # A rejected write is the new immutable contract. On the old code the
        # write succeeds, and the science assertions below expose the damage.
        pass


def test_request_frequency_mutation_cannot_mislabel_executed_channels(
    simulator: Simulator, monkeypatch: pytest.MonkeyPatch
) -> None:
    baseline = simulator.run(progress=False)
    assert np.any(baseline.visibilities != 0)
    request = simulator.build_solve_request()
    executed_frequencies: list[np.ndarray] = []
    solve = RIMESimulator.solve

    def observe(self, current):
        executed_frequencies.append(current.frequencies.copy())
        return solve(self, current)

    monkeypatch.setattr(RIMESimulator, "solve", observe)
    _try_scale(request.frequencies)
    result = simulator.run(progress=False)

    assert len(executed_frequencies) == 1
    np.testing.assert_array_equal(result.frequencies_hz, executed_frequencies[0])
    np.testing.assert_array_equal(result.frequencies_hz, baseline.frequencies_hz)
    np.testing.assert_array_equal(request.frequencies, baseline.frequencies_hz)
    np.testing.assert_array_equal(result.visibilities, baseline.visibilities)


@pytest.mark.parametrize("accessor", ["source_arrays", "solve_request"])
def test_public_flux_mutation_cannot_change_the_next_run(
    simulator: Simulator, accessor: str
) -> None:
    baseline = simulator.run(progress=False)
    assert np.any(baseline.visibilities != 0)
    request = simulator.build_solve_request()
    public = (
        simulator.source_arrays
        if accessor == "source_arrays"
        else request.source_arrays
    )
    assert public is not None
    original_flux = public["flux"].copy()
    original_config = simulator.config.to_json_safe()

    _try_scale(public["flux"])
    result = simulator.run(progress=False)

    np.testing.assert_array_equal(result.visibilities, baseline.visibilities)
    np.testing.assert_array_equal(public["flux"], original_flux)
    np.testing.assert_array_equal(
        simulator.build_solve_request().source_arrays["flux"], original_flux
    )
    np.testing.assert_array_equal(request.sky_model.point.flux, original_flux)
    assert simulator.config.to_json_safe() == original_config
    assert result.scientific_sha256 == baseline.scientific_sha256


@pytest.mark.parametrize("accessor", ["source_arrays", "solve_request"])
def test_public_source_mapping_and_array_writes_are_rejected(
    simulator: Simulator, accessor: str
) -> None:
    request = simulator.build_solve_request()
    public = (
        simulator.source_arrays
        if accessor == "source_arrays"
        else request.source_arrays
    )
    assert public is not None
    for value in public.values():
        if value is None:
            continue
        assert not value.flags.writeable
        with pytest.raises(ValueError):
            value.setflags(write=True)
        if value.size:
            with pytest.raises(ValueError):
                value.flat[0] = 0
    with pytest.raises(TypeError):
        public["flux"] = np.zeros_like(public["flux"])
    with pytest.raises(TypeError):
        del public["flux"]


def test_request_frequency_writability_cannot_be_reenabled(
    simulator: Simulator,
) -> None:
    request = simulator.build_solve_request()
    assert not request.frequencies.flags.writeable
    with pytest.raises(ValueError):
        request.frequencies.setflags(write=True)
    with pytest.raises(ValueError):
        request.frequencies[0] = 200e6


def _complete_source_payload() -> dict[str, np.ndarray | None]:
    """Cover core, optional, sampled, multidimensional and boolean payloads."""
    vectors = (
        "ra_rad",
        "dec_rad",
        "flux",
        "spectral_index",
        "stokes_q",
        "stokes_u",
        "stokes_v",
        "ref_freq",
        "rotation_measure",
        "major_arcsec",
        "minor_arcsec",
        "pa_deg",
        "channel_frequencies",
    )
    payload: dict[str, np.ndarray | None] = {
        name: np.arange(4, dtype=np.float32)[::2] for name in vectors
    }
    for name in (
        "spectral_coeffs",
        "per_channel_flux",
        "per_channel_stokes_q",
        "per_channel_stokes_u",
        "per_channel_stokes_v",
    ):
        payload[name] = np.arange(4, dtype=np.float64).reshape(2, 2).T
    payload["ordinary_polynomial_mask"] = np.array([True, False])
    return payload


def test_request_constructor_snapshots_caller_owned_arrays_and_mapping(
    simulator: Simulator,
) -> None:
    template = simulator.build_solve_request()
    frequencies = np.array([100e6, 101e6, 102e6], dtype=">f8")
    sources = _complete_source_payload()
    expected = {key: value.copy() for key, value in sources.items()}
    request = replace(template, frequencies=frequencies, source_arrays=sources)
    assert isinstance(request, SkySolveRequest)

    frequencies[:] *= 2
    for value in sources.values():
        value[...] = 0
    sources.clear()

    np.testing.assert_array_equal(request.frequencies, [100e6, 101e6, 102e6])
    assert request.frequencies.dtype == np.dtype(">f8")
    assert request.source_arrays is not None
    assert set(request.source_arrays) == set(expected)
    for key, wanted in expected.items():
        actual = request.source_arrays[key]
        np.testing.assert_array_equal(actual, wanted)
        assert actual.dtype == wanted.dtype
        assert actual.shape == wanted.shape
        assert not actual.flags.writeable
        with pytest.raises(ValueError):
            actual.setflags(write=True)


def test_request_constructor_preserves_optional_absent_arrays(
    simulator: Simulator,
) -> None:
    template = simulator.build_solve_request()
    assert template.source_arrays is not None
    sources = dict(template.source_arrays)
    assert any(value is None for value in sources.values())
    request = replace(template, source_arrays=sources)
    assert request.source_arrays is not None
    for key, value in sources.items():
        if value is None:
            assert request.source_arrays[key] is None
    assert replace(template, source_arrays=None).source_arrays is None


def test_source_arrays_is_absent_before_setup(simulator: Simulator) -> None:
    assert simulator.source_arrays is None


@pytest.mark.parametrize("metadata", ["shape", "dtype"])
@pytest.mark.parametrize("accessor", ["source_arrays", "solve_request"])
def test_inspection_array_metadata_cannot_poison_future_runs(
    simulator: Simulator, accessor: str, metadata: str
) -> None:
    baseline = simulator.run(progress=False)
    request = simulator.build_solve_request()
    columns = (
        simulator.source_arrays
        if accessor == "source_arrays"
        else request.source_arrays
    )
    assert columns is not None
    if metadata == "shape":
        columns["flux"].shape = (1, -1)
        request.frequencies.shape = (1, -1)
    else:
        columns["flux"].dtype = np.uint8
        request.frequencies.dtype = np.uint8

    result = simulator.run(progress=False)
    next_request = simulator.build_solve_request()
    np.testing.assert_array_equal(result.visibilities, baseline.visibilities)
    np.testing.assert_array_equal(next_request.frequencies, result.frequencies_hz)
    assert next_request.source_arrays is not None
    assert next_request.source_arrays["flux"].shape == (3,)
    assert next_request.source_arrays["flux"].dtype == np.dtype("float64")
    assert simulator.source_arrays["flux"].shape == (3,)


def test_request_constructor_preserves_empty_numeric_arrays(
    simulator: Simulator,
) -> None:
    template = simulator.build_solve_request()
    sources = _complete_source_payload()
    for name, array in sources.items():
        sources[name] = np.empty((0, *array.shape[1:]), dtype=array.dtype)
    request = replace(template, source_arrays=sources)
    assert request.source_arrays is not None
    for name, expected in sources.items():
        actual = request.source_arrays[name]
        assert actual.shape == expected.shape
        assert actual.dtype == expected.dtype
        assert actual.size == 0
        with pytest.raises(ValueError):
            actual.setflags(write=True)


@pytest.mark.parametrize("field", ["frequencies", "source_arrays"])
def test_request_rejects_object_buffers(simulator: Simulator, field: str) -> None:
    template = simulator.build_solve_request()
    objects = np.array([object()], dtype=object)
    with pytest.raises(TypeError, match="object arrays"):
        if field == "frequencies":
            replace(template, frequencies=objects)
        else:
            sources = dict(template.source_arrays)
            sources["flux"] = objects
            replace(template, source_arrays=sources)


def test_spectrum_blocks_reach_the_request_as_detached_read_only_copies(
    simulator: Simulator,
) -> None:
    """A piecewise spectrum and a polarization table are frozen dataclass
    columns: the request rebuilds each from read-only copies of its arrays,
    as it copies every array column, instead of refusing the column."""
    from dataclasses import fields

    from tests.unit.test_core.test_point_spectrum_forms import (
        _full_point,  # pyright: ignore[reportPrivateUsage]
    )

    arrays = _full_point().as_source_arrays()
    request = replace(simulator.build_solve_request(), source_arrays=arrays)
    assert request.source_arrays is not None
    for key in ("piecewise", "polarization_table"):
        original = arrays[key]
        copied = request.source_arrays[key]
        assert type(copied) is type(original)
        assert copied is not original
        checked = 0
        for field in fields(copied):
            value = getattr(copied, field.name)
            if not isinstance(value, np.ndarray):
                continue
            source = getattr(original, field.name)
            assert not np.shares_memory(value, source)
            assert not value.flags.writeable
            with pytest.raises(ValueError):
                value.setflags(write=True)
            np.testing.assert_array_equal(value, source)
            checked += 1
        assert checked >= 4
