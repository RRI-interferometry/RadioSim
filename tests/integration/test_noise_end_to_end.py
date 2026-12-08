"""Thermal noise end to end: skies, backends, selections, writers, m-mode.

Every run here is small.  The m-mode success case is one full m-mode solve and
is marked ``slow``.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from radiosim.api.simulator import Simulator
from radiosim.core.noise import NOISE_GENERATOR
from radiosim.core.result import SimulationResult
from radiosim.io.config_resolution import UnsupportedConfigError
from tests.fixtures.configs import hybrid_config_mapping

pytestmark = pytest.mark.integration


def _noise(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "seed": 7,
        "generator": NOISE_GENERATOR,
        "model": "independent",
        "receiver": {"sefd_per_receptor_jy": 400.0},
        "sky_temperature": "run_autocorrelations",
        "autocorrelations": "noise_and_receiver_bias",
        "store_noiseless": True,
        "weights_export": "sample_count",
    }
    data.update(overrides)
    return {key: value for key, value in data.items() if value is not None}


def _run(
    tmp_path: Path,
    *,
    component: str = "hybrid",
    noise: dict[str, Any] | None = None,
    **sections: Any,
) -> SimulationResult:
    tmp_path.mkdir(parents=True, exist_ok=True)
    mapping = hybrid_config_mapping(tmp_path, component=component, **sections)
    if noise is not None:
        mapping["noise"] = noise
    return Simulator.from_mapping(mapping, base_dir=tmp_path).run(progress=False)


@pytest.mark.parametrize("component", ["point", "healpix", "hybrid"])
def test_noise_runs_on_every_sky_and_names_its_noiseless_parent(
    tmp_path: Path, component: str
) -> None:
    clean = _run(tmp_path / "clean", component=component)
    noisy = _run(tmp_path / "noisy", component=component, noise=_noise())
    assert noisy.noise["noiseless_scientific_sha256"] == clean.scientific_sha256
    assert noisy.scientific_sha256 != clean.scientific_sha256
    assert noisy.noiseless_visibilities is not None
    assert np.array_equal(noisy.noiseless_visibilities, clean.visibilities)
    assert noisy.noise_sigma is not None and np.all(noisy.noise_sigma > 0.0)
    # Weights stay a sample count; the sigma is separate.
    assert np.all(noisy.weights == 1.0)
    difference = noisy.visibilities - clean.visibilities
    autos = [
        index
        for index, baseline in enumerate(noisy.selection.baselines)
        if baseline.ant1 == baseline.ant2
    ]
    assert np.all(difference[:, autos][..., 0].imag == 0.0)
    assert np.all(difference[:, autos][..., 3].imag == 0.0)


def test_a_run_without_noise_carries_no_noise_state(tmp_path: Path) -> None:
    result = _run(tmp_path)
    assert not result.noise
    assert result.noise_sigma is None and result.noiseless_visibilities is None
    assert "noise" not in result.resolved_config
    assert result.configuration_provenance is not None
    assert "noise" not in result.configuration_provenance["input_snapshot"]
    assert "noise" not in result.to_summary_snapshot()


def test_the_seed_changes_the_noise_but_not_the_parent(tmp_path: Path) -> None:
    first = _run(tmp_path / "a", noise=_noise(seed=1))
    second = _run(tmp_path / "b", noise=_noise(seed=2))
    assert first.scientific_sha256 != second.scientific_sha256
    assert (
        first.noise["noiseless_scientific_sha256"]
        == second.noise["noiseless_scientific_sha256"]
    )
    repeat = _run(tmp_path / "c", noise=_noise(seed=1))
    assert repeat.scientific_sha256 == first.scientific_sha256


def test_store_noiseless_false_keeps_only_the_parent_digest(tmp_path: Path) -> None:
    result = _run(tmp_path, noise=_noise(store_noiseless=False))
    assert result.noiseless_visibilities is None
    assert len(result.noise["noiseless_scientific_sha256"]) == 64


@pytest.mark.parametrize("sky", ["excluded", "run_autocorrelations"])
def test_noise_is_the_same_on_numpy_jax_and_dask(tmp_path: Path, sky: str) -> None:
    results = {
        backend: _run(
            tmp_path / backend,
            noise=_noise(sky_temperature=sky),
            execution={"backend": backend},
        )
        for backend in ("numpy", "jax", "dask")
    }
    reference = results["numpy"]
    assert reference.noise_sigma is not None
    for backend in ("jax", "dask"):
        other = results[backend]
        assert other.noise_sigma is not None
        if sky == "excluded":
            assert np.array_equal(other.noise_sigma, reference.noise_sigma)
        else:
            np.testing.assert_allclose(
                other.noise_sigma, reference.noise_sigma, rtol=1e-12
            )
        assert other.noiseless_visibilities is not None
        assert reference.noiseless_visibilities is not None
        np.testing.assert_allclose(
            other.visibilities - other.noiseless_visibilities,
            reference.visibilities - reference.noiseless_visibilities,
            rtol=1e-9,
            atol=1e-12,
        )


def test_a_cross_only_selection_gets_the_same_noise_from_internal_autos(
    tmp_path: Path,
) -> None:
    full = _run(tmp_path / "all", noise=_noise())
    cross = _run(
        tmp_path / "cross",
        noise=_noise(autocorrelations=None),
        baseline_selection={"correlations": "cross"},
    )
    assert list(cross.noise["internal_autocorrelation_antennas"]) == [0, 1]
    assert list(full.noise["internal_autocorrelation_antennas"]) == []
    index = [
        position
        for position, baseline in enumerate(full.selection.baselines)
        if baseline.ant1 != baseline.ant2
    ]
    assert full.noise_sigma is not None and cross.noise_sigma is not None
    np.testing.assert_allclose(
        cross.noise_sigma, full.noise_sigma[:, index], rtol=1e-12
    )
    assert cross.noiseless_visibilities is not None
    assert full.noiseless_visibilities is not None
    np.testing.assert_allclose(
        cross.visibilities - cross.noiseless_visibilities,
        (full.visibilities - full.noiseless_visibilities)[:, index],
        rtol=1e-9,
        atol=1e-12,
    )
    # Internal autos are never published.
    assert all(b.ant1 != b.ant2 for b in cross.selection.baselines)


def test_hdf5_round_trip_keeps_the_noise(tmp_path: Path) -> None:
    from radiosim.io.hdf5 import load_result_hdf5, write_result_hdf5

    for store in (True, False):
        result = _run(tmp_path / str(store), noise=_noise(store_noiseless=store))
        path = write_result_hdf5(result, tmp_path / f"noisy-{store}.h5")
        loaded = load_result_hdf5(path)
        assert loaded.scientific_sha256 == result.scientific_sha256
        assert loaded.provenance_sha256 == result.provenance_sha256
        assert dict(loaded.noise) == dict(result.noise)
        assert loaded.noise_sigma is not None and result.noise_sigma is not None
        assert np.array_equal(loaded.noise_sigma, result.noise_sigma)
        if store:
            assert loaded.noiseless_visibilities is not None
            assert np.array_equal(
                loaded.noiseless_visibilities, result.noiseless_visibilities
            )
        else:
            assert loaded.noiseless_visibilities is None
        assert loaded.scientifically_equal(result)


def test_hdf5_refuses_a_swapped_noiseless_cube(tmp_path: Path) -> None:
    import h5py

    from radiosim.io.hdf5 import load_result_hdf5, write_result_hdf5
    from radiosim.io.result_errors import ResultIOError

    result = _run(tmp_path, noise=_noise())
    path = write_result_hdf5(result, tmp_path / "noisy.h5")
    with h5py.File(path, "r+") as handle:
        dataset = handle["noise/noiseless_visibilities"]
        dataset[0, 0, 0, 0] = dataset[0, 0, 0, 0] + 1.0
    with pytest.raises(ResultIOError):
        load_result_hdf5(path)


@pytest.mark.parametrize(
    ("weights_export", "convention"),
    [("sample_count", "sum"), ("inverse_variance", "avg")],
)
def test_uvfits_and_ms_write_the_chosen_weight_meaning(
    tmp_path: Path, weights_export: str, convention: str
) -> None:
    import casacore.tables as tables

    from radiosim.io.measurement_set import (
        read_measurement_set,
        write_measurement_set,
    )
    from radiosim.io.uvfits import read_uvfits, write_uvfits

    result = _run(tmp_path, noise=_noise(weights_export=weights_export))
    assert result.noise_sigma is not None
    scale = 2.0 if convention == "avg" else 1.0
    sigma = scale * np.asarray(result.noise_sigma, dtype=np.float64)
    expected = (
        1.0 / sigma**2 if weights_export == "inverse_variance" else np.ones_like(sigma)
    )
    uvfits = write_uvfits(
        result,
        tmp_path / "noisy.uvfits",
        export_pol_convention=convention,
        export_feed_label_order="x_north",
        uvfits_antenna_numbers="add_one",
        uvfits_precision="float64",
    )
    np.testing.assert_allclose(read_uvfits(uvfits).weights, expected, rtol=1e-6)
    ms = write_measurement_set(
        result,
        tmp_path / "noisy.ms",
        export_pol_convention=convention,
        export_feed_label_order="x_north",
    )
    np.testing.assert_allclose(read_measurement_set(ms).weights, expected, rtol=1e-6)
    main = tables.table(os.fspath(ms), ack=False)
    try:
        sigma_spectrum = main.getcol("SIGMA_SPECTRUM")
        weight_spectrum = main.getcol("WEIGHT_SPECTRUM")
        sigma_column = main.getcol("SIGMA")
    finally:
        main.close()
    np.testing.assert_allclose(
        np.sort(sigma_spectrum.ravel()), np.sort(sigma.ravel()), rtol=1e-6
    )
    np.testing.assert_allclose(sigma_column, np.median(sigma_spectrum, axis=1))
    if weights_export == "inverse_variance":
        # pyuvdata placed WEIGHT_SPECTRUM itself; SIGMA_SPECTRUM must sit in the
        # same rows and correlations.
        np.testing.assert_allclose(weight_spectrum, sigma_spectrum**-2.0, rtol=1e-5)
    else:
        assert np.all(weight_spectrum == 1.0)


def test_mmode_refuses_noise_that_needs_internal_autos(tmp_path: Path) -> None:
    from tests.unit.test_simulator.test_mmode_point_shapes import (
        _compact_mmode_mapping,
    )

    mapping = _compact_mmode_mapping(tmp_path)
    mapping["baseline_selection"] = {"correlations": "cross"}
    mapping["noise"] = _noise(autocorrelations=None)
    simulator = Simulator.from_mapping(mapping, base_dir=tmp_path)
    with pytest.raises(UnsupportedConfigError) as error:
        simulator.run(progress=False)
    assert [issue.code for issue in error.value.issues] == [
        "mmode_noise_internal_autocorrelations"
    ]
    assert simulator.result is None


@pytest.mark.slow
def test_mmode_supports_noise_through_the_same_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.unit.test_simulator.test_mmode_point_shapes import (
        POINT_ONLY_SCIENTIFIC_SHA256,
        _compact_mmode_mapping,
        _load_sky,
        _sky,
    )

    _load_sky(monkeypatch, _sky(None))
    mapping = _compact_mmode_mapping(tmp_path)
    mapping["noise"] = _noise()
    result = Simulator.from_mapping(mapping, base_dir=tmp_path).run(progress=False)
    assert result.solver.solver == "mmode"
    # The noiseless parent is the pinned m-mode digest of the same run.
    assert result.noise["noiseless_scientific_sha256"] == POINT_ONLY_SCIENTIFIC_SHA256
    assert result.noise_sigma is not None and np.all(result.noise_sigma > 0.0)
