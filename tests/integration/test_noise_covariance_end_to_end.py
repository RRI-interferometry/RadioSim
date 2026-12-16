"""Correlated thermal noise end to end: backends, selections, files, refusals."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from radiosim.core.result import InvalidResultError, SimulationResult
from tests.fixtures.configs import backend_execution
from tests.integration.test_noise_end_to_end import (
    _noise,
    _per_receptor_noise,
    _run,
)

pytestmark = pytest.mark.integration

CORRELATED = ("baseline_covariance", "array_covariance")


def _weak(**overrides: Any) -> dict[str, Any]:
    """A noise section whose receiver is as weak as the fixture's 1 mJy sky.

    The sky's coherence between receptors then shapes the noise; behind the
    400 Jy receiver of ``_noise()`` it would be lost.
    """
    return _noise(receiver={"sefd_per_receptor_jy": 1.0e-3}, **overrides)


#: The added noise is about 1e-6 Jy; this is far below it.
ATOL_JY = 1.0e-14


def _added(result: SimulationResult) -> np.ndarray:
    assert result.noiseless_visibilities is not None
    return np.asarray(result.visibilities - result.noiseless_visibilities)


def _crosses(result: SimulationResult) -> list[int]:
    return [
        index
        for index, baseline in enumerate(result.selection.baselines)
        if baseline.ant1 != baseline.ant2
    ]


def test_each_model_changes_the_noise_and_nothing_else(tmp_path: Path) -> None:
    """Effect test: same parent and sigma, different draws on every baseline."""
    results = {
        model: _run(tmp_path / model, noise=_weak(model=model))
        for model in ("independent", *CORRELATED)
    }
    reference = results["independent"]
    assert reference.noise_sigma is not None
    assert len({r.scientific_sha256 for r in results.values()}) == 3
    for model in CORRELATED:
        result = results[model]
        assert (
            result.noise["noiseless_scientific_sha256"]
            == reference.noise["noiseless_scientific_sha256"]
        )
        assert np.array_equal(result.noise_sigma, reference.noise_sigma)
        assert np.all(result.weights == 1.0)
        change = np.abs(_added(result) - _added(reference))[:, _crosses(result)]
        sigma = reference.noise_sigma[:, _crosses(result)]
        assert np.max(change / sigma) > 0.1


@pytest.mark.parametrize("model", CORRELATED)
def test_correlated_noise_is_the_same_on_numpy_jax_and_dask(
    tmp_path: Path, model: str
) -> None:
    results = {
        backend: _run(
            tmp_path / backend,
            noise=_weak(model=model),
            execution=backend_execution(backend),
        )
        for backend in ("numpy", "jax", "dask")
    }
    reference = results["numpy"]
    assert results["dask"].scientific_sha256 == reference.scientific_sha256
    np.testing.assert_allclose(
        _added(results["jax"]), _added(reference), rtol=1e-9, atol=ATOL_JY
    )


@pytest.mark.parametrize("model", CORRELATED)
def test_a_cross_only_selection_draws_the_same_correlated_noise(
    tmp_path: Path, model: str
) -> None:
    full = _run(tmp_path / "all", noise=_weak(model=model))
    cross = _run(
        tmp_path / "cross",
        noise=_weak(model=model, autocorrelations=None),
        baseline_selection={"correlations": "cross"},
    )
    assert list(cross.noise["internal_autocorrelation_antennas"]) == [0, 1]
    assert all(b.ant1 != b.ant2 for b in cross.selection.baselines)
    np.testing.assert_allclose(
        _added(cross), _added(full)[:, _crosses(full)], rtol=1e-9, atol=ATOL_JY
    )


def test_array_covariance_solves_the_baselines_the_selection_drops(
    tmp_path: Path,
) -> None:
    """With only the autos published the cross is solved, and nothing changes."""
    full = _run(tmp_path / "all", noise=_weak(model="array_covariance"))
    autos = _run(
        tmp_path / "autos",
        noise=_weak(model="array_covariance"),
        baseline_selection={"correlations": "auto"},
    )
    assert autos.noise["covariance"]["internal_pair_count"] == 1
    kept = [i for i in range(len(full.selection.baselines)) if i not in _crosses(full)]
    np.testing.assert_allclose(
        _added(autos), _added(full)[:, kept], rtol=1e-9, atol=ATOL_JY
    )


@pytest.mark.parametrize("model", CORRELATED)
def test_the_closure_error_stays_out_of_the_coherence(
    tmp_path: Path, model: str
) -> None:
    """``M`` is the correlator's error, not the voltages': same noise without it.

    The parallel-hand factor 3 puts the published visibilities above what the
    two powers allow, so using them would be refused.
    """
    closure = {
        "M": {
            "matrix": [[[3.0, 0.0], [1.0, 0.0]], [[1.0, 0.0], [3.0, 0.0]]],
        }
    }
    noise = _weak(model=model)
    with_m = _run(tmp_path / "with_m", noise=noise, jones=closure)
    without_m = _run(tmp_path / "without_m", noise=noise)
    assert not np.array_equal(
        with_m.noiseless_visibilities, without_m.noiseless_visibilities
    )
    np.testing.assert_allclose(
        _added(with_m), _added(without_m), rtol=1e-9, atol=ATOL_JY
    )


@pytest.mark.parametrize("model", CORRELATED)
def test_unequal_receptors_run_in_another_reported_basis(
    tmp_path: Path, model: str
) -> None:
    """What the independent model refuses: the bias then correlates R and L."""
    result = _run(
        tmp_path,
        noise=_per_receptor_noise(model=model),
        receptors={"default": {"basis": "linear"}, "output_basis": "circular"},
    )
    auto = _added(result)[:, 0]
    # Antenna 0 has SEFDs 300 (x, east) and 500 (y, north) Jy.
    np.testing.assert_allclose(np.mean(auto[..., 1].real), 50.0, atol=5.0)
    assert result.noise["receiver"]["receptor_values"] == "per_receptor"


@pytest.mark.parametrize("model", CORRELATED)
def test_correlated_noise_survives_an_hdf5_round_trip(
    tmp_path: Path, model: str
) -> None:
    from radiosim.core.result import _loaded_noise_snapshot
    from radiosim.io.hdf5 import load_result_hdf5, write_result_hdf5

    result = _run(tmp_path, noise=_weak(model=model))
    loaded = load_result_hdf5(write_result_hdf5(result, tmp_path / "noisy.h5"))
    assert loaded.scientific_sha256 == result.scientific_sha256
    assert dict(loaded.noise["covariance"]) == dict(result.noise["covariance"])
    record: dict[str, Any] = dict(result.noise)
    for broken in (
        {k: v for k, v in record.items() if k != "covariance"},
        {**record, "model": "independent"},
    ):
        with pytest.raises(InvalidResultError, match="unexpected fields"):
            _loaded_noise_snapshot(broken)


@pytest.mark.parametrize(
    ("model", "correlations", "internal"),
    [
        ("baseline_covariance", "cross", ((0, 0), (1, 1))),
        ("array_covariance", "cross", ((0, 0), (1, 1))),
        ("array_covariance", "auto", ((0, 1),)),
    ],
)
def test_mmode_solves_the_pairs_a_correlated_model_needs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    correlations: str,
    internal: tuple[tuple[int, int], ...],
) -> None:
    from tests.integration.test_noise_end_to_end import _witnessed_mmode_pairs

    noise = _noise(model=model)
    if correlations == "cross":
        del noise["autocorrelations"]
    solved = _witnessed_mmode_pairs(
        tmp_path,
        monkeypatch,
        baseline_selection={"correlations": correlations},
        noise=noise,
    )
    assert solved[1] == (internal, ())


def test_mmode_solves_the_coherence_again_without_the_closure_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``M`` is a correlator error, so the voltages' coherence excludes it."""
    from tests.integration.test_noise_end_to_end import _witnessed_mmode_pairs

    solved = _witnessed_mmode_pairs(
        tmp_path,
        monkeypatch,
        baseline_selection={"correlations": "all"},
        noise=_noise(model="baseline_covariance"),
        jones={
            "M": {"per_baseline": [{"antennas": [0, 1], "matrix": [[1.1, 1], [1, 1]]}]}
        },
    )
    assert solved == [
        (((0, 0), (0, 1), (1, 1)), ("M",)),
        (((0, 0), (0, 1), (1, 1)), ()),
    ]
