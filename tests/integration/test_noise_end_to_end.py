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
from radiosim.core.noise import (
    NOISE_GENERATOR,
    OSKAR_NOISE_GENERATOR,
    NoiseUnsupportedError,
)
from radiosim.core.result import SimulationResult
from tests.fixtures.configs import backend_execution, hybrid_config_mapping
from tests.support.digest_cells import assert_digest_in_cell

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


#: The noisy digest of the default hybrid run with ``_noise()`` (seed 7, sky
#: from the run's autocorrelations, noise and receiver bias on the autos), and
#: its noiseless parent.  A change to the generator, the radiometer equation,
#: the sigma, the noise record or the hash moves the first; only a change to
#: the noiseless run moves the second.  The noise uses NumPy's float64 ``log``,
#: ``sqrt``, ``cos`` and ``sin``, so a platform whose libm rounds one of them
#: differently can move the first digest without any RadioSim change.
#: Both were re-measured on osx-arm64 py311 (two fresh processes) when the UTC
#: grid became exact (queue row 70): the two-part Julian dates, which both
#: digests hash, moved to their correctly rounded values, while the noisy and
#: the noiseless cubes stayed bit-identical.
#: Both were re-measured on 2026-12-11 (queue row 62, item b): the analytic
#: beam now takes ``sin(theta)`` from ``cos(alt)`` instead of
#: ``sin(fl(pi/2) - alt)``, which moves the noiseless cube by at most 6.7e-15
#: of its peak and leaves the sigma bit-identical; they were ``92ee5d26...``
#: and ``588de9cd...`` before, on the parent ``b55f779``.
#: The two changes met at a merge and both were re-measured there (two fresh
#: processes): the noisy and noiseless cubes are bit-identical to row 62's, and
#: row 70's dates enter the digest on top; a tree holding only those two changes
#: gives the same values.
#: One value per cell (queue row 47).  The four cells' sigmas are bit-identical
#: and their noiseless cubes differ by round-off: at most 4.1e-15 of the peak
#: between the two Pythons of one platform, 4.9e-13 between osx-arm64 and
#: linux-64.
#: They moved again, the cubes still bit-identical, when the resolved site
#: became the configured one (queue row 71), and again, the cubes too, when
#: the test site went from 1073 m to HERA's registry height, 1051.69 m (row A3).
#: The two rows were measured on a branch without rows 47 and 62; every cell
#: was re-measured on the merged tree at checkpoint 2.
#: Row 69 then moved both digests again: ``receptor_sha256`` no longer hashes
#: each receptor's rule, so every ``scientific_sha256`` moved once.
#: The osx-64 noiseless cells were harvested (queue row 10) from the failure
#: logs of GitHub-hosted CI run 50844355261 at ``5af78083``, jobs
#: ``osx-64 / Python 3.11`` and ``osx-64 / Python 3.12`` (``macos-15-intel``, an
#: Intel Core i7-8700B, under the test session's CPU pin).  The log gives only
#: the digest, so no osx-64 cube was compared.  That run never computed the noisy
#: digest, because the test checks the noiseless one first.  The osx-64 noisy
#: cells come from the failure logs of the next run, CI run 50926576904 at
#: ``1da1506e`` (jobs ``osx-64 / Python 3.11`` and ``osx-64 / Python 3.12``,
#: the same runner class and pin), where the noiseless digests above passed.
#: Each was measured in its own cell and differs from every other cell's, as
#: the noiseless ones do.  No cube was compared here either.
NOISY_HYBRID_SCIENTIFIC_SHA256 = {
    "osx-arm64-py311": (
        "240a20ef0c7b1cdc56ebabc20b27cfccf3c3e71a1517879fb6d2f3a7ab1e58f3"
    ),
    "osx-arm64-py312": (
        "4942b42f31d4bbad3b7c498890e6cd83929ac6c6de05e6314eb21e2c85b205b2"
    ),
    "linux-64-py311": (
        "3815209f34f2d3dcc52220158005fa1da5efa7a16e9a8e8d7575c082d835dec8"
    ),
    "linux-64-py312": (
        "283c0606bcb00bafff68a03e9ec5a39848ee085b270d60323796a7ca5130d5e6"
    ),
    "osx-64-py311": (
        "8176ce81c6797fe841c7938908d63ffdcd43ee603173c675d42e75b21b60c28e"
    ),
    "osx-64-py312": (
        "8baf9f6c4c559eb63b75775fe51afdee78f232f49fe8b947190933ff9b72f420"
    ),
}
#: Queue row M1 moved the noiseless hybrid digest through the ``execution_path``
#: label alone (an unpolarized sky: the Stokes-I point kernel, now ``"scalar"``).
#: osx-arm64 Python 3.11 was ``dbb75f0b...``; osx-arm64 measured on an M1 Pro,
#: linux-64 on ``compute04``; the osx-64 cells come from the failure logs of CI
#: run 51743408743 at ``9a0de8f0`` (the osx-64 noisy cells above come from the
#: run after it, 51771008990 at ``0da1621b``).
#: The noisy digest above moved with it (the noise record names the noiseless
#: digest), and was measured in a second run once the noiseless pin passed.
NOISELESS_HYBRID_SCIENTIFIC_SHA256 = {
    "osx-arm64-py311": (
        "280301f233b4ad181e0bbb5f2c033ce222409e104b1edbf790dd7ebfc496adfc"
    ),
    "osx-arm64-py312": (
        "3beadb6fa5ca9dc59a2c97b24edf88899b2f3f6b57b40e5273a7b64062a111dc"
    ),
    "linux-64-py311": (
        "aa37701dba7de203afa4a664e95da64e506bfb414eafbaa970b3c6278bda1eb8"
    ),
    "linux-64-py312": (
        "30c52a69d137ada0992b8e0dfdc8c195029bcec1ae6b08ccd53dd408f694de30"
    ),
    "osx-64-py311": (
        "556cb9bed7e011104847a92739ecc6d280cdc436d64db42c150956e72e7a813a"
    ),
    "osx-64-py312": (
        "e35f5422dfe59c72b54ce3f0b8ed924a365747e167ad13acfd2fb39dd6c87c33"
    ),
}


def test_the_noisy_scientific_digest_is_pinned(tmp_path: Path) -> None:
    result = _run(tmp_path, noise=_noise())
    assert_digest_in_cell(
        NOISELESS_HYBRID_SCIENTIFIC_SHA256,
        "noiseless hybrid run",
        result.noise["noiseless_scientific_sha256"],
    )
    assert_digest_in_cell(
        NOISY_HYBRID_SCIENTIFIC_SHA256, "noisy hybrid run", result.scientific_sha256
    )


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
            execution=backend_execution(backend),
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


def test_internal_autos_run_without_the_closure_error_m(tmp_path: Path) -> None:
    """``M`` is resolved against the published crosses and has no auto entry.

    The internal autocorrelation solve drops it and keeps everything else, so
    the system powers, and with them the sigma, are those of the same run
    without ``M``; only the visibilities carry ``M``.
    """
    closure = {
        "M": {
            "matrix": [[[1.04, 0.0], [1.0, 0.0]], [[1.0, 0.0], [0.96, 0.0]]],
            "per_baseline": [
                {
                    "antennas": [0, 1],
                    "matrix": [[[0.9, 0.0], [1.1, 0.0]], [[1.2, 0.0], [0.8, 0.0]]],
                }
            ],
        }
    }
    with_m = _run(
        tmp_path / "with_m",
        noise=_noise(autocorrelations=None),
        baseline_selection={"correlations": "cross"},
        jones=closure,
    )
    without_m = _run(
        tmp_path / "without_m",
        noise=_noise(autocorrelations=None),
        baseline_selection={"correlations": "cross"},
    )
    assert list(with_m.noise["internal_autocorrelation_antennas"]) == [0, 1]
    assert with_m.noise_sigma is not None and without_m.noise_sigma is not None
    assert np.array_equal(with_m.noise_sigma, without_m.noise_sigma)
    assert with_m.noiseless_visibilities is not None
    assert without_m.noiseless_visibilities is not None
    assert not np.array_equal(
        with_m.noiseless_visibilities, without_m.noiseless_visibilities
    )
    # The same draws: the noise itself agrees too, up to the one rounding of
    # each noisy sum.
    np.testing.assert_allclose(
        with_m.visibilities - with_m.noiseless_visibilities,
        without_m.visibilities - without_m.noiseless_visibilities,
        rtol=1e-12,
        atol=1e-15,
    )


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


def _per_part_sigma(result: SimulationResult) -> np.ndarray:
    """The noise sigma of one real or imaginary part, ``sum`` convention.

    Written independently of the writer: complex noise splits its variance
    evenly between the parts; a parallel-hand autocorrelation is real.
    """
    assert result.noise_sigma is not None
    sigma = np.asarray(result.noise_sigma, dtype=np.float64) / np.sqrt(2.0)
    for index, baseline in enumerate(result.selection.baselines):
        if baseline.ant1 == baseline.ant2:
            sigma[:, index, :, 0] *= np.sqrt(2.0)
            sigma[:, index, :, 3] *= np.sqrt(2.0)
    return sigma


def test_the_per_part_sigma_is_the_spread_of_each_part(tmp_path: Path) -> None:
    """The file sigma is per part: check it against the drawn noise itself."""
    result = _run(
        tmp_path,
        noise=_noise(sky_temperature="excluded"),
        obs_frequency={"frequency_bandwidth": 200.0},
    )
    assert result.noiseless_visibilities is not None
    noise = np.asarray(result.visibilities, dtype=np.complex128) - np.asarray(
        result.noiseless_visibilities, dtype=np.complex128
    )
    sigma = _per_part_sigma(result)
    crosses = [
        index
        for index, baseline in enumerate(result.selection.baselines)
        if baseline.ant1 != baseline.ant2
    ]
    standardised = noise[:, crosses] / sigma[:, crosses]
    count = standardised.size
    for part in (standardised.real, standardised.imag):
        assert abs(np.mean(part**2) - 1.0) < 6.0 * np.sqrt(2.0 / count)


@pytest.mark.parametrize(
    ("weights_export", "convention"),
    [
        ("sample_count", "sum"),
        ("sample_count", "avg"),
        ("inverse_variance", "sum"),
        ("inverse_variance", "avg"),
    ],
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

    # Two channels: an even count, where separate medians of SIGMA and WEIGHT
    # over channels would disagree.
    result = _run(
        tmp_path,
        noise=_noise(weights_export=weights_export),
        obs_frequency={"frequency_bandwidth": 1.0},
    )
    assert result.noise_sigma is not None
    assert result.frequencies_hz.size == 2
    scale = 2.0 if convention == "avg" else 1.0
    part = _per_part_sigma(result)
    file_sigma = scale * part
    # Readers return the sum convention: visibilities and weights alike.
    expected = (
        1.0 / part**2 if weights_export == "inverse_variance" else np.ones_like(part)
    )
    uvfits = write_uvfits(
        result,
        tmp_path / "noisy.uvfits",
        export_pol_convention=convention,
        export_feed_label_order="x_north",
        uvfits_antenna_numbers="add_one",
        uvfits_precision="float64",
    )
    from_uvfits = read_uvfits(uvfits)
    assert from_uvfits.weights_meaning == weights_export
    np.testing.assert_allclose(from_uvfits.weights, expected, rtol=1e-6)
    ms = write_measurement_set(
        result,
        tmp_path / "noisy.ms",
        export_pol_convention=convention,
        export_feed_label_order="x_north",
    )
    from_ms = read_measurement_set(ms)
    assert from_ms.weights_meaning == weights_export
    np.testing.assert_allclose(from_ms.weights, expected, rtol=1e-6)
    main = tables.table(os.fspath(ms), ack=False)
    try:
        sigma_spectrum = main.getcol("SIGMA_SPECTRUM")
        weight_spectrum = main.getcol("WEIGHT_SPECTRUM")
        sigma_column = main.getcol("SIGMA")
        weight_column = main.getcol("WEIGHT")
    finally:
        main.close()
    np.testing.assert_allclose(
        np.sort(sigma_spectrum.ravel()), np.sort(file_sigma.ravel()), rtol=1e-6
    )
    np.testing.assert_allclose(sigma_column, np.median(sigma_spectrum, axis=1))
    if weights_export == "inverse_variance":
        # pyuvdata placed WEIGHT_SPECTRUM itself; SIGMA_SPECTRUM must sit in the
        # same rows and correlations, and the file stores the file convention.
        np.testing.assert_allclose(weight_spectrum, sigma_spectrum**-2.0, rtol=1e-5)
        np.testing.assert_allclose(
            np.sort(weight_spectrum.ravel()),
            np.sort((file_sigma**-2.0).ravel()),
            rtol=1e-5,
        )
        # The row summaries agree exactly: WEIGHT = SIGMA**-2.
        np.testing.assert_array_equal(
            weight_column, (1.0 / np.square(sigma_column)).astype(np.float32)
        )
    else:
        assert np.all(weight_spectrum == 1.0)
        assert np.all(weight_column == 1.0)


def _witnessed_mmode_pairs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **sections: Any
) -> list[tuple[tuple[tuple[int, int], ...], tuple[str, ...]]]:
    """Run an m-mode document with a stand-in solver that returns flat spectra.

    Returns the baseline pairs and the baseline terms of every solve the run
    asked for: the published one, then any internal one.
    """
    from radiosim.simulator.base import SkySolveOutcome
    from radiosim.simulator.mmode import MModeSimulator
    from tests.unit.test_simulator.test_mmode_point_shapes import (
        _compact_mmode_mapping,
    )

    solved: list[tuple[tuple[tuple[int, int], ...], tuple[str, ...]]] = []

    class Stop(Exception):
        pass

    def solve(self: Any, request: Any) -> Any:
        pairs = tuple(request.instrument.selected_pairs)
        solved.append((pairs, request.jones.baseline_letters))
        if len(solved) == 2:
            raise Stop
        shape = (len(request.time_grid), len(pairs), len(request.frequencies), 2, 2)
        return SkySolveOutcome(
            receptor_visibilities=request.backend.asarray(np.zeros(shape, complex)),
            components=("point",),
            component_element_counts=(1,),
            execution_path="scalar",
            component_seconds=(0.0,),
            solver_record=None,
        )

    monkeypatch.setattr(MModeSimulator, "solve", solve)
    mapping = _compact_mmode_mapping(tmp_path)
    mapping.update(sections)
    with pytest.raises(Stop):
        Simulator.from_mapping(mapping, base_dir=tmp_path).run(progress=False)
    return solved


def test_mmode_solves_the_autocorrelations_the_noise_needs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cross-only selection asks the same strategy for the missing autos."""
    solved = _witnessed_mmode_pairs(
        tmp_path,
        monkeypatch,
        baseline_selection={"correlations": "cross"},
        noise=_noise(autocorrelations=None),
    )
    assert solved == [(((0, 1),), ()), (((0, 0), (1, 1)), ())]


@pytest.mark.slow
def test_a_cross_only_mmode_run_draws_the_noise_of_a_full_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The internally solved autos are the published ones of a full selection.

    The noise of a baseline is a function of its antennas, its sample and the
    system powers, so the cross of both runs carries the same sigma and the same
    draw exactly when the internal autocorrelations are right; the bound is
    rounding, because the two solves sum their baselines in different batches.
    """
    from tests.unit.test_simulator.test_mmode_point_shapes import (
        _compact_mmode_mapping,
        _load_sky,
        _sky,
    )

    _load_sky(monkeypatch, _sky(None))
    results: dict[str, Any] = {}
    for correlations in ("cross", "all"):
        mapping = _compact_mmode_mapping(tmp_path)
        mapping["baseline_selection"] = {"correlations": correlations}
        # Receivers weak enough that the sky is a large part of the power.
        mapping["noise"] = _noise(
            receiver={"sefd_per_receptor_jy": 2.0},
            **({"autocorrelations": None} if correlations == "cross" else {}),
        )
        results[correlations] = Simulator.from_mapping(mapping, base_dir=tmp_path).run(
            progress=False
        )
    cross, full = results["cross"], results["all"]
    assert [(b.ant1.number, b.ant2.number) for b in cross.selection.baselines] == [
        (0, 1)
    ]
    (index,) = [
        position
        for position, b in enumerate(full.selection.baselines)
        if b.ant1.number != b.ant2.number
    ]
    np.testing.assert_allclose(
        cross.noise_sigma[:, 0], full.noise_sigma[:, index], rtol=1e-13
    )
    np.testing.assert_allclose(
        np.asarray(cross.visibilities)[:, 0],
        np.asarray(full.visibilities)[:, index],
        rtol=0.0,
        atol=1e-13 * float(np.max(np.abs(full.visibilities))),
    )
    # The sky matters: without it the sigma is the receiver's alone.
    receiver = 1.0 / np.sqrt(
        np.asarray(cross.time_grid.integration_time_seconds)[0] * 1e6
    )
    assert float(np.max(cross.noise_sigma)) > 1.2 * receiver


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
    assert_digest_in_cell(
        POINT_ONLY_SCIENTIFIC_SHA256,
        "point-only m-mode run",
        result.noise["noiseless_scientific_sha256"],
    )
    assert result.noise_sigma is not None and np.all(result.noise_sigma > 0.0)


#: Two antennas whose four receptors all differ, in Jy.
_RECEPTOR_SEFD = {0: (300.0, 500.0), 1: (400.0, 700.0)}


def _per_receptor_noise(**overrides: Any) -> dict[str, Any]:
    return _noise(
        receiver={
            "sefd_per_receptor_jy": {
                "antennas": {
                    number: {"x": x, "y": y}
                    for number, (x, y) in _RECEPTOR_SEFD.items()
                }
            }
        },
        sky_temperature="excluded",
        **overrides,
    )


def test_separate_receptor_values_reach_every_product(tmp_path: Path) -> None:
    """The run's sigma is ``sqrt(S_pa S_qb / (4 dnu tau))`` per product."""
    result = _run(tmp_path, noise=_per_receptor_noise())
    assert result.noise_sigma is not None
    samples = (
        np.asarray(result.time_grid.integration_time_seconds)[:, None]
        * np.asarray(result.channel_widths_hz)[None, :]
    )
    for index, baseline in enumerate(result.selection.baselines):
        p, q = baseline.ant1.number, baseline.ant2.number
        for product, (a, b) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
            if p == q and a == b:
                expected = _RECEPTOR_SEFD[p][a] / 2.0 / np.sqrt(samples)
            else:
                expected = np.sqrt(
                    _RECEPTOR_SEFD[p][a] * _RECEPTOR_SEFD[q][b] / (4.0 * samples)
                )
            np.testing.assert_allclose(
                result.noise_sigma[:, index, :, product], expected, rtol=1e-15
            )
    receiver = result.noise["receiver"]
    assert receiver["receptor_values"] == "per_receptor"


def test_unequal_receptors_reported_in_another_basis_are_refused(
    tmp_path: Path,
) -> None:
    from radiosim.core.noise import NoiseUnsupportedError

    with pytest.raises(NoiseUnsupportedError) as error:
        _run(
            tmp_path,
            noise=_per_receptor_noise(),
            receptors={"default": {"basis": "linear"}, "output_basis": "circular"},
        )
    assert error.value.code == "noise_receptor_values_basis_transform"


def test_the_generator_check_is_on_the_run_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run whose generator is not the implemented one is refused.

    The run builds its plan through the plan's own checks, so pretending the
    implemented generator is another one makes the configured one unknown.
    """
    import radiosim.core.noise as noise_module

    monkeypatch.setattr(noise_module, "NOISE_GENERATOR", "another.generator.v1")
    with pytest.raises(noise_module.NoiseUnsupportedError) as error:
        _run(tmp_path, noise=_noise())
    assert error.value.code == "noise_generator_unknown"


def _oskar_noise(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "generator": OSKAR_NOISE_GENERATOR,
        "sky_temperature": "excluded",
        "autocorrelations": "oskar_noise_and_bias",
    }
    return _noise(**{**data, **overrides})


def test_oskar_noise_is_the_same_on_numpy_jax_and_dask(tmp_path: Path) -> None:
    """The added noise is identical: it is drawn on the host from the seed."""
    from radiosim.core.noise import oskar_draw_index, oskar_unit_normals

    results = {
        backend: _run(
            tmp_path / backend,
            noise=_oskar_noise(),
            execution=backend_execution(backend),
        )
        for backend in ("numpy", "jax", "dask")
    }
    reference = results["numpy"]
    assert reference.noise["generator"] == OSKAR_NOISE_GENERATOR
    assert reference.noise_sigma is not None
    times, _, channels, _ = reference.visibilities.shape
    slices = np.arange(times * channels).reshape(times, channels)
    cross = next(
        index
        for index, baseline in enumerate(reference.selection.baselines)
        if baseline.ant1 != baseline.ant2
    )
    # Two antennas: the one cross baseline is OSKAR's first draw of a slice.
    draws = oskar_unit_normals(7, oskar_draw_index(2, 0, 1), slices)
    expected = reference.noise_sigma[:, cross] / np.sqrt(2.0)
    expected = expected * (draws[..., 0::2] + 1j * draws[..., 1::2])
    for result in results.values():
        assert result.noise_sigma is not None
        assert np.array_equal(result.noise_sigma, reference.noise_sigma)
        assert result.noiseless_visibilities is not None
        added = result.visibilities - result.noiseless_visibilities
        np.testing.assert_allclose(added[:, cross], expected, rtol=1e-9, atol=1e-12)


def test_oskar_noise_survives_an_hdf5_round_trip(tmp_path: Path) -> None:
    from radiosim.io.hdf5 import load_result_hdf5, write_result_hdf5

    result = _run(tmp_path, noise=_oskar_noise())
    path = tmp_path / "oskar.h5"
    write_result_hdf5(result, path)
    loaded = load_result_hdf5(path)
    assert loaded.scientific_sha256 == result.scientific_sha256
    assert dict(loaded.noise) == dict(result.noise)


def test_a_run_oskar_cannot_hold_is_refused_before_the_beams(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_beams(*_: object, **__: object) -> None:
        raise AssertionError("the beams were loaded")

    monkeypatch.setattr(Simulator, "_ensure_beam_assignments", no_beams)
    with pytest.raises(NoiseUnsupportedError) as error:
        _run(
            tmp_path,
            noise=_oskar_noise(),
            receptors={"default": {"basis": "linear"}, "output_basis": "circular"},
        )
    assert error.value.code == "noise_oskar_receptor_basis"


def test_oskar_autocorrelations_survive_the_file_formats(tmp_path: Path) -> None:
    """OSKAR draws XY and YX of an autocorrelation apart; the files keep both.

    A file stores the conjugate of RadioSim's visibility (times a ``w`` phase that
    is 1 on an autocorrelation).
    """
    from radiosim.io.measurement_set import (
        read_measurement_set,
        write_measurement_set,
    )
    from radiosim.io.uvfits import read_uvfits, write_uvfits

    result = _run(tmp_path, noise=_oskar_noise(weights_export="inverse_variance"))
    autos = [
        index
        for index, baseline in enumerate(result.selection.baselines)
        if baseline.ant1 == baseline.ant2
    ]
    hands = result.visibilities[:, autos]
    assert np.max(np.abs(hands[..., 1] - np.conj(hands[..., 2]))) > 1e-3
    uvfits = write_uvfits(
        result,
        tmp_path / "oskar.uvfits",
        export_pol_convention="avg",
        export_feed_label_order="x_east",
        uvfits_antenna_numbers="add_one",
        uvfits_precision="float64",
    )
    ms = write_measurement_set(
        result,
        tmp_path / "oskar.ms",
        export_pol_convention="avg",
        export_feed_label_order="x_east",
    )
    for loaded, rtol in (
        (read_uvfits(uvfits), 1e-12),
        (read_measurement_set(ms), 1e-6),
    ):
        np.testing.assert_allclose(
            np.conj(loaded.visibilities[:, autos]), hands, rtol=rtol
        )
