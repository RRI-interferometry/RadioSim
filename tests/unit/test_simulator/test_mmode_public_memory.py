"""Public memory estimates dispatch the resolved m-mode dimensions."""

import pytest

from radiosim import Simulator
from radiosim.core.mmode.solver import estimate_mmode_memory
from tests.fixtures.configs import valid_config_mapping


def _mapping(
    tmp_path,
    *,
    lmax=4,
    mmax=3,
    nside=4,
    samples=49,
    budget=1 << 28,
    precision="double",
):
    mapping = valid_config_mapping(tmp_path)
    mapping["obs_time"] = {
        "mode": "full_sidereal",
        "start_time": "2025-01-01T00:00:00",
        "sidereal_samples": samples,
        "integration_fraction": 1.0,
    }
    mapping["execution"].update(
        {
            "simulator": "mmode",
            "precision": {"preset": precision},
            "mmode": {
                "convention": "radiosim.mmode-forward.v1",
                "frame_model": "radiosim.frozen-cirs-rigid-era.v2",
                "harmonic_convention": "radiosim.shaw-polarized-harmonics.v2",
                "lmax": lmax,
                "mmax": mmax,
                "quadrature_nside": nside,
                "working_memory_bytes": budget,
                "deficit_tolerance": "recorded_only",
            },
        }
    )
    return mapping


@pytest.mark.parametrize("setup_first", [False, True])
@pytest.mark.parametrize("precision", ["double", "mixed"])
@pytest.mark.parametrize("dimensions", [(4, 3, 4, 49), (8, 6, 8, 97)])
def test_public_mmode_memory_estimate_uses_resolved_dimensions(
    tmp_path, monkeypatch, setup_first, precision, dimensions
):
    from radiosim.core.mmode import solver

    def no_computation(request):
        pytest.fail("memory estimation must not solve visibilities")

    monkeypatch.setattr(solver, "_mmode_pipeline", no_computation)
    lmax, mmax, nside, samples = dimensions
    simulator = Simulator.from_mapping(
        _mapping(
            tmp_path,
            lmax=lmax,
            mmax=mmax,
            nside=nside,
            samples=samples,
            precision=precision,
        ),
        base_dir=tmp_path,
    )
    if setup_first:
        simulator.setup()
    actual = simulator.get_memory_estimate()
    expected = estimate_mmode_memory(
        n_antennas=2,
        n_baselines=3,
        n_frequencies=3,
        lmax=lmax,
        mmax=mmax,
        quadrature_nside=nside,
        sidereal_samples=samples,
        working_memory_bytes=1 << 28,
    )
    for key, value in expected.as_mapping().items():
        assert actual[key] == value
    assert actual["total_bytes"] == sum(actual["components"].values())
    assert actual["total_bytes"] == expected.total_bytes
    assert isinstance(actual["total_human"], str)
    # The estimator uses host float64/complex128 even for fast output precision.
    assert actual["precision_factor"] == 1.0
    assert simulator.result is None
    assert simulator.get_memory_estimate() == actual


def test_public_mmode_memory_estimate_rejects_insufficient_budget(tmp_path):
    simulator = Simulator.from_mapping(_mapping(tmp_path, budget=1), base_dir=tmp_path)
    with pytest.raises(ValueError):
        simulator.get_memory_estimate()
    assert simulator.result is None
