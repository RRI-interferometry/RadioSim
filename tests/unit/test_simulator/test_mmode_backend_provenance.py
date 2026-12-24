"""Public results distinguish m-mode computation from output-array wrapping."""

from types import SimpleNamespace

import numpy as np
import pytest

from radiosim import Simulator
from radiosim.backends import get_backend
from radiosim.io.result_format import ResultFormat
from tests.fixtures.configs import backend_execution, valid_config_mapping
from tests.unit.test_io.test_standard_visibility import _mmode_direct_gate
from tests.unit.test_simulator.test_mmode_public_memory import _mapping


@pytest.mark.parametrize("backend", ["numpy", "auto", "jax"])
@pytest.mark.parametrize("precision", ["double", "mixed"])
def test_public_mmode_reports_the_selected_backend_without_jit(
    tmp_path, monkeypatch, backend, precision
):
    from radiosim.core.mmode import solver
    from radiosim.io.hdf5 import load_result_hdf5

    calls = []

    def numpy_pipeline(request):
        # A bounded numerical fixture; keep the real strategy, backend wrapping,
        # result construction and serialization in the public run path.
        calls.append(request)
        shape = (
            len(request.time_grid),
            len(request.instrument.selected_pairs),
            len(request.frequencies),
            4,
        )
        cube = np.ones(shape, dtype=np.complex128)
        return {
            "gate": _mmode_direct_gate(cube.size),
            "grid": request.era_grid,
            "dimensions": request.mmode,
            "certificate": SimpleNamespace(
                certificate_sha256="0" * 64,
                frozen_gauss128_cube_sha256="0" * 64,
                frozen_enclosure_error_cube_sha256="0" * 64,
            ),
            "cube": cube,
            "point_cirs": np.ones((2, 3)),
            "execution_path": "scalar",
            "input_identity_sha256": "0" * 64,
            "tangent_polarization_frame": "not_applicable_scalar_m1",
            "frame": SimpleNamespace(iers_table_sha256="0" * 64),
        }

    monkeypatch.setattr(solver, "_mmode_pipeline", numpy_pipeline)
    mapping = _mapping(tmp_path)
    mapping["execution"]["backend"] = backend
    # A JAX document names its device; m-mode accepts only ``cpu``, since it
    # computes on NumPy on the host whatever backend is selected.
    jax_options = {"device": "cpu"} if backend == "jax" else {}
    if jax_options:
        mapping["execution"]["jax"] = jax_options
    mapping["execution"]["precision"] = {"preset": precision}
    simulator = Simulator.from_mapping(mapping, base_dir=tmp_path)
    result = simulator.run(progress=False)
    assert len(calls) == 1
    assert calls[0].backend.name == get_backend(backend, **jax_options).name
    assert result is simulator.result
    assert result.backend.requested_backend == backend
    assert result.backend.actual_backend == get_backend(backend, **jax_options).name
    assert result.backend.device_kind == "cpu"
    assert result.backend.compilation_used is False
    # The m-mode pipeline computes in float64 whatever was requested; only the
    # output cube is cast to the requested output dtype.
    assert result.backend.requested_precision["output"] == (
        "float32" if precision == "mixed" else "float64"
    )
    for role in ("default", "accumulation", "output"):
        assert result.backend.actual_precision[role] == "float64"
    assert result.backend.result_dtype == result.visibilities.dtype.name
    assert result.backend.result_dtype == (
        "complex64" if precision == "mixed" else "complex128"
    )
    assert result.solver.solver == "mmode"
    path = tmp_path / "result.h5"
    simulator.save(path, format=ResultFormat.HDF5)
    loaded = load_result_hdf5(path)
    assert loaded.backend_snapshot == result.backend.to_snapshot()


@pytest.mark.parametrize("backend", ["numpy", "jax"])
def test_public_rime_keeps_actual_backend_compilation_provenance(tmp_path, backend):
    mapping = valid_config_mapping(tmp_path, execution=backend_execution(backend))
    result = Simulator.from_mapping(mapping, base_dir=tmp_path).run(progress=False)
    options = {"device": "cpu"} if backend == "jax" else {}
    assert result.backend.requested_backend == backend
    assert result.backend.actual_backend == get_backend(backend, **options).name
    assert result.backend.device_kind == "cpu"
    assert result.backend.compilation_used is (backend == "jax")
