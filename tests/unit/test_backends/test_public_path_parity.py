"""JAX against NumPy on the public path for the terms added since the compiled kernel.

Each case is a whole ``Simulator.from_mapping(...).run()`` at ``double``
precision, once with ``backend: numpy`` and once with ``backend: jax``
(``execution.jax.device: cpu``), on a point sky and on a HEALPix sky.  The rule
is the backend parity rule of ``tests/unit/test_jones/test_backend_parity.py``:
``rtol = 1e-12``, ``atol = 0``, elementwise over the full cube; a product a
single feed cannot form is NaN on both backends and compared as such.

The cases are the stochastic and time-variable gains of queue row 19, the
ionosphere kinds of row 20, the receptor forms of row 26, and row 13's tracked
phase centre together with one term of each kind.  The solver-level parity of
the same blocks (``calculate_visibility`` called directly) is in
``test_stochastic_terms.py``, ``test_gain_table.py``, ``test_backend_parity.py``,
``test_ionosphere_ionex.py`` and the three receptor test modules; the tracked
phase centre alone has public-path parity in ``test_tracked_phase_center.py``.
This module adds the public path, which also carries the host-side resolution
of every block, the noise-free result assembly and the HEALPix path for the
gain draws, the gain table and IONEX.

Each case also checks that its blocks move the NumPy cube by more than 1e-3 of
its largest element, so a parity that held because nothing happened fails.
"""

from __future__ import annotations

import contextlib
import io
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from radiosim import Simulator
from tests.fixtures.configs import (
    backend_execution,
    frame_section,
    valid_config_mapping,
    visibility_section,
)

pytest.importorskip("jax")

#: The one tolerance, as for every JAX parity gate.
RTOL = 1e-12

#: How far the case's blocks must move the NumPy cube, as a fraction of its
#: largest element.
EFFECT_FLOOR = 1e-3


def _quiet(call: Callable[[], Any]) -> Any:
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
        return call()


def _sky(representation: str) -> list[dict[str, Any]]:
    source: dict[str, Any] = {
        "kind": "test_sources",
        "representation": representation,
        "num_sources": 12,
        "distribution": "uniform",
        "seed": 7,
        "polarization_fraction": 0.3,
        "stokes_v_fraction": 0.1,
    }
    if representation == "healpix_map":
        source["nside"] = 4
    return [source]


# --- the blocks ------------------------------------------------------------------


def _draws(_work: Path) -> dict[str, Any]:
    from tests.unit.test_jones.test_stochastic_terms import _PARITY_JONES

    return {"jones": _PARITY_JONES}


def _fluctuation(kind: str, sampling: str | None) -> Callable[[Path], dict[str, Any]]:
    def build(_work: Path) -> dict[str, Any]:
        process: dict[str, Any] = {
            "kind": kind,
            "seed": 41,
            "correlation_time_hours": 1.5 / 3600.0,
            "amplitude_sigma": 0.2,
            "phase_sigma_rad": 0.6,
        }
        if sampling is not None:
            process["sampling"] = sampling
        return {"jones": {"G": {"fluctuation": process}}}

    return build


def _gain_table(work: Path) -> dict[str, Any]:
    from tests.unit.test_jones.test_gain_table import _full_grid_csv, _table_block

    table_dir = work / "table"
    table_dir.mkdir()
    path, _values = _full_grid_csv(table_dir)
    return {
        "jones": _table_block(
            path,
            value_convention="casa_disk",
            time_interpolation="exact",
            frequency_interpolation="exact",
        )
    }


def _turbulent_static(_work: Path) -> dict[str, Any]:
    from tests.unit.test_jones.test_backend_parity import (
        _PARITY_IONOSPHERE_TURBULENT,
    )

    block = {**_PARITY_IONOSPHERE_TURBULENT["Z"]}
    block["tec"] = {key: value for key, value in block["tec"].items() if key != "drift"}
    return {"jones": {"Z": block}}


def _turbulent_drift(_work: Path) -> dict[str, Any]:
    from tests.unit.test_jones.test_backend_parity import (
        _PARITY_IONOSPHERE_TURBULENT,
    )

    return {"jones": _PARITY_IONOSPHERE_TURBULENT}


def _gradient_drift_derived_faraday(_work: Path) -> dict[str, Any]:
    from tests.unit.test_jones.test_backend_parity import (
        _PARITY_IONOSPHERE_DERIVED_FARADAY,
        _PARITY_IONOSPHERE_GRADIENT,
        _PARITY_IONOSPHERE_TURBULENT,
    )

    block = {**_PARITY_IONOSPHERE_GRADIENT["Z"]}
    block["tec"] = {
        **block["tec"],
        "drift": _PARITY_IONOSPHERE_TURBULENT["Z"]["tec"]["drift"],
    }
    block["faraday_from_tec"] = _PARITY_IONOSPHERE_DERIVED_FARADAY["Z"][
        "faraday_from_tec"
    ]
    # Near the horizon of the HEALPix sky the gradient's slant column differs
    # between the two antennas by more than the array-reference tolerance, so
    # each antenna takes its own pierce points.
    block["antenna_geometry"] = "per_antenna"
    del block["array_reference_tolerance"]
    return {"jones": {"Z": block}}


def _ionex(work: Path) -> dict[str, Any]:
    from tests.unit.test_jones.test_ionosphere_ionex import (
        _LATS,
        _LONS,
        _ionex_block,
        _linear_map,
        write_ionex,
    )

    rms = [np.full((_LATS.size, _LONS.size), 25 + k) for k in range(3)]
    path = write_ionex(work / "linear.25i", [_linear_map(k) for k in range(3)], rms=rms)
    return {"jones": _ionex_block(path, faraday={"rotation_measure_rad_m2": 1.5})}


def _receptors(document: Callable[[], dict[str, Any]], frame: str):
    def build(_work: Path) -> dict[str, Any]:
        return {"receptors": {**frame_section(frame), **document()}}

    return build


def _feed_pairs() -> dict[str, Any]:
    from tests.unit.test_core.test_receptor_feed_pairs import _two_pair_document

    return _two_pair_document()


def _single_feeds() -> dict[str, Any]:
    from tests.unit.test_core.test_receptor_single_feed import _SOLVER_CASES

    return _SOLVER_CASES["x and y, general optics"][0]


def _tabulated_feeds() -> dict[str, Any]:
    from tests.unit.test_core.test_receptor_frequency_table import _two_pairs

    return _two_pairs("linear_response")


def _tracked_with_new_terms(work: Path) -> dict[str, Any]:
    from tests.unit.test_core.test_tracked_phase_center import _tracked_block

    jones = {**_draws(work)["jones"], **_turbulent_drift(work)["jones"]}
    return {
        "jones": jones,
        "receptors": {**frame_section("az_za"), **_feed_pairs()},
        "phase_center": _tracked_block(),
    }


CASES: dict[str, Callable[[Path], dict[str, Any]]] = {
    "G-B-Kd-draws-and-slot-hold-OU": _draws,
    "G-OU-exact": _fluctuation("ornstein_uhlenbeck", "exact"),
    "G-squared-exponential": _fluctuation("squared_exponential", None),
    "G-table": _gain_table,
    "Z-turbulent": _turbulent_static,
    "Z-turbulent-drift": _turbulent_drift,
    "Z-gradient-drift-faraday-from-tec": _gradient_drift_derived_faraday,
    "Z-ionex": _ionex,
    "feed-pairs": _receptors(_feed_pairs, "celestial"),
    "single-feeds": _receptors(_single_feeds, "celestial"),
    "tabulated-feeds": _receptors(_tabulated_feeds, "celestial"),
    "tracked-with-new-terms": _tracked_with_new_terms,
}


# --- the runs --------------------------------------------------------------------


def _document(
    work: Path, representation: str, backend: str, case: dict[str, Any] | None
) -> dict[str, Any]:
    work.mkdir(parents=True, exist_ok=True)
    case = case or {}
    visibility = visibility_section(representation)
    if "phase_center" in case:
        visibility["phase_center"] = case["phase_center"]
    mapping = valid_config_mapping(
        work,
        sky_sources=_sky(representation),
        visibility=visibility,
        execution=backend_execution(backend),
    )
    if "jones" in case:
        mapping["jones"] = case["jones"]
    # A polarized sky needs a named receptor frame; the cases without receptors
    # of their own take the ideal linear pair in the celestial frame.
    mapping["receptors"] = case.get("receptors", frame_section("celestial"))
    return mapping


def _run(work: Path, representation: str, backend: str, case: dict[str, Any] | None):
    simulator = Simulator.from_mapping(
        _document(work, representation, backend, case), base_dir=work
    )
    _quiet(simulator.setup)
    return _quiet(lambda: simulator.run(progress=False))


@pytest.mark.parametrize("representation", ["point_sources", "healpix_map"])
@pytest.mark.parametrize("label", sorted(CASES))
def test_jax_matches_numpy_on_the_public_path(
    tmp_path: Path, label: str, representation: str
) -> None:
    case = CASES[label](tmp_path)
    reference = _run(tmp_path / "numpy", representation, "numpy", case)
    candidate = _run(tmp_path / "jax", representation, "jax", case)

    assert candidate.backend.actual_backend.startswith("jax-cpu")
    assert reference.backend.actual_backend == "numpy-cpu"
    expected = np.asarray(reference.visibilities)
    actual = np.asarray(candidate.visibilities)
    assert actual.dtype == expected.dtype == np.complex128
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, rtol=RTOL, atol=0.0)

    # The case's blocks are not a no-op: without them the cube moves.  A case
    # with Jones terms keeps its receptors in the plain run, so the terms are
    # what is measured; a receptor case is measured against the ideal pair.
    plain_case = (
        {"receptors": case["receptors"]}
        if "receptors" in case and "jones" in case
        else None
    )
    plain = _run(tmp_path / "plain", representation, "numpy", plain_case)
    baseline = np.asarray(plain.visibilities)
    present = np.isfinite(expected)
    scale = float(np.max(np.abs(expected[present])))
    assert scale > 0.0
    moved = float(np.max(np.abs(expected[present] - baseline[present])))
    assert moved / scale > EFFECT_FLOOR
