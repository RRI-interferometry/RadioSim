"""The Measurement Set stores the phased cube rounded to complex64 exactly once.

The MS ``DATA`` column is single-precision ``Complex``.  Every value it holds
must be the value of the solver's cube, mapped onto pyuvdata's unprojected
convention and phased to the first-time zenith, rounded to ``complex64`` once
(round to nearest, real and imaginary parts separately).  The reference here
is built independently of the export code: the test applies the convention
mapping and the w-phase itself in ``complex128`` from the result cube, the
ENU baseline vectors, the channel frequencies and the phased ``w`` the
exported data carry, and rounds once.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from radiosim.api.simulator import Simulator
from radiosim.core.result import SimulationResult
from radiosim.io.measurement_set import write_measurement_set
from radiosim.io.standard_visibility import project_simulation_result
from tests.fixtures.configs import with_receptor_frame

_SPEED_OF_LIGHT_M_PER_S = 299792458.0
_FREQUENCIES_HZ = (150e6, 160e6, 170e6)


def _mapping(work: Path, *, polarized: bool, preset: str) -> dict[str, object]:
    work.mkdir(parents=True, exist_ok=True)
    layout = work / "rounding-antennas.txt"
    # Nonzero, distinct up components give every cross baseline a nonzero w.
    _ = layout.write_text(
        "Name Number BeamID E N U Diameter\n"
        "A3 3 0 0 0 0 12\n"
        "A7 7 0 17 -4 2 15\n"
        "A12 12 0 -8 29 5 19\n"
        "A20 20 0 41 13 -3 14\n",
        encoding="utf-8",
    )
    source: dict[str, object] = {
        "kind": "test_sources",
        "num_sources": 5,
        "seed": 11,
    }
    if polarized:
        source.update(
            polarization_fraction=0.3,
            polarization_angle_deg=25.0,
            stokes_v_fraction=0.05,
        )
    return {
        "instrument": {
            "source": {
                "kind": "layout_file",
                "path": str(layout),
                "format": "radiosim",
                "telescope_name": "Rounding Array",
            },
            "location": {
                "longitude_deg": 21.4,
                "latitude_deg": -30.7,
                "height_m": 1000.0,
            },
        },
        "baseline_selection": {"correlations": "all"},
        "beams": {
            "mode": "analytic",
            "model": {
                "kind": "circular_aperture",
                "taper": {"kind": "gaussian", "edge_taper_db": 10.0},
            },
        },
        "obs_time": {
            "start_time": "2025-01-01T00:00:00",
            "duration_seconds": 900.0,
            "time_step_seconds": 300.0,
            "exposure_rule": "full_cadence",
        },
        "obs_frequency": {
            "mode": "explicit",
            "channel_frequencies_hz": list(_FREQUENCIES_HZ),
            "channel_widths_hz": [10e6] * len(_FREQUENCIES_HZ),
        },
        "sky_model": {"sources": [source]},
        "execution": {
            "backend": "numpy",
            "offline": True,
            "precision": {"preset": preset},
        },
    }


def _simulate(work: Path, *, polarized: bool, preset: str) -> SimulationResult:
    simulator = Simulator.from_mapping(
        with_receptor_frame(_mapping(work, polarized=polarized, preset=preset)),
        base_dir=work,
    )
    _ = simulator.setup()
    return simulator.run(progress=False)


def _reference_phased(
    result: SimulationResult,
    phased_w_m: np.ndarray,
) -> np.ndarray:
    """Return the complex128 phased cube in pyuvdata ``(blt, freq, pol)`` order.

    ``V_file = conj(V) * exp(+2 pi i b_up nu / c)`` maps the RadioSim cube onto
    pyuvdata's unprojected convention; pyuvdata then phases unprojected data
    (prior w projection 0) with ``exp(-2 pi i w_phased nu / c)``.
    """
    cube = np.asarray(result.visibilities, dtype=np.complex128)
    n_time, n_baseline, n_frequency, n_correlation = cube.shape
    up_m = np.array(
        [baseline.vector_enu_m[2] for baseline in result.selection.baselines],
        dtype=np.float64,
    )
    frequencies = np.asarray(result.frequencies_hz, dtype=np.float64)
    restore = np.exp(
        2j * np.pi * up_m[:, np.newaxis] * frequencies / _SPEED_OF_LIGHT_M_PER_S
    )
    unprojected = np.conj(cube) * restore[np.newaxis, :, :, np.newaxis]
    phase = np.exp(
        -2j
        * np.pi
        * phased_w_m[:, np.newaxis]
        * frequencies[np.newaxis, :]
        / _SPEED_OF_LIGHT_M_PER_S
    )
    flat = unprojected.reshape(n_time * n_baseline, n_frequency, n_correlation)
    return flat * phase[:, :, np.newaxis]


def _assert_rounded_once(stored: np.ndarray, reference: np.ndarray) -> None:
    """Assert ``stored`` is ``reference`` rounded once to complex64.

    A component whose float64 reference lies within 1e-6 complex64 spacings of
    a rounding midpoint is ambiguous (the reference's own float64 rounding can
    decide it either way) and is only held to the half-spacing bound.
    """
    assert stored.dtype == np.dtype(np.complex64)
    assert stored.shape == reference.shape
    once = reference.astype(np.complex64)
    for part in (np.real, np.imag):
        stored_part = np.asarray(part(stored), dtype=np.float32)
        once_part = np.asarray(part(once), dtype=np.float32)
        exact_part = np.asarray(part(reference), dtype=np.float64)
        spacing = np.spacing(np.abs(once_part)).astype(np.float64)
        error_ulp = np.abs(stored_part.astype(np.float64) - exact_part) / spacing
        assert float(np.max(error_ulp)) <= 0.5 + 1e-6
        ambiguous = np.abs(error_ulp - 0.5) < 1e-6
        assert int(np.count_nonzero(ambiguous)) <= 2
        mismatched = (stored_part != once_part) & ~ambiguous
        assert int(np.count_nonzero(mismatched)) == 0, (
            f"{int(np.count_nonzero(mismatched))} of {stored_part.size} stored "
            "components are not the once-rounded complex128 phased value"
        )


def _check_geometry(result: SimulationResult, phased_w_m: np.ndarray) -> None:
    n_time = len(result.time_grid)
    n_baseline = len(result.selection.baselines)
    assert n_time >= 3
    autos = np.array(
        [baseline.ant1 == baseline.ant2 for baseline in result.selection.baselines]
    )
    assert autos.any() and (~autos).any()
    w_by_time = phased_w_m.reshape(n_time, n_baseline)
    # Every cross baseline has a nonzero w, and the phasing term moves with
    # time; every auto has w exactly zero.
    assert np.all(np.abs(w_by_time[:, ~autos]) > 0.5)
    assert np.all(np.ptp(w_by_time[:, ~autos], axis=0) > 1e-3)
    assert np.all(w_by_time[:, autos] == 0.0)


@pytest.mark.parametrize("preset", ["double", "mixed"])
@pytest.mark.parametrize("polarized", [False, True], ids=["unpolarized", "polarized"])
def test_ms_projection_rounds_the_phased_cube_once(
    tmp_path: Path,
    polarized: bool,
    preset: str,
) -> None:
    result = _simulate(tmp_path / "work", polarized=polarized, preset=preset)
    expected_dtype = "complex128" if preset == "double" else "complex64"
    assert result.visibilities.dtype == np.dtype(expected_dtype)

    projected = project_simulation_result(
        result,
        format="ms",
        export_pol_convention="sum",
        export_feed_label_order="x_east",
    )
    uvdata = projected.uvdata
    stored = np.asarray(uvdata.data_array)
    phased_w_m = np.asarray(uvdata.uvw_array, dtype=np.float64)[:, 2]
    _check_geometry(result, phased_w_m)

    _assert_rounded_once(stored, _reference_phased(result, phased_w_m))
    np.testing.assert_array_equal(
        projected.data.visibilities,
        stored.reshape(projected.data.visibilities.shape),
    )
    history = "\n".join(projected.data.history)
    assert "stored_visibility_dtype=complex64" in history
    assert f"input_visibility_dtype={expected_dtype}" in history
    lossy = "true" if preset == "double" else "false"
    assert f"lossy_visibility_conversion={lossy}" in history


@pytest.mark.parametrize("preset", ["double", "mixed"])
@pytest.mark.parametrize("polarized", [False, True], ids=["unpolarized", "polarized"])
def test_measurement_set_data_column_is_the_once_rounded_phased_cube(
    tmp_path: Path,
    polarized: bool,
    preset: str,
) -> None:
    tables = pytest.importorskip("casacore.tables")
    result = _simulate(tmp_path / "work", polarized=polarized, preset=preset)
    target = tmp_path / "rounding.ms"
    _ = write_measurement_set(
        result, target, export_pol_convention="sum", export_feed_label_order="x_east"
    )

    main = tables.table(str(target), ack=False)
    try:
        stored = np.asarray(main.getcol("DATA"))
        uvw = np.asarray(main.getcol("UVW"), dtype=np.float64)
        flip_conj = bool(main.getkeyword("pyuvdata_flip_conj"))
        antenna1 = np.asarray(main.getcol("ANTENNA1"))
        antenna2 = np.asarray(main.getcol("ANTENNA2"))
    finally:
        main.close()
    antenna_table = tables.table(str(target / "ANTENNA"), ack=False)
    try:
        names = [str(name) for name in antenna_table.getcol("NAME")]
    finally:
        antenna_table.close()

    # pyuvdata's single-window writer keeps the blt order; check it is the
    # projection's (time-major) order before comparing row by row.
    expected_pairs = [
        (baseline.ant1.name, baseline.ant2.name)
        for baseline in result.selection.baselines
    ] * len(result.time_grid)
    assert [
        (names[int(first)], names[int(second)])
        for first, second in zip(antenna1, antenna2, strict=True)
    ] == expected_pairs

    # The writer stores conj(data) with -uvw when it flips the conjugation;
    # both are exact.
    sign = -1.0 if flip_conj else 1.0
    phased_w_m = sign * uvw[:, 2]
    _check_geometry(result, phased_w_m)
    reference = _reference_phased(result, phased_w_m)
    if flip_conj:
        reference = np.conj(reference)
    _assert_rounded_once(stored, reference)
