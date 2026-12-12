"""complex64 exports hold the phased cube rounded to complex64 once.

The reference does its arithmetic and its rounding with 200-bit ``mpmath``
and its own binary32 rounder, not the exporter's.  It takes one input from the
code under test: the phased ``w`` of each baseline and time, read from
``project_simulation_result(...).uvdata`` (pyuvdata and Astropy compute it;
both formats use the same ``w``).  For every stored value it computes
``conj(V) * exp(2 pi i (b_up - w) nu / c)`` from the solver's cube, the ENU
baseline vectors, the channel frequencies and that ``w``, and rounds each
component to IEEE binary32 (nearest, ties to even, with gradual underflow) from
that value.  ``numpy.longdouble`` is not used: it is plain ``float64`` on some
supported platforms.  Every case is a ``fast`` (``complex64``) result.

The exporter evaluates the two phase factors in ``float64``, so its value
before rounding is not exact.  ``_arithmetic_bound`` bounds that error; a
component closer to a rounding midpoint than the bound may round either way
and is held to half a spacing plus the bound instead.

Each case checks the UVFITS bytes and the Measurement Set projection of the
same ``complex64`` result.
"""

from __future__ import annotations

from importlib.util import find_spec
from pathlib import Path
from typing import Any, Literal

import mpmath as mp
import numpy as np
import pytest
from astropy.io import fits
from pyuvdata import UVData

from radiosim.api.simulator import Simulator
from radiosim.core.result import SimulationResult
from radiosim.io.measurement_set import write_measurement_set
from radiosim.io.result_errors import FormatRepresentationError
from radiosim.io.standard_visibility import project_simulation_result
from radiosim.io.uvfits import write_uvfits
from tests.fixtures.configs import with_receptor_frame
from tests.support.uvfits_choices import label_order_for, uvfits_choices_for

_SPEED_OF_LIGHT_M_PER_S = 299792458
_REFERENCE_BITS = 200
#: UVFITS stores polarizations in descending AIPS code order:
#: XX, YY, XY, YX (RR, LL, RL, LR) against the canonical XX, XY, YX, YY.
_UVFITS_POLARIZATION_ORDER = [0, 3, 1, 2]

_COMPACT_LAYOUT = (
    "A3 3 0 0 0 0 12\nA7 7 0 17 -4 2 15\nA12 12 0 -8 29 5 19\nA20 20 0 41 13 -3 14\n"
)
#: Baselines up to 35 km; 1.1 to 3.1 GHz gives up to about 1.9e5 turns of w.
_LONG_LAYOUT = (
    "A3 3 0 0 0 0 12\n"
    "A7 7 0 17320 -4111 210 15\n"
    "A12 12 0 -8230 12900 -540 19\n"
    "A20 20 0 -14100 -14800 330 14\n"
)
_COMPACT_FREQUENCIES_HZ = (150e6, 160e6, 170e6)
_LONG_FREQUENCIES_HZ = (1.1e9, 2.1e9, 3.1e9)


def _simulate(
    work: Path,
    *,
    layout: str = _COMPACT_LAYOUT,
    frequencies_hz: tuple[float, ...] = _COMPACT_FREQUENCIES_HZ,
    channel_width_hz: float = 10e6,
    basis: str = "linear",
    num_sources: int = 5,
) -> SimulationResult:
    """Run a polarized ``fast`` (complex64) simulation with autos and crosses."""
    work.mkdir(parents=True, exist_ok=True)
    layout_path = work / "single-rounding-antennas.txt"
    _ = layout_path.write_text(
        "Name Number BeamID E N U Diameter\n" + layout,
        encoding="utf-8",
    )
    simulator = Simulator.from_mapping(
        with_receptor_frame(
            {
                "instrument": {
                    "source": {
                        "kind": "layout_file",
                        "path": str(layout_path),
                        "format": "radiosim",
                        "telescope_name": "Single Rounding Array",
                    },
                    "location": {
                        "longitude_deg": 21.4,
                        "latitude_deg": -30.7,
                        "height_m": 1000.0,
                    },
                },
                "receptors": {"default": {"basis": basis}},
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
                    "channel_frequencies_hz": list(frequencies_hz),
                    "channel_widths_hz": [channel_width_hz] * len(frequencies_hz),
                },
                "sky_model": {
                    "sources": [
                        {
                            "kind": "test_sources",
                            "num_sources": num_sources,
                            "seed": 11,
                            "polarization_fraction": 0.3,
                            "polarization_angle_deg": 25.0,
                            "stokes_v_fraction": 0.05,
                        }
                    ]
                },
                "execution": {
                    "backend": "numpy",
                    "offline": True,
                    "precision": {"preset": "mixed"},
                },
            }
        ),
        base_dir=work,
    )
    _ = simulator.setup()
    result = simulator.run(progress=False)
    assert result.visibilities.dtype == np.dtype(np.complex64)
    return result


def _forge(result: SimulationResult, field: str, values: np.ndarray) -> None:
    """Replace one array of a frozen result with an immutable copy of ``values``."""
    object.__setattr__(
        result,
        field,
        np.ndarray(values.shape, dtype=values.dtype, buffer=values.tobytes()),
    )


def _round_to_binary32(value: Any) -> float:
    """Round an ``mpf`` to IEEE binary32, nearest with ties to even."""
    if value == 0:
        return 0.0
    magnitude = abs(value)
    _, exponent = mp.frexp(magnitude)
    # 24 significant bits, and never finer than the smallest subnormal 2**-149.
    quantum_exponent = max(int(exponent) - 24, -149)
    count = mp.nint(mp.ldexp(magnitude, -quantum_exponent))
    return float(mp.sign(value) * mp.ldexp(count, quantum_exponent))


def _reference(
    result: SimulationResult,
    phased_w_m: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the exact phased components and an arithmetic error bound.

    Both have shape ``(blt, freq, pol, 2)``; the first holds ``mpf`` values in
    canonical polarization order, the second float64.
    """
    cube = np.asarray(result.visibilities)
    n_time, n_baseline, n_frequency, n_correlation = cube.shape
    parallel = {0, 3}
    exact = np.empty((n_time * n_baseline, n_frequency, n_correlation, 2), dtype=object)
    bound = np.empty(exact.shape, dtype=np.float64)
    with mp.workprec(_REFERENCE_BITS):
        for row in range(n_time * n_baseline):
            time_index, baseline_index = divmod(row, n_baseline)
            baseline = result.selection.baselines[baseline_index]
            is_auto = baseline.ant1 == baseline.ant2
            up = float(baseline.vector_enu_m[2])
            w = float(phased_w_m[row])
            for channel in range(n_frequency):
                frequency = float(result.frequencies_hz[channel])
                theta = (
                    2
                    * mp.pi
                    * (mp.mpf(up) - mp.mpf(w))
                    * mp.mpf(frequency)
                    / _SPEED_OF_LIGHT_M_PER_S
                )
                cosine, sine = mp.cos(theta), mp.sin(theta)
                phase_size = (
                    2.0
                    * np.pi
                    * (abs(up) + abs(w))
                    * frequency
                    / _SPEED_OF_LIGHT_M_PER_S
                )
                for correlation in range(n_correlation):
                    value = cube[time_index, baseline_index, channel, correlation]
                    real = mp.mpf(float(value.real))
                    imaginary = -mp.mpf(float(value.imag))
                    if is_auto and correlation in parallel:
                        # The export forces these onto the reals.
                        imaginary = mp.mpf(0)
                    exact[row, channel, correlation, 0] = (
                        real * cosine - imaginary * sine
                    )
                    exact[row, channel, correlation, 1] = (
                        real * sine + imaginary * cosine
                    )
                    # Each phase is a product of at most five rounded float64
                    # factors (at most 2.5 eps relative); each exp and complex
                    # product adds about 2 eps of |V|.  An auto has up = w = 0,
                    # so both its factors are exactly 1.
                    bound[row, channel, correlation, :] = (
                        0.0
                        if is_auto
                        else 4.0
                        * np.finfo(np.float64).eps
                        * abs(complex(value))
                        * (2.0 + phase_size)
                    )
    return exact, bound


def _assert_rounded_once(
    stored: np.ndarray,
    exact: np.ndarray,
    bound: np.ndarray,
    *,
    max_undecided_fraction: float,
) -> None:
    """Assert real float32 ``stored`` components are ``exact`` rounded once."""
    assert stored.dtype.kind == "f" and stored.dtype.itemsize == 4
    assert stored.shape == exact.shape
    flat_stored = stored.reshape(-1).astype(np.float64)
    flat_bound = bound.reshape(-1)
    mismatched = 0
    undecided = 0
    worst_excess = 0.0
    with mp.workprec(_REFERENCE_BITS):
        for value, reference, error_bound in zip(
            flat_stored, exact.reshape(-1), flat_bound, strict=True
        ):
            allowance = mp.mpf(float(error_bound))
            low = _round_to_binary32(reference - allowance)
            high = _round_to_binary32(reference + allowance)
            if low != high:
                undecided += 1
            # ``low`` equals ``high`` unless a midpoint lies within the bound,
            # and while they are equal this is equality with the once-rounded value.
            if not low <= float(value) <= high:
                mismatched += 1
            error = abs(mp.mpf(float(value)) - reference)
            spacing = np.spacing(np.float32(abs(_round_to_binary32(reference))))
            excess = error - mp.mpf(float(spacing)) / 2 - allowance
            worst_excess = max(worst_excess, float(excess))
    assert mismatched == 0, (
        f"{mismatched} of {flat_stored.size} stored components are not the "
        "exact phased value rounded to binary32 once"
    )
    assert worst_excess <= 0.0
    assert undecided <= max_undecided_fraction * flat_stored.size


def _components(values: np.ndarray) -> np.ndarray:
    return np.stack([values.real, values.imag], axis=-1)


def _uvfits_components(path: Path, shape: tuple[int, ...]) -> np.ndarray:
    """Return the stored float32 components with the file's conjugation undone."""
    with fits.open(path, mode="readonly", memmap=False) as handle:
        assert handle[0].header["BITPIX"] == -32
        raw = np.array(handle[0].data.data)
    raw = raw.reshape(shape[0], shape[1], shape[2], 3)
    # pyuvdata stores conj(data); negation is exact.
    return np.stack([raw[..., 0], -raw[..., 1]], axis=-1)


def _uvfits_weights(path: Path, shape: tuple[int, ...]) -> np.ndarray:
    with fits.open(path, mode="readonly", memmap=False) as handle:
        return np.array(handle[0].data.data).reshape(*shape[:3], 3)[..., 2]


def _measurement_set_components(
    path: Path,
) -> tuple[np.ndarray, np.ndarray]:
    """Return DATA components (conjugation undone) and FLAG of a written MS."""
    tables = pytest.importorskip("casacore.tables")
    main = tables.table(str(path), ack=False)
    try:
        data = np.asarray(main.getcol("DATA"))
        flags = np.asarray(main.getcol("FLAG"))
        flip = bool(main.getkeyword("pyuvdata_flip_conj"))
    finally:
        main.close()
    components = _components(data)
    if flip:
        components[..., 1] *= -1.0
    return components, flags


def _check_both_exports(
    result: SimulationResult,
    target: Path,
    *,
    max_undecided_fraction: float,
) -> None:
    n_time, n_baseline, n_frequency, n_correlation = result.visibilities.shape
    shape = (n_time * n_baseline, n_frequency, n_correlation)
    projected = project_simulation_result(
        result, format="uvfits", **uvfits_choices_for(result)
    )
    phased_w_m = np.asarray(projected.uvdata.uvw_array, dtype=np.float64)[:, 2]
    crosses = np.array(
        [baseline.ant1 != baseline.ant2 for baseline in result.selection.baselines]
    )
    w_by_time = phased_w_m.reshape(n_time, n_baseline)
    assert crosses.any() and not crosses.all()
    assert np.all(np.abs(w_by_time[:, crosses]) > 0.5)
    assert np.all(w_by_time[:, ~crosses] == 0.0)
    exact, bound = _reference(result, phased_w_m)

    # The Measurement Set projection of the same result.
    measurement_set = project_simulation_result(
        result,
        format="ms",
        export_pol_convention="sum",
        **label_order_for(result),
    )
    assert np.array_equal(
        np.asarray(measurement_set.uvdata.uvw_array)[:, 2], phased_w_m
    )
    _assert_rounded_once(
        _components(np.asarray(measurement_set.uvdata.data_array)),
        exact,
        bound,
        max_undecided_fraction=max_undecided_fraction,
    )
    flags = np.asarray(result.flags).reshape(shape)
    if find_spec("casacore") is not None:
        ms_path = target.with_suffix(".ms")
        _ = write_measurement_set(
            result,
            ms_path,
            export_pol_convention="sum",
            **label_order_for(result),
        )
        stored, stored_flags = _measurement_set_components(ms_path)
        _assert_rounded_once(
            stored,
            exact,
            bound,
            max_undecided_fraction=max_undecided_fraction,
        )
        np.testing.assert_array_equal(stored_flags, flags)

    # The UVFITS bytes.
    uvfits_path = target.with_suffix(".uvfits")
    _ = write_uvfits(result, uvfits_path, **uvfits_choices_for(result))
    order = _UVFITS_POLARIZATION_ORDER
    np.testing.assert_array_equal(
        _uvfits_weights(uvfits_path, shape) < 0.0, flags[:, :, order]
    )
    _assert_rounded_once(
        _uvfits_components(uvfits_path, shape),
        exact[:, :, order],
        bound[:, :, order],
        max_undecided_fraction=max_undecided_fraction,
    )


@pytest.mark.parametrize("basis", ["linear", "circular"])
def test_complex64_exports_hold_the_once_rounded_phased_cube(
    tmp_path: Path,
    basis: Literal["linear", "circular"],
) -> None:
    result = _simulate(tmp_path / "work", basis=basis)
    expected = ("XX", "XY", "YX", "YY") if basis == "linear" else ("RR", "RL", "LR")
    assert result.correlations[: len(expected)] == expected
    _check_both_exports(result, tmp_path / basis, max_undecided_fraction=1e-3)


def test_complex64_exports_round_flagged_samples_once(tmp_path: Path) -> None:
    result = _simulate(tmp_path / "work")
    flags = np.random.default_rng(66).random(result.flags.shape) < 0.3
    assert 0 < np.count_nonzero(flags) < flags.size
    _forge(result, "flags", flags)
    _check_both_exports(result, tmp_path / "flagged", max_undecided_fraction=1e-3)


def test_complex64_exports_round_long_baselines_once(tmp_path: Path) -> None:
    result = _simulate(
        tmp_path / "work",
        layout=_LONG_LAYOUT,
        frequencies_hz=_LONG_FREQUENCIES_HZ,
        channel_width_hz=1e9,
    )
    longest = max(
        float(np.linalg.norm(baseline.vector_enu_m))
        for baseline in result.selection.baselines
    )
    assert longest > 30e3
    _check_both_exports(result, tmp_path / "long", max_undecided_fraction=2e-2)


def test_complex64_exports_round_subnormal_components_once(tmp_path: Path) -> None:
    """Below 2**-126 the spacing is fixed at 2**-149 and rounding still runs once."""
    result = _simulate(tmp_path / "work")
    largest = float(np.max(np.abs(result.visibilities)))
    scaled = np.asarray(result.visibilities, dtype=np.complex128) * (2e-39 / largest)
    cube = scaled.astype(np.complex64)
    parts = np.abs(_components(cube))
    tiny = float(np.finfo(np.float32).tiny)
    assert np.count_nonzero((parts > 0.0) & (parts < tiny)) > parts.size // 2
    _forge(result, "visibilities", cube)
    _check_both_exports(result, tmp_path / "subnormal", max_undecided_fraction=1e-3)


def test_projection_refuses_a_phasing_that_rounds_inside_pyuvdata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A demoted cube would hide a second rounding, so neither format accepts it."""
    result = _simulate(tmp_path / "work")
    original = UVData.phase_to_time

    def demoting_phase_to_time(self: Any, *args: Any, **kwargs: Any) -> None:
        original(self, *args, **kwargs)
        self.data_array = self.data_array.astype(np.complex64)

    monkeypatch.setattr(UVData, "phase_to_time", demoting_phase_to_time)
    for export_format in ("ms", "uvfits"):
        with pytest.raises(
            FormatRepresentationError,
            match="phasing changed the visibility dtype",
        ):
            _ = project_simulation_result(
                result,
                format=export_format,
                export_pol_convention="sum",
                **label_order_for(result),
            )
