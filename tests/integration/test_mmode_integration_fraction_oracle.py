"""m-mode ``integration_fraction`` 0.25 and 0.5 against independent oracles (w3-weak-4).

Geometry: the qualified compact m-mode fixture (two 2.5 m dishes 4 m apart,
50-52 MHz, ``lmax = mmax = 16``, ``quadrature_nside = 8``) with one circumpolar
point source, ``sidereal_samples = 49`` (the smallest the m-tail diagnostic
accepts at ``mmax = 16``: ``2 * mcheck + 1``).  Every m-mode run here returns a
result, so its truncation gate passed (it raises ``MModeTruncationGateFailed``
otherwise).  Each solve takes about five minutes on one core.

Two oracles:

1. **The top-hat average, from the solver's own band-limited series.**  An
   m-mode cube is a trigonometric polynomial in the turn coordinate ``u`` with
   ``|m| <= mmax < N / 2`` (measured: coefficients beyond ``|m| = 16`` are
   7e-12 of the largest), so ``N`` samples determine it.  A run at
   ``integration_fraction = 1e-4`` gives the near-instantaneous series; this
   test interpolates it with its own DFT and averages it over each exposure
   ``[(k - f/2)/N, (k + f/2)/N]`` with 12-node Gauss-Legendre.  The averaging
   code shares nothing with the solver's ``sinc`` window.  Floor: the ``1e-4``
   exposure itself, ``(pi * 16 * 1e-4 / 49)**2 / 6 = 1.8e-9`` relative at most;
   measured agreement 1.03e-11 of the largest visibility.  The exposure
   effect being checked is 6.4e-5 (``f = 0.25``) and 2.6e-4 (``f = 0.5``).

2. **rime averaged by this test.**  ``rime`` samples instants; this test runs it
   at the eight Gauss-Legendre nodes of every exposure and averages.  At these
   dimensions the m-mode cube differs from ``rime`` by the gate's tier-2
   deficit, the unresolved horizon cut at ``lmax = 16`` (measured 5.4e-2 of the
   largest rime visibility at ``f = 0.25`` on the cross baseline and 5.0e-2 on
   the autocorrelations; triage item medium 6, queue rows 65 and 87).  That error has
   high-``m`` content, so it does not cancel in the difference between two
   fractions either (54 per cent of the difference).  The comparison is kept at
   the frozen-frame floor (2e-5 to 6e-5 relative, triage low 1), as a strict
   xfail that accepts only that deficit: the test raises ``HorizonDeficit``
   when the residual lies in the measured band, passes when it is inside the
   floor, and fails outright (``AssertionError``) on anything else, including
   its own timing checks.

   Timing: both grids are uniform in UTC (deviation from a straight line
   1.5e-11 s for m-mode and rime, measured), so the only misalignment is
   rime's start, which the config resolver rounds to the millisecond
   (``_normalize_start_time``, ``io/config_resolution.py:1607``).  This test
   rounds the start itself, so every sample is at most 0.5 ms from its node,
   and it measures what that does to the visibilities with one extra rime run
   shifted by exactly 1 s: at most 1.0e-7 Jy (measured), against a comparison
   tolerance of 3.4e-4 Jy.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from astropy import units as u
from astropy.time import Time, TimeDelta

from radiosim import Simulator
from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky import create_from_arrays
from radiosim.core.sky.operations import parallel
from tests.fixtures.configs import valid_config_mapping

pytestmark = [pytest.mark.slow, pytest.mark.integration]

SAMPLES = 49
START = "2025-01-01T00:00:00"
#: See the module docstring for the floors these come from.
INTERPOLATION_RTOL = 5e-9
FRAME_FLOOR_RTOL = 1e-4
#: rime's start is rounded to the millisecond, half a millisecond at most;
#: 1 ns covers the two-part Julian-date arithmetic.
START_ROUNDING_S = 0.5e-3 + 1e-9
#: Residual of the rime comparison at f = 0.25, as a fraction of the largest
#: averaged rime visibility: 5.384e-2 (measured).  The band is +-5 per cent.
DEFICIT_BAND = (0.95 * 5.384e-2, 1.05 * 5.384e-2)


class HorizonDeficit(Exception):
    """The m-mode residual against rime is the known tier-2 horizon deficit."""


def _sky():
    return create_from_arrays(
        np.deg2rad([40.0]),
        np.deg2rad([-75.0]),
        np.array([5.0]),
        spectral_index=np.array([-0.7]),
        reference_frequency=100e6,
        precision=PrecisionConfig.double(),
    )


def _base(root: Path) -> dict[str, Any]:
    root.mkdir()
    mapping = valid_config_mapping(root)
    Path(mapping["instrument"]["source"]["path"]).write_text(
        "Name Number BeamID E N U Diameter\n"
        "ANT0 0 0 0.0 0.0 0.0 2.5\n"
        "ANT1 1 0 4.0 0.0 0.0 2.5\n"
    )
    mapping["instrument"]["default_diameter_m"] = 2.5
    mapping["obs_frequency"] = {
        "mode": "grid",
        "starting_frequency": 50.0,
        "frequency_interval": 1.0,
        "frequency_bandwidth": 2.0,
        "channel_width": 1.0,
        "frequency_unit": "MHz",
    }
    mapping["receptors"] = {"frame": "celestial"}
    mapping["execution"] = {
        **mapping["execution"],
        "sky_loading": {"executor": "thread", "max_workers": 1},
    }
    return mapping


def _mmode(root: Path, fraction: float, monkeypatch: pytest.MonkeyPatch):
    mapping = _base(root)
    mapping["obs_time"] = {
        "mode": "full_sidereal",
        "start_time": START,
        "sidereal_samples": SAMPLES,
        "integration_fraction": fraction,
    }
    mapping["execution"] = {
        **mapping["execution"],
        "simulator": "mmode",
        "mmode": {
            "convention": "radiosim.mmode-forward.v1",
            "frame_model": "radiosim.frozen-cirs-rigid-era.v2",
            "harmonic_convention": "radiosim.shaw-polarized-harmonics.v2",
            "lmax": 16,
            "mmax": 16,
            "quadrature_nside": 8,
            "working_memory_bytes": 1073741824,
            "deficit_tolerance": "recorded_only",
        },
    }
    monkeypatch.setattr(parallel, "_run_one_loader", lambda *args: _sky())
    return Simulator.from_mapping(mapping, base_dir=root).run(progress=False)


def _top_hat_average(instant: np.ndarray, fraction: float) -> np.ndarray:
    """Average the band-limited series through ``instant`` over each exposure."""
    count = instant.shape[0]
    coefficients = np.fft.fft(instant, axis=0) / count
    modes = np.fft.fftfreq(count, 1.0 / count)
    nodes, weights = np.polynomial.legendre.leggauss(12)
    total = np.zeros_like(instant)
    for node, weight in zip(nodes, weights, strict=True):
        turns = (np.arange(count) + node * fraction / 2.0) / count
        phasors = np.exp(2j * np.pi * np.outer(turns, modes))
        total = total + weight / 2.0 * np.einsum("km,m...->k...", phasors, coefficients)
    return total


def test_mmode_exposure_average_matches_an_independent_top_hat(tmp_path, monkeypatch):
    instant = np.asarray(_mmode(tmp_path / "instant", 1e-4, monkeypatch).visibilities)
    coefficients = np.fft.fft(instant, axis=0) / SAMPLES
    modes = np.fft.fftfreq(SAMPLES, 1.0 / SAMPLES)
    scale = np.max(np.abs(instant))
    # The series is band-limited to mmax = 16, so N = 49 samples determine it.
    assert np.max(np.abs(coefficients[np.abs(modes) > 16])) < 1e-10 * scale
    for fraction in (0.25, 0.5):
        solved = np.asarray(
            _mmode(tmp_path / f"f{fraction}", fraction, monkeypatch).visibilities
        )
        np.testing.assert_allclose(
            solved,
            _top_hat_average(instant, fraction),
            rtol=0,
            atol=INTERPOLATION_RTOL * scale,
        )
        # Sensitivity: the exposure moves the cube far more than the tolerance.
        assert np.max(np.abs(solved - instant)) > 1e3 * INTERPOLATION_RTOL * scale


def _rime(root: Path, start: Time, step_s: float, monkeypatch) -> Any:
    """Run rime at ``SAMPLES`` instants from ``start`` (a whole millisecond)."""
    mapping = _base(root)
    mapping["obs_time"] = {
        "start_time": start.isot,
        "duration_seconds": (SAMPLES - 0.5) * step_s,
        "time_step_seconds": step_s,
        "exposure_rule": "full_cadence",
    }
    monkeypatch.setattr(parallel, "_run_one_loader", lambda *args: _sky())
    return Simulator.from_mapping(mapping, base_dir=root).run(progress=False)


def _rime_exposure_average(root: Path, result, monkeypatch) -> tuple[np.ndarray, float]:
    """Average instantaneous rime runs over each m-mode exposure (8-node GL).

    Returns the average and a bound on the error the millisecond start
    rounding puts into it: the largest misalignment times the largest rate of
    change of any visibility.
    """
    times = result.time_grid.as_astropy()
    width_s = float(np.asarray(result.time_grid.integration_time_seconds)[0])
    step_s = float((times[-1] - times[0]).to_value(u.s)) / (SAMPLES - 1)
    nodes, weights = np.polynomial.legendre.leggauss(8)
    total: Any = 0.0
    worst_offset = worst_rate = 0.0
    for index, (node, weight) in enumerate(zip(nodes, weights, strict=True)):
        start = times[0] + TimeDelta(node * width_s / 2.0 * u.s)
        start = Time(Time(start, format="isot", precision=3).value, scale="utc")
        run = _rime(root / f"node{index}", start, step_s, monkeypatch)
        offsets = (run.time_grid.as_astropy() - times).to_value(u.s)
        offset = float(np.max(np.abs(offsets - node * width_s / 2.0)))
        assert offset <= START_ROUNDING_S
        worst_offset = max(worst_offset, offset)
        sampled = np.asarray(run.visibilities)
        if index == 0:
            later = _rime(
                root / "shifted", start + TimeDelta(1.0 * u.s), step_s, monkeypatch
            )
            worst_rate = float(np.max(np.abs(np.asarray(later.visibilities) - sampled)))
        total = total + weight / 2.0 * sampled
    return total, worst_offset * worst_rate


@pytest.mark.xfail(
    strict=True,
    raises=HorizonDeficit,
    reason=(
        "medium 6 / queue rows 65 and 87: at lmax = 16 the m-mode cube differs "
        "from rime by the gate's tier-2 horizon deficit; measured max "
        "|mmode - rime averaged by GL8| = 5.384e-2 of the largest "
        "visibility at integration_fraction 0.25, against a frame-floor "
        "tolerance of 1e-4"
    ),
)
def test_mmode_quarter_exposure_matches_rime_averaged_here(tmp_path, monkeypatch):
    result = _mmode(tmp_path / "mmode", 0.25, monkeypatch)
    solved = np.asarray(result.visibilities)
    reference, timing_error = _rime_exposure_average(tmp_path, result, monkeypatch)
    scale = float(np.max(np.abs(reference)))
    # The start rounding is invisible at the comparison's tolerance.
    assert timing_error < 0.01 * FRAME_FLOOR_RTOL * scale
    residual = float(np.max(np.abs(solved - reference))) / scale
    if residual <= FRAME_FLOOR_RTOL:
        return
    assert DEFICIT_BAND[0] <= residual <= DEFICIT_BAND[1], residual
    raise HorizonDeficit(f"max |mmode - rime| = {residual:.4e} of the largest |V|")
