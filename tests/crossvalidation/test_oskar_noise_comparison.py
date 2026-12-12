"""Sample-by-sample comparison of the OSKAR noise generator with OSKAR itself.

``noise.generator: oskar.philox4x32-10.box-muller.v1`` claims to draw the noise
of an OSKAR run with the same seed.  Here OSKAR makes that run, in a separate
process, and every real and imaginary part of every correlation is compared.

Marked ``crossval`` and ``slow``: it never gates.  The gate has its own copy of
a few of these values in ``tests/unit/test_core/test_noise_oskar.py``.  The
module skips when OSKAR is not built.  It looks for the build under
``$OSKAR_ROOT`` (default ``<repo>/.pixi/crossval-build/oskar``) and runs it with
``$OSKAR_PYTHON`` (default this interpreter), the Python that has OSKAR's
bindings::

    OSKAR_ROOT=... OSKAR_PYTHON=... python -m pytest -m crossval \\
        tests/crossvalidation/test_oskar_noise_comparison.py

OSKAR's input is the rms of one real part in the ``avg`` convention; RadioSim
gets ``SEFD = rms * sqrt(2 dnu tau)`` and works in the ``sum`` convention, so
``noise_OSKAR = 2 noise_RadioSim``.

Tolerance: the double-precision run agreed to 2 units in the last place on macOS
arm64, and the limit is 8.  A single-precision run draws the same float64
normals and rounds the rms and the result to float32, so its limit is
``4 * eps32`` of each value (1.2e-7 ``eps32``).
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from radiosim.core.noise import (
    OSKAR_NOISE_GENERATOR,
    build_noise_plan,
    resolve_receiver,
)
from radiosim.io.noise_config import NoiseConfig

pytestmark = [pytest.mark.crossval, pytest.mark.slow]

_REPO = Path(__file__).resolve().parents[2]
OSKAR_ROOT = Path(
    os.environ.get("OSKAR_ROOT", _REPO / ".pixi" / "crossval-build" / "oskar")
)
if not (OSKAR_ROOT / "prefix" / "bin" / "oskar_sim_interferometer").exists():
    pytest.skip(f"OSKAR is not built under {OSKAR_ROOT}", allow_module_level=True)

BANDWIDTH_HZ = 9.7e4
TIME_AVERAGE_S = 8.0
TIMES = 5
FREQUENCIES_HZ = [1.00e8, 1.01e8, 1.02e8]
RMS_JY = [[0.31 + 0.07 * s + 0.013 * c for c in range(3)] for s in range(4)]


def _oskar(tmp_path: Path, *, seed: int, mode: str, double: bool):
    case = tmp_path / "case.json"
    case.write_text(
        json.dumps(
            {
                "seed": seed,
                "mode": mode,
                "double_precision": double,
                "rms_jy": RMS_JY,
                "frequencies_hz": FREQUENCIES_HZ,
                "times": TIMES,
                "bandwidth_hz": BANDWIDTH_HZ,
                "time_average_s": TIME_AVERAGE_S,
            }
        )
    )
    output = tmp_path / "oskar.npz"
    process = subprocess.run(
        [
            os.environ.get("OSKAR_PYTHON", sys.executable),
            "-I",
            str(Path(__file__).with_name("oskar_noise_worker.py")),
            str(OSKAR_ROOT),
            str(case),
            str(output),
        ],
        capture_output=True,
        text=True,
    )
    assert process.returncode == 0, process.stdout + process.stderr
    with np.load(output) as saved:
        return saved["cross"], saved["auto"], float(saved["time_average_s"])


def _radiosim(*, seed: int, autocorrelations: str) -> tuple[np.ndarray, np.ndarray]:
    stations = range(len(RMS_JY))
    scale = math.sqrt(2.0 * BANDWIDTH_HZ * TIME_AVERAGE_S)
    config = NoiseConfig.model_validate(
        {
            "seed": seed,
            "generator": OSKAR_NOISE_GENERATOR,
            "model": "independent",
            "receiver": {
                "sefd_per_receptor_jy": {
                    "interpolation": "exact",
                    "antennas": {
                        s: {
                            "frequencies_hz": FREQUENCIES_HZ,
                            "values": [value * scale for value in RMS_JY[s]],
                        }
                        for s in stations
                    },
                }
            },
            "sky_temperature": "excluded",
            "autocorrelations": autocorrelations,
            "store_noiseless": False,
            "weights_export": "sample_count",
        }
    )
    pairs = [(p, q) for p in stations for q in stations if p <= q]
    plan = build_noise_plan(
        config,
        receiver=resolve_receiver(
            config.receiver,
            antenna_numbers=list(stations),
            receptor_feeds=[("x", "y")] * len(stations),
            native_is_output_basis=[True] * len(stations),
            frequencies_hz=np.array(FREQUENCIES_HZ),
        ),
        pairs=pairs,
        channel_widths_hz=np.full(len(FREQUENCIES_HZ), BANDWIDTH_HZ),
        integration_time_seconds=np.full(TIMES, TIME_AVERAGE_S),
        frequencies_hz=np.array(FREQUENCIES_HZ),
    )
    zeros = np.zeros((TIMES, len(pairs), len(FREQUENCIES_HZ), 2, 2), dtype=complex)
    # (time, baseline, channel, product) -> OSKAR's (time, channel, baseline, ...)
    noise = np.transpose(plan.realise(zeros).noise, (0, 2, 1, 3))
    is_auto = np.array([p == q for p, q in pairs])
    return noise[:, :, ~is_auto], noise[:, :, is_auto]


def _parts(values: np.ndarray) -> np.ndarray:
    return np.stack([values.real, values.imag], axis=-1)


@pytest.mark.parametrize("double", [True, False], ids=["double", "single"])
@pytest.mark.parametrize(
    ("mode", "autocorrelations"),
    [("Tracking", "oskar_noise_and_bias"), ("Drift scan", "oskar_noise_only")],
)
@pytest.mark.parametrize("seed", [1, 20261212])
def test_every_noise_sample_is_oskars(
    tmp_path: Path, seed: int, mode: str, autocorrelations: str, double: bool
) -> None:
    cross, auto, time_average = _oskar(tmp_path, seed=seed, mode=mode, double=double)
    # A drift scan drops the time average, and with it the bias.
    assert time_average == (TIME_AVERAGE_S if mode == "Tracking" else 0.0)
    ours_cross, ours_auto = _radiosim(seed=seed, autocorrelations=autocorrelations)
    rtol = 8.0 * np.finfo(np.float64).eps if double else 4.0 * np.finfo(np.float32).eps
    for ours, theirs in ((ours_cross, cross), (ours_auto, auto)):
        assert np.all(np.isfinite(theirs)) and np.any(theirs != 0.0)
        np.testing.assert_allclose(
            _parts(2.0 * ours), _parts(theirs), rtol=rtol, atol=0.0
        )
    other, _ = _radiosim(seed=seed + 1, autocorrelations=autocorrelations)
    assert np.max(np.abs(2.0 * other - cross)) > 0.1
