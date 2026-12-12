"""Run one noise-only OSKAR simulation and save its correlations.

Run by ``test_oskar_noise_comparison.py`` in OSKAR's own interpreter; it imports
nothing of RadioSim::

    <python> oskar_noise_worker.py <OSKAR build root> <case.json> <output.npz>

The only source lies below the horizon and the horizon clip is on, so every
stored value is the noise that OSKAR added to zero.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

root = Path(sys.argv[1])
if (root / "python" / "oskar").is_dir():  # bindings installed beside the build
    sys.path.insert(0, str(root / "python"))
import oskar  # noqa: E402

case = json.loads(Path(sys.argv[2]).read_text())
output = Path(sys.argv[3])
work = output.parent
rms = case["rms_jy"]
frequencies = case["frequencies_hz"]
times = case["times"]

telescope = work / "telescope.tm"
telescope.mkdir()
(telescope / "position.txt").write_text("21.43 -30.72 1051.69\n")
(telescope / "layout.txt").write_text(
    "".join(f"{100.0 * index!r} {7.0 * index!r} 0.0\n" for index in range(len(rms)))
)
(telescope / "noise_frequencies.txt").write_text(
    "".join(f"{value!r}\n" for value in frequencies)
)
for index, station_rms in enumerate(rms):
    station = telescope / f"station{index:03d}"
    station.mkdir()
    (station / "layout.txt").write_text("0.0 0.0\n")
    (station / "rms.txt").write_text("".join(f"{value!r}\n" for value in station_rms))
# The site's sidereal time is near 8 h, so this source is near the nadir.
(work / "sky.osm").write_text("302.0 30.7 1.0 0 0 0 1e8 0 0 0 0 0\n")

settings = {
    "simulator/double_precision": "true" if case["double_precision"] else "false",
    "simulator/use_gpus": "false",
    "sky/oskar_sky_model/file": str(work / "sky.osm"),
    "sky/advanced/apply_horizon_clip": "true",
    "observation/mode": case["mode"],
    "observation/start_frequency_hz": repr(frequencies[0]),
    "observation/num_channels": str(len(frequencies)),
    "observation/frequency_inc_hz": repr(frequencies[1] - frequencies[0]),
    "observation/start_time_utc": "2025-01-01 00:00:00.000",
    "observation/length": repr(10.0 * times),
    "observation/num_time_steps": str(times),
    "telescope/input_directory": str(telescope),
    "telescope/normalise_beams_at_phase_centre": "false",
    "telescope/pol_mode": "Full",
    "telescope/station_type": "Isotropic beam",
    "interferometer/channel_bandwidth_hz": repr(case["bandwidth_hz"]),
    "interferometer/time_average_sec": repr(case["time_average_s"]),
    # Blocks smaller than the run, so that the block offsets matter.
    "interferometer/max_time_samples_per_block": "2",
    "interferometer/max_channels_per_block": "2",
    "interferometer/correlation_type": "Both",
    "interferometer/oskar_vis_filename": str(work / "out.vis"),
    "interferometer/noise/enable": "true",
    "interferometer/noise/seed": str(case["seed"]),
    "interferometer/noise/freq": "Telescope model",
    "interferometer/noise/rms": "Telescope model",
}
if case["mode"] == "Tracking":
    settings["observation/phase_centre_ra_deg"] = "122.0"
    settings["observation/phase_centre_dec_deg"] = "-30.5"
ini = work / "settings.ini"
ini.write_text("")
oskar.SettingsTree("oskar_sim_interferometer", str(ini)).from_dict(settings)
process = subprocess.run(
    [str(root / "prefix" / "bin" / "oskar_sim_interferometer"), "-q", str(ini)],
    cwd=work,
    capture_output=True,
    text=True,
)
if process.returncode != 0:
    raise SystemExit(process.stdout + process.stderr)

header, handle = oskar.VisHeader.read(str(work / "out.vis"))
block = oskar.VisBlock.create_from_header(header)
stations = len(rms)
shape = (times, len(frequencies))
cross = np.full((*shape, stations * (stations - 1) // 2, 4), np.nan, dtype=complex)
auto = np.full((*shape, stations, 4), np.nan, dtype=complex)
for index in range(header.num_blocks):
    block.read(header, handle, index)
    count_t, count_f = block.num_times, block.num_channels
    cells = (
        slice(block.start_time_index, block.start_time_index + count_t),
        slice(block.start_channel_index, block.start_channel_index + count_f),
    )
    cross[cells] = np.array(block.cross_correlations())[:count_t, :count_f]
    auto[cells] = np.array(block.auto_correlations())[:count_t, :count_f]
np.savez(output, cross=cross, auto=auto, time_average_s=header.time_average_sec)
