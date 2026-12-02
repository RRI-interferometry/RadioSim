"""Generate ``oskar_beam.json``: an OSKAR station beam with coma weights.

Run in the separate OSKAR environment, never in the RadioSim one (this script
imports nothing from ``radiosim``)::

    source <OSKAR environment>/env.sh   # sets OSKAR_PREFIX and OSKAR_PY
    $OSKAR_PY -I tests/fixtures/oskar_coma_station/generate.py <scratch workdir>

The OSKAR install is found through the ``OSKAR_PREFIX`` environment variable.

The station is a 14 m uniform disk sampled at ``NR`` Gauss-Legendre radii times
``NPHI`` equally spaced azimuths (North through East).  Every node is one
isotropic element at East/North position ``R rho (sin phi, cos phi)``; its
quadrature weight is its real apodisation, and the excess path ``2 h`` of the
Zernike surface ``h = sum c Z_n^m`` (Noll's real unit-RMS basis) is its cable
length error.  OSKAR 2.12 forms the scalar station beam as

    E(s) = sum_i a_i exp(-i k (x_i . s0 + L_i)) exp(+i k x_i . s)

(``define_evaluate_element_weights_dft.h`` and ``define_dftw_c2c.h``), with
``s0`` the zenith in drift-scan mode, ``a_i`` the apodisation and ``L_i`` the
cable length error.  The array and element patterns are not normalised, so
``E`` is directly the weighted sum.  The written JSON carries the inputs, the
directions exactly as OSKAR read them (degrees), and OSKAR's complex output.
"""

import datetime
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import oskar  # type: ignore[import-not-found]

OUTPUT = Path(__file__).with_name("oskar_beam.json")

FREQUENCY_HZ = 150e6
DIAMETER_M = 14.0
NR, NPHI = 48, 64
#: ``(n, m, surface height coefficient in metres)``: defocus plus coma.
MODES = ((2, 0, 0.05), (3, 1, 0.10))


def noll(n: int, m: int, rho: np.ndarray, phi: np.ndarray) -> np.ndarray:
    order = abs(m)
    radial = np.zeros_like(rho)
    for s in range((n - order) // 2 + 1):
        coefficient = (
            (-1) ** s
            * math.factorial(n - s)
            / (
                math.factorial(s)
                * math.factorial((n + order) // 2 - s)
                * math.factorial((n - order) // 2 - s)
            )
        )
        radial = radial + coefficient * rho ** (n - 2 * s)
    if m == 0:
        return math.sqrt(n + 1) * radial
    angular = np.cos(m * phi) if m > 0 else np.sin(order * phi)
    return math.sqrt(2 * (n + 1)) * radial * angular


def _beam_pattern_binary() -> Path:
    """``oskar_sim_beam_pattern`` under ``$OSKAR_PREFIX`` (set by ``env.sh``)."""
    prefix = os.environ.get("OSKAR_PREFIX")
    if not prefix:
        raise SystemExit("set OSKAR_PREFIX to the OSKAR install prefix (env.sh does)")
    binary = Path(prefix) / "bin" / "oskar_sim_beam_pattern"
    if not binary.is_file():
        raise SystemExit(f"no oskar_sim_beam_pattern under {prefix}")
    return binary


def main() -> None:
    binary = _beam_pattern_binary()
    work = Path(sys.argv[1]).resolve()
    work.mkdir(parents=True, exist_ok=True)
    abscissa, gauss = np.polynomial.legendre.leggauss(NR)
    rho1 = 0.5 * (abscissa + 1.0)
    phi1 = 2.0 * np.pi * np.arange(NPHI) / NPHI
    rho = np.repeat(rho1, NPHI)
    phi = np.tile(phi1, NR)
    weight = np.outer(0.5 * gauss * rho1, np.full(NPHI, 2 * np.pi / NPHI)).ravel()
    weight = weight / np.pi
    radius = 0.5 * DIAMETER_M
    north = radius * rho * np.cos(phi)
    east = radius * rho * np.sin(phi)
    excess_path = 2.0 * sum(c * noll(n, m, rho, phi) for n, m, c in MODES)

    telescope = work / "telescope.tm"
    station = telescope / "station000"
    station.mkdir(parents=True, exist_ok=True)
    (telescope / "position.txt").write_text(
        "21.4283038268630 -30.7215261206893 1051.69\n"
    )
    (telescope / "layout.txt").write_text("0.0 0.0 0.0\n")
    np.savetxt(station / "layout.txt", np.column_stack([east, north]), fmt="%.17g")
    np.savetxt(station / "apodisation.txt", weight, fmt="%.17g")
    np.savetxt(station / "cable_length_error.txt", excess_path, fmt="%.17g")

    altitude_deg = np.concatenate([np.arange(60.0, 90.0, 5.0).repeat(12), [90.0]])
    azimuth_deg = np.concatenate([np.tile(np.arange(0.0, 360.0, 30.0), 6), [0.0]])
    coordinates = work / "azel.txt"
    np.savetxt(coordinates, np.column_stack([azimuth_deg, altitude_deg]), fmt="%.17g")

    settings = {
        "simulator/double_precision": "true",
        "simulator/use_gpus": "false",
        "observation/mode": "Drift scan",
        "observation/start_frequency_hz": f"{FREQUENCY_HZ}",
        "observation/num_channels": "1",
        "observation/start_time_utc": "2025-01-01 00:00:00.0",
        "observation/length": "1.0",
        "observation/num_time_steps": "1",
        "telescope/input_directory": str(telescope),
        "telescope/pol_mode": "Scalar",
        "telescope/station_type": "Aperture array",
        "telescope/normalise_beams_at_phase_centre": "false",
        "telescope/aperture_array/array_pattern/normalise": "false",
        "telescope/aperture_array/element_pattern/functional_type": (
            "Isotropic (unpolarised)"
        ),
        "telescope/aperture_array/element_pattern/normalise": "false",
        "beam_pattern/coordinate_frame": "Horizon",
        "beam_pattern/coordinate_type": "Sky model",
        "beam_pattern/sky_model/file": str(coordinates),
        "beam_pattern/root_path": str(work / "beam"),
        "beam_pattern/output/separate_time_and_channel": "true",
        "beam_pattern/output/average_time_and_channel": "false",
        "beam_pattern/station_outputs/text_file/raw_complex": "true",
    }
    ini = work / "settings.ini"
    ini.write_text("")
    tree = oskar.SettingsTree("oskar_sim_beam_pattern", str(ini))
    tree.from_dict(settings)
    for key, value in settings.items():
        if str(tree[key]).lower() != value.lower():
            raise SystemExit(f"setting {key}: requested {value!r}, got {tree[key]!r}")
    subprocess.run([str(binary), "-q", str(ini)], cwd=work, check=True)
    raw = np.loadtxt(work / "beam_S0000_TIME_SEP_CHAN_SEP_RAW_COMPLEX.txt")
    version = next(
        line.split("=", 1)[1]
        for line in ini.read_text().splitlines()
        if line.startswith("version=")
    )

    record = {
        "generator": "tests/fixtures/oskar_coma_station/generate.py",
        "oskar_version": version,
        "generated_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "frequency_hz": FREQUENCY_HZ,
        "diameter_m": DIAMETER_M,
        "radial_nodes": NR,
        "azimuthal_nodes": NPHI,
        "modes": [list(mode) for mode in MODES],
        "azimuth_deg": azimuth_deg.tolist(),
        "altitude_deg": altitude_deg.tolist(),
        "beam_real": raw[:, 0].tolist(),
        "beam_imag": raw[:, 1].tolist(),
    }
    OUTPUT.write_text(json.dumps(record, indent=1) + "\n")


if __name__ == "__main__":
    main()
