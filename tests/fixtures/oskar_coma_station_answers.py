"""Stored OSKAR station beam of a dish-shaped array with coma weights.

Source: OSKAR, recorded version string ``2.12.3-dev 2026-03-06 a31fa3e`` (CPU,
double precision), in a separate environment, run by
``tests/fixtures/oskar_coma_station/generate.py``
(which imports nothing from ``radiosim``) and stored as
``tests/fixtures/oskar_coma_station/oskar_beam.json``.  Regenerate with::

    source <OSKAR environment>/env.sh   # sets OSKAR_PREFIX and OSKAR_PY
    $OSKAR_PY -I tests/fixtures/oskar_coma_station/generate.py <scratch workdir>

The station is a 14 m uniform disk sampled at 48 Gauss-Legendre radii by 64
equally spaced azimuths; each node is an isotropic element whose apodisation
is its quadrature weight and whose cable length error is the excess path
``2 h`` of the surface ``h = 0.05 Z_2^0 + 0.10 Z_3^1`` (metres, Noll's real
unit-RMS basis, azimuth North through East).  OSKAR's scalar station beam is
``E(s) = sum_i a_i exp(-i k L_i) exp(+i k x_i . s)`` at 150 MHz, evaluated at
73 horizon directions (altitude 60 to 85 deg in 5 deg steps at 12 azimuths,
plus the zenith).

What it establishes: OSKAR's own pairing of an element's geometric phase
with a delay on that element, written independently of RadioSim, and that a
48 x 64 element sum of the same phase screen converges to the continuous dish
integral.  What it does not establish: anything about reflectors.  OSKAR has
no reflector-surface integral; the mapping of a surface height ``h`` to an
excess path ``2 h`` is an input here, not something OSKAR checks.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

__all__ = ["OskarComaStation", "load_oskar_coma_station"]

_RECORD = Path(__file__).with_name("oskar_coma_station") / "oskar_beam.json"


@dataclass(frozen=True)
class OskarComaStation:
    """The stored inputs and OSKAR's complex station beam."""

    oskar_version: str
    frequency_hz: float
    diameter_m: float
    modes: tuple[tuple[int, int, float], ...]
    altitude_rad: np.ndarray
    azimuth_rad: np.ndarray
    beam: np.ndarray


def load_oskar_coma_station() -> OskarComaStation:
    """Load the stored record.

    The directions are converted from the degrees OSKAR read exactly as OSKAR
    converts them (``deg * (pi / 180)``,
    ``private_beam_pattern_generate_coordinates.c``).
    """
    record = json.loads(_RECORD.read_text())
    to_radians = math.pi / 180.0
    return OskarComaStation(
        oskar_version=str(record["oskar_version"]),
        frequency_hz=float(record["frequency_hz"]),
        diameter_m=float(record["diameter_m"]),
        modes=tuple((int(n), int(m), float(c)) for n, m, c in record["modes"]),
        altitude_rad=np.asarray(record["altitude_deg"], dtype=np.float64) * to_radians,
        azimuth_rad=np.asarray(record["azimuth_deg"], dtype=np.float64) * to_radians,
        beam=np.asarray(record["beam_real"], dtype=np.float64)
        + 1j * np.asarray(record["beam_imag"], dtype=np.float64),
    )
