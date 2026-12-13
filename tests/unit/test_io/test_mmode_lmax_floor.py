"""The ``execution.mmode.lmax`` floor is a config-time rejection.

The solver requires ``4 <= lmax <= 4088``. ``lmax = 2`` and ``lmax = 3`` used to
pass validation and fail only after the expensive frame certificate, with an untyped ``ValueError``
and a ``MModeTruncationGateFailed`` respectively.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest


def _mmode_mapping(tmp_path: Path, *, lmax: int) -> dict[str, Any]:
    """Return a point-source m-mode configuration with ``mmax = lmax``.

    ``quadrature_nside = 4`` keeps every ``mmax <= 4`` here below the azimuth
    alias at ``2 * quadrature_nside``, so only the ``lmax`` floor can refuse it.
    """
    layout = tmp_path / "mmode-antennas.txt"
    layout.write_text(
        "Name Number BeamID E N U Diameter\n"
        "ANT0 0 0 0.0 0.0 0.0 2.5\n"
        "ANT1 1 0 4.0 0.0 0.0 2.5\n",
        encoding="utf-8",
    )
    return {
        "instrument": {
            "source": {
                "kind": "layout_file",
                "path": str(layout),
                "format": "radiosim",
                "telescope_name": "m-mode lmax floor array",
            },
            "location": {
                "longitude_deg": 21.4,
                "latitude_deg": -30.7,
                "height_m": 1000.0,
            },
            "default_diameter_m": 2.5,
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
            "mode": "full_sidereal",
            "start_time": "2025-01-01T00:00:00",
            "sidereal_samples": 49,
            "integration_fraction": 1.0,
        },
        "obs_frequency": {
            "mode": "explicit",
            "channel_frequencies_hz": [50e6],
            "channel_widths_hz": [1e6],
        },
        "sky_model": {
            "flux_unit": "Jy",
            "sources": [
                {
                    "kind": "test_sources",
                    "representation": "point_sources",
                    "num_sources": 3,
                    "distribution": "uniform",
                    "seed": 2,
                    "dec_deg": -75.0,
                    "dec_range_deg": 0.0,
                    "spectral_index": 0.0,
                    "polarization_fraction": 0.0,
                    "stokes_v_fraction": 0.0,
                }
            ],
        },
        "visibility": {"sky_representation": "point_sources"},
        "execution": {
            "backend": "numpy",
            "offline": True,
            "simulator": "mmode",
            "mmode": {
                "convention": "radiosim.mmode-forward.v1",
                "frame_model": "radiosim.frozen-cirs-rigid-era.v2",
                "harmonic_convention": "radiosim.shaw-polarized-harmonics.v2",
                "lmax": lmax,
                "mmax": lmax,
                "quadrature_nside": 4,
                "working_memory_bytes": 1 << 30,
                "deficit_tolerance": "recorded_only",
            },
        },
    }


@pytest.mark.parametrize("lmax", [2, 3])
def test_an_lmax_below_the_design_floor_is_a_config_time_rejection(
    tmp_path: Path, lmax: int
) -> None:
    """The solver requires ``4 <= lmax``; smaller values never reach the solver."""
    from radiosim.api.simulator import Simulator
    from radiosim.io.config import MMODE_ISSUE_MESSAGES
    from radiosim.io.config_resolution import ConfigSemanticError

    with pytest.raises(ConfigSemanticError) as raised:
        Simulator.from_mapping(_mmode_mapping(tmp_path, lmax=lmax), base_dir=tmp_path)

    issues = [(issue.path, issue.code, issue.message) for issue in raised.value.issues]
    assert (
        "execution.mmode.lmax",
        "mmode_truncation_check",
        MMODE_ISSUE_MESSAGES["mmode_truncation_check"],
    ) in issues


def test_the_design_floor_itself_is_accepted_at_config_time(tmp_path: Path) -> None:
    """``lmax = 4`` is the smallest legal value and passes validation."""
    from radiosim.api.simulator import Simulator

    simulator = Simulator.from_mapping(
        _mmode_mapping(tmp_path, lmax=4), base_dir=tmp_path
    )

    assert simulator.config.execution.mmode.lmax == 4
