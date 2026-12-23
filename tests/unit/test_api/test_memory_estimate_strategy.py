"""``Simulator.get_memory_estimate`` under ``mmode`` asks the strategy, whatever its class.

Before ``1da1506e`` the call went to the strategy object with no class check.
The type-annotation pass added ``assert isinstance(solver, MModeSimulator)``,
which only narrowed the type for the checker but made the call depend on
``python -O``: a stand-in strategy failed without ``-O`` and passed with it.
The narrowing is now a ``cast`` and behaves the same either way.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from radiosim import Simulator
from radiosim.simulator.mmode import MModeSimulator
from tests.fixtures.configs import valid_config_mapping


def _mmode_mapping(tmp_path: Path) -> dict[str, Any]:
    mapping = valid_config_mapping(
        tmp_path,
        execution={
            "simulator": "mmode",
            "sky_loading": {"executor": "thread", "max_workers": 1},
            "mmode": {
                "convention": "radiosim.mmode-forward.v1",
                "frame_model": "radiosim.frozen-cirs-rigid-era.v2",
                "harmonic_convention": "radiosim.shaw-polarized-harmonics.v2",
                "lmax": 4,
                "mmax": 4,
                "quadrature_nside": 8,
                "working_memory_bytes": 1073741824,
                "deficit_tolerance": "recorded_only",
            },
        },
    )
    mapping["obs_time"] = {
        "mode": "full_sidereal",
        "start_time": "2025-01-01T00:00:00",
        "sidereal_samples": 97,
        "integration_fraction": 1.0,
    }
    mapping["receptors"] = {**(mapping.get("receptors") or {}), "frame": "celestial"}
    return mapping


class _StandInStrategy:
    """A strategy that is not an ``MModeSimulator`` but answers the same call."""

    def __init__(self, real: MModeSimulator) -> None:
        self._real = real
        self.calls: list[dict[str, Any]] = []

    def get_memory_estimate(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return self._real.get_memory_estimate(**kwargs)


def test_an_mmode_estimate_is_asked_of_the_strategy_object(tmp_path: Path) -> None:
    simulator = Simulator.from_mapping(_mmode_mapping(tmp_path), base_dir=tmp_path)
    simulator.setup()
    real = simulator._simulator  # pyright: ignore[reportPrivateUsage]
    assert isinstance(real, MModeSimulator)
    expected = simulator.get_memory_estimate()

    stand_in = _StandInStrategy(real)
    simulator._simulator = stand_in  # pyright: ignore[reportPrivateUsage, reportAttributeAccessIssue]
    estimate = simulator.get_memory_estimate()

    assert len(stand_in.calls) == 1
    assert stand_in.calls[0]["lmax"] == 4
    assert estimate == expected
