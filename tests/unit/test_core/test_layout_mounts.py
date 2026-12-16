"""A mount stated for a local layout: precedence, provenance, refusals, effect."""

from __future__ import annotations

from pathlib import Path
from typing import Any, get_args

import numpy as np
import pytest
from pydantic import ValidationError

from radiosim import Simulator
from radiosim.core.instrument import AntennaFieldSource
from radiosim.core.instrument_resolution import (
    UnknownMountOverrideError,
    resolve_instrument,
)
from radiosim.core.jones.parallactic import SUPPORTED_MOUNT_TYPES
from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky import create_from_arrays
from radiosim.core.sky.operations import parallel
from radiosim.io.instrument_config import InstrumentConfig, MountType
from tests.fixtures.configs import valid_config_mapping

LOCATION = {"longitude_deg": 21.4283, "latitude_deg": -30.72152, "height_m": 1051.69}


def _layout(tmp_path: Path) -> Path:
    path = tmp_path / "mounts.txt"
    path.write_text(
        "Name Number E N U Diameter\nA0 0 0 0 0 14\nA1 1 14.5 3 0 14\nA2 2 -9 20 1 14\n",
        encoding="utf-8",
    )
    return path


def _instrument(tmp_path: Path, **updates: Any) -> dict[str, Any]:
    return {
        "source": {
            "kind": "layout_file",
            "path": str(_layout(tmp_path)),
            "format": "radiosim",
            "telescope_name": "Local",
        },
        "location": LOCATION,
        **updates,
    }


def _by_number(number: int, mount: str) -> dict[str, Any]:
    return {"antenna": {"kind": "number", "number": number}, "mount_type": mount}


def _by_name(name: str, mount: str) -> dict[str, Any]:
    return {"antenna": {"kind": "name", "name": name}, "mount_type": mount}


def test_the_configured_mounts_are_the_modelled_ones() -> None:
    assert set(get_args(MountType)) == set(SUPPORTED_MOUNT_TYPES)


def test_override_then_array_wide_then_unspecified(tmp_path: Path) -> None:
    plain = resolve_instrument(InstrumentConfig(**_instrument(tmp_path)))
    stated = resolve_instrument(
        InstrumentConfig(
            **_instrument(
                tmp_path,
                mount_type="alt-az",
                mount_overrides=(_by_name("A1", "equatorial"), _by_number(2, "fixed")),
            )
        )
    )
    only_one = resolve_instrument(
        InstrumentConfig(
            **_instrument(tmp_path, mount_overrides=(_by_number(0, "equatorial"),))
        )
    )

    def mounts(instrument: Any) -> list[tuple[object, object]]:
        return [(a.mount_type, a.provenance.mount_source) for a in instrument.antennas]

    override = AntennaFieldSource.EXPLICIT_OVERRIDE
    assert mounts(plain) == [(None, None)] * 3
    assert mounts(stated) == [
        ("alt-az", AntennaFieldSource.EXPLICIT_CONFIG),
        ("equatorial", override),
        ("fixed", override),
    ]
    assert mounts(only_one) == [("equatorial", override), (None, None), (None, None)]
    # The mount moves no antenna.
    assert [a.position_enu_m for a in stated.antennas] == [
        (0.0, 0.0, 0.0),
        (14.5, 3.0, 0.0),
        (-9.0, 20.0, 1.0),
    ]


def test_unset_mounts_stay_out_of_the_configuration_snapshot(tmp_path: Path) -> None:
    plain = InstrumentConfig(**_instrument(tmp_path)).model_dump(mode="json")
    assert not {"mount_type", "mount_overrides"} & set(plain)
    stated = InstrumentConfig(**_instrument(tmp_path, mount_type="alt-az"))
    assert stated.model_dump(mode="json")["mount_type"] == "alt-az"


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ((_by_number(7, "fixed"),), "unknown mount override antenna number 7"),
        ((_by_name("a1", "fixed"),), "unknown mount override antenna name 'a1'"),
        (
            (_by_number(1, "fixed"), _by_name("A1", "alt-az")),
            "multiple mount overrides target antenna 1",
        ),
    ],
)
def test_unknown_and_repeated_overrides_are_refused(
    tmp_path: Path, overrides: tuple[dict[str, Any], ...], message: str
) -> None:
    config = InstrumentConfig(**_instrument(tmp_path, mount_overrides=overrides))
    with pytest.raises(UnknownMountOverrideError, match=message):
        resolve_instrument(config)


@pytest.mark.parametrize(
    "source",
    [
        {"kind": "layout_file", "path": "a.uvfits", "format": "uvfits"},
        {"kind": "layout_file", "path": "a.ms", "format": "measurement_set"},
        {"kind": "known_telescope", "name": "HERA"},
    ],
)
@pytest.mark.parametrize(
    "mount",
    [{"mount_type": "fixed"}, {"mount_overrides": (_by_number(0, "fixed"),)}],
)
def test_a_source_that_records_mounts_refuses_one(
    source: dict[str, Any], mount: dict[str, Any]
) -> None:
    with pytest.raises(ValidationError, match="whose own metadata carry it"):
        InstrumentConfig(source=source, **mount)


def test_a_mount_outside_the_modelled_ones_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        InstrumentConfig(**_instrument(tmp_path, mount_type="phased"))


def _run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mount: str) -> np.ndarray:
    frequency = 150e6
    sky = create_from_arrays(
        np.array([np.deg2rad(100.0)]),
        np.array([np.deg2rad(-20.0)]),
        np.array([1.0]),
        spectral_index=np.zeros(1),
        stokes_q=np.array([0.5]),
        reference_frequency=frequency,
        precision=PrecisionConfig.double(),
    )
    monkeypatch.setattr(parallel, "_run_one_loader", lambda *args: sky)
    mapping = valid_config_mapping(
        tmp_path,
        frequency={
            "mode": "explicit",
            "channel_frequencies_hz": [frequency],
            "channel_widths_hz": [1e6],
        },
        execution={"sky_loading": {"executor": "thread", "max_workers": 1}},
    )
    mapping["instrument"] = _instrument(tmp_path, mount_type=mount)
    mapping["receptors"] = {
        **mapping.get("receptors", {}),
        "frame": "az_za",
        # One shared frame: XX + YY is invariant under a rotation common to both
        # antennas, which per-antenna frames would not give.
        "antenna_geometry": "array_reference",
        "array_reference_tolerance": {"frame_angle_rad": 1e-4},
    }
    result = Simulator.from_mapping(mapping, base_dir=tmp_path).run(progress=False)
    assert {a.mount_type for a in result.instrument.antennas} == {mount}
    return np.asarray(result.visibilities)


def test_the_stated_mount_reaches_the_receptor_rotation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # In the az_za frame an alt-az dish turns against the sky by the parallactic
    # angle and an equatorial one does not, so Q moves between XX and YY while
    # XX + YY, the total intensity of the same scalar beam, stays.
    alt_az = _run(tmp_path, monkeypatch, "alt-az")
    equatorial = _run(tmp_path, monkeypatch, "equatorial")

    scale = np.abs(equatorial).max()
    assert scale > 0.0
    assert np.abs(alt_az - equatorial).max() > 0.01 * scale
    np.testing.assert_allclose(
        alt_az[..., 0] + alt_az[..., 3],
        equatorial[..., 0] + equatorial[..., 3],
        rtol=0,
        atol=1e-12 * scale,
    )
