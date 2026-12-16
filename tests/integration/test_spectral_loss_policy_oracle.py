"""``spectral_loss_policy`` of the ``pyradiosky_file`` source, end to end (w3-nc-5).

Each file is written by pyradiosky itself in the test and read through a
config-driven ``Simulator`` run, so the loader, the config field and the
solver are all on the path.  The oracle is a hand-written spectrum: with the
beam replaced by the identity, an unpolarized source of flux ``S(nu)`` above
the horizon gives every autocorrelation ``V_XX = V_YY = S(nu) / 2`` exactly,
whatever its position.

* A one-channel ``subband`` file has no channel axis to keep, which is the
  lossy case the policy guards (``core/sky/loaders/pyradiosky.py``, the
  ``point_spectrum is None`` branch).  ``warn`` loads it as a flat spectrum at
  the channel frequency with a ``LossyConversionWarning``; ``error`` refuses
  it (the loader's ``ValueError``, reported by the parallel sky loader as a
  ``SkyLoadAggregateError``).  The two policies give different answers here.
* A three-channel ``full`` file keeps its spectrum under both policies, and
  both give the file's own per-channel fluxes.

A one-channel ``full`` file takes the same lossy branch today; queue row 78
(cmp-code-31) is to make it lossless, so this test uses ``subband``.  Whoever
verifies row 78 must rerun the two one-channel tests here: if row 78 makes
every one-channel file lossless, both fail and need another lossy case.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import AltAz, EarthLocation, SkyCoord
from astropy.time import Time
from astropy.utils import iers

from radiosim import Simulator
from radiosim.core.beam import BeamSystem
from radiosim.core.sky.operations.parallel import SkyLoadAggregateError
from tests.fixtures.configs import valid_config_mapping

pyradiosky = pytest.importorskip("pyradiosky")

pytestmark = pytest.mark.integration

START = "2025-01-01T00:00:00"
LOCATION = EarthLocation.from_geodetic(
    21.4283 * u.deg, -30.72152 * u.deg, 1051.69 * u.m
)


@pytest.fixture(autouse=True)
def unit_beam(monkeypatch: pytest.MonkeyPatch) -> None:
    """Identity Jones, so an autocorrelation is exactly ``S / 2``."""
    monkeypatch.setattr(
        BeamSystem,
        "evaluate_jones",
        lambda self, antenna, **kw: np.broadcast_to(
            np.eye(2), (len(kw["altitude_rad"]), 2, 2)
        ),
    )


def _zenith() -> SkyCoord:
    with iers.conf.set_temp("auto_download", False):
        return SkyCoord(
            alt=80 * u.deg,
            az=0 * u.deg,
            frame=AltAz(obstime=Time(START), location=LOCATION, pressure=0 * u.hPa),
        ).icrs


def _write_skyh5(
    path: Path, spectral_type: str, freqs_hz: list[float], fluxes_jy: list[float]
) -> Path:
    centre = _zenith()
    stokes = np.zeros((4, len(freqs_hz), 1))
    stokes[0, :, 0] = fluxes_jy
    kwargs: dict[str, Any] = {
        "name": ["src0"],
        "skycoord": SkyCoord(ra=[centre.ra.deg] * u.deg, dec=[centre.dec.deg] * u.deg),
        "stokes": stokes * u.Jy,
        "spectral_type": spectral_type,
        "freq_array": np.asarray(freqs_hz) * u.Hz,
    }
    if spectral_type == "subband":
        kwargs["freq_edge_array"] = (
            np.array([[f - 0.5e6 for f in freqs_hz], [f + 0.5e6 for f in freqs_hz]])
            * u.Hz
        )
    pyradiosky.SkyModel(**kwargs).write_skyh5(str(path), clobber=True)
    return path


def _simulator(root: Path, skyh5: Path, policy: str, freqs_hz: list[float]):
    root.mkdir()
    mapping = valid_config_mapping(
        root,
        frequency={
            "mode": "explicit",
            "channel_frequencies_hz": freqs_hz,
            "channel_widths_hz": [1e6] * len(freqs_hz),
        },
        sky_sources=[
            {
                "kind": "pyradiosky_file",
                "filename": str(skyh5),
                "spectral_loss_policy": policy,
            }
        ],
        execution={"sky_loading": {"executor": "thread", "max_workers": 1}},
    )
    mapping.setdefault("receptors", {})["frame"] = "celestial"
    return Simulator.from_mapping(mapping, base_dir=root)


def _autos(result) -> np.ndarray:
    """``(time, auto baseline, frequency, [XX, YY])``."""
    vis = np.asarray(result.visibilities)
    autos = [
        index
        for index, baseline in enumerate(result.selection.baselines)
        if baseline.is_autocorrelation
    ]
    assert autos
    return vis[:, autos][..., [0, 3]]


def test_one_channel_subband_file_warn_loads_a_flat_spectrum(tmp_path):
    skyh5 = _write_skyh5(tmp_path / "one.skyh5", "subband", [150e6], [2.0])
    observed = [150e6, 200e6]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with iers.conf.set_temp("auto_download", False):
            result = _simulator(tmp_path / "run", skyh5, "warn", observed).run(
                progress=False
            )
    lossy = [w for w in caught if w.category.__name__ == "LossyConversionWarning"]
    assert len(lossy) == 1
    assert "spectrum cannot be preserved" in str(lossy[0].message)
    # Hand spectrum: the one channel's 2 Jy at every frequency (index 0).
    autos = _autos(result)
    expected = np.broadcast_to(
        np.array([2.0, 2.0])[None, None, :, None] / 2, autos.shape
    )
    np.testing.assert_allclose(autos, expected, rtol=0, atol=1e-15)


def test_one_channel_subband_file_error_refuses(tmp_path):
    skyh5 = _write_skyh5(tmp_path / "one.skyh5", "subband", [150e6], [2.0])
    with iers.conf.set_temp("auto_download", False):
        simulator = _simulator(tmp_path / "run", skyh5, "error", [150e6, 200e6])
        with pytest.raises(
            SkyLoadAggregateError, match="spectrum cannot be preserved"
        ) as raised:
            simulator.run(progress=False)
    assert "subband" in str(raised.value)
    assert simulator.result is None


@pytest.mark.parametrize("policy", ["warn", "error"])
def test_three_channel_full_file_keeps_its_spectrum_under_both_policies(
    tmp_path, policy
):
    freqs = [100e6, 150e6, 200e6]
    fluxes = [3.0, 2.0, 1.5]  # not a power law: log ratios -1.0, -0.709
    skyh5 = _write_skyh5(tmp_path / "three.skyh5", "full", freqs, fluxes)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with iers.conf.set_temp("auto_download", False):
            result = _simulator(tmp_path / "run", skyh5, policy, freqs).run(
                progress=False
            )
    assert not [w for w in caught if w.category.__name__ == "LossyConversionWarning"]
    autos = _autos(result)
    expected = np.broadcast_to(np.asarray(fluxes)[None, None, :, None] / 2, autos.shape)
    np.testing.assert_allclose(autos, expected, rtol=0, atol=1e-15)
