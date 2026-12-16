"""Location precedence with real files and the real registry (w3-weak-3).

``docs/user_guide/instrument_resolution.rst``: a dataset (or known telescope)
provides an embedded location; an explicit ``instrument.location`` that
matches it (within the 1.0 m threshold of
``core/instrument_resolution.py``) takes precedence; a conflicting one fails
resolution; both the source and the explicit facts stay in provenance.

The dataset is a UVFITS file written by pyuvdata in the test at a site far from
the fixture's default config site, with antenna positions chosen in local ENU.
The known telescope is ``HERA`` from pyuvdata's bundled registry, read offline.
Oracles: the site values written into the file (or read from pyuvdata's
registry directly), separations computed here from ECEF coordinates, and, for
the end-to-end run, a point-source visibility computed here with astropy at
the expected site: ``V_XX = exp(-2 pi i b.(s - z) / lambda) / 2`` with an
identity beam.  The same formula at the wrong site differs by order one, so
the visibility shows which site the physics used.
"""

from __future__ import annotations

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
from radiosim.core.instrument import AntennaFieldSource
from radiosim.core.instrument_resolution import (
    InstrumentLocationMismatchError,
    resolve_instrument,
)
from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky import create_from_arrays
from radiosim.core.sky.operations import parallel
from tests.fixtures.configs import valid_config_mapping

pyuvdata = pytest.importorskip("pyuvdata")

pytestmark = pytest.mark.integration

SPEED_OF_LIGHT_M_S = 299792458.0
START = "2025-01-01T00:00:00"
FREQUENCY_HZ = 150e6
#: The dataset's own site: (lon deg, lat deg, height m), far from the fixture's
#: default ``instrument.location`` (21.4283, -30.72152, 1051.69).
DATASET_SITE = (116.67, -26.70, 377.0)
DEFAULT_SITE = (21.4283, -30.72152, 1051.69)
ANTENNAS_ENU_M = np.array([[0.0, 0.0, 0.0], [300.0, 0.0, 0.0], [0.0, 400.0, 0.0]])


@pytest.fixture(autouse=True)
def unit_beam(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        BeamSystem,
        "evaluate_jones",
        lambda self, antenna, **kw: np.broadcast_to(
            np.eye(2), (len(kw["altitude_rad"]), 2, 2)
        ),
    )


def _site(lon: float, lat: float, height: float) -> EarthLocation:
    return EarthLocation.from_geodetic(lon * u.deg, lat * u.deg, height * u.m)


def _xyz(location: EarthLocation) -> np.ndarray:
    return np.array(
        [location.x.to_value(u.m), location.y.to_value(u.m), location.z.to_value(u.m)]
    )


def _offset_east(location: EarthLocation, metres: float) -> EarthLocation:
    """Return the site moved ``metres`` along its local east, as ECEF."""
    lon = location.lon.rad
    east = np.array([-np.sin(lon), np.cos(lon), 0.0])
    x, y, z = _xyz(location) + metres * east
    return EarthLocation.from_geocentric(x, y, z, unit=u.m)


def _write_uvfits(path: Path) -> Path:
    site = _site(*DATASET_SITE)
    ecef = pyuvdata.utils.ECEF_from_ENU(ANTENNAS_ENU_M, center_loc=site) - _xyz(site)
    telescope = pyuvdata.Telescope.new(
        location=site,
        name="ORACLEARRAY",
        instrument="ORACLEARRAY",
        antenna_positions={i: ecef[i] for i in range(len(ecef))},
        antenna_names=[f"A{i}" for i in range(len(ecef))],
        antenna_diameters=np.full(len(ecef), 14.0),
    )
    data = pyuvdata.UVData.new(
        freq_array=np.array([FREQUENCY_HZ]),
        polarization_array=np.array([-5, -6, -7, -8]),
        telescope=telescope,
        times=Time([START]).jd,
        antpairs=[(0, 1), (0, 2), (1, 2)],
        channel_width=1e6,
        integration_time=10.0,
        empty=True,
    )
    data.write_uvfits(str(path), force_phase=True)
    return path


def _location_block(location: EarthLocation) -> dict[str, float]:
    return {
        "longitude_deg": float(location.lon.deg),
        "latitude_deg": float(location.lat.deg),
        "height_m": float(location.height.to_value(u.m)),
    }


def _dataset_mapping(root: Path, location: EarthLocation | None) -> dict[str, Any]:
    root.mkdir()
    mapping = valid_config_mapping(
        root,
        frequency={
            "mode": "explicit",
            "channel_frequencies_hz": [FREQUENCY_HZ],
            "channel_widths_hz": [1e6],
        },
        execution={"sky_loading": {"executor": "thread", "max_workers": 1}},
        obs_time={
            "start_time": START,
            "duration_seconds": 1.0,
            "time_step_seconds": 1.0,
            "exposure_rule": "full_cadence",
        },
    )
    mapping["instrument"] = {
        "source": {
            "kind": "layout_file",
            "path": str(_write_uvfits(root / "array.uvfits")),
            "format": "uvfits",
        },
        "default_diameter_m": 14.0,
    }
    if location is not None:
        mapping["instrument"]["location"] = _location_block(location)
    mapping.setdefault("receptors", {})["frame"] = "celestial"
    return mapping


def _source_at(site: EarthLocation) -> SkyCoord:
    """An ICRS source at 50 deg elevation, azimuth 120 deg, seen from ``site``."""
    with iers.conf.set_temp("auto_download", False):
        return SkyCoord(
            alt=50 * u.deg,
            az=120 * u.deg,
            frame=AltAz(obstime=Time(START), location=site, pressure=0 * u.hPa),
        ).icrs


def _enu_about(site: EarthLocation) -> np.ndarray:
    """The dataset antennas' local ENU about ``site``, from their absolute ECEF."""
    dataset_site = _site(*DATASET_SITE)
    absolute = pyuvdata.utils.ECEF_from_ENU(ANTENNAS_ENU_M, center_loc=dataset_site)
    return pyuvdata.utils.ENU_from_ECEF(absolute, center_loc=site)


def _point_oracle(
    source: SkyCoord, site: EarthLocation, enu_m: np.ndarray = ANTENNAS_ENU_M
) -> np.ndarray:
    with iers.conf.set_temp("auto_download", False):
        seen = source.transform_to(
            AltAz(obstime=Time(START), location=site, pressure=0 * u.hPa)
        )
    alt, az = seen.alt.rad, seen.az.rad
    s = np.array([np.cos(alt) * np.sin(az), np.cos(alt) * np.cos(az), np.sin(alt)])
    wavelength = SPEED_OF_LIGHT_M_S / FREQUENCY_HZ
    out = []
    for p in range(3):
        for q in range(p, 3):
            b = enu_m[q] - enu_m[p]
            out.append(0.5 * np.exp(-2j * np.pi * (b @ s - b[2]) / wavelength))
    return np.asarray(out)


def _run(mapping, root, sky, monkeypatch):
    monkeypatch.setattr(parallel, "_run_one_loader", lambda *args: sky)
    with iers.conf.set_temp("auto_download", False):
        return Simulator.from_mapping(mapping, base_dir=root).run(progress=False)


def _sky(source: SkyCoord):
    return create_from_arrays(
        np.atleast_1d(source.ra.rad),
        np.atleast_1d(source.dec.rad),
        np.array([1.0]),
        spectral_index=np.zeros(1),
        reference_frequency=FREQUENCY_HZ,
        precision=PrecisionConfig.double(),
    )


def test_dataset_location_is_used_when_the_config_names_none(tmp_path, monkeypatch):
    site = _site(*DATASET_SITE)
    source = _source_at(site)
    mapping = _dataset_mapping(tmp_path / "run", None)
    result = _run(mapping, tmp_path / "run", _sky(source), monkeypatch)

    location = result.instrument.location
    assert location.source is AntennaFieldSource.EMBEDDED_DATASET
    # The site written into the file, after pyuvdata's ECEF storage and the
    # geodetic round trip: measured within 1e-9 deg and 1e-6 m.
    assert location.longitude_deg == pytest.approx(DATASET_SITE[0], abs=1e-9)
    assert location.latitude_deg == pytest.approx(DATASET_SITE[1], abs=1e-9)
    assert location.height_m == pytest.approx(DATASET_SITE[2], abs=1e-6)
    np.testing.assert_allclose(location.itrs_xyz_m, _xyz(site), rtol=0, atol=1e-6)
    assert result.instrument.provenance.location_separation_m is None

    solved = np.asarray(result.visibilities)[0, :, 0, 0]
    expected = _point_oracle(source, site)
    # Floor: ENU positions recovered from pyuvdata's relative ECEF carry about
    # 1e-9 m of rounding, i.e. 1e-8 rad of phase at 150 MHz; measured 1e-10.
    np.testing.assert_allclose(solved, expected, rtol=0, atol=1e-7)
    # Sensitivity: the same source seen from the fixture's default site.
    wrong = _point_oracle(source, _site(*DEFAULT_SITE))
    assert np.max(np.abs(wrong - expected)) > 0.1


def test_matching_explicit_location_takes_precedence(tmp_path, monkeypatch):
    dataset_site = _site(*DATASET_SITE)
    explicit_site = _offset_east(dataset_site, 0.5)
    source = _source_at(dataset_site)
    mapping = _dataset_mapping(tmp_path / "run", explicit_site)
    result = _run(mapping, tmp_path / "run", _sky(source), monkeypatch)

    location = result.instrument.location
    provenance = result.instrument.provenance
    assert location.source is AntennaFieldSource.EXPLICIT_CONFIG
    block = _location_block(explicit_site)
    assert location.longitude_deg == pytest.approx(block["longitude_deg"], abs=1e-12)
    assert location.latitude_deg == pytest.approx(block["latitude_deg"], abs=1e-12)
    assert location.height_m == pytest.approx(block["height_m"], abs=1e-6)
    np.testing.assert_allclose(
        location.itrs_xyz_m, _xyz(explicit_site), rtol=0, atol=1e-6
    )
    # Both facts stay in provenance; the separation is the 0.5 m put in here.
    np.testing.assert_allclose(
        provenance.source_location_itrs_xyz_m, _xyz(dataset_site), rtol=0, atol=1e-6
    )
    assert provenance.location_separation_m == pytest.approx(0.5, abs=1e-6)
    # The explicit site is also the ENU origin of the antennas: their
    # positions are the file's absolute ECEF taken about it.  The 0.5 m move
    # rotates the local frame by 0.5 / 6.4e6 = 8e-8 rad, which moves the
    # 300-400 m baselines by about 3e-5 m (1.5e-5 in V_XX, measured); the
    # oracle with ENU about the dataset site misses by that much.
    solved = np.asarray(result.visibilities)[0, :, 0, 0]
    expected = _point_oracle(source, explicit_site, _enu_about(explicit_site))
    np.testing.assert_allclose(solved, expected, rtol=0, atol=1e-7)
    stale = _point_oracle(source, explicit_site, _enu_about(dataset_site))
    assert np.max(np.abs(stale - expected)) > 1e-6


def test_conflicting_explicit_location_fails_resolution(tmp_path, monkeypatch):
    explicit_site = _offset_east(_site(*DATASET_SITE), 5.0)
    mapping = _dataset_mapping(tmp_path / "run", explicit_site)
    monkeypatch.setattr(
        parallel, "_run_one_loader", lambda *args: _sky(_source_at(explicit_site))
    )
    with iers.conf.set_temp("auto_download", False):
        simulator = Simulator.from_mapping(mapping, base_dir=tmp_path / "run")
        with pytest.raises(
            InstrumentLocationMismatchError, match=r"differ by 5(\.0*)? m"
        ):
            simulator.run(progress=False)
    assert simulator.result is None


def _known_mapping(root: Path, location: EarthLocation | None) -> dict[str, Any]:
    mapping = valid_config_mapping(root)
    mapping["instrument"] = {
        "source": {
            "kind": "known_telescope",
            "name": "HERA",
            "registry_policy": "offline",
        },
        "default_diameter_m": 14.0,
    }
    if location is not None:
        mapping["instrument"]["location"] = _location_block(location)
    return mapping


def _registry_site() -> EarthLocation:
    telescope = pyuvdata.Telescope.from_known_telescopes("HERA")
    return EarthLocation.from_geocentric(*_xyz(telescope.location), unit=u.m)


def test_known_telescope_location_and_explicit_precedence(tmp_path):
    registry = _registry_site()

    alone = resolve_instrument(
        Simulator.from_mapping(
            _known_mapping(tmp_path, None), base_dir=tmp_path
        ).config.instrument
    )
    assert alone.location.source is AntennaFieldSource.KNOWN_TELESCOPE
    np.testing.assert_allclose(
        alone.location.itrs_xyz_m, _xyz(registry), rtol=0, atol=1e-6
    )

    near = _offset_east(registry, 0.4)
    matched = resolve_instrument(
        Simulator.from_mapping(
            _known_mapping(tmp_path, near), base_dir=tmp_path
        ).config.instrument
    )
    assert matched.location.source is AntennaFieldSource.EXPLICIT_CONFIG
    np.testing.assert_allclose(
        matched.location.itrs_xyz_m, _xyz(near), rtol=0, atol=1e-6
    )
    assert matched.provenance.location_separation_m == pytest.approx(0.4, abs=1e-6)

    far = _offset_east(registry, 3.0)
    with pytest.raises(InstrumentLocationMismatchError):
        resolve_instrument(
            Simulator.from_mapping(
                _known_mapping(tmp_path, far), base_dir=tmp_path
            ).config.instrument
        )
