"""The ``rime`` solver runs under one pinned, offline, provenance-recorded IERS table.

Before this was fixed the direct-sum solvers used whatever Earth-orientation
table astropy found or downloaded: ``execution.offline`` never reached astropy,
dates past the locked ``astropy-iers-data`` predictions crashed inside the solve
with astropy's ``IERS_Auto`` staleness error (or downloaded a new table), and a
different ambient table changed the visibilities without changing anything the
result recorded.

Every oracle here is independent of the code under test: the packaged table is
opened directly from ``astropy_iers_data`` with astropy's own ``IERS_A`` reader,
its digest is ``hashlib`` over the packaged bytes, and the geometric phase is
recomputed from astropy's ``ICRS -> AltAz`` transform and the documented
``K = exp(-2 pi i b.s / lambda)`` convention.
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib.metadata
import importlib.resources
import json
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import astropy.units as u
import h5py
import numpy as np
import pytest
from astropy.coordinates import AltAz, EarthLocation, SkyCoord
from astropy.time import Time
from astropy.utils import iers

from radiosim.api import Simulator
from radiosim.core.time_grid import build_observation_time_grid
from radiosim.io.config_resolution import ConfigSemanticError
from radiosim.io.result_format import ResultFormat
from tests.fixtures.configs import hybrid_config_mapping, valid_config_mapping
from tests.support.uvfits_choices import uvfits_choices_for

PACKAGED_RESOURCE = "data/finals2000A.all"
#: The ERA rate, d(ERA)/d(UT1) = 2 pi * 1.00273781191135448 turns per UT1 day
#: (IAU 2000 Resolution B1.8).
EARTH_ROTATION_RAD_PER_UT1_SECOND = 2.0 * np.pi * 1.00273781191135448 / 86400.0
SPEED_OF_LIGHT_M_PER_S = 299_792_458.0

#: The fixture site of ``valid_config_mapping``.
SITE_LONGITUDE_DEG = 21.4283
SITE_LATITUDE_DEG = -30.72152
SITE_HEIGHT_M = 1051.69


def _packaged_path() -> str:
    return str(importlib.resources.files("astropy_iers_data") / PACKAGED_RESOURCE)


def _packaged_table() -> iers.IERS_A:
    """Open the packaged table directly, never through RadioSim."""
    return iers.IERS_A.open(_packaged_path())


def _packaged_digest() -> str:
    """SHA-256 of the packaged table's bytes, computed without RadioSim."""
    return hashlib.sha256(Path(_packaged_path()).read_bytes()).hexdigest()


def _same_rows(table: Any, reference: Any) -> bool:
    """Whether two IERS tables hold identical MJD, UT1-UTC and polar motion."""
    return all(
        np.array_equal(np.asarray(table[name]), np.asarray(reference[name]))
        for name in ("MJD", "UT1_UTC", "PM_x", "PM_y")
    )


def _perturbed_table(*, ut1_seconds: float, pm_arcsec: float = 0.0) -> iers.IERS_A:
    table = _packaged_table().copy(copy_data=True)
    table["UT1_UTC"] += ut1_seconds * u.s
    if pm_arcsec:
        table["PM_x"] += pm_arcsec * u.arcsec
        table["PM_y"] += pm_arcsec * u.arcsec
    return table


@contextmanager
def _ambient(table: Any, *, auto_download: bool, degraded: str) -> Iterator[None]:
    """Set the caller's ambient astropy IERS state, as a user's session might."""
    with (
        iers.conf.set_temp("auto_download", auto_download),
        iers.conf.set_temp("iers_degraded_accuracy", degraded),
        iers.earth_orientation_table.set(table),
    ):
        yield


def _ambient_state() -> tuple[Any, bool, str]:
    return (
        iers.earth_orientation_table.get(),
        bool(iers.conf.auto_download),
        str(iers.conf.iers_degraded_accuracy),
    )


def _run_hybrid(tmp_path: Path, component: str = "hybrid"):
    directory = tmp_path / component
    directory.mkdir(parents=True, exist_ok=True)
    simulator = Simulator.from_mapping(
        hybrid_config_mapping(directory, component=component), base_dir=directory
    )
    return simulator, simulator.run(progress=False)


# ---------------------------------------------------------------------------
# (a) No download, even when the ambient astropy configuration allows one
# ---------------------------------------------------------------------------


@pytest.fixture
def network_blocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[list[str]]:
    """Ambient ``auto_download=True`` with every download path refusing.

    The astropy download cache is an empty temporary directory, so a cached
    table cannot mask an attempt, and ``IERS_Auto`` starts from no table, as in
    a fresh session.  Astropy's once-per-process leap-second check is reset as
    well, because it is the other place a first UTC conversion can download.
    """
    import astropy.time.core as time_core
    import astropy.utils.data as data_module
    import astropy.utils.iers.iers as iers_impl
    from astropy.config.paths import set_temp_cache

    attempts: list[str] = []

    def refuse(*args: Any, **kwargs: Any) -> Any:
        attempts.append(repr(args[:1]))
        raise OSError("network access is blocked in this test")

    monkeypatch.setattr(data_module, "download_file", refuse)
    monkeypatch.setattr(iers_impl, "download_file", refuse)
    monkeypatch.setattr(urllib.request, "urlopen", refuse)
    monkeypatch.setattr(iers.IERS_Auto, "iers_table", None)
    monkeypatch.setattr(iers.earth_orientation_table, "_value", None)
    monkeypatch.setattr(
        time_core, "_LEAP_SECONDS_CHECK", time_core._LeapSecondsCheck.NOT_STARTED
    )
    cache = tmp_path / "empty-astropy-cache"
    cache.mkdir()
    with (
        set_temp_cache(cache),
        iers.conf.set_temp("auto_download", True),
        iers.conf.set_temp("iers_degraded_accuracy", "error"),
    ):
        yield attempts


@pytest.mark.parametrize("component", ["point", "healpix", "hybrid"])
def test_public_run_never_downloads_with_ambient_auto_download(
    tmp_path: Path, network_blocked: list[str], component: str
) -> None:
    simulator, result = _run_hybrid(tmp_path, component)

    assert network_blocked == []
    assert np.all(np.isfinite(result.visibilities))
    assert np.any(result.visibilities != 0)
    assert result.solver.iers_table_sha256 == _packaged_digest()
    # The ambient configuration the run found is the one it leaves.
    assert iers.conf.auto_download is True
    assert simulator.result is result


def test_standard_exports_reads_and_dataset_instruments_never_download(
    tmp_path: Path, network_blocked: list[str]
) -> None:
    """pyuvdata's LST work in export, read-back and dataset loading stays offline.

    Writing UVFITS / Measurement Set (whose writers and read-back verification
    let pyuvdata recompute LSTs), reading them back, and resolving an
    instrument from the written dataset all used astropy's ambient
    ``IERS_Auto`` table and downloaded ``finals2000A.all``.
    """
    pytest.importorskip("casacore")
    from radiosim.io.measurement_set import read_measurement_set
    from radiosim.io.uvfits import read_uvfits

    simulator, _ = _run_hybrid(tmp_path, "point")
    uvfits_path = simulator.save(
        tmp_path / "result.uvfits",
        format=ResultFormat.UVFITS,
        **uvfits_choices_for(simulator.result),
    )
    ms_path = simulator.save(
        tmp_path / "result.ms",
        format=ResultFormat.MS,
        export_pol_convention="sum",
        export_feed_label_order="x_east",
    )
    assert network_blocked == []

    loaded_uvfits = read_uvfits(uvfits_path)
    loaded_ms = read_measurement_set(ms_path)
    assert loaded_uvfits.visibilities.shape == loaded_ms.visibilities.shape
    assert network_blocked == []

    dataset_dir = tmp_path / "dataset-instrument"
    dataset_dir.mkdir()
    mapping = valid_config_mapping(dataset_dir)
    mapping["instrument"]["source"] = {
        "kind": "layout_file",
        "path": str(uvfits_path),
        "format": "uvfits",
        "telescope_name": "Tier1ATestArray",
    }
    dataset_simulator = Simulator.from_mapping(mapping, base_dir=dataset_dir)
    dataset_simulator.setup()
    assert network_blocked == []
    assert iers.conf.auto_download is True


# ---------------------------------------------------------------------------
# (b) Out-of-coverage times fail closed, typed and actionable
# ---------------------------------------------------------------------------


def _assert_actionable(message: str) -> None:
    table = _packaged_table()
    last_row = Time(float(table["MJD"][-1].value), format="mjd", scale="utc")
    last_covered = (last_row - 1.0 * u.day).utc.isot[:10]
    version = importlib.metadata.version("astropy-iers-data")
    assert last_covered in message
    assert version in message
    assert "astropy-iers-data" in message
    assert "pixi update astropy-iers-data" in message
    assert "never downloads" in message


# 1970 is also before the exact grid's 1972 limit and 1972-06 is not; both precede
# the table, so both must be reported as coverage.
@pytest.mark.parametrize(
    "start_time",
    ["2100-01-01T00:00:00", "1970-06-01T00:00:00", "1972-06-01T00:00:00"],
)
def test_out_of_coverage_config_is_rejected_before_any_solver_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, start_time: str
) -> None:
    from radiosim.core import hybrid

    def forbidden(**kwargs: Any) -> Any:
        raise AssertionError("the solver must not run")

    monkeypatch.setattr(hybrid, "solve_sky", forbidden)
    mapping = valid_config_mapping(
        tmp_path,
        obs_time={
            "start_time": start_time,
            "duration_seconds": 2.0,
            "time_step_seconds": 1.0,
            "exposure_rule": "full_cadence",
        },
    )
    with pytest.raises(ConfigSemanticError) as raised:
        Simulator.from_mapping(mapping, base_dir=tmp_path).run(progress=False)

    issues = raised.value.issues
    assert [issue.code for issue in issues] == ["iers_range"]
    assert issues[0].path == "obs_time.start_time"
    _assert_actionable(issues[0].message)


def test_solver_entry_guard_rejects_an_out_of_coverage_grid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A programmatic request with an uncovered grid fails before any component."""
    from radiosim.core import hybrid
    from radiosim.core.iers import IersCoverageError
    from radiosim.core.visibility import calculate_visibility
    from radiosim.core.visibility_healpix import calculate_visibility_healpix
    from radiosim.simulator import get_simulator

    simulator = Simulator.from_mapping(
        hybrid_config_mapping(tmp_path), base_dir=tmp_path
    )
    simulator.setup()
    far_future = build_observation_time_grid(
        start_time="2100-01-01T00:00:00",
        duration_seconds=2.0,
        cadence_seconds=1.0,
        exposure_rule="full_cadence",
    )
    request = dataclasses.replace(simulator.build_solve_request(), time_grid=far_future)
    calls: list[str] = []

    def sentinel(**kwargs: Any) -> Any:
        calls.append("solve_sky")
        raise AssertionError("the solver must not run")

    monkeypatch.setattr(hybrid, "solve_sky", sentinel)
    with pytest.raises(IersCoverageError) as raised:
        get_simulator("rime").solve(request)
    assert calls == []
    assert raised.value.code == "iers_range"
    _assert_actionable(str(raised.value))

    common: dict[str, Any] = {
        "instrument": request.instrument,
        "beam_system": request.beam_system,
        "location": request.location,
        "time_grid": far_future,
        "frequencies": request.frequencies,
        "backend": request.backend,
        "receptors": request.receptors,
    }
    with pytest.raises(IersCoverageError):
        calculate_visibility(source_arrays=request.source_arrays, **common)
    with pytest.raises(IersCoverageError):
        calculate_visibility_healpix(
            sky_model=request.sky_model,
            **common,
            pixel_measure="catalogue_flux",
        )


# ---------------------------------------------------------------------------
# (c) The ambient astropy IERS state cannot change the science
# ---------------------------------------------------------------------------


def test_ambient_iers_state_does_not_change_visibilities_or_fingerprint(
    tmp_path: Path,
) -> None:
    _, reference = _run_hybrid(tmp_path / "reference")
    perturbed = _perturbed_table(ut1_seconds=0.1, pm_arcsec=0.1)
    with _ambient(perturbed, auto_download=False, degraded="warn"):
        _, ambient = _run_hybrid(tmp_path / "perturbed")

    assert ambient.visibilities.tobytes() == reference.visibilities.tobytes()
    assert ambient.scientific_sha256 == reference.scientific_sha256
    assert ambient.solver.iers_table_sha256 == reference.solver.iers_table_sha256


# ---------------------------------------------------------------------------
# (d) The table identity is recorded, in the result and in both outputs
# ---------------------------------------------------------------------------


def _find_rime_solver_record(tree: Any) -> dict[str, Any] | None:
    if isinstance(tree, dict):
        if tree.get("solver") == "rime" and "iers_table_sha256" in tree:
            return tree
        for value in tree.values():
            found = _find_rime_solver_record(value)
            if found is not None:
                return found
    elif isinstance(tree, list):
        for value in tree:
            found = _find_rime_solver_record(value)
            if found is not None:
                return found
    return None


def test_result_hdf5_and_summary_record_the_installed_table(tmp_path: Path) -> None:
    from radiosim.core.iers import installed_iers
    from radiosim.core.mmode.frame import build_frozen_frame
    from radiosim.io.hdf5 import load_result_hdf5

    packaged_digest = _packaged_digest()
    version = importlib.metadata.version("astropy-iers-data")
    simulator, result = _run_hybrid(tmp_path)

    assert installed_iers().table_sha256 == packaged_digest
    assert result.solver.iers_table_sha256 == packaged_digest
    assert result.solver.iers_package_version == version
    snapshot = result.solver.to_snapshot()
    assert snapshot["iers_table_sha256"] == packaged_digest
    assert snapshot["iers_package_version"] == version

    hdf5_path = simulator.save(tmp_path / "result.h5")
    with h5py.File(hdf5_path, "r") as handle:
        raw = handle["provenance/solver_json"][()]
    stored = json.loads(raw.decode("utf-8") if isinstance(raw, bytes) else str(raw))
    assert stored["iers_table_sha256"] == packaged_digest
    assert stored["iers_package_version"] == version
    loaded = load_result_hdf5(hdf5_path)
    assert loaded.solver.iers_table_sha256 == packaged_digest
    assert loaded.scientific_sha256 == result.scientific_sha256

    summary_path = simulator.save(
        tmp_path / "result.summary.json", format=ResultFormat.SUMMARY_JSON
    )
    summary = json.loads(Path(summary_path).read_text(encoding="utf-8"))
    record = _find_rime_solver_record(summary)
    assert record is not None
    assert record["iers_table_sha256"] == packaged_digest
    assert record["iers_package_version"] == version

    # The m-mode solver records its frame's table digest; for one
    # installation that is the same table.
    frame = build_frozen_frame(
        start_time="2025-01-01T00:00:00",
        longitude_deg=SITE_LONGITUDE_DEG,
        latitude_deg=SITE_LATITUDE_DEG,
        height_m=SITE_HEIGHT_M,
    )
    assert frame.iers_table_sha256 == result.solver.iers_table_sha256


def test_the_table_digest_is_scientific_and_the_version_is_provenance(
    tmp_path: Path,
) -> None:
    """Changing the digest changes ``scientific_sha256``; the version does not."""
    from radiosim.core import result as result_module

    _, result = _run_hybrid(tmp_path)
    snapshot = dict(result.solver.to_snapshot())
    science = result_module._scientific_solver_projection(snapshot)
    assert "iers_table_sha256" in science
    assert "iers_package_version" not in science
    assert result_module._solver_provenance_projection(snapshot) == {
        "iers_package_version": snapshot["iers_package_version"]
    }


# ---------------------------------------------------------------------------
# (e) Physics oracle: the K phase follows the packaged table, not an ambient one
# ---------------------------------------------------------------------------


def _long_baseline_mapping(tmp_path: Path) -> dict[str, Any]:
    layout = tmp_path / "long-baseline.txt"
    layout.write_text(
        "Name Number BeamID E N U Diameter\n"
        "ANT0 0 0 0.0 0.0 0.0 14.0\n"
        "ANT1 1 0 300.0 0.0 0.0 14.0\n",
        encoding="utf-8",
    )
    mapping = valid_config_mapping(
        tmp_path,
        obs_time={
            "start_time": "2025-01-01T00:00:00",
            "duration_seconds": 1.0,
            "time_step_seconds": 1.0,
            "exposure_rule": "full_cadence",
        },
        frequency={
            "mode": "explicit",
            "channel_frequencies_hz": [200e6],
            "channel_widths_hz": [1e6],
        },
    )
    mapping["instrument"]["source"]["path"] = str(layout)
    return mapping


def _oracle_phase(
    *,
    table: Any,
    ra_deg: float,
    dec_deg: float,
    jd: tuple[float, float],
    baseline_enu_m: np.ndarray,
    frequency_hz: float,
) -> float:
    """``-2 pi b.s / lambda`` from astropy's AltAz under an explicit table."""
    location = EarthLocation.from_geodetic(
        lon=SITE_LONGITUDE_DEG * u.deg,
        lat=SITE_LATITUDE_DEG * u.deg,
        height=SITE_HEIGHT_M * u.m,
    )
    obstime = Time(jd[0], jd[1], format="jd", scale="utc")
    with (
        iers.conf.set_temp("auto_download", False),
        iers.conf.set_temp("iers_degraded_accuracy", "error"),
        iers.earth_orientation_table.set(table),
    ):
        altaz = SkyCoord(
            ra=ra_deg * u.deg, dec=dec_deg * u.deg, frame="icrs"
        ).transform_to(AltAz(obstime=obstime, location=location))
        alt = float(altaz.alt.rad)
        az = float(altaz.az.rad)
    direction = np.array(
        [np.cos(alt) * np.sin(az), np.cos(alt) * np.cos(az), np.sin(alt) - 1.0]
    )
    wavelength = SPEED_OF_LIGHT_M_PER_S / frequency_hz
    return float(-2.0 * np.pi * np.dot(baseline_enu_m, direction) / wavelength)


def _wrapped(angle: float) -> float:
    return float(np.angle(np.exp(1j * angle)))


def test_geometric_phase_matches_an_astropy_oracle_under_the_packaged_table(
    tmp_path: Path,
) -> None:
    from radiosim.core.precision import PrecisionConfig
    from radiosim.core.sky.operations.factories import create_from_arrays
    from radiosim.simulator import get_simulator

    simulator = Simulator.from_mapping(
        _long_baseline_mapping(tmp_path), base_dir=tmp_path
    )
    simulator.setup()
    base = simulator.build_solve_request()
    frequency = float(base.frequencies[0])
    jd = (float(base.time_grid.utc_jd1[0]), float(base.time_grid.utc_jd2[0]))

    # One unpolarized source two degrees from zenith, inside the main lobe.
    location = EarthLocation.from_geodetic(
        lon=SITE_LONGITUDE_DEG * u.deg,
        lat=SITE_LATITUDE_DEG * u.deg,
        height=SITE_HEIGHT_M * u.m,
    )
    obstime = Time(jd[0], jd[1], format="jd", scale="utc")
    with iers.earth_orientation_table.set(_packaged_table()):
        icrs = SkyCoord(
            alt=88.0 * u.deg,
            az=60.0 * u.deg,
            frame=AltAz(obstime=obstime, location=location),
        ).icrs
    ra_deg = float(icrs.ra.deg)
    dec_deg = float(icrs.dec.deg)
    sky = create_from_arrays(
        ra_rad=np.array([np.deg2rad(ra_deg)]),
        dec_rad=np.array([np.deg2rad(dec_deg)]),
        flux=np.array([1.0]),
        spectral_index=np.array([0.0]),
        ref_freq=np.array([frequency]),
        precision=PrecisionConfig.double(),
    )
    request = dataclasses.replace(
        base, sky_model=sky, source_arrays=sky.as_point_source_arrays()
    )
    pairs = list(request.instrument.selected_pairs)
    index = pairs.index((0, 1))
    baseline = np.asarray(request.instrument.baseline_vectors_enu_m[index])
    np.testing.assert_array_equal(baseline, [300.0, 0.0, 0.0])

    # The ambient table is deliberately wrong by 0.1 s of UT1.
    perturbed = _perturbed_table(ut1_seconds=0.1)
    with _ambient(perturbed, auto_download=False, degraded="warn"):
        cube = np.asarray(get_simulator("rime").solve(request).receptor_visibilities)
    rime_phase = float(np.angle(cube[0, index, 0, 0, 0]))

    common: dict[str, Any] = {
        "ra_deg": ra_deg,
        "dec_deg": dec_deg,
        "jd": jd,
        "baseline_enu_m": baseline,
        "frequency_hz": frequency,
    }
    pinned = _oracle_phase(table=_packaged_table(), **common)
    shifted = _oracle_phase(table=perturbed, **common)

    assert abs(_wrapped(rime_phase - pinned)) <= 1e-9

    # A UT1 that is later by dt rotates the hour angle by omega dt, moving the
    # source's east cosine by -cos(dec) cos(H) omega dt, so the K phase
    # -2 pi B l / lambda of an east baseline B moves by
    # +2 pi (B / lambda) cos(dec) cos(H) omega dt.
    lst = obstime.sidereal_time("apparent", longitude=SITE_LONGITUDE_DEG * u.deg)
    hour_angle = float(lst.rad) - np.deg2rad(ra_deg)
    expected = (
        2.0
        * np.pi
        * (300.0 * frequency / SPEED_OF_LIGHT_M_PER_S)
        * np.cos(np.deg2rad(dec_deg))
        * np.cos(hour_angle)
        * EARTH_ROTATION_RAD_PER_UT1_SECOND
        * 0.1
    )
    observed = _wrapped(shifted - pinned)
    assert expected > 5e-3
    assert observed == pytest.approx(expected, rel=2e-2)
    assert abs(_wrapped(rime_phase - shifted)) == pytest.approx(expected, rel=2e-2)


# ---------------------------------------------------------------------------
# (f) The ambient configuration is pinned during a run and restored after it
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("raises", [False, True])
def test_ambient_iers_state_is_pinned_during_and_restored_after(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, raises: bool
) -> None:
    import radiosim.core.host_horizontal as host_horizontal

    observed: list[tuple[Any, bool, str]] = []
    batched: list[bool] = []
    original = host_horizontal.horizontal_angles

    class _Injected(RuntimeError):
        pass

    def spy(coords: Any, obstime: Any, location: Any) -> Any:
        # The one astropy ICRS -> AltAz call of the solvers; a (steps, 1)
        # obstime is the solver's own several-step path (HostHorizontalRange).
        observed.append(_ambient_state())
        batched.append(np.ndim(obstime) == 2)
        if raises:
            raise _Injected("injected solver failure")
        return original(coords, obstime, location)

    monkeypatch.setattr(host_horizontal, "horizontal_angles", spy)
    ambient_table = _perturbed_table(ut1_seconds=0.1)
    packaged = _packaged_table()
    with _ambient(ambient_table, auto_download=True, degraded="warn"):
        before = _ambient_state()
        if raises:
            with pytest.raises(_Injected):
                _run_hybrid(tmp_path, "point")
        else:
            _run_hybrid(tmp_path, "point")
        after = _ambient_state()

    assert observed
    assert any(batched)
    for table, auto_download, degraded in observed:
        # The solver saw the packaged rows, not the caller's perturbed table.
        assert table is not ambient_table
        assert _same_rows(table, packaged)
        assert auto_download is False
        assert degraded == "error"
    assert after[0] is ambient_table
    assert after[1:] == (True, "warn")
    assert after[0] is before[0] and after[1:] == before[1:]


def test_ambient_state_is_restored_after_a_coverage_rejection(tmp_path: Path) -> None:
    from radiosim.core.iers import IersCoverageError
    from radiosim.simulator import get_simulator

    simulator = Simulator.from_mapping(
        hybrid_config_mapping(tmp_path, component="point"), base_dir=tmp_path
    )
    simulator.setup()
    request = dataclasses.replace(
        simulator.build_solve_request(),
        time_grid=build_observation_time_grid(
            start_time="2100-01-01T00:00:00",
            duration_seconds=2.0,
            cadence_seconds=1.0,
            exposure_rule="full_cadence",
        ),
    )
    ambient_table = _perturbed_table(ut1_seconds=0.1)
    with _ambient(ambient_table, auto_download=True, degraded="ignore"):
        with pytest.raises(IersCoverageError):
            get_simulator("rime").solve(request)
        after = _ambient_state()
    assert after[0] is ambient_table
    assert after[1:] == (True, "ignore")


# ---------------------------------------------------------------------------
# The standard-format projection uses the same table
# ---------------------------------------------------------------------------


def test_standard_projection_ignores_the_ambient_iers_table(tmp_path: Path) -> None:
    """pyuvdata's LSTs and phasing follow the pinned table, not an ambient one."""
    from radiosim.io.standard_visibility import project_simulation_result

    _, result = _run_hybrid(tmp_path, "point")
    reference = project_simulation_result(
        result, format="uvfits", **uvfits_choices_for(result)
    ).uvdata
    with _ambient(
        _perturbed_table(ut1_seconds=0.1, pm_arcsec=0.1),
        auto_download=True,
        degraded="warn",
    ):
        ambient = project_simulation_result(
            result, format="uvfits", **uvfits_choices_for(result)
        ).uvdata

    assert np.array_equal(ambient.lst_array, reference.lst_array)
    assert np.array_equal(ambient.uvw_array, reference.uvw_array)
    assert np.array_equal(ambient.data_array, reference.data_array)


@pytest.mark.parametrize("solver", ["point", "healpix"])
def test_public_solver_functions_pin_the_table_when_called_directly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, solver: str
) -> None:
    """``calculate_visibility*`` pin the table without ``RIMESimulator.solve``.

    The public solver functions are importable on their own, so each carries its
    own pin rather than relying on the strategy that normally wraps it.
    """
    import radiosim.core.host_horizontal as host_horizontal
    import radiosim.core.visibility as point_visibility
    import radiosim.core.visibility_healpix as healpix_visibility
    from radiosim.backends import get_backend
    from tests.unit.test_core.test_beam_solver_integration import (
        FREQUENCIES,
        LOCATION,
        TIME_GRID,
        _solver_components,
    )
    from tests.unit.test_core.test_perf001_source_bucketing import (
        _three_source_arrays,
        _ThreePixelHealpix,
    )

    simulator, instrument, beam_system = _solver_components(
        tmp_path, {"mode": "analytic"}
    )
    observed: list[tuple[Any, bool, str]] = []
    batched: list[bool] = []
    original = host_horizontal.horizontal_angles

    def spy(coords: Any, obstime: Any, location: Any) -> Any:
        observed.append(_ambient_state())
        batched.append(np.ndim(obstime) == 2)
        return original(coords, obstime, location)

    monkeypatch.setattr(host_horizontal, "horizontal_angles", spy)
    common: dict[str, Any] = {
        "instrument": instrument,
        "beam_system": beam_system,
        "location": LOCATION,
        "time_grid": TIME_GRID,
        "frequencies": FREQUENCIES,
        "backend": get_backend("numpy"),
        "receptors": simulator.receptors,
    }
    ambient_table = _perturbed_table(ut1_seconds=0.1)
    with _ambient(ambient_table, auto_download=True, degraded="warn"):
        if solver == "point":
            point_visibility.calculate_visibility(
                source_arrays=_three_source_arrays(),
                gaussian_source_model="flat_envelope",
                **common,
            )
        else:
            healpix_sky = dataclasses.make_dataclass(
                "_Sky",
                [
                    "healpix",
                    "has_polarized_healpix_maps",
                    "brightness_conversion",
                    "polarization_brightness_conversion",
                    "coherent_brightness_conversion",
                    "model_name",
                ],
            )(
                _ThreePixelHealpix(),
                False,
                "rayleigh-jeans",
                "rayleigh-jeans",
                False,
                "iers-direct-call",
            )
            healpix_visibility.calculate_visibility_healpix(
                sky_model=healpix_sky,
                **common,
                pixel_measure="catalogue_flux",
            )
        after = _ambient_state()

    assert observed
    # Every transform the direct call made was the solver's several-step one.
    assert all(batched)
    packaged = _packaged_table()
    for table, auto_download, degraded in observed:
        assert table is not ambient_table
        assert _same_rows(table, packaged)
        assert auto_download is False
        assert degraded == "error"
    assert after[0] is ambient_table
    assert after[1:] == (True, "warn")
