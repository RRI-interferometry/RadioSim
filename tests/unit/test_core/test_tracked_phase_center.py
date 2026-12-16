"""The tracked (fixed RA/Dec) phase centre in both direct-sum solvers.

Every expectation here is written from first principles in this module, never
from a second call of the code under test:

* oracle (a): a source exactly at the tracked centre has ``s - s0 = 0`` and so a
  real, time-constant visibility equal to its flux on every baseline (unit
  beam, ``Tr(B) = I``);
* oracle (c): the tracked cube equals the zenith-drift cube times the analytic
  per-baseline rotation ``exp(+2 pi i (b.s0 - b_up) / lambda)``, with ``s0``
  computed here from Astropy, for any sky -- the rotation has no source index;
* ``Q``: the residual fringe rate is checked against a central finite
  difference of ``b.(s - s0)`` taken from Astropy directions;
* backend parity at the tolerances of ``tests/unit/test_jones/test_backend_parity.py``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import FK5, ICRS, AltAz, EarthLocation, SkyCoord
from astropy.time import Time
from pydantic import ValidationError

from radiosim import Simulator
from radiosim.core.beam import BeamSystem
from radiosim.core.iers import pinned_earth_orientation
from radiosim.core.phase_center import PhaseCenter, TrackedPhaseCenter
from radiosim.core.precision import PrecisionConfig
from radiosim.core.result import InvalidPhaseCenterError
from radiosim.core.sky import create_from_arrays
from radiosim.core.sky.operations import parallel
from radiosim.io.config import VisibilityConfig
from radiosim.io.config_resolution import ConfigSemanticError
from tests.fixtures.configs import (
    backend_execution,
    valid_config_mapping,
    visibility_section,
)

SPEED_OF_LIGHT_M_PER_S = 299_792_458.0
FLOAT64_EPS = float(np.finfo(np.float64).eps)
LOCATION = EarthLocation.from_geodetic(
    21.4283 * u.deg, -30.72152 * u.deg, 1051.69 * u.m
)
#: Non-coplanar layout: every cross baseline has a nonzero Up component.
LAYOUT = (
    "Name Number BeamID E N U Diameter\n"
    "A0 0 0 0 0 0 14\n"
    "A1 1 0 400 0 3 14\n"
    "A2 2 0 -200 700 40 14\n"
    "A3 3 0 120 -90 -5 14\n"
)
CENTRE_RA_RAD = float(np.deg2rad(30.0))
CENTRE_DEC_RAD = float(np.deg2rad(-35.0))
FREQUENCIES_HZ = (120e6, 150e6)


def _tracked_block(frame: str = "icrs", **overrides: Any) -> dict[str, Any]:
    block: dict[str, Any] = {
        "kind": "tracked",
        "frame": frame,
        "ra_deg": float(np.rad2deg(CENTRE_RA_RAD)),
        "dec_deg": float(np.rad2deg(CENTRE_DEC_RAD)),
        "name": "FIELD",
    }
    if frame == "fk5":
        block["equinox"] = "J2000.0"
    block.update(overrides)
    return block


@pytest.fixture
def unit_beam(monkeypatch):
    monkeypatch.setattr(
        BeamSystem,
        "evaluate_jones",
        lambda self, antenna, **kw: np.broadcast_to(
            np.eye(2), (len(kw["altitude_rad"]), 2, 2)
        ),
    )


def _mapping(
    root: Path,
    *,
    phase_center: dict[str, Any] | None,
    backend: str = "numpy",
    jones: dict[str, Any] | None = None,
    sky_sources: list[dict[str, Any]] | None = None,
    representation: str | None = None,
) -> dict[str, Any]:
    root.mkdir(parents=True, exist_ok=True)
    mapping = valid_config_mapping(
        root,
        frequency={
            "mode": "explicit",
            "channel_frequencies_hz": list(FREQUENCIES_HZ),
            "channel_widths_hz": [1e5, 1e5],
        },
        execution={
            **backend_execution(backend),
            "sky_loading": {"executor": "thread", "max_workers": 1},
        },
        obs_time={
            "start_time": "2025-01-01T00:00:00",
            "duration_seconds": 3600,
            "time_step_seconds": 600,
            "exposure_rule": "full_cadence",
        },
        **({} if sky_sources is None else {"sky_sources": sky_sources}),
    )
    mapping.setdefault("receptors", {})["frame"] = "celestial"
    Path(mapping["instrument"]["source"]["path"]).write_text(LAYOUT)
    visibility: dict[str, Any] = {}
    if phase_center is not None:
        visibility["phase_center"] = phase_center
    if representation is not None:
        visibility.update(visibility_section(representation))
    if visibility:
        mapping["visibility"] = visibility
    if jones is not None:
        mapping["jones"] = jones
    return mapping


def _point_run(
    root: Path,
    monkeypatch,
    *,
    ra_rad,
    dec_rad,
    flux,
    phase_center: dict[str, Any] | None,
    backend: str = "numpy",
    jones: dict[str, Any] | None = None,
):
    sky = create_from_arrays(
        np.atleast_1d(np.asarray(ra_rad, dtype=np.float64)),
        np.atleast_1d(np.asarray(dec_rad, dtype=np.float64)),
        np.atleast_1d(np.asarray(flux, dtype=np.float64)),
        spectral_index=np.zeros(np.size(flux)),
        reference_frequency=120e6,
        precision=PrecisionConfig.double(),
    )
    monkeypatch.setattr(parallel, "_run_one_loader", lambda *args: sky)
    mapping = _mapping(root, phase_center=phase_center, backend=backend, jones=jones)
    return Simulator.from_mapping(mapping, base_dir=root).run(progress=False)


def _healpix_run(root: Path, *, phase_center, backend: str = "numpy"):
    sources = [
        {
            "kind": "test_sources",
            "representation": "healpix_map",
            "nside": 4,
            "num_sources": 30,
            "distribution": "random",
            "seed": 11,
            "dec_deg": -35.0,
            "dec_range_deg": 25.0,
        }
    ]
    mapping = _mapping(
        root,
        phase_center=phase_center,
        backend=backend,
        sky_sources=sources,
        representation="healpix_map",
    )
    return Simulator.from_mapping(mapping, base_dir=root).run(progress=False)


def _astropy_enu(coordinate: SkyCoord, times: Time) -> np.ndarray:
    altaz = coordinate.transform_to(AltAz(obstime=times, location=LOCATION))
    alt = np.atleast_1d(altaz.alt.rad)
    az = np.atleast_1d(altaz.az.rad)
    return np.stack(
        [np.cos(alt) * np.sin(az), np.cos(alt) * np.cos(az), np.sin(alt)], axis=-1
    )


def _times(result) -> Time:
    return Time(
        result.time_grid.utc_jd1, result.time_grid.utc_jd2, format="jd", scale="utc"
    )


def _baselines(result) -> np.ndarray:
    return np.asarray([b.vector_enu_m for b in result.selection.baselines])


def _rephase_drift(drift, centre: SkyCoord) -> np.ndarray:
    """Multiply a zenith-drift cube by the analytic tracked rotation."""
    with pinned_earth_orientation():
        s0 = _astropy_enu(centre, _times(drift))
    vectors = _baselines(drift)
    argument_m = (vectors @ s0.T).T - vectors[:, 2][np.newaxis, :]
    frequencies = np.asarray(drift.frequencies_hz)
    rotation = np.exp(
        2j
        * np.pi
        * argument_m[:, :, np.newaxis]
        * frequencies[np.newaxis, np.newaxis, :]
        / SPEED_OF_LIGHT_M_PER_S
    )
    return np.asarray(drift.visibilities) * rotation[..., np.newaxis]


def _rounding_bound(result, total_flux: float) -> float:
    """Float64 bound for phases whose arguments reach ``|b|/lambda`` cycles."""
    cycles = (
        np.max(np.linalg.norm(_baselines(result), axis=1))
        * max(FREQUENCIES_HZ)
        / SPEED_OF_LIGHT_M_PER_S
    )
    return 16.0 * FLOAT64_EPS * 2.0 * np.pi * float(cycles) * total_flux


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


def test_an_absent_block_dumps_exactly_as_before() -> None:
    dumped = VisibilityConfig().model_dump(mode="json")
    assert "phase_center" not in dumped
    assert dumped == {
        "sky_representation": "point_sources",
        "allow_lossy_point_materialization": False,
        "allow_lossy_point_rasterization": False,
    }


@pytest.mark.parametrize(
    ("block", "message"),
    [
        ({"kind": "tracked", "ra_deg": 1.0, "dec_deg": 2.0, "name": "F"}, "frame"),
        (
            {
                "kind": "tracked",
                "frame": "fk5",
                "ra_deg": 1.0,
                "dec_deg": 2.0,
                "name": "F",
            },
            "equinox is required",
        ),
        (
            {
                "kind": "tracked",
                "frame": "icrs",
                "equinox": "J2000.0",
                "ra_deg": 1.0,
                "dec_deg": 2.0,
                "name": "F",
            },
            "only valid for frame 'fk5'",
        ),
        ({"kind": "tracked", "frame": "icrs", "dec_deg": 2.0, "name": "F"}, "ra_deg"),
        ({"kind": "tracked", "frame": "icrs", "ra_deg": 1.0, "dec_deg": 2.0}, "name"),
        (
            {
                "kind": "tracked",
                "frame": "gcrs",
                "ra_deg": 1.0,
                "dec_deg": 2.0,
                "name": "F",
            },
            "frame",
        ),
    ],
)
def test_every_convention_field_is_required(block, message) -> None:
    with pytest.raises(ValueError, match=message):
        VisibilityConfig.model_validate({"phase_center": block})


def test_mmode_refuses_a_tracked_centre_at_the_config_stage(tmp_path) -> None:
    mapping = valid_config_mapping(tmp_path)
    mapping["execution"] = {
        "simulator": "mmode",
        "mmode": {
            "convention": "radiosim.mmode-forward.v1",
            "frame_model": "radiosim.frozen-cirs-rigid-era.v2",
            "harmonic_convention": "radiosim.shaw-polarized-harmonics.v2",
            "lmax": 64,
            "mmax": 64,
            "quadrature_nside": 64,
            "working_memory_bytes": 1073741824,
            "deficit_tolerance": "recorded_only",
        },
        "solver": {"workers": 1, "executor": "thread"},
    }
    mapping["obs_time"] = {
        "mode": "full_sidereal",
        "start_time": "2025-01-01T00:00:00",
        "sidereal_samples": 257,
        "integration_fraction": 1.0,
    }
    # The accepted m-mode document resolves without the block ...
    Simulator.from_mapping(mapping, base_dir=tmp_path)
    # ... and is refused, at the config stage, with it.
    mapping["visibility"] = {"phase_center": _tracked_block()}
    with pytest.raises(ConfigSemanticError) as excinfo:
        Simulator.from_mapping(mapping, base_dir=tmp_path)
    issues = list(excinfo.value.issues)
    assert [(issue.path, issue.code) for issue in issues] == [
        ("visibility.phase_center", "mmode_phase_center")
    ]
    assert "not stationary in the m-mode frozen frame" in str(issues[0].hint)
    # An explicit zenith drift is not refused.
    mapping["visibility"] = {"phase_center": {"kind": "zenith_drift"}}
    Simulator.from_mapping(mapping, base_dir=tmp_path)


def test_an_explicit_zenith_drift_block_is_the_absent_block(
    tmp_path, monkeypatch, unit_beam
):
    # Both runs share one folder: provenance binds the resolved input paths.
    root = tmp_path / "run"
    common = {"ra_rad": [0.3, 1.1], "dec_rad": [-0.6, -0.2], "flux": [1.0, 2.0]}
    absent = _point_run(root, monkeypatch, phase_center=None, **common)
    stated = _point_run(
        root, monkeypatch, phase_center={"kind": "zenith_drift"}, **common
    )
    assert type(stated.phase_center) is PhaseCenter
    assert stated.solver.convention == "radiosim.rime-zenith-drift.v1"
    assert stated.scientific_sha256 == absent.scientific_sha256
    assert stated.provenance_sha256 == absent.provenance_sha256
    np.testing.assert_array_equal(stated.visibilities, absent.visibilities)
    # The block is dropped from the dump exactly as an absent one is.
    stated_config = VisibilityConfig.model_validate(
        {"phase_center": {"kind": "zenith_drift"}}
    )
    assert stated_config.phase_center is not None
    assert "phase_center" not in stated_config.model_dump()
    assert stated_config.model_dump() == VisibilityConfig().model_dump()


def test_the_tracked_identity_validates_its_fields() -> None:
    with pytest.raises(InvalidPhaseCenterError):
        TrackedPhaseCenter(frame="fk5", ra_deg=1.0, dec_deg=2.0, name="F")
    with pytest.raises(InvalidPhaseCenterError):
        TrackedPhaseCenter(frame="icrs", ra_deg=360.0, dec_deg=2.0, name="F")
    with pytest.raises(InvalidPhaseCenterError):
        TrackedPhaseCenter(frame="icrs", ra_deg=1.0, dec_deg=2.0, name=" ")
    centre = TrackedPhaseCenter(
        frame="fk5", equinox="J2000", ra_deg=1.0, dec_deg=2.0, name="F"
    )
    assert centre.equinox == "J2000.0"
    assert centre.epoch_year == 2000.0


# ---------------------------------------------------------------------------
# Oracle (a): a source at the centre
# ---------------------------------------------------------------------------


def test_a_source_at_an_icrs_centre_is_real_constant_and_equal_to_its_flux(
    tmp_path, monkeypatch, unit_beam
) -> None:
    flux = 2.5
    result = _point_run(
        tmp_path,
        monkeypatch,
        ra_rad=CENTRE_RA_RAD,
        dec_rad=CENTRE_DEC_RAD,
        flux=flux,
        phase_center=_tracked_block(),
    )
    assert result.solver.convention == "radiosim.rime-tracked-phase-center.v1"
    assert type(result.phase_center) is TrackedPhaseCenter
    visibilities = np.asarray(result.visibilities)
    # The parallel hands carry I/2 each (Tr(B) = I); the cross hands are 0.
    expected = np.array([flux / 2.0, 0.0, 0.0, flux / 2.0])
    # ``s - s0`` is exactly zero, so the phase is exactly 1 on every baseline.
    np.testing.assert_array_equal(
        visibilities, np.broadcast_to(expected, visibilities.shape)
    )


def test_the_same_source_without_tracking_is_not_real(
    tmp_path, monkeypatch, unit_beam
) -> None:
    result = _point_run(
        tmp_path,
        monkeypatch,
        ra_rad=CENTRE_RA_RAD,
        dec_rad=CENTRE_DEC_RAD,
        flux=2.5,
        phase_center=None,
    )
    cross = [i for i, b in enumerate(result.selection.baselines) if b.ant1 != b.ant2]
    assert (
        np.max(np.abs(np.imag(np.asarray(result.visibilities)[:, cross, :, 0]))) > 0.1
    )


def test_a_source_at_an_fk5_centre_is_real_to_rounding(
    tmp_path, monkeypatch, unit_beam
) -> None:
    centre = SkyCoord(
        ra=30.0 * u.deg, dec=-35.0 * u.deg, frame=FK5(equinox=Time("J2000.0"))
    ).transform_to(ICRS())
    flux = 2.5
    result = _point_run(
        tmp_path,
        monkeypatch,
        ra_rad=float(centre.ra.rad),
        dec_rad=float(centre.dec.rad),
        flux=flux,
        phase_center=_tracked_block("fk5", ra_deg=30.0, dec_deg=-35.0),
    )
    assert result.phase_center.frame == "fk5"
    visibilities = np.asarray(result.visibilities)
    expected = np.broadcast_to(
        np.array([flux / 2.0, 0.0, 0.0, flux / 2.0]), visibilities.shape
    )
    # FK5 -> AltAz and FK5 -> ICRS -> (float rad) -> AltAz differ by rounding.
    np.testing.assert_allclose(visibilities, expected, rtol=0.0, atol=1e-9)


# ---------------------------------------------------------------------------
# Oracle (c): re-phasing identity
# ---------------------------------------------------------------------------


def test_point_tracked_equals_rephased_zenith_drift(
    tmp_path, monkeypatch, unit_beam
) -> None:
    rng = np.random.default_rng(3)
    ra = CENTRE_RA_RAD + rng.normal(0.0, 0.15, 6)
    dec = CENTRE_DEC_RAD + rng.normal(0.0, 0.15, 6)
    flux = rng.uniform(1.0, 5.0, 6)
    common = {"ra_rad": ra, "dec_rad": dec, "flux": flux}
    drift = _point_run(tmp_path / "d", monkeypatch, phase_center=None, **common)
    tracked = _point_run(
        tmp_path / "t", monkeypatch, phase_center=_tracked_block(), **common
    )
    centre = SkyCoord(ra=30.0 * u.deg, dec=-35.0 * u.deg, frame="icrs")
    expected = _rephase_drift(drift, centre)
    bound = _rounding_bound(drift, float(np.sum(flux)))
    assert bound < 1e-9
    np.testing.assert_allclose(tracked.visibilities, expected, rtol=0.0, atol=bound)
    # The rotation is not the identity on this layout.
    assert np.max(np.abs(np.asarray(tracked.visibilities) - drift.visibilities)) > 1.0


def test_healpix_tracked_equals_rephased_zenith_drift(tmp_path, unit_beam) -> None:
    drift = _healpix_run(tmp_path / "d", phase_center=None)
    tracked = _healpix_run(tmp_path / "t", phase_center=_tracked_block())
    assert tracked.solver.convention == "radiosim.rime-tracked-phase-center.v1"
    centre = SkyCoord(ra=30.0 * u.deg, dec=-35.0 * u.deg, frame="icrs")
    expected = _rephase_drift(drift, centre)
    autos = [i for i, b in enumerate(drift.selection.baselines) if b.ant1 == b.ant2]
    scale = float(np.max(np.abs(np.asarray(drift.visibilities)[:, autos])))
    bound = _rounding_bound(drift, scale)
    np.testing.assert_allclose(tracked.visibilities, expected, rtol=0.0, atol=bound)
    assert np.max(np.abs(np.asarray(tracked.visibilities) - drift.visibilities)) > (
        1e3 * bound
    )


def test_hybrid_tracked_equals_rephased_zenith_drift(tmp_path, unit_beam) -> None:
    sources = [
        {
            "kind": "test_sources",
            "representation": "healpix_map",
            "nside": 4,
            "num_sources": 20,
            "distribution": "random",
            "seed": 11,
            "dec_deg": -35.0,
            "dec_range_deg": 25.0,
        },
        {
            "kind": "test_sources",
            "num_sources": 4,
            "distribution": "random",
            "seed": 12,
            "dec_deg": -35.0,
            "dec_range_deg": 10.0,
        },
    ]

    def run(root: Path, phase_center):
        mapping = _mapping(
            root,
            phase_center=phase_center,
            sky_sources=sources,
            representation="hybrid",
        )
        # Two synthetic skies of the same population: disjointness is asserted
        # here, not derived, because only the phase is under test.
        mapping["sky_model"]["assume_disjoint"] = True
        return Simulator.from_mapping(mapping, base_dir=root).run(progress=False)

    drift = run(tmp_path / "d", None)
    tracked = run(tmp_path / "t", _tracked_block())
    assert tracked.solver.components == ("point", "healpix")
    centre = SkyCoord(ra=30.0 * u.deg, dec=-35.0 * u.deg, frame="icrs")
    expected = _rephase_drift(drift, centre)
    autos = [i for i, b in enumerate(drift.selection.baselines) if b.ant1 == b.ant2]
    scale = float(np.max(np.abs(np.asarray(drift.visibilities)[:, autos])))
    bound = _rounding_bound(drift, scale)
    np.testing.assert_allclose(tracked.visibilities, expected, rtol=0.0, atol=bound)


# ---------------------------------------------------------------------------
# Q: residual delay and fringe rate measured from the centre
# ---------------------------------------------------------------------------


def test_q_leaves_a_source_at_the_centre_untouched(
    tmp_path, monkeypatch, unit_beam
) -> None:
    common = {"ra_rad": CENTRE_RA_RAD, "dec_rad": CENTRE_DEC_RAD, "flux": 2.0}
    plain = _point_run(
        tmp_path / "p", monkeypatch, phase_center=_tracked_block(), **common
    )
    smeared = _point_run(
        tmp_path / "q",
        monkeypatch,
        phase_center=_tracked_block(),
        jones={"Q": {"bandwidth_smearing": True, "time_smearing": True}},
        **common,
    )
    np.testing.assert_array_equal(smeared.visibilities, plain.visibilities)


def test_q_time_envelope_follows_the_tracked_fringe_rate(
    tmp_path, monkeypatch, unit_beam
) -> None:
    source_ra = CENTRE_RA_RAD + 0.12
    source_dec = CENTRE_DEC_RAD - 0.08
    common = {"ra_rad": source_ra, "dec_rad": source_dec, "flux": 1.0}
    plain = _point_run(
        tmp_path / "p", monkeypatch, phase_center=_tracked_block(), **common
    )
    smeared = _point_run(
        tmp_path / "q",
        monkeypatch,
        phase_center=_tracked_block(),
        jones={"Q": {"bandwidth_smearing": False, "time_smearing": True}},
        **common,
    )
    reference = np.asarray(plain.visibilities)[..., 0]
    measured = np.asarray(smeared.visibilities)[..., 0] / reference
    source = SkyCoord(ra=source_ra * u.rad, dec=source_dec * u.rad, frame="icrs")
    centre = SkyCoord(ra=30.0 * u.deg, dec=-35.0 * u.deg, frame="icrs")
    times = _times(plain)
    step = 0.5 * u.s
    with pinned_earth_orientation():

        def offset(when: Time) -> np.ndarray:
            return _astropy_enu(source, when) - _astropy_enu(centre, when)

        rate = (offset(times + step) - offset(times - step)) / (2.0 * 0.5)
    frequencies = np.asarray(plain.frequencies_hz)
    fringe_hz = (
        (_baselines(plain) @ rate.T).T[:, :, None]
        * frequencies[None, None, :]
        / SPEED_OF_LIGHT_M_PER_S
    )
    integration = np.asarray(plain.time_grid.integration_time_seconds)[:, None, None]
    expected = np.sinc(integration * fringe_hz)
    assert np.min(expected) < 0.0  # the envelope is far from 1 on this layout
    # The residual is the shared rigid-rotation model (geodetic-latitude pole,
    # constant omega_E); the zenith-drift formula shows the same order (4e-6).
    np.testing.assert_allclose(measured, expected, rtol=0.0, atol=2e-5)


# ---------------------------------------------------------------------------
# Backend parity on the tracked path
# ---------------------------------------------------------------------------

_PARITY = {"dask": {"rtol": 0.0, "atol": 0.0}, "jax": {"rtol": 1e-12, "atol": 0.0}}


@pytest.mark.parametrize("backend", ["jax", "dask"])
def test_point_tracked_backend_parity(
    tmp_path, monkeypatch, unit_beam, backend
) -> None:
    pytest.importorskip(backend)
    rng = np.random.default_rng(5)
    common = {
        "ra_rad": CENTRE_RA_RAD + rng.normal(0.0, 0.2, 5),
        "dec_rad": CENTRE_DEC_RAD + rng.normal(0.0, 0.2, 5),
        "flux": rng.uniform(1.0, 3.0, 5),
        "phase_center": _tracked_block(),
        "jones": {"Q": {"bandwidth_smearing": True, "time_smearing": True}},
    }
    reference = _point_run(tmp_path / "n", monkeypatch, **common)
    candidate = _point_run(tmp_path / "c", monkeypatch, backend=backend, **common)
    tolerance = _PARITY[backend]
    if tolerance["rtol"] == 0.0:
        np.testing.assert_array_equal(candidate.visibilities, reference.visibilities)
    else:
        np.testing.assert_allclose(
            candidate.visibilities, reference.visibilities, **tolerance
        )


@pytest.mark.parametrize("backend", ["jax", "dask"])
def test_healpix_tracked_backend_parity(tmp_path, unit_beam, backend) -> None:
    pytest.importorskip(backend)
    reference = _healpix_run(tmp_path / "n", phase_center=_tracked_block())
    candidate = _healpix_run(
        tmp_path / "c", phase_center=_tracked_block(), backend=backend
    )
    tolerance = _PARITY[backend]
    if tolerance["rtol"] == 0.0:
        np.testing.assert_array_equal(candidate.visibilities, reference.visibilities)
    else:
        np.testing.assert_allclose(
            candidate.visibilities, reference.visibilities, **tolerance
        )


# ---------------------------------------------------------------------------
# Result identity
# ---------------------------------------------------------------------------


def test_the_result_refuses_a_centre_its_solver_record_does_not_name() -> None:
    from radiosim.core.result import _require_phase_center_matches_solver

    tracked = TrackedPhaseCenter(frame="icrs", ra_deg=1.0, dec_deg=2.0, name="F")
    drift_record = {"solver": "rime", "convention": "radiosim.rime-zenith-drift.v1"}
    tracked_record = {
        "solver": "rime",
        "convention": "radiosim.rime-tracked-phase-center.v1",
    }
    _require_phase_center_matches_solver(tracked, tracked_record)
    _require_phase_center_matches_solver(PhaseCenter(), drift_record)
    with pytest.raises(InvalidPhaseCenterError):
        _require_phase_center_matches_solver(tracked, drift_record)
    with pytest.raises(InvalidPhaseCenterError):
        _require_phase_center_matches_solver(PhaseCenter(), tracked_record)
    with pytest.raises(InvalidPhaseCenterError):
        _require_phase_center_matches_solver(tracked, {"solver": "mmode"})


def test_tracked_and_drift_results_have_different_fingerprints(
    tmp_path, monkeypatch, unit_beam
) -> None:
    common = {"ra_rad": [CENTRE_RA_RAD], "dec_rad": [CENTRE_DEC_RAD], "flux": [1.0]}
    drift = _point_run(tmp_path / "d", monkeypatch, phase_center=None, **common)
    tracked = _point_run(
        tmp_path / "t", monkeypatch, phase_center=_tracked_block(), **common
    )
    assert drift.scientific_sha256 != tracked.scientific_sha256
    snapshot = dict(tracked.phase_center.to_snapshot())
    assert snapshot["frame"] == "icrs"
    assert snapshot["kind"] == "tracked"


@pytest.mark.parametrize("equinox", ["B1950", "2000", "Jnan"])
def test_an_equinox_that_is_not_a_julian_epoch_is_a_config_issue(equinox) -> None:
    block = {
        "kind": "tracked",
        "frame": "fk5",
        "equinox": equinox,
        "ra_deg": 30.0,
        "dec_deg": -35.0,
        "name": "F",
    }
    with pytest.raises(ValidationError, match="equinox"):
        VisibilityConfig.model_validate({"phase_center": block})
