"""Sphere-exact Gaussian sources in the direct point solver (queue row 88).

The main oracle sums many delta sources drawn on the sphere: a dense uniform
grid over the source in Astropy's offset frame, whose Cartesian ``y`` and ``z``
are the orthographic coordinates the model is defined in, carried to a
pressure-zero ``AltAz`` frame by Astropy and summed with the full direction
cosines and, where one is used, the beam evaluated at every sample. It shares
no code with ``radiosim.core.gaussian_sphere``.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import AltAz, EarthLocation, SkyCoord
from astropy.time import Time

from radiosim import Simulator
from radiosim.core.beam import BeamSystem
from radiosim.core.gaussian_sphere import (
    GaussianSourceExtentError,
    axis_rule,
    gaussian_nodes,
)
from radiosim.core.hybrid import solve_sky
from radiosim.core.iers import pinned_earth_orientation
from radiosim.core.mmode.solver import gaussian_cloud
from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky import create_from_arrays
from radiosim.core.sky.operations import parallel
from radiosim.core.visibility import calculate_visibility
from radiosim.io.config_resolution import ConfigSemanticError
from tests.fixtures.configs import backend_execution, valid_config_mapping

SPEED_OF_LIGHT_M_PER_S = 299_792_458.0
FWHM_TO_SIGMA = 1.0 / (2.0 * math.sqrt(2.0 * math.log(2.0)))
LOCATION = EarthLocation.from_geodetic(
    21.4283 * u.deg, -30.72152 * u.deg, 1051.69 * u.m
)
START = "2025-01-01T00:00:00"
#: A long east baseline and one with a large vertical component, so the
#: curvature phase -pi w |delta|^2 is large.
ANTENNAS_ENU_M = np.array([[0.0, 0.0, 0.0], [8000.0, 0.0, 0.0], [0.0, 3000.0, 2500.0]])
PAIRS = [(p, q) for p in range(3) for q in range(p, 3)]
FREQUENCIES_HZ = np.array([100e6, 160e6])
#: Flux 1 Jy: the phase of up to 4.3e3 turns rounds at 4e-12 rad.
ORACLE_ATOL = 5e-11


def _unit_jones(self: Any, antenna: Any, **kw: Any) -> np.ndarray:
    return np.broadcast_to(np.eye(2), (len(kw["altitude_rad"]), 2, 2))


def _steep_voltage(altitude: np.ndarray, azimuth: np.ndarray) -> np.ndarray:
    """A smooth scalar pattern that varies by per cents across a degree."""
    return np.exp(-(((0.5 * np.pi - altitude) / 0.4) ** 2)) * (
        1.0 + 0.3 * np.cos(altitude) * np.sin(azimuth)
    )


def _steep_jones(self: Any, antenna: Any, **kw: Any) -> np.ndarray:
    voltage = _steep_voltage(
        np.asarray(kw["altitude_rad"]), np.asarray(kw["azimuth_rad"])
    )
    return voltage[:, None, None] * np.eye(2)


def _direction(elevation: float, azimuth: float) -> SkyCoord:
    with pinned_earth_orientation():
        return SkyCoord(
            alt=elevation * u.deg,
            az=azimuth * u.deg,
            frame=AltAz(obstime=Time(START), location=LOCATION, pressure=0 * u.hPa),
        ).icrs


def _run(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    centres: list[SkyCoord],
    *,
    model: str | None,
    shapes: list[tuple[float, float, float]],
    backend: str = "numpy",
    layout: np.ndarray = ANTENNAS_ENU_M,
    jones: Any = _unit_jones,
    flux: np.ndarray | None = None,
    **columns: Any,
):
    """Run sources of ``(major, minor, pa)`` arcsec/deg through the public API."""
    count = len(centres)
    sky = create_from_arrays(
        np.array([c.ra.rad for c in centres]),
        np.array([c.dec.rad for c in centres]),
        np.ones(count) if flux is None else flux,
        spectral_index=columns.pop("spectral_index", np.zeros(count)),
        reference_frequency=100e6,
        precision=PrecisionConfig.double(),
        major_arcsec=np.array([s[0] for s in shapes]),
        minor_arcsec=np.array([s[1] for s in shapes]),
        pa_deg=np.array([s[2] for s in shapes]),
        **columns,
    )
    root.mkdir(parents=True, exist_ok=True)
    mapping = valid_config_mapping(
        root,
        frequency={
            "mode": "explicit",
            "channel_frequencies_hz": FREQUENCIES_HZ.tolist(),
            "channel_widths_hz": [1e6, 1e6],
        },
        execution={
            **backend_execution(backend),
            "sky_loading": {"executor": "thread", "max_workers": 1},
        },
        obs_time={
            "start_time": START,
            "duration_seconds": 2400,
            "time_step_seconds": 1200,
            "exposure_rule": "full_cadence",
        },
    )
    mapping.setdefault("receptors", {})["frame"] = "celestial"
    if model is not None:
        mapping["visibility"]["gaussian_source_model"] = model
    Path(mapping["instrument"]["source"]["path"]).write_text(
        "Name Number BeamID E N U Diameter\n"
        + "".join(
            f"ANT{i} {i} 0 {float(e)!r} {float(n)!r} {float(z)!r} 14\n"
            for i, (e, n, z) in enumerate(layout)
        )
    )
    monkeypatch.setattr(parallel, "_run_one_loader", lambda *args: sky)
    monkeypatch.setattr(BeamSystem, "evaluate_jones", jones)
    return Simulator.from_mapping(mapping, base_dir=root).run(progress=False)


def _brute_force(
    centre: SkyCoord,
    shape: tuple[float, float, float],
    times: Time,
    *,
    samples: int,
    beam: bool = False,
    cut_horizon: bool = False,
    layout: np.ndarray = ANTENNAS_ENU_M,
) -> np.ndarray:
    """``V_XX`` of a 1 Jy source as a sum of ``samples**2`` delta sources."""
    sigma = np.deg2rad(np.array(shape[:2]) / 3600.0) * FWHM_TO_SIGMA
    grid = np.linspace(-8.5, 8.5, samples)
    major, minor = np.meshgrid(grid, grid, indexing="ij")
    weight = np.exp(-0.5 * (major**2 + minor**2)).ravel()
    weight /= weight.sum()
    major, minor = major.ravel() * sigma[0], minor.ravel() * sigma[1]
    angle = np.deg2rad(shape[2])
    east = major * np.sin(angle) + minor * np.cos(angle)
    north = major * np.cos(angle) - minor * np.sin(angle)
    drawn = SkyCoord(
        x=np.sqrt(1.0 - east**2 - north**2),
        y=east,
        z=north,
        representation_type="cartesian",
        frame=centre.skyoffset_frame(),
    ).icrs
    out = np.zeros((len(times), len(PAIRS), len(FREQUENCIES_HZ)), dtype=complex)
    for t_index, when in enumerate(times):
        with pinned_earth_orientation():
            horizontal = drawn.transform_to(
                AltAz(obstime=when, location=LOCATION, pressure=0 * u.hPa)
            )
        alt, az = horizontal.alt.rad, horizontal.az.rad
        enu = np.stack(
            (np.cos(alt) * np.sin(az), np.cos(alt) * np.cos(az), np.sin(alt)), axis=-1
        )
        power = weight * (_steep_voltage(alt, az) ** 2 if beam else 1.0)
        if cut_horizon:
            power = power * (alt > 0.0)
        for b_index, (p, q) in enumerate(PAIRS):
            baseline = layout[q] - layout[p]
            path = enu @ baseline - baseline[2]
            for f_index, frequency in enumerate(FREQUENCIES_HZ):
                out[t_index, b_index, f_index] = 0.5 * np.sum(
                    power
                    * np.exp(-2j * np.pi * path * frequency / SPEED_OF_LIGHT_M_PER_S)
                )
    return out


# -- the quadrature ---------------------------------------------------------


@pytest.mark.parametrize("fwhm_deg", [0.5 / 3600, 30 / 3600, 10 / 60, 1.0, 12.0])
@pytest.mark.parametrize("wavenumber", [1.0, 300.0, 3e4])
def test_one_axis_integrates_the_fringe_to_rounding(
    fwhm_deg: float, wavenumber: float
) -> None:
    sigma = math.radians(fwhm_deg) * FWHM_TO_SIGMA
    nodes, weights = axis_rule(sigma, wavenumber)
    assert math.fsum(weights) == pytest.approx(1.0, abs=4e-16)
    for fraction in (0.3, 1.0):
        k = fraction * wavenumber
        # Closed form: the characteristic function of a Gaussian.
        assert np.sum(weights * np.cos(k * nodes)) == pytest.approx(
            math.exp(-0.5 * (k * sigma) ** 2), abs=5e-15
        )


def test_a_small_circular_source_has_the_complex_gaussian_curvature() -> None:
    """On a baseline along the source, ``exp(-2 pi i w (n - 1))`` averages to
    ``1 / (1 - 2 pi i w sigma^2)``, up to a quartic term of relative size
    ``2 pi w sigma^4``: a phase a real envelope cannot carry."""
    sigma = math.radians(60.0 / 3600.0) * FWHM_TO_SIGMA
    w = 5e3
    nodes = gaussian_nodes(
        ra_rad=1.0,
        dec_rad=-0.6,
        major_fwhm_rad=sigma / FWHM_TO_SIGMA,
        minor_fwhm_rad=sigma / FWHM_TO_SIGMA,
        position_angle_rad=0.4,
        wavenumber=2.0 * math.pi * w,
    )
    centre = SkyCoord(1.0 * u.rad, -0.6 * u.rad)
    separation = centre.separation(
        SkyCoord(nodes.ra_rad * u.rad, nodes.dec_rad * u.rad)
    ).rad
    total = np.sum(
        nodes.weights * np.exp(4j * np.pi * w * np.sin(0.5 * separation) ** 2)
    )
    expected = 1.0 / (1.0 - 2j * np.pi * w * sigma**2)
    assert abs(expected - 1.0) > 4e-4
    assert abs(total - expected) < 1e-9


@pytest.mark.parametrize("dec_deg", [-35.0, 89.0])
def test_the_model_is_the_mmode_solver_s(dec_deg: float) -> None:
    """Same sky: equal integrals of a fringe times a spin-two field."""
    shape: dict[str, float] = {
        "ra_rad": 1.1,
        "dec_rad": math.radians(dec_deg),
        "major_fwhm_rad": math.radians(0.5),
        "minor_fwhm_rad": math.radians(0.2),
        "position_angle_rad": 0.7,
    }
    k = np.array([300.0, -450.0, 200.0])
    cloud = gaussian_cloud(**shape, wavenumber_rad=600.0)
    nodes = gaussian_nodes(**shape, wavenumber=600.0)
    directions = np.stack(
        (
            np.cos(nodes.dec_rad) * np.cos(nodes.ra_rad),
            np.cos(nodes.dec_rad) * np.sin(nodes.ra_rad),
            np.sin(nodes.dec_rad),
        ),
        axis=-1,
    )

    def moment(vectors, weights, angles):
        north = np.stack(
            (
                -vectors[:, 2] * vectors[:, 0],
                -vectors[:, 2] * vectors[:, 1],
                1.0 - vectors[:, 2] ** 2,
            ),
            axis=-1,
        )
        north /= np.linalg.norm(north, axis=-1, keepdims=True)
        east = np.cross(north, vectors)
        # The carried North as a vector, free of either basis.
        carried = np.cos(angles)[:, None] * north + np.sin(angles)[:, None] * east
        fringe = weights * np.exp(1j * (vectors @ k))
        return np.array([np.sum(fringe), *(fringe @ carried)])

    np.testing.assert_allclose(
        moment(directions, nodes.weights, nodes.polarization_angles),
        moment(cloud.directions, cloud.weights, cloud.polarization_angles),
        rtol=0.0,
        atol=2e-13,
    )


def test_a_source_beyond_its_tangent_hemisphere_is_refused() -> None:
    with pytest.raises(GaussianSourceExtentError, match="beyond the hemisphere"):
        gaussian_nodes(
            ra_rad=0.0,
            dec_rad=0.0,
            major_fwhm_rad=math.radians(20.0),
            minor_fwhm_rad=math.radians(20.0),
            position_angle_rad=0.0,
            wavenumber=300.0,
        )


# -- the solver -------------------------------------------------------------


@pytest.mark.parametrize(
    ("shape", "gap"),
    [((150.0, 60.0, 30.0), 1e-4), ((75.0, 30.0, 30.0), 3.7e-5), ((60.0, 0.0, 75.0), 0)],
    ids=["150x60", "75x30", "needle"],
)
def test_sphere_exact_equals_a_sum_of_sources_drawn_on_the_sphere(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    shape: tuple[float, float, float],
    gap: float,
) -> None:
    centre = _direction(25.0, 80.0)
    exact, flat = (
        _run(tmp_path / model, monkeypatch, [centre], model=model, shapes=[shape])
        for model in ("sphere_exact", "flat_envelope")
    )
    oracle = _brute_force(centre, shape, exact.time_grid.as_astropy(), samples=121)
    np.testing.assert_allclose(
        exact.visibilities[..., 0], oracle, rtol=0.0, atol=ORACLE_ATOL
    )
    # The flat envelope misses the curvature phase.
    assert np.max(np.abs(flat.visibilities[..., 0] - oracle)) > max(gap, 1e-6)
    assert exact.scientific_sha256 != flat.scientific_sha256
    assert exact.resolved_config["visibility"]["gaussian_source_model"] == (
        "sphere_exact"
    )


def test_the_beam_is_integrated_over_the_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A two-degree source under a pattern of 0.4 rad, on 20 m baselines."""
    centre = _direction(60.0, 80.0)
    shape = (7200.0, 3600.0, 30.0)
    layout = np.array([[0.0, 0.0, 0.0], [20.0, 0.0, 0.0], [0.0, 10.0, 8.0]])
    exact, flat = (
        _run(
            tmp_path / model,
            monkeypatch,
            [centre],
            model=model,
            shapes=[shape],
            layout=layout,
            jones=_steep_jones,
        )
        for model in ("sphere_exact", "flat_envelope")
    )
    oracle = _brute_force(
        centre,
        shape,
        exact.time_grid.as_astropy(),
        samples=101,
        beam=True,
        layout=layout,
    )
    np.testing.assert_allclose(
        exact.visibilities[..., 0], oracle, rtol=0.0, atol=ORACLE_ATOL
    )
    assert np.max(np.abs(flat.visibilities[..., 0] - oracle)) > 1e-4


def test_the_horizon_cuts_the_source_not_its_centre(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A source centred just below the horizon: the flat model drops all of it."""
    centre = _direction(-0.05, 250.0)
    shape = (1800.0, 1800.0, 0.0)
    layout = np.array([[0.0, 0.0, 0.0], [20.0, 0.0, 0.0], [0.0, 10.0, 8.0]])
    exact, flat = (
        _run(
            tmp_path / model,
            monkeypatch,
            [centre],
            model=model,
            shapes=[shape],
            layout=layout,
        )
        for model in ("sphere_exact", "flat_envelope")
    )
    times = exact.time_grid.as_astropy()
    oracle = _brute_force(
        centre, shape, times, samples=801, cut_horizon=True, layout=layout
    )
    start = int(np.argmax(np.abs(oracle[:, 0, 0])))
    assert 0.05 < abs(oracle[start, 0, 0]) < 0.45
    assert np.all(flat.visibilities[start] == 0.0)
    # The cut is a step, so the node sum converges only algebraically there.
    assert abs(exact.visibilities[start, 0, 0, 0] - oracle[start, 0, 0]) < 0.06


def test_zero_baselines_keep_the_integrated_flux_and_points_are_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Spectra, rotation measures and polarization belong to the source."""
    centres = [_direction(60.0, 80.0), _direction(40.0, 200.0)]
    columns: dict[str, Any] = {
        "spectral_index": np.array([-0.8, 0.3]),
        "stokes_q": np.array([0.3, -0.2]),
        "stokes_u": np.array([0.1, 0.25]),
        "stokes_v": np.array([-0.05, 0.02]),
        "rotation_measure": np.array([0.4, -1.5]),
    }
    flux = np.array([2.0, 3.0])

    def run(name: str, shapes: list[tuple[float, float, float]], rows=slice(None)):
        picked = {key: value[rows] for key, value in columns.items()}
        return np.asarray(
            _run(
                tmp_path / name,
                monkeypatch,
                centres[rows],
                model="sphere_exact",
                shapes=shapes[rows],
                flux=flux[rows],
                **picked,
            ).visibilities
        )

    gaussian, point = (90.0, 40.0, 20.0), (0.0, 0.0, 0.0)
    mixed = run("mixed", [gaussian, point])
    autos = [PAIRS.index((i, i)) for i in range(3)]
    points = run("points", [point, point])
    # Parallel transport turns Q and U by (l tan dec) across the source, so
    # their average over it loses about 1e-7.
    np.testing.assert_allclose(mixed[:, autos], points[:, autos], rtol=0, atol=1e-6)
    intensity = mixed[..., 0] + mixed[..., 3]
    expected = points[..., 0] + points[..., 3]
    np.testing.assert_allclose(
        intensity[:, autos], expected[:, autos], rtol=0, atol=2e-14
    )
    # The point row of a mixed catalogue contributes what it does alone.
    only_gaussian = run("gaussian", [gaussian, point], slice(0, 1))
    only_point = run("point", [gaussian, point], slice(1, 2))
    np.testing.assert_allclose(mixed, only_gaussian + only_point, rtol=0, atol=2e-14)


@pytest.mark.parametrize("backend", ["dask", "jax"])
def test_backend_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    if backend == "jax":
        pytest.importorskip("jax")
    centres = [_direction(25.0, 80.0), _direction(60.0, 200.0)]
    columns = {"stokes_q": np.array([0.2, 0.1]), "stokes_u": np.array([0.0, -0.3])}
    reference, other = (
        np.asarray(
            _run(
                tmp_path / name,
                monkeypatch,
                centres,
                model="sphere_exact",
                shapes=[(150.0, 60.0, 30.0), (0.0, 0.0, 0.0)],
                backend=name,
                **columns,
            ).visibilities
        )
        for name in ("numpy", backend)
    )
    if backend == "dask":
        np.testing.assert_array_equal(other, reference)
    else:
        np.testing.assert_allclose(other, reference, rtol=0.0, atol=1e-12)


# -- the document -----------------------------------------------------------


def _codes(error: pytest.ExceptionInfo[ConfigSemanticError]) -> set[str]:
    return {issue.code for issue in error.value.issues}


def test_a_gaussian_sky_must_state_its_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    centre = _direction(60.0, 80.0)
    with pytest.raises(ConfigSemanticError) as caught:
        _run(
            tmp_path / "a",
            monkeypatch,
            [centre],
            model=None,
            shapes=[(60.0, 60.0, 0.0)],
        )
    assert _codes(caught) == {"gaussian_source_model_required"}
    # A sky of points is not asked, and its record does not mention the field.
    result = _run(
        tmp_path / "b", monkeypatch, [centre], model=None, shapes=[(0.0, 0.0, 0.0)]
    )
    assert "gaussian_source_model" not in result.resolved_config["visibility"]


@pytest.mark.parametrize("entry", ["calculate_visibility", "solve_sky"])
def test_the_solver_refuses_a_gaussian_row_without_a_model(
    tmp_path: Path, entry: str
) -> None:
    """A programmatic caller has no default either, whatever ``setup()`` checks."""
    simulator = Simulator.from_mapping(
        valid_config_mapping(tmp_path), base_dir=tmp_path
    )
    simulator.setup()
    points = simulator._source_arrays
    assert points is not None
    rows = len(points["ra_rad"])
    major = np.zeros(rows)
    major[-1] = 60.0
    gaussian = {
        **points,
        "major_arcsec": major,
        "minor_arcsec": major.copy(),
        "pa_deg": np.zeros(rows),
    }

    def solve(source_arrays: Any, **model: Any) -> np.ndarray:
        shared: dict[str, Any] = {
            "backend": simulator._backend,
            "instrument": simulator._solver_instrument_view,
            "beam_system": simulator.beam_system,
            "location": simulator._location,
            "time_grid": simulator._resolved.observation.time_grid,
            "frequencies": simulator._frequencies_hz,
            "receptors": simulator.receptors,
            "solver_execution": simulator._resolved.execution.solver,
            "source_arrays": source_arrays,
            **model,
        }
        if entry == "calculate_visibility":
            return np.asarray(calculate_visibility(**shared))
        return np.asarray(
            solve_sky(
                sky_representation="point_sources",
                sky_model=simulator._sky_model,
                point_solver=simulator._simulator,
                **shared,
            ).receptor_visibilities
        )

    with pytest.raises(ValueError, match="gaussian_source_model is required"):
        solve(gaussian)
    # The refusal is about the Gaussian row: the same call runs on points, and
    # on the Gaussian row once the model is stated.
    assert np.all(np.isfinite(solve(points)))
    assert np.all(np.isfinite(solve(gaussian, gaussian_source_model="flat_envelope")))


@pytest.mark.parametrize(
    ("changes", "code"),
    [
        (
            {"visibility": {"sky_representation": "healpix_map"}},
            "gaussian_source_model_unused",
        ),
        ({"execution": {"simulator": "mmode"}}, "gaussian_source_model_mmode"),
    ],
)
def test_the_document_rules(tmp_path: Path, changes: Any, code: str) -> None:
    mapping = valid_config_mapping(tmp_path, **changes)
    mapping["visibility"]["gaussian_source_model"] = "flat_envelope"
    with pytest.raises(ConfigSemanticError) as caught:
        Simulator.from_mapping(mapping, base_dir=tmp_path)
    assert code in _codes(caught)
