"""Independent resolved-brightness quadrature for direct Gaussian components."""

from pathlib import Path

import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import AltAz, EarthLocation, SkyCoord
from astropy.time import Time
from astropy.utils import iers

from radiosim import Simulator
from radiosim.core.beam import BeamSystem
from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky import create_from_arrays
from radiosim.core.sky.operations import parallel
from tests.fixtures.configs import backend_execution, valid_config_mapping


@pytest.fixture(autouse=True)
def unit_beam(monkeypatch):
    """Isolate source morphology from spatial variation of the Jones response."""
    monkeypatch.setattr(
        BeamSystem,
        "evaluate_jones",
        lambda self, antenna, **kw: np.broadcast_to(
            np.eye(2), (len(kw["altitude_rad"]), 2, 2)
        ),
    )


def _sky(coords, flux, **kwargs):
    return create_from_arrays(
        np.atleast_1d(coords.ra.rad),
        np.atleast_1d(coords.dec.rad),
        np.atleast_1d(flux),
        spectral_index=np.zeros(np.size(flux)),
        reference_frequency=100e6,
        precision=PrecisionConfig.double(),
        **kwargs,
    )


def _run(root: Path, sky, backend, monkeypatch):
    root.mkdir()
    mapping = valid_config_mapping(
        root,
        frequency={
            "mode": "explicit",
            "channel_frequencies_hz": [100e6, 160e6],
            "channel_widths_hz": [1e6, 1e6],
        },
        execution={
            **backend_execution(backend),
            "sky_loading": {"executor": "thread", "max_workers": 1},
        },
        obs_time={
            "start_time": "2025-01-01T00:00:00",
            "duration_seconds": 2400,
            "time_step_seconds": 1200,
            "exposure_rule": "full_cadence",
        },
        visibility={"gaussian_source_model": "flat_envelope"},
    )
    # A rime run whose result the receptor frame can change names it; ``celestial``
    # is the frame these values were pinned under.
    mapping.setdefault("receptors", {})["frame"] = "celestial"
    Path(mapping["instrument"]["source"]["path"]).write_text(
        "Name Number BeamID E N U Diameter\n"
        "ANT0 0 0 0 0 0 14\n"
        "ANT1 1 0 10000 0 0 14\n"
        "ANT2 2 0 -2000 7000 4000 14\n"
    )
    monkeypatch.setattr(parallel, "_run_one_loader", lambda *args: sky)
    with iers.conf.set_temp("auto_download", False):
        return np.asarray(
            Simulator.from_mapping(mapping, base_dir=root)
            .run(progress=False)
            .visibilities
        )


def _center(elevation, azimuth):
    location = EarthLocation.from_geodetic(
        21.4283 * u.deg, -30.72152 * u.deg, 1051.69 * u.m
    )
    with iers.conf.set_temp("auto_download", False):
        return SkyCoord(
            alt=elevation * u.deg,
            az=azimuth * u.deg,
            frame=AltAz(
                obstime=Time("2025-01-01T00:00:00"),
                location=location,
                pressure=0 * u.hPa,
            ),
        ).icrs


def _resolved_gaussian(center, major, minor, pa, order):
    """Integrate brightness on the sky, without the production envelope/axes."""
    nodes, weights = np.polynomial.hermite.hermgauss(order)
    major_sigma, minor_sigma = np.deg2rad(np.array([major, minor]) / 3600) / (
        2 * np.sqrt(2 * np.log(2))
    )
    a, b = np.meshgrid(
        np.sqrt(2) * major_sigma * nodes, np.sqrt(2) * minor_sigma * nodes
    )
    angle = np.deg2rad(pa)
    east = a * np.sin(angle) + b * np.cos(angle)
    north = a * np.cos(angle) - b * np.sin(angle)
    coords = center.spherical_offsets_by(east.ravel() * u.rad, north.ravel() * u.rad)
    return _sky(coords, (weights[:, None] * weights[None, :] / np.pi).ravel())


@pytest.mark.parametrize("backend", ["numpy", "jax"])
@pytest.mark.parametrize(
    "elevation,azimuth,major,minor,pa",
    [
        (30, 90, 36, 36, 0),
        (60, 230, 36, 12, 0),
        (80, 310, 24, 6, 57),
    ],
)
def test_public_gaussian_matches_independent_resolved_brightness(
    tmp_path, monkeypatch, backend, elevation, azimuth, major, minor, pa
):
    center = _center(elevation, azimuth)
    point = _run(tmp_path / "point", _sky(center, 1.0), backend, monkeypatch)
    gaussian = _run(
        tmp_path / "gaussian",
        _sky(
            center,
            1.0,
            major_arcsec=np.array([major], dtype=float),
            minor_arcsec=np.array([minor], dtype=float),
            pa_deg=np.array([pa], dtype=float),
        ),
        backend,
        monkeypatch,
    )
    references = [
        _run(
            tmp_path / f"resolved-{order}",
            _resolved_gaussian(center, major, minor, pa, order),
            backend,
            monkeypatch,
        )
        for order in (20, 32)
    ]
    reference = np.abs(references[1][..., 0] / point[..., 0])
    np.testing.assert_allclose(
        np.abs(references[0][..., 0] / point[..., 0]), reference, atol=1e-10, rtol=1e-9
    )
    # Local Gaussian model: compare amplitudes with the curved-sky integral.
    # Finite-width phase curvature/Jones integration is outside that model.
    np.testing.assert_allclose(
        np.abs(gaussian[..., 0] / point[..., 0]), reference, atol=2e-8, rtol=2e-6
    )
    # All autocorrelations preserve the integrated flux exactly.
    np.testing.assert_allclose(
        gaussian[:, [0, 3, 5]], point[:, [0, 3, 5]], atol=2e-15, rtol=0
    )
    assert np.max(np.abs(reference[1] - reference[0])) > 0.001
    assert np.ptp(reference[:, 1, :]) > 0.01  # real direction/frequency dependence


@pytest.mark.parametrize("backend", ["numpy", "jax"])
def test_public_polarized_gaussian_pa_equivalences_and_point_limit(
    tmp_path, monkeypatch, backend
):
    center = _center(45, 110)
    pol = {
        "stokes_q": np.array([0.2]),
        "stokes_u": np.array([0.1]),
        "stokes_v": np.array([0.05]),
    }

    def component(major, minor, pa):
        return _sky(
            center,
            1.0,
            **pol,
            major_arcsec=np.array([major], dtype=float),
            minor_arcsec=np.array([minor], dtype=float),
            pa_deg=np.array([pa], dtype=float),
        )

    first = _run(tmp_path / "first", component(24, 6, 37), backend, monkeypatch)
    for name, sky in (
        ("half-turn", component(24, 6, 217)),
        ("swap", component(6, 24, 127)),
    ):
        value = _run(tmp_path / name, sky, backend, monkeypatch)
        np.testing.assert_allclose(value, first, rtol=2e-12, atol=1e-15)
    zero = _run(tmp_path / "zero", component(0, 0, 0), backend, monkeypatch)
    point = _run(tmp_path / "point", _sky(center, 1.0, **pol), backend, monkeypatch)
    np.testing.assert_array_equal(zero, point)
    ratio = first / point
    np.testing.assert_allclose(
        ratio, np.broadcast_to(ratio[..., 0, None], ratio.shape), rtol=2e-12, atol=1e-15
    )


def test_public_gaussian_dask_is_bit_identical_to_numpy(tmp_path, monkeypatch):
    sky = _sky(
        _center(40, 140),
        1.0,
        major_arcsec=np.array([36.0]),
        minor_arcsec=np.array([12.0]),
        pa_deg=np.array([51.0]),
    )
    expected = _run(tmp_path / "numpy", sky, "numpy", monkeypatch)
    actual = _run(tmp_path / "dask", sky, "dask", monkeypatch)
    np.testing.assert_array_equal(actual, expected)
