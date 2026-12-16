"""m-mode integrates Gaussian sources on the sphere (owner decision D14).

A Gaussian is the direct solver's elliptical Gaussian written on the sphere
through the orthographic coordinates of its ICRS tangent plane, with flux
element ``S G(l, m) dl dm``; the solver integrates it as a Gauss-Hermite
cloud of delta directions.  The cloud is checked against

* the Funk-Hecke theorem for a circular Gaussian: its harmonic coefficients are
  its Legendre transform times ``conj(Y_lm)`` at its centre;
* the analytic second moments of the elliptical Gaussian;
* an independent polar quadrature with Rodrigues parallel transport
  (:func:`tests.support.mmode_oracle.gaussian_polar_nodes`), end to end through
  the horizon-free harmonic path.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from radiosim import Simulator
from tests.support import mmode_oracle as oracle
from tests.unit.test_core.test_mmode_receptor_frames import (
    CANONICAL_TANGENT_FRAME,
    MACHINE_LIMIT,
    SHORT_DIPOLE,
    mmode_mapping,
)

#: name, RA, Dec (deg), I, Q, U, V, major", minor", PA (deg).
GAUSSIANS = (
    ("G0", 60.0, -75.0, 2.0, 0.30, -0.20, 0.05, 7200.0, 3600.0, 30.0),
    ("G1", 200.0, -62.0, 1.0, -0.10, 0.25, -0.03, 5400.0, 2400.0, 120.0),
)


def _gaussian_bbs(path: Path, *, polarized: bool) -> Path:
    lines = [
        "# (Name, Type, Ra, Dec, I, Q, U, V, ReferenceFrequency='50000000.0', "
        "SpectralIndex='[]', MajorAxis, MinorAxis, Orientation) = format",
        "",
    ]
    for name, ra, dec, i, q, u, v, major, minor, pa in GAUSSIANS:
        if not polarized:
            q = u = v = 0.0
        lines.append(
            f"{name}, GAUSSIAN, {ra}deg, {dec}deg, {i}, {q}, {u}, {v}, , [0.0], "
            f"{major}, {minor}, {pa}"
        )
    path.write_text("\n".join(lines) + "\n")
    return path


def _request(tmp_path: Path, *, polarized: bool, **kwargs: Any) -> Any:
    mapping = mmode_mapping(tmp_path, polarized=polarized, **kwargs)
    source: dict[str, Any] = {
        "kind": "bbs",
        "filename": str(_gaussian_bbs(tmp_path / "gauss.bbs", polarized=polarized)),
        "gaussian_shape_frame": "source",
    }
    if polarized:
        source["tangent_polarization_frame"] = CANONICAL_TANGENT_FRAME
    mapping["sky_model"] = {"flux_unit": "Jy", "sources": [source]}
    simulator = Simulator.from_mapping(mapping, base_dir=tmp_path)
    simulator.setup()
    return simulator.build_solve_request()


def _sources(*, polarized: bool, gaussian: bool = True) -> list[dict[str, Any]]:
    return [
        {
            "ra": math.radians(ra),
            "dec": math.radians(dec),
            "stokes": np.array(
                [
                    [
                        i,
                        q if polarized else 0.0,
                        u if polarized else 0.0,
                        v if polarized else 0.0,
                    ]
                ]
            ),
            "gauss": (
                (
                    math.radians(major / 3600.0),
                    math.radians(minor / 3600.0),
                    math.radians(pa),
                )
                if gaussian
                else None
            ),
        }
        for _n, ra, dec, i, q, u, v, major, minor, pa in GAUSSIANS
    ]


# --- the cloud itself ------------------------------------------------------------


def test_a_circular_cloud_has_the_funk_hecke_coefficients() -> None:
    """``a_lm = conj(Y_lm(n0)) 2 pi int F(mu) P_l(mu) dmu`` for an axisymmetric
    brightness ``F``; here ``F(mu) = G(sqrt(1 - mu^2)) mu`` per steradian, since
    ``dl dm = mu dOmega`` in orthographic coordinates."""
    from scipy.special import eval_legendre

    from radiosim.core.mmode.harmonics import scalar_ylm
    from radiosim.core.mmode.solver import gaussian_cloud

    lmax = 30
    fwhm = math.radians(4.0)
    sigma = fwhm / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    ra, dec = math.radians(40.0), math.radians(-55.0)
    cloud = gaussian_cloud(
        ra_rad=ra,
        dec_rad=dec,
        major_fwhm_rad=fwhm,
        minor_fwhm_rad=fwhm,
        position_angle_rad=0.7,
        wavenumber_rad=lmax + 1.0,
    )
    theta = np.arccos(np.clip(cloud.directions[:, 2], -1.0, 1.0))
    phi = np.arctan2(cloud.directions[:, 1], cloud.directions[:, 0])
    # ``mu dmu = -rho drho``: the transform as an integral over the plane radius
    # ``rho = sqrt(1 - mu^2)``, Gauss-Legendre on [0, 12 sigma], where the
    # profile has fallen below 1e-31.
    nodes, weights = np.polynomial.legendre.leggauss(200)
    radius = 6.0 * sigma * (nodes + 1.0)
    weights = 6.0 * sigma * weights
    mu = np.sqrt(1.0 - radius**2)
    profile = (
        np.exp(-(radius**2) / (2.0 * sigma**2)) / (2.0 * math.pi * sigma**2) * radius
    )
    worst = 0.0
    for degree in range(lmax + 1):
        legendre = (
            2.0 * math.pi * float(np.sum(weights * profile * eval_legendre(degree, mu)))
        )
        for order in range(-degree, degree + 1):
            expected = legendre * np.conj(
                scalar_ylm(degree, order, 0.5 * math.pi - dec, ra)
            )
            actual = np.sum(
                cloud.weights
                * np.conj(
                    [
                        scalar_ylm(degree, order, t, p)
                        for t, p in zip(theta, phi, strict=True)
                    ]
                )
            )
            worst = max(worst, abs(actual - expected))
    assert worst < 1e-14
    assert abs(float(np.sum(cloud.weights)) - 1.0) < 1e-15


def test_an_elliptical_cloud_has_the_catalogue_second_moments() -> None:
    from radiosim.core.mmode.solver import gaussian_cloud

    major, minor, pa = math.radians(0.5), math.radians(0.2), math.radians(35.0)
    ra, dec = math.radians(120.0), math.radians(-40.0)
    cloud = gaussian_cloud(
        ra_rad=ra,
        dec_rad=dec,
        major_fwhm_rad=major,
        minor_fwhm_rad=minor,
        position_angle_rad=pa,
        wavenumber_rad=20.0,
    )
    centre = oracle.icrs_vectors(ra, dec)[None, :]
    north, east = oracle.north_east(centre)
    l_east = cloud.directions @ east[0]
    m_north = cloud.directions @ north[0]
    factor = 1.0 / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    major_axis = np.array([math.sin(pa), math.cos(pa)])
    minor_axis = np.array([math.cos(pa), -math.sin(pa)])
    covariance = (major * factor) ** 2 * np.outer(major_axis, major_axis) + (
        minor * factor
    ) ** 2 * np.outer(minor_axis, minor_axis)
    offsets = np.stack((l_east, m_north), axis=-1)
    measured = np.einsum("n,ni,nj->ij", cloud.weights, offsets, offsets)
    assert np.max(np.abs(measured - covariance)) < 1e-18
    assert np.max(np.abs(cloud.weights @ offsets)) < 1e-15


def test_the_cloud_carries_polarization_by_parallel_transport() -> None:
    from radiosim.core.mmode.solver import gaussian_cloud

    ra, dec = math.radians(10.0), math.radians(-80.0)
    cloud = gaussian_cloud(
        ra_rad=ra,
        dec_rad=dec,
        major_fwhm_rad=math.radians(3.0),
        minor_fwhm_rad=math.radians(1.0),
        position_angle_rad=0.3,
        wavenumber_rad=40.0,
    )
    centre = oracle.icrs_vectors(ra, dec)[None, :]
    north, _ = oracle.north_east(centre)
    moved = oracle.rodrigues(
        np.broadcast_to(north, cloud.directions.shape),
        np.broadcast_to(centre, cloud.directions.shape),
        cloud.directions,
    )
    node_north, node_east = oracle.north_east(cloud.directions)
    expected = np.arctan2(np.sum(moved * node_east, 1), np.sum(moved * node_north, 1))
    assert (
        np.max(np.abs(np.angle(np.exp(1j * (cloud.polarization_angles - expected)))))
        < 1e-13
    )
    # Near the pole the transported North is visibly turned.
    assert np.max(np.abs(expected)) > 1e-2


def test_the_cloud_order_follows_its_error_bound() -> None:
    from radiosim.core.mmode.solver import (
        GAUSSIAN_CLOUD_TOLERANCE,
        gaussian_cloud_order,
    )

    for scale in (0.0, 1e-4, 0.05, 0.5, 2.0, 6.0):
        order = gaussian_cloud_order(scale)
        bound = math.factorial(order) * scale ** (2 * order) / math.factorial(2 * order)
        assert bound <= GAUSSIAN_CLOUD_TOLERANCE
        if order > 1:
            previous = (
                math.factorial(order - 1)
                * scale ** (2 * order - 2)
                / math.factorial(2 * order - 2)
            )
            assert previous > GAUSSIAN_CLOUD_TOLERANCE


# --- the harmonic path against an independent direct sum ------------------------------


@pytest.mark.parametrize(
    ("polarized", "beams"),
    [(False, None), (True, SHORT_DIPOLE)],
    ids=["I", "dipole-pol"],
)
def test_gaussian_mmode_matches_the_independent_polar_quadrature(
    tmp_path: Path, polarized: bool, beams: dict[str, Any] | None
) -> None:
    request = _request(tmp_path, polarized=polarized, beams=beams)
    cube, info = oracle.mmode_horizon_free_cube(request, lmax=24, nside=16)
    kind = "scalar" if beams is None else "dipole"
    expected = oracle.direct_oracle_cube(
        request,
        info["grid"],
        info["frame"],
        sources=_sources(polarized=polarized),
        receptor_frame="celestial",
        beam_kind=kind,
    )
    as_points = oracle.direct_oracle_cube(
        request,
        info["grid"],
        info["frame"],
        sources=_sources(polarized=polarized, gaussian=False),
        receptor_frame="celestial",
        beam_kind=kind,
    )
    assert oracle.relative(cube, expected) < MACHINE_LIMIT
    # The test resolves the Gaussian: it moves the cube by about 1e-3.
    assert oracle.relative(as_points, expected) > 5e-4


def test_a_gaussian_too_extended_for_its_tangent_plane_is_refused_by_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from radiosim.core.mmode import solver
    from radiosim.io.config_resolution import UnsupportedConfigError
    from radiosim.simulator.mmode import (
        MMODE_GAUSSIAN_EXTENT_CODE,
        MMODE_GAUSSIAN_EXTENT_MESSAGE,
    )

    def sentinel(request: Any) -> None:
        raise AssertionError("the solver was entered")

    monkeypatch.setattr(solver, "_mmode_pipeline", sentinel)
    mapping = mmode_mapping(tmp_path, polarized=False)
    sky = tmp_path / "huge.bbs"
    sky.write_text(
        "# (Name, Type, Ra, Dec, I, Q, U, V, ReferenceFrequency='50000000.0', "
        "SpectralIndex='[]', MajorAxis, MinorAxis, Orientation) = format\n\n"
        "huge, GAUSSIAN, 60.0deg, -75.0deg, 1.0, 0, 0, 0, , [0.0], 360000.0, 360000.0, 0\n"
    )
    mapping["sky_model"] = {
        "flux_unit": "Jy",
        "sources": [
            {
                "kind": "bbs",
                "filename": str(sky),
                "gaussian_shape_frame": "source",
            }
        ],
    }
    with pytest.raises(UnsupportedConfigError) as raised:
        Simulator.from_mapping(mapping, base_dir=tmp_path).run(progress=False)
    issues = [
        issue
        for issue in raised.value.issues
        if issue.code == MMODE_GAUSSIAN_EXTENT_CODE
    ]
    assert len(issues) == 1
    assert issues[0].message == MMODE_GAUSSIAN_EXTENT_MESSAGE
    assert "row 0" in str(issues[0].hint)
