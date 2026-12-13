"""Independent oracles for the m-mode receptor frames, Q/U transport and Gaussians.

The m-mode forward model is checked in its horizon-free form (the solver's own
tier-1a ablation): without the horizon step the kernel is smooth wherever the
physics is, so the harmonic sum converges to the direct sum at machine
precision once ``lmax`` covers the kernel's band, and any residual above that
is a modelling error rather than truncation.

What the oracle shares with the code under test is only the model definition:
the frozen frame object (its anchor attitude and topocentric axes), the scalar
beam pattern ``e(alt, az)`` and the resolved receptor matrices ``H C`` (direct
solver code that this change does not touch).  Everything this change adds is
computed here independently:

* the aberration of the moving site, and the parallel transport of the
  coherency's North along it;
* receptor frames from 3D vectors (the vertical circle for ``az_za``,
  Ludwig's third definition about the zenith for ``ludwig3``, ground dipoles
  for the short dipole), expressed in the frozen celestial pair built from the
  CIRS pole;
* the ICRS-to-CIRS North angle from Richardson central differences of Astropy
  positions;
* a Gaussian source as a polar quadrature in its whitened tangent plane, with
  polarization carried to each node by an explicit Rodrigues rotation.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

_C = 299792458.0

#: The rate of the Earth rotation angle in rad/s, 2 pi 1.00273781191135448 / 86400.
_EARTH_RATE = 7.29211514670698e-05


def unit(vectors: np.ndarray) -> np.ndarray:
    """Return row-normalized vectors."""
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)


def icrs_vectors(ra: Any, dec: Any) -> np.ndarray:
    """Return ICRS unit vectors of right ascension and declination (radians)."""
    ra = np.asarray(ra, dtype=float)
    dec = np.asarray(dec, dtype=float)
    return np.stack(
        (np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)), axis=-1
    )


def north_east(vectors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the equatorial North and East unit vectors at each direction."""
    pole = np.array([0.0, 0.0, 1.0])
    east = unit(np.cross(pole, vectors))
    return np.cross(vectors, east), east


def aberrated(enu: np.ndarray, location: Any) -> np.ndarray:
    """Return the directions seen by a site carried East by the Earth's rotation.

    The vector form of relativistic aberration for a velocity ``v`` (in units
    of ``c``), with the speed from the site's distance to the rotation axis.
    """
    speed = _EARTH_RATE * math.hypot(
        float(location.x.to_value("m")), float(location.y.to_value("m"))
    )
    velocity = np.array([speed / _C, 0.0, 0.0])
    gamma = 1.0 / math.sqrt(1.0 - float(velocity @ velocity))
    along = (enu @ velocity)[:, None]
    return (enu / gamma + velocity + along * velocity * gamma / (gamma + 1.0)) / (
        1.0 + along
    )


def frozen_setup(request: Any) -> tuple[Any, Any, Any]:
    """Return the run's era grid, frozen frame and kernel context."""
    from radiosim.core.mmode import solver
    from radiosim.core.mmode.frame import build_frozen_frame

    grid = request.era_grid
    longitude, latitude, height = solver._site_geodetic(  # pyright: ignore[reportPrivateUsage]
        request.location
    )
    frame = build_frozen_frame(
        start_time=grid.start_time_iso,
        longitude_deg=longitude,
        latitude_deg=latitude,
        height_m=height,
    )
    context = solver._kernel_context(request, frame, grid)  # pyright: ignore[reportPrivateUsage]
    return grid, frame, context


def mmode_horizon_free_cube(
    request: Any, *, lmax: int, nside: int
) -> tuple[np.ndarray, dict[str, Any]]:
    """Return the horizon-free harmonic cube through the solver's own path.

    Frame, kernel context, point resolution, transfer, sky coefficients and
    synthesis are the production code objects; only the certificate and the
    gate tiers are left out.
    """
    from radiosim.core.mmode import solver
    from radiosim.core.mmode.harmonics import (
        polarized_packed_block_table,
        scalar_packed_block_table,
    )
    from radiosim.core.mmode.types import MMODE_EXPANSION_TANGENT_FRAME

    grid, frame, context = frozen_setup(request)
    cirs, stokes, icrs = solver._resolve_point_component(  # pyright: ignore[reportPrivateUsage]
        request, frame, context, lmax=lmax
    )
    # A HEALPix payload's pixels join the point rows: the coefficients are
    # linear in the rows, so the concatenation is the production sum.
    native_cirs, native_stokes, _native_icrs = solver._resolve_native_component(  # pyright: ignore[reportPrivateUsage]
        request, frame, context
    )
    cirs = np.concatenate((cirs, native_cirs))
    stokes = np.concatenate((stokes, native_stokes))
    polarized = solver._payload_is_polarized(stokes)  # pyright: ignore[reportPrivateUsage]
    # The quadrature's 4 * nside azimuths resolve |m| < 2 * nside only.
    mmax = min(lmax, 2 * nside - 1)
    table = (
        polarized_packed_block_table(lmax=lmax, mmax=mmax)
        if polarized
        else scalar_packed_block_table(lmax=lmax, mmax=mmax)
    )
    transfer = solver.build_production_transfer(
        context=context, frame=frame, nside=nside, table=table, horizon=False
    )
    if polarized:
        sky = solver.polarized_point_sky_coefficients(
            table=table,
            cirs=cirs,
            stokes_per_frequency=stokes,
            tangent_frame=MMODE_EXPANSION_TANGENT_FRAME,
        )
    else:
        sky = solver.point_sky_coefficients(
            table=table, cirs=cirs, flux_per_frequency=stokes[:, :, 0].T
        )
    cube = solver.contract_and_synthesize(
        grid=grid, table=table, transfer=transfer, sky=sky, mmax=mmax
    )
    return cube, {
        "grid": grid,
        "frame": frame,
        "context": context,
        "cirs": cirs,
        "stokes": stokes,
    }


def astropy_cirs(frame: Any, vectors: np.ndarray) -> np.ndarray:
    """Return CIRS(t0) unit vectors of ICRS unit vectors, through Astropy."""
    from astropy.coordinates import CartesianRepresentation, SkyCoord

    from radiosim.core.mmode.time import installed_iers_context

    with installed_iers_context():
        coordinates = SkyCoord(
            CartesianRepresentation(vectors[:, 0], vectors[:, 1], vectors[:, 2]),
            frame="icrs",
        )
        moved = coordinates.transform_to(frame.cirs_frame.astropy_frame)
        cartesian = np.asarray(moved.cartesian.xyz.value, dtype=float).T
    return unit(cartesian)


def cirs_north_angle(
    frame: Any, vectors: np.ndarray, step: float = 1e-4
) -> tuple[np.ndarray, np.ndarray]:
    """Return the rotation of each ICRS basis into its CIRS basis, and the CIRS vectors.

    Richardson-extrapolated central differences of Astropy positions along the
    great circles through ICRS North and East give the images of both basis
    vectors; the angle is the rotation part of that 2x2 map in the CIRS
    North/East basis, ``atan2(c - b, a + d)``, written out here from the
    images rather than taken from the code under test.
    """
    north, east = north_east(vectors)

    def difference(direction: np.ndarray, size: float) -> np.ndarray:
        plus = astropy_cirs(
            frame, vectors * math.cos(size) + direction * math.sin(size)
        )
        minus = astropy_cirs(
            frame, vectors * math.cos(size) - direction * math.sin(size)
        )
        return (plus - minus) / (2.0 * math.sin(size))

    def image(direction: np.ndarray) -> np.ndarray:
        return (
            4.0 * difference(direction, step / 2.0) - difference(direction, step)
        ) / 3.0

    north_image, east_image = image(north), image(east)
    centre = astropy_cirs(frame, vectors)
    pole = np.array([0.0, 0.0, 1.0])
    cirs_north = unit(pole - centre[:, 2:3] * centre)
    cirs_east = np.cross(cirs_north, centre)
    a = np.sum(north_image * cirs_north, axis=-1)
    c = np.sum(north_image * cirs_east, axis=-1)
    b = np.sum(east_image * cirs_north, axis=-1)
    d = np.sum(east_image * cirs_east, axis=-1)
    return np.arctan2(c - b, a + d), centre


def rodrigues(vector: np.ndarray, start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """Rotate ``vector`` by the great-circle rotation carrying ``start`` to ``end``."""
    axis = np.cross(start, end)
    sine = np.linalg.norm(axis, axis=-1, keepdims=True)
    cosine = np.sum(start * end, axis=-1, keepdims=True)
    safe = np.where(sine > 0.0, sine, 1.0)
    axis = np.where(sine > 0.0, axis / safe, 0.0)
    return (
        vector * cosine
        + np.cross(axis, vector) * sine
        + axis * np.sum(axis * vector, axis=-1, keepdims=True) * (1.0 - cosine)
    )


def gaussian_polar_nodes(
    ra: float,
    dec: float,
    fwhm_major: float,
    fwhm_minor: float,
    position_angle: float,
    *,
    radial_nodes: int = 40,
    angular_nodes: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return a polar quadrature of the orthographic Gaussian source.

    Gauss-Legendre in the whitened radius on ``[0, 9]`` and the trapezoid rule
    in angle.  Returns ICRS node vectors, weights (summing to one up to the
    ``exp(-40.5)`` tail) and, per node, the position angle of the centre's
    ICRS North carried there by Rodrigues rotation, in the node's ICRS basis.
    """
    factor = 1.0 / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    sigma_major, sigma_minor = fwhm_major * factor, fwhm_minor * factor
    limit = 9.0
    x, w = np.polynomial.legendre.leggauss(radial_nodes)
    radius = 0.5 * limit * (x + 1.0)
    radial_weight = 0.5 * limit * w * radius * np.exp(-0.5 * radius**2) / (2 * math.pi)
    angle = 2.0 * math.pi * np.arange(angular_nodes) / angular_nodes
    radius_grid, angle_grid = np.meshgrid(radius, angle, indexing="ij")
    weights = np.outer(
        radial_weight, np.full(angular_nodes, 2 * math.pi / angular_nodes)
    )
    along_major = (sigma_major * radius_grid * np.cos(angle_grid)).ravel()
    along_minor = (sigma_minor * radius_grid * np.sin(angle_grid)).ravel()
    east = along_major * math.sin(position_angle) + along_minor * math.cos(
        position_angle
    )
    north = along_major * math.cos(position_angle) - along_minor * math.sin(
        position_angle
    )
    centre = icrs_vectors(ra, dec)[None, :]
    centre_north, centre_east = north_east(centre)
    nodes = unit(
        np.sqrt(1.0 - east**2 - north**2)[:, None] * centre
        + east[:, None] * centre_east
        + north[:, None] * centre_north
    )
    moved = rodrigues(
        np.broadcast_to(centre_north, nodes.shape),
        np.broadcast_to(centre, nodes.shape),
        nodes,
    )
    node_north, node_east = north_east(nodes)
    angles = np.arctan2(
        np.sum(moved * node_east, axis=-1), np.sum(moved * node_north, axis=-1)
    )
    return nodes, weights.ravel(), angles


def direct_oracle_cube(
    request: Any,
    grid: Any,
    frame: Any,
    *,
    sources: list[dict[str, Any]],
    receptor_frame: str,
    beam_kind: str = "scalar",
    dipole_feed_rotation: tuple[float, ...] | None = None,
    gauss_legendre: int = 16,
) -> np.ndarray:
    """Return the horizon-free frozen-frame direct sum, independently built.

    ``sources`` hold ``ra``, ``dec`` (radians), ``stokes`` (``(F, 4)`` IAU
    ``I, Q, U, V`` in each source's ICRS basis) and ``gauss`` (``None`` or
    ``(fwhm_major, fwhm_minor, position_angle)`` in radians).  The receptor
    frame is one of ``celestial``, ``az_za`` or ``ludwig3`` for unspecified
    mounts with a zenith boresight; ``beam_kind`` is ``scalar`` (the scalar
    pattern of each antenna's beam) or ``dipole`` (ground dipoles at each
    antenna's feed rotation).  Exposures are averaged with Gauss-Legendre in
    ERA turn; the beam is sampled at ``abs(alt)`` and the dipole field is used
    as it is, everywhere.
    """
    from radiosim.core.beam.runtime import AntennaId
    from radiosim.core.mmode.transfer import resolved_receptor_matrices

    instrument = request.instrument
    frequencies = np.asarray(request.frequencies, dtype=float)
    pairs = [
        (instrument.row_index_by_number[a], instrument.row_index_by_number[b])
        for a, b in instrument.selected_pairs
    ]
    baselines = np.asarray(instrument.baseline_vectors_enu_m, dtype=float)
    receptor = resolved_receptor_matrices(
        receptors=request.receptors, instrument=instrument
    )
    antennas = [
        AntennaId(number, name)
        for number, name in zip(
            instrument.antenna_numbers, instrument.antenna_names, strict=True
        )
    ]

    directions: list[np.ndarray] = []
    payloads: list[np.ndarray] = []
    for source in sources:
        stokes = np.asarray(source["stokes"], dtype=float)
        if source.get("gauss") is None:
            nodes = icrs_vectors(source["ra"], source["dec"])[None, :]
            weights, transport = np.ones(1), np.zeros(1)
        else:
            nodes, weights, transport = gaussian_polar_nodes(
                source["ra"], source["dec"], *source["gauss"]
            )
        angle, cirs = cirs_north_angle(frame, nodes)
        linear = (stokes[None, :, 1] + 1j * stokes[None, :, 2]) * np.exp(
            2j * (transport + angle)
        )[:, None]
        payload = np.empty((nodes.shape[0], stokes.shape[0], 4))
        payload[:, :, 0] = stokes[None, :, 0]
        payload[:, :, 1] = linear.real
        payload[:, :, 2] = linear.imag
        payload[:, :, 3] = stokes[None, :, 3]
        directions.append(cirs)
        payloads.append(payload * weights[:, None, None])
    cirs_all = np.concatenate(directions)
    stokes_all = np.concatenate(payloads)

    axes = np.stack(
        (frame.local_east_itrs, frame.local_north_itrs, frame.local_up_itrs)
    ).astype(float)
    anchor = np.asarray(frame.cirs_to_itrs_anchor, dtype=float)
    pole = axes @ (anchor @ np.array([0.0, 0.0, 1.0]))
    up = np.array([0.0, 0.0, 1.0])
    nodes_gl, weights_gl = np.polynomial.legendre.leggauss(gauss_legendre)
    width = float(grid.exposure_width)
    output = np.zeros((len(grid), len(pairs), frequencies.size, 4), dtype=complex)
    for sample in range(len(grid)):
        centre_turn = float(grid.center_turn(sample))
        for node, weight in zip(nodes_gl, weights_gl, strict=True):
            phase = 2.0 * math.pi * (centre_turn + 0.5 * width * node)
            cosine, sine = math.cos(phase), math.sin(phase)
            spin = np.array([[cosine, sine, 0.0], [-sine, cosine, 0.0], [0, 0, 1.0]])
            geometric = (cirs_all @ (anchor @ spin).T) @ axes.T
            enu = aberrated(geometric, request.location)
            altitude = np.arcsin(np.clip(enu[:, 2], -1.0, 1.0))
            azimuth = np.arctan2(enu[:, 0], enu[:, 1])
            frozen_north = rodrigues(
                unit(pole - (geometric @ pole)[:, None] * geometric), geometric, enu
            )
            frozen_east = np.cross(frozen_north, enu)
            if receptor_frame == "celestial":
                frame_north, frame_east = frozen_north, frozen_east
            elif receptor_frame == "az_za":
                frame_north = unit(up - enu[:, 2:3] * enu)
                frame_east = np.cross(frame_north, enu)
            elif receptor_frame == "ludwig3":
                theta = np.arccos(np.clip(enu[:, 2], -1.0, 1.0))
                phi = np.arctan2(enu[:, 0], enu[:, 1])
                theta_hat = np.stack(
                    (
                        np.cos(theta) * np.sin(phi),
                        np.cos(theta) * np.cos(phi),
                        -np.sin(theta),
                    ),
                    axis=-1,
                )
                phi_hat = np.stack(
                    (np.cos(phi), -np.sin(phi), np.zeros_like(phi)), axis=-1
                )
                frame_north = (
                    np.cos(phi)[:, None] * theta_hat - np.sin(phi)[:, None] * phi_hat
                )
                frame_east = np.cross(frame_north, enu)
            else:
                raise ValueError(receptor_frame)
            to_frame = np.stack(
                (
                    np.stack(
                        (
                            np.sum(frame_north * frozen_north, -1),
                            np.sum(frame_north * frozen_east, -1),
                        ),
                        -1,
                    ),
                    np.stack(
                        (
                            np.sum(frame_east * frozen_north, -1),
                            np.sum(frame_east * frozen_east, -1),
                        ),
                        -1,
                    ),
                ),
                -2,
            )
            for channel, frequency in enumerate(frequencies):
                jones = []
                for row, antenna in enumerate(antennas):
                    if beam_kind == "scalar":
                        pattern = np.asarray(
                            request.beam_system.evaluate_jones(
                                antenna,
                                altitude_rad=np.abs(altitude),
                                azimuth_rad=azimuth,
                                frequency_hz=float(frequency),
                                time_mjd=60676.0,
                            )
                        )[:, 0, 0]
                        jones.append(
                            receptor[row][None] @ (pattern[:, None, None] * to_frame)
                        )
                    else:
                        chi = (
                            0.0
                            if dipole_feed_rotation is None
                            else dipole_feed_rotation[row]
                        )
                        dipole_x = np.array([math.cos(chi), -math.sin(chi), 0.0])
                        dipole_y = np.array([math.sin(chi), math.cos(chi), 0.0])
                        jones.append(
                            np.stack(
                                (
                                    np.stack(
                                        (
                                            frozen_north @ dipole_x,
                                            frozen_east @ dipole_x,
                                        ),
                                        -1,
                                    ),
                                    np.stack(
                                        (
                                            frozen_north @ dipole_y,
                                            frozen_east @ dipole_y,
                                        ),
                                        -1,
                                    ),
                                ),
                                -2,
                            )
                        )
                uvw = baselines * frequency / _C
                i, q, u, v = (stokes_all[:, channel, k] for k in range(4))
                coherency = 0.5 * np.stack(
                    (
                        np.stack((i + q, u + 1j * v), -1),
                        np.stack((u - 1j * v, i - q), -1),
                    ),
                    -2,
                )
                for index, (first, second) in enumerate(pairs):
                    fringe = np.exp(-2j * math.pi * (enu @ uvw[index] - uvw[index, 2]))
                    cells = (
                        jones[first]
                        @ coherency
                        @ np.conj(np.swapaxes(jones[second], 1, 2))
                    )
                    output[sample, index, channel] += (
                        0.5
                        * weight
                        * np.einsum("s,sc->c", fringe, cells.reshape(-1, 4))
                    )
    return output


def relative(actual: np.ndarray, expected: np.ndarray) -> float:
    """Return ``max|actual - expected| / max|expected|``."""
    return float(np.max(np.abs(actual - expected)) / np.max(np.abs(expected)))
