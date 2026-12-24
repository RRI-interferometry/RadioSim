"""The full-efield ``E`` maps the celestial ``(North, East)`` basis to the feeds.

A ``uvbeam_peak_common_v1`` file stores each feed's far field as components on
the beam-frame spherical pair, and the frozen conversion ``M`` turns them into
``J_native`` acting on the beam-frame tangent pair ``(-e_theta, +e_az_uv)``.
The sky coherency, however, is stated in the celestial ``(North, East)`` pair,
so a ground-fixed antenna's response needs the per-direction frame change
between the two. These tests hold the whole public path to a first-principles
physical oracle instead of to any production helper:

* the voltage an ideal short dipole along the unit axis ``d_f`` delivers for an
  incident tangent field ``E`` is the Euclidean projection ``v_f = d_f . E``;
  the crossed-ideal-dipole fixture's stored components are exactly pyuvdata's
  ``ShortDipoleBeam`` (East-aligned ``x``, North-aligned ``y``);
* the celestial pair at a source is built from astropy alone: the source's
  pressure-zero ``AltAz`` unit vector ``s``, the catalogue-North tangent from
  a central difference of ``directional_offset_by`` along position angle zero,
  and ``East = North x s`` in ``(East, North, Up)``;
* the coherency is the IAU ``B = (1/2) [[I+Q, U+iV], [U-iV, I-Q]]`` in
  ``(North, East)``, and an autocorrelation (no geometric phase) is
  ``J B J^H`` summed over sources, with ``J[f, k] = d_f . u_k``.

**Tolerance.** Every source is placed on a stored node of the beam grid (the
direction is chosen in the beam frame and carried to ICRS with astropy), where
the accepted bilinear ``az_za_simple`` interpolation is exact. What remains is
the astropy ``AltAz -> ICRS -> AltAz`` round trip (of order ``1e-11`` rad) and
the oracle's own central difference (step ``1e-5`` rad, truncation of order
``1e-10``), so agreement is asserted to ``1e-9`` of the largest expected
magnitude. Before the fix the same comparisons disagree at order one.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import AltAz, SkyCoord
from astropy.utils import iers

from radiosim import Simulator
from radiosim.core.instrument import AntennaId
from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky import create_from_arrays
from radiosim.core.sky.operations import parallel
from tests.fixtures.beamfits import efield_grid_axes, write_efield_beamfits
from tests.fixtures.configs import backend_execution, valid_config_mapping

FULL_EFIELD_NORMALIZATION = "uvbeam_peak_common_v1"

#: The relative agreement bound; see the module docstring.
RELATIVE_TOLERANCE = 1e-9

#: The beam grid: 2 degrees in azimuth, 1 degree in zenith angle.
AZIMUTH_COUNT = 180
ZENITH_COUNT = 91

#: The shipped fixture instrument's geodetic latitude
#: (``tests.fixtures.configs.valid_config_mapping``).
FIXTURE_LATITUDE_RAD = math.radians(-30.72152)

#: Beam-frame stored-grid nodes ``(zenith angle, UVBeam azimuth)`` in degrees,
#: off the meridian and close to the zenith as well as far from it.  UVBeam
#: azimuth is measured from East through North, so ``90`` and ``270`` are the
#: meridian, where the sky-to-beam rotation is ``R(0)`` or ``R(pi)`` and the
#: pre-correction composition happens to agree with the truth.
OFF_MERIDIAN_NODES: tuple[tuple[float, float], ...] = (
    (1.0, 0.0),
    (3.0, 38.0),
    (10.0, 100.0),
    (29.0, 212.0),
    (45.0, 128.0),
    (60.0, 304.0),
)

EAST_AXIS = np.array([1.0, 0.0, 0.0])
NORTH_AXIS = np.array([0.0, 1.0, 0.0])


# --- the oracle ----------------------------------------------------------------


def boresight_rotation(azimuth_offset_deg: float, tilt_deg: float) -> np.ndarray:
    """Return the rigid beam-frame-to-topocentric rotation of a mispointed dish.

    The documented pointing semantics are alt-az kinematics: the beam frame is
    turned about the local vertical by ``azimuth_offset_deg`` (North through
    East) and its boresight is then tilted by ``tilt_deg`` away from the zenith
    toward that azimuth. In ``(East, North, Up)``: ``R = Rz(delta) Rx(t)``
    with ``Rx(t) (0, 0, 1) = (0, sin t, cos t)``.
    """
    delta = math.radians(azimuth_offset_deg)
    tilt = math.radians(tilt_deg)
    turn = np.array(
        [
            [math.cos(delta), math.sin(delta), 0.0],
            [-math.sin(delta), math.cos(delta), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    lift = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, math.cos(tilt), math.sin(tilt)],
            [0.0, -math.sin(tilt), math.cos(tilt)],
        ]
    )
    return turn @ lift


def beam_frame_vector(zenith_deg: float, azimuth_uv_deg: float) -> np.ndarray:
    """Return a beam-frame unit vector from UVBeam ``(za, az)`` (az from East)."""
    zenith = math.radians(zenith_deg)
    azimuth = math.radians(azimuth_uv_deg)
    return np.array(
        [
            math.sin(zenith) * math.cos(azimuth),
            math.sin(zenith) * math.sin(azimuth),
            math.cos(zenith),
        ]
    )


def horizontal_unit_vectors(coordinates: SkyCoord, frame: AltAz) -> np.ndarray:
    """Return astropy ``AltAz`` unit vectors in ``(East, North, Up)``."""
    horizontal = coordinates.transform_to(frame)
    altitude = horizontal.alt.rad
    azimuth = horizontal.az.rad
    return np.stack(
        (
            np.cos(altitude) * np.sin(azimuth),
            np.cos(altitude) * np.cos(azimuth),
            np.sin(altitude),
        ),
        axis=-1,
    )


def celestial_pairs(
    coordinates: SkyCoord, frame: AltAz
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(s, North, East)`` for each source, from astropy alone.

    The pair is the physical rotation of the catalogue basis (owner decision
    R2): the rotation part of the map whose columns are the images of
    catalogue North and East, taken by central differences.
    """
    step = 1e-5
    centre = horizontal_unit_vectors(coordinates, frame)

    def image(angle: float) -> np.ndarray:
        ahead = horizontal_unit_vectors(
            coordinates.directional_offset_by(angle * u.rad, step * u.rad), frame
        )
        behind = horizontal_unit_vectors(
            coordinates.directional_offset_by(angle * u.rad, -step * u.rad), frame
        )
        vector = (ahead - behind) / (2.0 * math.sin(step))
        return vector - np.sum(vector * centre, axis=-1, keepdims=True) * centre

    north_image, east_image = image(0.0), image(math.pi / 2.0)
    first = north_image / np.linalg.norm(north_image, axis=-1, keepdims=True)
    second = np.cross(first, centre)
    angle = np.arctan2(
        np.sum(north_image * second, -1) - np.sum(east_image * first, -1),
        np.sum(north_image * first, -1) + np.sum(east_image * second, -1),
    )
    north = np.cos(angle)[:, None] * first + np.sin(angle)[:, None] * second
    east = np.cross(north, centre)
    return centre, north, east


def coherency(i: float, q: float, u_: float, v: float) -> np.ndarray:
    """Return the IAU ``(North, East)`` coherency with the one-half factor."""
    return 0.5 * np.array([[i + q, u_ + 1j * v], [u_ - 1j * v, i - q]])


def dipole_projection(
    axes: tuple[np.ndarray, np.ndarray],
    north: np.ndarray,
    east: np.ndarray,
) -> np.ndarray:
    """Return ``J[f, k] = d_f . u_k`` for the two ground-referenced dipoles."""
    jones = np.empty((2, 2), dtype=np.complex128)
    for row, axis in enumerate(axes):
        jones[row, 0] = axis @ north
        jones[row, 1] = axis @ east
    return jones


def beam_frame_tangents(
    direction: np.ndarray, rotation: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return the topocentric ``(-e_theta', +e_az_uv')`` at one direction.

    ``-e_theta'`` points from the direction toward the beam-frame zenith and
    ``e_az_uv'`` is the direction of increasing UVBeam azimuth, both in the
    beam frame and carried to the topocentric frame by ``rotation``. This is
    the pair the file's ``J_native`` acts on, used here only for the
    pre-correction control.
    """
    local = rotation.T @ direction
    zenith = math.acos(max(-1.0, min(1.0, float(local[2]))))
    azimuth_uv = math.atan2(float(local[1]), float(local[0]))
    theta_hat = np.array(
        [
            math.cos(zenith) * math.cos(azimuth_uv),
            math.cos(zenith) * math.sin(azimuth_uv),
            -math.sin(zenith),
        ]
    )
    az_uv_hat = np.array([-math.sin(azimuth_uv), math.cos(azimuth_uv), 0.0])
    return rotation @ -theta_hat, rotation @ az_uv_hat


def correlations(matrix: np.ndarray) -> np.ndarray:
    """Return ``(XX, XY, YX, YY)`` of one 2x2 visibility matrix."""
    return np.array([matrix[0, 0], matrix[0, 1], matrix[1, 0], matrix[1, 1]])


# --- the public path -----------------------------------------------------------


@pytest.fixture(scope="module")
def crossed_dipole_beam(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Write one fine-grid crossed-ideal-dipole full-efield transport."""
    azimuth, zenith_angle = efield_grid_axes(AZIMUTH_COUNT, ZENITH_COUNT)
    written = write_efield_beamfits(
        tmp_path_factory.mktemp("crossed-dipole"),
        zenith_angle_rad=zenith_angle,
        azimuth_uv_rad=azimuth,
    )
    return written.path


def efield_beams(
    path: Path,
    *,
    azimuth_offset_deg: float = 0.0,
    tilt_deg: float = 0.0,
) -> dict[str, Any]:
    """Return one ``shared_fits`` full-efield block, optionally mispointed."""
    beams: dict[str, Any] = {
        "mode": "shared_fits",
        "beam": {
            "kind": "fits",
            "angular_interpolation": "bilinear",
            "path": str(path),
            "normalization": FULL_EFIELD_NORMALIZATION,
        },
    }
    if azimuth_offset_deg or tilt_deg:
        beams["pointing"] = {
            "default": {
                "form": "azimuth_tilt",
                "azimuth_offset_deg": azimuth_offset_deg,
                "elevation_offset_deg": tilt_deg,
            }
        }
    return beams


def autocorrelation_mapping(
    tmp_path: Path,
    beams: dict[str, Any],
    *,
    backend: str = "numpy",
) -> dict[str, Any]:
    """One channel, one integration, autocorrelations only."""
    return valid_config_mapping(
        tmp_path,
        beams=beams,
        execution={
            **backend_execution(backend),
            "sky_loading": {"executor": "thread", "max_workers": 1},
        },
        frequency={
            "mode": "explicit",
            "channel_frequencies_hz": [100e6],
            "channel_widths_hz": [1e6],
        },
        obs_time={
            "start_time": "2025-01-01T00:00:00",
            "duration_seconds": 1.0,
            "time_step_seconds": 1.0,
            "exposure_rule": "full_cadence",
        },
        baseline_selection={"correlations": "auto"},
    )


def observation_frame(simulator: Simulator) -> AltAz:
    """Return the pressure-zero ``AltAz`` frame of the run's single sample."""
    (time,) = simulator.config.observation.time_grid.as_astropy()
    simulator._ensure_instrument_state()
    location = simulator.instrument.location
    from astropy.coordinates import EarthLocation

    site = EarthLocation.from_geodetic(
        location.longitude_deg * u.deg,
        location.latitude_deg * u.deg,
        location.height_m * u.m,
    )
    return AltAz(obstime=time, location=site, pressure=0 * u.hPa)


def sources_at_beam_nodes(
    frame: AltAz,
    nodes: tuple[tuple[float, float], ...],
    rotation: np.ndarray,
) -> SkyCoord:
    """Return the ICRS sources that sit on beam-frame grid nodes at ``frame``."""
    vectors = np.array([rotation @ beam_frame_vector(*node) for node in nodes])
    altitude = np.arcsin(np.clip(vectors[:, 2], -1.0, 1.0))
    azimuth = np.arctan2(vectors[:, 0], vectors[:, 1])
    with iers.conf.set_temp("auto_download", False):
        return SkyCoord(
            alt=altitude * u.rad, az=azimuth * u.rad, frame=frame
        ).transform_to("icrs")


def run_point_sky(
    simulator: Simulator,
    monkeypatch: pytest.MonkeyPatch,
    coordinates: SkyCoord,
    stokes: np.ndarray,
) -> np.ndarray:
    """Run one public simulation of these sources; return ``(n_auto, 4)``."""
    sky = create_from_arrays(
        ra_rad=np.asarray(coordinates.ra.rad, dtype=np.float64),
        dec_rad=np.asarray(coordinates.dec.rad, dtype=np.float64),
        flux=np.asarray(stokes[:, 0], dtype=np.float64),
        spectral_index=np.zeros(len(stokes)),
        stokes_q=np.asarray(stokes[:, 1], dtype=np.float64),
        stokes_u=np.asarray(stokes[:, 2], dtype=np.float64),
        stokes_v=np.asarray(stokes[:, 3], dtype=np.float64),
        reference_frequency=100e6,
        precision=PrecisionConfig.double(),
    )
    monkeypatch.setattr(parallel, "_run_one_loader", lambda *args: sky)
    with iers.conf.set_temp("auto_download", False):
        result = simulator.run(progress=False)
    visibilities = np.asarray(result.visibilities)
    assert visibilities.shape[:3] == (1, 2, 1)
    return visibilities[0, :, 0, :]


def oracle(
    coordinates: SkyCoord,
    frame: AltAz,
    stokes: np.ndarray,
    rotation: np.ndarray,
    *,
    pre_correction: bool = False,
) -> np.ndarray:
    """Return the first-principles ``(XX, XY, YX, YY)`` autocorrelation.

    ``pre_correction`` instead applies the dipoles' beam-frame matrix directly
    to the celestial components -- the composition the fix replaced -- and is
    used only as a control.
    """
    with iers.conf.set_temp("auto_download", False):
        centre, north, east = celestial_pairs(coordinates, frame)
    axes = (rotation @ EAST_AXIS, rotation @ NORTH_AXIS)
    total = np.zeros((2, 2), dtype=np.complex128)
    for index in range(len(stokes)):
        if pre_correction:
            first, second = beam_frame_tangents(centre[index], rotation)
            jones = dipole_projection(axes, first, second)
        else:
            jones = dipole_projection(axes, north[index], east[index])
        total += jones @ coherency(*stokes[index]) @ jones.conj().T
    return correlations(total)


def assert_matches(measured: np.ndarray, expected: np.ndarray) -> None:
    """Both autocorrelations equal the oracle to the relative tolerance."""
    scale = float(np.max(np.abs(expected)))
    for row in measured:
        assert float(np.max(np.abs(row - expected))) <= RELATIVE_TOLERANCE * scale


POLARIZED_STOKES = np.array(
    [
        [1.0, 0.6, -0.2, 0.1],
        [2.0, -0.5, 0.9, -0.3],
        [1.5, 0.3, 0.7, 0.2],
        [1.0, -0.8, -0.4, 0.0],
        [3.0, 1.1, 0.6, -0.5],
        [1.2, 0.2, -0.9, 0.3],
    ]
)


# --- (a) the first-principles projection ---------------------------------------


@pytest.mark.parametrize("node", OFF_MERIDIAN_NODES, ids=lambda node: f"{node}")
def test_each_polarized_source_matches_the_dipole_projection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    crossed_dipole_beam: Path,
    node: tuple[float, float],
) -> None:
    """One polarized source per run, on a fixed (mount-less) layout instrument.

    The pre-correction control differs from the truth by order one for every
    polarized node, which is the defect the fix removes.
    """
    simulator = Simulator.from_mapping(
        autocorrelation_mapping(tmp_path, efield_beams(crossed_dipole_beam)),
        base_dir=tmp_path,
    )
    frame = observation_frame(simulator)
    identity = np.eye(3)
    coordinates = sources_at_beam_nodes(frame, (node,), identity)
    stokes = np.array([[1.0, 0.6, -0.5, 0.2]])

    measured = run_point_sky(simulator, monkeypatch, coordinates, stokes)
    expected = oracle(coordinates, frame, stokes, identity)
    assert_matches(measured, expected)
    control = oracle(coordinates, frame, stokes, identity, pre_correction=True)
    assert float(np.max(np.abs(control - expected))) > 1e-2


def test_a_polarized_sky_matches_the_dipole_projection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    crossed_dipole_beam: Path,
) -> None:
    """Six polarized sources at once, summed incoherently by the oracle."""
    simulator = Simulator.from_mapping(
        autocorrelation_mapping(tmp_path, efield_beams(crossed_dipole_beam)),
        base_dir=tmp_path,
    )
    frame = observation_frame(simulator)
    identity = np.eye(3)
    coordinates = sources_at_beam_nodes(frame, OFF_MERIDIAN_NODES, identity)

    measured = run_point_sky(simulator, monkeypatch, coordinates, POLARIZED_STOKES)
    assert_matches(measured, oracle(coordinates, frame, POLARIZED_STOKES, identity))


#: Directions half a cell away from the nodes of both axes, ``(za, az)``.
OFF_NODES: tuple[tuple[float, float], ...] = (
    (0.5, 1.0),
    (1.5, 39.0),
    (2.5, 101.0),
    (3.5, 213.0),
    (4.5, 129.0),
    (2.5, 305.0),
)


@pytest.mark.parametrize(
    ("method", "bound"),
    # Bilinear: the zenith-angle step alone, ``2 (1 deg)**2 / 8`` of a power.
    # Interpolating the turning components would add ``2 (2 deg)**2 / 8``.
    [("bilinear", 2.0 * math.radians(1.0) ** 2 / 8.0), ("bicubic", 1e-8)],
)
def test_sources_between_the_nodes_match_the_dipole_projection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    crossed_dipole_beam: Path,
    method: str,
    bound: float,
) -> None:
    """The public run within five degrees of the zenith, off every node."""
    beams = efield_beams(crossed_dipole_beam)
    beams["beam"]["angular_interpolation"] = method
    simulator = Simulator.from_mapping(
        autocorrelation_mapping(tmp_path, beams), base_dir=tmp_path
    )
    frame = observation_frame(simulator)
    identity = np.eye(3)
    coordinates = sources_at_beam_nodes(frame, OFF_NODES, identity)

    measured = run_point_sky(simulator, monkeypatch, coordinates, POLARIZED_STOKES)
    expected = oracle(coordinates, frame, POLARIZED_STOKES, identity)
    error = float(np.max(np.abs(measured - expected)) / np.max(np.abs(expected)))
    assert error <= 1.05 * bound


# --- (b) a linearly polarized source east of the zenith ------------------------


@pytest.mark.parametrize(
    ("label", "stokes"),
    [("Q", (1.0, 1.0, 0.0, 0.0)), ("U", (1.0, 0.0, 1.0, 0.0))],
)
def test_a_linearly_polarized_source_east_of_zenith_lands_in_the_right_feed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    crossed_dipole_beam: Path,
    label: str,
    stokes: tuple[float, float, float, float],
) -> None:
    """A field along celestial North, ten degrees East of the zenith, couples to
    the North-aligned ``y`` dipole, not to the East-aligned ``x`` one.

    The UVBeam node ``(za, az_uv) = (10, 0)`` is due East.
    """
    simulator = Simulator.from_mapping(
        autocorrelation_mapping(tmp_path, efield_beams(crossed_dipole_beam)),
        base_dir=tmp_path,
    )
    frame = observation_frame(simulator)
    identity = np.eye(3)
    coordinates = sources_at_beam_nodes(frame, ((10.0, 0.0),), identity)
    sky = np.array([stokes])

    measured = run_point_sky(simulator, monkeypatch, coordinates, sky)
    expected = oracle(coordinates, frame, sky, identity)
    assert_matches(measured, expected)
    xx, yy = expected[0].real, expected[3].real
    if label == "Q":
        # The physical answer, independent of RadioSim: almost all of the
        # North-polarized power is in YY.
        assert xx < 0.05 and yy > 0.9
    else:
        # U = 1 is a field along (North + East)/sqrt(2): a large real XY.
        assert expected[1].real > 0.4
    for row in measured:
        assert abs(row[0].real - xx) <= RELATIVE_TOLERANCE
        assert abs(row[3].real - yy) <= RELATIVE_TOLERANCE


# --- (c) single valued and continuous through the zenith -----------------------


def test_the_composed_response_is_single_valued_and_continuous_at_the_zenith(
    tmp_path: Path,
    crossed_dipole_beam: Path,
) -> None:
    """The zenith carries one matrix from every azimuth label, and the response
    approaching it along stored azimuth nodes converges to that matrix.

    For the crossed dipoles and an unrotated linear receptor the matrix is the
    identity: ``C`` is the exchange matrix and the dipoles deliver
    ``x = e_East`` and ``y = e_North`` at the zenith, where the celestial and
    topocentric pairs coincide.
    """
    simulator = Simulator.from_mapping(
        autocorrelation_mapping(tmp_path, efield_beams(crossed_dipole_beam)),
        base_dir=tmp_path,
    )
    with iers.conf.set_temp("auto_download", False):
        simulator.setup()
    system = simulator.beam_system

    def evaluate(altitude: np.ndarray, azimuth: np.ndarray) -> np.ndarray:
        return np.asarray(
            system.evaluate_jones(
                AntennaId(0, "ANT0"),
                altitude_rad=np.asarray(altitude, dtype=np.float64),
                azimuth_rad=np.asarray(azimuth, dtype=np.float64),
                frequency_hz=100e6,
                time_mjd=60676.0,
            )
        )

    labels = np.array([0.0, 0.3, 1.7, 2.9, 4.4, 5.9])
    zenith = evaluate(np.full(labels.size, np.pi / 2.0), labels)
    assert float(np.max(np.abs(zenith - np.eye(2)))) <= 1e-14

    # Stored azimuth nodes, UVBeam azimuth every 2 degrees, as RadioSim azimuth.
    node_azimuth = (np.pi / 2.0 - np.radians([0.0, 46.0, 134.0, 250.0, 318.0])) % (
        2.0 * np.pi
    )
    previous = math.inf
    for zenith_angle in (1e-2, 1e-4, 1e-6):
        approach = evaluate(
            np.full(node_azimuth.size, np.pi / 2.0 - zenith_angle), node_azimuth
        )
        error = float(np.max(np.abs(approach - np.eye(2))))
        assert error <= 2.0 * zenith_angle + 1e-12
        assert error < previous
        previous = error


# --- (d) a pointing offset rotates the polarization basis with the beam --------


@pytest.mark.parametrize(
    ("azimuth_offset_deg", "tilt_deg"),
    [(0.0, 2.0), (30.0, 2.0), (0.0, 15.0)],
)
def test_a_mispointed_beam_projects_onto_the_rotated_dipoles(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    crossed_dipole_beam: Path,
    azimuth_offset_deg: float,
    tilt_deg: float,
) -> None:
    """Sources on beam-frame nodes near the tilted boresight see the dipole axes
    carried by the same rigid rotation as the pattern."""
    simulator = Simulator.from_mapping(
        autocorrelation_mapping(
            tmp_path,
            efield_beams(
                crossed_dipole_beam,
                azimuth_offset_deg=azimuth_offset_deg,
                tilt_deg=tilt_deg,
            ),
        ),
        base_dir=tmp_path,
    )
    frame = observation_frame(simulator)
    rotation = boresight_rotation(azimuth_offset_deg, tilt_deg)
    nodes = ((1.0, 0.0), (2.0, 90.0), (4.0, 214.0), (20.0, 300.0))
    coordinates = sources_at_beam_nodes(frame, nodes, rotation)
    stokes = POLARIZED_STOKES[: len(nodes)]

    measured = run_point_sky(simulator, monkeypatch, coordinates, stokes)
    expected = oracle(coordinates, frame, stokes, rotation)
    assert_matches(measured, expected)
    control = oracle(coordinates, frame, stokes, rotation, pre_correction=True)
    assert float(np.max(np.abs(control - expected))) > 1e-2


def test_a_q_source_at_the_tilted_boresight_lands_in_the_north_dipole(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    crossed_dipole_beam: Path,
) -> None:
    """One degree beam-frame East of a 2-degree-tilted boresight, a
    North-polarized source is all ``YY``; the pre-correction composition put it
    in ``XX`` there."""
    simulator = Simulator.from_mapping(
        autocorrelation_mapping(
            tmp_path, efield_beams(crossed_dipole_beam, tilt_deg=2.0)
        ),
        base_dir=tmp_path,
    )
    frame = observation_frame(simulator)
    rotation = boresight_rotation(0.0, 2.0)
    coordinates = sources_at_beam_nodes(frame, ((1.0, 0.0),), rotation)
    stokes = np.array([[1.0, 1.0, 0.0, 0.0]])

    measured = run_point_sky(simulator, monkeypatch, coordinates, stokes)
    expected = oracle(coordinates, frame, stokes, rotation)
    assert expected[0].real < 1e-2 and expected[3].real > 0.99
    assert_matches(measured, expected)


# --- (e) no double rotation: P and a full-efield beam never meet ---------------


@pytest.mark.parametrize(
    ("mount_type", "jones"),
    [
        ("alt-az", None),
        ("alt-az+nasmyth-r", None),
        ("alt-az+nasmyth-l", None),
        ("equatorial", None),
    ],
)
def test_a_full_efield_beam_on_a_non_fixed_mount_is_rejected_at_setup(
    tmp_path: Path,
    crossed_dipole_beam: Path,
    mount_type: str,
    jones: dict[str, Any] | None,
) -> None:
    """The file declares a fixed mount and ``E`` already carries the complete
    field rotation, so a rotating mount -- whose required ``P`` would rotate a
    second time -- and an equatorial one are both rejected, naming the antenna,
    the mount, and the reason."""
    from radiosim.core.beam import FullEfieldMountError
    from tests.unit.test_core.test_jones_resolution import simulator_for

    simulator = simulator_for(
        tmp_path,
        jones,
        mount_types=mount_type,
        beams=efield_beams(crossed_dipole_beam),
    )
    with pytest.raises(FullEfieldMountError) as error:
        simulator.setup()
    message = str(error.value)
    assert "number=0" in message
    assert repr(mount_type) in message
    assert "second time through the P term" in message


def test_a_full_efield_beam_on_an_explicitly_fixed_mount_matches_no_mount(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    crossed_dipole_beam: Path,
) -> None:
    """``fixed`` and an unspecified mount are one case, bit for bit."""
    from tests.unit.test_core.test_jones_resolution import simulator_for

    results = {}
    for label, mounts in (("none", None), ("fixed", "fixed")):
        root = tmp_path / label
        root.mkdir()
        simulator = simulator_for(
            root,
            None,
            mount_types=mounts,
            beams=efield_beams(crossed_dipole_beam),
            execution={
                "backend": "numpy",
                "sky_loading": {"executor": "thread", "max_workers": 1},
            },
            frequency={
                "mode": "explicit",
                "channel_frequencies_hz": [100e6],
                "channel_widths_hz": [1e6],
            },
            obs_time={
                "start_time": "2025-01-01T00:00:00",
                "duration_seconds": 1.0,
                "time_step_seconds": 1.0,
                "exposure_rule": "full_cadence",
            },
            baseline_selection={"correlations": "auto"},
        )
        frame = observation_frame(simulator)
        coordinates = sources_at_beam_nodes(frame, OFF_MERIDIAN_NODES, np.eye(3))
        results[label] = run_point_sky(
            simulator, monkeypatch, coordinates, POLARIZED_STOKES
        )
        expected = oracle(coordinates, frame, POLARIZED_STOKES, np.eye(3))
        assert_matches(results[label], expected)
    assert np.array_equal(results["none"], results["fixed"])


# --- (f) backend parity --------------------------------------------------------


@pytest.mark.parametrize("backend", ["jax", "dask"])
def test_the_polarized_full_efield_response_agrees_across_backends(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    crossed_dipole_beam: Path,
    backend: str,
) -> None:
    """JAX-CPU within ``rtol = 1e-12`` of NumPy, Dask bit-identical, and both on
    the oracle -- including a mispointed beam."""
    results = {}
    for name in ("numpy", backend):
        root = tmp_path / name
        root.mkdir()
        simulator = Simulator.from_mapping(
            autocorrelation_mapping(
                root,
                efield_beams(
                    crossed_dipole_beam, azimuth_offset_deg=30.0, tilt_deg=2.0
                ),
                backend=name,
            ),
            base_dir=root,
        )
        frame = observation_frame(simulator)
        rotation = boresight_rotation(30.0, 2.0)
        coordinates = sources_at_beam_nodes(frame, OFF_MERIDIAN_NODES, rotation)
        results[name] = run_point_sky(
            simulator, monkeypatch, coordinates, POLARIZED_STOKES
        )
        assert_matches(
            results[name], oracle(coordinates, frame, POLARIZED_STOKES, rotation)
        )
    if backend == "dask":
        assert np.array_equal(results["numpy"], results["dask"])
    else:
        np.testing.assert_allclose(
            results[backend], results["numpy"], rtol=1e-12, atol=1e-14
        )


# --- (g) Stokes I and V are untouched ------------------------------------------


def test_stokes_i_and_v_are_unchanged_by_the_sky_frame_rotation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    crossed_dipole_beam: Path,
) -> None:
    """For ``Q = U = 0`` the coherency ``(I 1 - V sigma_y) / 2`` commutes with
    every real rotation, so the corrected and the pre-correction compositions
    agree exactly, and the run matches both."""
    simulator = Simulator.from_mapping(
        autocorrelation_mapping(tmp_path, efield_beams(crossed_dipole_beam)),
        base_dir=tmp_path,
    )
    frame = observation_frame(simulator)
    identity = np.eye(3)
    coordinates = sources_at_beam_nodes(frame, OFF_MERIDIAN_NODES, identity)
    stokes = np.array(POLARIZED_STOKES, copy=True)
    stokes[:, 1:3] = 0.0

    measured = run_point_sky(simulator, monkeypatch, coordinates, stokes)
    corrected = oracle(coordinates, frame, stokes, identity)
    previous = oracle(coordinates, frame, stokes, identity, pre_correction=True)
    assert float(np.max(np.abs(corrected - previous))) <= 1e-12 * float(
        np.max(np.abs(corrected))
    )
    assert_matches(measured, corrected)
    assert_matches(measured, previous)
