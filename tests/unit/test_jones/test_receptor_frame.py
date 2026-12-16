"""The receptor frame of a scalar beam (owner decisions D01 and D02).

The oracle is plain 3-vector geometry in topocentric (East, North, Up), with
no RadioSim code in it:

* the celestial North tangent at a direction ``s`` is ``p - (p.s) s``
  normalised, ``p`` the site's celestial pole, and East is ``N x s``;
* ``az_za``: the ``X`` receptor lies along minus the local azimuth unit vector
  (azimuth North through East), ``Y`` up the vertical circle;
* ``ludwig3``: Ludwig's third co-polar vector of a feed whose reference axis is
  the beam frame's East, ``cos(phi) th - sin(phi) ph`` with ``(th, phi)`` the
  direction's polar angles about the boresight.

RadioSim's ``P = R(beta)`` puts the ``X`` receptor at ``-beta`` measured from
celestial East toward North (``C P = M R(chi + beta)``, ``X`` the second row of
``R`` before the swap), so each test compares ``-beta`` with the oracle angle.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from radiosim.core.instrument import AntennaId
from radiosim.core.jones.directions import DirectionBatch
from radiosim.core.jones.parallactic import ParallacticAngleJones
from radiosim.core.receptor import (
    ParkedFeedAngleError,
    ReceptorFrameAntenna,
    ReceptorFrameDomainError,
    ReceptorFrameRequiredError,
)
from tests.fixtures.configs import frame_section

LATITUDE_RAD = math.radians(-30.72152)


def _batch(altitude: np.ndarray, azimuth: np.ndarray) -> DirectionBatch:
    return DirectionBatch.from_horizontal(
        alt_rad=altitude,
        az_rad=azimuth,
        dir_l=np.cos(altitude) * np.sin(azimuth),
        dir_m=np.cos(altitude) * np.cos(azimuth),
        dir_n=np.sin(altitude),
        latitude_rad=LATITUDE_RAD,
        local_sidereal_time_rad=0.4,
    )


def _directions(count: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    altitude = np.arcsin(rng.uniform(0.01, 1.0, count))
    azimuth = rng.uniform(0.0, 2.0 * np.pi, count)
    return altitude, azimuth


def _enu(altitude: float, azimuth: float) -> np.ndarray:
    return np.array(
        [
            math.cos(altitude) * math.sin(azimuth),
            math.cos(altitude) * math.cos(azimuth),
            math.sin(altitude),
        ]
    )


def _angle_from_celestial_east(vector: np.ndarray, direction: np.ndarray) -> float:
    pole = np.array([0.0, math.cos(LATITUDE_RAD), math.sin(LATITUDE_RAD)])
    north = pole - (pole @ direction) * direction
    north /= np.linalg.norm(north)
    east = np.cross(north, direction)
    return math.atan2(vector @ north, vector @ east)


def _beam_axes(azimuth_offset_rad: float, tilt_rad: float) -> np.ndarray:
    """Rows: the beam frame's East, North and Up axes in topocentric ENU."""
    rotate = np.array(
        [
            [math.cos(azimuth_offset_rad), -math.sin(azimuth_offset_rad), 0.0],
            [math.sin(azimuth_offset_rad), math.cos(azimuth_offset_rad), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    tip = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, math.cos(tilt_rad), -math.sin(tilt_rad)],
            [0.0, math.sin(tilt_rad), math.cos(tilt_rad)],
        ]
    )
    return tip @ rotate


def _ludwig3_x(
    direction: np.ndarray, axes: np.ndarray, reference_rad: float
) -> np.ndarray:
    """Ludwig-3 co-polar vector of a feed at ``reference_rad`` from beam East."""
    x_axis, y_axis, z_axis = axes
    local = axes @ direction
    theta = math.acos(min(1.0, max(-1.0, float(local[2]))))
    phi = math.atan2(local[1], local[0]) - reference_rad
    cos_ref, sin_ref = math.cos(reference_rad), math.sin(reference_rad)
    x_ref = cos_ref * x_axis + sin_ref * y_axis
    y_ref = -sin_ref * x_axis + cos_ref * y_axis
    th = (
        math.cos(theta) * math.cos(phi) * x_ref
        + math.cos(theta) * math.sin(phi) * y_ref
        - math.sin(theta) * z_axis
    )
    ph = -math.sin(phi) * x_ref + math.cos(phi) * y_ref
    return math.cos(phi) * th - math.sin(phi) * ph


def _pointing(azimuth_deg: float, tilt_deg: float) -> Any:
    from radiosim.core.beam.models import ResolvedPointingOffset

    if azimuth_deg == 0.0 and tilt_deg == 0.0:
        return None
    return ResolvedPointingOffset(math.radians(azimuth_deg), math.radians(tilt_deg))


def _entry(
    *,
    mount: str | None = "fixed",
    pointing: Any = None,
    parked: float | None = None,
    rotated: bool = True,
) -> ReceptorFrameAntenna:
    return ReceptorFrameAntenna(
        antenna_id=AntennaId(0, "A0"),
        rotated=rotated,
        mount_type=mount,
        pointing=pointing,
        parked_feed_angle_rad=parked,
        zenith_boresight=pointing is None or pointing.elevation_offset_rad == 0.0,
    )


def _wrapped(angle: float) -> float:
    return abs(math.remainder(angle, 2.0 * math.pi))


@pytest.mark.parametrize(
    ("azimuth_deg", "tilt_deg"),
    [(0.0, 0.0), (40.0, 0.0), (0.0, 20.0), (125.0, 35.0), (-70.0, 60.0)],
)
def test_ludwig3_matches_the_vector_ludwig3_copolar_axis(
    azimuth_deg: float, tilt_deg: float
) -> None:
    pointing = _pointing(azimuth_deg, tilt_deg)
    axes = _beam_axes(math.radians(azimuth_deg), math.radians(tilt_deg))
    altitude, azimuth = _directions(3000, seed=7)
    altitude[0] = np.pi / 2.0  # the exact zenith is regular in this frame
    term = ParallacticAngleJones(
        latitude_rad=LATITUDE_RAD,
        frame="ludwig3",
        antennas=[_entry(pointing=pointing)],
    )
    beta = term.field_angles(0, _batch(altitude, azimuth))
    worst = 0.0
    for index in range(altitude.size):
        direction = _enu(altitude[index], azimuth[index])
        if direction @ axes[2] > 1.0 - 1e-12:
            continue  # the oracle's own phi is undefined on the boresight
        expected = _angle_from_celestial_east(
            _ludwig3_x(direction, axes, 0.0), direction
        )
        worst = max(worst, _wrapped(-beta[index] - expected))
    assert worst < 3e-14, worst


def test_ludwig3_is_regular_and_ground_fixed_at_a_zenith_boresight() -> None:
    """At the zenith ``X`` is ground East: ``beta`` is exactly zero there."""
    term = ParallacticAngleJones(
        latitude_rad=LATITUDE_RAD, frame="ludwig3", antennas=[_entry()]
    )
    azimuth = np.linspace(0.0, 2.0 * np.pi, 9)
    beta = term.field_angles(0, _batch(np.full(9, np.pi / 2.0), azimuth))
    assert np.all(np.abs(np.remainder(beta + np.pi, 2.0 * np.pi) - np.pi) < 1e-15)


def test_ludwig3_parked_angle_turns_the_feed_frame_about_the_zenith() -> None:
    """A parked feed angle ``gamma`` is Ludwig-3 about a reference turned by it.

    ``gamma`` is measured like ``feed_rotation_deg``, North through East, so
    the reference axis sits at ``-gamma`` from East in the East-to-North sense.
    """
    gamma = math.radians(37.0)
    altitude, azimuth = _directions(2000, seed=3)
    term = ParallacticAngleJones(
        latitude_rad=LATITUDE_RAD,
        frame="ludwig3",
        antennas=[_entry(mount="alt-az", parked=gamma)],
    )
    beta = term.field_angles(0, _batch(altitude, azimuth))
    axes = np.eye(3)
    worst = 0.0
    for index in range(altitude.size):
        direction = _enu(altitude[index], azimuth[index])
        expected = _angle_from_celestial_east(
            _ludwig3_x(direction, axes, -gamma), direction
        )
        worst = max(worst, _wrapped(-beta[index] - expected))
    assert worst < 5e-15, worst


@pytest.mark.parametrize(
    ("mount", "sign"), [("alt-az+nasmyth-r", 1.0), ("alt-az+nasmyth-l", -1.0)]
)
def test_ludwig3_nasmyth_adds_the_signed_boresight_elevation(
    mount: str, sign: float
) -> None:
    pointing = _pointing(30.0, 25.0)
    altitude, azimuth = _directions(50, seed=9)
    batch = _batch(altitude, azimuth)
    plain = ParallacticAngleJones(
        latitude_rad=LATITUDE_RAD,
        frame="ludwig3",
        antennas=[_entry(mount="alt-az", pointing=pointing)],
    ).field_angles(0, batch)
    nasmyth = ParallacticAngleJones(
        latitude_rad=LATITUDE_RAD,
        frame="ludwig3",
        antennas=[_entry(mount=mount, pointing=pointing)],
    ).field_angles(0, batch)
    np.testing.assert_allclose(
        nasmyth - plain, sign * math.radians(90.0 - 25.0), rtol=0.0, atol=2e-15
    )


@pytest.mark.parametrize("mount", ["fixed", None, "alt-az"])
def test_az_za_is_the_per_direction_vertical_circle(mount: str | None) -> None:
    altitude, azimuth = _directions(2000, seed=21)
    term = ParallacticAngleJones(
        latitude_rad=LATITUDE_RAD, frame="az_za", antennas=[_entry(mount=mount)]
    )
    beta = term.field_angles(0, _batch(altitude, azimuth))
    worst = 0.0
    for index in range(altitude.size):
        direction = _enu(altitude[index], azimuth[index])
        minus_azimuth_hat = np.array(
            [-math.cos(azimuth[index]), math.sin(azimuth[index]), 0.0]
        )
        expected = _angle_from_celestial_east(minus_azimuth_hat, direction)
        worst = max(worst, _wrapped(-beta[index] - expected))
    assert worst < 5e-15, worst


def test_az_za_rejects_a_direction_exactly_at_the_zenith() -> None:
    term = ParallacticAngleJones(
        latitude_rad=LATITUDE_RAD, frame="az_za", antennas=[_entry()]
    )
    with pytest.raises(ReceptorFrameDomainError, match="exactly at the zenith"):
        term.field_angles(0, _batch(np.array([0.3, np.pi / 2.0]), np.array([1.0, 2.0])))
    near = term.field_angles(0, _batch(np.array([np.pi / 2.0 - 1e-9]), np.array([2.0])))
    assert np.all(np.isfinite(near))


@pytest.mark.parametrize("frame", ["celestial", "az_za", "ludwig3"])
def test_unrotated_antennas_and_the_celestial_frame_are_exact_identities(
    frame: str,
) -> None:
    altitude, azimuth = _directions(20, seed=1)
    batch = _batch(altitude, azimuth)
    tracking = _entry(mount="equatorial", rotated=False)
    efield = _entry(rotated=False)
    term = ParallacticAngleJones(
        latitude_rad=LATITUDE_RAD, frame=frame, antennas=[tracking, efield]
    )
    for row in (0, 1):
        assert np.array_equal(term.field_angles(row, batch), np.zeros(20))
    assert term.is_identity()
    celestial = ParallacticAngleJones(
        latitude_rad=LATITUDE_RAD, frame="celestial", antennas=[_entry()]
    )
    assert celestial.is_identity()


# --------------------------------------------------------------- configuration


def _simulator(tmp_path: Path, *, mount: str | None = None, **sections: Any) -> Any:
    from radiosim.api.simulator import Simulator
    from tests.fixtures.configs import valid_config_mapping
    from tests.unit.test_core.test_jones_resolution import restamp_mount_types

    tmp_path.mkdir(parents=True, exist_ok=True)
    simulator = Simulator.from_mapping(
        valid_config_mapping(tmp_path, **sections), base_dir=tmp_path
    )
    if mount is not None:
        simulator._ensure_instrument_state()
        restamp_mount_types(simulator, mount)
    return simulator


_POLARIZED_SKY = [
    {
        "kind": "test_sources",
        "representation": "point_sources",
        "num_sources": 2,
        "distribution": "uniform",
        "seed": 1,
        "polarization_fraction": 0.5,
        "polarization_angle_deg": 20.0,
    }
]
_UNPOLARIZED_SKY = [dict(_POLARIZED_SKY[0], polarization_fraction=0.0)]


@pytest.mark.parametrize("mount", [None, "fixed", "alt-az", "alt-az+nasmyth-r"])
def test_a_polarized_scalar_run_must_name_the_frame(
    tmp_path: Path, mount: str | None
) -> None:
    simulator = _simulator(tmp_path, mount=mount, sky_sources=_POLARIZED_SKY)
    with pytest.raises(ReceptorFrameRequiredError, match="Stokes Q or U"):
        simulator.setup()


def test_an_unpolarized_homogeneous_run_needs_no_frame(tmp_path: Path) -> None:
    result = _simulator(tmp_path, mount="alt-az", sky_sources=_UNPOLARIZED_SKY).run(
        progress=False
    )
    assert np.all(np.isfinite(result.visibilities))


def test_an_unpolarized_mixed_mount_run_must_name_the_frame(tmp_path: Path) -> None:
    simulator = _simulator(
        tmp_path, mount=("alt-az", "fixed"), sky_sources=_UNPOLARIZED_SKY
    )
    with pytest.raises(ReceptorFrameRequiredError, match="not all be rotated alike"):
        simulator.setup()


def test_an_unknown_frame_is_a_schema_error(tmp_path: Path) -> None:
    from radiosim.io.config_resolution import ConfigSchemaError

    with pytest.raises(ConfigSchemaError, match="receptors.frame"):
        _simulator(tmp_path, receptors={"frame": "projected_dipole"})


def test_jones_p_is_removed_with_guidance(tmp_path: Path) -> None:
    from radiosim.api.simulator import Simulator
    from radiosim.io.config_resolution import ConfigSchemaError
    from tests.fixtures.configs import valid_config_mapping

    mapping = valid_config_mapping(tmp_path)
    mapping["jones"] = {"P": {"enabled": True}}
    with pytest.raises(ConfigSchemaError, match=r"receptors\.frame"):
        Simulator.from_mapping(mapping, base_dir=tmp_path)


def test_a_parked_feed_angle_is_rejected_outside_ludwig3(tmp_path: Path) -> None:
    from radiosim.io.config_resolution import ConfigSchemaError

    with pytest.raises(ConfigSchemaError, match="ludwig3"):
        _simulator(
            tmp_path,
            receptors={
                "frame": "az_za",
                "antenna_geometry": "array_reference",
                "array_reference_tolerance": {"frame_angle_rad": 1e-3},
                "default": {"parked_feed_angle_deg": 10.0},
            },
        )


def test_ludwig3_requires_a_parked_angle_for_a_rotating_dish_at_the_zenith(
    tmp_path: Path,
) -> None:
    simulator = _simulator(
        tmp_path,
        mount="alt-az",
        receptors={
            "frame": "ludwig3",
            "antenna_geometry": "array_reference",
            "array_reference_tolerance": {"frame_angle_rad": 1e-3},
        },
    )
    with pytest.raises(ParkedFeedAngleError, match="parked_feed_angle_deg"):
        simulator.setup()


def test_ludwig3_reads_no_parked_angle_off_the_zenith(tmp_path: Path) -> None:
    pointing = {
        "default": {
            "form": "azimuth_tilt",
            "azimuth_offset_deg": 20.0,
            "elevation_offset_deg": 15.0,
        }
    }
    beams = {
        "mode": "analytic",
        "model": {"kind": "circular_aperture"},
        "pointing": pointing,
    }
    accepted = _simulator(
        tmp_path / "ok",
        mount="alt-az",
        beams=beams,
        receptors={
            "frame": "ludwig3",
            "antenna_geometry": "array_reference",
            "array_reference_tolerance": {"frame_angle_rad": 1e-3},
        },
        sky_sources=_POLARIZED_SKY,
    )
    assert np.all(np.isfinite(accepted.run(progress=False).visibilities))
    rejected = _simulator(
        tmp_path / "no",
        mount="alt-az",
        beams=beams,
        receptors={
            "frame": "ludwig3",
            "antenna_geometry": "array_reference",
            "array_reference_tolerance": {"frame_angle_rad": 1e-3},
            "default": {"parked_feed_angle_deg": 5.0},
        },
    )
    with pytest.raises(ParkedFeedAngleError, match="never be read"):
        rejected.setup()


def test_a_parked_angle_override_on_a_fixed_antenna_is_rejected(
    tmp_path: Path,
) -> None:
    simulator = _simulator(
        tmp_path,
        mount=("alt-az", "fixed"),
        receptors={
            "frame": "ludwig3",
            "antenna_geometry": "array_reference",
            "array_reference_tolerance": {"frame_angle_rad": 1e-3},
            "default": {"parked_feed_angle_deg": 5.0},
            "overrides": [
                {
                    "antenna": {"kind": "number", "number": 1},
                    "parked_feed_angle_deg": 3.0,
                }
            ],
        },
    )
    with pytest.raises(ParkedFeedAngleError, match="mount_type is 'fixed'"):
        simulator.setup()


def test_the_frame_enters_the_receptor_fingerprint_only_when_set(
    tmp_path: Path,
) -> None:
    from radiosim.core.receptor import (
        _canonical_receptor_fingerprint_payload,  # pyright: ignore[reportPrivateUsage]
    )

    omitted = _simulator(tmp_path / "a", sky_sources=_UNPOLARIZED_SKY)
    omitted.setup()
    payload = _canonical_receptor_fingerprint_payload(
        omitted.receptors.output_basis, omitted.receptors.receptor_by_antenna
    )
    assert "frame" not in payload
    named = _simulator(
        tmp_path / "b", receptors={"frame": "celestial"}, sky_sources=_UNPOLARIZED_SKY
    )
    named.setup()
    assert named.receptors.frame == "celestial"
    assert (
        named.receptors.provenance.receptor_sha256
        != omitted.receptors.provenance.receptor_sha256
    )
    assert named.receptors.to_snapshot()["frame"] == "celestial"


# ------------------------------------------------------------------ solver


def test_frames_change_polarized_but_not_unpolarized_visibilities(
    tmp_path: Path,
) -> None:
    """The effect test: a frame rotates the receptors, never Stokes I alone."""
    cubes: dict[tuple[str, str], np.ndarray] = {}
    for sky_name, sky in (("pol", _POLARIZED_SKY), ("unpol", _UNPOLARIZED_SKY)):
        for frame in ("celestial", "az_za", "ludwig3"):
            simulator = _simulator(
                tmp_path / f"{sky_name}-{frame}",
                receptors=frame_section(frame),
                sky_sources=sky,
            )
            cubes[(sky_name, frame)] = np.asarray(
                simulator.run(progress=False).visibilities
            )
    scale = float(np.max(np.abs(cubes[("pol", "celestial")])))
    for frame in ("az_za", "ludwig3"):
        difference = np.max(np.abs(cubes[("pol", frame)] - cubes[("pol", "celestial")]))
        assert difference > 1e-3 * scale
        np.testing.assert_allclose(
            cubes[("unpol", frame)],
            cubes[("unpol", "celestial")],
            rtol=0.0,
            atol=1e-15 * scale,
        )


def test_celestial_builds_no_frame_term_and_az_za_on_fixed_equals_alt_az(
    tmp_path: Path,
) -> None:
    from radiosim.core.visibility import (
        build_receptor_frame_term,  # pyright: ignore[reportPrivateUsage]
    )

    celestial = _simulator(
        tmp_path / "c", receptors={"frame": "celestial"}, sky_sources=_POLARIZED_SKY
    )
    celestial.setup()
    request = celestial.build_solve_request()
    assert (
        build_receptor_frame_term(
            instrument=request.instrument,
            receptors=request.receptors,
            beam_system=request.beam_system,
            location=request.location,
        )
        is None
    )
    fixed = _simulator(
        tmp_path / "f",
        receptors={
            "frame": "az_za",
            "antenna_geometry": "array_reference",
            "array_reference_tolerance": {"frame_angle_rad": 1e-3},
        },
        sky_sources=_POLARIZED_SKY,
    ).run(progress=False)
    altaz = _simulator(
        tmp_path / "a",
        mount="alt-az",
        receptors={
            "frame": "az_za",
            "antenna_geometry": "array_reference",
            "array_reference_tolerance": {"frame_angle_rad": 1e-3},
        },
        sky_sources=_POLARIZED_SKY,
    ).run(progress=False)
    assert np.array_equal(fixed.visibilities, altaz.visibilities)
