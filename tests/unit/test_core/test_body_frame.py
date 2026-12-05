"""The one body-frame definition per mount type (owner decision D18).

Every oracle here is built from geometry in the test body -- vector
reflections, Rodrigues rotations and the spherical closed forms -- never from
the production module under test:

* the Nasmyth sign comes from a ray trace: a cabin-fixed dipole is reflected
  back through the flat tertiary on the elevation axis and the two dish
  mirrors, and its position angle on the sky is compared with the
  parallactic angle (the position angle of the zenith, read off the vectors);
* the equatorial frame is checked against the textbook direction of
  ``(H, dec)`` and against celestial North read off the vectors; and
* the alt-az frame is rebuilt from "turn about Up, then tilt toward the
  boresight azimuth".
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from radiosim.core.instrument import AntennaId

_EPS = float(np.finfo(np.float64).eps)

# --- independent geometry ----------------------------------------------------


def _unit(vector: np.ndarray) -> np.ndarray:
    return vector / np.linalg.norm(vector)


def _reflect(normal: np.ndarray, vector: np.ndarray) -> np.ndarray:
    normal = _unit(normal)
    return vector - 2.0 * float(normal @ vector) * normal


def _pointing(azimuth_rad: float, elevation_rad: float) -> np.ndarray:
    return np.array(
        [
            math.cos(elevation_rad) * math.sin(azimuth_rad),
            math.cos(elevation_rad) * math.cos(azimuth_rad),
            math.sin(elevation_rad),
        ]
    )


def _sky_north_east(direction: np.ndarray, latitude_rad: float) -> tuple[Any, Any]:
    """Celestial North and East tangents at ``direction`` (ENU vectors)."""
    pole = np.array([0.0, math.cos(latitude_rad), math.sin(latitude_rad)])
    north = _unit(pole - float(pole @ direction) * direction)
    return north, np.cross(north, direction)


def _position_angle(
    vector: np.ndarray, direction: np.ndarray, latitude_rad: float
) -> float:
    north, east = _sky_north_east(direction, latitude_rad)
    return math.atan2(float(vector @ east), float(vector @ north))


def _parallactic(direction: np.ndarray, latitude_rad: float) -> float:
    """The position angle of the zenith seen from ``direction``."""
    up = np.array([0.0, 0.0, 1.0])
    return _position_angle(
        up - float(up @ direction) * direction, direction, latitude_rad
    )


def _wrap(angle: float, period: float = 2.0 * math.pi) -> float:
    return (angle + period / 2.0) % period - period / 2.0


def _hadec_direction(
    hour_angle_rad: float, declination_rad: float, latitude_rad: float
) -> np.ndarray:
    """The textbook ENU direction of ``(H, dec)``."""
    sin_lat, cos_lat = math.sin(latitude_rad), math.cos(latitude_rad)
    return np.array(
        [
            -math.cos(declination_rad) * math.sin(hour_angle_rad),
            math.sin(declination_rad) * cos_lat
            - math.cos(declination_rad) * math.cos(hour_angle_rad) * sin_lat,
            math.sin(declination_rad) * sin_lat
            + math.cos(declination_rad) * math.cos(hour_angle_rad) * cos_lat,
        ]
    )


def _altaz_axes(azimuth_rad: float, elevation_rad: float) -> np.ndarray:
    """Columns body East, North, Up: turn about Up, then tilt to the boresight."""
    boresight = _pointing(azimuth_rad, elevation_rad)
    zenith_angle = math.pi / 2.0 - elevation_rad
    horizontal = np.array([math.sin(azimuth_rad), math.cos(azimuth_rad), 0.0])
    north = math.cos(zenith_angle) * horizontal - math.sin(zenith_angle) * np.array(
        [0.0, 0.0, 1.0]
    )
    return np.column_stack([np.cross(north, boresight), north, boresight])


def _cabin_feed_body_angle(
    azimuth_rad: float, elevation_rad: float, side: str, phi_rad: float
) -> tuple[float, np.ndarray, np.ndarray]:
    """Ray-trace one Nasmyth cabin dipole back to the sky.

    The tertiary sits on the elevation axis and sends the beam along
    ``right = s x Up`` (``side == "right"``: right of an observer behind the
    dish looking out along the boresight ``s``) or its opposite.  The cabin
    turns with the azimuth platform only, so the dipole is fixed in the span
    of Up and the horizontal toward the boresight azimuth.  Back through the
    tertiary (normal along ``out + s``) and the primary and secondary (both
    normal to ``s`` at the vertex) it gives the sky polarization the dipole
    receives.  Returns its body-frame angle (North through East), the vector
    and the boresight.
    """
    up = np.array([0.0, 0.0, 1.0])
    boresight = _pointing(azimuth_rad, elevation_rad)
    right = _unit(np.cross(boresight, up))
    out = right if side == "right" else -right
    horizontal = np.array([math.sin(azimuth_rad), math.cos(azimuth_rad), 0.0])
    dipole = math.cos(phi_rad) * up + math.sin(phi_rad) * horizontal
    sky = _reflect(boresight, _reflect(boresight, _reflect(out + boresight, dipole)))
    axes = _altaz_axes(azimuth_rad, elevation_rad)
    angle = math.atan2(float(sky @ axes[:, 0]), float(sky @ axes[:, 1]))
    return angle, sky, boresight


# --- the Nasmyth sign --------------------------------------------------------


@pytest.mark.parametrize(
    ("mount_type", "side"),
    [("alt-az+nasmyth-r", "right"), ("alt-az+nasmyth-l", "left")],
)
def test_the_ray_traced_nasmyth_sign_is_the_shared_mount_coefficient(
    mount_type: str, side: str
) -> None:
    """A cabin feed turns against the dish body by ``nu * el`` (D18 item 2).

    Over 400 random pointings and four feed angles the ray-traced body angle
    minus ``nu * el`` is constant to rounding (measured spread below
    ``1e-15`` rad), where ``nu`` is the coefficient the receptor frame and the
    squint feed ray both read; with the opposite sign it spreads by order one.
    The same ray trace puts the feed's sky position angle at
    ``psi + nu * el + const``, the receptor frame's ``az_za`` law.
    """
    from radiosim.core.beam.body_frame import nasmyth_coefficient
    from radiosim.core.jones.parallactic import MOUNT_FACTORS

    nu = nasmyth_coefficient(mount_type)
    assert nu == MOUNT_FACTORS[mount_type][1]
    rng = np.random.default_rng(18)
    for phi in (0.0, 0.7, -2.2, 3.0):
        body_residuals: list[float] = []
        flipped: list[float] = []
        sky_residuals: list[float] = []
        for _ in range(400):
            azimuth = rng.uniform(-math.pi, math.pi)
            elevation = rng.uniform(0.01, 1.56)
            latitude = rng.uniform(-1.4, 1.4)
            angle, sky, boresight = _cabin_feed_body_angle(
                azimuth, elevation, side, phi
            )
            body_residuals.append(angle - nu * elevation)
            flipped.append(angle + nu * elevation)
            sky_residuals.append(
                _position_angle(sky, boresight, latitude)
                - _parallactic(boresight, latitude)
                - nu * elevation
            )

        def spread(values: list[float]) -> float:
            return max(abs(_wrap(value - values[0])) for value in values)

        assert spread(body_residuals) <= 64.0 * _EPS
        assert spread(sky_residuals) <= 64.0 * _EPS
        assert spread(flipped) > 0.5


# --- the equatorial (polar-axis) frame ---------------------------------------


def _equatorial_frame(
    hour_angle_rad: float, declination_offset_rad: float, latitude_rad: float
) -> Any:
    from radiosim.core.beam.body_frame import resolve_body_frame
    from radiosim.core.beam.models import ResolvedHourAngleDeclinationOffset

    return resolve_body_frame(
        "equatorial",
        ResolvedHourAngleDeclinationOffset(hour_angle_rad, declination_offset_rad),
        latitude_rad,
    )


def test_the_polar_axis_frame_is_built_from_the_mounts_own_motion() -> None:
    """Boresight at ``(H, dec)``; body North is celestial North there.

    The second statement is why the receptor frame never rotates an
    equatorial antenna: its feeds stay on celestial North and East at the
    boresight wherever the dish points.
    """
    rng = np.random.default_rng(5)
    checked = 0
    for _ in range(600):
        latitude = rng.uniform(-1.3, 1.3)
        hour_angle = rng.uniform(-math.pi, math.pi)
        declination = rng.uniform(-1.5, 1.5)
        expected = _hadec_direction(hour_angle, declination, latitude)
        if expected[2] < 0.02:
            continue
        frame = _equatorial_frame(hour_angle, declination - latitude, latitude)
        north, east = _sky_north_east(expected, latitude)
        np.testing.assert_allclose(frame.boresight_enu, expected, atol=8 * _EPS)
        np.testing.assert_allclose(frame.axes[:, 1], north, atol=64 * _EPS)
        np.testing.assert_allclose(frame.axes[:, 0], east, atol=64 * _EPS)
        checked += 1
    assert checked > 200


def test_two_mounts_aimed_at_one_point_differ_by_the_parallactic_angle() -> None:
    """The owner's check: the frames differ by a turn about the boresight.

    Alt-az body North points away from the zenith (position angle
    ``psi + pi``) and polar-axis body North to celestial North (``0``), so the
    turn between them is ``psi + pi``, with ``psi`` read off the vectors.
    """
    from radiosim.core.beam.body_frame import resolve_body_frame
    from radiosim.core.beam.models import ResolvedPointingOffset

    rng = np.random.default_rng(9)
    checked = 0
    for _ in range(600):
        latitude = rng.uniform(-1.3, 1.3)
        azimuth = rng.uniform(-math.pi, math.pi)
        tilt = rng.uniform(0.01, 1.5)
        offset = ResolvedPointingOffset(azimuth, tilt)
        altaz = resolve_body_frame("alt-az", offset, latitude)
        polar = resolve_body_frame("equatorial", offset, latitude)
        boresight = _pointing(azimuth, math.pi / 2.0 - tilt)
        if abs(float(boresight @ [0.0, math.cos(latitude), math.sin(latitude)])) > (
            1.0 - 1e-6
        ):
            continue
        np.testing.assert_allclose(polar.boresight_enu, boresight, atol=8 * _EPS)
        np.testing.assert_allclose(
            altaz.axes, _altaz_axes(azimuth, math.pi / 2.0 - tilt), atol=8 * _EPS
        )
        turn = math.atan2(
            float(altaz.axes[:, 1] @ polar.axes[:, 0]),
            float(altaz.axes[:, 1] @ polar.axes[:, 1]),
        )
        psi = _parallactic(boresight, latitude)
        assert abs(_wrap(turn - (psi + math.pi))) <= 256 * _EPS
        checked += 1
    assert checked > 500


def test_both_offset_forms_naming_one_boresight_give_one_equatorial_frame() -> None:
    """``azimuth_tilt`` on an equatorial mount is converted, not reinterpreted."""
    from radiosim.core.beam.body_frame import resolve_body_frame
    from radiosim.core.beam.models import ResolvedPointingOffset

    latitude = math.radians(-30.7)
    hour_angle = math.radians(25.0)
    declination = math.radians(-50.0)
    target = _hadec_direction(hour_angle, declination, latitude)
    azimuth = math.atan2(target[0], target[1])
    tilt = math.acos(target[2])
    from_altaz_form = resolve_body_frame(
        "equatorial", ResolvedPointingOffset(azimuth, tilt), latitude
    )
    from_hadec_form = _equatorial_frame(hour_angle, declination - latitude, latitude)
    np.testing.assert_allclose(
        from_altaz_form.axes, from_hadec_form.axes, atol=64 * _EPS
    )


def test_equatorial_directions_map_into_the_polar_axis_frame() -> None:
    """``to_body`` is ``axes^T n``: the boresight is the body zenith."""
    latitude = math.radians(52.9)
    frame = _equatorial_frame(math.radians(-40.0), math.radians(-20.0), latitude)
    boresight = frame.boresight_enu
    altitude = np.array([math.atan2(boresight[2], math.hypot(*boresight[:2]))])
    azimuth = np.array([math.atan2(boresight[0], boresight[1])])
    body_altitude, _ = frame.to_body(altitude, azimuth)
    assert abs(float(body_altitude[0]) - math.pi / 2.0) <= 1e-7
    north = frame.axes[:, 1]
    # A direction a little toward body North lands at body azimuth 0.
    probe = _unit(boresight + 1e-3 * north)
    _, probe_azimuth = frame.to_body(
        np.array([math.asin(probe[2])]), np.array([math.atan2(probe[0], probe[1])])
    )
    assert abs(float(probe_azimuth[0])) <= 1e-9


@pytest.mark.parametrize(
    ("hour_angle_deg", "declination_offset_deg", "message"),
    [
        (0.0, 130.0, r"outside \[-90, 90\]"),
        (150.0, -60.0, "below the horizon"),
    ],
)
def test_an_impossible_equatorial_offset_is_refused(
    hour_angle_deg: float, declination_offset_deg: float, message: str
) -> None:
    from radiosim.core.beam.errors import BeamAngularDomainError

    with pytest.raises(BeamAngularDomainError, match=message):
        _equatorial_frame(
            math.radians(hour_angle_deg),
            math.radians(declination_offset_deg),
            math.radians(30.0),
        )


# --- configuration and resolution -------------------------------------------


def _pointing_document(tmp_path: Path, pointing: dict[str, Any]) -> dict[str, Any]:
    from tests.fixtures.configs import valid_config_mapping

    tmp_path.mkdir(parents=True, exist_ok=True)
    return valid_config_mapping(
        tmp_path,
        beams={
            "mode": "analytic",
            "model": {"kind": "circular_aperture", "taper": {"kind": "uniform"}},
            "pointing": pointing,
        },
    )


def _resolve(tmp_path: Path, document: dict[str, Any]) -> Any:
    from radiosim.io.config_resolution import ConfigurationSource, resolve_config

    return resolve_config(
        document,
        source=ConfigurationSource.for_mapping(
            base_dir=tmp_path, invocation_dir=tmp_path
        ),
    )


def test_a_pointing_offset_must_state_its_form(tmp_path: Path) -> None:
    from radiosim.io.config_resolution import ConfigResolutionError

    document = _pointing_document(
        tmp_path, {"default": {"azimuth_offset_deg": 10.0, "elevation_offset_deg": 2.0}}
    )
    with pytest.raises(ConfigResolutionError, match="form"):
        _resolve(tmp_path, document)


def test_a_field_of_the_other_form_is_refused(tmp_path: Path) -> None:
    from radiosim.io.config_resolution import ConfigResolutionError

    document = _pointing_document(
        tmp_path,
        {
            "default": {
                "form": "azimuth_tilt",
                "elevation_offset_deg": 2.0,
                "hour_angle_offset_deg": 5.0,
            }
        },
    )
    # The form rule's own message: the parent refused this document too, but
    # only because it knew no hour-angle field at all.
    with pytest.raises(
        ConfigResolutionError,
        match=(
            r"pointing offset form 'azimuth_tilt' takes azimuth_offset_deg and "
            r"elevation_offset_deg; remove hour_angle_offset_deg"
        ),
    ):
        _resolve(tmp_path, document)


def test_an_azimuth_tilt_offset_at_the_celestial_pole_is_refused() -> None:
    """At the pole the hour angle, and so the dish's turn, is rounding noise.

    Each tilt below lands the boresight on the pole to rounding (the review's
    cases); the hour angle ``atan2`` would return there was +-43.48 deg for the
    first two.  0.001 deg off the pole the frame still resolves.
    """
    from radiosim.core.beam.body_frame import resolve_body_frame
    from radiosim.core.beam.errors import BeamAngularDomainError
    from radiosim.core.beam.models import ResolvedPointingOffset

    for latitude_deg, azimuth_deg, tilt_deg in (
        (-30.72152, 180.0, 59.27848),
        (-30.72152, -180.0, 59.27848),
        (30.0, 0.0, 60.0),
    ):
        with pytest.raises(BeamAngularDomainError, match="celestial pole"):
            resolve_body_frame(
                "equatorial",
                ResolvedPointingOffset(
                    math.radians(azimuth_deg), math.radians(tilt_deg)
                ),
                math.radians(latitude_deg),
            )
    near = resolve_body_frame(
        "equatorial",
        ResolvedPointingOffset(0.0, math.radians(60.001)),
        math.radians(30.0),
    )
    assert abs(math.degrees(near.declination_rad) - 89.999) <= 1e-9


def _assignments(tmp_path: Path, pointing: dict[str, Any], mount: str) -> Any:
    from radiosim.core.beam.resolution import resolve_beam_assignments
    from radiosim.core.instrument_resolution import resolve_instrument
    from tests.unit.test_core.test_sci005_beam_squint import _with_mount_types

    bundle = _resolve(tmp_path, _pointing_document(tmp_path, pointing))
    instrument = _with_mount_types(resolve_instrument(bundle.runtime.instrument), mount)
    return resolve_beam_assignments(bundle.runtime.beams, instrument)


def test_the_hour_angle_form_is_refused_on_a_non_equatorial_mount(
    tmp_path: Path,
) -> None:
    from radiosim.core.beam.errors import PointingFormMountError

    pointing = {
        "default": {"form": "hour_angle_declination", "hour_angle_offset_deg": 5.0}
    }
    with pytest.raises(PointingFormMountError, match="alt-az"):
        _assignments(tmp_path, pointing, "alt-az")


def test_the_form_and_body_frame_enter_the_assignment_identity(
    tmp_path: Path,
) -> None:
    """One authored offset on two mounts is two different sciences."""
    from radiosim.core.beam.models import ResolvedHourAngleDeclinationOffset

    pointing = {
        "default": {
            "form": "azimuth_tilt",
            "azimuth_offset_deg": 30.0,
            "elevation_offset_deg": 10.0,
        }
    }
    altaz = _assignments(tmp_path / "a", pointing, "alt-az")
    equatorial = _assignments(tmp_path / "e", pointing, "equatorial")
    assert altaz.assignments[0].mount_type == "alt-az"
    assert equatorial.assignments[0].mount_type == "equatorial"
    assert (
        altaz.assignments[0].assignment_fingerprint
        != equatorial.assignments[0].assignment_fingerprint
    )
    hadec = _assignments(
        tmp_path / "h",
        {
            "default": {
                "form": "hour_angle_declination",
                "hour_angle_offset_deg": -15.0,
                "declination_offset_deg": 4.0,
            }
        },
        "equatorial",
    )
    offset = hadec.assignments[0].pointing
    assert type(offset) is ResolvedHourAngleDeclinationOffset
    assert offset.form == "hour_angle_declination"
    assert offset.hour_angle_offset_rad == math.radians(-15.0)
    assert offset.declination_offset_rad == math.radians(4.0)


def test_only_a_pointing_offset_records_the_mount_on_its_assignment(
    tmp_path: Path,
) -> None:
    """A run without pointing keeps its assignment snapshot (review B1).

    The body frame matters only when an offset turns the dish, so the mount
    enters the assignment (and its snapshot, which feeds ``scientific_sha256``)
    only then; a squint record carries its own mount.
    """
    from radiosim.core.beam.resolution import resolve_beam_assignments
    from radiosim.core.instrument_resolution import resolve_instrument
    from tests.fixtures.configs import valid_config_mapping
    from tests.unit.test_core.test_sci005_beam_squint import _with_mount_types

    tmp_path.mkdir(parents=True, exist_ok=True)
    bundle = _resolve(tmp_path, valid_config_mapping(tmp_path))
    instrument = _with_mount_types(
        resolve_instrument(bundle.runtime.instrument), "equatorial"
    )
    plain = resolve_beam_assignments(bundle.runtime.beams, instrument)
    for assignment in plain.assignments:
        assert assignment.mount_type is None
    assert "mount_type" not in str(plain.to_snapshot())

    pointed = _assignments(
        tmp_path / "pointed",
        {"default": {"form": "azimuth_tilt", "elevation_offset_deg": 3.0}},
        "equatorial",
    )
    assert pointed.assignments[0].mount_type == "equatorial"
    assert "mount_type" in str(pointed.to_snapshot())


def test_an_equatorial_beam_is_evaluated_in_its_polar_axis_frame(
    tmp_path: Path,
) -> None:
    """End to end: the loaded beam rotates directions by the polar-axis frame.

    A uniform circular aperture is symmetric about its boresight, so its
    response depends only on the angle from the boresight; the boresight the
    system evaluates at is checked against the textbook ``(H, dec)`` direction.
    """
    from radiosim.core.beam.resolution import resolve_beam_assignments
    from radiosim.core.beam.runtime import load_beam_system
    from radiosim.core.instrument_resolution import resolve_instrument
    from tests.unit.test_core.test_sci005_beam_squint import _with_mount_types

    pointing = {
        "default": {
            "form": "hour_angle_declination",
            "hour_angle_offset_deg": 20.0,
            "declination_offset_deg": -10.0,
        }
    }
    bundle = _resolve(tmp_path, _pointing_document(tmp_path, pointing))
    runtime = bundle.runtime
    instrument = _with_mount_types(resolve_instrument(runtime.instrument), "equatorial")
    latitude = math.radians(instrument.location.latitude_deg)
    system = load_beam_system(
        resolve_beam_assignments(runtime.beams, instrument),
        observation_frequencies_hz=runtime.frequency.channel_frequencies_hz,
        precision=runtime.execution.precision,
        site_latitude_rad=latitude,
    )
    boresight = _hadec_direction(
        math.radians(20.0), latitude + math.radians(-10.0), latitude
    )
    altitude = np.array([math.atan2(boresight[2], math.hypot(*boresight[:2]))])
    azimuth = np.array([math.atan2(boresight[0], boresight[1])])
    frequency = float(runtime.frequency.channel_frequencies_hz[0])
    peak = np.asarray(
        system.evaluate_jones(
            AntennaId(0, "ANT0"),
            altitude_rad=altitude,
            azimuth_rad=azimuth,
            frequency_hz=frequency,
            time_mjd=60000.0,
        )
    )
    assert abs(abs(complex(peak[0, 0, 0])) - 1.0) <= 1e-12
