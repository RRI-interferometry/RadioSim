"""The analytic full-efield ``short_dipole`` beam (owner decision D01 item 4).

Two independent oracles:

* pyuvdata's own :class:`pyuvdata.analytic_beam.ShortDipoleBeam` for the
  native field components the evaluator publishes;
* plain 3-vector geometry for the composed response the chain sees: an ideal
  short dipole along unit axis ``d`` answers an incoming tangent field ``F``
  with ``d . F``, so the receptor-side matrix ``C E`` must be
  ``[[x . N, x . E], [y . N, y . E]]`` with ``x``, ``y`` the dipole axes and
  ``(N, E)`` the celestial North and East unit tangents at the direction.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from radiosim.api.simulator import Simulator
from radiosim.core.instrument import AntennaId
from radiosim.core.jones.receptor import receptor_matrix
from tests.fixtures.configs import valid_config_mapping

LATITUDE_RAD = math.radians(-30.72152)
SHORT_DIPOLE = {"mode": "analytic", "model": {"kind": "short_dipole"}}


def _simulator(tmp_path: Path, **sections: Any) -> Simulator:
    beams = sections.pop("beams", SHORT_DIPOLE)
    tmp_path.mkdir(parents=True, exist_ok=True)
    mapping = valid_config_mapping(tmp_path, beams=beams, **sections)
    return Simulator.from_mapping(mapping, base_dir=tmp_path)


def _loaded(tmp_path: Path, **sections: Any) -> Simulator:
    simulator = _simulator(tmp_path, **sections)
    simulator._ensure_instrument_state()
    simulator._ensure_receptor_set()
    simulator._ensure_beam_system()
    return simulator


def _directions(count: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    altitude = np.arcsin(rng.uniform(0.0, 1.0, count))
    azimuth = rng.uniform(0.0, 2.0 * np.pi, count)
    altitude[0] = np.pi / 2.0
    altitude[1] = 0.0
    azimuth[2] = 0.0
    return altitude, azimuth


def _enu(altitude: float, azimuth: float) -> np.ndarray:
    return np.array(
        [
            math.cos(altitude) * math.sin(azimuth),
            math.cos(altitude) * math.cos(azimuth),
            math.sin(altitude),
        ]
    )


def _celestial_tangents(direction: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pole = np.array([0.0, math.cos(LATITUDE_RAD), math.sin(LATITUDE_RAD)])
    north = pole - (pole @ direction) * direction
    north /= np.linalg.norm(north)
    return north, np.cross(north, direction)


def _beam_axes(azimuth_offset_deg: float, tilt_deg: float) -> np.ndarray:
    """Rows: the beam frame's East, North and Up axes in topocentric ENU.

    The beam frame is the azimuth shift about Up followed by the tilt about the
    shifted East axis, so a vector's beam coordinates are ``T Z v``.
    """
    shift = math.radians(azimuth_offset_deg)
    tilt = math.radians(tilt_deg)
    rotate = np.array(
        [
            [math.cos(shift), -math.sin(shift), 0.0],
            [math.sin(shift), math.cos(shift), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    tip = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, math.cos(tilt), -math.sin(tilt)],
            [0.0, math.sin(tilt), math.cos(tilt)],
        ]
    )
    return tip @ rotate


def test_native_field_matches_pyuvdata_short_dipole() -> None:
    """``J_native`` is pyuvdata's dipole field in the chain tangent pair.

    pyuvdata stores ``[azimuth, zenith-angle]`` components for feeds
    ``[x=east, y=north]`` at UVBeam azimuth ``pi/2 - az``; the chain pair is
    ``(-e_theta, +e_az)``, so ``J[f] = (-za[f], +az[f])``.
    """
    from pyuvdata.analytic_beam import ShortDipoleBeam

    from radiosim.core.beam.analytic import (
        _ShortDipoleEfieldEvaluator,  # pyright: ignore[reportPrivateUsage]
    )

    altitude, azimuth = _directions(500, seed=11)
    visible = altitude >= 0.0
    evaluator = _ShortDipoleEfieldEvaluator(
        identity="dipole",
        real_dtype=np.dtype(np.float64),
        result_dtype=np.dtype(np.complex128),
    )
    ours = evaluator.evaluate_numpy(altitude, azimuth, 1.5e8, 60676.0)

    beam = ShortDipoleBeam()
    assert list(beam.feed_array) == ["x", "y"]
    field = beam.efield_eval(
        az_array=np.mod(np.pi / 2.0 - azimuth, 2.0 * np.pi),
        za_array=np.pi / 2.0 - altitude,
        freq_array=np.array([1.5e8]),
    )[:, :, 0, :]
    expected = np.zeros((altitude.size, 2, 2), dtype=np.complex128)
    expected[:, :, 0] = -field[1].T
    expected[:, :, 1] = field[0].T
    expected[~visible] = 0.0
    # pyuvdata forms ``sin(az_uv)`` and ``cos(az_uv)`` of the shifted angle;
    # RadioSim uses ``cos(az)`` and ``sin(az)`` directly, so the two differ by
    # a few rounding steps (worst 7.5e-16 here), not by any convention.
    np.testing.assert_allclose(ours, expected, rtol=0.0, atol=1e-15)


def test_below_horizon_response_is_exactly_zero() -> None:
    from radiosim.core.beam.analytic import (
        _ShortDipoleEfieldEvaluator,  # pyright: ignore[reportPrivateUsage]
    )

    evaluator = _ShortDipoleEfieldEvaluator(
        identity="dipole",
        real_dtype=np.dtype(np.float64),
        result_dtype=np.dtype(np.complex128),
    )
    altitude = np.array([-1e-12, -0.3, -np.pi / 2.0])
    azimuth = np.array([0.1, 2.0, 4.0])
    response = evaluator.evaluate_numpy(altitude, azimuth, 1.0e8, 60676.0)
    assert np.array_equal(response, np.zeros((3, 2, 2), dtype=np.complex128))


@pytest.mark.parametrize("feed_rotation_deg", [0.0, 30.0, -110.0])
@pytest.mark.parametrize(
    "pointing", [None, (0.0, 25.0), (140.0, 40.0)], ids=["zenith", "tilt", "turn+tilt"]
)
def test_composed_response_is_the_projected_dipole_pair(
    tmp_path: Path, feed_rotation_deg: float, pointing: tuple[float, float] | None
) -> None:
    """``C E`` equals the dipole axes dotted into celestial North and East.

    The dipoles lie along the receptor feeds (``X`` at ``90 + chi`` and ``Y``
    at ``chi`` degrees, North through East, on the ground) and tilt rigidly
    with a pointing offset's beam frame.  Off the principal planes the pair is
    non-orthogonal and unequal, which a scalar beam cannot express.
    """
    beams = dict(SHORT_DIPOLE)
    if pointing is not None:
        beams["pointing"] = {
            "default": {
                "azimuth_offset_deg": pointing[0],
                "elevation_offset_deg": pointing[1],
            }
        }
    simulator = _loaded(
        tmp_path,
        beams=beams,
        receptors={"default": {"feed_rotation_deg": feed_rotation_deg}},
    )
    antenna = simulator.instrument.antennas[0].id
    canonical = AntennaId(antenna.number, antenna.name)
    altitude, azimuth = _directions(400, seed=5)
    response = np.asarray(
        simulator.beam_system.evaluate_jones(
            canonical,
            altitude_rad=altitude,
            azimuth_rad=azimuth,
            frequency_hz=1.0e8,
            time_mjd=60676.0,
        )
    )
    receptor = simulator.receptors.receptor_by_antenna[canonical]
    composed = receptor_matrix(receptor.basis, receptor.feed_rotation_rad) @ response

    chi = math.radians(feed_rotation_deg)
    ground_x = np.array([math.cos(chi), -math.sin(chi), 0.0])
    ground_y = np.array([math.sin(chi), math.cos(chi), 0.0])
    axes = np.eye(3) if pointing is None else _beam_axes(*pointing)
    # A beam-frame vector ``b`` is the topocentric ``axes.T @ b``.
    dipole_x = axes.T @ ground_x
    dipole_y = axes.T @ ground_y
    worst = 0.0
    beam_up = axes[2]
    for index in range(altitude.size):
        direction = _enu(altitude[index], azimuth[index])
        if altitude[index] < 0.0 or direction @ beam_up < 0.0:
            assert np.all(composed[index] == 0.0)
            continue
        north, east = _celestial_tangents(direction)
        expected = np.array(
            [[dipole_x @ north, dipole_x @ east], [dipole_y @ north, dipole_y @ east]]
        )
        worst = max(worst, float(np.max(np.abs(composed[index] - expected))))
    assert worst < 5e-15, worst


def test_short_dipole_is_unit_at_the_zenith_and_scalar_beams_cannot_mimic_it(
    tmp_path: Path,
) -> None:
    """At the zenith ``E = I2``; at za 45 deg, az 45 deg the feeds are not orthogonal."""
    simulator = _loaded(tmp_path)
    antenna = simulator.instrument.antennas[0].id
    canonical = AntennaId(antenna.number, antenna.name)
    response = np.asarray(
        simulator.beam_system.evaluate_jones(
            canonical,
            altitude_rad=np.array([np.pi / 2.0, np.pi / 4.0]),
            azimuth_rad=np.array([0.0, np.pi / 4.0]),
            frequency_hz=1.0e8,
            time_mjd=60676.0,
        )
    )
    # ``R(psi)`` at the zenith is ``R(pi)``, whose ``sin(pi)`` is 1.2e-16.
    np.testing.assert_allclose(response[0], np.eye(2), rtol=0.0, atol=2e-16)
    feeds = response[1]
    overlap = abs(np.vdot(feeds[0], feeds[1]))
    # The projected axes x - (x.s)s and y - (y.s)s have dot -sx sy = -0.25.
    assert overlap == pytest.approx(0.25, abs=1e-15)


def test_short_dipole_needs_no_receptor_frame_and_changes_visibilities(
    tmp_path: Path,
) -> None:
    """A polarized sky runs without ``receptors.frame``: the dipole has its own."""
    sky = [
        {
            "kind": "test_sources",
            "representation": "point_sources",
            "num_sources": 2,
            "distribution": "uniform",
            "seed": 1,
            "polarization_fraction": 0.4,
            "polarization_angle_deg": 30.0,
        }
    ]
    dipole = _simulator(tmp_path / "d", sky_sources=sky).run(progress=False)
    (tmp_path / "s").mkdir()
    scalar = Simulator.from_mapping(
        valid_config_mapping(
            tmp_path / "s", sky_sources=sky, receptors={"frame": "ludwig3"}
        ),
        base_dir=tmp_path / "s",
    ).run(progress=False)
    assert np.all(np.isfinite(dipole.visibilities))
    assert not np.allclose(dipole.visibilities, scalar.visibilities)


@pytest.mark.parametrize(
    ("extra", "code"),
    [
        (
            {
                "squint": {
                    "default": {
                        "convention": "cotton_uson_exact_v1",
                        "reference_frequency_hz": 1.0e8,
                        "per_feed_offset_deg_at_reference": 0.1,
                        "mechanical_feed_position_angle_deg": 0.0,
                        "positive_native_feed": "x",
                    }
                }
            },
            "beam.short_dipole.unsupported_feature",
        ),
        (
            {"surface_error": {"default": {"rms_surface_error_m": 1e-3}}},
            "beam.short_dipole.unsupported_feature",
        ),
        (
            {"aperture_physics": {"normalization": "unmodified_ideal_aperture_v1"}},
            "beam.aperture_physics.unsupported_beam_family",
        ),
    ],
    ids=["squint", "surface_error", "aperture_physics"],
)
def test_reflector_features_are_rejected(
    tmp_path: Path, extra: dict[str, Any], code: str
) -> None:
    from radiosim.io.config_resolution import ConfigResolutionError

    with pytest.raises(ConfigResolutionError) as caught:
        _simulator(tmp_path, beams={**SHORT_DIPOLE, **extra})
    assert code in {issue.code for issue in caught.value.issues}


def test_circular_receptors_are_rejected(tmp_path: Path) -> None:
    from radiosim.core.beam import UnsupportedBeamBasisError

    simulator = _simulator(tmp_path, receptors={"default": {"basis": "circular"}})
    with pytest.raises(UnsupportedBeamBasisError, match="short_dipole"):
        simulator.setup()


def test_rotating_mount_is_rejected(tmp_path: Path) -> None:
    from radiosim.core.beam import FullEfieldMountError
    from tests.unit.test_core.test_jones_resolution import restamp_mount_types

    simulator = _simulator(tmp_path)
    simulator._ensure_instrument_state()
    restamp_mount_types(simulator, "alt-az")
    with pytest.raises(FullEfieldMountError, match="short_dipole"):
        simulator.setup()


def test_mmode_refuses_the_short_dipole() -> None:
    from types import SimpleNamespace

    from radiosim.simulator.mmode import MMODE_SHORT_DIPOLE_CODE, short_dipole_issues

    dipole = SimpleNamespace(
        antenna_id=AntennaId(0, "ANT0"),
        definition=SimpleNamespace(model=SimpleNamespace(kind="short_dipole")),
    )
    aperture = SimpleNamespace(
        antenna_id=AntennaId(1, "ANT1"),
        definition=SimpleNamespace(model=SimpleNamespace(kind="circular_aperture")),
    )
    issues = short_dipole_issues([dipole, aperture])
    assert [issue.code for issue in issues] == [MMODE_SHORT_DIPOLE_CODE]
    assert "'ANT0'" in (issues[0].hint or "")
    assert short_dipole_issues([aperture]) == ()
