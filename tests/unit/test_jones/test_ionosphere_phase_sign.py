"""The sign of ``Z``'s dispersive phase, from first principles.

A cold plasma has phase refractive index ``n = 1 - K N_e / nu^2`` (SI,
``N_e`` in electrons m^-3), which is below one.  Integrated along the line of
sight, the excess *phase* path is ``L_phase = -K TEC / nu^2`` (a phase
advance) and the excess *group* path ``+K TEC / nu^2`` (a group delay);
TEC in electrons m^-2, one TECU is ``1e16`` of them.

RadioSim's documented delay convention -- ``Kd = exp(-2 pi i nu tau)`` for a
delay ``tau``, and the geometric ``K = exp(-2 pi i b.s / lambda)`` with
``b = x_q - x_p`` -- turns a phase path ``L`` into ``exp(-2 pi i nu L / c)``.
The ionospheric factor must therefore be ``exp(+2 pi i k sTEC / nu)`` with
``k = K 1e16 / c``, and its group delay
``-(1/2 pi) d(arg Z)/d nu`` must be positive.

Every expected value below is built in the test body from those constants
(``K = 40.308193``, ``1e16``, ``c = 299792458`` m/s written out) and from an
independent ray-sphere slant factor; nothing is read back from
``radiosim.core.jones.ionosphere``.  The refraction test then checks the
observable consequence through ``Simulator.run``: under a TEC gradient a source
appears displaced **toward higher TEC**, by ``K dTEC/dx / nu^2`` radians,
which the visibility phases must reproduce both against the analytic slope and
against RadioSim's own geometric phase for a source actually moved East.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import astropy.units as u
import numpy as np
import pytest
from astropy.time import Time

from radiosim.api.simulator import Simulator
from radiosim.backends import get_backend
from radiosim.core.jones.directions import DirectionBatch
from tests.fixtures.configs import valid_config_mapping

_BACKEND = get_backend("numpy")

#: SI-exact speed of light, written out so the oracle imports nothing from src.
_C_M_PER_S = 299_792_458.0
#: The plasma constant of the refractive index, ``e^2 / (8 pi^2 eps_0 m_e)`` from
#: CODATA 2022, m^3 s^-2, written out.
_PLASMA_CONSTANT = 40.30819293981814
_TECU = 1.0e16
_EARTH_RADIUS_M = 6_371_000.0

_LATITUDE_DEG = -30.72152
_LONGITUDE_DEG = 21.4283
_START = "2025-01-01T00:00:00"


def ray_sphere_slant_factor(alt_rad: np.ndarray, shell_height_m: float) -> np.ndarray:
    """Secant of the ray's angle to the local vertical where it pierces the shell.

    Solved as a ray-sphere intersection in Cartesians, so no trigonometric
    identity is shared with a closed-form thin-shell mapping.
    """
    altitude = np.atleast_1d(np.asarray(alt_rad, dtype=np.float64))
    origin = np.stack(
        [np.zeros_like(altitude), np.full_like(altitude, _EARTH_RADIUS_M)], axis=-1
    )
    direction = np.stack([np.cos(altitude), np.sin(altitude)], axis=-1)
    radius = _EARTH_RADIUS_M + shell_height_m
    b = 2.0 * np.sum(origin * direction, axis=-1)
    c = np.sum(origin * origin, axis=-1) - radius**2
    distance = 0.5 * (-b + np.sqrt(b * b - 4.0 * c))
    pierce = origin + distance[..., None] * direction
    radial = pierce / np.linalg.norm(pierce, axis=-1, keepdims=True)
    return 1.0 / np.sum(radial * direction, axis=-1)


def first_principles_phase(slant_tec_tecu: Any, frequency_hz: float) -> np.ndarray:
    """``-2 pi nu L_phase / c`` with ``L_phase = -K TEC / nu^2``."""
    phase_path_m = (
        -_PLASMA_CONSTANT * np.asarray(slant_tec_tecu) * _TECU / frequency_hz**2
    )
    return -2.0 * math.pi * frequency_hz * phase_path_m / _C_M_PER_S


def _directions(alt_deg: np.ndarray, az_deg: float = 30.0) -> DirectionBatch:
    altitude = np.radians(np.asarray(alt_deg, dtype=np.float64))
    zeros = np.zeros_like(altitude)
    return DirectionBatch(
        alt_rad=altitude,
        az_rad=np.full_like(altitude, math.radians(az_deg)),
        dir_l=zeros,
        dir_m=zeros,
        dir_n=np.ones_like(altitude),
        ra_rad=zeros,
        dec_rad=zeros,
        hour_angle_rad=zeros,
        n_dir=int(altitude.size),
    )


def _resolved_z(tmp_path, block: dict[str, Any]):
    data = valid_config_mapping(tmp_path)
    data["jones"] = {"Z": block}
    simulator = Simulator.from_mapping(data, base_dir=tmp_path)
    simulator.setup()
    term = simulator.jones_terms.term("Z")
    assert term is not None
    return term


def _z_matrices(term, directions: DirectionBatch, frequency_hz: float) -> np.ndarray:
    return np.asarray(
        term.compute_jones_batch(
            antenna_idx=0,
            directions=directions,
            frequency_hz=frequency_hz,
            freq_idx=0,
            time_mjd=60000.0,
            time_idx=0,
            backend=_BACKEND,
            dtype=np.complex128,
        )
    )


# ---------------------------------------------------------------------------
# (d) the per-antenna phase of a uniform column is a phase advance
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("frequency_hz", [7.5e7, 1.5e8, 3.0e8])
def test_a_uniform_column_is_a_phase_advance_of_the_published_size(
    tmp_path, frequency_hz: float
) -> None:
    """``Z = exp(+2 pi i k sTEC / nu) I2`` for a uniform 20 TECU screen."""
    vertical_tecu = 20.0
    shell_height_m = 350_000.0
    term = _resolved_z(
        tmp_path,
        {
            "tec": {"kind": "constant", "vertical_tec_tecu": vertical_tecu},
            "shell_height_km": shell_height_m / 1000.0,
            "antenna_geometry": "array_reference",
            "array_reference_tolerance": {"slant_tec_tecu": 1e-2},
            "minimum_elevation_deg": 0.0,
        },
    )
    altitudes = np.array([15.0, 40.0, 75.0, 90.0])
    matrices = _z_matrices(term, _directions(altitudes), frequency_hz)

    slant = vertical_tecu * ray_sphere_slant_factor(
        np.radians(altitudes), shell_height_m
    )
    expected = np.exp(1j * first_principles_phase(slant, frequency_hz))

    assert np.all(first_principles_phase(slant, frequency_hz) > 0.0)
    np.testing.assert_allclose(matrices[:, 0, 0], expected, rtol=1e-11, atol=0.0)
    np.testing.assert_allclose(matrices[:, 1, 1], expected, rtol=1e-11, atol=0.0)
    np.testing.assert_allclose(matrices[:, 0, 1], 0.0, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(matrices[:, 1, 0], 0.0, rtol=0.0, atol=0.0)


def test_the_column_delays_the_group_and_advances_the_phase(tmp_path) -> None:
    """``tau_group = -(1/2 pi) d(arg Z)/d nu = +K sTEC / (c nu^2) > 0``.

    The same derivative applied to ``Kd = exp(-2 pi i nu tau)`` returns
    ``+tau``, so this is the statement that the ionosphere *delays* the group in
    RadioSim's own convention, while its phase delay ``-arg Z / (2 pi nu)`` is
    negative.  The old sign gave a negative group delay -- a plasma that
    delivered the envelope early.
    """
    vertical_tecu = 30.0
    term = _resolved_z(
        tmp_path,
        {
            "tec": {"kind": "constant", "vertical_tec_tecu": vertical_tecu},
            "antenna_geometry": "array_reference",
            "array_reference_tolerance": {"slant_tec_tecu": 1e-2},
            "minimum_elevation_deg": 0.0,
        },
    )
    directions = _directions(np.array([90.0]))
    frequency = 1.5e8
    step = 1.0e3
    upper = np.angle(_z_matrices(term, directions, frequency + step)[0, 0, 0])
    lower = np.angle(_z_matrices(term, directions, frequency - step)[0, 0, 0])
    centre = np.angle(_z_matrices(term, directions, frequency)[0, 0, 0])
    difference = math.remainder(float(upper - lower), 2.0 * math.pi)

    group_delay = -difference / (2.0 * step) / (2.0 * math.pi)
    expected_group_delay = (
        _PLASMA_CONSTANT * vertical_tecu * _TECU / (_C_M_PER_S * frequency**2)
    )
    assert group_delay > 0.0
    assert group_delay == pytest.approx(expected_group_delay, rel=1e-6)

    # The phase delay is the negative of the group delay for a 1/nu phase.
    wrapped_phase = math.remainder(
        float(first_principles_phase(vertical_tecu, frequency)), 2.0 * math.pi
    )
    assert math.remainder(float(centre) - wrapped_phase, 2.0 * math.pi) == (
        pytest.approx(0.0, abs=1e-9)
    )


# ---------------------------------------------------------------------------
# (e) a TEC gradient refracts sources toward higher TEC
# ---------------------------------------------------------------------------

_LAYOUT_ROWS = (
    ("A0", 0, 0.0, 0.0),
    ("A1", 1, 500.0, 0.0),
    ("A2", 2, 1000.0, 0.0),
    ("A3", 3, 0.0, 700.0),
)
_EAST_M = {number: east for _, number, east, _ in _LAYOUT_ROWS}
_NORTH_M = {number: north for _, number, _, north in _LAYOUT_ROWS}
_FREQUENCY_HZ = 1.5e8
_GRADIENT_EAST_TECU_PER_KM = 0.01
_GRADIENT_NORTH_TECU_PER_KM = 0.004


def _write_layout(directory: Path) -> Path:
    path = directory / "layout.txt"
    lines = ["Name    Number  BeamID  E       N       U       Diameter"]
    lines += [
        f"{name}  {number}  0  {east}  {north}  0.0  14.0"
        for name, number, east, north in _LAYOUT_ROWS
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _near_zenith_icrs_deg() -> tuple[float, float]:
    """An ICRS position within about half a degree of the run's zenith.

    Local mean sidereal time from the IAU 1982 GMST polynomial (no Earth
    orientation table needed); the declination is the site latitude.  The
    residual offset -- precession since J2000 and the UT1-UTC difference --
    makes the slant factor differ from one by under ``1e-4``.
    """
    centre = Time(_START, scale="utc") + 0.5 * u.s
    days = float(centre.jd) - 2451545.0
    gmst_deg = 280.46061837 + 360.98564736629 * days
    return (gmst_deg + _LONGITUDE_DEG) % 360.0, _LATITUDE_DEG


def _mapping(directory: Path, sky_file: Path, jones: dict[str, Any] | None):
    data = valid_config_mapping(directory)
    data["instrument"]["source"]["path"] = str(_write_layout(directory))
    data["baseline_selection"] = {"correlations": "cross"}
    data["sky_model"] = {"sources": [{"kind": "bbs", "filename": str(sky_file)}]}
    data["obs_time"] = {
        "start_time": _START,
        "duration_seconds": 1.0,
        "time_step_seconds": 1.0,
        "exposure_rule": "full_cadence",
    }
    data["obs_frequency"] = {
        "mode": "explicit",
        "channel_frequencies_hz": [_FREQUENCY_HZ],
        "channel_widths_hz": [1.0e5],
    }
    if jones is not None:
        data["jones"] = jones
    return data


def _write_sky(path: Path, ra_deg: float, dec_deg: float) -> Path:
    from radiosim.core.precision import PrecisionConfig
    from radiosim.core.sky.loaders.bbs import write_bbs
    from radiosim.core.sky.operations.factories import create_from_arrays

    sky = create_from_arrays(
        ra_rad=np.array([math.radians(ra_deg)]),
        dec_rad=np.array([math.radians(dec_deg)]),
        flux=np.array([1.0]),
        spectral_index=np.array([0.0]),
        reference_frequency=_FREQUENCY_HZ,
        precision=PrecisionConfig.double(),
    )
    write_bbs(sky, str(path), reference_frequency_hz=_FREQUENCY_HZ)
    return path


def _run(directory: Path, ra_deg: float, dec_deg: float, jones=None):
    directory.mkdir(parents=True, exist_ok=True)
    sky = _write_sky(directory / "sky.skymodel", ra_deg, dec_deg)
    simulator = Simulator.from_mapping(
        _mapping(directory, sky, jones), base_dir=directory
    )
    result = simulator.run(progress=False)
    pairs = [(b.ant1.number, b.ant2.number) for b in result.selection.baselines]
    return np.asarray(result.visibilities)[0, :, 0, 0], pairs


def test_a_tec_gradient_displaces_the_source_toward_higher_tec(tmp_path) -> None:
    """The refraction direction, end to end through ``Simulator.run``.

    With the column growing toward East (and North), the wavefront is advanced
    on that side, so it arrives as if from that side: the apparent source moves
    by ``dtheta = K grad(TEC) / nu^2`` radians toward higher TEC (37
    arcsec per 0.01 TECU/km East at 150 MHz).  In ``V_pq`` with
    ``b = x_q - x_p`` that is the extra phase
    ``-2 pi (b . dtheta) / lambda = -2 pi k (sTEC_q - sTEC_p) / nu``.

    Checked two ways: against that analytic phase on every baseline, and
    against RadioSim's own geometric phase for a ``Z``-free run with the source
    physically moved East by ``dtheta`` (and, as a control, West).
    """
    ra_deg, dec_deg = _near_zenith_icrs_deg()
    gradient = {
        "Z": {
            "tec": {
                "kind": "gradient",
                "vertical_tec_tecu": 10.0,
                "gradient_east_tecu_per_km": _GRADIENT_EAST_TECU_PER_KM,
                "gradient_north_tecu_per_km": _GRADIENT_NORTH_TECU_PER_KM,
                "evaluated_at": "pierce_point_shell",
            },
            "shell_height_km": 350.0,
            "antenna_geometry": "array_reference",
            "array_reference_tolerance": {"slant_tec_tecu": 1e-2},
            "minimum_elevation_deg": 1.0,
        }
    }

    clean, pairs = _run(tmp_path / "clean", ra_deg, dec_deg)
    refracted, refracted_pairs = _run(tmp_path / "z", ra_deg, dec_deg, gradient)
    assert pairs == refracted_pairs
    measured = np.angle(refracted / clean)

    # The analytic extra phase: parallel rays near zenith cross the shell one
    # antenna separation apart, measured on the shell.
    wavelength = _C_M_PER_S / _FREQUENCY_HZ
    dtheta_east = (
        _PLASMA_CONSTANT
        * _GRADIENT_EAST_TECU_PER_KM
        * _TECU
        / 1000.0
        / _FREQUENCY_HZ**2
    )
    dtheta_north = (
        _PLASMA_CONSTANT
        * _GRADIENT_NORTH_TECU_PER_KM
        * _TECU
        / 1000.0
        / _FREQUENCY_HZ**2
    )
    assert math.degrees(dtheta_east) * 3600.0 == pytest.approx(36.95, abs=0.05)
    expected = np.array(
        [
            -2.0
            * math.pi
            * (
                (_EAST_M[q] - _EAST_M[p]) * dtheta_east
                + (_NORTH_M[q] - _NORTH_M[p]) * dtheta_north
            )
            / wavelength
            for p, q in pairs
        ]
    )
    assert float(np.max(np.abs(expected))) > 0.5
    np.testing.assert_allclose(measured, expected, rtol=2e-4, atol=1e-9)

    # The same displacement made physically, with no Z at all: East matches,
    # West is the mirror image.
    ra_step_deg = math.degrees(dtheta_east) / math.cos(math.radians(dec_deg))
    east, _ = _run(tmp_path / "east", ra_deg + ra_step_deg, dec_deg)
    west, _ = _run(tmp_path / "west", ra_deg - ra_step_deg, dec_deg)
    east_baselines = [
        index for index, (p, q) in enumerate(pairs) if _NORTH_M[p] == _NORTH_M[q]
    ]
    assert east_baselines
    for index in east_baselines:
        refracted_phase = measured[index]
        moved_east = float(np.angle(east[index] / clean[index]))
        moved_west = float(np.angle(west[index] / clean[index]))
        assert refracted_phase == pytest.approx(moved_east, rel=0.05)
        assert np.sign(refracted_phase) == -np.sign(moved_west)


# ---------------------------------------------------------------------------
# (f) the Faraday half is unchanged
# ---------------------------------------------------------------------------


def test_the_faraday_half_still_raises_the_position_angle_by_rm_lambda_squared(
    tmp_path,
) -> None:
    """Pinned: ``Z`` with no column rotates a ``Q``-only field by ``+RM lambda^2``.

    The coherency is in the canonical ``(North, East)`` sky basis, written out
    as ``B = (1/2)[[I+Q, U+iV], [U-iV, I-Q]]``, and the IAU position angle
    ``chi = (1/2) atan2(U, Q)`` (North through East) must increase by
    ``RM lambda^2`` for ``RM > 0``.  The dispersive sign change does not touch
    this half.
    """
    # Small enough that RM lambda^2 (0.62 rad) stays inside one branch of the
    # position angle, which is defined modulo pi.
    rotation_measure = 0.1
    term = _resolved_z(
        tmp_path,
        {
            "tec": {"kind": "constant", "vertical_tec_tecu": 0.0},
            "antenna_geometry": "array_reference",
            "array_reference_tolerance": {"slant_tec_tecu": 1e-2},
            "minimum_elevation_deg": 0.0,
            "faraday": {"rotation_measure_rad_m2": rotation_measure},
        },
    )
    frequency = 1.2e8
    angle = rotation_measure * (_C_M_PER_S / frequency) ** 2
    matrix = _z_matrices(term, _directions(np.array([60.0])), frequency)[0]

    np.testing.assert_allclose(
        matrix,
        np.array(
            [
                [math.cos(angle), -math.sin(angle)],
                [math.sin(angle), math.cos(angle)],
            ]
        ),
        rtol=0.0,
        atol=1e-15,
    )

    coherency = 0.5 * np.array([[2.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    rotated = matrix @ coherency @ matrix.conj().T
    stokes_q = float(np.real(rotated[0, 0] - rotated[1, 1]))
    stokes_u = float(np.real(rotated[0, 1] + rotated[1, 0]))
    position_angle = 0.5 * math.atan2(stokes_u, stokes_q)
    assert position_angle == pytest.approx(angle, abs=1e-12)
