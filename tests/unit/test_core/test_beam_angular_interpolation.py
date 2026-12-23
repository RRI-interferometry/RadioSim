"""Angular interpolation of BeamFITS responses between the stored nodes.

Two properties are tested, both against expectations written here and never
against a second call of the code under test.

**The full-efield basis.** pyuvdata stores the field along the azimuth and
zenith-angle directions, a pair that turns once per turn of azimuth, so near the
zenith a uniform field reads as ``cos`` and ``sin`` of the azimuth.  A linear
interpolator in that basis errs by ``|E| step**2 / 8`` next to the zenith
however smooth the field is.  RadioSim removes the turn before it interpolates.

* A field that is *uniform* in the non-turning basis has no interpolation error
  at all.
* Two crossed ideal dipoles, whose response here is the dot product of each
  dipole axis with the two tangent vectors, keep only the zenith-angle term
  ``step_za**2 / 8`` near the zenith.  The azimuth term there is
  ``sin(za)**2`` small.

**The bicubic option.** Its error falls as the fourth power of the grid step,
where bilinear falls as the second.  Its values are compared with a tensor
product of one-dimensional ``scipy.interpolate.CubicSpline`` fits (a tridiagonal
solve for piecewise polynomials), while production evaluates FITPACK B-splines
through pyuvdata.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError
from scipy.interpolate import CubicSpline

from radiosim.core.beam.errors import UnsupportedBeamCoordinateError
from radiosim.io.beam_config import FITSBeamSourceConfig
from tests.fixtures.beamfits import (
    build_efield_uvbeam,
    build_scalar_efield_uvbeam,
    canonical_frequency_grid,
)
from tests.unit.test_core.test_sci005_full_efield import (
    ANT0,
    FULL_EFIELD_NORMALIZATION,
    fits_beams,
    load_efield_system,
)

DEGREE = np.pi / 180.0


def grid(step_azimuth_deg: float, step_zenith_deg: float) -> tuple[Any, Any]:
    """Return a full-circle azimuth axis and a zenith-to-horizon axis."""
    azimuth = np.arange(round(360 / step_azimuth_deg)) * step_azimuth_deg * DEGREE
    zenith = np.linspace(0.0, np.pi / 2.0, round(90 / step_zenith_deg) + 1)
    return azimuth, zenith


def directions(
    low_deg: float, high_deg: float, count: int = 4000
) -> tuple[np.ndarray, np.ndarray]:
    """Return random ``(azimuth, zenith angle)`` between two zenith angles."""
    rng = np.random.default_rng(6363)
    return (
        rng.uniform(0.0, 2.0 * np.pi, count),
        rng.uniform(low_deg, high_deg, count) * DEGREE,
    )


def dipoles(azimuth: np.ndarray, zenith: np.ndarray) -> np.ndarray:
    """Return ``[..., feed, (-theta, +azimuth)]`` for East and North dipoles."""
    azimuth, zenith = np.broadcast_arrays(azimuth, zenith)
    theta = np.stack(
        [np.cos(zenith) * np.cos(azimuth), np.cos(zenith) * np.sin(azimuth)], axis=-1
    )
    around = np.stack([-np.sin(azimuth), np.cos(azimuth)], axis=-1)
    return np.stack([-theta, around], axis=-1)


def uniform_field(azimuth: np.ndarray, zenith: np.ndarray) -> np.ndarray:
    """Return Ludwig's third co-polar pair, of constant magnitude everywhere.

    ``E_x = cos(phi) theta - sin(phi) phi`` and
    ``E_y = sin(phi) theta + cos(phi) phi``.
    """
    azimuth, _ = np.broadcast_arrays(azimuth, zenith)
    cosine, sine = np.cos(azimuth), np.sin(azimuth)
    return np.stack(
        [np.stack([-cosine, -sine], axis=-1), np.stack([-sine, cosine], axis=-1)],
        axis=-2,
    )


def efield_beam(field: Any, azimuth: np.ndarray, zenith: np.ndarray) -> Any:
    """Store ``field`` as ``data[(azimuth, zenith angle), feed, f, za, az]``."""
    values = field(azimuth[None, :], zenith[:, None])
    values = values / np.max(np.abs(values))
    data = np.zeros(
        (2, 2, canonical_frequency_grid().size, zenith.size, azimuth.size),
        dtype=np.complex128,
    )
    data[0] = np.moveaxis(values[..., 1], -1, 0)[:, None]
    data[1] = -np.moveaxis(values[..., 0], -1, 0)[:, None]
    return build_efield_uvbeam(
        zenith_angle_rad=zenith, azimuth_uv_rad=azimuth, data_array=data
    )


def scalar_beam(values: np.ndarray, azimuth: np.ndarray, zenith: np.ndarray) -> Any:
    """Store one scalar voltage on both co-polar diagonals of every channel."""
    beam = build_scalar_efield_uvbeam(azimuth_uv_rad=azimuth, zenith_angle_rad=zenith)
    data = np.zeros(beam.data_array.shape, dtype=np.complex128)
    data[0, 0] = values
    data[1, 1] = values
    beam.data_array = data
    return beam


def load(tmp_path: Path, beam: Any, method: str, **kwargs: Any) -> Any:
    """Load ``beam`` with ``angular_interpolation: method``."""
    path = tmp_path / f"{method}.beamfits"
    path.write_bytes(b"injected dependency transport")
    beams = fits_beams(path, **kwargs)
    beams["beam"]["angular_interpolation"] = method
    system, _, _ = load_efield_system(tmp_path, beam=beam, beams=beams)
    return system


def native(system: Any, azimuth: np.ndarray, zenith: np.ndarray) -> np.ndarray:
    """Return the evaluator's own matrices, before ``C`` and the sky rotation."""
    runtime = system._BeamSystem__runtime
    evaluator = runtime.evaluator_by_handler_id[runtime.handler_id_by_antenna[ANT0]]
    return evaluator.evaluate_numpy(
        np.pi / 2.0 - zenith, np.pi / 2.0 - azimuth, 100e6, 60000.0
    )


def worst(measured: np.ndarray, expected: np.ndarray) -> float:
    return float(np.max(np.abs(measured - expected)))


# --- the full-efield basis -----------------------------------------------------


@pytest.mark.parametrize("method", ["bilinear", "bicubic"])
def test_a_field_uniform_in_the_non_turning_basis_has_no_interpolation_error(
    tmp_path: Path, method: str
) -> None:
    azimuth, zenith = grid(10.0, 10.0)
    system = load(tmp_path, efield_beam(uniform_field, azimuth, zenith), method)
    at = directions(0.0, 90.0)
    assert worst(native(system, *at), uniform_field(*at)) < 1e-14


def test_the_azimuth_turn_no_longer_limits_bilinear_next_to_the_zenith(
    tmp_path: Path,
) -> None:
    """A coarse azimuth axis costs ``step_az**2 / 8`` in the turning basis."""
    azimuth, zenith = grid(5.0, 1.0)
    system = load(tmp_path, efield_beam(dipoles, azimuth, zenith), "bilinear")
    at = directions(0.0, 5.0)
    zenith_term = (1.0 * DEGREE) ** 2 / 8.0
    turning_basis = (5.0 * DEGREE) ** 2 / 8.0
    # The azimuth term left is that of ``(1 - cos za) cos(2 phi) / 2``.
    azimuth_term = turning_basis * 4.0 * (1.0 - np.cos(5.0 * DEGREE)) / 2.0
    error = worst(native(system, *at), dipoles(*at))
    assert error <= 1.01 * (zenith_term + azimuth_term)
    assert error < 0.06 * turning_basis


@pytest.mark.parametrize("method", ["bilinear", "bicubic"])
def test_a_stored_node_is_returned_to_rounding(tmp_path: Path, method: str) -> None:
    azimuth, zenith = grid(15.0, 15.0)
    system = load(tmp_path, efield_beam(dipoles, azimuth, zenith), method)
    at_azimuth, at_zenith = np.meshgrid(azimuth, zenith)
    at = (at_azimuth.ravel(), at_zenith.ravel())
    assert worst(native(system, *at), dipoles(*at)) < 2e-15


# --- the bicubic option ----------------------------------------------------------


@pytest.mark.parametrize(("method", "order"), [("bilinear", 2), ("bicubic", 4)])
def test_the_error_falls_with_the_order_of_the_spline(
    tmp_path: Path, method: str, order: int
) -> None:
    """Fourth against second order, each inside its one-dimensional bound.

    Between nodes a linear interpolant errs by at most ``h**2 |f2| / 8`` and a
    cubic spline by ``5 h**4 |f4| / 384`` per axis.  ``f2`` and ``f4`` are the second and
    fourth derivatives; the ``n``-th is
    at most 1 along the zenith angle and ``2**n (1 - cos za) / 2`` along azimuth.
    """
    at = directions(15.0, 75.0)
    errors = []
    for step in (6.0, 3.0):
        azimuth, zenith = grid(step, step)
        system = load(tmp_path, efield_beam(dipoles, azimuth, zenith), method)
        errors.append(worst(native(system, *at), dipoles(*at)))
    assert np.log2(errors[0] / errors[1]) == pytest.approx(order, abs=0.3)
    scale = (3.0 * DEGREE) ** order / 8.0 * (1.0 if order == 2 else 5.0 / 48.0)
    along_azimuth = 2.0**order * (1.0 - np.cos(75.0 * DEGREE)) / 2.0
    assert errors[1] < scale * (1.0 + along_azimuth)


def test_bicubic_scalar_values_match_an_independent_tensor_spline(
    tmp_path: Path,
) -> None:
    azimuth, zenith = grid(20.0, 9.0)
    row = np.cos(zenith[:, None]) ** 2
    stored = row * (1.0 + 0.2j * np.sin(zenith[:, None]) * np.cos(2 * azimuth))
    stored = stored / np.max(np.abs(stored))
    system = load(
        tmp_path,
        scalar_beam(stored, azimuth, zenith),
        "bicubic",
        normalization="peak",
        time_convention="exp_plus_i_omega_t",
    )
    at_azimuth, at_zenith = directions(0.0, 90.0, 200)
    # pyuvdata continues the circle by three samples on each side.
    wide = np.concatenate([azimuth[-3:] - 2 * np.pi, azimuth, azimuth[:3] + 2 * np.pi])
    values = np.concatenate([stored[:, -3:], stored, stored[:, :3]], axis=1)
    along_zenith = CubicSpline(zenith, values, axis=0)(at_zenith)
    expected = np.array(
        [
            CubicSpline(wide, one)(where)
            for one, where in zip(along_zenith, at_azimuth, strict=True)
        ]
    )
    measured = native(system, at_azimuth, at_zenith)
    np.testing.assert_allclose(measured[:, 0, 0], expected, rtol=0, atol=1e-13)
    np.testing.assert_array_equal(measured[:, 0, 0], measured[:, 1, 1])


def flat_top(zenith: np.ndarray) -> np.ndarray:
    """Unity out to 30 degrees and 0.1 beyond: a cubic spline overshoots it."""
    return np.where(zenith < 31.0 * DEGREE, 1.0, 0.1)


@pytest.mark.parametrize("full_efield", [False, True])
def test_the_voltage_ceiling_bounds_a_bicubic_overshoot(
    tmp_path: Path, full_efield: bool
) -> None:
    azimuth, zenith = grid(10.0, 10.0)
    if full_efield:

        def field(az: np.ndarray, za: np.ndarray) -> np.ndarray:
            return uniform_field(az, za) * flat_top(za)[..., None, None]

        system = load(tmp_path, efield_beam(field, azimuth, zenith), "bicubic")
    else:
        stored = flat_top(zenith)[:, None] * np.ones(azimuth.size)
        system = load(
            tmp_path,
            scalar_beam(stored, azimuth, zenith),
            "bicubic",
            normalization="peak",
        )
    sampled = native(system, *directions(0.0, 90.0))
    largest = float(np.max(np.linalg.norm(sampled, ord=2, axis=(1, 2))))
    ceiling = system.voltage_operator_ceiling(ANT0, frequency_hz=100e6)
    assert largest > 1.05
    assert largest <= ceiling < 1.3 * largest


@pytest.mark.parametrize("full_efield", [False, True])
def test_bicubic_refuses_fewer_than_four_zenith_rows(
    tmp_path: Path, full_efield: bool
) -> None:
    azimuth, zenith = grid(10.0, 45.0)
    if full_efield:
        beam, options = efield_beam(dipoles, azimuth, zenith), {}
    else:
        beam = scalar_beam(np.ones((3, azimuth.size)), azimuth, zenith)
        options = {"normalization": "peak"}
    load(tmp_path, beam, "bilinear", **options)
    with pytest.raises(UnsupportedBeamCoordinateError, match="at least 4 zenith"):
        load(tmp_path, beam, "bicubic", **options)


# --- the document and the fingerprints ------------------------------------------


def test_the_choice_is_required_names_both_readings_and_is_closed() -> None:
    with pytest.raises(ValidationError) as missing:
        FITSBeamSourceConfig(path="a.beamfits")
    message = str(missing.value)
    assert "angular_interpolation is required" in message
    assert "no default" in message
    assert "'bilinear'" in message and "'bicubic'" in message
    for method in ("bilinear", "bicubic"):
        chosen = FITSBeamSourceConfig(path="a.beamfits", angular_interpolation=method)
        assert chosen.angular_interpolation == method
    with pytest.raises(ValidationError, match="angular_interpolation"):
        FITSBeamSourceConfig(path="a.beamfits", angular_interpolation="cubic")


def test_a_missing_choice_keeps_the_other_errors_of_the_block() -> None:
    with pytest.raises(ValidationError) as missing:
        FITSBeamSourceConfig.model_validate(
            {"path": "a.beamfits", "normalization": "unit"}
        )
    locations = {error["loc"] for error in missing.value.errors()}
    assert locations == {("angular_interpolation",), ("normalization",)}


@pytest.mark.parametrize("normalization", ["peak", FULL_EFIELD_NORMALIZATION])
def test_each_method_has_its_own_definition_and_handler_fingerprint(
    tmp_path: Path, normalization: str
) -> None:
    azimuth, zenith = grid(30.0, 15.0)
    beam = (
        scalar_beam(np.ones((zenith.size, azimuth.size)), azimuth, zenith)
        if normalization == "peak"
        else efield_beam(dipoles, azimuth, zenith)
    )
    bilinear, bicubic = (
        load(tmp_path, beam, method, normalization=normalization).state.handlers[0]
        for method in ("bilinear", "bicubic")
    )
    assert bilinear.definition_fingerprint != bicubic.definition_fingerprint
    assert bilinear.scientific_fingerprint != bicubic.scientific_fingerprint
