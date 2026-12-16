"""``BeamSystem.voltage_operator_ceiling`` against densely sampled responses.

The m-mode frame certificate multiplies this number into its error bound, so a
value below the true maximum of ``||E(s)||_2`` could let a certificate pass
wrongly.  Each case here is built so that the largest response lies somewhere the
stored or on-axis peak of ``1`` does not see it:

* between two frequency channels of a BeamFITS file (cubic interpolation);
* between the last node above the horizon and the first one below it;
* between angular nodes (bicubic), alone and together with the first;
* in the skew eigenbasis of a non-orthogonal feed pair under squint;
* off axis, for a dish field that changes sign.

The response is sampled through :meth:`BeamSystem.evaluate_jones`, the call the
solvers make, and the expected maxima are closed forms written out here.

The bound is on the response in exact arithmetic; evaluating it rounds, hence
``ROUNDING``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tests.unit.test_core.test_beam_angular_interpolation import (
    DEGREE,
    efield_beam,
    grid,
    load,
    scalar_beam,
    uniform_field,
)
from tests.unit.test_core.test_offset_reflector import _offset_block, _uniform_model
from tests.unit.test_core.test_receptor_feed_pairs import _beam_system, oracle_c, pair
from tests.unit.test_core.test_sci005_full_efield import ANT0

ROUNDING = 1e-13
CHANNELS_HZ = (100e6, 110e6, 120e6, 130e6)
MIDDLE_HZ = 115e6
#: Azimuth and zenith-angle samples finer than, and off, every grid used here.
AZIMUTH = np.arange(0.0, 360.0, 2.5) * DEGREE
ZENITH = np.concatenate([np.linspace(0.0, 90.0, 361), [89.999999]]) * DEGREE


def sampled_norm(system: Any, frequency_hz: float, *, step: int = 1) -> float:
    """Return the largest sampled ``||E||_2`` over the visible hemisphere."""
    azimuth, zenith = np.meshgrid(AZIMUTH[::step], ZENITH[::step])
    jones = system.evaluate_jones(
        ANT0,
        altitude_rad=np.clip(np.pi / 2.0 - zenith.ravel(), 0.0, np.pi / 2.0),
        azimuth_rad=azimuth.ravel(),
        frequency_hz=frequency_hz,
        time_mjd=60000.0,
    )
    return float(np.max(np.linalg.norm(np.asarray(jones), ord=2, axis=(1, 2))))


def ceiling(system: Any, frequency_hz: float) -> float:
    return system.voltage_operator_ceiling(ANT0, frequency_hz=frequency_hz)


def jumping_channels(azimuth: np.ndarray, zenith: np.ndarray) -> np.ndarray:
    """Return ``[channel, za, az]``: ``-1, 1, 1, -1`` at every stored node.

    The cubic through four equally spaced channels weights them
    ``-1/16, 9/16, 9/16, -1/16`` at the middle, so the response there is ``1.25``
    although every stored channel has unit magnitude.
    """
    signs = np.array([-1.0, 1.0, 1.0, -1.0])
    return signs[:, None, None] * np.ones((zenith.size, azimuth.size))


def load_jumping(
    tmp_path: Path, method: str, kind: str, *, full_efield: bool, profile: Any = None
) -> Any:
    azimuth, zenith = grid(15.0, 10.0)
    shape = np.ones(zenith.size) if profile is None else profile(zenith)
    values = jumping_channels(azimuth, zenith) * shape[None, :, None]
    if full_efield:
        beam = efield_beam(
            lambda az, za: np.broadcast_to(
                uniform_field(az, za), (zenith.size, azimuth.size, 2, 2)
            ),
            azimuth,
            zenith,
        )
        beam.data_array = beam.data_array * values[None, None]
        options: dict[str, Any] = {}
    else:
        beam, options = (
            scalar_beam(values, azimuth, zenith),
            {"normalization": "peak"},
        )
    return load(tmp_path, beam, method, frequency_interpolation=kind, **options)


@pytest.mark.parametrize("full_efield", [False, True])
@pytest.mark.parametrize("method", ["bilinear", "bicubic"])
def test_the_ceiling_counts_a_cubic_overshoot_between_channels(
    tmp_path: Path, method: str, full_efield: bool
) -> None:
    system = load_jumping(tmp_path, method, "cubic", full_efield=full_efield)
    largest = sampled_norm(system, MIDDLE_HZ)
    assert largest == pytest.approx(1.25, abs=1e-12)
    bound = ceiling(system, MIDDLE_HZ)
    assert largest <= bound * (1.0 + ROUNDING)
    assert bound == pytest.approx(1.25, abs=1e-12)
    # In every stored channel the file's own unit peak is the bound.
    for channel in CHANNELS_HZ:
        assert ceiling(system, channel) == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("full_efield", [False, True])
def test_linear_frequency_interpolation_never_raises_the_ceiling(
    tmp_path: Path, full_efield: bool
) -> None:
    system = load_jumping(tmp_path, "bilinear", "linear", full_efield=full_efield)
    for frequency in np.linspace(100e6, 130e6, 13):
        bound = ceiling(system, float(frequency))
        assert bound == pytest.approx(1.0, abs=1e-12)
        assert sampled_norm(system, float(frequency), step=8) <= bound * (
            1.0 + ROUNDING
        )


@pytest.mark.parametrize("full_efield", [False, True])
def test_the_ceiling_counts_angular_and_frequency_overshoot_together(
    tmp_path: Path, full_efield: bool
) -> None:
    def flat_top(zenith: np.ndarray) -> np.ndarray:
        return np.where(zenith < 31.0 * DEGREE, 1.0, 0.1)

    system = load_jumping(
        tmp_path, "bicubic", "cubic", full_efield=full_efield, profile=flat_top
    )
    largest = sampled_norm(system, MIDDLE_HZ)
    assert largest > 1.25 * 1.05
    assert largest <= ceiling(system, MIDDLE_HZ) < 1.3 * largest


@pytest.mark.parametrize("method", ["bilinear", "bicubic"])
@pytest.mark.parametrize("full_efield", [False, True])
def test_the_ceiling_counts_the_first_row_below_the_horizon(
    tmp_path: Path, full_efield: bool, method: str
) -> None:
    """Rows at 88 and 92 degrees: the horizon lies halfway between them."""
    azimuth, _ = grid(15.0, 15.0)
    zenith = np.arange(0.0, 181.0, 4.0) * DEGREE
    below = zenith > np.pi / 2.0
    if full_efield:

        def field(az: np.ndarray, za: np.ndarray) -> np.ndarray:
            # Both rows of ``J`` along one field direction: norm sqrt(2) |row|.
            level = np.where(za > np.pi / 2.0, 1.0, 0.8)[..., None, None]
            return level * (np.ones((2, 2)) @ uniform_field(az, za))

        system = load(tmp_path, efield_beam(field, azimuth, zenith), method)
        # The largest stored component is one, ``sqrt(2) cos(45 deg - az)``, so
        # the field has norm ``sqrt(2)`` below the horizon.
        expected = np.sqrt(2.0) * 0.9
    else:
        values = np.where(below, 5.0, 1.0)[:, None] * np.ones(azimuth.size)
        system = load(
            tmp_path,
            scalar_beam(values, azimuth, zenith),
            method,
            normalization="peak",
        )
        expected = 3.0
    largest = sampled_norm(system, 100e6)
    bound = ceiling(system, 100e6)
    assert largest <= bound * (1.0 + ROUNDING)
    if method == "bilinear":
        assert largest == pytest.approx(expected, rel=1e-6)
        assert bound == pytest.approx(expected, rel=1e-12)


def test_random_files_never_exceed_the_ceiling(tmp_path: Path) -> None:
    """Rough complex files, sampled at frequencies between the channels."""
    azimuth, zenith = grid(30.0, 15.0)
    rng = np.random.default_rng(20261214)
    overshoots = 0
    for trial in range(6):
        (tmp_path / f"{trial}").mkdir()
        shape = (4, zenith.size, azimuth.size)
        values = rng.uniform(-1, 1, shape) + 1j * rng.uniform(-1, 1, shape)
        values[:, 0] = values[:, 0, :1]
        values /= np.max(np.abs(values), axis=(1, 2), keepdims=True)
        for method in ("bilinear", "bicubic"):
            system = load(
                tmp_path / f"{trial}",
                scalar_beam(values, azimuth, zenith),
                method,
                normalization="peak",
                time_convention="exp_plus_i_omega_t",
            )
            for frequency in (100e6, 104e6, 115e6, 127e6):
                largest = sampled_norm(system, frequency, step=2)
                overshoots += largest > 1.0 + 1e-9
                assert largest <= ceiling(system, frequency) * (1.0 + ROUNDING)
    assert overshoots > 10


# --- a non-orthogonal feed pair under squint --------------------------------------


def test_the_ceiling_counts_a_skew_feed_pair_under_squint(tmp_path: Path) -> None:
    """``E = C^-1 D C`` has norm up to ``cond(C) max |D|`` for a skew ``C``."""
    first, second = (20.0, 0.0), (0.0, 0.0)
    beams = {
        "mode": "analytic",
        "model": {"kind": "circular_aperture", "taper": {"kind": "uniform"}},
        "squint": {
            "default": {
                "convention": "differential_pointing_exact_v1",
                "reference_frequency_hz": 1.5e8,
                "per_feed_offset_deg_at_reference": 5.0,
                "mechanical_feed_position_angle_deg": 0.0,
                "positive_native_feed": "x",
            }
        },
    }
    system = _beam_system(
        tmp_path, beams, {"default": {"feeds": pair("linear", first, second)}}
    ).beam_system
    largest = sampled_norm(system, 1.5e8)
    assert largest > 1.3
    bound = ceiling(system, 1.5e8)
    assert largest <= bound * (1.0 + ROUNDING)
    assert bound == pytest.approx(np.linalg.cond(oracle_c(first, second)), rel=1e-12)


# --- analytic models ----------------------------------------------------------------


def analytic_system(tmp_path: Path, model: dict[str, Any], **beams: Any) -> Any:
    return _beam_system(
        tmp_path,
        {"mode": "analytic", "model": model, **beams},
        {"default": {"basis": "linear"}, "frame": "celestial"},
    ).beam_system


def waveguide(
    b_over_lambda: float,
    narrow_wall_over_lambda: float,
    focal_ratio: float,
    **reflector: Any,
) -> dict[str, Any]:
    return {
        "kind": "numerical_illumination",
        "illumination": {
            "kind": "open_waveguide",
            "form": "te10_ground_plane_bor1_v1",
            "pattern": "aperture",
            "focal_ratio": focal_ratio,
            "b_over_lambda": b_over_lambda,
            "narrow_wall_over_lambda": narrow_wall_over_lambda,
        },
        **reflector,
    }


CASSEGRAIN = {
    "reflector": {
        "kind": "cassegrain",
        "magnification": 1.5,
        "secondary_diameter_m": 5.0,
    }
}


@pytest.mark.parametrize(
    ("model", "above"),
    [
        (waveguide(4.0, 2.0, 0.5), 5.0),
        (waveguide(4.0, 2.0, 0.3, **CASSEGRAIN), 16.0),
    ],
)
def test_the_ceiling_counts_a_dish_field_that_changes_sign(
    tmp_path: Path, model: dict[str, Any], above: float
) -> None:
    """The on-axis integral nearly cancels and normalizes; off axis it does not."""
    system = analytic_system(tmp_path, model)
    largest = sampled_norm(system, 1.5e8, step=4)
    assert largest > above
    assert largest <= ceiling(system, 1.5e8) < 2.0 * largest


@pytest.mark.parametrize(
    "model",
    [
        {"kind": "circular_aperture", "taper": {"kind": "uniform"}},
        {
            "kind": "circular_aperture",
            "taper": {"kind": "gaussian", "edge_taper_db": 12.0},
        },
        {"kind": "circular_aperture", "taper": {"kind": "cosine"}},
        {
            "kind": "rectangular_aperture",
            "north_length_m": 14.0,
            "east_length_m": 12.0,
        },
        {
            "kind": "elliptical_aperture",
            "north_diameter_m": 14.0,
            "east_diameter_m": 12.0,
        },
        waveguide(0.7, 0.35, 0.3),
        _uniform_model(_offset_block()),
        {"kind": "short_dipole"},
    ],
)
def test_a_one_signed_aperture_and_the_short_dipole_are_bounded_by_one(
    tmp_path: Path, model: dict[str, Any]
) -> None:
    system = analytic_system(tmp_path, model)
    assert ceiling(system, 1.5e8) == 1.0
    assert sampled_norm(system, 1.5e8, step=4) <= 1.0 + ROUNDING


@pytest.mark.parametrize("blockage", [None, {"central_diameter_ratio": 0.2}])
def test_an_aberrated_and_blocked_pupil_stays_below_one(
    tmp_path: Path, blockage: dict[str, Any] | None
) -> None:
    """Coma moves the peak off axis, and the pupil is normalized without it."""
    physics: dict[str, Any] = {
        "normalization": "unmodified_ideal_aperture_v1",
        "zernike_surface": {
            "convention": "radiosim.real_unit_rms_disk_surface_height.v1",
            "modes": [{"n": 3, "m": 1, "surface_height_coefficient_m": 0.2}],
        },
    }
    if blockage is not None:
        physics["blockage"] = blockage
    system = analytic_system(
        tmp_path,
        {"kind": "circular_aperture", "taper": {"kind": "uniform"}},
        aperture_physics=physics,
    )
    # Coma keeps its mirror plane, so the displaced peak lies on the meridian.
    zenith = np.linspace(-15.0, 15.0, 121) * DEGREE
    meridian = system.evaluate_jones(
        ANT0,
        altitude_rad=np.pi / 2.0 - np.abs(zenith),
        azimuth_rad=np.where(zenith < 0.0, np.pi, 0.0),
        frequency_hz=1.5e8,
        time_mjd=60000.0,
    )
    largest = float(np.max(np.abs(meridian[:, 0, 0])))
    assert ceiling(system, 1.5e8) == 1.0
    on_axis = system.evaluate_jones(
        ANT0,
        altitude_rad=np.array([np.pi / 2.0]),
        azimuth_rad=np.zeros(1),
        frequency_hz=1.5e8,
        time_mjd=60000.0,
    )
    assert 1.05 * abs(on_axis[0, 0, 0]) < largest <= 1.0 + ROUNDING
