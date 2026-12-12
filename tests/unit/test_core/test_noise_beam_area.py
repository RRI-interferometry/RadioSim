"""Effective area from the run's own beam: ``A_a = lambda^2 / Omega_a``.

Every check runs the public path, ``effective_area_m2: from_beam_solid_angle``
through ``Simulator.run``, and reads the area the noise record carries.  The
oracles are independent of RadioSim's beam code:

* the short dipole's closed form: its receptor power pattern
  ``1 - sin^2(za) cos^2(az)`` integrates to ``4 pi / 3`` over the visible
  hemisphere, so ``A = 3 lambda^2 / (4 pi)``;
* the small-angle closed forms of a circular aperture, ``A = eta A_geo``
  with ``eta = 1`` (uniform) and ``eta = (2 / alpha) tanh(alpha / 2)`` for a
  truncated Gaussian ``exp(-alpha rho^2)``.  The run integrates the real
  hemisphere, not the infinite plane, so the two differ by a term of order
  ``lambda / D``; measured over ``D / lambda`` from 4.7 to 65 it was at most
  ``0.032 lambda / D``, and the bound used here is ``0.05 lambda / D``;
* the same hemisphere integral computed with QUADPACK on SciPy's Bessel
  functions (the Gaussian far field by a 600-node Gauss-Legendre Hankel
  transform), to a relative ``1e-11``.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy import integrate, special

from radiosim.api.simulator import Simulator
from radiosim.core.noise import NOISE_GENERATOR
from tests.fixtures.configs import valid_config_mapping

SPEED_OF_LIGHT = 299_792_458.0
DIAMETER_M = 14.0  # the fixture's antennas
T_RX_K = 50.0


def _noise() -> dict[str, Any]:
    return {
        "seed": 3,
        "generator": NOISE_GENERATOR,
        "model": "independent",
        "receiver": {"t_rx_k": T_RX_K, "effective_area_m2": "from_beam_solid_angle"},
        "sky_temperature": "excluded",
        "autocorrelations": "noise_and_receiver_bias",
        "store_noiseless": False,
        "weights_export": "sample_count",
    }


def _areas(
    tmp_path: Path, frequency_mhz: float, beams: dict[str, Any], **sections: Any
) -> tuple[np.ndarray, dict[str, Any]]:
    """Return the first channel's ``(antenna, receptor)`` areas and the record."""
    return _areas_with_noise(tmp_path, frequency_mhz, beams, _noise(), **sections)


def _areas_with_noise(
    tmp_path: Path,
    frequency_mhz: float,
    beams: dict[str, Any],
    noise: dict[str, Any],
    **sections: Any,
) -> tuple[np.ndarray, dict[str, Any]]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    mapping = valid_config_mapping(
        tmp_path,
        beams=beams,
        frequency={
            "mode": "grid",
            "starting_frequency": frequency_mhz,
            "frequency_interval": 1.0,
            "frequency_bandwidth": 1.0,
            "channel_width": 1.0,
            "frequency_unit": "MHz",
        },
        **sections,
    )
    mapping["noise"] = noise
    result = Simulator.from_mapping(mapping, base_dir=tmp_path).run(progress=False)
    receiver = dict(result.noise["receiver"])
    area = np.asarray(receiver["effective_area_m2"], dtype=np.float64)
    assert area.shape[0] == 2 and area.shape[2] == 2
    return area[:, 0, :], receiver


def _circular(taper: dict[str, Any]) -> dict[str, Any]:
    return {
        "mode": "analytic",
        "model": {"kind": "circular_aperture", "taper": taper},
    }


def _visible_arc(theta: float, tilt: float) -> float:
    """Azimuthal length of the beam-frame ring ``theta`` above the true horizon.

    A beam whose own zenith is tilted by ``tilt`` from the true zenith sees
    the true zenith at beam-frame zenith angle ``tilt``; a ring point at
    beam azimuth ``phi`` (measured from that direction) has true height
    ``cos(theta) cos(tilt) + sin(theta) sin(tilt) cos(phi)``, which is
    non-negative on an arc of length ``2 acos(-cot(theta) cot(tilt))``.
    """
    if tilt == 0.0 or theta == 0.0:
        return 2.0 * math.pi
    bound = -1.0 / (math.tan(theta) * math.tan(tilt))
    return 2.0 * math.pi if bound <= -1.0 else 2.0 * math.acos(bound)


def _independent_hemisphere_area(
    voltage: Any, diameter_over_wavelength: float, wavelength: float, tilt: float = 0.0
) -> float:
    """``lambda^2 / int E(pi D sin t / lambda)^2 sin t arc(t) dt``, t in [0, pi/2].

    ``t`` is the beam-frame zenith angle: the pattern is cut at its own
    horizon (``t = pi/2``) and, for a tilted beam, at the true horizon through
    :func:`_visible_arc`, whose kink at ``t = pi/2 - tilt`` is a breakpoint.
    """

    def integrand(theta: float) -> float:
        argument = math.pi * diameter_over_wavelength * math.sin(theta)
        power = float(voltage(np.array([argument]))[0]) ** 2
        return power * math.sin(theta) * _visible_arc(theta, tilt)

    edges = np.linspace(0.0, math.pi / 2.0, int(40 * diameter_over_wavelength) + 51)
    if tilt != 0.0:
        edges = np.union1d(edges, [math.pi / 2.0 - tilt])
    total = sum(
        integrate.quad(integrand, low, high, epsabs=0.0, epsrel=1e-13, limit=200)[0]
        for low, high in zip(edges[:-1], edges[1:], strict=True)
    )
    return wavelength**2 / total


def _airy(x: np.ndarray) -> np.ndarray:
    safe = np.where(x == 0.0, 1.0, x)
    return np.where(x == 0.0, 1.0, 2.0 * special.j1(safe) / safe)


def _truncated_gaussian(alpha: float) -> Any:
    nodes, weights = np.polynomial.legendre.leggauss(600)
    rho = 0.5 * (nodes + 1.0)
    weights = 0.5 * weights
    field = np.exp(-alpha * rho**2)
    norm = float(np.sum(weights * field * rho))

    def voltage(x: np.ndarray) -> np.ndarray:
        return (
            np.sum(weights * field * rho * special.j0(np.multiply.outer(x, rho)), -1)
            / norm
        )

    return voltage


def test_the_short_dipole_area_is_three_lambda_squared_over_four_pi(
    tmp_path: Path,
) -> None:
    area, receiver = _areas(
        tmp_path, 150.0, {"mode": "analytic", "model": {"kind": "short_dipole"}}
    )
    wavelength = SPEED_OF_LIGHT / 150.0e6
    expected = 3.0 * wavelength**2 / (4.0 * math.pi)
    np.testing.assert_allclose(area, expected, rtol=1e-13, atol=0.0)
    assert receiver["effective_area_source"] == "beam_solid_angle"
    assert receiver["receptor_values"] == "per_receptor"
    # The SEFD the noise uses is 2 k T_rx / A per receptor.
    np.testing.assert_allclose(
        np.asarray(receiver["sefd_per_receptor_jy"])[:, 0, :],
        2.0 * 1.380649e-23 * T_RX_K / expected / 1e-26,
        rtol=1e-13,
    )


@pytest.mark.parametrize("frequency_mhz", [600.0, 1400.0])
@pytest.mark.parametrize("edge_taper_db", [None, 10.0])
def test_a_circular_aperture_reaches_its_aperture_efficiency(
    tmp_path: Path, frequency_mhz: float, edge_taper_db: float | None
) -> None:
    wavelength = SPEED_OF_LIGHT / (frequency_mhz * 1e6)
    ratio = DIAMETER_M / wavelength
    if edge_taper_db is None:
        taper: dict[str, Any] = {"kind": "uniform"}
        efficiency = 1.0
        voltage = _airy
    else:
        taper = {"kind": "gaussian", "edge_taper_db": edge_taper_db}
        alpha = edge_taper_db * math.log(10.0) / 20.0
        efficiency = (2.0 / alpha) * math.tanh(alpha / 2.0)
        voltage = _truncated_gaussian(alpha)
    area, _ = _areas(tmp_path, frequency_mhz, _circular(taper))
    assert np.array_equal(area[..., 0], area[..., 1])
    closed_form = efficiency * math.pi * DIAMETER_M**2 / 4.0
    assert abs(area[0, 0] / closed_form - 1.0) <= 0.05 / ratio
    if frequency_mhz == 600.0:
        reference = _independent_hemisphere_area(voltage, ratio, wavelength)
        np.testing.assert_allclose(area, reference, rtol=1e-11, atol=0.0)


def test_the_ruze_factor_is_divided_out(tmp_path: Path) -> None:
    smooth, _ = _areas(tmp_path / "smooth", 600.0, _circular({"kind": "uniform"}))
    rough_beams = _circular({"kind": "uniform"})
    rough_beams["surface_error"] = {"default": {"rms_surface_error_m": 0.02}}
    rough, _ = _areas(tmp_path / "rough", 600.0, rough_beams)
    # eta_s = exp(-(4 pi 0.02 / 0.4997)^2) = 0.776: kept in the pattern, the
    # area would rise by 1 / eta_s = 1.29.
    np.testing.assert_allclose(rough, smooth, rtol=1e-13, atol=0.0)


#: A pointed beam is zeroed below its own horizon, a great circle tilted
#: against the true one; squint does the same for each native feed.  These
#: runs integrate across both cuts and must converge under the default rule.
POINTED_MHZ = 300.0


def _tilted_reference(tilt: float) -> float:
    wavelength = SPEED_OF_LIGHT / (POINTED_MHZ * 1e6)
    return _independent_hemisphere_area(
        _airy, DIAMETER_M / wavelength, wavelength, tilt
    )


@pytest.mark.parametrize(
    ("azimuth_offset_deg", "elevation_offset_deg"), [(0.3, -1.0), (20.0, -50.0)]
)
def test_a_pointed_beam_integrates_its_tilted_pattern(
    tmp_path: Path, azimuth_offset_deg: float, elevation_offset_deg: float
) -> None:
    beams = _circular({"kind": "uniform"})
    beams["pointing"] = {
        "per_antenna": [
            {
                "antenna": {"kind": "number", "number": 0},
                "form": "azimuth_tilt",
                "azimuth_offset_deg": azimuth_offset_deg,
                "elevation_offset_deg": elevation_offset_deg,
            }
        ]
    }
    area, receiver = _areas(
        tmp_path, POINTED_MHZ, beams, receptors={"frame": "celestial"}
    )
    # Antenna 0's boresight is tilted by |elevation offset| from the zenith.
    tilted = _tilted_reference(math.radians(abs(elevation_offset_deg)))
    np.testing.assert_allclose(area[0], tilted, rtol=1e-11, atol=0.0)
    np.testing.assert_allclose(area[1], _tilted_reference(0.0), rtol=1e-11, atol=0.0)
    assert area[0, 0] != area[1, 0]
    quadrature = dict(receiver["beam_area_quadrature"])
    assert quadrature["max_estimated_relative_error"] <= 1e-10
    assert quadrature["relative_tolerance"] == 1e-10


@pytest.mark.parametrize("offset_deg", [1.0, 4.0])
def test_a_squinted_beam_integrates_each_displaced_feed(
    tmp_path: Path, offset_deg: float
) -> None:
    # Circular receptors under C E = D C: each receptor sees one native feed's
    # pattern, |d_a|^2, displaced by the squint offset (the reference
    # frequency is the channel, so the offset is exactly ``offset_deg``).
    beams = _circular({"kind": "uniform"})
    beams["squint"] = {
        "default": {
            "convention": "cotton_uson_exact_v1",
            "reference_frequency_hz": POINTED_MHZ * 1e6,
            "per_feed_offset_deg_at_reference": offset_deg,
            "mechanical_feed_position_angle_deg": 35.0,
            "positive_native_feed": "r",
        }
    }
    area, _ = _areas(
        tmp_path,
        POINTED_MHZ,
        beams,
        receptors={
            "default": {"basis": "circular"},
            "output_basis": "circular",
            "frame": "celestial",
        },
    )
    np.testing.assert_allclose(
        area, _tilted_reference(math.radians(offset_deg)), rtol=1e-11, atol=0.0
    )


def test_an_offset_reflector_integrates_each_displaced_hand(tmp_path: Path) -> None:
    """Each circular receptor sees the pattern displaced by
    ``asin(lambda sin(theta_0) / (4 pi F))``, cut at that hand's own horizon."""
    focal_length_m, feed_tilt_deg = 14.0, 31.67
    beams = _circular({"kind": "uniform"})
    beams["model"]["offset_reflector"] = {
        "convention": "adatia_rudge_squint_equivalent_v1",
        "system": "single_offset",
        "focal_length_m": focal_length_m,
        "feed_tilt_deg": feed_tilt_deg,
        "aperture_centre_offset_m": 8.4,
        "offset_direction_position_angle_deg": 30.0,
    }
    area, _ = _areas(
        tmp_path,
        POINTED_MHZ,
        beams,
        receptors={
            "default": {"basis": "circular"},
            "output_basis": "circular",
            "frame": "celestial",
        },
    )
    wavelength = SPEED_OF_LIGHT / (POINTED_MHZ * 1e6)
    tilt = math.asin(
        wavelength
        * math.sin(math.radians(feed_tilt_deg))
        / (4.0 * math.pi * focal_length_m)
    )
    np.testing.assert_allclose(area, _tilted_reference(tilt), rtol=1e-11, atol=0.0)


def test_a_pointed_and_squinted_beam_integrates_both_feeds(tmp_path: Path) -> None:
    # Boresight tilted t = 30 deg; each feed displaced by d = 4 deg along the
    # squint direction, at position angle 35 + 90 = 125 deg from body North,
    # which points away from the zenith.  The feed whose displacement makes
    # angle g with the direction to the zenith (position angle 180 deg) sits at
    # cos(tau) = cos t cos d + sin t sin d cos g from it: g = 55 and 125 deg.
    beams = _circular({"kind": "uniform"})
    beams["pointing"] = {
        "default": {
            "form": "azimuth_tilt",
            "azimuth_offset_deg": 20.0,
            "elevation_offset_deg": -30.0,
        }
    }
    beams["squint"] = {
        "default": {
            "convention": "cotton_uson_exact_v1",
            "reference_frequency_hz": POINTED_MHZ * 1e6,
            "per_feed_offset_deg_at_reference": 4.0,
            "mechanical_feed_position_angle_deg": 35.0,
            "positive_native_feed": "r",
        }
    }
    area, _ = _areas(
        tmp_path,
        POINTED_MHZ,
        beams,
        receptors={
            "default": {"basis": "circular"},
            "output_basis": "circular",
            "frame": "celestial",
        },
    )
    t, d = math.radians(30.0), math.radians(4.0)
    expected = sorted(
        _tilted_reference(
            math.acos(
                math.cos(t) * math.cos(d)
                + math.sin(t) * math.sin(d) * math.cos(math.radians(g))
            )
        )
        for g in (55.0, 125.0)
    )
    for antenna in range(2):
        np.testing.assert_allclose(
            np.sort(area[antenna]), expected, rtol=1e-11, atol=0.0
        )


#: A central blockage: it lowers the pattern below the unmodified aperture's,
#: which stays its normalization (``unmodified_ideal_aperture_v1``).
_BLOCKAGE: dict[str, Any] = {
    "normalization": "unmodified_ideal_aperture_v1",
    "blockage": {"central_diameter_ratio": 0.2, "support_legs": []},
}


def _noise_with(**receiver: Any) -> dict[str, Any]:
    noise = _noise()
    noise["receiver"] = {**noise["receiver"], **receiver}
    return noise


def test_divided_out_aperture_physics_takes_the_ideal_apertures_area(
    tmp_path: Path,
) -> None:
    plain, _ = _areas(tmp_path / "plain", 100.0, _circular({"kind": "uniform"}))
    blocked_beams = _circular({"kind": "uniform"})
    blocked_beams["aperture_physics"] = _BLOCKAGE
    blocked, receiver = _areas_with_noise(
        tmp_path / "blocked",
        100.0,
        blocked_beams,
        _noise_with(aperture_physics="divided_out"),
    )
    np.testing.assert_array_equal(blocked, plain)
    assert dict(receiver["beam_area_quadrature"])["aperture_physics"] == ("divided_out")


def test_in_pattern_aperture_physics_takes_the_blocked_patterns_area(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A central blockage of diameter ratio ``e`` subtracts the blocked disc.

    The far field is ``A(x) - e^2 A(e x)`` with ``A(x) = 2 J1(x) / x``,
    normalized to the unblocked aperture, so its area exceeds the unblocked
    one.  10 MHz keeps the 14 m dish under half a wavelength across, which
    makes the pattern quadrature cheap.
    """
    frequency_mhz = 10.0
    wavelength = SPEED_OF_LIGHT / (frequency_mhz * 1e6)
    ratio = _BLOCKAGE["blockage"]["central_diameter_ratio"]

    def blocked_voltage(x: np.ndarray) -> np.ndarray:
        return _airy(x) - ratio**2 * _airy(ratio * x)

    beams = _circular({"kind": "uniform"})
    beams["aperture_physics"] = _BLOCKAGE
    with caplog.at_level("INFO", logger="radiosim.api.simulator"):
        area, receiver = _areas_with_noise(
            tmp_path, frequency_mhz, beams, _noise_with(aperture_physics="in_pattern")
        )
    assert "Integrating the beam solid angle" in caplog.text
    across = DIAMETER_M / wavelength
    expected = _independent_hemisphere_area(blocked_voltage, across, wavelength)
    unblocked = _independent_hemisphere_area(_airy, across, wavelength)
    assert expected / unblocked > 1.05
    np.testing.assert_allclose(area, expected, rtol=1e-11, atol=0.0)
    assert dict(receiver["beam_area_quadrature"])["aperture_physics"] == "in_pattern"


def test_aperture_physics_needs_an_explicit_area_choice(tmp_path: Path) -> None:
    from radiosim.core.noise import NoiseResolutionError

    blocked_beams = _circular({"kind": "uniform"})
    blocked_beams["aperture_physics"] = _BLOCKAGE
    with pytest.raises(NoiseResolutionError) as error:
        _areas_with_noise(tmp_path, 100.0, blocked_beams, _noise())
    assert error.value.code == "noise_beam_area_aperture_choice_required"


def test_an_area_choice_without_aperture_physics_is_refused(tmp_path: Path) -> None:
    from radiosim.core.noise import NoiseResolutionError

    with pytest.raises(NoiseResolutionError) as error:
        _areas_with_noise(
            tmp_path,
            100.0,
            _circular({"kind": "uniform"}),
            _noise_with(aperture_physics="in_pattern"),
        )
    assert error.value.code == "noise_beam_area_aperture_choice_unused"


def test_an_area_choice_needs_the_beam_derived_area() -> None:
    from pydantic import ValidationError

    from radiosim.io.noise_config import ReceiverConfig

    with pytest.raises(ValidationError, match="applies only to effective_area_m2"):
        ReceiverConfig.model_validate(
            {
                "t_rx_k": 50.0,
                "effective_area_m2": 150.0,
                "aperture_physics": "in_pattern",
            }
        )
