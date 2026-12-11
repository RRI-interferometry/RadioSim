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
    mapping["noise"] = _noise()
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


def _independent_hemisphere_area(
    voltage: Any, diameter_over_wavelength: float, wavelength: float
) -> float:
    """``lambda^2 / (2 pi int_0^{pi/2} E(pi D sin t / lambda)^2 sin t dt)``."""

    def integrand(theta: float) -> float:
        argument = math.pi * diameter_over_wavelength * math.sin(theta)
        return float(voltage(np.array([argument]))[0]) ** 2 * math.sin(theta)

    edges = np.linspace(0.0, math.pi / 2.0, int(40 * diameter_over_wavelength) + 51)
    total = sum(
        integrate.quad(integrand, low, high, epsabs=0.0, epsrel=1e-13, limit=200)[0]
        for low, high in zip(edges[:-1], edges[1:], strict=True)
    )
    return wavelength**2 / (2.0 * math.pi * total)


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
