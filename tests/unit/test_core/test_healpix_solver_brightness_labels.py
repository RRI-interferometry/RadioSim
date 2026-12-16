"""The HEALPix solver reads every brightness label the sky model carries.

Row 53 (audit medium 28, T3:sky-operations-F09, T2:rime-healpix-F07). Before
this change the solver read only ``brightness_conversion`` (Stokes I): a
Planck-labelled Q/U/V map was read as Rayleigh-Jeans, ``coherent_brightness_
conversion`` was ignored, and ``output_units='K.sr'`` on the polarized path
returned a Jy cube without a word.

The oracle is closed-form and independent of the solver's conversion code: a
Planck-labelled pixel of temperature ``T`` carries the same flux density as a
Rayleigh-Jeans pixel of temperature ``T x (x / expm1(x))`` with
``x = h nu / (k T)``, so the Planck-labelled cube must equal the cube of a
Rayleigh-Jeans-labelled model holding those temperatures.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from radiosim.backends.numpy_backend import NumPyBackend
from radiosim.core.hybrid import solve_sky
from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky import HealpixData, SkyModel
from radiosim.core.solver_partition import SERIAL_SOLVER_EXECUTION
from radiosim.core.time_grid import build_observation_time_grid
from radiosim.core.visibility_healpix import calculate_visibility_healpix
from tests.unit.test_core.test_visibility_accumulation import (
    LOCATION,
    _solver_components,
)

H_PLANCK = 6.62607015e-34
K_BOLTZMANN = 1.380649e-23
TIME_GRID = build_observation_time_grid(
    start_time="2025-01-01T00:00:00",
    duration_seconds=2.0,
    cadence_seconds=1.0,
    exposure_rule="full_cadence",
)
NPIX = 12


def _rj_equivalent(temperature: np.ndarray, frequency_hz: float) -> np.ndarray:
    x = H_PLANCK * frequency_hz / (K_BOLTZMANN * temperature)
    return temperature * (x / np.expm1(x))


@pytest.fixture(scope="module")
def components(tmp_path_factory: pytest.TempPathFactory) -> tuple[Any, Any, Any]:
    return _solver_components(tmp_path_factory.mktemp("row53"))


def _model(
    frequencies: np.ndarray,
    stokes_i: np.ndarray,
    pol: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
    *,
    i_label: str = "rayleigh-jeans",
    pol_label: str = "rayleigh-jeans",
    coherent: bool = False,
) -> SkyModel:
    q, u, v = pol if pol is not None else (None, None, None)
    return SkyModel(
        healpix=HealpixData(
            maps=stokes_i,
            nside=1,
            frequencies=frequencies,
            coordinate_frame="icrs",
            q_maps=q,
            u_maps=u,
            v_maps=v,
        ),
        model_name="row53",
        brightness_conversion=i_label,
        polarization_brightness_conversion=pol_label,
        coherent_brightness_conversion=coherent,
        precision=PrecisionConfig.double(),
    )


def _solve(
    components: tuple[Any, Any, Any],
    sky: SkyModel,
    *,
    polarized: bool = True,
    units: str = "Jy",
) -> np.ndarray:
    instrument, beam, receptors = components
    return np.asarray(
        calculate_visibility_healpix(
            sky,
            instrument=instrument,
            beam_system=beam,
            location=LOCATION,
            time_grid=TIME_GRID,
            frequencies=sky.healpix.frequencies,  # type: ignore[union-attr]
            backend=NumPyBackend(),
            receptors=receptors,
            include_polarization=polarized,
            output_units=units,
            pixel_measure="catalogue_flux",
        )
    )


def _positive_pol(scale: float, seed: int) -> tuple[np.ndarray, ...]:
    rng = np.random.default_rng(seed)
    return tuple(rng.uniform(0.5, 1.5, (1, NPIX)) * scale for _ in range(3))


@pytest.mark.parametrize(
    ("frequency_hz", "pol_scale_k"),
    [(50e6, 2.0), (1.4e9, 0.05)],
    ids=["low-50MHz", "high-1.4GHz"],
)
def test_planck_labelled_polarized_maps_use_the_planck_law(
    components: tuple[Any, Any, Any], frequency_hz: float, pol_scale_k: float
) -> None:
    frequencies = np.array([frequency_hz])
    stokes_i = np.full((1, NPIX), 5.0)
    pol = _positive_pol(pol_scale_k, seed=1)
    planck = _solve(components, _model(frequencies, stokes_i, pol, pol_label="planck"))
    rj_equivalent = tuple(_rj_equivalent(m, frequency_hz) for m in pol)
    expected = _solve(components, _model(frequencies, stokes_i, rj_equivalent))
    # The Planck and RJ readings differ by 4e-4 (50 MHz) to 0.8 (1.4 GHz) of
    # the cross hands; the reading is now exact to rounding.
    scale = float(np.max(np.abs(expected)))
    np.testing.assert_allclose(planck, expected, rtol=0.0, atol=1e-13 * scale)
    rj_read = _solve(components, _model(frequencies, stokes_i, pol))
    assert float(np.max(np.abs(rj_read - expected))) > 1e-6 * scale


def test_a_planck_polarized_map_with_a_non_positive_pixel_is_refused(
    components: tuple[Any, Any, Any],
) -> None:
    frequencies = np.array([150e6])
    q, u, v = _positive_pol(0.3, seed=2)
    u = u.copy()
    u[0, 3] = -0.01
    sky = _model(frequencies, np.full((1, NPIX), 5.0), (q, u, v), pol_label="planck")
    with pytest.raises(ValueError, match=r"Stokes U at 150 MHz.*1 of 12 pixel"):
        _solve(components, sky)
    # The same maps read as Rayleigh-Jeans are accepted: negative Q/U/V are
    # ordinary polarized brightness.
    _solve(components, sky.replace(polarization_brightness_conversion="rayleigh-jeans"))


def test_coherent_mode_reads_every_stokes_map_with_rayleigh_jeans(
    components: tuple[Any, Any, Any],
) -> None:
    frequencies = np.array([1.4e9])
    stokes_i = np.random.default_rng(3).uniform(0.05, 0.2, (1, NPIX))
    pol = _positive_pol(0.02, seed=4)
    rj = _solve(components, _model(frequencies, stokes_i, pol))
    coherent = _solve(
        components,
        _model(
            frequencies,
            stokes_i,
            pol,
            i_label="planck",
            pol_label="planck",
            coherent=True,
        ),
    )
    np.testing.assert_array_equal(coherent, rj)
    scalar_rj = _solve(components, _model(frequencies, stokes_i, None), polarized=False)
    scalar_coherent = _solve(
        components,
        _model(frequencies, stokes_i, None, i_label="planck", coherent=True),
        polarized=False,
    )
    np.testing.assert_array_equal(scalar_coherent, scalar_rj)


def test_k_sr_is_refused_on_the_polarized_path_and_kept_on_stokes_i(
    components: tuple[Any, Any, Any],
) -> None:
    frequencies = np.array([150e6])
    stokes_i = np.full((1, NPIX), 5.0)
    sky = _model(frequencies, stokes_i, _positive_pol(0.3, seed=5))
    with pytest.raises(ValueError, match="K.sr' is defined only for the Stokes-I"):
        _solve(components, sky, units="K.sr")
    ksr = _solve(components, sky, polarized=False, units="K.sr")
    jy = _solve(components, sky, polarized=False, units="Jy")
    assert not np.array_equal(ksr, jy)


def test_the_hybrid_driver_reads_planck_polarized_labels(
    components: tuple[Any, Any, Any],
) -> None:
    instrument, beam, receptors = components
    frequency_hz = 1.4e9
    frequencies = np.array([frequency_hz])
    stokes_i = np.full((1, NPIX), 5.0)
    pol = _positive_pol(0.05, seed=6)
    shared = {
        "sky_representation": "healpix_map",
        "source_arrays": None,
        "point_solver": None,
        "backend": NumPyBackend(),
        "instrument": instrument,
        "beam_system": beam,
        "location": LOCATION,
        "time_grid": TIME_GRID,
        "frequencies": frequencies,
        "receptors": receptors,
        "solver_execution": SERIAL_SOLVER_EXECUTION,
    }
    planck = solve_sky(
        sky_model=_model(frequencies, stokes_i, pol, pol_label="planck"),
        **shared,
        healpix_pixel_measure="catalogue_flux",
    )
    rj_equivalent = tuple(_rj_equivalent(m, frequency_hz) for m in pol)
    expected = solve_sky(
        sky_model=_model(frequencies, stokes_i, rj_equivalent),
        **shared,
        healpix_pixel_measure="catalogue_flux",
    )
    actual = np.asarray(planck.receptor_visibilities)
    reference = np.asarray(expected.receptor_visibilities)
    scale = float(np.max(np.abs(reference)))
    np.testing.assert_allclose(actual, reference, rtol=0.0, atol=1e-13 * scale)
