"""HEALPix combination reads every map in its own brightness label (H13, H43).

``combine_healpix`` used to build one conversion from the *target* label and
push every input through it, so a Rayleigh-Jeans map combined into a Planck
target was read as Planck kelvins (and the reverse). Adding any second source
-- a point catalogue in a hybrid run included -- therefore rescaled an RJ map by
``x / (e^x - 1)`` under ``brightness_conversion: planck``.

Every oracle here is written from first principles with ``scipy.constants``:

* Rayleigh-Jeans intensity ``I = 2 k T nu^2 / c^2`` and its inverse;
* Planck intensity ``B_nu(T) = 2 h nu^3 / c^2 / (exp(h nu / k T) - 1)`` and its
  inverse ``T = h nu / (k ln(1 + 2 h nu^3 / (c^2 I)))``.

Intensities add; the sum is inverted into the target label.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import astropy.units as u
import healpy as hp
import numpy as np
import pytest
from astropy.coordinates import SkyCoord
from astropy.io import fits
from scipy import constants as sc

from radiosim.api import Simulator
from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky import HealpixData, SkyModel, create_from_arrays
from radiosim.core.sky.combine.healpix import combine_healpix
from radiosim.core.sky.combine.pipeline import prepare_sky_model
from radiosim.core.sky.containers.constants import BrightnessConversion as BC
from tests.fixtures.configs import valid_config_mapping, visibility_section

RJ = "rayleigh-jeans"
PLANCK = "planck"
FLOAT64 = PrecisionConfig.double().with_overrides(sky_model={"healpix_maps": "float64"})


def _rj_intensity(temperature_k: Any, freq_hz: float) -> np.ndarray:
    return 2.0 * sc.k * np.asarray(temperature_k) * freq_hz**2 / sc.c**2


def _rj_temperature(intensity: Any, freq_hz: float) -> np.ndarray:
    return np.asarray(intensity) * sc.c**2 / (2.0 * sc.k * freq_hz**2)


def _planck_intensity(temperature_k: Any, freq_hz: float) -> np.ndarray:
    x = sc.h * freq_hz / (sc.k * np.asarray(temperature_k))
    return 2.0 * sc.h * freq_hz**3 / sc.c**2 / np.expm1(x)


def _planck_temperature(intensity: Any, freq_hz: float) -> np.ndarray:
    ratio = 2.0 * sc.h * freq_hz**3 / (sc.c**2 * np.asarray(intensity))
    return sc.h * freq_hz / (sc.k * np.log1p(ratio))


_INTENSITY = {RJ: _rj_intensity, PLANCK: _planck_intensity}
_TEMPERATURE = {RJ: _rj_temperature, PLANCK: _planck_temperature}


def _uniform_model(
    temperature_k: float,
    freq_hz: float,
    label: str,
    *,
    nside: int = 2,
    name: str | None = None,
    pol_k: tuple[float, float, float] | None = None,
) -> SkyModel:
    npix = hp.nside2npix(nside)
    pol: dict[str, np.ndarray] = {}
    if pol_k is not None:
        pol = {
            key: np.full((1, npix), value)
            for key, value in zip(("q_maps", "u_maps", "v_maps"), pol_k, strict=True)
        }
    return SkyModel(
        healpix=HealpixData(
            maps=np.full((1, npix), temperature_k),
            nside=nside,
            frequencies=np.array([freq_hz]),
            **pol,
        ),
        brightness_conversion=label,
        model_name=name or f"{label}-{temperature_k:g}K",
        precision=FLOAT64,
    )


# --------------------------------------------------------------------------- #
# (a) Mixed labels, both targets, first-principles oracle
# --------------------------------------------------------------------------- #

MIXED_CASES = [
    # (T_rj [K], T_planck [K], nu [Hz]): a cold RJ map next to a warm Planck
    # map at 150 MHz, and a 30 GHz CMB-like case where the labels differ by
    # x = h nu / k T ~ 0.53.
    (20e-3, 5.0, 150e6),
    (2.7, 2.7, 30e9),
]


@pytest.mark.parametrize(("t_rj", "t_planck", "freq_hz"), MIXED_CASES)
@pytest.mark.parametrize("target", [PLANCK, RJ])
def test_mixed_labels_sum_intensities_then_invert_into_target(
    t_rj: float, t_planck: float, freq_hz: float, target: str
) -> None:
    rj_map = _uniform_model(t_rj, freq_hz, RJ)
    planck_map = _uniform_model(t_planck, freq_hz, PLANCK)
    intensity = _rj_intensity(t_rj, freq_hz) + _planck_intensity(t_planck, freq_hz)
    expected = float(_TEMPERATURE[target](intensity, freq_hz))

    for models in ([rj_map, planck_map], [planck_map, rj_map]):
        data = combine_healpix(
            models,
            ref_nside=2,
            ref_freqs=np.array([freq_hz]),
            brightness_conversion=target,
            precision=FLOAT64,
        )
        np.testing.assert_allclose(data["healpix_maps"], expected, rtol=1e-12, atol=0)

    # The public entry point labels the result with the target and stores
    # values that are correct in that label.
    combined = prepare_sky_model(
        [rj_map, planck_map],
        brightness_conversion=target,
        mixed_model_policy="allow",
        precision=FLOAT64,
    )
    assert combined.brightness_conversion is BC(target)
    assert combined.healpix is not None
    assert combined.healpix.i_brightness_conversion == target
    np.testing.assert_allclose(combined.healpix.maps, expected, rtol=1e-12, atol=0)
    np.testing.assert_allclose(
        _INTENSITY[target](combined.healpix.maps, freq_hz),
        intensity,
        rtol=1e-12,
        atol=0,
    )


@pytest.mark.parametrize(("t_rj", "t_planck", "freq_hz"), MIXED_CASES)
def test_same_label_inputs_are_converted_into_a_different_target(
    t_rj: float, t_planck: float, freq_hz: float
) -> None:
    """All-Planck inputs into an RJ target were added as if they were RJ."""
    models = [
        _uniform_model(t_planck, freq_hz, PLANCK, name="a"),
        _uniform_model(t_rj + t_planck, freq_hz, PLANCK, name="b"),
    ]
    intensity = _planck_intensity(t_planck, freq_hz) + _planck_intensity(
        t_rj + t_planck, freq_hz
    )
    data = combine_healpix(
        models,
        ref_nside=2,
        ref_freqs=np.array([freq_hz]),
        brightness_conversion=RJ,
        precision=FLOAT64,
    )
    np.testing.assert_allclose(
        data["healpix_maps"], _rj_temperature(intensity, freq_hz), rtol=1e-12, atol=0
    )

    models = [
        _uniform_model(t_rj, freq_hz, RJ, name="a"),
        _uniform_model(t_planck, freq_hz, RJ, name="b"),
    ]
    data = combine_healpix(
        models,
        ref_nside=2,
        ref_freqs=np.array([freq_hz]),
        brightness_conversion=PLANCK,
        precision=FLOAT64,
    )
    intensity = _rj_intensity(t_rj, freq_hz) + _rj_intensity(t_planck, freq_hz)
    np.testing.assert_allclose(
        data["healpix_maps"],
        _planck_temperature(intensity, freq_hz),
        rtol=1e-12,
        atol=0,
    )


def test_mixed_labels_with_point_sources_and_polarization() -> None:
    """Point flux adds in intensity; Q/U/V stay K_RJ under either label."""
    freq_hz = 30e9
    nside = 2
    omega = 4.0 * np.pi / hp.nside2npix(nside)
    pol = (0.3, -0.2, 0.05)
    rj_map = _uniform_model(2.0, freq_hz, RJ, nside=nside, pol_k=pol)
    planck_map = _uniform_model(3.0, freq_hz, PLANCK, nside=nside)
    pixel = 7
    theta, phi = hp.pix2ang(nside, pixel)
    point = create_from_arrays(
        ra_rad=np.array([phi]),
        dec_rad=np.array([np.pi / 2 - theta]),
        flux=np.array([1.5]),
        spectral_index=np.array([0.0]),
        stokes_q=np.array([0.4]),
        stokes_u=np.array([-0.1]),
        stokes_v=np.array([0.02]),
        ref_freq=np.array([freq_hz]),
        precision=FLOAT64,
    )
    data = combine_healpix(
        [rj_map, planck_map, point],
        ref_nside=nside,
        ref_freqs=np.array([freq_hz]),
        brightness_conversion=PLANCK,
        precision=FLOAT64,
    )
    jy = 1e-26
    intensity = np.full(
        hp.nside2npix(nside),
        _rj_intensity(2.0, freq_hz) + _planck_intensity(3.0, freq_hz),
    )
    intensity[pixel] += 1.5 * jy / omega
    np.testing.assert_allclose(
        data["healpix_maps"][0],
        _planck_temperature(intensity, freq_hz),
        rtol=1e-12,
        atol=0,
    )
    rj_per_jy = sc.c**2 / (2.0 * sc.k * freq_hz**2) * jy / omega
    for key, diffuse, flux in zip(
        ("healpix_q_maps", "healpix_u_maps", "healpix_v_maps"),
        pol,
        (0.4, -0.1, 0.02),
        strict=True,
    ):
        expected = np.full(hp.nside2npix(nside), diffuse)
        expected[pixel] += flux * rj_per_jy
        np.testing.assert_allclose(data[key][0], expected, rtol=1e-12, atol=1e-15)


def test_all_rayleigh_jeans_fast_path_is_bit_exact() -> None:
    """Every input and the target RJ: the kelvins add exactly, no round trip."""
    rng = np.random.default_rng(13)
    npix = hp.nside2npix(2)
    maps = [rng.normal(0.0, 0.01, (2, npix)) for _ in range(2)]
    models = [
        SkyModel(
            healpix=HealpixData(
                maps=values, nside=2, frequencies=np.array([100e6, 150e6])
            ),
            model_name=f"m{index}",
            precision=FLOAT64,
        )
        for index, values in enumerate(maps)
    ]
    data = combine_healpix(
        models,
        ref_nside=2,
        ref_freqs=np.array([100e6, 150e6]),
        brightness_conversion=RJ,
        precision=FLOAT64,
    )
    assert data["healpix_maps"].tobytes() == (maps[0] + maps[1]).tobytes()


def test_unknown_target_label_raises() -> None:
    model = _uniform_model(1.0, 150e6, RJ)
    with pytest.raises(ValueError, match="thermodynamic"):
        combine_healpix(
            [model, model],
            ref_nside=2,
            ref_freqs=np.array([150e6]),
            brightness_conversion="thermodynamic",
            precision=FLOAT64,
        )


# --------------------------------------------------------------------------- #
# (c) The Planck domain still raises, never clips
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("bad_value", [0.0, -1e-3, np.nan])
@pytest.mark.parametrize("target", [PLANCK, RJ])
def test_planck_input_outside_domain_raises_under_either_target(
    bad_value: float, target: str
) -> None:
    planck_map = _uniform_model(5.0, 150e6, PLANCK, name="bad-planck")
    assert planck_map.healpix is not None
    maps = np.array(planck_map.healpix.maps)
    maps[0, 3] = bad_value
    bad = planck_map.replace(healpix=planck_map.healpix.replace(maps=maps))
    rj_map = _uniform_model(1.0, 150e6, RJ)
    with pytest.raises(
        ValueError, match=r"'bad-planck'.*brightness_conversion='planck'.*T <= 0"
    ):
        prepare_sky_model(
            [rj_map, bad],
            brightness_conversion=target,
            mixed_model_policy="allow",
            precision=FLOAT64,
        )


def test_negative_rj_pixels_are_kept_under_rj_and_rejected_under_planck() -> None:
    freq_hz = 150e6
    rj_map = _uniform_model(1e-3, freq_hz, RJ)
    assert rj_map.healpix is not None
    maps = np.array(rj_map.healpix.maps)
    maps[0, 0] = -0.5
    negative = rj_map.replace(healpix=rj_map.healpix.replace(maps=maps))
    planck_map = _uniform_model(0.1, freq_hz, PLANCK)

    combined = prepare_sky_model(
        [negative, planck_map],
        brightness_conversion=RJ,
        mixed_model_policy="allow",
        precision=FLOAT64,
    )
    assert combined.healpix is not None
    expected = _rj_temperature(
        _rj_intensity(-0.5, freq_hz) + _planck_intensity(0.1, freq_hz), freq_hz
    )
    assert expected < 0
    np.testing.assert_allclose(combined.healpix.maps[0, 0], expected, rtol=1e-12)

    with pytest.raises(
        ValueError, match=r"summed Stokes-I intensity at 150 MHz.*'planck' target"
    ):
        prepare_sky_model(
            [negative, planck_map],
            brightness_conversion=PLANCK,
            mixed_model_policy="allow",
            precision=FLOAT64,
        )


def test_polarized_maps_not_labelled_rayleigh_jeans_are_refused() -> None:
    freq_hz = 150e6
    rj_pol = _uniform_model(1.0, freq_hz, RJ, pol_k=(0.1, -0.05, 0.01))
    planck_pol = rj_pol.replace(polarization_brightness_conversion=PLANCK)
    other = _uniform_model(2.0, freq_hz, RJ, name="other")

    combined = prepare_sky_model(
        [rj_pol, other],
        brightness_conversion=PLANCK,
        mixed_model_policy="allow",
        precision=FLOAT64,
    )
    assert combined.healpix is not None
    assert combined.healpix.q_maps is not None
    np.testing.assert_allclose(combined.healpix.q_maps[0], 0.1, rtol=1e-12)

    with pytest.raises(
        ValueError, match=r"polarization_brightness_conversion='planck'"
    ):
        prepare_sky_model(
            [planck_pol, other],
            brightness_conversion=PLANCK,
            mixed_model_policy="allow",
            precision=FLOAT64,
        )


@pytest.mark.parametrize("target", [RJ, PLANCK])
def test_hybrid_merges_declared_monopoles_in_intensity(target: str) -> None:
    freq_hz = 150e6
    rj_map = _uniform_model(0.3, freq_hz, RJ)
    rj_map = rj_map.replace(
        provenance=rj_map.provenance.replace(monopole_k=0.3, sky_coverage="full_sky")
    )
    points = create_from_arrays(
        ra_rad=np.array([0.1]),
        dec_rad=np.array([-0.2]),
        flux=np.array([1.0]),
        spectral_index=np.array([0.0]),
        ref_freq=np.array([freq_hz]),
        brightness_conversion=target,
        precision=FLOAT64,
    )
    # A full-sky zero monopole on the catalogue lets the merged provenance keep
    # the declared values, so the label rule alone decides the result.
    points = points.replace(
        provenance=points.provenance.replace(monopole_k=0.0, sky_coverage="full_sky")
    )

    combined = prepare_sky_model(
        [rj_map, points],
        brightness_conversion=target,
        mixed_model_policy="allow",
        precision=FLOAT64,
    )
    assert combined.point is not None and combined.healpix is not None
    # Row 48 (F12): the monopoles merge as intensities at the first channel.
    # A Planck 0 K catalogue monopole is zero intensity, so the merged value is
    # the RJ map's 0.3 K read back in the target label: 0.3 K under RJ, and
    # under Planck the blackbody temperature of that intensity (this test used
    # to require the value be dropped whenever the labels differed).
    if target == RJ:
        assert combined.provenance.monopole_k == pytest.approx(0.3, rel=1e-12)
    else:
        h, k_b, c = 6.62607015e-34, 1.380649e-23, 299792458.0
        intensity_si = 2.0 * k_b * freq_hz**2 * 0.3 / c**2
        expected = (h * freq_hz / k_b) / np.log1p(
            2.0 * h * freq_hz**3 / (c**2 * intensity_si)
        )
        assert combined.provenance.monopole_k == pytest.approx(expected, rel=1e-12)
        assert abs(expected - 0.3) > 1e-3


# --------------------------------------------------------------------------- #
# (b) Public path: an RJ map plus a point catalogue under a global Planck label
# --------------------------------------------------------------------------- #

NSIDE = 16
FREQ_HZ = 150e6
MAP_T_K = 20e-3
NEAR_TRANSIT_START = "2025-01-01T15:50:00"


def _write_full_sky_fits(path: Path, temperature_k: float) -> None:
    image = np.full((181, 361), temperature_k, dtype=np.float64)
    header = fits.PrimaryHDU(image).header
    for key, value in {
        "CTYPE1": "RA---CAR",
        "CTYPE2": "DEC--CAR",
        "CRPIX1": 181.0,
        "CRPIX2": 91.0,
        "CRVAL1": 180.0,
        "CRVAL2": 0.0,
        "CDELT1": -1.0,
        "CDELT2": 1.0,
        "CUNIT1": "deg",
        "CUNIT2": "deg",
        "BUNIT": "K",
    }.items():
        header[key] = value
    fits.PrimaryHDU(image, header=header).writeto(path, overwrite=True)


def _write_point_skyh5(path: Path) -> None:
    from pyradiosky import SkyModel as PyRadioSkyModel

    stokes = np.zeros((4, 1, 2), dtype=np.float64)
    stokes[0, 0] = [3.0, 1.2]
    PyRadioSkyModel(
        name=["a", "b"],
        skycoord=SkyCoord(
            ra=[0.5, 10.0] * u.deg, dec=[-30.0, -25.0] * u.deg, frame="icrs"
        ),
        spectral_type="flat",
        stokes=stokes * u.Jy,
    ).write_skyh5(str(path), clobber=True)


def _sources(tmp_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    fits_path = tmp_path / "rj_map.fits"
    point_path = tmp_path / "points.skyh5"
    if not fits_path.exists():
        _write_full_sky_fits(fits_path, MAP_T_K)
        _write_point_skyh5(point_path)
    healpix_source = {
        "kind": "fits_image",
        "filename": str(fits_path),
        "representation": "healpix_map",
        "nside": NSIDE,
        "resampling": "interpolate",
        "resolution_limit": 1e-3,
        # The map's own label; the document's global label is Planck.
        "brightness_conversion": RJ,
    }
    point_source = {
        "kind": "pyradiosky_file",
        "filename": str(point_path),
        "reference_frequency_hz": FREQ_HZ,
    }
    return healpix_source, point_source


def _simulator(
    directory: Path, sources: list[dict[str, Any]], representation: str
) -> Simulator:
    directory.mkdir(parents=True, exist_ok=True)
    mapping = valid_config_mapping(
        directory,
        obs_time={
            "start_time": NEAR_TRANSIT_START,
            "duration_seconds": 1.0,
            "time_step_seconds": 1.0,
            "exposure_rule": "full_cadence",
        },
        frequency={
            "mode": "explicit",
            "channel_frequencies_hz": [FREQ_HZ],
            "channel_widths_hz": [1e6],
        },
        baseline_selection={"correlations": "all"},
        sky_model={
            "sources": sources,
            "brightness_conversion": PLANCK,
            "mixed_model_policy": "allow",
        },
        visibility=visibility_section(representation),
        execution={
            "precision": {"preset": None, "sky_model": {"healpix_maps": "float64"}}
        },
    )
    return Simulator.from_mapping(mapping, base_dir=directory)


def test_hybrid_keeps_rj_map_intensity_under_a_global_planck_label(
    tmp_path: Path,
) -> None:
    healpix_source, point_source = _sources(tmp_path)

    hybrid_sim = _simulator(
        tmp_path / "hybrid", [healpix_source, point_source], "hybrid"
    )
    hybrid = hybrid_sim.run(progress=False)
    point = _simulator(tmp_path / "point", [point_source], "point_sources").run(
        progress=False
    )
    healpix_sim = _simulator(tmp_path / "healpix", [healpix_source], "healpix_map")
    healpix = healpix_sim.run(progress=False)

    # The single HEALPix source keeps its own RJ label; the hybrid payload is
    # relabelled with the global Planck target but holds the same intensity.
    assert healpix_sim._sky_model.brightness_conversion is BC.RAYLEIGH_JEANS
    hybrid_sky = hybrid_sim._sky_model
    assert hybrid_sky.brightness_conversion is BC.PLANCK
    assert hybrid_sky.healpix is not None
    np.testing.assert_allclose(
        _planck_intensity(hybrid_sky.healpix.maps, FREQ_HZ),
        _rj_intensity(MAP_T_K, FREQ_HZ),
        rtol=1e-12,
        atol=0,
    )

    expected = point.visibilities + healpix.visibilities
    assert np.any(healpix.visibilities != 0) and np.any(point.visibilities != 0)
    scale = np.max(np.abs(expected))
    np.testing.assert_allclose(
        hybrid.visibilities, expected, rtol=0, atol=1e-11 * scale
    )
