"""HEALPix-to-point conversion keeps every emitting pixel and every channel.

Expected fluxes use the Rayleigh-Jeans law written out with astropy's
constants; the end-to-end check compares the HEALPix and the point solver,
which share no conversion.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import healpy as hp
import numpy as np
import pytest
from astropy.constants import c, k_B

from radiosim import Simulator
from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky import (
    HealpixData,
    PointSpectrum,
    SkyModel,
    create_from_arrays,
    materialize_point_sources_model,
    prepare_sky_model,
)
from radiosim.core.sky.combine import pipeline
from radiosim.core.sky.support.frequencies import OffGridFrequencyError
from tests.fixtures.configs import valid_config_mapping, visibility_section

PRECISION = PrecisionConfig.double()
NSIDE = 4
NPIX = 12 * NSIDE**2
FREQUENCIES = np.array([100e6, 101e6, 102e6])

pytestmark = pytest.mark.filterwarnings("ignore:HEALPix-to-point-source conversion")


def _jy(cube: np.ndarray, frequencies: np.ndarray = FREQUENCIES) -> np.ndarray:
    omega = 4 * np.pi / NPIX
    factor = 2 * k_B.value * frequencies**2 / c.value**2 * omega / 1e-26
    return cube * factor[:, None]


def _cubes(seed: int = 50) -> dict[str, np.ndarray]:
    """Zero-mean I with polarization; every channel is drawn independently."""
    rng = np.random.default_rng(seed)
    maps = rng.normal(0.0, 100.0, (3, NPIX))
    maps -= maps.mean(axis=1, keepdims=True)
    return {
        "maps": maps,
        "q_maps": rng.normal(0.0, 30.0, (3, NPIX)),
        "u_maps": rng.normal(0.0, 30.0, (3, NPIX)),
        "v_maps": rng.normal(0.0, 5.0, (3, NPIX)),
    }


def _sky(
    cubes: dict[str, np.ndarray],
    frequencies: np.ndarray = FREQUENCIES,
    frame: str = "icrs",
) -> SkyModel:
    return SkyModel(
        healpix=HealpixData(
            **cubes, nside=NSIDE, frequencies=frequencies, coordinate_frame=frame
        ),
        reference_frequency=float(frequencies[0]),
        precision=PRECISION,
    )


def _points(sky: SkyModel, **options: float):
    point = materialize_point_sources_model(sky, lossy=True, **options).point
    assert point is not None and point.spectrum is not None
    return point


def test_a_zero_mean_polarized_sky_keeps_every_stokes_sample() -> None:
    cubes = _cubes()
    point = _points(_sky(cubes))
    assert point.n_sources == NPIX
    for name, maps in (
        ("flux", "maps"),
        ("stokes_q", "q_maps"),
        ("stokes_u", "u_maps"),
        ("stokes_v", "v_maps"),
    ):
        expected = _jy(cubes[maps])
        np.testing.assert_allclose(
            getattr(point.spectrum, name), expected, rtol=1e-14, err_msg=name
        )
        np.testing.assert_allclose(getattr(point, name), expected[0], rtol=1e-14)
    # The positive pixels alone hold about half the absolute flux.
    assert abs(point.flux.sum()) < 1e-12 * np.abs(point.flux).sum()


def test_only_pixels_empty_in_every_map_and_channel_are_left_out() -> None:
    cubes = {name: np.zeros((3, NPIX)) for name in _cubes()}
    cubes["maps"][2, 5] = -1.0
    cubes["q_maps"][1, 9] = 2.0
    cubes["v_maps"][0, 20] = -3.0
    point = _points(_sky(cubes))
    theta, phi = hp.pix2ang(NSIDE, [5, 9, 20])
    np.testing.assert_array_equal(point.ra_rad, phi)
    np.testing.assert_array_equal(point.dec_rad, np.pi / 2 - theta)
    np.testing.assert_array_equal(point.flux, 0.0)


@pytest.mark.parametrize("bad", [np.nan, np.inf, hp.UNSEEN])
@pytest.mark.parametrize("name", ["maps", "q_maps"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_a_masked_pixel_is_refused(name: str, bad: float, dtype: type) -> None:
    cubes = {key: cube.astype(dtype) for key, cube in _cubes().items()}
    cubes[name][1, 7] = bad
    with pytest.raises(ValueError, match="1 of 192 pixels .* healpy.UNSEEN"):
        materialize_point_sources_model(_sky(cubes), lossy=True)


def test_channels_stored_in_any_order_give_an_ascending_table() -> None:
    cubes = _cubes()
    order = np.array([2, 0, 1])
    shuffled = {name: cube[order] for name, cube in cubes.items()}
    point = _points(_sky(shuffled, FREQUENCIES[order]))
    np.testing.assert_array_equal(point.spectrum.frequencies, FREQUENCIES)
    np.testing.assert_allclose(
        point.spectrum.stokes_u, _jy(cubes["u_maps"]), rtol=1e-14
    )
    np.testing.assert_array_equal(point.flux, point.spectrum.flux[2])


def test_flux_limit_cuts_the_tables_with_the_columns() -> None:
    cubes = _cubes()
    reference = _jy(cubes["maps"])[0]
    limit = float(np.median(np.abs(reference)))
    point = _points(_sky(cubes), flux_limit=limit)
    kept = reference >= limit
    np.testing.assert_allclose(
        point.spectrum.flux, _jy(cubes["maps"])[:, kept], rtol=1e-14
    )


def test_flux_limit_keeps_a_source_exactly_at_it() -> None:
    cubes = _cubes()
    flux = _points(_sky(cubes)).flux
    limit = float(np.sort(flux)[-5])
    assert limit > 0.0
    kept = _points(_sky(cubes), flux_limit=limit).flux
    np.testing.assert_array_equal(kept, flux[flux >= limit])
    assert kept.size == 5 and kept.min() == limit


def test_signed_sampled_sources_pass_the_model_check() -> None:
    sky = create_from_arrays(
        ra_rad=np.array([1.0, 2.0]),
        dec_rad=np.array([-0.5, -0.4]),
        flux=np.array([-3.0, 4.0]),
        reference_frequency=float(FREQUENCIES[0]),
        precision=PRECISION,
    )
    assert sky.point is not None
    with pytest.raises(ValueError, match="negative values"):
        sky.check()
    table = np.array([[-3.0, 4.0], [2.0, -1.0], [0.0, 5.0]])
    sampled = dataclasses.replace(
        sky.point, spectrum=PointSpectrum(flux=table, frequencies=FREQUENCIES)
    )
    sky.replace(point=sampled).check()


def test_a_catalogue_joins_a_converted_map_on_its_channels() -> None:
    """The catalogue's power law is evaluated at the map's channels."""
    flux, alpha, q = np.array([3.0, 4.0]), np.array([-0.7, -0.9]), np.array([0.1, 0.2])
    catalogue = create_from_arrays(
        ra_rad=np.array([1.0, 2.0]),
        dec_rad=np.array([-0.5, -0.4]),
        flux=flux,
        spectral_index=alpha,
        stokes_q=q,
        reference_frequency=150e6,
        precision=PRECISION,
    )
    intensity_only = {"maps": _cubes()["maps"]}
    combined = prepare_sky_model(
        [catalogue, _sky(intensity_only)],
        representation="point_sources",
        allow_lossy=True,
        mixed_model_policy="allow",
        frequency=float(FREQUENCIES[0]),
    )
    assert combined.point is not None and combined.point.spectrum is not None
    spectrum = combined.point.spectrum
    scale = (FREQUENCIES[:, None] / 150e6) ** alpha
    np.testing.assert_allclose(spectrum.flux[:, :2], flux * scale, rtol=1e-14)
    np.testing.assert_allclose(
        spectrum.flux[:, 2:], _jy(intensity_only["maps"]), rtol=1e-14
    )
    assert spectrum.stokes_q is not None
    np.testing.assert_allclose(spectrum.stokes_q[:, :2], q * scale, rtol=1e-14)
    np.testing.assert_array_equal(spectrum.stokes_q[:, 2:], 0.0)


def test_stokes_tables_need_a_spectrum_and_fill_only_what_is_missing() -> None:
    cubes = _cubes()
    point = _points(_sky({"maps": cubes["maps"], "v_maps": cubes["v_maps"]}))
    filled = point.with_stokes_tables(["stokes_q", "stokes_u", "stokes_v"]).spectrum
    assert filled is not None and point.spectrum is not None
    np.testing.assert_array_equal(filled.stokes_q, 0.0)
    np.testing.assert_array_equal(filled.stokes_u, 0.0)
    np.testing.assert_array_equal(filled.stokes_v, point.spectrum.stokes_v)
    np.testing.assert_array_equal(filled.flux, point.spectrum.flux)
    catalogue = create_from_arrays(
        ra_rad=np.array([1.0]),
        dec_rad=np.array([-0.5]),
        flux=np.array([3.0]),
        reference_frequency=float(FREQUENCIES[0]),
        precision=PRECISION,
    ).point
    assert catalogue is not None
    with pytest.raises(ValueError, match="carries no per-channel spectrum"):
        catalogue.with_stokes_tables(["stokes_q"])


def test_tabulated_at_refuses_a_payload_with_its_own_table() -> None:
    with pytest.raises(ValueError, match="only at its own channels"):
        _points(_sky(_cubes())).tabulated_at(FREQUENCIES)


def _visibilities(
    sky: SkyModel,
    representation: str,
    directory: Path,
    monkeypatch: pytest.MonkeyPatch,
    frequencies: np.ndarray = FREQUENCIES,
) -> np.ndarray:
    directory.mkdir()
    data = valid_config_mapping(
        directory,
        frequency={
            "mode": "explicit",
            "channel_frequencies_hz": frequencies.tolist(),
            "channel_widths_hz": [1e5] * len(frequencies),
        },
        visibility=visibility_section(
            representation,
            allow_lossy_point_rasterization=representation == "healpix_map",
        ),
        receptors={"frame": "celestial"},
    )
    monkeypatch.setattr(pipeline, "prepare_sky_model", lambda *a, **k: sky)
    result = Simulator.from_mapping(data, base_dir=directory).run(progress=False)
    return np.asarray(result.visibilities)


@pytest.mark.parametrize("frame", ["icrs", "galactic"])
def test_the_two_solvers_see_the_same_sky(
    frame: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The converted points give the map's own visibilities in every channel."""
    sky = _sky(_cubes(), frame=frame)
    points = materialize_point_sources_model(sky, lossy=True)
    from_map = _visibilities(sky, "healpix_map", tmp_path / "map", monkeypatch)
    from_points = _visibilities(
        points, "point_sources", tmp_path / "points", monkeypatch
    )
    scale = np.abs(from_map).max()
    assert scale > 0.0
    np.testing.assert_allclose(from_points, from_map, rtol=0, atol=1e-13 * scale)


def test_a_frequency_between_the_channels_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    points = materialize_point_sources_model(_sky(_cubes()), lossy=True)
    with pytest.raises(OffGridFrequencyError):
        _visibilities(
            points,
            "point_sources",
            tmp_path / "off",
            monkeypatch,
            np.array([100.5e6]),
        )
