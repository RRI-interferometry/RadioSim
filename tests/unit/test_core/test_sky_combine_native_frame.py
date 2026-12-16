"""Canonically framed polarized HEALPix maps combine with other sources.

A polarized HEALPix payload carrying an attached canonical tangent frame (the
``pysm3`` loader with ``include_polarization``, or any source with a declared
``tangent_polarization_frame``) used to be refused by ``prepare_sky_model`` as
soon as a second source was present -- including a point catalogue in a hybrid
run. Combination now succeeds whenever every polarized contribution is
canonical IAU north-through-east in one coordinate frame, and the combined
HEALPix payload carries the canonical frame itself. Combinations whose frame
cannot be carried are still refused.

Oracles: Q/U/V add linearly in K_RJ, and a point source of flux ``S`` in a
pixel of solid angle ``Omega`` contributes ``S c^2 / (2 k nu^2 Omega)`` kelvin
(``scipy.constants``). The polarized end-to-end oracle is the additivity of the
direct sum, ``V_hybrid = V_point + V_healpix``, from separate public runs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import astropy.units as u
import healpy as hp
import numpy as np
import pytest
from astropy.coordinates import SkyCoord
from scipy import constants as sc

from radiosim.api import Simulator
from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky import HealpixData, SkyModel, create_from_arrays
from radiosim.core.sky.combine.pipeline import prepare_sky_model
from radiosim.core.sky.containers._polarization_materialization import (
    complete_model_native_identity,
)
from radiosim.core.sky.containers.point import TangentPolarizationFrame
from tests.fixtures.configs import (
    valid_config_mapping,
    visibility_section,
    with_receptor_frame,
)

FLOAT64 = PrecisionConfig.double().with_overrides(sky_model={"healpix_maps": "float64"})
FREQ_HZ = 150e6
NSIDE = 2
NPIX = 12 * NSIDE**2
OMEGA = 4.0 * np.pi / NPIX
JY = 1e-26


def _framed_map(frame: str = "icrs", *, scale: float = 1.0) -> SkyModel:
    """A pysm3-like polarized RJ map with the canonical frame attached."""
    pixels = np.arange(NPIX, dtype=np.float64)
    model = SkyModel(
        healpix=HealpixData(
            maps=scale * (10.0 + pixels / NPIX)[None, :],
            q_maps=scale * (0.2 + 0.01 * pixels)[None, :],
            u_maps=scale * (-0.3 + 0.005 * pixels)[None, :],
            v_maps=np.full((1, NPIX), 0.01 * scale),
            nside=NSIDE,
            frequencies=np.array([FREQ_HZ]),
            coordinate_frame=frame,
        ),
        model_name=f"framed-{frame}",
        precision=FLOAT64,
    )
    return complete_model_native_identity(
        model,
        source_profile="radiosim_ne_iau_v1",
        tangent_frame=TangentPolarizationFrame.canonical(frame),
    )


def _points(*, polarized: bool) -> tuple[SkyModel, int]:
    pixel = 17
    theta, phi = hp.pix2ang(NSIDE, pixel)
    model = create_from_arrays(
        ra_rad=np.array([phi]),
        dec_rad=np.array([np.pi / 2 - theta]),
        flux=np.array([4.0]),
        spectral_index=np.array([0.0]),
        stokes_q=np.array([0.8 if polarized else 0.0]),
        stokes_u=np.array([-0.6 if polarized else 0.0]),
        stokes_v=np.array([0.0]),
        ref_freq=np.array([FREQ_HZ]),
        precision=FLOAT64,
    )
    return model.replace(model_name="points"), pixel


def _assert_canonical_identity(model: SkyModel, frame: str) -> None:
    healpix = model.healpix
    assert healpix is not None
    assert healpix.tangent_polarization_frame == TangentPolarizationFrame.canonical(
        frame
    )
    assert healpix.polarization_materialization is not None
    # The attached evidence is checked against the actual stored values.
    healpix.validate_polarization_materialization(
        brightness_conversion=model.brightness_conversion
    )


def _combine(models: list[SkyModel], **kwargs: Any) -> SkyModel:
    return prepare_sky_model(
        models, mixed_model_policy="allow", precision=FLOAT64, **kwargs
    )


def test_framed_map_plus_point_catalogue_combines_in_a_hybrid() -> None:
    framed = _framed_map()
    points, _ = _points(polarized=True)
    combined = _combine([framed, points])

    assert combined.point is not None and combined.point.n_sources == 1
    assert combined.healpix is not None and framed.healpix is not None
    # Q/U pass through unchanged: no second U flip, no rescaling.
    for name in ("maps", "q_maps", "u_maps", "v_maps"):
        assert (
            getattr(combined.healpix, name).tobytes()
            == getattr(framed.healpix, name).tobytes()
        )
    _assert_canonical_identity(combined, "icrs")
    # The combined payload is identical to the input, so its fresh identity is
    # the input's identity: the run is treated exactly as the single source.
    assert (
        combined.healpix.polarization_materialization
        == framed.healpix.polarization_materialization
    )


def test_framed_map_plus_polarized_points_into_one_icrs_map() -> None:
    framed = _framed_map()
    points, pixel = _points(polarized=True)
    combined = _combine([framed, points], representation="healpix_map")

    assert combined.point is None and combined.healpix is not None
    assert framed.healpix is not None
    k_per_jy = sc.c**2 / (2.0 * sc.k * FREQ_HZ**2) * JY / OMEGA
    for name, flux in (("maps", 4.0), ("q_maps", 0.8), ("u_maps", -0.6)):
        expected = np.array(getattr(framed.healpix, name)[0])
        expected[pixel] += flux * k_per_jy
        np.testing.assert_allclose(
            getattr(combined.healpix, name)[0], expected, rtol=1e-12, atol=0
        )
    _assert_canonical_identity(combined, "icrs")


def test_two_framed_maps_and_an_unbound_map_combine() -> None:
    first = _framed_map()
    second = _framed_map(scale=0.5)
    unbound = SkyModel(
        healpix=HealpixData(
            maps=np.full((1, NPIX), 1.0),
            nside=NSIDE,
            frequencies=np.array([FREQ_HZ]),
        ),
        model_name="unbound",
        precision=FLOAT64,
    )
    combined = _combine([first, second, unbound])
    assert combined.healpix is not None
    assert first.healpix is not None and second.healpix is not None
    assert first.healpix.q_maps is not None and second.healpix.q_maps is not None
    np.testing.assert_array_equal(
        combined.healpix.q_maps, first.healpix.q_maps + second.healpix.q_maps
    )
    np.testing.assert_array_equal(
        combined.healpix.maps, first.healpix.maps + second.healpix.maps + 1.0
    )
    _assert_canonical_identity(combined, "icrs")


def test_galactic_framed_map_carries_the_galactic_frame_in_a_hybrid() -> None:
    framed = _framed_map("galactic")
    points, _ = _points(polarized=True)
    combined = _combine([framed, points])
    assert combined.point is not None
    _assert_canonical_identity(combined, "galactic")


def test_polarized_points_cannot_be_binned_into_a_galactic_framed_map() -> None:
    framed = _framed_map("galactic")
    points, _ = _points(polarized=True)
    with pytest.raises(ValueError, match=r"ICRS tangent basis.*spin-2"):
        _combine([framed, points], representation="healpix_map")
    # Unpolarized points carry no tangent basis and bin freely.
    unpolarized, _ = _points(polarized=False)
    combined = _combine([framed, unpolarized], representation="healpix_map")
    _assert_canonical_identity(combined, "galactic")


def test_mismatched_coordinate_frames_are_refused() -> None:
    galactic = SkyModel(
        healpix=HealpixData(
            maps=np.full((1, NPIX), 1.0),
            nside=NSIDE,
            frequencies=np.array([FREQ_HZ]),
            coordinate_frame="galactic",
        ),
        model_name="galactic",
        precision=FLOAT64,
    )
    with pytest.raises(ValueError, match=r"other coordinate frames.*spin-2"):
        _combine([_framed_map("icrs"), galactic])


def test_point_source_target_still_refuses_an_attached_map() -> None:
    points, _ = _points(polarized=False)
    with pytest.raises(ValueError, match="cannot carry the frame"):
        _combine(
            [_framed_map(), points], representation="point_sources", allow_lossy=True
        )


def test_stale_attached_evidence_is_still_refused() -> None:
    framed = _framed_map()
    assert framed.healpix is not None
    object.__setattr__(
        framed.healpix,
        "tangent_polarization_frame",
        TangentPolarizationFrame.canonical("galactic"),
    )
    points, _ = _points(polarized=False)
    # Validation of the attached evidence against the actual payload refuses
    # the tampered frame before any combination work.
    with pytest.raises(ValueError, match="does not match native owner"):
        _combine([framed, points])


# --------------------------------------------------------------------------- #
# Public path: a declared polarized map plus a point catalogue in a hybrid run
# --------------------------------------------------------------------------- #

SIM_NSIDE = 64  # the Simulator's default HEALPix grid when no source names one
SIM_FREQ_HZ = 100e6
CANONICAL_FRAME = TangentPolarizationFrame.canonical("icrs").as_mapping()


def _write_polarized_skyh5(path: Path) -> None:
    from pyradiosky import SkyModel as PyRadioSkyModel

    npix = 12 * SIM_NSIDE**2
    intensity = 10.0 + np.arange(npix, dtype=np.float64) / npix
    stokes = np.zeros((4, 1, npix), dtype=np.float64)
    stokes[0, 0] = intensity
    stokes[1, 0] = 0.2 * intensity
    stokes[2, 0] = -0.3 * intensity
    stokes[3, 0] = 0.05 * intensity
    PyRadioSkyModel(
        component_type="healpix",
        nside=SIM_NSIDE,
        hpx_order="ring",
        hpx_inds=np.arange(npix),
        spectral_type="full",
        freq_array=np.array([SIM_FREQ_HZ]) * u.Hz,
        stokes=stokes * u.K,
        frame="icrs",
    ).write_skyh5(str(path), clobber=True)


def _write_point_skyh5(path: Path) -> None:
    from pyradiosky import SkyModel as PyRadioSkyModel

    stokes = np.zeros((4, 1, 2), dtype=np.float64)
    stokes[0, 0] = [30.0, 12.0]
    stokes[1, 0] = [3.0, -1.0]
    stokes[2, 0] = [-2.0, 0.5]
    PyRadioSkyModel(
        name=["a", "b"],
        skycoord=SkyCoord(
            ra=[0.5, 10.0] * u.deg, dec=[-30.0, -25.0] * u.deg, frame="icrs"
        ),
        spectral_type="flat",
        stokes=stokes * u.Jy,
    ).write_skyh5(str(path), clobber=True)


def _simulator(
    directory: Path, sources: list[dict[str, Any]], representation: str
) -> Simulator:
    directory.mkdir(parents=True, exist_ok=True)
    mapping = valid_config_mapping(
        directory,
        obs_time={
            "start_time": "2025-01-01T15:50:00",
            "duration_seconds": 1.0,
            "time_step_seconds": 1.0,
            "exposure_rule": "full_cadence",
        },
        frequency={
            "mode": "explicit",
            "channel_frequencies_hz": [SIM_FREQ_HZ],
            "channel_widths_hz": [1e6],
        },
        baseline_selection={"correlations": "all"},
        sky_model={"sources": sources, "mixed_model_policy": "allow"},
        visibility=visibility_section(representation),
    )
    return Simulator.from_mapping(with_receptor_frame(mapping), base_dir=directory)


def test_declared_polarized_map_and_points_run_as_a_hybrid(tmp_path: Path) -> None:
    healpix_path = tmp_path / "polarized.skyh5"
    point_path = tmp_path / "points.skyh5"
    _write_polarized_skyh5(healpix_path)
    _write_point_skyh5(point_path)
    healpix_source = {
        "kind": "pyradiosky_file",
        "filename": str(healpix_path),
        "tangent_polarization_frame": CANONICAL_FRAME,
    }
    point_source = {
        "kind": "pyradiosky_file",
        "filename": str(point_path),
        "reference_frequency_hz": SIM_FREQ_HZ,
    }

    hybrid_sim = _simulator(
        tmp_path / "hybrid", [healpix_source, point_source], "hybrid"
    )
    hybrid = hybrid_sim.run(progress=False)
    healpix_sim = _simulator(tmp_path / "healpix", [healpix_source], "healpix_map")
    healpix = healpix_sim.run(progress=False)
    point = _simulator(tmp_path / "point", [point_source], "point_sources").run(
        progress=False
    )

    _assert_canonical_identity(hybrid_sim._sky_model, "icrs")
    single = healpix_sim._sky_model.healpix
    combined = hybrid_sim._sky_model.healpix
    assert single is not None and combined is not None
    for name in ("maps", "q_maps", "u_maps", "v_maps"):
        assert getattr(combined, name).tobytes() == getattr(single, name).tobytes()

    expected = point.visibilities + healpix.visibilities
    assert np.any(point.visibilities != 0) and np.any(healpix.visibilities != 0)
    np.testing.assert_allclose(
        hybrid.visibilities,
        expected,
        rtol=0,
        atol=1e-12 * np.max(np.abs(expected)),
    )
