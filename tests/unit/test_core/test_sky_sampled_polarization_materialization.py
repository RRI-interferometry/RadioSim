"""Preserve sampled Stokes columns when rasterizing a point-source sky."""

from __future__ import annotations

from pathlib import Path

import healpy as hp
import numpy as np
import pytest
from astropy.constants import c, k_B

from radiosim.backends import get_backend
from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky import (
    PointSourceData,
    PointSpectrum,
    SkyModel,
    materialize_healpix_model,
    prepare_sky_model,
)
from tests.support.great_circle import at_pixel_centre

FREQUENCIES_HZ = np.array([100e6, 150e6, 200e6])
NSIDE = 8
RA_RAD = np.array([0.5, 0.5, 2.0])
DEC_RAD = np.array([0.1, 0.1, -0.2])
SAMPLED_I = np.array([[3.0, 4.0, 5.0], [4.0, 6.0, 8.0], [9.0, 8.0, 7.0]])
SAMPLED_POL = np.array([[0.0, 0.0, 0.0], [0.4, -0.1, 0.2], [-0.5, 0.3, -0.4]])


def _sampled_sky(
    *,
    q: np.ndarray | None = None,
    u: np.ndarray | None = None,
    v: np.ndarray | None = None,
    reference_quv: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    polarization_from_reference: str | None = None,
) -> SkyModel:
    zeros = np.zeros(3)
    reference = reference_quv or (zeros, zeros, zeros)
    precision = PrecisionConfig.double()
    precision = precision.model_copy(
        update={
            "sky_model": precision.sky_model.model_copy(
                update={"healpix_maps": "float64"}
            )
        }
    )
    return SkyModel(
        point=PointSourceData(
            ra_rad=RA_RAD.copy(),
            dec_rad=DEC_RAD.copy(),
            flux=SAMPLED_I[0].copy(),
            spectral_index=zeros.copy(),
            stokes_q=reference[0].copy(),
            stokes_u=reference[1].copy(),
            stokes_v=reference[2].copy(),
            ref_freq=np.full(3, FREQUENCIES_HZ[0]),
            spectrum=PointSpectrum(
                flux=SAMPLED_I.copy(),
                frequencies=FREQUENCIES_HZ.copy(),
                stokes_q=q,
                stokes_u=u,
                stokes_v=v,
                polarization_from_reference=polarization_from_reference,
            ),
        ),
        reference_frequency=FREQUENCIES_HZ[0],
        precision=precision,
    )


def _kelvin_oracle(flux_jy: np.ndarray) -> np.ndarray:
    """Integrate each source's Jy into pixels, then apply the physical RJ law."""
    npix = 12 * NSIDE**2
    omega_sr = 4 * np.pi / npix
    pixels = hp.ang2pix(NSIDE, np.pi / 2 - DEC_RAD, RA_RAD)
    assert pixels[0] == pixels[1]
    assert pixels[2] != pixels[0]
    expected = np.zeros((len(FREQUENCIES_HZ), npix))
    for channel, frequency_hz in enumerate(FREQUENCIES_HZ):
        kelvin_per_jy = (
            c.value**2 * 1e-26 / (2 * k_B.value * frequency_hz**2 * omega_sr)
        )
        for source, pixel in enumerate(pixels):
            expected[channel, pixel] += flux_jy[channel, source] * kelvin_per_jy
    return expected


def _centred(q: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each source's Q/U (Jy) in the basis of its pixel's centre."""
    moved = at_pixel_centre(q + 1j * u, RA_RAD, DEC_RAD, NSIDE)
    return moved.real, moved.imag


def _assert_maps(
    sky: SkyModel, expected_quv: tuple[np.ndarray, np.ndarray, np.ndarray]
) -> None:
    """``expected_quv`` are the sources' own Q/U/V in Jy, at their positions."""
    assert sky.healpix is not None
    np.testing.assert_allclose(
        sky.healpix.maps, _kelvin_oracle(SAMPLED_I), rtol=5e-15, atol=0
    )
    amplitude = _kelvin_oracle(np.hypot(expected_quv[0], expected_quv[1])).max()
    expected_quv = (*_centred(expected_quv[0], expected_quv[1]), expected_quv[2])
    for name, expected_jy in zip(
        ("q_maps", "u_maps", "v_maps"), expected_quv, strict=True
    ):
        actual = getattr(sky.healpix, name)
        assert actual is not None, f"sampled polarization was dropped from {name}"
        # Rotating Q/U rounds each against the polarized amplitude; V is exact.
        np.testing.assert_allclose(
            actual,
            _kelvin_oracle(expected_jy),
            rtol=5e-15,
            atol=0 if name == "v_maps" else 5e-15 * amplitude,
        )
        # Also check signed integrated flux after colliding sources are merged.
        omega_sr = 4 * np.pi / (12 * NSIDE**2)
        jy_per_kelvin = (
            2 * k_B.value * FREQUENCIES_HZ**2 * omega_sr / c.value**2 / 1e-26
        )
        np.testing.assert_allclose(
            actual.sum(axis=1) * jy_per_kelvin,
            expected_jy.sum(axis=1),
            rtol=5e-15,
            atol=1e-15,
        )


@pytest.mark.parametrize("component", ["q", "u", "v"])
@pytest.mark.parametrize("entry_point", ["materialize", "prepare"])
def test_zero_reference_stokes_preserves_later_sampled_polarization(
    component: str, entry_point: str
) -> None:
    zeros = np.zeros_like(SAMPLED_POL)
    q = SAMPLED_POL.copy() if component == "q" else zeros.copy()
    u = SAMPLED_POL.copy() if component == "u" else zeros.copy()
    v = SAMPLED_POL.copy() if component == "v" else None
    if component == "v":
        q, u = None, None
    sky = _sampled_sky(q=q, u=u, v=v)
    if entry_point == "materialize":
        converted = materialize_healpix_model(
            sky, nside=NSIDE, frequencies=FREQUENCIES_HZ
        )
    else:
        converted = prepare_sky_model(
            [sky],
            representation="healpix_map",
            nside=NSIDE,
            frequencies=FREQUENCIES_HZ,
        )
    expected = tuple(
        SAMPLED_POL if label == component else zeros for label in ("q", "u", "v")
    )
    _assert_maps(converted, expected)


def test_all_negative_sampled_v_is_detected_by_magnitude() -> None:
    negative_v = -np.abs(SAMPLED_POL)
    sky = _sampled_sky(v=negative_v)
    converted = materialize_healpix_model(sky, nside=NSIDE, frequencies=FREQUENCIES_HZ)
    zeros = np.zeros_like(SAMPLED_POL)
    _assert_maps(converted, (zeros, zeros, negative_v))


@pytest.mark.parametrize("sampled", ["qu", "v"])
def test_missing_sampled_columns_follow_the_table_at_the_reference_fraction(
    sampled: str,
) -> None:
    """Owner decision D24: no fixed-in-Jy fallback; ``fractional`` scales with I."""
    reference_q = np.array([0.1, -0.2, 0.3])
    reference_u = np.array([-0.15, 0.05, -0.25])
    reference_v = np.array([0.2, -0.1, 0.4])
    sky = _sampled_sky(
        q=SAMPLED_POL.copy() if sampled == "qu" else None,
        u=-SAMPLED_POL.copy() if sampled == "qu" else None,
        v=SAMPLED_POL.copy() if sampled == "v" else None,
        reference_quv=(reference_q, reference_u, reference_v),
        polarization_from_reference="fractional",
    )
    converted = materialize_healpix_model(sky, nside=NSIDE, frequencies=FREQUENCIES_HZ)
    # The reference frequency is channel 0, where the table I is SAMPLED_I[0].
    fraction = SAMPLED_I / SAMPLED_I[0]
    expected_q = SAMPLED_POL if sampled == "qu" else reference_q * fraction
    expected_u = -SAMPLED_POL if sampled == "qu" else reference_u * fraction
    expected_v = SAMPLED_POL if sampled == "v" else reference_v * fraction
    _assert_maps(converted, (expected_q, expected_u, expected_v))


@pytest.mark.parametrize("amplitude", [0.0, 1e-30])
def test_zero_and_subthreshold_sampled_columns_remain_unpolarized(
    amplitude: float,
) -> None:
    dust = np.full_like(SAMPLED_POL, amplitude)
    sky = _sampled_sky(q=dust, u=-dust, v=dust.copy())
    converted = materialize_healpix_model(sky, nside=NSIDE, frequencies=FREQUENCIES_HZ)
    assert converted.healpix is not None
    assert converted.healpix.q_maps is None
    assert converted.healpix.u_maps is None
    assert converted.healpix.v_maps is None


def test_sampled_materialization_matches_existing_public_combination_path() -> None:
    sky = _sampled_sky(q=SAMPLED_POL.copy(), u=-SAMPLED_POL.copy(), v=None)
    combined = prepare_sky_model(
        [sky, sky],
        representation="healpix_map",
        nside=NSIDE,
        frequencies=FREQUENCIES_HZ,
        mixed_model_policy="allow",
    )
    assert combined.healpix is not None
    expected_q, expected_u = _centred(2 * SAMPLED_POL, -2 * SAMPLED_POL)
    amplitude = _kelvin_oracle(np.hypot(expected_q, expected_u)).max()
    for name, expected in (("q_maps", expected_q), ("u_maps", expected_u)):
        actual = getattr(combined.healpix, name)
        assert actual is not None
        np.testing.assert_allclose(
            actual, _kelvin_oracle(expected), rtol=5e-15, atol=5e-15 * amplitude
        )
    materialized = materialize_healpix_model(
        sky, nside=NSIDE, frequencies=FREQUENCIES_HZ
    )
    assert materialized.healpix is not None
    assert materialized.healpix.q_maps is not None
    np.testing.assert_allclose(
        combined.healpix.q_maps, 2 * materialized.healpix.q_maps, rtol=5e-15, atol=0
    )


def test_sampled_only_polarization_materializes_on_dask_cpu() -> None:
    pytest.importorskip("dask")
    sky = _sampled_sky(
        q=SAMPLED_POL.copy(), u=-SAMPLED_POL.copy(), v=SAMPLED_POL.copy()
    )
    backend = get_backend(
        "dask", mode="cpu", precision=sky.precision, chunks="whole_array"
    )
    converted = materialize_healpix_model(
        sky, nside=NSIDE, frequencies=FREQUENCIES_HZ, backend=backend
    )
    _assert_maps(converted, (SAMPLED_POL, -SAMPLED_POL, SAMPLED_POL))


def test_sampled_only_polarization_is_written_to_readonly_memmaps(
    tmp_path: Path,
) -> None:
    sky = _sampled_sky(
        q=SAMPLED_POL.copy(), u=-SAMPLED_POL.copy(), v=SAMPLED_POL.copy()
    )
    converted = materialize_healpix_model(
        sky,
        nside=NSIDE,
        frequencies=FREQUENCIES_HZ,
        memmap_path=str(tmp_path),
    )
    _assert_maps(converted, (SAMPLED_POL, -SAMPLED_POL, SAMPLED_POL))
    assert converted.healpix is not None
    for name in ("maps", "q_maps", "u_maps", "v_maps"):
        array = getattr(converted.healpix, name)
        assert isinstance(array, np.memmap)
        assert not array.flags.writeable
