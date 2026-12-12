"""``concat_point_sources`` keeps per-channel ``PointSpectrum`` tables."""

from __future__ import annotations

import numpy as np
import pytest

from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky import (
    MonopoleConvention,
    SkyModel,
    SkyProvenance,
    create_from_arrays,
)
from radiosim.core.sky.combine import concat_point_sources
from radiosim.core.sky.combine.concat import PointSpectrumConcatError
from radiosim.core.sky.combine.engine import _combine_models
from radiosim.core.sky.containers import PointSourceData, PointSpectrum

FREQS = np.array([100e6, 150e6, 200e6])


@pytest.fixture
def precision() -> PrecisionConfig:
    return PrecisionConfig.double()


def _sky(
    precision: PrecisionConfig,
    n: int,
    *,
    offset: float,
    freqs: np.ndarray | None = FREQS,
    polarized: bool = False,
    name: str = "m",
) -> SkyModel:
    sky = create_from_arrays(
        ra_rad=offset + 0.01 * np.arange(n),
        dec_rad=np.full(n, -0.5),
        flux=np.full(n, 1.0),
        spectral_index=np.full(n, -0.7),
        ref_freq=np.full(n, 150e6),
        reference_frequency=150e6,
        precision=precision,
        model_name=name,
        provenance=SkyProvenance(
            monopole_convention=MonopoleConvention.ABSOLUTE_NO_CMB,
        ),
    )
    if freqs is None:
        return sky
    flux = 1.0 + offset + np.arange(n)[None, :] + 0.1 * np.arange(len(freqs))[:, None]
    spectrum = PointSpectrum(
        flux=flux,
        frequencies=freqs,
        stokes_q=0.1 * flux if polarized else None,
        stokes_u=0.2 * flux if polarized else None,
    )
    point = sky.point
    return sky.replace(
        point=PointSourceData(
            ra_rad=point.ra_rad,
            dec_rad=point.dec_rad,
            flux=point.flux,
            spectral_index=point.spectral_index,
            stokes_q=point.stokes_q,
            stokes_u=point.stokes_u,
            stokes_v=point.stokes_v,
            ref_freq=point.ref_freq,
            spectrum=spectrum,
        )
    )


def test_concat_preserves_spectra_on_identical_axis(precision):
    a = _sky(precision, 3, offset=0.0)
    b = _sky(precision, 2, offset=1.0)

    data = concat_point_sources([a, b], precision=precision)

    spectrum = data["spectrum"]
    assert isinstance(spectrum, PointSpectrum)
    np.testing.assert_array_equal(spectrum.frequencies, FREQS)
    np.testing.assert_array_equal(
        spectrum.flux, np.concatenate([a.point.spectrum.flux, b.point.spectrum.flux], 1)
    )
    assert spectrum.stokes_q is None and spectrum.stokes_v is None


def test_concat_preserves_polarized_spectra(precision):
    a = _sky(precision, 2, offset=0.0, polarized=True)
    b = _sky(precision, 2, offset=1.0, polarized=True)

    spectrum = concat_point_sources([a, b], precision=precision)["spectrum"]

    np.testing.assert_array_equal(
        spectrum.stokes_q,
        np.concatenate([a.point.spectrum.stokes_q, b.point.spectrum.stokes_q], 1),
    )
    np.testing.assert_array_equal(
        spectrum.stokes_u,
        np.concatenate([a.point.spectrum.stokes_u, b.point.spectrum.stokes_u], 1),
    )


def test_combined_point_model_carries_spectrum(precision):
    a = _sky(precision, 3, offset=0.0)
    b = _sky(precision, 2, offset=1.0)

    combined = _combine_models(
        [a, b],
        representation="point_sources",
        mixed_model_policy="allow",  # two catalogues sharing sky; this test is about the merge, not the gate
    )

    assert combined.point.spectrum is not None
    np.testing.assert_array_equal(
        combined.point.spectrum.flux,
        np.concatenate([a.point.spectrum.flux, b.point.spectrum.flux], 1),
    )


def test_concat_without_spectra_is_unchanged(precision):
    a = _sky(precision, 3, offset=0.0, freqs=None)
    b = _sky(precision, 2, offset=1.0, freqs=None)

    data = concat_point_sources([a, b], precision=precision)

    assert data["spectrum"] is None
    np.testing.assert_array_equal(
        data["flux"], np.concatenate([a.point.flux, b.point.flux])
    )


def test_concat_rejects_partial_spectra(precision):
    a = _sky(precision, 3, offset=0.0, name="with_spec")
    b = _sky(precision, 2, offset=1.0, freqs=None, name="without_spec")

    with pytest.raises(PointSpectrumConcatError, match="without_spec"):
        concat_point_sources([a, b], precision=precision)


def test_concat_rejects_different_channel_axes(precision):
    a = _sky(precision, 3, offset=0.0, name="axis_a")
    b = _sky(precision, 2, offset=1.0, freqs=FREQS * 1.01, name="axis_b")

    with pytest.raises(PointSpectrumConcatError, match="channel axis"):
        concat_point_sources([a, b], precision=precision)


def test_concat_rejects_mixed_spectrum_polarization(precision):
    a = _sky(precision, 2, offset=0.0, polarized=True, name="pol")
    b = _sky(precision, 2, offset=1.0, polarized=False, name="unpol")

    with pytest.raises(PointSpectrumConcatError, match="stokes_q/stokes_u"):
        concat_point_sources([a, b], precision=precision)


def test_point_spectrum_concat_error_is_value_error():
    assert issubclass(PointSpectrumConcatError, ValueError)
