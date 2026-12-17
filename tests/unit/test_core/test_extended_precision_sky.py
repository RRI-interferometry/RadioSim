"""``float128`` sky arithmetic keeps its precision (the ``extended`` preset).

Each test uses values that float64 cannot hold, so any intermediate rounding to
float64 shows up as an error of about 1e-16 against an exact rational oracle,
far above the 80-bit rounding (about 5e-20) the tests allow. Only platforms
whose ``long double`` is wider than float64 (x86-64) can run them; on arm64
macOS ``np.longdouble`` is float64 and they are skipped.
"""

from __future__ import annotations

from fractions import Fraction

import healpy as hp
import numpy as np
import pytest

from radiosim.core.polarization import stokes_to_coherency
from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky import (
    HealpixData,
    MonopoleConvention,
    SkyModel,
    SkyProvenance,
    SourceSubtractionStatus,
    create_from_arrays,
    materialize_healpix_model,
    prepare_sky_model,
    subtract_bright_sources,
)
from radiosim.core.sky.support.backend_helpers import sum_per_pixel

LD = np.longdouble
WIDE = np.finfo(LD).nmant > np.finfo(np.float64).nmant
pytestmark = pytest.mark.skipif(
    not WIDE, reason="np.longdouble is float64 on this platform"
)
# Three times the 80-bit unit roundoff: one rounding of each operand of a
# ratio plus the ratio itself.
BOUND = 3 * Fraction(1, 2**64)
FREQ = np.array([100e6])


def _exact(value: object) -> Fraction:
    """The exact rational value of a real float of any width."""
    mantissa, exponent = np.frexp(LD(value))
    return Fraction(int(np.ldexp(mantissa, 64)), 2**64) * Fraction(2) ** int(exponent)


def _relative_error(got: object, want: Fraction) -> Fraction:
    return abs(_exact(got) - want) / abs(want)


def _weights() -> np.ndarray:
    """Three weights of ``1 + 0.4 ulp(1)``: each rounds to 1.0 in float64."""
    return np.full(3, LD(1) + LD(2) ** -52 * LD(2) / LD(5), dtype=LD)


def _maps128() -> PrecisionConfig:
    return PrecisionConfig.extended().with_overrides(
        sky_model={"healpix_maps": "float128"}
    )


@pytest.mark.parametrize("backend_name", [None, "numpy"])
def test_long_double_weights_are_summed_at_their_width(backend_name):
    from radiosim.backends import get_backend

    weights = _weights()
    backend = None if backend_name is None else get_backend(backend_name)

    sums = np.asarray(sum_per_pixel(np.array([2, 2, 2]), weights, 4, backend))

    assert sums.dtype == LD
    assert sums.shape == (4,)
    assert _relative_error(sums[2], sum(map(_exact, weights))) <= BOUND
    assert np.all(sums[[0, 1, 3]] == 0)


def _points(precision: PrecisionConfig, flux: np.ndarray) -> SkyModel:
    n = flux.size
    return create_from_arrays(
        np.full(n, 0.5),
        np.full(n, -0.5),
        flux,
        spectral_index=np.zeros(n),
        reference_frequency=100e6,
        precision=precision,
    )


def _flux_in_pixel(sky: SkyModel, unit: SkyModel) -> LD:
    """Binned flux in Jy: the map over the map of a 1 Jy source, same pixel."""
    pixel = int(np.flatnonzero(np.asarray(unit.healpix.maps[0]))[0])
    return LD(sky.healpix.maps[0][pixel]) / LD(unit.healpix.maps[0][pixel])


def test_points_binned_into_a_float128_map_keep_their_sum():
    precision = _maps128()
    weights = _weights()
    unit = materialize_healpix_model(
        _points(precision, np.array([1.0])), nside=8, frequencies=FREQ
    )

    binned = materialize_healpix_model(
        _points(precision, weights.copy()), nside=8, frequencies=FREQ
    )

    assert binned.healpix.maps.dtype == LD
    got = _flux_in_pixel(binned, unit)
    assert _relative_error(got, sum(map(_exact, weights))) <= BOUND


def test_points_combined_with_a_map_keep_their_sum():
    precision = _maps128()
    weights = _weights()
    unit = materialize_healpix_model(
        _points(precision, np.array([1.0])), nside=8, frequencies=FREQ
    )
    elsewhere = create_from_arrays(
        np.array([2.0]),
        np.array([0.3]),
        np.array([1.0]),
        spectral_index=np.zeros(1),
        reference_frequency=100e6,
        precision=precision,
    )

    combined = prepare_sky_model(
        [
            _points(precision, weights.copy()),
            materialize_healpix_model(elsewhere, nside=8, frequencies=FREQ),
        ],
        representation="healpix_map",
        nside=8,
        frequencies=FREQ,
        precision=precision,
        assume_disjoint=True,
        mixed_model_policy="allow",
    )

    assert combined.healpix.maps.dtype == LD
    got = _flux_in_pixel(combined, unit)
    assert _relative_error(got, sum(map(_exact, weights))) <= BOUND


def test_coherency_of_long_double_stokes_is_long_double():
    w = _weights()[:1]
    i, q, u, v = w, w / LD(2), w / LD(4), w / LD(8)

    coherency = stokes_to_coherency(i, q, u, v)

    assert coherency.dtype == np.clongdouble
    exact_i, exact_q = _exact(i[0]), _exact(q[0])
    exact_u, exact_v = _exact(u[0]), _exact(v[0])
    assert _relative_error(coherency[0, 0, 0].real, (exact_i + exact_q) / 2) <= BOUND
    assert _relative_error(coherency[0, 1, 1].real, (exact_i - exact_q) / 2) <= BOUND
    assert _relative_error(coherency[0, 0, 1].real, exact_u / 2) <= BOUND
    assert _relative_error(coherency[0, 0, 1].imag, exact_v / 2) <= BOUND


def test_subtraction_leaves_untouched_float128_pixels_exactly_as_given():
    nside = 32
    npix = hp.nside2npix(nside)
    resol = hp.nside2resol(nside)
    frequencies = np.array([100e6, 150e6, 200e6])
    omega = 4.0 * np.pi / npix
    # A background float64 cannot hold, plus one bright Gaussian.
    maps = np.full((3, npix), LD(5) + LD(2) ** -58, dtype=LD)
    centre = hp.ang2vec(np.pi / 2 - 0.17, 0.35)
    distance = np.arccos(
        np.clip(centre @ np.array(hp.pix2vec(nside, np.arange(npix))), -1, 1)
    )
    shape = np.exp(-0.5 * (distance / (1.5 * resol / np.sqrt(8 * np.log(2)))) ** 2)
    shape /= shape.sum()
    k_b, c = 1.380649e-23, 299792458.0
    for channel, freq in enumerate(frequencies):
        maps[channel] += LD(shape * 40.0 / (2 * k_b * freq**2 / c**2 * omega / 1e-26))
    sky = SkyModel(
        healpix=HealpixData(maps=maps, nside=nside, frequencies=frequencies),
        model_name="diffuse",
        brightness_conversion="rayleigh-jeans",
        provenance=SkyProvenance(
            angular_resolution_rad=(resol, np.pi),
            monopole_convention=MonopoleConvention.ABSOLUTE_NO_CMB,
            source_subtraction=SourceSubtractionStatus.NONE,
        ),
        precision=_maps128(),
    )
    far = distance > np.radians(20.0)

    cleaned = subtract_bright_sources(
        sky,
        gate_mode="reference",
        flux_limit_jy=10.0,
        frequency_hz=150e6,
        flux_left_radius_sigma=5.0,
        inpaint_method="minimum_curvature",
    )

    out = np.asarray(cleaned.healpix.maps)
    assert out.dtype == LD
    assert np.array_equal(out[:, far], maps[:, far])
    assert not np.array_equal(out, maps)  # the source was subtracted
