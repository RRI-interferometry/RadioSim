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
from radiosim.core.sky.containers.point import (
    PointPolarizationTable,
    PointSourceData,
)
from radiosim.core.sky.containers.spectral import tabulate_source_arrays
from radiosim.core.sky.operations.frequency_grid import resample_frequency_planes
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


def _exact_kelvin_per_jansky(frequency: object) -> Fraction:
    """``c^2 / (2 k_B nu^2)`` per jansky per steradian, exactly (SI values)."""
    nu = Fraction(float(frequency))
    return Fraction(299792458) ** 2 / (2 * Fraction("1.380649e-23") * nu**2 * 10**26)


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


def _diffuse_with_source(
    nside: int,
    background: np.ndarray,
    *,
    theta: float,
    phi: float,
    source_jy: float = 40.0,
    precision: PrecisionConfig | None = None,
) -> tuple[SkyModel, np.ndarray]:
    """A three-channel map (float128 by default): ``background`` plus a Gaussian.

    Returns the model and each pixel's angular distance from the source.
    """
    npix = hp.nside2npix(nside)
    resol = hp.nside2resol(nside)
    frequencies = np.array([100e6, 150e6, 200e6])
    omega = 4.0 * np.pi / npix
    precision = _maps128() if precision is None else precision
    maps = np.repeat(np.asarray(background, dtype=LD)[None, :], 3, axis=0)
    centre = hp.ang2vec(theta, phi)
    distance = np.arccos(
        np.clip(centre @ np.array(hp.pix2vec(nside, np.arange(npix))), -1, 1)
    )
    shape = np.exp(-0.5 * (distance / (1.5 * resol / np.sqrt(8 * np.log(2)))) ** 2)
    shape /= shape.sum()
    k_b, c = 1.380649e-23, 299792458.0
    for channel, freq in enumerate(frequencies):
        maps[channel] += LD(
            shape * source_jy / (2 * k_b * freq**2 / c**2 * omega / 1e-26)
        )
    if precision.sky_model.healpix_maps != "float128":
        maps = maps.astype(np.float64)
    sky = SkyModel(
        healpix=HealpixData(maps=maps, nside=nside, frequencies=frequencies),
        model_name="diffuse",
        brightness_conversion="rayleigh-jeans",
        provenance=SkyProvenance(
            angular_resolution_rad=(resol, np.pi),
            monopole_convention=MonopoleConvention.ABSOLUTE_NO_CMB,
            source_subtraction=SourceSubtractionStatus.NONE,
        ),
        precision=precision,
    )
    return sky, distance


def _subtract(sky: SkyModel) -> SkyModel:
    return subtract_bright_sources(
        sky,
        gate_mode="reference",
        flux_limit_jy=10.0,
        frequency_hz=150e6,
        flux_left_radius_sigma=5.0,
        inpaint_method="minimum_curvature",
    )


def test_subtraction_leaves_untouched_float128_pixels_exactly_as_given():
    nside = 32
    # A background float64 cannot hold, plus one bright Gaussian.
    background = np.full(hp.nside2npix(nside), LD(5) + LD(2) ** -58, dtype=LD)
    sky, distance = _diffuse_with_source(
        nside, background, theta=np.pi / 2 - 0.17, phi=0.35
    )
    maps = np.asarray(sky.healpix.maps)
    far = distance > np.radians(20.0)

    out = np.asarray(_subtract(sky).healpix.maps)

    assert out.dtype == LD
    assert np.array_equal(out[:, far], maps[:, far])
    assert not np.array_equal(out, maps)  # the source was subtracted


def test_joint_fit_of_a_float128_map_runs_in_float64():
    """The joint fit reads the float128 buffer at float64 (SciPy refuses it).

    On a noisy background the one source at nside 4 gives overlapping
    candidates, so the joint fit runs and SciPy's bounded trust-region step
    reaches ``np.roots``, which raised ``TypeError`` on a float128 residual.
    """
    nside = 4
    npix = hp.nside2npix(nside)
    background = 5.0 + 1e-4 * np.random.default_rng(3).standard_normal(npix)
    sky, _ = _diffuse_with_source(nside, background, theta=1.4, phi=0.35)
    narrow, _ = _diffuse_with_source(
        nside, background, theta=1.4, phi=0.35, precision=PrecisionConfig.extended()
    )
    assert narrow.healpix.maps.dtype == np.float64

    wide_out = _subtract(sky)
    narrow_out = _subtract(narrow)

    wide_maps = np.asarray(wide_out.healpix.maps)
    narrow_maps = np.asarray(narrow_out.healpix.maps)
    assert wide_maps.dtype == LD
    assert np.any(wide_maps != np.asarray(sky.healpix.maps))
    # The fits start from inputs that differ in their last bits (5.7e-14 in the
    # first iterate), and the joint fit cannot hold them together: its twenty
    # overlapping candidates sit on noise, so the cost has a flat valley (with
    # every tolerance at 1e-12 SciPy had not stopped after 60000 evaluations)
    # and where it stops depends on the path. By the third evaluation the
    # iterates are 5e-4 to 2e-3 apart; one run stops on ``ftol``, the other on
    # ``xtol``. Measured on linux-64 x86 (2026-12-18): this pair ends 2.6e-8 K
    # apart under py311 (NumPy 2.3.2, SciPy 1.16.1) and 6.7e-7 K under py312
    # (NumPy 2.4.6, SciPy 1.18.0); one-ulp random changes of the narrow map
    # (12 draws each) moved the result by up to 1.1e-6 K (py311) and 7.1e-7 K
    # (py312), 2.3e-7 relative. That spread is set by the solver's stopping
    # rule, not by float64 rounding, so the bound is stated against the
    # background noise (1e-4 K): 5 % of it, about four times the largest
    # measured, and still 7e-6 of the 0.76 K subtracted at the source's pixel.
    np.testing.assert_allclose(
        wide_maps.astype(np.float64), narrow_maps, rtol=0.0, atol=0.05 * 1e-4
    )


def test_detection_ignores_structure_below_float64_resolution():
    """Candidates are found on the map read at float64, as before float128 was kept.

    A ripple of up to ``3 * 2**-57`` K on 5 K gives a float128 map many local
    maxima (each was fitted, which took over 17 minutes at nside 32); read at
    float64 the map is uniform and has none.
    """
    from radiosim.core.sky.operations.subtraction import (
        SubtractionGateMode,
        _detect_candidates,
    )

    nside = 8
    npix = hp.nside2npix(nside)
    ripple = LD(2) ** -57 * np.random.default_rng(5).integers(0, 4, npix).astype(LD)
    sky, _ = _diffuse_with_source(
        nside, LD(5) + ripple, theta=1.4, phi=0.35, source_jy=0.0
    )
    assert np.unique(np.asarray(sky.healpix.maps[1])).size > 1

    found = _detect_candidates(
        sky,
        reference_channel=1,
        threshold_jy=0.0,
        gate_mode=SubtractionGateMode.REFERENCE,
        nest=False,
    )

    assert found.size == 0


def test_long_double_weights_refuse_negative_pixel_indices():
    with pytest.raises(ValueError, match="no negative elements"):
        sum_per_pixel(np.array([-1, 1]), _weights()[:2], 4, None)


def _wide_table_point() -> PointSourceData:
    """One source whose V table holds ``w = 1 + 0.4 ulp(1)`` at both rows."""
    w = _weights()[0]
    zeros = np.zeros(1, dtype=LD)
    table = PointPolarizationTable(
        frequencies=np.array([[50e6, 200e6]]),
        stokes_q=np.zeros((1, 2), dtype=LD),
        stokes_u=np.zeros((1, 2), dtype=LD),
        stokes_v=np.full((1, 2), w, dtype=LD),
        faraday_rotation=np.array(["rotated"]),
    )
    return PointSourceData(
        ra_rad=np.array([0.5]),
        dec_rad=np.array([-0.5]),
        flux=np.full(1, LD(3) * w, dtype=LD),
        spectral_index=zeros,
        stokes_q=zeros,
        stokes_u=zeros,
        stokes_v=zeros,
        ref_freq=np.array([100e6]),
        polarization_table=table,
    )


def test_polarization_tables_are_tabulated_at_their_width():
    point = _wide_table_point()
    w = _exact(_weights()[0])

    spectrum = point.tabulated_at(np.array([100e6])).spectrum
    arrays = tabulate_source_arrays(point.as_source_arrays(), np.array([100e6]))

    for flux, v in (
        (spectrum.flux, spectrum.stokes_v),
        (arrays["per_channel_flux"], arrays["per_channel_stokes_v"]),
    ):
        assert flux.dtype == v.dtype == LD
        assert _relative_error(flux[0, 0], 3 * w) <= BOUND
        assert _relative_error(v[0, 0], w) <= BOUND


def test_map_converted_to_points_keeps_float128_fluxes():
    from radiosim.core.sky.operations.operations import (
        materialize_point_sources_model,
    )

    nside = 2
    npix = hp.nside2npix(nside)
    maps = np.full((1, npix), LD(5), dtype=LD)
    maps[0, 0] = LD(5) + LD(2) ** -56
    sky = SkyModel(
        healpix=HealpixData(maps=maps, nside=nside, frequencies=FREQ),
        model_name="diffuse",
        brightness_conversion="rayleigh-jeans",
        provenance=SkyProvenance(
            angular_resolution_rad=(hp.nside2resol(nside), np.pi),
            monopole_convention=MonopoleConvention.ABSOLUTE_NO_CMB,
            source_subtraction=SourceSubtractionStatus.NONE,
        ),
        precision=_maps128(),
    )

    point = materialize_point_sources_model(sky, lossy=True).point
    pixel = hp.ang2pix(nside, np.pi / 2 - np.asarray(point.dec_rad), point.ra_rad)
    first = int(np.flatnonzero(pixel == 0)[0])
    other = int(np.flatnonzero(pixel != 0)[0])

    assert point.flux.dtype == LD
    ratio = LD(point.flux[first]) / LD(point.flux[other])
    assert _relative_error(ratio, (5 + Fraction(1, 2**56)) / 5) <= BOUND


def test_concatenated_polarization_tables_keep_their_width():
    from types import SimpleNamespace

    from radiosim.core.sky.combine.concat import _concat_polarization_tables

    point = _wide_table_point()
    model = SimpleNamespace(point=point)

    table = _concat_polarization_tables([model, model], np.dtype(LD))

    assert table is not None
    assert table.stokes_v.dtype == LD
    assert np.array_equal(table.stokes_v, np.full((2, 2), _weights()[0], dtype=LD))


@pytest.mark.parametrize("rule", ["nearest", "loglog"])
def test_frequency_resampling_keeps_float128_samples(rule):
    w = _weights()[0]
    values = np.array([[w], [w]], dtype=LD)

    out = resample_frequency_planes(
        values, np.array([100e6, 200e6]), np.array([100e6, 200e6]), rule=rule
    )

    assert out.dtype == LD
    assert np.array_equal(out, values)


def test_cubic_frequency_resampling_is_float64():
    values = np.full((4, 1), _weights()[0], dtype=LD)
    source = np.array([100e6, 150e6, 200e6, 250e6])

    out = resample_frequency_planes(values, source, source, rule="cubic")

    assert out.dtype == np.float64


def test_polarization_regrid_works_at_float128():
    from radiosim.core.sky.combine.regrid import _regrid_linear_polarization

    npix = hp.nside2npix(2)
    q = np.full((1, npix), LD(5) + LD(2) ** -56, dtype=LD)
    u = np.full((1, npix), LD(1), dtype=LD)

    wide_q, wide_u = _regrid_linear_polarization(
        q, u, nside_in=2, nside_out=4, nest=False
    )
    narrow_q, narrow_u = _regrid_linear_polarization(
        q.astype(np.float64), u.astype(np.float64), nside_in=2, nside_out=4, nest=False
    )

    assert wide_q.dtype == wide_u.dtype == LD
    np.testing.assert_allclose(
        wide_q.astype(np.float64), narrow_q, rtol=4 * np.finfo(np.float64).eps
    )
    # The input's last bits reach the output only through float128 arithmetic.
    assert np.any(wide_q.astype(np.float64) != wide_q)


def test_float128_map_in_jy_per_sr_is_converted_at_its_width():
    from radiosim.core.sky.containers.constants import (
        rayleigh_jeans_kelvin_per_jansky,
    )

    npix = hp.nside2npix(1)
    value = _weights()[0]
    maps = np.full((1, npix), value, dtype=LD)

    data = HealpixData(maps=maps, nside=1, frequencies=FREQ, i_unit="Jy/sr")

    assert data.maps.dtype == LD
    # The factor is rounded once at float128 and the product once more: within
    # two 80-bit unit roundoffs of the exact law. Reading the map at float64
    # loses 0.4 ulp(1) of float64 (8.9e-17), and a float64 factor alone is up
    # to 2**-53 off.
    factor = _exact(rayleigh_jeans_kelvin_per_jansky(float(FREQ[0]), 1.0, dtype=LD))
    exact_factor = _exact_kelvin_per_jansky(FREQ[0])
    assert abs(factor - exact_factor) / exact_factor <= Fraction(1, 2**64)
    want = _exact(value) * factor
    assert _relative_error(data.maps[0, 0], want) <= Fraction(1, 2**64)
    exact_law = _exact(value) * exact_factor
    assert _relative_error(data.maps[0, 0], exact_law) <= 2 * Fraction(1, 2**64)
