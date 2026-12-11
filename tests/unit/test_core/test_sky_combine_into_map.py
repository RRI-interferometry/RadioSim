"""Combining into a HEALPix map and regridding it (queue row 48).

* (a) a hybrid input's point payload is binned into the combined map;
* (b) two ABSOLUTE_WITH_CMB inputs are refused;
* (c) a regrid drops the index array sized for the old nside;
* (d) Q/U are regridded as a spin-2 field;
* (e) declared monopoles are merged in intensity.
"""

from __future__ import annotations

import healpy as hp
import numpy as np
import pytest

from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky import HealpixData, SkyModel
from radiosim.core.sky.combine.regrid import regrid_healpix_model


@pytest.fixture
def precision() -> PrecisionConfig:
    return PrecisionConfig.double()


def _nest_block_mean(values_nest: np.ndarray, factor: int) -> np.ndarray:
    """Mean of each parent's children: NEST children of p are p*f .. p*f+f-1."""
    return values_nest.reshape(-1, factor).mean(axis=1)


class TestRegridDropsStaleIndices:
    """(c) cmp-code-12: identity ``hpx_inds`` sized for the old nside."""

    @pytest.mark.parametrize("ordering", ["nest", "ring"])
    @pytest.mark.parametrize("target_nside", [4, 16])
    def test_identity_indices_regrid(self, precision, ordering, target_nside):
        nside = 8
        npix = hp.nside2npix(nside)
        rng = np.random.default_rng(3)
        values = rng.normal(size=(2, npix))
        model = SkyModel(
            healpix=HealpixData(
                maps=values,
                nside=nside,
                frequencies=np.array([150e6, 151e6]),
                coordinate_frame="icrs",
                ordering=ordering,
                hpx_inds=np.arange(npix),
            ),
            model_name="identity",
            precision=precision,
        )

        result = regrid_healpix_model(model, nside=target_nside)

        healpix = result.healpix
        assert healpix is not None
        assert healpix.nside == target_nside
        assert healpix.ordering == ordering
        assert healpix.hpx_inds is None
        assert not healpix.is_sparse
        np.testing.assert_array_equal(
            healpix.pixel_indices, np.arange(hp.nside2npix(target_nside))
        )
        dense = healpix.to_dense()
        np.testing.assert_array_equal(dense.maps, healpix.maps)
        assert dense.nside == target_nside and dense.ordering == ordering

        # Independent oracle: NEST child blocks, mapped through healpy's
        # index conversion for RING.
        for row_in, row_out in zip(values, healpix.maps, strict=True):
            if ordering == "ring":
                nest_in = row_in[hp.nest2ring(nside, np.arange(npix))]
            else:
                nest_in = row_in
            if target_nside < nside:
                factor = (nside // target_nside) ** 2
                expected_nest = _nest_block_mean(nest_in, factor)
            else:
                factor = (target_nside // nside) ** 2
                expected_nest = np.repeat(nest_in, factor)
            npix_out = hp.nside2npix(target_nside)
            if ordering == "ring":
                expected = expected_nest[
                    hp.ring2nest(target_nside, np.arange(npix_out))
                ]
            else:
                expected = expected_nest
            np.testing.assert_allclose(row_out, expected, rtol=0, atol=1e-14)


# Exact SI values (2019 redefinition): independent of RadioSim's constants.
_K_B = 1.380649e-23
_C = 299792458.0


def _jy_per_kelvin(freq_hz: float, nside: int) -> float:
    omega = 4.0 * np.pi / hp.nside2npix(nside)
    return 2.0 * _K_B * freq_hz**2 * omega / _C**2 * 1e26


def _full_sky_provenance():
    from radiosim.core.sky import (
        MonopoleConvention,
        SkyCoverage,
        SkyProvenance,
        SourceSubtractionStatus,
    )

    return SkyProvenance(
        angular_resolution_rad=(0.01, float(np.pi)),
        sky_coverage=SkyCoverage.FULL_SKY,
        coverage_fraction=1.0,
        monopole_convention=MonopoleConvention.ABSOLUTE_NO_CMB,
        source_subtraction=SourceSubtractionStatus.ALL,
    )


def _uniform_map(value_k, *, nside, freqs, precision, name, provenance=None):
    npix = hp.nside2npix(nside)
    return SkyModel(
        healpix=HealpixData(
            maps=np.full((len(freqs), npix), value_k, dtype=np.float64),
            nside=nside,
            frequencies=freqs,
            coordinate_frame="icrs",
        ),
        model_name=name,
        provenance=_full_sky_provenance() if provenance is None else provenance,
        precision=precision,
    )


class TestHybridPointsEnterTheMap:
    """(a) medium 25: a hybrid input's point flux reached the map as 0 Jy."""

    def test_flux_density_is_conserved_per_frequency(self, precision):
        from radiosim.core.sky import create_from_arrays, prepare_sky_model

        nside = 8
        freqs = np.array([100e6, 150e6, 230e6])
        ref = 150e6
        # Source 0 (theta = pi/2, phi = 0) lies on the edge between pixels
        # 336 and 400 at nside 8; the others are generic, two in one pixel.
        ra = np.array([0.0, 1.0, 1.0 + 1e-4, 4.2])
        dec = np.array([0.0, 0.3, 0.3, -1.1])
        flux = np.array([100.0, 7.0, 3.0, 40.0])
        alpha = np.array([-0.7, 0.0, -2.1, 0.5])
        q = np.array([10.0, -1.0, 0.5, 4.0])
        u = np.array([-5.0, 2.0, 0.0, -3.0])
        v = np.array([1.0, 0.0, -0.25, 2.0])
        points = create_from_arrays(
            ra_rad=ra,
            dec_rad=dec,
            flux=flux,
            spectral_index=alpha,
            stokes_q=q,
            stokes_u=u,
            stokes_v=v,
            reference_frequency=ref,
            precision=precision,
        )
        hybrid = _uniform_map(
            2.0, nside=nside, freqs=freqs, precision=precision, name="hybrid"
        ).replace(point=points.point)
        other = _uniform_map(
            1.0, nside=nside, freqs=freqs, precision=precision, name="other"
        )

        with pytest.warns(UserWarning, match="assume_disjoint"):
            combined = prepare_sky_model(
                [hybrid, other],
                representation="healpix_map",
                precision=precision,
                assume_disjoint=True,
            )

        healpix = combined.healpix
        assert healpix is not None and combined.point is None
        assert healpix.q_maps is not None
        npix = hp.nside2npix(nside)
        for k, freq in enumerate(freqs):
            scale = (freq / ref) ** alpha
            to_jy = _jy_per_kelvin(freq, nside)
            map_jy = 3.0 * npix * to_jy
            total_i = float(np.sum(healpix.maps[k])) * to_jy
            np.testing.assert_allclose(
                total_i, map_jy + np.sum(flux * scale), rtol=1e-12
            )
            for stokes_map, column in (
                (healpix.q_maps, q),
                (healpix.u_maps, u),
                (healpix.v_maps, v),
            ):
                total = float(np.sum(stokes_map[k])) * to_jy
                np.testing.assert_allclose(
                    total, np.sum(column * scale), rtol=1e-12, atol=1e-12
                )
        # Every source lands in the pixel healpy assigns to its direction.
        ipix = hp.ang2pix(nside, np.pi / 2 - dec, ra)
        excess_jy = (healpix.maps[1] - 3.0) * _jy_per_kelvin(freqs[1], nside)
        expected = np.bincount(ipix, weights=flux, minlength=npix)
        np.testing.assert_allclose(excess_jy, expected, rtol=1e-12, atol=1e-10)


class TestTwoCmbInputsRefused:
    """(b) cmp-code-11: 3 K + 4 K absolute-with-CMB maps combined to 7 K."""

    def _with_cmb(self, value_k, name, precision):
        from radiosim.core.sky import MonopoleConvention

        provenance = _full_sky_provenance().replace(
            monopole_convention=MonopoleConvention.ABSOLUTE_WITH_CMB,
            monopole_k=value_k,
        )
        return _uniform_map(
            value_k,
            nside=4,
            freqs=np.array([150e6]),
            precision=precision,
            name=name,
            provenance=provenance,
        )

    @pytest.mark.parametrize("policy", ["error", "warn", "allow"])
    @pytest.mark.parametrize("assume_disjoint", [False, True])
    def test_refused_under_every_policy(self, precision, policy, assume_disjoint):
        from radiosim.core.sky.combine.engine import _combine_models

        a = self._with_cmb(3.0, "a", precision)
        b = self._with_cmb(4.0, "b", precision)
        with pytest.raises(ValueError, match="count the CMB once per model"):
            _combine_models(
                [a, b],
                representation="healpix_map",
                precision=precision,
                mixed_model_policy=policy,
                assume_disjoint=assume_disjoint,
            )

    def test_refused_through_prepare_sky_model(self, precision):
        from radiosim.core.sky import prepare_sky_model

        a = self._with_cmb(3.0, "a", precision)
        b = self._with_cmb(4.0, "b", precision)
        with pytest.raises(ValueError, match="include_cmb=False"):
            prepare_sky_model([a, b], representation="healpix_map", precision=precision)

    def test_one_cmb_input_still_combines(self, precision):
        from radiosim.core.sky.combine.engine import _combine_models

        a = self._with_cmb(3.0, "a", precision)
        b = _uniform_map(
            4.0, nside=4, freqs=np.array([150e6]), precision=precision, name="b"
        )
        combined = _combine_models(
            [a, b], representation="healpix_map", precision=precision
        )
        assert combined.healpix is not None
        np.testing.assert_array_equal(combined.healpix.maps, 7.0)


_H = 6.62607015e-34


def _planck_intensity(t_k: float, freq_hz: float) -> float:
    """Specific intensity (Jy/sr) of a blackbody at ``t_k``."""
    x = _H * freq_hz / (_K_B * t_k)
    return 2.0 * _H * freq_hz**3 / _C**2 / np.expm1(x) * 1e26


def _planck_temperature(intensity_jy_sr: float, freq_hz: float) -> float:
    return (_H * freq_hz / _K_B) / np.log1p(
        2.0 * _H * freq_hz**3 / (_C**2 * intensity_jy_sr * 1e-26)
    )


def _rj_intensity(t_k: float, freq_hz: float) -> float:
    return 2.0 * _K_B * freq_hz**2 * t_k / _C**2 * 1e26


class TestMonopoleMergedInIntensity:
    """(e) T4:sky-combine-region-F12: Planck monopoles were summed in kelvin."""

    def _declared(self, value_k, label, freq_hz, name, precision):
        model = _uniform_map(
            value_k,
            nside=4,
            freqs=np.array([freq_hz]),
            precision=precision,
            name=name,
        )
        healpix = model.healpix.replace(i_brightness_conversion=label)
        return model.replace(
            healpix=healpix,
            brightness_conversion=label,
            provenance=model.provenance.replace(monopole_k=value_k),
        )

    @pytest.mark.parametrize("freq_hz", [10e6, 150e6, 1e9, 30e9])
    def test_planck_inputs_into_planck(self, precision, freq_hz):
        from radiosim.core.sky.combine.engine import _combine_models

        a = self._declared(0.05, "planck", freq_hz, "a", precision)
        b = self._declared(0.03, "planck", freq_hz, "b", precision)
        combined = _combine_models(
            [a, b],
            representation="healpix_map",
            brightness_conversion="planck",
            precision=precision,
        )
        expected = _planck_temperature(
            _planck_intensity(0.05, freq_hz) + _planck_intensity(0.03, freq_hz),
            freq_hz,
        )
        merged = combined.provenance.monopole_k
        assert merged == pytest.approx(expected, rel=1e-12)
        # The uniform maps make the declared merge the map's own mean.
        assert merged == pytest.approx(
            float(np.mean(combined.healpix.maps[0])), rel=1e-12
        )
        # The kelvin sum the merge used to report is off by far more.
        assert abs(0.08 - expected) > 1e-4

    @pytest.mark.parametrize("target", ["planck", "rayleigh-jeans"])
    @pytest.mark.filterwarnings("ignore:assume_disjoint")
    def test_mixed_labels_merge_into_either_target(self, precision, target):
        from radiosim.core.sky.combine.engine import _combine_models

        freq_hz = 150e6
        from radiosim.core.sky import create_from_arrays

        a = self._declared(0.05, "planck", freq_hz, "a", precision)
        b = self._declared(0.03, "rayleigh-jeans", freq_hz, "b", precision)
        # A catalogue declaring a zero monopole makes the output hybrid, where
        # no measured mean stands in: the declared merge is all there is.
        points = create_from_arrays(
            ra_rad=np.array([0.1]),
            dec_rad=np.array([-0.2]),
            flux=np.array([1.0]),
            reference_frequency=freq_hz,
            brightness_conversion=target,
            precision=precision,
            provenance=_full_sky_provenance().replace(monopole_k=0.0),
        )
        combined = _combine_models(
            [a, b, points],
            brightness_conversion=target,
            precision=precision,
            assume_disjoint=True,
        )
        assert combined.point is not None and combined.healpix is not None
        intensity = _planck_intensity(0.05, freq_hz) + _rj_intensity(0.03, freq_hz)
        if target == "planck":
            expected = _planck_temperature(intensity, freq_hz)
        else:
            expected = intensity * _C**2 / (2.0 * _K_B * freq_hz**2) * 1e-26
        merged = combined.provenance.monopole_k
        assert merged == pytest.approx(expected, rel=1e-12)
        assert merged == pytest.approx(
            float(np.mean(combined.healpix.maps[0])), rel=1e-12
        )

    def test_rayleigh_jeans_inputs_sum_kelvins(self, precision):
        from radiosim.core.sky.combine.engine import _combine_models

        a = self._declared(0.1, "rayleigh-jeans", 150e6, "a", precision)
        b = self._declared(0.2, "rayleigh-jeans", 150e6, "b", precision)
        combined = _combine_models(
            [a, b], representation="healpix_map", precision=precision
        )
        assert combined.provenance.monopole_k == 0.1 + 0.2
