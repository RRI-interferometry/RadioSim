"""Clustering power, memmap files, union deduplication, linear polarization.

Oracles: the power-law transform has a closed form in 1F2 hypergeometric
functions (40-digit arithmetic), the clipped Gaussian mean is the classical
truncated-normal one, and the Faraday and spectral laws are written out here.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import healpy as hp
import mpmath
import numpy as np
import pytest
from scipy.stats import norm

from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky import (
    HealpixData,
    SkyModel,
    create_from_arrays,
    materialize_healpix_model,
    prepare_sky_model,
)
from radiosim.core.sky.containers.point import PointSpectrum
from radiosim.core.sky.diagnostics import compute_linear_polarization
from radiosim.core.sky.operations.operations import with_memmap_backing
from radiosim.core.sky.support.allocation import allocate_cube, finalize_cube
from radiosim.core.sky.support.clustering import (
    clustered_pixel_rates,
    power_law_acf_to_cl,
)
from radiosim.core.sky.support.region_filter import deduplicate_union_point_sources

FREQUENCIES = np.array([150e6])


def _closed_form_cl(gamma: float, ell: int) -> Any:
    """``2 pi int_0^pi (chi/deg)^-gamma P_l(cos chi) sin chi d chi``, exactly.

    ``P_l(cos chi)`` is a finite cosine sum, so the integrand is a finite sum of
    ``chi^-gamma sin(q chi)``, and each term integrates to
    ``pi^(2-g) q / (2-g) 1F2(1 - g/2; 3/2, 2 - g/2; -(q pi / 2)^2)``.
    """
    with mpmath.workdps(40):
        g = mpmath.mpf(gamma)
        c = [mpmath.binomial(2 * j, j) / mpmath.mpf(4) ** j for j in range(ell + 1)]
        terms: dict[int, Any] = {}
        for k in range(ell + 1):
            m, a = ell - 2 * k, c[k] * c[ell - k] / 2
            for q, sign in ((m + 1, 1), (m - 1, -1)):
                if q:
                    sign = sign if q > 0 else -sign
                    terms[abs(q)] = terms.get(abs(q), mpmath.mpf(0)) + sign * a
        total = mpmath.mpf(0)
        for q, a in terms.items():
            total += (
                a
                * mpmath.pi ** (2 - g)
                * q
                / (2 - g)
                * mpmath.hyp1f2(1 - g / 2, 1.5, 2 - g / 2, -((q * mpmath.pi) ** 2) / 4)
            )
        return 2 * mpmath.pi * (180 / mpmath.pi) ** (-g) * total


class TestPowerLawTransform:
    @pytest.mark.parametrize("gamma", [0.05, 0.821, 1.5, 1.95])
    def test_against_the_closed_form(self, gamma: float) -> None:
        cl = power_law_acf_to_cl(1.0, gamma, 383, zero_monopole=False)
        for ell in (0, 1, 2, 50, 383):
            error = float(cl[ell] / _closed_form_cl(gamma, ell) - 1)
            # Parent at gamma = 0.821: -1 % at l = 100 and -5 % at 383. The
            # high multipoles are a small difference of large terms.
            assert abs(error) < 1e-10, (ell, error)

    def test_the_highest_multipole_of_an_nside_512_map(self) -> None:
        cl = power_law_acf_to_cl(1.0, 0.821, 1535)
        assert float(cl[1535] / _closed_form_cl(0.821, 1535) - 1) == pytest.approx(
            0.0, abs=1e-9
        )  # parent: -0.26

    @pytest.mark.parametrize("lmax", [1, 2, 5, 17])
    def test_small_band_limits(self, lmax: int) -> None:
        cl = power_law_acf_to_cl(1.0, 0.821, lmax)
        assert float(cl[lmax] / _closed_form_cl(0.821, lmax) - 1) == pytest.approx(
            0.0, abs=1e-12
        )


class TestClippedRates:
    @pytest.mark.parametrize("sigma", [0.3, 1.0, 1.4])
    def test_the_expected_count_is_kept(self, sigma: float) -> None:
        delta = np.random.default_rng(1).normal(0.0, sigma, 400_000)
        rates = clustered_pixel_rates(2.0, delta)
        expected = 2.0 * float(np.sum(1.0 + delta))
        assert float(rates.sum()) == pytest.approx(expected, rel=1e-13)
        assert np.all(rates >= 0.0)
        # What clipping alone adds, from the truncated normal.
        excess = sigma * norm.pdf(1 / sigma) + norm.cdf(1 / sigma) - 1.0
        scale = rates[delta > 0.0] / (2.0 * (1.0 + delta[delta > 0.0]))
        np.testing.assert_allclose(scale, scale[0], rtol=1e-14)
        assert float(scale[0]) == pytest.approx(1.0 / (1.0 + excess), rel=5e-3)

    def test_unclipped_rates_are_untouched(self) -> None:
        delta = np.array([-0.5, 0.25, 0.1])
        np.testing.assert_array_equal(
            clustered_pixel_rates(3.0, delta), 3.0 * (1.0 + delta)
        )


def _source(flux: float, **changes: Any) -> SkyModel:
    fields: dict[str, Any] = {
        "ra_rad": np.array([0.3]),
        "dec_rad": np.array([0.1]),
        "flux": np.array([flux]),
        "reference_frequency": 150e6,
        "precision": PrecisionConfig.double(),
    }
    fields.update(changes)
    return create_from_arrays(**fields)


class TestMemmapFiles:
    def _map(self, flux: float, directory: Path | None) -> SkyModel:
        return materialize_healpix_model(
            _source(flux),
            nside=8,
            frequencies=FREQUENCIES,
            memmap_path=None if directory is None else str(directory),
        )

    def test_a_later_model_does_not_change_an_earlier_one(self, tmp_path: Path) -> None:
        first = self._map(1.0, tmp_path)
        assert first.healpix is not None
        before = np.array(first.healpix.maps)
        second = self._map(50.0, tmp_path)
        assert second.healpix is not None
        np.testing.assert_array_equal(first.healpix.maps, before)
        np.testing.assert_allclose(second.healpix.maps, 50.0 * before, rtol=1e-14)

    def test_backing_a_model_again_in_its_own_directory(self, tmp_path: Path) -> None:
        sky = self._map(1.0, tmp_path)
        assert sky.healpix is not None
        before = np.array(sky.healpix.maps)
        again = with_memmap_backing(sky, str(tmp_path))
        assert again.healpix is not None
        # Parent: both all zero.
        np.testing.assert_array_equal(again.healpix.maps, before)
        np.testing.assert_array_equal(sky.healpix.maps, before)
        assert isinstance(again.healpix.maps, np.memmap)
        assert not again.healpix.maps.flags.writeable

    def test_combining_in_an_input_s_directory(self, tmp_path: Path) -> None:
        def combined(directory: Path | None) -> np.ndarray:
            sky = prepare_sky_model(
                [self._map(1.0, directory), _source(50.0)],
                representation="healpix_map",
                nside=8,
                frequencies=FREQUENCIES,
                memmap_path=None if directory is None else str(directory),
                mixed_model_policy="allow",
            )
            assert sky.healpix is not None
            return np.array(sky.healpix.maps)

        np.testing.assert_array_equal(combined(tmp_path), combined(None))

    def test_existing_files_are_never_opened(self, tmp_path: Path) -> None:
        (tmp_path / "i_maps.dat").write_bytes(b"not ours")
        cube = allocate_cube((1, 4), np.float64, str(tmp_path), "i_maps")
        cube[:] = 3.0
        cube = finalize_cube(cube)
        np.testing.assert_array_equal(cube, np.full((1, 4), 3.0))
        assert (tmp_path / "i_maps.dat").read_bytes() == b"not ours"
        assert sorted(os.listdir(tmp_path)) == ["i_maps-2.dat", "i_maps.dat"]


class TestUnionDeduplication:
    def test_components_sharing_a_name_are_kept(self) -> None:
        arrays: dict[str, np.ndarray | None] = {
            # A, a second component 26 arcsec away, A again from another answer.
            "ra_rad": np.array([0.1, 0.1001, 0.1]),
            "dec_rad": np.array([0.2, 0.2001, 0.2]),
            "flux": np.array([1.0, 2.0, 1.0]),
            "source_name": np.array(["J1", "J1", "J1"]),
            "source_id": np.array(["J1", "J1", "J1"]),
        }
        kept = deduplicate_union_point_sources(arrays)["flux"]
        assert kept is not None and kept.tolist() == [1.0, 2.0]

    def test_different_names_at_one_position_are_kept(self) -> None:
        arrays: dict[str, np.ndarray | None] = {
            "ra_rad": np.full(3, 0.1),
            "dec_rad": np.full(3, 0.2),
            "flux": np.array([1.0, 2.0, 1.0]),
            "source_name": np.array(["a", "", "a"]),
            "source_id": None,
        }
        kept = deduplicate_union_point_sources(arrays)["flux"]
        assert kept is not None and kept.tolist() == [1.0, 2.0]

    def test_position_alone_without_names(self) -> None:
        arrays: dict[str, np.ndarray | None] = {
            "ra_rad": np.array([0.3, 0.1, 0.3]),
            "dec_rad": np.array([0.2, 0.2, 0.2]),
            "flux": np.array([1.0, 2.0, 1.0]),
        }
        kept = deduplicate_union_point_sources(arrays)["flux"]
        assert kept is not None and kept.tolist() == [1.0, 2.0]


class TestLinearPolarization:
    INDEX, MEASURE, TARGET = -0.7, 0.5, 200e6

    def _polarized(self) -> SkyModel:
        return _source(
            2.0,
            stokes_q=np.array([0.2]),
            spectral_index=np.array([self.INDEX]),
            rotation_measure=np.array([self.MEASURE]),
        )

    def test_point_values_are_evaluated_at_the_frequency(self) -> None:
        out = compute_linear_polarization(self._polarized(), frequency=self.TARGET)
        wavelengths = 299_792_458.0 / np.array([150e6, self.TARGET])
        angle = np.degrees(self.MEASURE * (wavelengths[1] ** 2 - wavelengths[0] ** 2))
        angle = (angle + 90.0) % 180.0 - 90.0
        # Parent: P = 0.2 Jy and 0 degrees at every frequency.
        np.testing.assert_allclose(
            out["P"], 0.2 * (self.TARGET / 150e6) ** self.INDEX, rtol=1e-14
        )
        np.testing.assert_allclose(out["chi_deg"], angle, rtol=1e-12)
        np.testing.assert_allclose(out["frac_pol"], 0.1, rtol=1e-14)

    def test_reference_values_without_a_frequency(self) -> None:
        out = compute_linear_polarization(self._polarized())
        np.testing.assert_allclose(out["P"], [0.2], rtol=1e-15)
        np.testing.assert_array_equal(out["chi_deg"], [0.0])

    def test_sampled_spectrum(self) -> None:
        sky = _source(1.0)
        assert sky.point is not None
        table = PointSpectrum(
            flux=np.array([[1.0], [4.0]]),
            frequencies=np.array([150e6, 200e6]),
            stokes_q=np.array([[0.0], [0.6]]),
            stokes_u=np.array([[0.0], [0.8]]),
        )
        sky = sky.replace(point=sky.point._rebuilt(spectrum=table))
        out = compute_linear_polarization(sky, frequency=200e6)
        np.testing.assert_allclose(out["P"], [1.0], rtol=1e-15)
        np.testing.assert_allclose(out["frac_pol"], [0.25], rtol=1e-15)

    def test_a_hybrid_needs_its_payload_named(self) -> None:
        n_pix = hp.nside2npix(1)
        sky = self._polarized()
        sky = sky.replace(
            healpix=HealpixData(
                maps=np.full((1, n_pix), 2.0),
                nside=1,
                frequencies=FREQUENCIES,
                q_maps=np.zeros((1, n_pix)),
                u_maps=np.ones((1, n_pix)),
            )
        )
        with pytest.raises(ValueError, match="payload='healpix' or payload='point'"):
            compute_linear_polarization(sky, frequency=150e6)
        point = compute_linear_polarization(sky, frequency=150e6, payload="point")
        healpix = compute_linear_polarization(sky, frequency=150e6, payload="healpix")
        np.testing.assert_allclose(point["P"], [0.2], rtol=1e-15)
        np.testing.assert_array_equal(healpix["chi_deg"], np.full(n_pix, 45.0))

    def test_a_payload_the_model_lacks_is_refused(self) -> None:
        with pytest.raises(ValueError, match="no healpix payload"):
            compute_linear_polarization(self._polarized(), payload="healpix")
