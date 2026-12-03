"""Gating tests for the Franzen et al. 2019 154 MHz source-count preset.

The published fit is

    log10(S^2.5 dN/dS) = 3.52 + 0.307 x - 0.388 x^2 - 0.0404 x^3
                         + 0.0351 x^4 + 0.00600 x^5,    x = log10(S / Jy),

valid for 1 mJy-75 Jy. The negative quadratic term is what makes the
Euclidean-normalized counts peak at a few Jy; a positive one turns the curve
into a U with a minimum near 0.4 Jy and inflates the faint counts by orders of
magnitude. A check at S = 1 Jy alone (x = 0) only sees ``a0`` and cannot tell
the two apart, so every test here evaluates away from 1 Jy.

Oracles are independent of ``radiosim.core.sky.support.dnds``: the published
coefficients are typed literally below, integrals of that transcription use
``scipy.integrate.quad``, and the cross-model checks compare against other
surveys' fits (Intema et al. 2017 TGSS ADR1; Gervasi et al. 2008).
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import quad

from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky import SkyRegion
from radiosim.core.sky.loaders.synthetic import load_poisson_confusion
from radiosim.core.sky.support.dnds import DNDS_MODELS

# Franzen et al. 2019, PASA 36, e004: 154 MHz fit, transcribed independently of
# the implementation under test (lowest order first).
PUBLISHED_FRANZEN2019_COEFFICIENTS = (3.52, 0.307, -0.388, -0.0404, 0.0351, 0.00600)
VALIDITY_RANGE_JY = (1e-3, 75.0)

# Spectral index used to carry the 150 MHz presets to 154 MHz: the mean of the
# confusion loader's documented spectral-index draw, and the typical value of
# low-frequency extragalactic sources (GLEAM, Hurley-Walker et al. 2017,
# Sect. 5.2: median alpha of -0.78 to -0.83). The shift it introduces is ~2 %.
SPECTRAL_INDEX = -0.8
FREQ_150_TO_154_FLUX_SCALE = (150.0 / 154.0) ** SPECTRAL_INDEX


def published_euclidean_counts(flux_jy: np.ndarray | float) -> np.ndarray:
    """``S^2.5 dN/dS`` in Jy^1.5 sr^-1 from the literal published polynomial."""
    log_s = np.log10(np.asarray(flux_jy, dtype=np.float64))
    exponent = sum(
        coefficient * log_s**power
        for power, coefficient in enumerate(PUBLISHED_FRANZEN2019_COEFFICIENTS)
    )
    return np.power(10.0, exponent)


def published_dn_ds(flux_jy: float) -> float:
    return float(published_euclidean_counts(flux_jy)) / flux_jy**2.5


def published_integrated_counts_per_sr(s_min: float, s_max: float) -> float:
    """``∫ dN/dS dS`` of the transcription, by adaptive quadrature in ln S."""
    value, _ = quad(
        lambda ln_s: published_dn_ds(np.exp(ln_s)) * np.exp(ln_s),
        np.log(s_min),
        np.log(s_max),
        epsabs=0.0,
        epsrel=1e-10,
        limit=200,
    )
    return float(value)


@pytest.fixture
def franzen():
    return DNDS_MODELS["franzen2019_gleam_154mhz"]


class TestFranzen2019PublishedPolynomial:
    @pytest.mark.parametrize("flux_jy", [0.005, 0.03, 0.1, 0.43, 1.0, 2.5, 10.0, 50.0])
    def test_dn_ds_matches_independent_transcription(self, franzen, flux_jy):
        expected = published_euclidean_counts(flux_jy) / flux_jy**2.5
        actual = franzen.dn_ds(np.asarray([flux_jy], dtype=np.float64))[0]
        assert actual == pytest.approx(expected, rel=1e-12)

    def test_published_metadata(self, franzen):
        assert franzen.reference_frequency_hz == pytest.approx(154e6)
        assert franzen.flux_valid_range_jy == VALIDITY_RANGE_JY


class TestFranzen2019EuclideanShape:
    def test_single_interior_maximum_between_1_and_5_jy(self, franzen):
        grid = np.logspace(
            np.log10(VALIDITY_RANGE_JY[0]), np.log10(VALIDITY_RANGE_JY[1]), 4001
        )
        euclid = franzen.dn_ds(grid) * grid**2.5
        peak = int(np.argmax(euclid))

        assert 0 < peak < grid.size - 1
        assert 1.0 < grid[peak] < 5.0
        slope = np.diff(np.log10(euclid))
        assert np.all(slope[:peak] > 0.0), "counts must rise up to the peak"
        assert np.all(slope[peak:] < 0.0), "counts must fall beyond the peak"

    def test_faint_and_bright_ends_lie_well_below_the_peak(self, franzen):
        def euclid(flux_jy: float) -> float:
            return float(franzen.dn_ds(np.asarray([flux_jy]))[0]) * flux_jy**2.5

        peak = max(euclid(s) for s in np.logspace(0.0, np.log10(5.0), 201))
        # A U-shaped curve puts 1 mJy above 1e8; the published fit is ~38.
        assert euclid(VALIDITY_RANGE_JY[0]) < 0.05 * peak
        assert euclid(0.01) < 0.1 * peak
        assert euclid(VALIDITY_RANGE_JY[1]) < 0.5 * peak


class TestFranzen2019CrossModelConsistency:
    @pytest.mark.parametrize(
        "band_jy", [(0.05, 0.1), (0.1, 1.0), (1.0, 10.0), (0.05, 10.0)]
    )
    @pytest.mark.parametrize(
        "other_preset", ["intema2017_tgss_150mhz", "gervasi2008_150mhz"]
    )
    def test_integrated_counts_agree_with_150mhz_presets(
        self, franzen, band_jy, other_preset
    ):
        # A source of flux S at 154 MHz has S * (150/154)^alpha at 150 MHz,
        # so N_154(S1, S2) = N_150(k S1, k S2).
        other = DNDS_MODELS[other_preset]
        s_min, s_max = band_jy
        n_franzen = franzen.integrated_counts(s_min, s_max)
        n_other = other.integrated_counts(
            s_min * FREQ_150_TO_154_FLUX_SCALE, s_max * FREQ_150_TO_154_FLUX_SCALE
        )
        assert 1.0 / 1.5 < n_franzen / n_other < 1.5

    def test_full_sky_count_above_30_jy_is_of_order_tens(self, franzen):
        n_full_sky = 4.0 * np.pi * franzen.integrated_counts(30.0, 75.0)
        oracle = 4.0 * np.pi * published_integrated_counts_per_sr(30.0, 75.0)
        assert n_full_sky == pytest.approx(oracle, rel=1e-3)
        assert 20.0 < n_full_sky < 150.0

    def test_integrated_counts_match_quadrature_of_transcription(self, franzen):
        for band in [(1e-3, 0.01), (0.01, 0.1), (0.1, 1.0), (1.0, 75.0)]:
            assert franzen.integrated_counts(*band) == pytest.approx(
                published_integrated_counts_per_sr(*band), rel=1e-3
            )


class TestFranzen2019PoissonRealization:
    def test_realized_count_matches_analytic_expectation(self):
        precision = PrecisionConfig.standard()
        radius_deg = 20.0
        region = SkyRegion.sky_circle(ra_deg=30.0, dec_deg=-30.0, radius_deg=radius_deg)
        area_sr = 2.0 * np.pi * (1.0 - np.cos(np.deg2rad(radius_deg)))
        band = (0.1, 1.0)
        split_jy = 0.3
        expected = published_integrated_counts_per_sr(*band) * area_sr
        bright_fraction = published_integrated_counts_per_sr(
            split_jy, band[1]
        ) / published_integrated_counts_per_sr(*band)

        sky = load_poisson_confusion(
            flux_range_jy=band,
            reference_frequency=154e6,
            region=region,
            seed=20190154,
            precision=precision,
        )

        realized = sky.n_point_sources
        # expected ~ 1.0e4 sources, so 5 sigma is ~5 per cent; the U-shaped
        # curve gives ~2.8x as many.
        assert abs(realized - expected) < 5.0 * np.sqrt(expected)

        flux = np.asarray(sky.point.flux, dtype=np.float64)
        assert np.all((flux >= band[0]) & (flux <= band[1]))
        n_bright = int(np.count_nonzero(flux > split_jy))
        binomial_sigma = np.sqrt(realized * bright_fraction * (1.0 - bright_fraction))
        assert abs(n_bright - realized * bright_fraction) < 5.0 * binomial_sigma
