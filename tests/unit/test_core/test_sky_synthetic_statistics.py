"""What the synthetic loaders draw: counts, fluxes, indices, streams, Stokes V.

The count and flux oracles are 30-digit mpmath integrals of the published
count formulas, transcribed here and not read from the package.
"""

from __future__ import annotations

from typing import Any

import mpmath as mp
import numpy as np
import pytest
from scipy import stats

from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky.loaders import load_extragalactic_point_sources
from radiosim.core.sky.loaders.synthetic import (
    load_poisson_confusion,
    load_test_sources,
)
from radiosim.core.sky.operations.factories import create_test_sources
from radiosim.core.sky.support.dnds import DNDS_MODELS
from radiosim.io.config import RadioSimConfig, TestSourcesConfig  # noqa: F401
from tests.fixtures.configs import valid_config_mapping
from tests.support.population_streams import population_stream

PRECISION = PrecisionConfig.double()
FRANZEN = "franzen2019_gleam_154mhz"

# ---------------------------------------------------------------------------
# dN/dS integrals and the flux law
# ---------------------------------------------------------------------------


def _log_polynomial(coefficients: str, unit: int):
    terms = [mp.mpf(c) for c in coefficients.split()]

    def law(s: Any) -> Any:
        x = mp.log10(unit * s)
        return mp.mpf(10) ** mp.polyval(terms[::-1], x) * s ** mp.mpf("-2.5")

    return law


def _gervasi(s: Any) -> Any:
    a1, b1 = mp.mpf("1.65e-4"), mp.mpf("1.14e-4")
    a2, b2 = a1 * mp.mpf("0.24"), b1 * mp.mpf("1.8e7")
    first = 1 / (a1 * s ** mp.mpf("-0.854") + b1 * s ** mp.mpf("0.37"))
    second = 1 / (a2 * s ** mp.mpf("-0.856") + b2 * s ** mp.mpf("1.47"))
    return (first + second) * s ** mp.mpf("-2.5")


LAWS = {
    # Franzen et al. 2019 Eq. 11; Intema et al. 2017 Table 6 (S in Jy);
    # Mandal et al. 2021 Table 4 (S in mJy).
    FRANZEN: _log_polynomial("3.52 0.307 -0.388 -0.0404 0.0351 0.00600", 1),
    "intema2017_tgss_150mhz": _log_polynomial(
        "3.5142 0.3738 -0.3138 -0.0717 0.0213 0.0097", 1
    ),
    "mandal2021_lotss_150mhz": _log_polynomial(
        "1.655 -0.1150 0.2272 0.51788 -0.449661 0.160265 -0.028541 0.002041", 1000
    ),
    "gervasi2008_150mhz": _gervasi,
}
BANDS = [
    (FRANZEN, "0.001", "75"),
    (FRANZEN, "0.5", "5"),
    ("gervasi2008_150mhz", "1e-6", "100"),
    ("gervasi2008_150mhz", "0.01", "0.1"),
    ("mandal2021_lotss_150mhz", "0.0002", "10"),
    ("intema2017_tgss_150mhz", "0.005", "100"),
]


def _moment(name: str, low: str, high: str, power: int = 0) -> Any:
    """``int S**power dN/dS dS`` to about 25 digits, in ``x = ln S``."""
    with mp.workdps(30):
        edges = mp.linspace(mp.log(mp.mpf(low)), mp.log(mp.mpf(high)), 25)
        return mp.quad(lambda x: LAWS[name](mp.exp(x)) * mp.exp((power + 1) * x), edges)


@pytest.mark.parametrize(("name", "low", "high"), BANDS)
def test_integrated_counts_are_exact_to_rounding(name, low, high):
    exact = float(_moment(name, low, high))
    got = DNDS_MODELS[name].integrated_counts(float(low), float(high))
    assert got == pytest.approx(exact, rel=3e-15, abs=0)


class _Uniforms:
    """A generator that hands out chosen uniforms."""

    def __init__(self, values: np.ndarray) -> None:
        self._values = values

    def uniform(self, low: float, high: float, size: int) -> np.ndarray:
        assert (low, high, size) == (0.0, 1.0, self._values.size)
        return self._values


@pytest.mark.parametrize(("name", "low", "high"), BANDS)
def test_the_flux_sampler_inverts_the_count_distribution(name, low, high):
    """The flux at quantile ``u`` has exactly ``u`` of the counts below it."""
    u = np.array([1e-6, 0.03, 0.31, 0.5, 0.77, 0.96, 1 - 1e-6])
    flux = DNDS_MODELS[name].sample_flux(u.size, _Uniforms(u), float(low), float(high))
    total = _moment(name, low, high)
    for quantile, s in zip(u, flux, strict=True):
        s_mp = mp.mpf(float(s))
        below = _moment(name, low, mp.nstr(s_mp, 25))
        # The quantile error as a relative flux error: d ln S = dN / (S dN/dS).
        density = s_mp * LAWS[name](s_mp)
        error = float((below - mp.mpf(float(quantile)) * total) / density)
        # The rest is the rounding of the running total (16384 terms), which the
        # rare bright end sees magnified by total / density.
        rounding = 64 * np.finfo(float).eps * float(total / density)
        assert abs(error) < 1e-12 + rounding
    ends = DNDS_MODELS[name].sample_flux(
        2, _Uniforms(np.array([0.0, np.nextafter(1.0, 0.0)])), float(low), float(high)
    )
    assert float(low) <= ends[0] <= ends[1] <= float(high)
    np.testing.assert_allclose(ends, [float(low), float(high)], rtol=1e-6)


# ---------------------------------------------------------------------------
# One independent stream per loader, count model and band
# ---------------------------------------------------------------------------


def _confusion(band: tuple[float, float], seed: int, **options: Any):
    return load_poisson_confusion(
        flux_range_jy=band,
        reference_frequency=154e6,
        seed=seed,
        precision=PRECISION,
        **options,
    )


def _isotropic(band: tuple[float, float], seed: int):
    return load_extragalactic_point_sources(
        flux_range_jy=band, seed=seed, clustering_amp=0.0, precision=PRECISION
    )


def test_each_loader_draws_from_its_documented_stream():
    band, area = (0.5, 2.0), 4.0 * np.pi
    mean = DNDS_MODELS[FRANZEN].integrated_counts(*band) * area
    expected = population_stream(7, "poisson_confusion", FRANZEN, band).poisson(mean)
    assert _confusion(band, 7).n_point_sources == expected
    model = "gervasi2008_150mhz"
    mean = DNDS_MODELS[model].integrated_counts(*band) * area
    stream = population_stream(7, "extragalactic_point_sources", model, band)
    assert _isotropic(band, 7).n_point_sources == stream.poisson(mean)


def _count_z(name: str, band: tuple[float, float], sky: Any) -> float:
    mean = DNDS_MODELS[name].integrated_counts(*band) * 4.0 * np.pi
    return (sky.n_point_sources - mean) / np.sqrt(mean)


def test_one_seed_gives_uncorrelated_counts_across_bands_and_loaders():
    """The count was the first draw of one shared stream, so two bands or two
    loaders under a seed had the same count deviation (correlation about 1).
    Over 60 seeds an independent pair stays within 0.45 (p = 3e-4)."""
    seeds = range(60)
    low, high = (0.5, 1.0), (1.0, 2.0)
    a = [_count_z(FRANZEN, low, _confusion(low, s)) for s in seeds]
    b = [_count_z(FRANZEN, high, _confusion(high, s)) for s in seeds]
    c = [_count_z("gervasi2008_150mhz", low, _isotropic(low, s)) for s in seeds]
    for x, y in ((a, b), (a, c), (b, c)):
        assert abs(np.corrcoef(x, y)[0, 1]) < 0.45
        # Each one is still a Poisson count: mean 0, variance 1.
        assert abs(np.mean(x)) < 4 / np.sqrt(60)
        assert 0.4 < np.var(x) < 2.0


def test_one_seed_gives_unrelated_positions_across_bands():
    a, b = _confusion((0.5, 1.0), 3).point, _confusion((1.0, 2.0), 3).point
    n = min(a.n_sources, b.n_sources)
    assert n > 1000
    assert not np.intersect1d(a.dec_rad, b.dec_rad).size
    assert abs(np.corrcoef(a.dec_rad[:n], b.dec_rad[:n])[0, 1]) < 5 / np.sqrt(n)
    again = _confusion((0.5, 1.0), 3).point
    np.testing.assert_array_equal(again.dec_rad, a.dec_rad)
    np.testing.assert_array_equal(again.flux, a.flux)


# ---------------------------------------------------------------------------
# poisson_confusion: indices outside [-2.5, 0.5]
# ---------------------------------------------------------------------------

WIDE = (-0.7, 1.0)


def test_indices_outside_the_bounds_need_a_stated_rule():
    with pytest.raises(ValueError, match="State spectral_index_bounds: 'clip'"):
        _confusion((0.5, 1.0), 1, spectral_index_dist=WIDE)
    with pytest.raises(ValueError, match="must be 'clip' or 'truncate'"):
        _confusion((0.5, 1.0), 1, spectral_index_bounds="reflect")
    # None falls outside at the default distribution: nothing is asked and the
    # rule changes nothing.
    plain = _confusion((0.5, 1.0), 1)
    for rule in ("clip", "truncate"):
        stated = _confusion((0.5, 1.0), 1, spectral_index_bounds=rule)
        np.testing.assert_array_equal(
            stated.point.spectral_index, plain.point.spectral_index
        )
        assert stated.provenance.notes == plain.provenance.notes


def test_clip_and_truncate_draw_the_two_laws():
    mean, sigma = WIDE
    a, b = (-2.5 - mean) / sigma, (0.5 - mean) / sigma
    clipped, truncated = (
        _confusion((0.1, 1.0), 5, spectral_index_dist=WIDE, spectral_index_bounds=rule)
        for rule in ("clip", "truncate")
    )
    alpha = np.asarray(clipped.point.spectral_index)
    n = alpha.size
    assert n > 100_000
    for bound, mass in ((-2.5, stats.norm.cdf(a)), (0.5, stats.norm.sf(b))):
        count = np.count_nonzero(alpha == bound)
        assert abs(count - n * mass) < 5 * np.sqrt(n * mass)
    alpha = np.asarray(truncated.point.spectral_index)
    assert np.unique(alpha).size == n
    assert -2.5 < alpha.min() and alpha.max() < 0.5
    law = stats.truncnorm(a, b, loc=mean, scale=sigma)
    assert stats.kstest(alpha, law.cdf).pvalue > 1e-3
    assert stats.kstest(np.asarray(clipped.point.spectral_index), law.cdf).pvalue < 1e-9
    for rule, sky in (("clip", clipped), ("truncate", truncated)):
        assert f"spectral_index_bounds={rule} decided " in sky.provenance.notes


def test_a_single_index_outside_the_bounds_cannot_be_truncated():
    options = {"spectral_index_dist": (1.0, 0.0)}
    clipped = _confusion((1.0, 2.0), 1, spectral_index_bounds="clip", **options)
    np.testing.assert_array_equal(np.unique(clipped.point.spectral_index), [0.5])
    with pytest.raises(ValueError, match="cannot truncate the single index"):
        _confusion((1.0, 2.0), 1, spectral_index_bounds="truncate", **options)


# ---------------------------------------------------------------------------
# test_sources: the polarized fraction
# ---------------------------------------------------------------------------


def test_negative_stokes_v_is_kept():
    sky = load_test_sources(
        num_sources=4,
        stokes_v_fraction=-0.25,
        polarization_fraction=0.5,
        polarization_angle_deg=30.0,
        precision=PRECISION,
    )
    flux = np.linspace(1.0, 10.0, 4)
    np.testing.assert_allclose(sky.point.stokes_v, -0.25 * flux, rtol=1e-15)
    np.testing.assert_allclose(sky.point.stokes_q, 0.25 * flux, rtol=1e-14)


@pytest.mark.parametrize(
    ("p", "v", "ok"),
    [
        (1.0, 0.0, True),
        (0.0, -1.0, True),
        (0.6, 0.8, True),
        (0.6, -0.8, True),
        (2**-0.5, 2**-0.5, True),
        (1.0, 1.0, False),
        (0.9, 0.9, False),
        (0.6, -0.81, False),
        (1.0, 1e-5, False),
        (1.0, -1e-7, False),
        (1.5, 0.0, False),
        (0.0, -1.1, False),
        (-0.1, 0.0, False),
        (float("nan"), 0.0, False),
        (0.0, float("nan"), False),
    ],
)
def test_the_total_polarized_fraction_is_at_most_one(p, v, ok):
    def build() -> None:
        create_test_sources(
            3, polarization_fraction=p, stokes_v_fraction=v, precision=PRECISION
        )

    def configure() -> None:
        TestSourcesConfig(polarization_fraction=p, stokes_v_fraction=v)

    for action in (build, configure):
        if ok:
            action()
        else:
            with pytest.raises(ValueError):
                action()


def test_a_configuration_names_the_impossible_fraction(tmp_path):
    source = {
        "kind": "test_sources",
        "num_sources": 1,
        "polarization_fraction": 0.9,
        "stokes_v_fraction": 0.9,
    }
    mapping = valid_config_mapping(tmp_path, sky_sources=[source])
    with pytest.raises(ValueError, match="total polarized fraction of 1.27279"):
        RadioSimConfig.model_validate(mapping)


def test_a_total_just_above_one_is_printed_in_full():
    """``.6g`` printed 1.000000000000005 as "1, above 1"."""
    with pytest.raises(ValueError, match=r"fraction of 1\.000000000000005, above 1"):
        create_test_sources(
            3, polarization_fraction=1.0, stokes_v_fraction=1e-7, precision=PRECISION
        )


def test_a_configuration_states_the_confusion_index_rule(tmp_path):
    def source(**options: Any) -> dict[str, Any]:
        return {
            "kind": "poisson_confusion",
            "options": {
                "flux_range_jy": [0.5, 1.0],
                "reference_frequency": 154e6,
                "seed": 1,
                **options,
            },
        }

    for rule in ("clip", "truncate"):
        mapping = valid_config_mapping(
            tmp_path, sky_sources=[source(spectral_index_bounds=rule)]
        )
        config = RadioSimConfig.model_validate(mapping)
        assert config.sky_model.sources[0].options["spectral_index_bounds"] == rule
    mapping = valid_config_mapping(
        tmp_path, sky_sources=[source(spectral_index_bounds="reflect")]
    )
    with pytest.raises(ValueError, match="spectral_index_bounds must be clip or"):
        RadioSimConfig.model_validate(mapping)
