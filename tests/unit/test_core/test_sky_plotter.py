"""Smoke tests for sky-model plotting helpers."""

import matplotlib

matplotlib.use("Agg")

import healpy as hp
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.figure import Figure

from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky import (
    HealpixData,
    create_test_sources,
)
from radiosim.core.sky.containers.model import SkyModel
from radiosim.visualization import (
    plot_flux_histogram,
    plot_healpix_map,
    plot_source_positions,
    plot_spectral_index,
)


@pytest.fixture
def precision():
    return PrecisionConfig.double()


@pytest.fixture
def test_sky(precision):
    return create_test_sources(
        num_sources=50,
        flux_range=(0.1, 10.0),
        dec_deg=-30.0,
        spectral_index=-0.7,
        reference_frequency=100e6,
        precision=precision,
    )


@pytest.fixture
def healpix_sky(precision):
    nside = 8
    npix = hp.nside2npix(nside)
    freqs = np.array([100e6, 101e6], dtype=np.float64)
    maps = np.random.default_rng(42).uniform(10, 1000, (2, npix)).astype(np.float32)
    return SkyModel(
        healpix=HealpixData(maps=maps, nside=nside, frequencies=freqs),
        reference_frequency=100e6,
        model_name="healpix_test",
        precision=precision,
    )


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


class TestPointPlots:
    def test_source_positions_returns_figure(self, test_sky):
        assert isinstance(plot_source_positions(test_sky), Figure)

    @pytest.mark.parametrize(
        "projection", ["mollweide", "aitoff", "hammer", "cartesian"]
    )
    def test_source_positions_projection_variants(self, test_sky, projection):
        assert isinstance(
            plot_source_positions(test_sky, projection=projection),
            Figure,
        )

    def test_flux_histogram_returns_figure(self, test_sky):
        assert isinstance(plot_flux_histogram(test_sky), Figure)

    def test_spectral_index_sky_map_returns_figure(self, test_sky):
        assert isinstance(
            plot_spectral_index(test_sky, plot_type="sky_map"),
            Figure,
        )


class TestHealpixPlots:
    def test_healpix_map_returns_figure(self, healpix_sky):
        assert isinstance(plot_healpix_map(healpix_sky), Figure)


class TestPlotterErrors:
    def test_invalid_color_by_raises(self, test_sky):
        with pytest.raises(ValueError, match="Unknown color_by"):
            plot_source_positions(test_sky, color_by="nonexistent")

    def test_invalid_projection_raises(self, test_sky):
        with pytest.raises(ValueError, match="Unknown projection"):
            plot_source_positions(test_sky, projection="lambert")

    def test_point_plot_on_healpix_raises(self, healpix_sky):
        with pytest.raises(ValueError, match="point-source data"):
            plot_source_positions(healpix_sky)

    def test_healpix_plot_on_point_model_raises(self, test_sky):
        with pytest.raises(ValueError, match="HEALPix maps"):
            plot_healpix_map(test_sky)


def _point_sky(flux, precision, spectral_index=None):
    from radiosim.core.sky import create_from_arrays

    flux = np.asarray(flux, dtype=np.float64)
    n = flux.size
    return create_from_arrays(
        ra_rad=np.linspace(0.1, 6.0, n),
        dec_rad=np.full(n, -0.5),
        flux=flux,
        spectral_index=(
            np.full(n, -0.7)
            if spectral_index is None
            else np.asarray(spectral_index, dtype=np.float64)
        ),
        reference_frequency=200e6,
        precision=precision,
    )


def _bar_total(fig, axis=0):
    return sum(patch.get_height() for patch in fig.axes[axis].patches)


def _label_count(fig):
    for text in fig.axes[0].texts:
        if text.get_text().startswith("N = "):
            return int(text.get_text().split()[2].replace(",", ""))
    raise AssertionError("no 'N = ' label on the flux histogram")


class TestHistogramCounts:
    """Every source the plot counts must land in a drawn bar."""

    # The faintest and brightest GLEAM fluxes (Jy) from the case that dropped
    # one source: 10**log10(195.73714) rounds one ulp below 195.73714.
    GLEAM_ENDS = (2.000178, 195.73714)

    def test_logspace_end_rounding_drops_max(self):
        lo, hi = self.GLEAM_ENDS
        edges = np.logspace(np.log10(lo), np.log10(hi), 51)
        assert edges[-1] < hi  # the rounding this fix guards against

    @pytest.mark.parametrize("n_bins", [1, 7, 50, 200])
    def test_flux_histogram_counts_every_source(self, precision, n_bins):
        lo, hi = self.GLEAM_ENDS
        rng = np.random.default_rng(1)
        flux = np.concatenate([[lo, hi], rng.uniform(lo, hi, 300)])
        fig = plot_flux_histogram(_point_sky(flux, precision), n_bins=n_bins)
        assert _bar_total(fig) == flux.size
        assert _label_count(fig) == flux.size

    def test_flux_histogram_counts_many_random_ends(self, precision):
        rng = np.random.default_rng(7)
        flux = 10 ** rng.uniform(-3, 3, 2000)
        fig = plot_flux_histogram(_point_sky(flux, precision))
        assert _bar_total(fig) == flux.size == _label_count(fig)

    @pytest.mark.parametrize("value", [3.0, 5.0, 0.3, 0.05, 195.73714])
    def test_flux_histogram_single_source(self, precision, value):
        fig = plot_flux_histogram(_point_sky([value], precision))
        assert _bar_total(fig) == 1 == _label_count(fig)

    @pytest.mark.parametrize("value", [3.0, 5.0, 0.3, 0.05])
    def test_flux_histogram_equal_fluxes(self, precision, value):
        # 5.0, 0.3 and 0.05 do not survive 10**log10(x) unchanged.
        fig = plot_flux_histogram(_point_sky([value] * 4, precision))
        assert _bar_total(fig) == 4 == _label_count(fig)

    def test_flux_histogram_equal_integer_fluxes(self, precision):
        for value in range(1, 101):
            fig = plot_flux_histogram(_point_sky([float(value)] * 2, precision))
            assert _bar_total(fig) == 2 == _label_count(fig), value
            plt.close(fig)

    def test_flux_histogram_fluxes_a_few_ulps_apart(self, precision):
        flux = [0.0020249863027349286, 0.0020249863027349303]
        fig = plot_flux_histogram(_point_sky(flux, precision))
        assert _bar_total(fig) == 2 == _label_count(fig)

    def test_flux_histogram_random_arrays(self, precision):
        rng = np.random.default_rng(2026)
        for trial in range(150):
            n = int(rng.integers(1, 40))
            kind = trial % 3
            if kind == 0:
                flux = 10 ** rng.uniform(-4, 4, n)
            elif kind == 1:
                flux = np.full(n, 10 ** rng.uniform(-4, 4))
            else:
                base = 10 ** rng.uniform(-4, 4)
                flux = base + base * 1e-15 * rng.integers(0, 4, n)
            n_bins = int(rng.integers(1, 80))
            fig = plot_flux_histogram(_point_sky(flux, precision), n_bins=n_bins)
            assert _bar_total(fig) == n == _label_count(fig), (trial, flux)
            plt.close(fig)

    def test_flux_histogram_median_uses_plotted_values(self, precision):
        flux = [-10.0, -9.0, 0.0, 2.0, 4.0, 8.0]
        fig = plot_flux_histogram(_point_sky(flux, precision))
        median_line = fig.axes[0].lines[0]
        assert median_line.get_xdata()[0] == pytest.approx(4.0)

    def test_flux_histogram_label_names_omitted_sources(self, precision):
        flux = [0.0, -1.5, 0.3, 2.0, 40.0]
        fig = plot_flux_histogram(_point_sky(flux, precision))
        assert _bar_total(fig) == 3 == _label_count(fig)
        label = next(t.get_text() for t in fig.axes[0].texts)
        assert "2 non-positive or non-finite omitted" in label

    def test_flux_histogram_linear_counts_every_source(self, precision):
        lo, hi = self.GLEAM_ENDS
        flux = np.concatenate([[lo, hi], np.linspace(lo, hi, 101)])
        fig = plot_flux_histogram(_point_sky(flux, precision), log_scale=False)
        assert _bar_total(fig) == flux.size == _label_count(fig)

    def test_spectral_index_histogram_counts_every_source(self, precision):
        rng = np.random.default_rng(3)
        alpha = np.concatenate([[-2.0000001, 1.3333333], rng.uniform(-2, 1.3, 500)])
        sky = _point_sky(np.ones(alpha.size), precision, spectral_index=alpha)
        fig = plot_spectral_index(sky, plot_type="histogram", n_bins=37)
        assert _bar_total(fig) == alpha.size

    def test_pixel_histogram_counts_every_pixel(self, healpix_sky):
        from radiosim.visualization import plot_pixel_histogram

        fig = plot_pixel_histogram(
            healpix_sky,
            frequency=100e6,
            bins=37,
            show_gaussian_fit=False,
            annotate_stats=False,
        )
        patches = fig.axes[0].patches
        widths = np.array([p.get_width() for p in patches])
        heights = np.array([p.get_height() for p in patches])
        # density=True: area times the pixel count gives the count per bar.
        npix = healpix_sky.healpix.nside**2 * 12
        assert np.isclose(np.sum(widths * heights) * npix, npix)
