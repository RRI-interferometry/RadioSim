"""The values each renderer hands to its glyphs, against independent oracles.

The result renderers are checked against Stokes I summed in the test from
``result.visibilities`` by correlation label; the observability renderer
against the plan arrays it draws and matplotlib's own colormap; the sky
plotters against healpy called directly on an explicitly RING-ordered map.
"""

from __future__ import annotations

from pathlib import Path

import healpy as hp
import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from bokeh.models import (  # noqa: E402
    ColorBar,
    GlyphRenderer,
    Image,
    ImageRGBA,
    Line,
)

from radiosim.api import Simulator  # noqa: E402
from radiosim.core.precision import PrecisionConfig  # noqa: E402
from radiosim.core.result import SimulationResult  # noqa: E402
from radiosim.core.sky import HealpixData  # noqa: E402
from radiosim.core.sky.containers.model import SkyModel  # noqa: E402
from tests.fixtures.configs import valid_config_mapping  # noqa: E402


@pytest.fixture(scope="module")
def uniform_result(tmp_path_factory) -> SimulationResult:
    tmp_path = tmp_path_factory.mktemp("renderer_values")
    mapping = valid_config_mapping(
        tmp_path,
        obs_time={
            "start_time": "2025-01-01T00:00:00",
            "duration_seconds": 4.0,
            "time_step_seconds": 1.0,
            "exposure_rule": "full_cadence",
        },
        frequency={
            "mode": "explicit",
            "channel_frequencies_hz": [100e6, 101e6, 102e6],
            "channel_widths_hz": [1e6, 1e6, 1e6],
        },
        sky_model={"sources": [{"kind": "test_sources", "num_sources": 3, "seed": 9}]},
        baseline_selection={"correlations": "cross"},
    )
    return Simulator.from_mapping(mapping, base_dir=tmp_path).run(progress=False)


def _stokes_i(result: SimulationResult) -> np.ndarray:
    labels = list(result.correlations)
    assert labels[0] == "XX" and "YY" in labels
    return (
        result.visibilities[..., labels.index("XX")]
        + result.visibilities[..., labels.index("YY")]
    )


def _glyph_data(document, glyph_type) -> list[dict]:
    return [
        dict(model.data_source.data)
        for model in document.select({"type": GlyphRenderer})
        if isinstance(model.glyph, glyph_type)
    ]


class TestResultRendererValues:
    def test_visibility_lines_carry_stokes_i_modulus_and_phase(self, uniform_result):
        from radiosim.visualization.bokeh_plots import plot_visibility

        document = plot_visibility(uniform_result, visibility_phase_unit="degrees")
        stokes = _stokes_i(uniform_result)
        mjd = (
            uniform_result.time_grid.utc_jd1 - 2_400_000.5
        ) + uniform_result.time_grid.utc_jd2
        lines = _glyph_data(document, Line)

        def drawn(values: np.ndarray) -> int:
            return sum(
                1
                for data in lines
                if len(data["y"]) == len(values)
                and np.allclose(data["y"], values, rtol=1e-12, atol=0)
                and np.allclose(data["x"], mjd, rtol=0, atol=1e-9)
            )

        # Each baseline's channel-0 modulus and phase appear on its own panel
        # and on the combined one.
        for index in range(stokes.shape[1]):
            assert drawn(np.abs(stokes[:, index, 0])) == 2
            assert drawn(np.degrees(np.angle(stokes[:, index, 0]))) == 2
        labels = {
            str(axis.axis_label)
            for figure in document.children
            for axis in (*figure.yaxis, *figure.xaxis)
        }
        assert "Modulus of Visibility (Stokes I = XX + YY)" in labels
        assert "Phase of Visibility (degrees)" in labels
        assert "Time (MJD, UTC)" in labels

    def test_heatmap_image_is_the_stokes_i_cube_on_cell_edges(self, uniform_result):
        from radiosim.visualization.bokeh_plots import plot_heatmaps

        document = plot_heatmaps(uniform_result)
        stokes = _stokes_i(uniform_result)
        times = uniform_result.time_grid.to_mjd()
        frequencies = uniform_result.frequencies_hz
        images = _glyph_data(document, Image)
        assert len(images) == 2 * stokes.shape[1]
        for index in range(stokes.shape[1]):
            expected = np.abs(stokes[:, index, :]).T
            matches = [
                data
                for data in images
                if np.allclose(data["image"][0], expected, rtol=1e-12, atol=0)
            ]
            assert len(matches) == 1
            modulus = matches[0]
            # Four 1 s samples and three touching 1 MHz channels: the image
            # spans half a cell beyond the first and last centres.
            assert modulus["x"][0] == pytest.approx(times[0] - 0.5 / 86400.0, abs=1e-11)
            # Float MJD near 60676 resolves about 1e-11 day.
            assert modulus["dw"][0] == pytest.approx(4.0 / 86400.0, abs=1e-10)
            assert modulus["y"][0] == pytest.approx(frequencies[0] - 0.5e6)
            assert modulus["dh"][0] == pytest.approx(3.0e6)
        bars = list(document.select({"type": ColorBar}))
        for index in range(stokes.shape[1]):
            values = np.abs(stokes[:, index, :])
            assert any(
                bar.color_mapper.low == pytest.approx(values.min())
                and bar.color_mapper.high == pytest.approx(values.max())
                and "Stokes I = XX + YY" in str(bar.title)
                for bar in bars
            )

    def test_modulus_vs_frequency_is_drawn_at_the_peak_sample(self, uniform_result):
        from radiosim.visualization.bokeh_plots import plot_modulus_vs_frequency

        document = plot_modulus_vs_frequency(uniform_result)
        stokes = _stokes_i(uniform_result)
        lines = _glyph_data(document, Line)
        for index in range(stokes.shape[1]):
            peak = int(np.argmax(np.abs(stokes[:, index, :]).max(axis=1)))
            expected = np.abs(stokes[peak, index, :])
            matches = [
                data
                for data in lines
                if np.allclose(data["y"], expected, rtol=1e-12, atol=0)
                and np.allclose(data["x"], uniform_result.frequencies_hz)
            ]
            assert len(matches) == 2


def _renderer_plan(tmp_path: Path, *, x_axis: str = "ra"):
    from tests.unit.test_visualization.test_observability_bokeh_renderer import (
        _tier3g_plan,
    )

    return _tier3g_plan(tmp_path, include_sources=True, x_axis=x_axis)


class TestObservabilityRendererValues:
    @pytest.mark.parametrize("x_axis", ["ra", "lst"])
    def test_images_sit_on_grid_cell_edges(self, tmp_path, x_axis):
        from radiosim.visualization.observability import ObservabilityBokehRenderer

        plan = _renderer_plan(tmp_path, x_axis=x_axis)
        layout = ObservabilityBokehRenderer(plan).create_plot()
        step = float(plan.ra_grid_deg[1] - plan.ra_grid_deg[0])
        scale = 15.0 if x_axis == "lst" else 1.0
        images = [
            model.glyph
            for model in layout.select({"type": GlyphRenderer})
            if isinstance(model.glyph, ImageRGBA | Image)
        ]
        assert images
        for glyph in images:
            # Column i is centred on ra_grid_deg[i]: a cell is one step wide.
            assert glyph.x == pytest.approx((plan.ra_grid_deg[0] - step / 2) / scale)
            assert glyph.dw == pytest.approx(len(plan.ra_grid_deg) * step / scale)
            assert glyph.y == pytest.approx(plan.dec_grid_deg[0] - step / 2)
            assert glyph.dh == pytest.approx(len(plan.dec_grid_deg) * step)

    def test_beam_colour_bar_shows_the_painted_range(self, tmp_path):
        from radiosim.visualization.observability import ObservabilityBokehRenderer

        plan = _renderer_plan(tmp_path)
        layout = ObservabilityBokehRenderer(plan).create_plot()
        beam_bars = [
            bar for bar in layout.select({"type": ColorBar}) if bar.title == "Beam (dB)"
        ]
        assert beam_bars
        assert beam_bars[0].color_mapper.low == -40.0
        assert beam_bars[0].color_mapper.high == 0.0
        # The overlay paints power_db through RdBu_r on the same -40..0 dB
        # range, alpha 0.7 times the normalised power: build it here from
        # matplotlib and find it among the drawn images.
        power_db = plan.beam_projection.power_db
        normed = np.clip((power_db + 40.0) / 40.0, 0.0, 1.0)
        rgba = np.asarray(plt.get_cmap("RdBu_r")(normed))
        rgba[..., 3] = np.where(np.isnan(power_db), 0.0, normed * 0.7)
        channels = (rgba * 255).astype(np.uint32)
        expected = (
            channels[..., 0]
            | (channels[..., 1] << 8)
            | (channels[..., 2] << 16)
            | (channels[..., 3] << 24)
        )
        drawn = [
            np.asarray(model.data_source.data["image"][0])
            for model in layout.select({"type": GlyphRenderer})
            if isinstance(model.glyph, ImageRGBA)
        ]
        assert any(
            image.shape == expected.shape and np.array_equal(image, expected)
            for image in drawn
        )

    def test_track_and_sources_are_drawn_at_their_plan_positions(self, tmp_path):
        from radiosim.visualization.observability import ObservabilityBokehRenderer

        plan = _renderer_plan(tmp_path)
        layout = ObservabilityBokehRenderer(plan).create_plot()
        track = [
            data
            for data in _glyph_data(layout, Line)
            if len(data.get("y", [])) == len(plan.track_dec_deg)
            and np.allclose(data["y"], plan.track_dec_deg)
        ]
        assert track
        np.testing.assert_allclose(
            track[0]["x"], ((plan.track_ra_deg + 180.0) % 360.0) - 180.0
        )
        metrics = plan.source_metrics
        assert metrics is not None
        sources = [
            dict(model.data_source.data)
            for model in layout.select({"type": GlyphRenderer})
            if "flux" in model.data_source.data
        ]
        assert sources
        drawn = sorted(
            zip(
                sources[0]["x"],
                sources[0]["dec"],
                sources[0]["flux"],
                sources[0]["visible_fraction"],
                strict=True,
            ),
            key=lambda row: row[2],
        )
        expected = sorted(
            zip(
                ((metrics.ra_deg + 180.0) % 360.0) - 180.0,
                metrics.dec_deg,
                metrics.flux_jy,
                100.0 * metrics.visible_fraction,
                strict=True,
            ),
            key=lambda row: row[2],
        )
        np.testing.assert_allclose(np.asarray(drawn), np.asarray(expected))


def _healpix_sky(values: np.ndarray, *, nest: bool, nside: int) -> SkyModel:
    kwargs = {
        "maps": values[None, :],
        "nside": nside,
        "frequencies": np.array([150e6]),
        "coordinate_frame": "icrs",
    }
    if nest:
        kwargs["ordering"] = "nest"
    return SkyModel(
        healpix=HealpixData(**kwargs),
        model_name="renderer_nest",
        brightness_conversion="rayleigh-jeans",
        precision=PrecisionConfig.double(),
    )


class TestSkyPlotterValues:
    nside = 16

    def _ring_map(self) -> np.ndarray:
        ell = np.arange(3 * self.nside)
        cl = 1.0 / (ell + 1.0) ** 2
        np.random.seed(4)
        return hp.synfast(cl, self.nside, lmax=3 * self.nside - 1) + 10.0

    @pytest.mark.parametrize("nest", [False, True])
    def test_power_spectrum_equals_anafast_of_the_ring_map(self, nest):
        from radiosim.visualization import plot_angular_power_spectrum

        ring = self._ring_map()
        stored = hp.reorder(ring, r2n=True) if nest else ring
        fig = plot_angular_power_spectrum(
            _healpix_sky(stored, nest=nest, nside=self.nside),
            representation="c_ell",
        )
        drawn = fig.axes[0].lines[0].get_ydata()
        oracle = hp.anafast(hp.remove_monopole(ring), lmax=3 * self.nside - 1)
        # On the parent a NEST map gave C_l off by up to 368 %.
        np.testing.assert_allclose(drawn, oracle[1:], rtol=1e-10)
        assert fig.axes[0].get_ylabel() == r"$C_\ell$"
        plt.close(fig)

    @pytest.mark.parametrize("representation", ["c_ell", "d_ell", "both"])
    def test_power_spectrum_legend_names_the_input_lmax_line(self, representation):
        from radiosim.visualization import plot_angular_power_spectrum

        fig = plot_angular_power_spectrum(
            _healpix_sky(self._ring_map(), nest=False, nside=self.nside),
            representation=representation,
            ell_max_input=10,
        )
        for axis in fig.axes:
            lines = [line.get_label() for line in axis.lines]
            legend = axis.get_legend()
            assert legend is not None
            # On the parent the legend was drawn before the line was added:
            # lines ['150.0 MHz', 'input $\ell_{max}$=10'], legend ['150.0 MHz'].
            assert [text.get_text() for text in legend.get_texts()] == lines
            assert lines[-1] == "input $\\ell_{max}$=10"
        plt.close(fig)

    @pytest.mark.parametrize("nest", [False, True])
    def test_map_image_equals_healpy_on_the_ring_map(self, nest):
        from radiosim.visualization import plot_healpix_map

        ring = self._ring_map()
        stored = hp.reorder(ring, r2n=True) if nest else ring
        fig = plot_healpix_map(
            _healpix_sky(stored, nest=nest, nside=self.nside), log_scale=False
        )
        drawn = np.ma.filled(fig.axes[0].get_images()[0].get_array(), np.nan)
        plt.close(fig)
        oracle = np.asarray(hp.mollview(ring, coord="C", return_projected_map=True))
        plt.close("all")
        # healpy marks pixels outside the ellipse -inf; the drawn image masks
        # them.  Inside, the images agree; on the parent a NEST map was off by
        # up to 3.2 K.
        inside = np.isfinite(oracle)
        np.testing.assert_array_equal(np.isfinite(drawn), inside)
        np.testing.assert_allclose(drawn[inside], oracle[inside], rtol=1e-12)
