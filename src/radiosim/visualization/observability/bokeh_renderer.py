"""Bokeh renderer for :class:`radiosim.core.observability.ObservabilityPlan`."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any, Literal, TypedDict, cast

import numpy as np
from bokeh.io import save
from bokeh.layouts import column, gridplot, row
from bokeh.models import (
    ColorBar,
    ColumnDataSource,
    DataTable,
    Div,
    FixedTicker,
    HoverTool,
    LabelSet,
    LinearColorMapper,
    LogColorMapper,
    NumberFormatter,
    Range1d,
    TableColumn,
    UIElement,
)
from bokeh.plotting import figure
from bokeh.resources import CDN

from radiosim.core.observability import (
    ObservabilityBrowserError,
    ObservabilityOutputCollisionError,
    ObservabilityOutputError,
    ObservabilityPlan,
    ObservabilityRenderError,
    ObservabilitySnapshot,
    create_rgba_overlay,
)
from radiosim.utils.coordinates import (
    axis_from_ra_deg,
    grid_extent,
    split_wrapped_path,
)


def _create_blue_to_white_palette(n: int = 256) -> list[str]:
    palette: list[str] = []
    for idx in range(n):
        t = idx / (n - 1)
        r = int(t * 255)
        g = int(120 + t * (255 - 120))
        b = int(200 + t * (255 - 200))
        palette.append(f"#{r:02x}{g:02x}{b:02x}")
    return palette


_SOURCE_PALETTE = _create_blue_to_white_palette(256)

#: The beam overlay's colour scale in dB relative to the true peak; the image
#: and its colour bar share it, so the bar shows the range actually painted.
_BEAM_VMIN_DB = -40.0
_BEAM_VMAX_DB = 0.0


class _SourceTableRow(TypedDict):
    name: str
    ra: float
    dec: float
    flux: float
    visible_fraction: float
    min_sep_deg: float
    first: str
    last: str


class ObservabilityBokehRenderer:
    """Render a :class:`ObservabilityPlan` with Bokeh."""

    def __init__(
        self,
        plan: ObservabilityPlan,
        *,
        show_source_colorbar: bool = False,
        color_scale: Literal["log", "linear"] = "log",
    ) -> None:
        if type(cast(object, plan)) is not ObservabilityPlan:
            raise ObservabilityRenderError("plan must be an exact ObservabilityPlan.")
        if type(cast(object, show_source_colorbar)) is not bool:
            raise ObservabilityRenderError(
                "show_source_colorbar must be an exact bool."
            )
        if type(cast(object, color_scale)) is not str or color_scale not in {
            "log",
            "linear",
        }:
            raise ObservabilityRenderError("color_scale must be 'log' or 'linear'.")
        self.plan = plan
        self.show_source_colorbar = show_source_colorbar
        self.color_scale = color_scale

    def create_plot(self) -> UIElement:
        """Create a Bokeh layout."""
        try:
            if self.plan.mode == "snapshots":
                return self._create_snapshot_grid()

            plot = self._create_summary_figure(self.plan.title)
            self._add_background(plot)
            self._add_footprint(
                plot,
                self.plan.footprint_mask,
                legend_label=self.plan.footprint_model,
            )
            self._add_track(plot)
            self._add_beam(plot)
            self._add_sources(plot, visible_source_mask=None)
            self._add_top_visible_labels(plot)
            self._configure_axes(plot)

            tables = self._build_source_tables()
            if tables is not None:
                return column(plot, tables)
            return plot
        except ObservabilityRenderError:
            raise
        except Exception as exc:
            raise ObservabilityRenderError(
                "Failed to construct the observability Bokeh layout."
            ) from exc

    def save(
        self,
        layout: UIElement,
        *,
        output_dir: Path,
        filename: str,
        overwrite: bool = False,
        open_in_browser: bool = False,
    ) -> Path:
        """Persist a validated layout using same-directory atomic publication."""
        if not isinstance(cast(object, layout), UIElement):
            raise ObservabilityOutputError("layout must be a Bokeh UIElement.")
        if not isinstance(cast(object, output_dir), Path):
            raise ObservabilityOutputError("output_dir must be a pathlib.Path.")
        if type(cast(object, filename)) is not str:
            raise ObservabilityOutputError("filename must be an exact string.")
        if (
            type(cast(object, overwrite)) is not bool
            or type(cast(object, open_in_browser)) is not bool
        ):
            raise ObservabilityOutputError(
                "overwrite and open_in_browser must be exact bool values."
            )
        if (
            not filename.strip()
            or filename != filename.strip()
            or Path(filename).name != filename
            or Path(filename).suffix != ".html"
            or not Path(filename).stem
        ):
            raise ObservabilityOutputError(
                "filename must be one nonblank basename ending in '.html'."
            )
        if not output_dir.exists():
            raise ObservabilityOutputError(f"output_dir does not exist: {output_dir}")
        if not output_dir.is_dir():
            raise ObservabilityOutputError(
                f"output_dir is not a directory: {output_dir}"
            )
        if not os.access(output_dir, os.W_OK):
            raise ObservabilityOutputError(f"output_dir is not writable: {output_dir}")

        target = output_dir / filename
        if target.exists() and not overwrite:
            raise ObservabilityOutputCollisionError(
                f"Observability output already exists: {target}"
            ) from None
        temporary_path: Path | None = None
        pending_error: ObservabilityOutputError | None = None
        pending_cause: Exception | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                prefix=f".{filename}.",
                suffix=".tmp",
                dir=output_dir,
                delete=False,
            ) as temporary:
                temporary_path = Path(temporary.name)
            _ = save(
                layout,
                filename=temporary_path,
                resources=CDN,
                title=self.plan.title,
            )
            if overwrite:
                os.replace(temporary_path, target)
                temporary_path = None
            else:
                try:
                    os.link(temporary_path, target)
                except FileExistsError:
                    raise ObservabilityOutputCollisionError(
                        f"Observability output already exists: {target}"
                    ) from None
                _ = temporary_path.unlink()
                temporary_path = None
        except ObservabilityOutputCollisionError as exc:
            pending_error = exc
        except Exception as exc:
            pending_error = ObservabilityOutputError(
                f"Failed to publish observability output: {target}"
            )
            pending_cause = exc
        if temporary_path is not None:
            try:
                _ = temporary_path.unlink(missing_ok=True)
            except OSError as cleanup_exc:
                cleanup_note = (
                    f"Additionally failed to remove temporary output "
                    f"{temporary_path}: {cleanup_exc}"
                )
                if pending_error is not None:
                    pending_error.add_note(cleanup_note)
                else:
                    raise ObservabilityOutputError(cleanup_note) from cleanup_exc
        if pending_error is not None:
            if pending_cause is not None:
                raise pending_error from pending_cause
            raise pending_error from None

        if open_in_browser:
            import webbrowser

            try:
                opened = webbrowser.open(target.resolve().as_uri())
                if opened is False:
                    raise RuntimeError("browser declined the published file")
            except Exception as exc:
                raise ObservabilityBrowserError(
                    f"Published {target}, but the browser could not be opened."
                ) from exc
        return target

    def _create_summary_figure(self, title: str) -> figure:
        x_range, x_label = self._x_range_and_label()
        return figure(
            title=title,
            x_range=Range1d(*x_range),
            y_range=Range1d(-90, 90),
            x_axis_label=x_label,
            y_axis_label="Dec (deg)",
            aspect_ratio=2,
            width=1100,
            height=520,
            background_fill_color="white",
        )

    def _create_snapshot_grid(self) -> UIElement:
        plots: list[UIElement | None] = []
        for snapshot in self.plan.snapshots:
            plot = self._create_summary_figure(snapshot.label)
            self._add_background(plot)
            self._add_footprint(
                plot, snapshot.footprint_mask, legend_label=snapshot.label
            )
            self._add_snapshot_center(plot, snapshot)
            self._add_sources(plot, visible_source_mask=snapshot.visible_source_mask)
            self._configure_axes(plot)
            plots.append(plot)
        return gridplot(children=plots, ncols=2, merge_tools=False)

    def _x_range_and_label(self) -> tuple[tuple[float, float], str]:
        if self.plan.x_axis == "lst":
            return (-12, 12), "Sidereal Hours (wrapped)"
        return (-180, 180), "RA (wrapped deg)"

    def _full_image_extent(self) -> tuple[float, float, float, float]:
        """Return the cell-edge ``(x, dw, y, dh)`` of the plan's grid images.

        The plan grid holds sample centres, so each image cell spans half a
        step either side of its centre; on the LST axis, degrees become hours.
        """
        x, dw = grid_extent(self.plan.ra_grid_deg)
        y, dh = grid_extent(self.plan.dec_grid_deg)
        if self.plan.x_axis == "lst":
            return x / 15.0, dw / 15.0, y, dh
        return x, dw, y, dh

    def _to_x(self, ra_deg: np.ndarray | float) -> np.ndarray | float:
        return axis_from_ra_deg(ra_deg, self.plan.x_axis)

    def _add_background(self, plot: figure) -> None:
        if self.plan.projected_background is None:
            return

        valid = self.plan.projected_background[
            ~np.isnan(self.plan.projected_background)
        ]
        if len(valid) == 0:
            return

        x, dw, y, dh = self._full_image_extent()
        mapper = LogColorMapper(
            palette="Inferno256",
            low=float(np.percentile(valid, 40)),
            high=float(np.nanmax(self.plan.projected_background)),
        )
        renderer = plot.image(
            image=[self.plan.projected_background],
            x=x,
            y=y,
            dw=dw,
            dh=dh,
            color_mapper=mapper,
        )
        plot.add_tools(
            HoverTool(
                tooltips=[("x", "$x"), ("Dec", "$y"), ("Brightness", "@image")],
                renderers=[renderer],
                mode="mouse",
            )
        )
        plot.add_layout(
            ColorBar(
                color_mapper=mapper,
                label_standoff=12,
                border_line_color=None,
                location=(0, 0),
                title="Diffuse",
            ),
            "right",
        )

    def _add_footprint(
        self,
        plot: figure,
        mask: np.ndarray,
        legend_label: str,
    ) -> None:
        x, dw, y, dh = self._full_image_extent()
        _ = plot.image_rgba(
            image=[self._mask_to_rgba(mask)],
            x=x,
            y=y,
            dw=dw,
            dh=dh,
        )

        reference_label = (
            f"{legend_label}; ref {self.plan.reference_antenna.number}:"
            f"{self.plan.reference_antenna.name} "
            f"{self.plan.reference_scientific_fingerprint[:12]} "
            f"({self.plan.reference_selection_reason})"
        )
        first_segment = True
        for segment in self.plan.footprint_contours[0]:
            x_values = np.asarray(self._to_x(segment[:, 0]), dtype=float)
            y_values = np.asarray(segment[:, 1], dtype=float)
            boundary = 12 if self.plan.x_axis == "lst" else 180
            for xs, ys in split_wrapped_path(x_values, y_values, boundary):
                arguments: dict[str, Any] = {
                    "line_width": 2,
                    "color": "#4a90d9",
                    "alpha": 0.9,
                }
                if first_segment:
                    arguments["legend_label"] = reference_label
                    first_segment = False
                _ = plot.line(xs, ys, **arguments)

    def _add_track(self, plot: figure) -> None:
        x_values = np.asarray(self._to_x(self.plan.track_ra_deg), dtype=float)
        y_values = np.asarray(self.plan.track_dec_deg, dtype=float)
        _ = plot.line(
            x_values,
            y_values,
            line_dash="dashed",
            line_color="#333333",
            line_width=2,
            alpha=0.7,
        )

    def _add_snapshot_center(
        self,
        plot: figure,
        snapshot: ObservabilitySnapshot,
    ) -> None:
        _ = plot.scatter(
            [float(self._to_x(snapshot.zenith_ra_deg))],
            [snapshot.zenith_dec_deg],
            size=8,
            color="#111111",
        )

    def _add_beam(self, plot: figure) -> None:
        rgba = create_rgba_overlay(
            self.plan.beam_projection,
            cmap="RdBu_r",
            vmin_db=_BEAM_VMIN_DB,
            vmax_db=_BEAM_VMAX_DB,
            alpha_scale=0.7,
        )
        x, dw, y, dh = self._full_image_extent()
        _ = plot.image_rgba(
            image=[rgba["image"]],
            x=x,
            y=y,
            dw=dw,
            dh=dh,
        )

        contour_styles = [
            {"color": "white", "dash": "solid"},
            {"color": "yellow", "dash": "dashed"},
        ]
        if self.plan.beam_contours:
            boundary = 12 if self.plan.x_axis == "lst" else 180
            for contour, style in zip(
                self.plan.beam_contours,
                contour_styles,
                strict=False,
            ):
                first_segment = True
                for segment in contour.segments:
                    xs = np.asarray(self._to_x(segment[:, 0]), dtype=float)
                    ys = np.asarray(segment[:, 1], dtype=float)
                    for seg_x, seg_y in split_wrapped_path(xs, ys, boundary):
                        arguments: dict[str, Any] = {
                            "line_color": style["color"],
                            "line_width": 2,
                            "line_dash": style["dash"],
                        }
                        if first_segment:
                            arguments["legend_label"] = (
                                f"{contour.level_db:g} dB reference beam "
                                f"{self.plan.reference_antenna.number}:"
                                f"{self.plan.reference_antenna.name}"
                            )
                            first_segment = False
                        _ = plot.line(
                            seg_x,
                            seg_y,
                            **arguments,
                        )

        import matplotlib.pyplot as plt

        cmap_fn = plt.get_cmap("RdBu_r")
        cmap = [
            f"#{int(r * 255):02x}{int(g * 255):02x}{int(b * 255):02x}"
            for r, g, b, _ in [cmap_fn(i / 255) for i in range(256)]
        ]
        plot.add_layout(
            ColorBar(
                color_mapper=LinearColorMapper(
                    palette=cmap, low=_BEAM_VMIN_DB, high=_BEAM_VMAX_DB
                ),
                label_standoff=12,
                border_line_color=None,
                location=(0, 0),
                title="Beam (dB)",
            ),
            "left",
        )

    def _add_sources(
        self,
        plot: figure,
        visible_source_mask: np.ndarray | None,
    ) -> None:
        metrics = self.plan.source_metrics
        if metrics is None:
            return

        alpha = np.full(len(metrics.ra_deg), 0.85)
        if visible_source_mask is not None:
            alpha = np.where(visible_source_mask, 0.95, 0.18)

        data = {
            "x": metrics.x_coord,
            "ra": np.asarray(axis_from_ra_deg(metrics.ra_deg, "ra"), dtype=float),
            "dec": metrics.dec_deg,
            "flux": metrics.flux_jy,
            "visible_fraction": 100.0 * metrics.visible_fraction,
            "min_sep_deg": metrics.min_separation_deg,
            "alpha": alpha,
            "name": (
                metrics.source_name
                if metrics.source_name is not None
                else np.full(len(metrics.ra_deg), "", dtype=object)
            ),
        }
        flux = np.asarray(metrics.flux_jy, dtype=float)
        low = max(float(np.nanmin(flux[flux > 0])), 1e-6) if np.any(flux > 0) else 1e-6
        high = float(np.nanmax(flux)) if len(flux) else 1.0
        mapper = (
            LogColorMapper(palette=_SOURCE_PALETTE, low=low, high=high)
            if self.color_scale == "log"
            else LinearColorMapper(palette=_SOURCE_PALETTE, low=low, high=high)
        )
        source = ColumnDataSource(data=data)
        renderer = plot.scatter(
            x="x",
            y="dec",
            size=4,
            source=source,
            color={"field": "flux", "transform": mapper},
            line_color=None,
            alpha="alpha",
        )
        plot.add_tools(
            HoverTool(
                tooltips=[
                    ("Name", "@name"),
                    ("RA", "@ra{0.00}"),
                    ("Dec", "@dec{0.00}"),
                    ("Flux", "@flux{0.000} Jy"),
                    ("Visible", "@visible_fraction{0.0}%"),
                    ("Min sep", "@min_sep_deg{0.00} deg"),
                ],
                renderers=[renderer],
                mode="mouse",
            )
        )
        if self.show_source_colorbar:
            plot.add_layout(
                ColorBar(
                    color_mapper=mapper,
                    label_standoff=12,
                    border_line_color=None,
                    location=(0, 0),
                    title="Flux (Jy)",
                ),
                "right",
            )

    def _add_top_visible_labels(self, plot: figure) -> None:
        metrics = self.plan.source_metrics
        if metrics is None or len(metrics.top_visible_indices) == 0:
            return

        x_values: list[float] = []
        dec_values: list[float] = []
        rank_labels: list[str] = []
        for rank, idx in enumerate(metrics.top_visible_indices, start=1):
            x_values.append(float(metrics.x_coord[idx]))
            dec_values.append(float(metrics.dec_deg[idx]))
            rank_labels.append(str(rank))
        data: dict[str, list[float] | list[str]] = {
            "x": x_values,
            "dec": dec_values,
            "rank": rank_labels,
        }

        source = ColumnDataSource(data=data)
        _ = plot.scatter(x="x", y="dec", size=7, source=source, color="yellow")
        plot.add_layout(
            LabelSet(
                x="x",
                y="dec",
                text="rank",
                source=source,
                text_color="yellow",
                text_font_style="bold",
                x_offset=5,
                y_offset=3,
            )
        )

    def _configure_axes(self, plot: figure) -> None:
        if self.plan.x_axis == "lst":
            ticks = list(range(-12, 13))
            plot.xaxis.ticker = FixedTicker(ticks=ticks)
            plot.xaxis.major_label_overrides = {tick: f"{tick % 24}h" for tick in ticks}
        else:
            ticks = list(range(-180, 181, 30))
            plot.xaxis.ticker = FixedTicker(ticks=ticks)
            plot.xaxis.major_label_overrides = {tick: f"{tick} deg" for tick in ticks}

        dec_ticks = list(range(-90, 91, 15))
        plot.yaxis.ticker = FixedTicker(ticks=dec_ticks)
        plot.yaxis.major_label_overrides = {tick: f"{tick} deg" for tick in dec_ticks}

    def _build_source_tables(self) -> UIElement | None:
        metrics = self.plan.source_metrics
        if metrics is None or len(metrics.top_visible_indices) == 0:
            return None

        top_visible = self._table_rows(metrics.top_visible_indices)
        nearby = self._table_rows(metrics.nearby_indices)
        reference = (
            f"ref {self.plan.reference_antenna.number}:"
            f"{self.plan.reference_antenna.name} "
            f"{self.plan.reference_scientific_fingerprint[:12]} "
            f"({self.plan.reference_selection_reason})"
        )
        return row(
            _source_table(top_visible, f"Top Visible Sources - {reference}"),
            _source_table(
                nearby,
                f"Nearby Sources - {reference}",
                empty_msg="No nearby sources",
            ),
        )

    def _table_rows(self, indices: np.ndarray) -> list[_SourceTableRow]:
        metrics = self.plan.source_metrics
        assert metrics is not None
        rows: list[_SourceTableRow] = []
        for idx in indices:
            first_idx = metrics.first_visible_index[idx]
            last_idx = metrics.last_visible_index[idx]
            rows.append(
                {
                    "name": (
                        metrics.source_name[idx]
                        if metrics.source_name is not None
                        else ""
                    ),
                    "ra": float(axis_from_ra_deg(metrics.ra_deg[idx], "ra")),
                    "dec": float(metrics.dec_deg[idx]),
                    "flux": float(metrics.flux_jy[idx]),
                    "visible_fraction": float(100.0 * metrics.visible_fraction[idx]),
                    "min_sep_deg": float(metrics.min_separation_deg[idx]),
                    "first": (
                        self.plan.track_labels[first_idx] if first_idx >= 0 else "never"
                    ),
                    "last": (
                        self.plan.track_labels[last_idx] if last_idx >= 0 else "never"
                    ),
                }
            )
        return rows

    @staticmethod
    def _mask_to_rgba(mask: np.ndarray) -> np.ndarray:
        rgba = np.zeros(mask.shape, dtype=np.uint32)
        view = rgba.view(dtype=np.uint8).reshape(*mask.shape, 4)
        view[:, :, 0] = 74
        view[:, :, 1] = 144
        view[:, :, 2] = 217
        view[:, :, 3] = np.where(mask, 50, 0).astype(np.uint8)
        return rgba


def _source_table(
    rows: list[_SourceTableRow],
    title: str,
    empty_msg: str = "No sources found",
) -> UIElement:
    if not rows:
        return Div(text=f"<p><i>{empty_msg}</i></p>", width=520)

    data = {
        "rank": list(range(1, len(rows) + 1)),
        "name": [row["name"] for row in rows],
        "ra": [f"{row['ra']:.3f}" for row in rows],
        "dec": [f"{row['dec']:.3f}" for row in rows],
        "flux": [row["flux"] for row in rows],
        "visible_fraction": [row["visible_fraction"] for row in rows],
        "min_sep_deg": [row["min_sep_deg"] for row in rows],
        "first": [row["first"] for row in rows],
        "last": [row["last"] for row in rows],
    }
    source = ColumnDataSource(data=data)
    columns = [
        TableColumn(field="rank", title="Rank", width=40),
        TableColumn(field="name", title="Name", width=110),
        TableColumn(field="ra", title="RA", width=80),
        TableColumn(field="dec", title="Dec", width=80),
        TableColumn(
            field="flux",
            title="Flux (Jy)",
            width=90,
            formatter=NumberFormatter(format="0.000"),
        ),
        TableColumn(
            field="visible_fraction",
            title="Visible %",
            width=80,
            formatter=NumberFormatter(format="0.0"),
        ),
        TableColumn(
            field="min_sep_deg",
            title="Min Sep",
            width=80,
            formatter=NumberFormatter(format="0.00"),
        ),
        TableColumn(field="first", title="First", width=150),
        TableColumn(field="last", title="Last", width=150),
    ]
    header = Div(text=f"<h3 style='margin: 10px 0 5px 0;'>{title}</h3>", width=900)
    table = DataTable(
        source=source,
        columns=columns,
        width=900,
        height=30 + len(rows) * 28,
        index_position=None,
    )
    return column(header, table)
