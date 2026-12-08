"""Point-source sky plots — module-level functions."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .common import (
    _COLORBAR_LABELS,
    _auto_title,
    _get_color_data,
    _rotate_coords,
    _scatter_sky,
    _validate_plot_mode,
)

if TYPE_CHECKING:
    from matplotlib.figure import Figure

    from radiosim.core.sky.containers.model import SkyModel


def plot_source_positions(
    sky: SkyModel,
    color_by: str = "flux",
    cmap: str = "inferno",
    log_color: bool = True,
    marker_size: float = 0.1,
    alpha: float = 0.3,
    projection: str = "mollweide",
    coord: str | None = None,
    title: str | None = None,
    figsize: tuple[float, float] = (14, 7),
) -> Figure:
    """Scatter plot of source positions on a sky projection."""
    _validate_plot_mode(sky, "point_sources")

    values, cbar_label = _get_color_data(sky, color_by)

    if log_color and color_by == "flux":
        values = np.log10(np.clip(values, 1e-6, None))
        cbar_label = _COLORBAR_LABELS["flux_log"]

    point = sky.point
    lon, lat = _rotate_coords(point.ra_rad, point.dec_rad, coord)

    return _scatter_sky(
        lon,
        lat,
        values,
        cbar_label,
        cmap=cmap,
        marker_size=marker_size,
        alpha=alpha,
        projection=projection,
        coord=coord,
        title=title if title is not None else _auto_title(sky, "Source Positions"),
        figsize=figsize,
    )


def plot_flux_histogram(
    sky: SkyModel,
    n_bins: int = 50,
    log_scale: bool = True,
    title: str | None = None,
    figsize: tuple[float, float] = (10, 6),
) -> Figure:
    """Histogram of flux densities."""
    import matplotlib.pyplot as plt

    _validate_plot_mode(sky, "point_sources")
    flux = sky.point.flux

    fig, ax = plt.subplots(figsize=figsize)

    if log_scale:
        plotted = flux[np.isfinite(flux) & (flux > 0)]
        if len(plotted) == 0:
            raise ValueError("No positive flux values to plot on log scale.")
        # 10**log10(x) need not return x, so the outer logspace edges can land
        # an ulp inside the data and drop the faintest or brightest source.
        # Pin the outer edges to the data end points exactly.
        bins = np.logspace(
            np.log10(plotted.min()),
            np.log10(plotted.max()),
            n_bins + 1,
        )
        bins[0] = plotted.min()
        bins[-1] = plotted.max()
        ax.hist(plotted, bins=bins, edgecolor="black", linewidth=0.3)
        ax.set_xscale("log")
        ax.set_yscale("log")
    else:
        plotted = flux[np.isfinite(flux)]
        ax.hist(plotted, bins=n_bins, edgecolor="black", linewidth=0.3)

    ax.set_xlabel("Flux density (Jy)")
    ax.set_ylabel("Number of sources")

    median_flux = np.median(flux)
    ax.axvline(
        median_flux,
        color="red",
        linestyle="--",
        alpha=0.7,
        label=f"Median: {median_flux:.3g} Jy",
    )
    ax.legend()
    # N counts the sources drawn in the bars; any left out (non-positive on a
    # log axis, or non-finite) are named rather than silently counted.
    n_plotted = len(plotted)
    n_omitted = len(flux) - n_plotted
    label = f"N = {n_plotted:,}"
    if n_omitted:
        reason = "non-positive or non-finite" if log_scale else "non-finite"
        label += f"\n({n_omitted:,} {reason} omitted)"
    ax.text(
        0.97,
        0.95,
        label,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=10,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.8},
    )

    ax.set_title(title if title is not None else _auto_title(sky, "Flux Distribution"))
    return fig


def plot_spectral_index(
    sky: SkyModel,
    plot_type: str = "histogram",
    cmap: str = "RdBu_r",
    n_bins: int = 50,
    projection: str = "mollweide",
    coord: str | None = None,
    title: str | None = None,
    figsize: tuple[float, float] | None = None,
) -> Figure:
    """Spectral index histogram or sky map."""
    import matplotlib.pyplot as plt

    _validate_plot_mode(sky, "point_sources")
    alpha_arr = sky.point.spectral_index

    if plot_type == "histogram":
        figsize = figsize or (10, 6)
        fig, ax = plt.subplots(figsize=figsize)
        ax.hist(alpha_arr, bins=n_bins, edgecolor="black", linewidth=0.3)
        median_alpha = np.median(alpha_arr)
        ax.axvline(
            median_alpha,
            color="red",
            linestyle="--",
            alpha=0.7,
            label=f"Median: {median_alpha:.2f}",
        )
        ax.set_xlabel("Spectral index")
        ax.set_ylabel("Number of sources")
        ax.legend()
        ax.set_title(
            title
            if title is not None
            else _auto_title(sky, "Spectral Index Distribution")
        )
        return fig

    if plot_type == "sky_map":
        figsize = figsize or (14, 7)
        point = sky.point
        lon, lat = _rotate_coords(point.ra_rad, point.dec_rad, coord)

        median_alpha = np.median(alpha_arr)
        max_dev = np.max(np.abs(alpha_arr - median_alpha))

        return _scatter_sky(
            lon,
            lat,
            alpha_arr,
            _COLORBAR_LABELS["spectral_index"],
            cmap=cmap,
            vmin=median_alpha - max_dev,
            vmax=median_alpha + max_dev,
            projection=projection,
            coord=coord,
            title=title
            if title is not None
            else _auto_title(sky, "Spectral Index Sky Map"),
            figsize=figsize,
        )

    raise ValueError(
        f"Unknown plot_type='{plot_type}'. Choose 'histogram' or 'sky_map'."
    )
