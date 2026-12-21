"""HEALPix sky plots — module-level functions."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .common import (
    COLORBAR_LABELS,
    auto_title,
    freq_label,
    get_stokes_map,
    healpy_view,
    require_healpix_payload,
    resolve_plot_frequency,
    ring_ordered,
    validate_plot_mode,
)

if TYPE_CHECKING:
    from matplotlib.figure import Figure

    from radiosim.core.sky.containers.model import SkyModel


def plot_healpix_map(
    sky: SkyModel,
    frequency: float | None = None,
    stokes: str = "I",
    log_scale: bool = True,
    cmap: str = "inferno",
    projection: str = "mollweide",
    coord: str | list[str] | None = None,
    rot: tuple[float, ...] | None = None,
    title: str | None = None,
    figsize: tuple[float, float] = (10, 7),
) -> Figure:
    """Single HEALPix sky projection."""
    import matplotlib.pyplot as plt

    validate_plot_mode(sky, "healpix")
    freq = resolve_plot_frequency(sky, frequency)
    map_data, stokes_label = get_stokes_map(sky, stokes, freq)

    if map_data is None:
        raise ValueError(f"No {stokes_label} data available for this model.")

    is_quv = stokes in ("Q", "U", "V")
    if is_quv:
        if cmap == "inferno":
            cmap = "RdBu_r"
        max_abs = np.nanmax(np.abs(map_data))
        plot_data = map_data
        cbar_label = f"{stokes_label} (K$_{{RJ}}$)"
        hp_kwargs = {"min": -max_abs, "max": max_abs}
    elif log_scale:
        plot_data = np.log10(np.clip(map_data, 1e-6, None))
        cbar_label = COLORBAR_LABELS["tb_log"]
        hp_kwargs = {}
    else:
        plot_data = map_data
        cbar_label = COLORBAR_LABELS["tb"]
        hp_kwargs = {}

    auto = auto_title(sky, f"{stokes_label} — {freq_label(freq)}", frequency=None)
    plot_title = title if title is not None else auto

    fig = plt.figure(figsize=figsize)
    healpy_view(
        plot_data,
        sky=sky,
        projection=projection,
        coord=coord,
        rot=rot,
        fig=fig.number,
        title=plot_title,
        cmap=cmap,
        unit=cbar_label,
        notext=True,
        **hp_kwargs,
    )
    plt.subplots_adjust(left=0.05, right=0.95, top=0.90, bottom=0.05)
    return fig


def plot_multifreq_grid(
    sky: SkyModel,
    frequencies: list[float] | np.ndarray | None = None,
    max_panels: int = 12,
    ncols: int = 3,
    stokes: str = "I",
    log_scale: bool = True,
    cmap: str = "inferno",
    projection: str = "mollweide",
    coord: str | list[str] | None = None,
    rot: tuple[float, ...] | None = None,
    title: str | None = None,
    figsize: tuple[float, float] | None = None,
) -> Figure:
    """Grid of HEALPix projections at multiple frequencies."""
    import matplotlib.pyplot as plt

    healpix = require_healpix_payload(sky)

    if frequencies is not None:
        freqs = np.asarray(frequencies, dtype=float)
    else:
        all_freqs = healpix.frequencies
        if all_freqs is None or len(all_freqs) == 0:
            raise ValueError("No observation frequencies available.")
        if len(all_freqs) <= max_panels:
            freqs = all_freqs
        else:
            indices = np.linspace(0, len(all_freqs) - 1, max_panels, dtype=int)
            freqs = all_freqs[indices]

    n_panels = len(freqs)
    nrows = int(np.ceil(n_panels / ncols))
    if figsize is None:
        figsize = (6 * ncols, 4 * nrows)

    is_quv = stokes in ("Q", "U", "V")
    if is_quv and cmap == "inferno":
        cmap = "RdBu_r"

    maps: list[np.ndarray | None] = []
    for freq in freqs:
        map_data, _ = get_stokes_map(sky, stokes, freq)
        if map_data is None:
            maps.append(None)
        else:
            maps.append(map_data)

    valid_maps = [m for m in maps if m is not None]
    if not valid_maps:
        raise ValueError(f"No Stokes {stokes} data available at any frequency.")

    if is_quv:
        global_max = max(np.nanmax(np.abs(m)) for m in valid_maps)
        global_min, global_max = -global_max, global_max
        cbar_label = f"Stokes {stokes} (K$_{{RJ}}$)"
    elif log_scale:
        all_log = [np.log10(np.clip(m, 1e-6, None)) for m in valid_maps]
        global_min = min(np.nanmin(m) for m in all_log)
        global_max = max(np.nanmax(m) for m in all_log)
        cbar_label = COLORBAR_LABELS["tb_log"]
    else:
        global_min = min(np.nanmin(m) for m in valid_maps)
        global_max = max(np.nanmax(m) for m in valid_maps)
        cbar_label = COLORBAR_LABELS["tb"]

    fig = plt.figure(figsize=figsize)

    for i, (freq, map_data) in enumerate(zip(freqs, maps, strict=False)):
        if map_data is None:
            continue
        if is_quv:
            plot_data = map_data
        elif log_scale:
            plot_data = np.log10(np.clip(map_data, 1e-6, None))
        else:
            plot_data = map_data

        healpy_view(
            plot_data,
            sky=sky,
            projection=projection,
            coord=coord,
            rot=rot,
            fig=fig.number,
            sub=(nrows, ncols, i + 1),
            title=freq_label(freq),
            cmap=cmap,
            min=global_min,
            max=global_max,
            unit=cbar_label,
            notext=True,
        )

    if title is not None:
        _ = fig.suptitle(title, fontsize=14, y=0.98)
    else:
        _ = fig.suptitle(auto_title(sky, f"Stokes {stokes}"), fontsize=14, y=0.98)

    plt.subplots_adjust(hspace=0.3, wspace=0.1)
    return fig


def plot_stokes(
    sky: SkyModel,
    frequency: float | None = None,
    log_scale_I: bool = True,
    cmap_I: str = "inferno",
    cmap_QUV: str = "RdBu_r",
    projection: str = "mollweide",
    coord: str | list[str] | None = None,
    rot: tuple[float, ...] | None = None,
    title: str | None = None,
    figsize: tuple[float, float] = (14, 10),
) -> Figure:
    """2x2 grid of Stokes I, Q, U, V at a single frequency."""
    import matplotlib.pyplot as plt

    validate_plot_mode(sky, "healpix")
    freq = resolve_plot_frequency(sky, frequency)

    stokes_params = ["I", "Q", "U", "V"]
    fig = plt.figure(figsize=figsize)

    for i, stokes_name in enumerate(stokes_params):
        map_data, stokes_label = get_stokes_map(sky, stokes_name, freq)

        if map_data is None:
            ax = fig.add_subplot(2, 2, i + 1)
            ax.set_facecolor("#e0e0e0")
            _ = ax.text(
                0.5,
                0.5,
                f"{stokes_label}\nNo data",
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=14,
                color="#666666",
            )
            _ = ax.set_xticks([])
            _ = ax.set_yticks([])
            continue

        is_quv = stokes_name in ("Q", "U", "V")
        if is_quv:
            max_abs = np.nanmax(np.abs(map_data))
            plot_data = map_data
            cbar_label = f"{stokes_label} (K$_{{RJ}}$)"
            healpy_view(
                plot_data,
                sky=sky,
                projection=projection,
                coord=coord,
                rot=rot,
                fig=fig.number,
                sub=(2, 2, i + 1),
                title=stokes_label,
                cmap=cmap_QUV,
                min=-max_abs,
                max=max_abs,
                unit=cbar_label,
                notext=True,
            )
        else:
            if log_scale_I:
                plot_data = np.log10(np.clip(map_data, 1e-6, None))
                cbar_label = COLORBAR_LABELS["tb_log"]
            else:
                plot_data = map_data
                cbar_label = COLORBAR_LABELS["tb"]
            healpy_view(
                plot_data,
                sky=sky,
                projection=projection,
                coord=coord,
                rot=rot,
                fig=fig.number,
                sub=(2, 2, i + 1),
                title=stokes_label,
                cmap=cmap_I,
                unit=cbar_label,
                notext=True,
            )

    suptitle = (
        title
        if title is not None
        else auto_title(sky, f"Stokes IQUV — {freq_label(freq)}")
    )
    _ = fig.suptitle(suptitle, fontsize=14, y=0.98)
    plt.subplots_adjust(hspace=0.3, wspace=0.1)
    return fig


def plot_linear_polarization(
    sky: SkyModel,
    frequency: float | None = None,
    *,
    projection: str = "mollweide",
    coord: str | list[str] | None = None,
    rot: tuple[float, ...] | None = None,
    cmap_p: str = "viridis",
    cmap_chi: str = "twilight",
    bins: int = 60,
    title: str | None = None,
    figsize: tuple[float, float] = (16, 5),
) -> Figure:
    """Three-panel linear-polarisation diagnostic at one frequency.

    Renders ``P = sqrt(Q² + U²)`` (Mollweide), polarisation angle
    ``χ = ½ atan2(U, Q)`` in degrees (Mollweide, ±90° colormap), and
    a histogram of fractional polarisation ``P / |I|``.
    """
    import matplotlib.pyplot as plt

    from radiosim.core.sky.diagnostics.polarization import (
        compute_linear_polarization,
    )

    validate_plot_mode(sky, "healpix")
    freq = resolve_plot_frequency(sky, frequency)
    pol = compute_linear_polarization(sky, frequency=freq, payload="healpix")
    p_map = ring_ordered(sky.healpix, pol["P"])
    chi_map = ring_ordered(sky.healpix, pol["chi_deg"])
    frac_pol = pol["frac_pol"]

    fig = plt.figure(figsize=figsize)

    healpy_view(
        p_map,
        sky=sky,
        projection=projection,
        coord=coord,
        rot=rot,
        fig=fig.number,
        sub=(1, 3, 1),
        title=r"$P = \sqrt{Q^2 + U^2}$",
        cmap=cmap_p,
        unit="K$_{RJ}$",
        notext=True,
    )
    healpy_view(
        chi_map,
        sky=sky,
        projection=projection,
        coord=coord,
        rot=rot,
        fig=fig.number,
        sub=(1, 3, 2),
        title=r"Polarisation angle  $\chi$",
        cmap=cmap_chi,
        min=-90.0,
        max=90.0,
        unit="degrees",
        notext=True,
    )

    ax = fig.add_subplot(1, 3, 3)
    finite = np.isfinite(frac_pol)
    _ = ax.hist(frac_pol[finite], bins=bins, color="#3a6ea5", alpha=0.85)
    _ = ax.set_xlabel(r"$P / |I|$")
    _ = ax.set_ylabel("Pixel count")
    _ = ax.set_title("Fractional linear polarisation")
    ax.grid(True, alpha=0.3)

    suptitle = (
        title
        if title is not None
        else auto_title(sky, f"Linear polarisation — {freq_label(freq)}")
    )
    _ = fig.suptitle(suptitle, fontsize=14, y=0.98)
    plt.subplots_adjust(hspace=0.3, wspace=0.25, top=0.85)
    return fig
