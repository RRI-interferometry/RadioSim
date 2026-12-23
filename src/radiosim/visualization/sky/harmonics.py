"""Harmonic and cross-frequency HEALPix plots — module-level functions."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

import numpy as np

from .common import (
    auto_title,
    freq_label,
    get_stokes_cube,
    get_stokes_map,
    healpy_view,
    require_healpix_payload,
    resolve_plot_frequency,
    validate_plot_mode,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from radiosim.core.sky.containers.model import SkyModel


def plot_angular_power_spectrum(
    sky: SkyModel,
    frequencies: list[float] | np.ndarray | None = None,
    lmax: int | None = None,
    representation: str = "both",
    remove_monopole: bool = True,
    ell_max_input: int | None = None,
    stokes: str = "I",
    max_panels: int = 6,
    figsize: tuple[float, float] | None = None,
    title: str | None = None,
) -> Figure:
    """Angular power spectrum ``C_ell`` or ``D_ell`` at one or more frequencies."""
    from radiosim.core.sky.diagnostics.analysis import compute_angular_power_spectrum

    validate_plot_mode(sky, "healpix")

    if representation not in ("c_ell", "d_ell", "both"):
        raise ValueError(
            f"representation must be 'c_ell', 'd_ell' or 'both', got {representation!r}"
        )

    import matplotlib.pyplot as plt

    freq_arr = sky.healpix.frequencies if sky.healpix else None
    if frequencies is None:
        if freq_arr is None or len(freq_arr) == 0:
            raise ValueError("SkyModel has no observation frequencies.")
        n = min(max_panels, len(freq_arr))
        idx = np.linspace(0, len(freq_arr) - 1, n, dtype=int)
        freqs_list = freq_arr[idx]
    else:
        freqs_list = np.asarray(frequencies)

    if figsize is None:
        figsize = (16, 5) if representation == "both" else (9, 5)

    if representation == "both":
        fig, (axL, axR) = plt.subplots(1, 2, figsize=figsize)
        axes: tuple[Axes, ...] = (axL, axR)
    else:
        fig, ax = plt.subplots(1, 1, figsize=figsize)
        axes = (ax,)

    for freq in freqs_list:
        sky_map, _ = get_stokes_map(sky, stokes, float(freq))
        if sky_map is None:
            continue
        cl = compute_angular_power_spectrum(
            sky_map,
            lmax=lmax,
            remove_monopole=remove_monopole,
        )
        ell = np.arange(len(cl))
        label = freq_label(float(freq))

        if representation in ("c_ell", "both"):
            _ = axes[0].loglog(ell[1:], cl[1:], alpha=0.75, label=label)
        if representation in ("d_ell", "both"):
            # The D_ell panel is the last one: axes[1] under "both", else axes[0].
            ax_dl = axes[-1]
            dl = ell * (ell + 1) * cl / (2 * np.pi)
            _ = ax_dl.loglog(ell[1:], dl[1:], alpha=0.75, label=label)

    for a in axes:
        _ = a.set_xlabel(r"Multipole $\ell$")
        _ = a.grid(True, alpha=0.3)
        if ell_max_input is not None:
            _ = a.axvline(
                ell_max_input,
                color="k",
                ls="--",
                alpha=0.5,
                label=f"input $\\ell_{{max}}$={ell_max_input}",
            )
        # After every labelled line, so the legend includes the input-lmax line.
        _ = a.legend(fontsize=8, ncol=2)

    if representation == "both":
        _ = axes[0].set_ylabel(r"$C_\ell$")
        _ = axes[0].set_title(r"Angular Power Spectrum $C_\ell$")
        _ = axes[-1].set_ylabel(r"$\ell(\ell+1)C_\ell/2\pi$")
        _ = axes[-1].set_title(r"$D_\ell$")
    elif representation == "c_ell":
        _ = axes[0].set_ylabel(r"$C_\ell$")
        _ = axes[0].set_title(r"Angular Power Spectrum $C_\ell$")
    else:
        _ = axes[0].set_ylabel(r"$\ell(\ell+1)C_\ell/2\pi$")
        _ = axes[0].set_title(r"$D_\ell$")

    _ = fig.suptitle(
        title if title is not None else auto_title(sky, "Angular power spectrum"),
        fontsize=14,
        y=1.02,
    )
    plt.subplots_adjust(left=0.08, right=0.98, top=0.88, bottom=0.14, wspace=0.25)
    return fig


def plot_cross_frequency_cell(
    sky: SkyModel,
    ref_frequency: float | None = None,
    target_frequencies: list[float] | np.ndarray | None = None,
    separations: list[int] | None = None,
    lmax: int | None = None,
    remove_monopole: bool = True,
    stokes: str = "I",
    figsize: tuple[float, float] = (10, 5),
    title: str | None = None,
) -> Figure:
    """Cross-power spectrum ``C_ell(nu_ref, nu_target)`` vs target frequency."""
    from radiosim.core.sky.diagnostics.analysis import (
        compute_angular_power_spectrum,
        compute_cross_cell,
    )

    healpix = require_healpix_payload(sky)
    freq_arr = sky.healpix.frequencies if sky.healpix else None
    if freq_arr is None or len(freq_arr) < 2:
        raise ValueError(
            "cross_frequency_cell requires at least 2 observation frequencies."
        )

    import matplotlib.pyplot as plt

    ref_freq = (
        resolve_plot_frequency(sky, ref_frequency)
        if ref_frequency is not None
        else float(freq_arr[0])
    )
    ref_idx = healpix.resolve_frequency_index(ref_freq)
    ref_map, _ = get_stokes_map(sky, stokes, ref_freq)
    if ref_map is None:
        raise ValueError(f"Stokes {stokes} not available for reference frequency.")

    if target_frequencies is None:
        if separations is None:
            separations = [1, 5, 10, 20, 40]
        targets: list[float] = []
        for sep in separations:
            j = ref_idx + sep
            if 0 <= j < len(freq_arr):
                targets.append(float(freq_arr[j]))
    else:
        targets = [float(f) for f in target_frequencies]

    fig, ax = plt.subplots(figsize=figsize)

    cl_auto = compute_angular_power_spectrum(
        ref_map,
        lmax=lmax,
        remove_monopole=remove_monopole,
    )
    ell = np.arange(len(cl_auto))
    _ = ax.loglog(
        ell[2:],
        cl_auto[2:],
        "k-",
        lw=2,
        label=f"Auto: {freq_label(ref_freq)}",
    )

    for f_target in targets:
        m_target, _ = get_stokes_map(sky, stokes, f_target)
        if m_target is None:
            continue
        cl_cross = compute_cross_cell(
            ref_map,
            m_target,
            lmax=lmax,
            remove_monopole=remove_monopole,
        )
        df_mhz = (f_target - ref_freq) / 1e6
        _ = ax.loglog(
            ell[2:],
            np.abs(cl_cross[2:]),
            alpha=0.7,
            label=f"Cross: $\\Delta\\nu$={df_mhz:+.2f} MHz",
        )

    _ = ax.set_xlabel(r"Multipole $\ell$")
    _ = ax.set_ylabel(r"$|C_\ell|$")
    ax.grid(True, alpha=0.3)
    _ = ax.legend(fontsize=8)
    _ = ax.set_title(
        title
        if title is not None
        else auto_title(sky, "Cross-frequency angular power spectrum")
    )
    plt.subplots_adjust(left=0.1, right=0.97, top=0.92, bottom=0.12)
    return fig


def plot_multipole_bands(
    sky: SkyModel,
    frequency: float | None = None,
    bands: list[tuple[int, int]] | None = None,
    lmax: int | None = None,
    ncols: int = 4,
    cmap: str = "RdBu_r",
    stokes: str = "I",
    figsize: tuple[float, float] | None = None,
    title: str | None = None,
) -> Figure:
    """Decompose a HEALPix map into ell bands and show each as a panel."""
    from radiosim.core.sky.diagnostics.analysis import filter_ell_band

    validate_plot_mode(sky, "healpix")
    freq = resolve_plot_frequency(sky, frequency)
    sky_map, _ = get_stokes_map(sky, stokes, freq)
    if sky_map is None:
        raise ValueError(f"Stokes {stokes} not available.")

    import matplotlib.pyplot as plt

    # healpy ships no type information.
    hp: Any = import_module("healpy")

    nside = int(hp.npix2nside(len(sky_map)))
    if lmax is None:
        lmax = 3 * nside - 1

    if bands is None:
        default_bands = [
            (2, 10),
            (10, 30),
            (30, 60),
            (60, 120),
            (120, 200),
            (200, 350),
            (350, 500),
        ]
        if lmax > 500:
            default_bands.append((500, min(lmax, 767)))
        bands = default_bands

    n_panels = len(bands)
    nrows = int(np.ceil(n_panels / ncols))
    if figsize is None:
        figsize = (5.0 * ncols, 3.0 * nrows)

    fig = plt.figure(figsize=figsize)

    for i, (ell_lo, ell_hi) in enumerate(bands):
        filtered = filter_ell_band(
            sky_map,
            int(ell_lo),
            int(ell_hi),
            lmax=lmax,
        )
        ell_center = 0.5 * (ell_lo + ell_hi)
        theta_deg = 180.0 / max(ell_center, 1.0)
        vmax = float(np.percentile(np.abs(filtered), 99)) or 1.0
        healpy_view(
            filtered,
            sky=sky,
            projection="mollweide",
            fig=fig.number,
            sub=(nrows, ncols, i + 1),
            title=(
                rf"$\ell = {ell_lo}$–${ell_hi}$   "
                rf"($\theta \sim$ {theta_deg:.1f}°)"
            ),
            cmap=cmap,
            min=-vmax,
            max=vmax,
            notext=True,
        )

    _ = fig.suptitle(
        title
        if title is not None
        else auto_title(sky, f"Multipole-band decomposition — Stokes {stokes}", freq),
        fontsize=14,
        y=1.00,
    )
    plt.subplots_adjust(hspace=0.3, wspace=0.1)
    return fig


def plot_frequency_correlation(
    sky: SkyModel,
    pixel_stride: int = 1,
    center_maps: bool = True,
    show_decorrelation: bool = True,
    stokes: str = "I",
    figsize: tuple[float, float] = (14, 5),
    title: str | None = None,
) -> Figure:
    """Cross-frequency Pearson correlation matrix plus decorrelation curve."""
    from radiosim.core.sky.diagnostics.analysis import compute_frequency_correlation

    validate_plot_mode(sky, "healpix")
    if sky.healpix is None or len(sky.healpix.frequencies) < 2:
        raise ValueError(
            "frequency_correlation requires at least 2 observation frequencies."
        )
    if pixel_stride < 1:
        raise ValueError(f"pixel_stride must be >= 1, got {pixel_stride}")

    import matplotlib.pyplot as plt

    freqs_mhz = np.asarray(sky.healpix.frequencies) / 1e6
    maps = get_stokes_cube(sky, stokes)
    cube = maps[:, ::pixel_stride]
    corr = compute_frequency_correlation(cube, center=center_maps)

    if show_decorrelation:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    else:
        fig, ax1 = plt.subplots(1, 1, figsize=(figsize[0] / 2, figsize[1]))
        ax2 = None

    im = ax1.imshow(
        corr,
        aspect="auto",
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
        extent=(freqs_mhz[0], freqs_mhz[-1], freqs_mhz[-1], freqs_mhz[0]),
    )
    _ = fig.colorbar(im, ax=ax1, label="Pearson r")
    _ = ax1.set_xlabel("Frequency [MHz]")
    _ = ax1.set_ylabel("Frequency [MHz]")
    _ = ax1.set_title(f"Cross-frequency correlation (Stokes {stokes})")

    if ax2 is not None:
        n = len(freqs_mhz)
        dfreq = float(np.diff(freqs_mhz).mean())
        max_lag = n // 2
        lag_mhz = np.arange(max_lag) * dfreq
        corr_vs_lag = np.array(
            [float(np.nanmean(np.diag(corr, k=lag))) for lag in range(max_lag)]
        )
        ax2.plot(lag_mhz, corr_vs_lag, "o-", markersize=3)
        ax2.axhline(0, color="k", ls="--", alpha=0.3)
        ax2.axhline(
            1.0 / np.e,
            color="r",
            ls=":",
            alpha=0.6,
            label="$1/e$",
        )
        ax2.set_xlabel("Frequency separation [MHz]")
        ax2.set_ylabel("Mean correlation")
        ax2.set_title("Decorrelation with frequency lag")
        ax2.grid(True, alpha=0.3)
        ax2.legend(fontsize=9)

        below = corr_vs_lag < (1.0 / np.e)
        if below.any():
            idx = int(np.argmax(below))
            if idx > 0:
                ax2.axvline(
                    lag_mhz[idx],
                    color="r",
                    ls=":",
                    alpha=0.6,
                )

    _ = fig.suptitle(
        title
        if title is not None
        else auto_title(sky, f"Frequency correlation — Stokes {stokes}"),
        fontsize=14,
        y=1.02,
    )
    plt.subplots_adjust(left=0.07, right=0.98, top=0.88, bottom=0.14, wspace=0.30)
    return fig


def plot_delay_spectrum(
    sky: SkyModel,
    window: str = "blackmanharris",
    show_kparallel: bool = True,
    cosmology: Any | None = None,
    remove_mean: bool = True,
    pixel_stride: int = 1,
    stokes: str = "I",
    figsize: tuple[float, float] | None = None,
    title: str | None = None,
) -> Figure:
    """Line-of-sight delay spectrum and optional ``P(k_parallel)``."""
    from radiosim.core.sky.diagnostics.analysis import (
        F_21_HZ,
        compute_delay_spectrum,
        compute_kparallel,
    )

    validate_plot_mode(sky, "healpix")
    if sky.healpix is None or len(sky.healpix.frequencies) < 4:
        raise ValueError("delay_spectrum requires at least 4 observation frequencies.")

    import matplotlib.pyplot as plt

    freqs_hz = np.asarray(sky.healpix.frequencies)
    maps = get_stokes_cube(sky, stokes)
    cube = maps[:, ::pixel_stride]

    tau_s, delay_ps = compute_delay_spectrum(
        cube,
        freqs_hz,
        window=window,
        remove_mean=remove_mean,
    )
    tau_ns = tau_s * 1e9

    if figsize is None:
        figsize = (16, 5) if show_kparallel else (9, 5)

    if show_kparallel:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    else:
        fig, ax1 = plt.subplots(1, 1, figsize=figsize)
        ax2 = None

    _ = ax1.semilogy(tau_ns, delay_ps, "b-", alpha=0.85)
    _ = ax1.set_xlabel(r"Delay $\tau$ [ns]")
    _ = ax1.set_ylabel("Delay power")
    _ = ax1.set_title(f"Delay spectrum — window: {window}")
    _ = ax1.grid(True, alpha=0.3)

    if ax2 is not None:
        z_center = F_21_HZ / freqs_hz.mean() - 1.0
        k_par = compute_kparallel(np.abs(tau_s), z_center, cosmology=cosmology)
        pos = tau_s > 0
        ax2.loglog(k_par[pos], delay_ps[pos], "b-", alpha=0.85)
        ax2.set_xlabel(r"$k_\parallel$ [Mpc$^{-1}$]")
        ax2.set_ylabel(r"$P(k_\parallel)$")
        ax2.set_title(f"Line-of-sight power spectrum (z={z_center:.2f})")
        ax2.grid(True, alpha=0.3)

    _ = fig.suptitle(
        title
        if title is not None
        else auto_title(sky, f"Delay spectrum — Stokes {stokes}"),
        fontsize=14,
        y=1.02,
    )
    plt.subplots_adjust(left=0.08, right=0.98, top=0.88, bottom=0.14, wspace=0.25)
    return fig
