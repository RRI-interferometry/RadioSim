"""Shared plotting helpers for sky-model visualization.

Module-level helpers (no class hierarchy). Each function takes the
:class:`~radiosim.core.sky.SkyModel` it operates on as its first
argument; the previous ``_SkyPlotterBase`` mixin and its
construction-time ``self._sky`` binding have been removed.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from matplotlib.figure import Figure

    from radiosim.core.sky.containers.healpix import HealpixData
    from radiosim.core.sky.containers.model import SkyModel
    from radiosim.core.sky.containers.point import PointSourceData


COLORBAR_LABELS = {
    "flux": "Flux density (Jy)",
    "flux_log": "log$_{10}$(Flux density / Jy)",
    "spectral_index": "Spectral index",
    "stokes_q": "Stokes Q (Jy)",
    "stokes_u": "Stokes U (Jy)",
    "stokes_v": "Stokes V (Jy)",
    "tb": "T$_b$ (K)",
    "tb_log": "log$_{10}$(T$_b$ / K)",
}

_HEALPY_PROJECTIONS = {
    "mollweide": "mollview",
    "cartesian": "cartview",
    "gnomonic": "gnomview",
    "orthographic": "orthview",
}

_MPL_PROJECTIONS = {"mollweide", "aitoff", "hammer", "cartesian"}

_COORD_LABELS = {
    None: ("RA", "Dec"),
    "C": ("RA", "Dec"),
    "G": ("Galactic $l$", "Galactic $b$"),
    "E": ("Ecliptic lon", "Ecliptic lat"),
}


def freq_label(freq_hz: float) -> str:
    """Format a frequency in Hz for display."""
    if freq_hz >= 1e9:
        return f"{freq_hz / 1e9:.1f} GHz"
    return f"{freq_hz / 1e6:.1f} MHz"


def auto_title(sky: SkyModel, suffix: str, frequency: float | None = None) -> str:
    """Build a plot title from model metadata."""
    parts: list[str] = []
    if sky.model_name:
        parts.append(sky.model_name.upper().replace("_", " "))
    if frequency is not None:
        parts.append(freq_label(frequency))
    if sky.healpix is not None:
        parts.append(f"nside={sky.healpix.nside}")
    meta = " — ".join(parts) if parts else "Sky Model"
    return f"{meta} — {suffix}"


def _missing_point_payload(sky: SkyModel) -> ValueError:
    return ValueError(
        f"Plot requires point-source data, but this SkyModel "
        f"(model='{sky.model_name}') has no point payload. "
        "Load a point-source catalog or use "
        "radiosim.core.sky.materialize_point_sources_model("
        "sky, ..., lossy=True) first."
    )


def _missing_healpix_payload(sky: SkyModel) -> ValueError:
    return ValueError(
        f"Plot requires HEALPix maps, but this SkyModel "
        f"(model='{sky.model_name}') has no HEALPix payload. "
        "Load a diffuse model or materialize a HEALPix payload first."
    )


def validate_plot_mode(sky: SkyModel, required: str) -> None:
    """Raise ValueError if the model lacks the required data."""
    if required == "point_sources":
        if not sky.has_point_sources:
            raise _missing_point_payload(sky)
    elif required == "healpix":
        if sky.healpix is None:
            raise _missing_healpix_payload(sky)


def require_point_payload(sky: SkyModel) -> PointSourceData:
    """Return the non-empty point payload; raise as ``validate_plot_mode`` does.

    ``sky.has_point_sources`` is exactly ``point is not None and not
    point.is_empty``, so this refuses the same models with the same message.
    """
    point = sky.point
    if point is None or point.is_empty:
        raise _missing_point_payload(sky)
    return point


def require_healpix_payload(sky: SkyModel) -> HealpixData:
    """Return the HEALPix payload; raise as ``validate_plot_mode`` does."""
    healpix = sky.healpix
    if healpix is None:
        raise _missing_healpix_payload(sky)
    return healpix


def resolve_plot_frequency(sky: SkyModel, frequency: float | None) -> float:
    """Pick the best frequency for plotting from what is available."""
    if frequency is not None:
        return float(frequency)
    if sky.reference_frequency is not None:
        return float(sky.reference_frequency)
    if sky.healpix is not None and len(sky.healpix.frequencies) > 0:
        return float(sky.healpix.frequencies[0])
    raise ValueError("No frequency specified and none available in the model.")


def get_color_data(sky: SkyModel, color_by: str) -> tuple[np.ndarray, str]:
    """Return point-source color values and colorbar label."""
    mapping = {
        "flux": (
            sky.point.flux if sky.point is not None else None,
            COLORBAR_LABELS["flux"],
        ),
        "spectral_index": (
            sky.point.spectral_index if sky.point is not None else None,
            COLORBAR_LABELS["spectral_index"],
        ),
        "stokes_q": (
            sky.point.stokes_q if sky.point is not None else None,
            COLORBAR_LABELS["stokes_q"],
        ),
        "stokes_u": (
            sky.point.stokes_u if sky.point is not None else None,
            COLORBAR_LABELS["stokes_u"],
        ),
        "stokes_v": (
            sky.point.stokes_v if sky.point is not None else None,
            COLORBAR_LABELS["stokes_v"],
        ),
    }
    if color_by not in mapping:
        raise ValueError(
            f"Unknown color_by='{color_by}'. Choose from: {list(mapping.keys())}"
        )
    values, label = mapping[color_by]
    if values is None:
        raise ValueError(
            f"color_by='{color_by}' requested but the data is not available "
            f"in this SkyModel."
        )
    return values, label


def rotate_coords(
    ra_rad: np.ndarray,
    dec_rad: np.ndarray,
    coord: str | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate point-source coordinates from Equatorial to another frame."""
    if coord is None or coord == "C":
        lon = ra_rad.copy()
        lon[lon > np.pi] -= 2 * np.pi
        return lon, dec_rad

    # healpy ships no type information.
    rotator_module: Any = import_module("healpy.rotator")
    rotator = rotator_module.Rotator(coord=["C", coord])
    theta = np.pi / 2 - dec_rad
    theta_rot, phi_rot = rotator(theta, ra_rad)
    lat = np.pi / 2 - theta_rot
    lon = phi_rot.copy()
    lon[lon > np.pi] -= 2 * np.pi
    return lon, lat


_HEALPY_FRAME_LETTERS = {"icrs": "C", "galactic": "G"}


def _healpy_coord(map_frame: str, coord: str | list[str] | None) -> str | list[str]:
    """Return healpy's ``coord`` for a map stored in ``map_frame``.

    healpy reads a single letter as "the map is in this frame and is shown in
    it" and ``[map, display]`` as a rotation.  The map's own frame is always
    the first letter, so a requested display frame is a rotation, never a
    relabelling, and the axes declare their frame (which
    :func:`radiosim.core.observability.draw_observability_overlay` needs).
    """
    native = _HEALPY_FRAME_LETTERS.get(map_frame)
    if native is None:
        raise ValueError(
            f"HEALPix maps in frame {map_frame!r} cannot be plotted; "
            "the plotters read 'icrs' and 'galactic'."
        )
    if coord is None:
        return native
    if isinstance(coord, str):
        return native if coord == native else [native, coord]
    letters = list(coord)
    if len(letters) != 2 or letters[0] != native:
        raise ValueError(
            f"coord={coord!r} must be one display frame letter or "
            f"[{native!r}, display frame]: this map is stored in {map_frame}."
        )
    return letters


def healpy_view(
    map_data: np.ndarray,
    *,
    sky: SkyModel,
    projection: str = "mollweide",
    coord: str | list[str] | None = None,
    rot: tuple[float, ...] | None = None,
    **kwargs: Any,
) -> None:
    """Dispatch to the appropriate healpy view function.

    ``sky`` is the model the map comes from; its HEALPix ``coordinate_frame``
    is the frame the map is stored in, and ``coord`` is the display frame
    (see :func:`_healpy_coord`).
    """
    # healpy ships no type information.
    hp: Any = import_module("healpy")

    if sky.healpix is None:
        raise ValueError("A HEALPix view needs a SkyModel with a HEALPix payload.")
    map_frame = sky.healpix.coordinate_frame

    func_name = _HEALPY_PROJECTIONS.get(projection)
    if func_name is None:
        raise ValueError(
            f"Unknown projection='{projection}'. "
            f"Choose from: {list(_HEALPY_PROJECTIONS.keys())}"
        )
    view_func = getattr(hp, func_name)
    view_func(map_data, coord=_healpy_coord(map_frame, coord), rot=rot, **kwargs)


def ring_ordered(healpix: object, values: np.ndarray) -> np.ndarray:
    """Return ``values`` (last axis = pixels) in RING order.

    healpy's views and ``anafast``/``map2alm`` read a map as RING unless told
    otherwise, so every map the plotters hand on is RING whatever the
    payload's own ``ordering``.
    """
    data = np.asarray(values)
    if not getattr(healpix, "is_nested", False):
        return data
    hp: Any = import_module("healpy")
    return np.asarray(hp.reorder(data, n2r=True), dtype=data.dtype)


def get_stokes_map(
    sky: SkyModel,
    stokes: str,
    frequency: float,
) -> tuple[np.ndarray | None, str]:
    """Retrieve a single Stokes map, in RING order, and its label."""
    healpix = sky.healpix
    if healpix is not None:
        healpix = healpix.require_dense("plotter")

    if stokes == "I":
        if healpix is None:
            return None, "Stokes I"
        idx = healpix.resolve_frequency_index(frequency)
        return ring_ordered(healpix, healpix.maps[idx]), "Stokes I"
    if healpix is None:
        return None, f"Stokes {stokes}"

    maps_attr = {
        "Q": healpix.q_maps,
        "U": healpix.u_maps,
        "V": healpix.v_maps,
    }
    if stokes not in maps_attr:
        raise ValueError(f"Unknown stokes='{stokes}'. Choose from 'I', 'Q', 'U', 'V'.")
    stokes_maps = maps_attr[stokes]
    if stokes_maps is None:
        return None, f"Stokes {stokes}"

    idx = healpix.resolve_frequency_index(frequency)
    if idx < len(stokes_maps):
        return ring_ordered(healpix, stokes_maps[idx]), f"Stokes {stokes}"
    return None, f"Stokes {stokes}"


def get_stokes_cube(sky: SkyModel, stokes: str) -> np.ndarray:
    """Return the full ``(n_freq, npix)`` cube for a Stokes parameter, RING order."""
    if sky.healpix is None:
        cube = None
    elif stokes == "I":
        cube = sky.healpix.maps
    else:
        maps_attr = {
            "Q": sky.healpix.q_maps,
            "U": sky.healpix.u_maps,
            "V": sky.healpix.v_maps,
        }
        if stokes not in maps_attr:
            raise ValueError(
                f"Unknown stokes='{stokes}'. Choose from 'I', 'Q', 'U', 'V'."
            )
        cube = maps_attr[stokes]
    if cube is None:
        raise ValueError(f"Stokes {stokes} cube is not available for this SkyModel.")
    return ring_ordered(sky.healpix, np.asarray(cube))


def scatter_sky(
    lon: np.ndarray,
    lat: np.ndarray,
    values: np.ndarray,
    cbar_label: str,
    *,
    cmap: str = "inferno",
    marker_size: float = 0.1,
    alpha: float = 0.3,
    vmin: float | None = None,
    vmax: float | None = None,
    projection: str = "mollweide",
    coord: str | None = None,
    title: str = "",
    figsize: tuple[float, float] = (14, 7),
) -> Figure:
    """Shared scatter plot on a sky projection."""
    import matplotlib.pyplot as plt

    if projection not in _MPL_PROJECTIONS:
        raise ValueError(
            f"Unknown projection='{projection}'. "
            f"Choose from: {sorted(_MPL_PROJECTIONS)}"
        )

    if projection == "cartesian":
        fig, ax = plt.subplots(figsize=figsize)
        lon_deg = np.degrees(lon)
        lat_deg = np.degrees(lat)
        sc = ax.scatter(
            lon_deg,
            lat_deg,
            c=values,
            s=marker_size,
            alpha=alpha,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            rasterized=True,
        )
        ax.invert_xaxis()
        ax.set_aspect("equal")
    else:
        fig, ax = plt.subplots(figsize=figsize, subplot_kw={"projection": projection})
        sc = ax.scatter(
            lon,
            lat,
            c=values,
            s=marker_size,
            alpha=alpha,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            rasterized=True,
        )
    _ = fig.colorbar(sc, ax=ax, label=cbar_label, shrink=0.6)
    ax.grid(True, alpha=0.3)
    xlabel, ylabel = _COORD_LABELS.get(coord, ("RA", "Dec"))
    _ = ax.set_xlabel(xlabel + " [deg]" if projection == "cartesian" else xlabel)
    _ = ax.set_ylabel(ylabel + " [deg]" if projection == "cartesian" else ylabel)
    _ = ax.set_title(title)
    return fig
