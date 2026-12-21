"""Bright-source subtraction operations.

Remazeilles-style Gaussian fitting and inpainting helpers live here so the
general operations module stays focused on representation conversion and
small SkyModel transformations.
"""

from __future__ import annotations

import concurrent.futures
import functools
import logging
import math
import os
from dataclasses import dataclass
from importlib import import_module
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from ..containers import (
    InpaintMethod,
    InpaintSettings,
    SourceSubtractionReport,
    SourceSubtractionStatus,
    SubtractionGateMode,
    UnremovedSource,
)
from ..containers.constants import (
    brightness_temp_to_flux_density,
    flux_density_to_brightness_temp,
    require_planck_temperatures,
)
from ..containers.spectral import per_source_reference_frequencies
from ..support.backend_helpers import working_float_dtype
from ..support.frequencies import FREQUENCY_MATCH_TOLERANCE_HZ, match_channel_index
from ..support.healpix_geometry import gnomonic_rotate, pixel_solid_angle
from ..support.healpy import lazy_healpy as hp
from ..support.point_flux import point_stokes_at_frequency
from .inpainting import (
    DEFAULT_HARMONIC_MAX_ITERATIONS,
    DEFAULT_HARMONIC_RTOL,
    InpaintError,
    fill_from_values,
    fill_harmonic,
    fill_minimum_curvature,
    minimum_curvature_surface,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from ..containers.model import SkyModel

logger = logging.getLogger(__name__)


# =============================================================================
# Bright-source subtraction (Remazeilles 2015 style)
# =============================================================================

# Auto-detection uses a permissive peak-pixel threshold of
# ``detection_peak_fraction × flux_limit_jy`` so that resolved sources whose
# brightest pixel holds only a fraction of their integrated flux still enter
# the candidate list; the integrated fitted flux is then compared to the full
# threshold before subtraction.  0.2 mirrors the Remazeilles 2015 §3 setup.
_DEFAULT_DETECTION_PEAK_FRACTION: float = 0.2

# Cost-warning threshold: subtract_bright_sources runs one
# scipy.optimize.curve_fit per candidate × per channel.  At ~5 ms / fit
# this caps the warned regime to ≲ 5 s worth of fitting; users hitting
# thousands of fits get a heads-up so they can cap with ``max_sources``.
_SUBTRACT_FIT_COUNT_WARN_THRESHOLD: int = 1000

# FWHM = 2·sqrt(2·ln 2)·σ for a Gaussian. Sets the fit's starting width and its
# width bounds.
_GAUSSIAN_FWHM_TO_SIGMA: float = 2.0 * math.sqrt(2.0 * math.log(2.0))

# Upper bound on the fitted σ, in units of the starting σ (one pixel FWHM), so
# FWHM 5 pixels.
_FIT_SIGMA_MAX_FACTOR: float = 5.0

# A fitted σ within this relative distance of its upper bound is "on the bound":
# the source may be wider than the fit; a detected candidate on the bound that is
# not counted removed is reported as ``width_at_bound``. Measured on one circular Gaussian on a 5 K background at six
# positions: fits of FWHM 5.5 to 12 pixels that ended on the bound sat within
# 8.5e-10 of it (578 fits, NSIDE 16, 32 and 64, the former ``precise`` preset); free fits of FWHM
# exactly 5 pixels ended 7.3e-3 to 9.5e-3 below it at NSIDE 16, 1.9e-3 to 2.5e-3
# at NSIDE 32 and 4.8e-4 to 6.3e-4 at NSIDE 64 (480 fits, 15 to 3000 Jy, both
# presets).
_FIT_WIDTH_AT_BOUND_RTOL: float = 1e-6

# How far past the fitted centre the Gaussian's flux outside the fitting patch
# is summed, in units of its major-axis σ (a 2-D Gaussian holds 1.5e-8 of its
# flux beyond 6σ), and the cap on that radius (tangent-plane coordinates need
# every pixel well within 90° of the patch centre).
_OUTSIDE_FLUX_SIGMA: float = 6.0
_OUTSIDE_FLUX_MAX_RADIUS_RAD: float = math.pi / 3.0

# A patch with fewer pixels than this is not fitted.
_MIN_PATCH_PIXELS: int = 8

# Function evaluations allowed to a fit, per candidate fitted. Candidates whose
# patches overlap are fitted together; their parameters differ in scale by many
# orders (radians against Jy), so that solve scales them by the Jacobian.
_FIT_MAX_EVALUATIONS: int = 2000


def _detect_local_maxima_above(
    flux_per_pixel_jy: np.ndarray,
    nside: int,
    flux_limit_jy: float,
    *,
    nest: bool = False,
) -> np.ndarray:
    """Return one HEALPix pixel per local maximum above ``flux_limit_jy``.

    A local maximum is a connected set of equal-valued pixels -- usually a
    single pixel -- whose every other existing neighbour (as returned by
    :func:`healpy.get_all_neighbours`; ``-1`` marks a missing one) is strictly
    fainter. It is reported by its lowest pixel index. A set with no fainter
    neighbour at all, such as a constant map, is not a maximum. Neighbouring
    NaN pixels disqualify it.
    """
    candidates = np.flatnonzero(flux_per_pixel_jy > flux_limit_jy)
    if candidates.size == 0:
        return candidates

    neighbours = hp.get_all_neighbours(nside, candidates, nest=nest)  # shape (8, N)
    exists = neighbours >= 0
    neighbour_flux = flux_per_pixel_jy[np.where(exists, neighbours, 0)]
    centre_flux = flux_per_pixel_jy[candidates][np.newaxis, :]
    has_brighter = np.any(exists & ~(neighbour_flux <= centre_flux), axis=0)
    has_fainter = np.any(exists & (neighbour_flux < centre_flux), axis=0)
    equal = exists & (neighbour_flux == centre_flux)
    if not np.any(equal):
        return candidates[~has_brighter & has_fainter]

    # Label each group of equal-valued neighbours by its lowest member; every
    # member is itself a candidate, and the edges run both ways.
    edge_from = np.nonzero(equal)[1]
    edge_to = np.searchsorted(candidates, neighbours[equal])
    group = np.arange(candidates.size)
    while True:
        lower = group.copy()
        np.minimum.at(lower, edge_from, group[edge_to])
        lower = lower[lower]
        if np.array_equal(lower, group):
            break
        group = lower
    group_brighter = np.zeros(candidates.size, dtype=bool)
    group_fainter = np.zeros(candidates.size, dtype=bool)
    np.logical_or.at(group_brighter, group, has_brighter)
    np.logical_or.at(group_fainter, group, has_fainter)
    is_first = group == np.arange(candidates.size)
    return candidates[is_first & ~group_brighter & group_fainter]


def _gnomonic_patch_coords(
    center_pix: int,
    patch_pix: np.ndarray,
    nside: int,
    *,
    nest: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Gnomonic (tangent-plane) ``(x, y)`` coordinates in radians for each
    pixel in ``patch_pix`` relative to the tangent point at ``center_pix``.
    """
    theta0, phi0 = hp.pix2ang(nside, center_pix, nest=nest)
    theta, phi = hp.pix2ang(nside, patch_pix, nest=nest)
    return gnomonic_rotate(phi, np.pi / 2.0 - theta, phi0, np.pi / 2.0 - theta0)


def _fit_elliptical_gaussian(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    sigma_init_rad: float,
) -> tuple[np.ndarray, bool]:
    """Fit an elliptical 2-D Gaussian + planar baseline to a tangent-plane patch.

    Model::

        x' =  (x - x0) cos(pa) + (y - y0) sin(pa)
        y' = -(x - x0) sin(pa) + (y - y0) cos(pa)
        f(x, y) = A · exp(-½ · (x'²/σ_M² + y'²/σ_m²))
                  + bx·x + by·y + c

    Matches the elliptical-Gaussian morphology used in Remazeilles,
    Dickinson & Banday (2015) §3.  σ_M / σ_m are the major/minor 1-σ
    widths; ``pa`` is the position angle of the major axis from the +x
    axis (radians, wrapped into ``[-π/2, π/2]`` by symmetry).

    Returns
    -------
    params : np.ndarray
        ``[A, x0, y0, sigma_major, sigma_minor, pa_rad, bx, by, c]``.
    ok : bool
        ``False`` when the fit failed or produced non-physical values.
    """
    curve_fit: Any = import_module("scipy.optimize").curve_fit

    def _model(
        xy: tuple[np.ndarray, np.ndarray],
        amp: float,
        x0: float,
        y0: float,
        sigma_M: float,
        sigma_m: float,
        pa: float,
        bx: float,
        by: float,
        c: float,
    ) -> np.ndarray:
        xx, yy = xy
        cos_pa = np.cos(pa)
        sin_pa = np.sin(pa)
        xr = (xx - x0) * cos_pa + (yy - y0) * sin_pa
        yr = -(xx - x0) * sin_pa + (yy - y0) * cos_pa
        return (
            amp * np.exp(-0.5 * (xr**2 / sigma_M**2 + yr**2 / sigma_m**2))
            + bx * xx
            + by * yy
            + c
        )

    peak_idx = int(np.argmax(z))
    amp_init = float(z[peak_idx] - np.median(z))
    amp_init = amp_init if amp_init > 0 else float(z[peak_idx])
    p0 = [
        amp_init,
        float(x[peak_idx]),
        float(y[peak_idx]),
        float(sigma_init_rad),  # sigma_major
        float(sigma_init_rad),  # sigma_minor
        0.0,  # pa_rad
        0.0,
        0.0,
        float(np.median(z)),
    ]

    lower = [
        0.0,
        float(x.min()),
        float(y.min()),
        sigma_init_rad * 0.2,
        sigma_init_rad * 0.2,
        -np.pi / 2.0,
        -np.inf,
        -np.inf,
        -np.inf,
    ]
    upper = [
        np.inf,
        float(x.max()),
        float(y.max()),
        sigma_init_rad * _FIT_SIGMA_MAX_FACTOR,
        sigma_init_rad * _FIT_SIGMA_MAX_FACTOR,
        np.pi / 2.0,
        np.inf,
        np.inf,
        np.inf,
    ]

    try:
        popt, _ = curve_fit(
            _model,
            (x, y),
            z,
            p0=p0,
            bounds=(lower, upper),
            maxfev=1000,
        )
    except (RuntimeError, ValueError):
        return np.asarray(p0), False

    amp_fit = popt[0]
    sigma_M_fit = popt[3]
    sigma_m_fit = popt[4]
    sigma_min = min(sigma_M_fit, sigma_m_fit)
    # Reject degenerate fits (negative amp, or either axis collapsed below
    # the resolution floor that would imply an unresolved spike-on-noise).
    if amp_fit <= 0.0 or sigma_min <= sigma_init_rad * 0.25:
        return popt, False

    # Canonicalise so popt[3] is the major axis (larger σ) and popt[5] is
    # measured from that axis.  Without this, the fitter is free to swap
    # axes and shift the angle by π/2, which is fine for the model but
    # confusing for downstream consumers that read sigma_major directly.
    if sigma_m_fit > sigma_M_fit:
        popt[3], popt[4] = sigma_m_fit, sigma_M_fit
        pa_new = popt[5] + np.pi / 2.0
        # Re-wrap into [-π/2, π/2].
        pa_new = (pa_new + np.pi / 2.0) % np.pi - np.pi / 2.0
        popt[5] = pa_new
    return popt, True


def _evaluate_elliptical_gaussian(
    params: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
) -> np.ndarray:
    amp, x0, y0, sigma_M, sigma_m, pa, _bx, _by, _c = params
    cos_pa = np.cos(pa)
    sin_pa = np.sin(pa)
    xr = (x - x0) * cos_pa + (y - y0) * sin_pa
    yr = -(x - x0) * sin_pa + (y - y0) * cos_pa
    return amp * np.exp(-0.5 * (xr**2 / sigma_M**2 + yr**2 / sigma_m**2))


@dataclass(frozen=True)
class _MultifreqParamLayout:
    """Flat parameter-vector layout for the joint multi-frequency fit.

    The parameter vector is::

        [x0, y0, sigma_M, sigma_m, pa,
         A_0..A_{n-1}, bx_0..bx_{n-1}, by_0..by_{n-1}, c_0..c_{n-1}]

    Geometry (the leading five entries) is shared across channels; the
    amplitude and the planar-baseline coefficients are per-channel. Owning
    the offsets in one place removes the silent-wrong-fit footgun of a
    mismatched ``5 + k*n_freq`` at separate pack/unpack sites.
    """

    n_freq: int

    @property
    def n_params(self) -> int:
        return 5 + 4 * self.n_freq

    @property
    def amp(self) -> slice:
        return slice(5, 5 + self.n_freq)

    @property
    def bx(self) -> slice:
        return slice(5 + self.n_freq, 5 + 2 * self.n_freq)

    @property
    def by(self) -> slice:
        return slice(5 + 2 * self.n_freq, 5 + 3 * self.n_freq)

    @property
    def c(self) -> slice:
        return slice(5 + 3 * self.n_freq, 5 + 4 * self.n_freq)

    def baseline_rows(self, params: np.ndarray) -> np.ndarray:
        """``(n_freq, 3)`` array of ``[bx, by, c]`` per channel."""
        return np.column_stack([params[self.bx], params[self.by], params[self.c]])

    def to_fit_dict(self, params: np.ndarray) -> dict[str, np.ndarray | float]:
        """Assemble the canonical fit dict from a packed parameter vector."""
        return {
            "x0": float(params[0]),
            "y0": float(params[1]),
            "sigma_major": float(params[2]),
            "sigma_minor": float(params[3]),
            "pa": float(params[4]),
            "amplitudes": np.asarray(params[self.amp]).copy(),
            "baselines": self.baseline_rows(params),
        }


def _fit_multifreq_gaussian(
    x: np.ndarray,
    y: np.ndarray,
    z_per_channel: np.ndarray,
    sigma_init_rad: float,
) -> tuple[dict[str, np.ndarray | float], bool]:
    """Joint multi-frequency elliptical-Gaussian + planar-baseline fit.

    Geometry parameters ``(x0, y0, sigma_major, sigma_minor, pa)`` are
    shared across every channel; amplitude ``A_i`` and planar baseline
    ``(bx_i, by_i, c_i)`` are per-channel. For steep-spectrum sources
    σ and (x0, y0) move only weakly with frequency, so a single
    multi-frequency fit is more stable in low-SNR channels and ~``N_freq``×
    cheaper than running one per-channel ``curve_fit`` per candidate.

    Parameters
    ----------
    x, y : np.ndarray, shape (N,)
        Tangent-plane coordinates of every patch pixel (radians).
    z_per_channel : np.ndarray, shape (N_freq, N)
        Flux on the same patch pixels at each channel.
    sigma_init_rad : float
        Initial σ guess (single-pixel resolution scale, radians).

    Returns
    -------
    fit : dict
        Keys: ``"x0"``, ``"y0"``, ``"sigma_major"``, ``"sigma_minor"``,
        ``"pa"`` (scalars); ``"amplitudes"`` (shape ``(N_freq,)``);
        ``"baselines"`` (shape ``(N_freq, 3)``: ``[bx, by, c]`` per row).
        Always returned — populated with seed values if ``ok`` is False.
    ok : bool
        ``False`` when the joint fit failed or produced non-physical
        geometry.
    """
    least_squares: Any = import_module("scipy.optimize").least_squares

    z_per_channel = np.asarray(z_per_channel, dtype=np.float64)
    if z_per_channel.ndim != 2:
        raise ValueError(
            "_fit_multifreq_gaussian: z_per_channel must be (N_freq, N), "
            f"got shape {z_per_channel.shape}."
        )
    n_freq, n_pix = z_per_channel.shape
    if n_pix != x.size:
        raise ValueError(
            "_fit_multifreq_gaussian: patch pixel count mismatch: "
            f"x={x.size}, z_per_channel rows={n_pix}."
        )

    # Initialise geometry from the channel with the highest peak brightness —
    # Remazeilles 2015 §3 uses a one-channel seed in their bootstrap. Using
    # ``argmax`` of the per-channel maximum (rather than the peak-to-peak
    # range) seeds on the channel where the source itself is brightest, which
    # is the relevant quantity for the centroid guess.
    brightest_channel = int(np.argmax(z_per_channel.max(axis=1)))
    seed_z = z_per_channel[brightest_channel]
    peak_idx = int(np.argmax(seed_z))
    medians = np.median(z_per_channel, axis=1)
    amps_init = np.maximum(z_per_channel.max(axis=1) - medians, np.abs(medians) * 1e-3)
    x0_init = float(x[peak_idx])
    y0_init = float(y[peak_idx])

    layout = _MultifreqParamLayout(n_freq=n_freq)

    p0 = np.zeros(layout.n_params, dtype=np.float64)
    p0[0] = x0_init
    p0[1] = y0_init
    p0[2] = sigma_init_rad
    p0[3] = sigma_init_rad
    p0[4] = 0.0
    p0[layout.amp] = amps_init
    # bx, by start at 0; c starts at the per-channel median.
    p0[layout.c] = medians

    lower = np.full(layout.n_params, -np.inf)
    upper = np.full(layout.n_params, np.inf)
    lower[0] = float(x.min())
    upper[0] = float(x.max())
    lower[1] = float(y.min())
    upper[1] = float(y.max())
    lower[2] = sigma_init_rad * 0.2
    upper[2] = sigma_init_rad * _FIT_SIGMA_MAX_FACTOR
    lower[3] = sigma_init_rad * 0.2
    upper[3] = sigma_init_rad * _FIT_SIGMA_MAX_FACTOR
    lower[4] = -np.pi / 2.0
    upper[4] = np.pi / 2.0
    lower[layout.amp] = 0.0  # amplitudes non-negative

    # Cache geometry-dependent terms once per evaluation; per-channel work is O(N).
    def _residuals(params: np.ndarray) -> np.ndarray:
        x0, y0, sigma_M, sigma_m, pa = params[:5]
        amps = params[layout.amp]
        bxs = params[layout.bx]
        bys = params[layout.by]
        cs = params[layout.c]
        cos_pa = np.cos(pa)
        sin_pa = np.sin(pa)
        xr = (x - x0) * cos_pa + (y - y0) * sin_pa
        yr = -(x - x0) * sin_pa + (y - y0) * cos_pa
        gauss_shape = np.exp(-0.5 * (xr**2 / sigma_M**2 + yr**2 / sigma_m**2))
        # Vectorise across channels: model_per_channel = amps[:, None] * gauss + ...
        model = (
            amps[:, None] * gauss_shape[None, :]
            + bxs[:, None] * x[None, :]
            + bys[:, None] * y[None, :]
            + cs[:, None]
        )
        return (model - z_per_channel).ravel()

    seed_dict = layout.to_fit_dict(p0)

    try:
        result = least_squares(
            _residuals,
            p0,
            bounds=(lower, upper),
            max_nfev=_FIT_MAX_EVALUATIONS,
        )
    except (RuntimeError, ValueError):
        return seed_dict, False

    if not result.success:
        return seed_dict, False

    popt = result.x
    sigma_M_fit = float(popt[2])
    sigma_m_fit = float(popt[3])
    amps_fit = popt[layout.amp]

    # Reject geometry collapses below the resolution floor (matches the
    # single-channel fit's guard at sigma_min <= sigma_init * 0.25).
    if min(sigma_M_fit, sigma_m_fit) <= sigma_init_rad * 0.25:
        return seed_dict, False
    # At least one channel must have a positive integrated flux for the
    # fit to be useful.
    if not np.any(amps_fit > 0):
        return seed_dict, False

    fit = layout.to_fit_dict(popt)

    # Canonicalise so sigma_major is the larger axis (matches single-channel
    # fitter convention so downstream consumers can read sigma_major directly).
    if sigma_m_fit > sigma_M_fit:
        pa_fit = float(popt[4])
        fit["sigma_major"] = sigma_m_fit
        fit["sigma_minor"] = sigma_M_fit
        fit["pa"] = (pa_fit + np.pi / 2.0 + np.pi / 2.0) % np.pi - np.pi / 2.0

    return fit, True


def _multifreq_fit_to_channel_params(
    fit: dict[str, np.ndarray | float], channel_index: int
) -> np.ndarray:
    """Assemble the 9-vector channel-specific param array used by
    :func:`_evaluate_elliptical_gaussian` from a multi-freq fit dict.
    """
    amps = np.asarray(fit["amplitudes"])
    baselines = np.asarray(fit["baselines"])
    return np.asarray(
        [
            float(amps[channel_index]),
            float(fit["x0"]),
            float(fit["y0"]),
            float(fit["sigma_major"]),
            float(fit["sigma_minor"]),
            float(fit["pa"]),
            float(baselines[channel_index, 0]),
            float(baselines[channel_index, 1]),
            float(baselines[channel_index, 2]),
        ]
    )


def _catalog_map_angles(
    ra_rad: np.ndarray,
    dec_rad: np.ndarray,
    coordinate_frame: str,
) -> tuple[np.ndarray, np.ndarray]:
    """HEALPix ``(theta, phi)`` of ICRS catalogue directions in a map's frame.

    A point catalogue stores ICRS right ascension and declination; a
    HEALPix map's pixel angles are longitude and latitude in its
    ``coordinate_frame``. ICRS maps use the catalogue angles as stored (the
    arithmetic is unchanged from the frame-blind projection). Galactic maps
    take each direction through astropy's ICRS-to-Galactic transform, the
    same transform the point-to-HEALPix binning uses, which is a fixed
    rotation evaluated to float64 rounding. Any other frame raises instead of
    reading RA/Dec as that frame's longitude and latitude.
    """
    if coordinate_frame == "icrs":
        return np.pi / 2.0 - dec_rad, ra_rad
    if coordinate_frame == "galactic":
        SkyCoord: Any = import_module("astropy.coordinates").SkyCoord

        galactic = SkyCoord(ra=ra_rad, dec=dec_rad, unit="rad", frame="icrs").galactic
        if not isinstance(galactic, SkyCoord):  # astropy returns a SkyCoord
            raise TypeError(
                "subtract_bright_sources: astropy's ICRS-to-Galactic transform "
                f"returned {type(galactic).__name__}, not a SkyCoord."
            )
        lon_rad = np.asarray(galactic.l.rad, dtype=np.float64)
        lat_rad = np.asarray(galactic.b.rad, dtype=np.float64)
        return np.pi / 2.0 - lat_rad, lon_rad
    raise ValueError(
        "subtract_bright_sources: catalogue-guided subtraction has no "
        f"transform from the catalogue's ICRS positions to a HEALPix map in "
        f"coordinate_frame={coordinate_frame!r}; only 'icrs' and 'galactic' "
        "maps are supported. The catalogue sources would otherwise be searched "
        "for at the wrong positions."
    )


@dataclass(frozen=True)
class _SubtractionCandidates:
    """Where to attempt subtraction, and what the catalogue expects there.

    ``pixels`` are to be fitted; ``dropped_pixels`` were removed by the
    ``max_sources`` cap. The catalogue arrays are ``None`` for automatic
    detection. Otherwise they hold one row per pixel and one column per channel:
    whether the catalogue passes the gate there, and the summed flux density of
    the catalogue sources at or above the threshold.
    """

    pixels: np.ndarray
    dropped_pixels: np.ndarray
    catalog_gate: np.ndarray | None = None
    catalog_flux_jy: np.ndarray | None = None
    dropped_gate: np.ndarray | None = None
    dropped_flux_jy: np.ndarray | None = None

    @property
    def n_candidates(self) -> int:
        return int(self.pixels.size + self.dropped_pixels.size)


def _channel_flux_jy(
    sky: SkyModel, channel: int, *, at_map_precision: bool = True
) -> np.ndarray:
    """Return one channel's Stokes-I map in Jy per pixel.

    With ``at_map_precision`` (the default): float64, or the map's own dtype
    when it is wider (a ``float128`` ``healpix_maps`` precision), so the
    subtraction keeps the map's precision. Without it: float64 always, the map
    read as float64 first. Candidate detection and ranking use that form: a
    ``float128`` map whose structure lies below float64 resolution would
    otherwise give one local maximum per rounding-level ripple, and every one
    would be fitted.

    Uses the model's own convention, never a silent per-map fallback: under an
    explicit Planck convention a map with any ``T <= 0`` or non-finite pixel
    raises here.
    """
    healpix = sky.healpix
    assert healpix is not None  # checked by subtract_bright_sources
    work_dtype = (
        working_float_dtype(healpix.maps) if at_map_precision else np.dtype(np.float64)
    )
    return brightness_temp_to_flux_density(
        np.array(healpix.maps[channel], dtype=work_dtype, copy=True),
        frequency=float(healpix.frequencies[channel]),
        solid_angle=pixel_solid_angle(healpix.nside),
        method=sky.brightness_conversion.value,
        dtype=work_dtype,
    )


def _select_catalog_candidates(
    sky: SkyModel,
    catalog: SkyModel,
    *,
    reference_channel: int,
    flux_limit_jy: float,
    gate_mode: SubtractionGateMode,
    frequency_tolerance_hz: float,
    nest: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(pixels, gate, flux)`` of the catalogue sources to subtract.

    ``gate`` and ``flux`` have shape ``(n_pixel, n_channel)``. Every flux
    density comes from the source's declared spectrum
    (:func:`~..support.point_flux.point_stokes_at_frequency`).
    """
    healpix = sky.healpix
    point = catalog.point
    if point is None or point.is_empty:
        raise ValueError(
            "subtract_bright_sources: the supplied catalog has no point sources "
            + (
                "(it is HEALPix-only)"
                if point is None and catalog.healpix is not None
                else "(it is empty)"
            )
            + ". A catalogue that lists nothing gives no positions to subtract. "
            "Pass a point catalogue with sources, or catalog=None for automatic "
            "detection."
        )
    assert healpix is not None  # checked by subtract_bright_sources
    point.reject_ordinary_polynomial("catalog-guided bright-source subtraction")
    point.reject_fixed_polarization("catalog-guided bright-source subtraction")
    ref_freq = per_source_reference_frequencies(point)
    # float64, or the catalogue's own flux dtype when it is wider.
    flux_dtype = working_float_dtype(point.flux)
    flux = np.empty((point.n_sources, healpix.n_frequencies), dtype=flux_dtype)
    for channel, channel_hz in enumerate(healpix.frequencies):
        flux[:, channel] = point_stokes_at_frequency(
            point,
            float(channel_hz),
            ref_freq,
            tolerance_hz=frequency_tolerance_hz,
            label="subtract_bright_sources catalogue spectrum",
        )[0]

    above = flux >= flux_limit_jy
    if gate_mode is SubtractionGateMode.REFERENCE:
        above = np.repeat(above[:, [reference_channel]], flux.shape[1], axis=1)
    keep = np.any(above, axis=1)
    if not np.any(keep):
        empty = np.zeros((0, flux.shape[1]))
        return np.zeros(0, dtype=np.int64), empty.astype(bool), empty

    theta, phi = _catalog_map_angles(
        point.ra_rad[keep].astype(np.float64),
        point.dec_rad[keep].astype(np.float64),
        healpix.coordinate_frame,
    )
    pixels, owner = np.unique(
        hp.ang2pix(healpix.nside, theta, phi, nest=nest), return_inverse=True
    )
    gate = np.zeros((pixels.size, flux.shape[1]), dtype=bool)
    pixel_flux = np.zeros((pixels.size, flux.shape[1]), dtype=flux_dtype)
    np.logical_or.at(gate, owner, above[keep])
    np.add.at(pixel_flux, owner, np.where(above[keep], flux[keep], 0.0))
    return pixels, gate, pixel_flux


def _detect_candidates(
    sky: SkyModel,
    *,
    reference_channel: int,
    threshold_jy: float,
    gate_mode: SubtractionGateMode,
    nest: bool,
) -> np.ndarray:
    """Return the pixels of the local maxima to fit.

    ``reference`` looks at the threshold-frequency channel only. ``per_channel``
    looks at every channel, starting with that one; a maximum at, or adjacent
    to, one already found in an earlier channel is the same candidate, because
    one source's brightest pixel may move by a pixel between channels.
    """
    healpix = sky.healpix
    assert healpix is not None  # checked by subtract_bright_sources
    channels = [reference_channel]
    if gate_mode is SubtractionGateMode.PER_CHANNEL:
        channels += [c for c in range(healpix.n_frequencies) if c != reference_channel]
    covered = np.zeros(hp.nside2npix(healpix.nside), dtype=bool)
    found: list[np.ndarray] = []
    for channel in channels:
        maxima = _detect_local_maxima_above(
            _channel_flux_jy(sky, channel, at_map_precision=False),
            healpix.nside,
            threshold_jy,
            nest=nest,
        )
        fresh = maxima[~covered[maxima]]
        if fresh.size:
            around = hp.get_all_neighbours(healpix.nside, fresh, nest=nest)
            covered[fresh] = True
            covered[around[around >= 0]] = True
            found.append(fresh)
    if not found:
        return np.zeros(0, dtype=np.int64)
    return np.sort(np.concatenate(found))


def _select_subtraction_candidates(
    sky: SkyModel,
    *,
    reference_channel: int,
    flux_limit_jy: float,
    gate_mode: SubtractionGateMode,
    catalog: SkyModel | None,
    detection_peak_fraction: float,
    max_sources: int | None,
    frequency_tolerance_hz: float = FREQUENCY_MATCH_TOLERANCE_HZ,
    nest: bool = False,
) -> _SubtractionCandidates:
    """Pick the HEALPix pixel indices to attempt subtraction at.

    Two modes:

    * ``catalog`` supplied: evaluate each catalogue source's declared spectrum
      in the map's channels, keep those that pass the gate, transform their
      ICRS positions into the map's ``coordinate_frame``
      (:func:`_catalog_map_angles`), and project to pixel indices. A catalogue
      without point sources raises.
    * ``catalog is None``: call :func:`_detect_local_maxima_above` on the
      Jy/pixel map with a permissive peak threshold of
      ``detection_peak_fraction × flux_limit_jy``. The integrated-flux gate
      follows the fit.

    ``max_sources`` keeps the candidates with the brightest pixel in the
    reference channel and reports the others as dropped.
    """
    if sky.healpix is None:  # subtract_bright_sources rejects a point-only model
        raise ValueError(
            "_select_subtraction_candidates requires a HEALPix payload; got a "
            "point-only model."
        )
    gate: np.ndarray | None = None
    flux: np.ndarray | None = None
    if catalog is not None:
        pixels, gate, flux = _select_catalog_candidates(
            sky,
            catalog,
            reference_channel=reference_channel,
            flux_limit_jy=flux_limit_jy,
            gate_mode=gate_mode,
            frequency_tolerance_hz=frequency_tolerance_hz,
            nest=nest,
        )
    else:
        pixels = _detect_candidates(
            sky,
            reference_channel=reference_channel,
            threshold_jy=max(flux_limit_jy * float(detection_peak_fraction), 0.0),
            gate_mode=gate_mode,
            nest=nest,
        )

    if max_sources is None or pixels.size <= max_sources:
        return _SubtractionCandidates(
            pixels=pixels,
            dropped_pixels=np.zeros(0, dtype=np.int64),
            catalog_gate=gate,
            catalog_flux_jy=flux,
        )
    order = np.argsort(
        -_channel_flux_jy(sky, reference_channel, at_map_precision=False)[pixels]
    )
    kept, dropped = order[:max_sources], order[max_sources:]
    return _SubtractionCandidates(
        pixels=pixels[kept],
        dropped_pixels=pixels[dropped],
        catalog_gate=None if gate is None else gate[kept],
        catalog_flux_jy=None if flux is None else flux[kept],
        dropped_gate=None if gate is None else gate[dropped],
        dropped_flux_jy=None if flux is None else flux[dropped],
    )


@dataclass(frozen=True)
class _CandidateFit:
    """One candidate's Gaussian fit.

    ``patch`` is the candidate's own patch, fitted and later subtracted from;
    ``px`` and ``py`` are its tangent-plane coordinates about the candidate's
    centre pixel and ``fit`` the fitted geometry, amplitudes and baseline in
    that frame. ``background_jy``, shape ``(n_freq, patch.size)``, is the
    fitted planar background on ``patch`` (Jy/pixel). ``joint`` is true when the
    patch shares a pixel with another candidate's, so the candidate was fitted
    together with its group (:func:`_fit_candidate_group`).
    """

    patch: np.ndarray
    px: np.ndarray
    py: np.ndarray
    fit: dict[str, np.ndarray | float]
    background_jy: np.ndarray
    ok: bool
    joint: bool


def _candidate_patch(center: int, *, nside: int, patch_radius: float) -> np.ndarray:
    """The pixels within ``patch_radius`` of a candidate's centre pixel."""
    return hp.query_disc(nside, hp.pix2vec(nside, center), patch_radius, inclusive=True)


def _overlapping_groups(patches: Sequence[np.ndarray | None]) -> list[list[int]]:
    """Group the candidates whose patches share a pixel, directly or in a chain.

    ``None`` marks a candidate with no patch to fit; it is in no group. Groups
    are ordered by their first member and list their members in input order.
    """
    parent = list(range(len(patches)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    owner: dict[int, int] = {}
    for i, patch in enumerate(patches):
        if patch is None:
            continue
        for pixel in patch.tolist():
            j = owner.setdefault(int(pixel), i)
            if j != i:
                ri, rj = root(i), root(j)
                if ri != rj:
                    parent[max(ri, rj)] = min(ri, rj)
    groups: dict[int, list[int]] = {}
    for i, patch in enumerate(patches):
        if patch is not None:
            groups.setdefault(root(i), []).append(i)
    return list(groups.values())


def _planar_background(
    baselines: np.ndarray, x: np.ndarray, y: np.ndarray
) -> np.ndarray:
    """``bx*x + by*y + c`` for every channel row ``[bx, by, c]``."""
    baselines = np.asarray(baselines)
    return (
        baselines[:, 0, None] * x[None, :]
        + baselines[:, 1, None] * y[None, :]
        + baselines[:, 2, None]
    )


def _fit_candidate_group(
    members: Sequence[int],
    *,
    centers: Sequence[int],
    patches: Sequence[np.ndarray | None],
    flux_per_channel_jy: np.ndarray,
    nside: int,
    sigma_init: float,
) -> list[_CandidateFit]:
    """Fit one group of candidates from :func:`_overlapping_groups`.

    A candidate alone is fitted on its own patch with one Gaussian and one
    planar baseline (:func:`_fit_multifreq_gaussian`). The candidates of a group
    of several are fitted at once, by one least-squares solve on the union of
    their patches: each has its own Gaussian and its own planar baseline, both
    in the tangent frame of its own centre pixel and both defined on its own
    patch only (where its Gaussian will be subtracted). A pixel's model is the
    sum of the Gaussians whose patch holds it plus the mean of their baselines.
    Each Gaussian starts at its own centre pixel and its centre is bounded by
    its own patch. Pure read of ``flux_per_channel_jy``, so groups can be
    fitted in parallel safely.
    """
    frames: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for m in members:
        patch = patches[m]
        assert patch is not None
        px, py = _gnomonic_patch_coords(centers[m], patch, nside)
        frames.append((patch, px, py))
    if len(members) == 1:
        patch, px, py = frames[0]
        fit, ok = _fit_multifreq_gaussian(
            px, py, flux_per_channel_jy[:, patch], sigma_init_rad=sigma_init
        )
        background = _planar_background(np.asarray(fit["baselines"]), px, py)
        return [_CandidateFit(patch, px, py, fit, background, ok, joint=False)]

    fits, backgrounds = _fit_overlapping_gaussians(
        frames,
        [centers[m] for m in members],
        flux_per_channel_jy,
        nside=nside,
        sigma_init_rad=sigma_init,
    )
    return [
        _CandidateFit(patch, px, py, fit, background, ok, joint=True)
        for (patch, px, py), (fit, ok), background in zip(
            frames, fits, backgrounds, strict=True
        )
    ]


def _fit_overlapping_gaussians(
    frames: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]],
    centers: Sequence[int],
    flux_per_channel_jy: np.ndarray,
    *,
    nside: int,
    sigma_init_rad: float,
) -> tuple[list[tuple[dict[str, np.ndarray | float], bool]], list[np.ndarray]]:
    """The joint fit of :func:`_fit_candidate_group` for a group of several.

    ``frames`` holds each member's ``(patch, px, py)``. Each member's parameters
    are laid out as one :class:`_MultifreqParamLayout` block, the blocks one
    after another; the Jacobian is analytic and sparse (a pixel depends only on
    the members whose patch holds it). Returns one ``(fit, ok)`` per member, as
    :func:`_fit_multifreq_gaussian` returns it (``"baselines"`` the member's own
    plane), and each member's background on its own patch, shape
    ``(n_freq, patch.size)``: the mean of the baselines of the members whose
    patch holds the pixel. When the solve fails every member is
    ``(seed, False)``; otherwise a member whose width collapsed below a quarter
    of ``sigma_init_rad`` or whose amplitude is zero in every channel is
    ``(seed, False)`` and the others stand.
    """
    from scipy.optimize import (  # pyright: ignore[reportMissingTypeStubs]
        least_squares,  # pyright: ignore[reportUnknownVariableType]
    )
    from scipy.sparse import coo_matrix  # pyright: ignore[reportMissingTypeStubs]

    # scipy ships no type stubs; the solver's result is read as plain values.
    solve = cast("Callable[..., Any]", least_squares)

    n_freq = flux_per_channel_jy.shape[0]
    n_members = len(frames)
    layout = _MultifreqParamLayout(n_freq=n_freq)
    block = layout.n_params
    union = np.unique(np.concatenate([patch for patch, _, _ in frames]))
    n_union = union.size
    # SciPy's solver works in float64 (its trust-region step calls np.roots,
    # which refuses float128), so a wider buffer is read at float64 here.
    z_per_channel = np.asarray(flux_per_channel_jy[:, union], dtype=np.float64)
    # One element per (member, pixel of its patch).
    member = np.concatenate(
        [np.full(patch.size, k) for k, (patch, _, _) in enumerate(frames)]
    )
    at = np.concatenate([np.searchsorted(union, patch) for patch, _, _ in frames])
    ex = np.concatenate([px for _, px, _ in frames])
    ey = np.concatenate([py for _, _, py in frames])
    # Each pixel takes the baseline of the member whose centre pixel is nearest
    # (the first in input order on a tie); the other members' baselines are
    # zero there.
    centre_vectors = np.asarray(hp.pix2vec(nside, np.asarray(centers)))
    pixel_vectors = np.asarray(hp.pix2vec(nside, union[at]))
    closeness = np.einsum("ie,ie->e", centre_vectors[:, member], pixel_vectors)
    best = np.full(n_union, -np.inf)
    np.maximum.at(best, at, closeness)
    owner = np.full(n_union, n_members)
    np.minimum.at(owner, at, np.where(closeness == best[at], member, n_members))
    weight = (owner[at] == member).astype(np.float64)

    p0 = np.zeros((n_members, block), dtype=np.float64)
    lower = np.full((n_members, block), -np.inf)
    upper = np.full((n_members, block), np.inf)
    for k, ((patch, px, py), center) in enumerate(zip(frames, centers, strict=True)):
        own = z_per_channel[:, np.searchsorted(union, patch)]
        medians = np.median(own, axis=1)
        at_center = int(np.searchsorted(patch, center))
        p0[k, :5] = [px[at_center], py[at_center], sigma_init_rad, sigma_init_rad, 0.0]
        p0[k, layout.amp] = np.maximum(
            own[:, at_center] - medians, np.abs(medians) * 1e-3
        )
        p0[k, layout.c] = medians
        lower[k, :5] = [
            float(px.min()),
            float(py.min()),
            sigma_init_rad * 0.2,
            sigma_init_rad * 0.2,
            -np.pi / 2.0,
        ]
        upper[k, :5] = [
            float(px.max()),
            float(py.max()),
            sigma_init_rad * _FIT_SIGMA_MAX_FACTOR,
            sigma_init_rad * _FIT_SIGMA_MAX_FACTOR,
            np.pi / 2.0,
        ]
        lower[k, layout.amp] = 0.0

    def _terms(
        params: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Per element: shape g, rotated (xr, yr), and the member's parameters."""
        per_member = params.reshape(n_members, block)
        rows = per_member[member]
        x0, y0, sigma_M, sigma_m, pa = rows[:, :5].T
        cos_pa = np.cos(pa)
        sin_pa = np.sin(pa)
        dx = ex - x0
        dy = ey - y0
        xr = dx * cos_pa + dy * sin_pa
        yr = -dx * sin_pa + dy * cos_pa
        shape = np.exp(-0.5 * (xr**2 / sigma_M**2 + yr**2 / sigma_m**2))
        return shape, xr, yr, rows, np.vstack([cos_pa, sin_pa, sigma_M, sigma_m])

    def _model_elements(params: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        shape, _, _, rows, _ = _terms(params)
        gaussian = rows[:, layout.amp].T * shape[None, :]
        plane = (
            rows[:, layout.bx].T * ex[None, :]
            + rows[:, layout.by].T * ey[None, :]
            + rows[:, layout.c].T
        ) * weight[None, :]
        return gaussian, plane

    def _residuals(params: np.ndarray) -> np.ndarray:
        gaussian, plane = _model_elements(params)
        contribution = gaussian + plane
        model = np.vstack(
            [
                np.bincount(at, weights=contribution[ch], minlength=n_union)
                for ch in range(n_freq)
            ]
        )
        return (model - z_per_channel).ravel()

    column_base = member * block
    channel_rows = [ch * n_union + at for ch in range(n_freq)]

    def _jacobian(params: np.ndarray) -> coo_matrix:
        shape, xr, yr, rows, extra = _terms(params)
        cos_pa, sin_pa, sigma_M, sigma_m = extra
        inv_M2 = 1.0 / sigma_M**2
        inv_m2 = 1.0 / sigma_m**2
        # d shape / d (x0, y0, sigma_M, sigma_m, pa), per unit amplitude.
        geometry = [
            shape * (xr * cos_pa * inv_M2 - yr * sin_pa * inv_m2),
            shape * (xr * sin_pa * inv_M2 + yr * cos_pa * inv_m2),
            shape * xr**2 / sigma_M**3,
            shape * yr**2 / sigma_m**3,
            -shape * xr * yr * (inv_M2 - inv_m2),
        ]
        data: list[np.ndarray] = []
        row_index: list[np.ndarray] = []
        col_index: list[np.ndarray] = []
        for ch in range(n_freq):
            amplitude = rows[:, layout.amp.start + ch]
            for k, derivative in enumerate(geometry):
                data.append(amplitude * derivative)
                row_index.append(channel_rows[ch])
                col_index.append(column_base + k)
            for part, values in (
                (layout.amp, shape),
                (layout.bx, ex * weight),
                (layout.by, ey * weight),
                (layout.c, weight),
            ):
                data.append(values)
                row_index.append(channel_rows[ch])
                col_index.append(column_base + part.start + ch)
        return coo_matrix(
            (
                np.concatenate(data),
                (np.concatenate(row_index), np.concatenate(col_index)),
            ),
            shape=(n_freq * n_union, n_members * block),
        )

    seeds = [layout.to_fit_dict(p0[k]) for k in range(n_members)]
    seed_backgrounds = [np.full((n_freq, patch.size), np.nan) for patch, _, _ in frames]
    try:
        result = solve(
            _residuals,
            p0.ravel(),
            jac=_jacobian,
            bounds=(lower.ravel(), upper.ravel()),
            x_scale="jac",
            max_nfev=_FIT_MAX_EVALUATIONS * n_members,
        )
    except (RuntimeError, ValueError):
        return [(seed, False) for seed in seeds], seed_backgrounds
    if not bool(result.success):
        return [(seed, False) for seed in seeds], seed_backgrounds

    solution = np.asarray(result.x, dtype=np.float64)
    popt = solution.reshape(n_members, block)
    _, plane = _model_elements(solution)
    background_union = np.vstack(
        [np.bincount(at, weights=plane[ch], minlength=n_union) for ch in range(n_freq)]
    )
    fits: list[tuple[dict[str, np.ndarray | float], bool]] = []
    for k, seed in enumerate(seeds):
        sigma_M_fit = float(popt[k, 2])
        sigma_m_fit = float(popt[k, 3])
        # The guards of _fit_multifreq_gaussian: a width collapsed below the
        # resolution floor, or no positive amplitude in any channel.
        if min(sigma_M_fit, sigma_m_fit) <= sigma_init_rad * 0.25 or not np.any(
            popt[k, layout.amp] > 0
        ):
            fits.append((seed, False))
            continue
        fit = layout.to_fit_dict(popt[k])
        if sigma_m_fit > sigma_M_fit:
            pa_fit = float(popt[k, 4])
            fit["sigma_major"] = sigma_m_fit
            fit["sigma_minor"] = sigma_M_fit
            fit["pa"] = (pa_fit + np.pi / 2.0 + np.pi / 2.0) % np.pi - np.pi / 2.0
        fits.append((fit, True))
    backgrounds = [
        background_union[:, np.searchsorted(union, patch)] for patch, _, _ in frames
    ]
    return fits, backgrounds


def _fitted_flux_outside_patch(
    center: int,
    patch: np.ndarray,
    fit: dict[str, np.ndarray | float],
    channel: int,
    nside: int,
) -> float:
    """Sum the fitted Gaussian over the pixels the subtraction did not touch."""
    radius = math.hypot(float(fit["x0"]), float(fit["y0"])) + (
        _OUTSIDE_FLUX_SIGMA * float(fit["sigma_major"])
    )
    disc = hp.query_disc(
        nside,
        hp.pix2vec(nside, center),
        min(radius, _OUTSIDE_FLUX_MAX_RADIUS_RAD),
        inclusive=True,
    )
    outside = np.setdiff1d(disc, patch, assume_unique=True)
    if outside.size == 0:
        return 0.0
    x, y = _gnomonic_patch_coords(center, outside, nside)
    params = _multifreq_fit_to_channel_params(fit, channel)
    return float(np.sum(_evaluate_elliptical_gaussian(params, x, y)))


@dataclass(frozen=True)
class _SubtractedCandidate:
    """One candidate subtracted in at least one channel, not yet accounted for.

    ``subtracted_jy`` and ``outside_jy`` hold one entry per map channel: the sum
    of the subtracted Gaussian over the patch, and the fitted Gaussian's flux
    outside it. ``patch`` is the pixels it was subtracted from and ``core`` the
    part of them handed to inpainting, in ``channels``. ``width_at_bound`` is
    true when the fitted width ended on its upper bound. ``core_background_jy``,
    shape ``(n_freq, core.size)``, is the fit's planar background on ``core``
    (Jy/pixel) in the subtracted channels and NaN elsewhere.
    ``measure_radius_rad`` is the radius about the centre pixel over which the
    flux left is measured in automatic detection: the fitted centre's offset
    plus ``flux_left_radius_sigma`` fitted major-axis σ (NaN with a catalogue).
    """

    center: int
    channels: tuple[int, ...]
    patch: np.ndarray
    core: np.ndarray
    subtracted_jy: np.ndarray
    outside_jy: np.ndarray
    catalog_flux_jy: np.ndarray | None
    width_at_bound: bool
    core_background_jy: np.ndarray
    measure_radius_rad: float


class _SubtractionLedger:
    """Accumulates the outcome of every candidate in every channel."""

    def __init__(self, n_freq: int, nside: int) -> None:
        self.nside: int = nside
        self.removed: np.ndarray = np.zeros(n_freq, dtype=np.int64)
        self.below_threshold: np.ndarray = np.zeros(n_freq, dtype=np.int64)
        self.not_removed: np.ndarray = np.zeros(n_freq, dtype=np.int64)
        self.unremoved: list[UnremovedSource] = []
        self.subtracted: list[_SubtractedCandidate] = []

    def record_removed(self, channel: int) -> None:
        self.removed[channel] += 1

    def record_below_threshold(self, channels: np.ndarray) -> None:
        self.below_threshold[channels] += 1

    def record_unremoved(
        self,
        center: int,
        reason: str,
        channels: Sequence[int],
        *,
        expected_jy: np.ndarray | None,
        removed_jy: np.ndarray,
    ) -> None:
        """List one candidate; ``expected_jy``/``removed_jy`` are per map channel."""
        if not channels:
            return
        lon, lat = hp.pix2ang(self.nside, center, lonlat=True)
        self.unremoved.append(
            UnremovedSource(
                lon_rad=math.radians(float(lon)),
                lat_rad=math.radians(float(lat)),
                reason=reason,
                channels=tuple(int(c) for c in channels),
                expected_jy=(
                    None
                    if expected_jy is None
                    else tuple(float(expected_jy[c]) for c in channels)
                ),
                removed_jy=tuple(float(removed_jy[c]) for c in channels),
            )
        )
        self.not_removed[list(channels)] += 1


def _apply_multifreq_fit_to_buffers(
    center: int,
    candidate_fit: _CandidateFit | None,
    *,
    flux_per_channel_jy: np.ndarray,
    nside: int,
    sigma_init: float,
    inpaint_mask_sigma: float,
    flux_limit_jy: float,
    gate_mode: SubtractionGateMode,
    reference_channel: int,
    catalog_gate: np.ndarray | None,
    catalog_flux_jy: np.ndarray | None,
    inpaint_mask: np.ndarray,
    ledger: _SubtractionLedger,
    flux_left_radius_sigma: float | None,
) -> None:
    """Gate one candidate and, in the channels that pass, remove it.

    The gate is one boolean per channel. With a catalogue it is the catalogue's
    own decision (``catalog_gate``); in automatic detection it compares the
    fitted integrated flux density with ``flux_limit_jy``, in the reference
    channel for all channels (``reference``) or channel by channel
    (``per_channel``). In a channel that passes, the fitted Gaussian is
    subtracted from the patch and its core is added to that channel's row of
    ``inpaint_mask``, shape ``(n_freq, npix)``. A channel that fails is neither
    subtracted nor inpainted.

    Channels that fail, and candidates that could not be fitted, are entered in
    ``ledger`` at once. A subtracted channel is only noted there; it is judged
    by :func:`_account_for_subtracted` once the map is inpainted.
    """
    n_freq = flux_per_channel_jy.shape[0]
    removed_jy = np.zeros(n_freq, dtype=np.float64)

    if candidate_fit is None or not candidate_fit.ok:
        # Nothing was subtracted. A detected candidate has no known flux, so it
        # cannot be called fainter than the threshold in any channel.
        gate = np.ones(n_freq, dtype=bool) if catalog_gate is None else catalog_gate
        ledger.record_below_threshold(np.flatnonzero(~gate))
        ledger.record_unremoved(
            center,
            "patch_too_small" if candidate_fit is None else "fit_failed",
            np.flatnonzero(gate).tolist(),
            expected_jy=catalog_flux_jy,
            removed_jy=removed_jy,
        )
        return

    patch, px, py, fit = (
        candidate_fit.patch,
        candidate_fit.px,
        candidate_fit.py,
        candidate_fit.fit,
    )
    sigma_M_fit = float(fit["sigma_major"])
    sigma_m_fit = float(fit["sigma_minor"])
    if catalog_gate is not None:
        gate = catalog_gate
    else:
        integrated_flux_per_channel = (
            np.asarray(fit["amplitudes"])
            * 2.0
            * np.pi
            * sigma_M_fit
            * sigma_m_fit
            / pixel_solid_angle(nside)
        )
        gate = integrated_flux_per_channel >= flux_limit_jy
        if gate_mode is SubtractionGateMode.REFERENCE:
            gate = np.full(n_freq, bool(gate[reference_channel]))
    ledger.record_below_threshold(np.flatnonzero(~gate))

    # Core mask: the geometry is shared, so the same pixels in each channel.
    x0_fit = float(fit["x0"])
    y0_fit = float(fit["y0"])
    pa_fit = float(fit["pa"])
    cos_pa = np.cos(pa_fit)
    sin_pa = np.sin(pa_fit)
    xr = (px - x0_fit) * cos_pa + (py - y0_fit) * sin_pa
    yr = -(px - x0_fit) * sin_pa + (py - y0_fit) * cos_pa
    ellipse_r2 = (xr / sigma_M_fit) ** 2 + (yr / sigma_m_fit) ** 2
    in_core = ellipse_r2 <= inpaint_mask_sigma**2
    core = patch[in_core]

    channels = np.flatnonzero(gate).tolist()
    if not channels:
        return
    subtracted_jy = np.zeros(n_freq, dtype=np.float64)
    outside_jy = np.zeros(n_freq, dtype=np.float64)
    core_background_jy = np.full((n_freq, core.size), np.nan)
    for ch in channels:
        params = _multifreq_fit_to_channel_params(fit, ch)
        model_vals = _evaluate_elliptical_gaussian(params, px, py)
        flux_per_channel_jy[ch, patch] -= model_vals
        inpaint_mask[ch, core] = True
        subtracted_jy[ch] = float(np.sum(model_vals))
        outside_jy[ch] = _fitted_flux_outside_patch(center, patch, fit, ch, nside)
        core_background_jy[ch] = candidate_fit.background_jy[ch, in_core]
    ledger.subtracted.append(
        _SubtractedCandidate(
            center=center,
            channels=tuple(channels),
            patch=patch,
            core=core,
            subtracted_jy=subtracted_jy,
            outside_jy=outside_jy,
            catalog_flux_jy=catalog_flux_jy,
            width_at_bound=sigma_M_fit
            >= sigma_init * _FIT_SIGMA_MAX_FACTOR * (1.0 - _FIT_WIDTH_AT_BOUND_RTOL),
            core_background_jy=core_background_jy,
            measure_radius_rad=(
                math.nan
                if flux_left_radius_sigma is None
                else math.hypot(x0_fit, y0_fit) + flux_left_radius_sigma * sigma_M_fit
            ),
        )
    )


def _measure_flux_left(
    final_flux_jy: np.ndarray,
    unknown: np.ndarray,
    *,
    nside: int,
    center: int,
    patch: np.ndarray,
    radius_rad: float,
) -> tuple[float, np.ndarray] | None:
    """Measure the flux left around one subtracted source in one channel.

    ``final_flux_jy`` is the finished channel (Jy/pixel) and ``unknown`` marks
    its non-finite pixels; it is modified in place during the call and
    restored. The measuring disc is every pixel within ``radius_rad`` of the
    centre pixel together with the fitting ``patch``. The local background is
    the thin-plate spline through the known pixels around the disc
    (:func:`~radiosim.core.sky.operations.inpainting.minimum_curvature_surface`,
    the surface of the ``minimum_curvature`` fill); the flux left is the sum of
    the finished map less that background over the disc's finite pixels.
    Returns ``(flux_left_jy, disc)``, or ``None`` when the disc would reach
    beyond :data:`_OUTSIDE_FLUX_MAX_RADIUS_RAD` or the known pixels around it do
    not span a plane.
    """
    if radius_rad > _OUTSIDE_FLUX_MAX_RADIUS_RAD:
        return None
    disc = np.union1d(
        hp.query_disc(nside, hp.pix2vec(nside, center), radius_rad, inclusive=True),
        patch,
    )
    saved = unknown[disc].copy()
    unknown[disc] = True
    try:
        background = minimum_curvature_surface(
            final_flux_jy,
            nside,
            disc,
            unknown,
            context="subtract_bright_sources (measuring the flux left)",
        )
    except InpaintError:
        return None
    finally:
        unknown[disc] = saved
    values = final_flux_jy[disc]
    finite = np.isfinite(values)
    return float(np.sum(values[finite] - background[finite])), disc


def _account_for_subtracted(
    ledger: _SubtractionLedger,
    *,
    subtracted_flux_jy: np.ndarray,
    final_flux_jy: np.ndarray,
    flux_limit_jy: float,
) -> None:
    """Judge every subtracted (candidate, channel) against the finished map.

    ``subtracted_flux_jy`` is the Jy/pixel cube after subtraction and
    ``final_flux_jy`` the one after inpainting. The net flux removed is the
    subtracted Gaussian minus whatever the inpainting put back in the source's
    core. ``flux_limit_jy`` or more unaccounted for, in either direction, means
    not removed.

    With a catalogue, the reference is the catalogue's flux: a shortfall from it,
    or the fitted Gaussian's flux outside the patch plus what was put back, is
    ``flux_left``; an excess over it is ``over_subtracted``. When another
    candidate was subtracted from some of the same pixels, the two cannot be
    told apart and the reason is ``blended``.

    In automatic detection there is no reference flux, and the fit cannot vouch
    for itself (its planar baseline can absorb part of the source), so the flux
    left is measured on the finished map (:func:`_measure_flux_left`) over the
    pixels within ``measure_radius_rad`` of the centre: ``flux_left`` when
    positive and ``over_subtracted`` when negative (more removed than was
    there). When the measuring disc holds pixels another candidate was
    subtracted from, their residuals are in the measurement and the reason is
    ``blended``; a candidate whose fitted width ended on its upper bound is
    reported as ``width_at_bound``, before any other reason; a candidate whose
    flux left cannot be measured is ``unmeasured`` and never counted removed.
    """
    nside = ledger.nside
    times_subtracted = np.zeros(final_flux_jy.shape, dtype=np.int32)
    for item in ledger.subtracted:
        for ch in item.channels:
            times_subtracted[ch, item.patch] += 1
    unknown_by_channel: dict[int, np.ndarray] = {}
    for item in ledger.subtracted:
        net_removed_jy = item.subtracted_jy.copy()
        detected = item.catalog_flux_jy is None
        flux_left: list[int] = []
        over_subtracted: list[int] = []
        blended: list[int] = []
        at_bound: list[int] = []
        unmeasured: list[int] = []
        for ch in item.channels:
            put_back = float(
                np.sum(final_flux_jy[ch, item.core])
                - np.sum(subtracted_flux_jy[ch, item.core])
            )
            net_removed_jy[ch] -= put_back
            if item.catalog_flux_jy is not None:
                left = float(item.outside_jy[ch]) + put_back
                excess = float(net_removed_jy[ch] - item.catalog_flux_jy[ch])
                left = max(left, -excess)
                shared = bool(np.any(times_subtracted[ch, item.patch] > 1))
            else:
                if ch not in unknown_by_channel:
                    unknown_by_channel[ch] = ~np.isfinite(final_flux_jy[ch])
                measured = _measure_flux_left(
                    final_flux_jy[ch],
                    unknown_by_channel[ch],
                    nside=nside,
                    center=item.center,
                    patch=item.patch,
                    radius_rad=item.measure_radius_rad,
                )
                if measured is None:
                    unmeasured.append(ch)
                    continue
                left, disc = measured
                excess = -left
                others = times_subtracted[ch, disc] - np.isin(disc, item.patch)
                shared = bool(np.any(others > 0))
            if max(left, excess) < flux_limit_jy:
                ledger.record_removed(ch)
            elif detected and item.width_at_bound:
                at_bound.append(ch)
            elif shared:
                blended.append(ch)
            elif left >= flux_limit_jy:
                flux_left.append(ch)
            else:
                over_subtracted.append(ch)
        for reason, channels in (
            ("flux_left", flux_left),
            ("over_subtracted", over_subtracted),
            ("blended", blended),
            ("width_at_bound", at_bound),
            ("unmeasured", unmeasured),
        ):
            ledger.record_unremoved(
                item.center,
                reason,
                channels,
                expected_jy=item.catalog_flux_jy,
                removed_jy=net_removed_jy,
            )


def _fit_and_subtract_per_channel(
    sky: SkyModel,
    candidates: _SubtractionCandidates,
    *,
    patch_radius: float,
    sigma_init: float,
    inpaint_mask_sigma: float,
    flux_limit_jy: float,
    gate_mode: SubtractionGateMode,
    reference_channel: int,
    flux_left_radius_sigma: float | None,
    parallel: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, _SubtractionLedger]:
    """Multi-frequency joint Gaussian fit per candidate, then gated subtraction.

    For each candidate, geometry parameters ``(x0, y0, sigma_M, sigma_m, pa)``
    are fit jointly across every frequency channel; amplitudes and planar
    baselines are per-channel. For steep-spectrum sources σ and the
    centroid move only weakly with frequency, so a single multi-freq fit
    is more stable in low-SNR channels and ~``N_freq``× cheaper than the
    older one-curve-fit-per-(candidate, channel) loop.

    Each candidate is then gated (:func:`_apply_multifreq_fit_to_buffers`):
    one decision for all channels under ``gate_mode="reference"``, one per
    channel under ``"per_channel"``. Only the channels that pass are subtracted,
    with the channel-specific amplitude, and only they enter the inpaint mask.

    When ``parallel=True``, the per-candidate joint fits run on a
    :class:`ThreadPoolExecutor` (scipy MINPACK / pure-numpy model
    release the GIL). Subtractions are applied serially in the input
    candidate order regardless of ``parallel``, so the two modes
    produce bit-identical results — ``parallel`` is purely a wall-clock
    speedup, never a semantic switch.

    Returns ``(new_maps_K, subtracted_flux_jy, inpaint_mask, ledger)``: the
    subtracted cube in kelvin and in Jy/pixel, and a boolean ``inpaint_mask`` of
    shape ``(n_freq, npix)``.
    """
    healpix = sky.healpix
    assert healpix is not None  # checked by subtract_bright_sources
    nside = healpix.nside
    pixel_area_sr = pixel_solid_angle(nside)
    # float64, or the map's own dtype when it is wider: the Gaussian fits run
    # in float64 (SciPy), but the buffers they are subtracted from keep the
    # map's precision, and untouched pixels keep their input values.
    new_maps = np.array(
        healpix.maps, dtype=working_float_dtype(healpix.maps), copy=True
    )
    n_freq = new_maps.shape[0]
    cube_freqs = healpix.frequencies
    inpaint_mask = np.zeros(new_maps.shape, dtype=bool)
    ledger = _SubtractionLedger(n_freq, nside)

    # Pre-convert the entire cube K → Jy with the model's own convention so
    # the joint fit sees one consistent flux array and the subtraction is done
    # in intensity. Under an explicit Planck convention any T <= 0 or
    # non-finite input pixel raises here instead of switching convention.
    method = sky.brightness_conversion.value
    flux_per_channel_jy = np.empty((n_freq, new_maps.shape[1]), dtype=new_maps.dtype)
    for fi in range(n_freq):
        flux_per_channel_jy[fi] = _channel_flux_jy(sky, fi)
    flux_before_jy = flux_per_channel_jy.copy()

    # Candidates whose patches share a pixel are fitted together, so that flux
    # in the overlap is divided between them instead of being given to each.
    centers = candidates.pixels.tolist()
    patches: list[np.ndarray | None] = []
    for center in centers:
        patch = _candidate_patch(center, nside=nside, patch_radius=patch_radius)
        patches.append(patch if patch.size >= _MIN_PATCH_PIXELS else None)
    groups = _overlapping_groups(patches)
    group_call = functools.partial(
        _fit_candidate_group,
        centers=centers,
        patches=patches,
        flux_per_channel_jy=flux_per_channel_jy,
        nside=nside,
        sigma_init=sigma_init,
    )
    if parallel:
        # Parallel fit phase: every group reads the same buffer.
        n_threads = min(os.cpu_count() or 4, 8)
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_threads) as pool:
            group_fits = list(pool.map(group_call, groups))
    else:
        group_fits = [group_call(group) for group in groups]
    fit_results: list[_CandidateFit | None] = [None] * len(centers)
    for group, fits in zip(groups, group_fits, strict=True):
        for member, member_fit in zip(group, fits, strict=True):
            fit_results[member] = member_fit

    # Apply subtractions in deterministic candidate order. Each fit
    # touches one patch in every channel that passes the gate.
    for row, (center, fit) in enumerate(zip(centers, fit_results, strict=True)):
        _apply_multifreq_fit_to_buffers(
            center,
            fit,
            flux_per_channel_jy=flux_per_channel_jy,
            nside=nside,
            sigma_init=sigma_init,
            inpaint_mask_sigma=inpaint_mask_sigma,
            flux_limit_jy=flux_limit_jy,
            gate_mode=gate_mode,
            reference_channel=reference_channel,
            catalog_gate=(
                None
                if candidates.catalog_gate is None
                else candidates.catalog_gate[row]
            ),
            catalog_flux_jy=(
                None
                if candidates.catalog_flux_jy is None
                else candidates.catalog_flux_jy[row]
            ),
            inpaint_mask=inpaint_mask,
            ledger=ledger,
            flux_left_radius_sigma=flux_left_radius_sigma,
        )

    # Convert the subtracted pixels back to brightness temperature. Pixels no
    # fit touched keep their input bytes exactly. Nothing is clipped: under
    # Rayleigh-Jeans the inverse is linear and a negative result (a
    # mean-subtracted map, or over-subtraction) is kept as a valid negative
    # T_RJ. Under Planck a subtracted pixel outside the inpaint mask must
    # still have a finite, strictly positive intensity, or this raises; a
    # pixel inside the mask is re-estimated by inpainting afterwards, so its
    # placeholder value here is irrelevant (the caller then validates the
    # inpainted map).
    for fi in range(n_freq):
        changed = flux_per_channel_jy[fi] != flux_before_jy[fi]
        if not np.any(changed):
            continue
        flux_changed = flux_per_channel_jy[fi][changed]
        if method == "planck":
            invalid = ~(np.isfinite(flux_changed) & (flux_changed > 0))
            outside = invalid & ~inpaint_mask[fi][changed]
            n_outside = int(np.count_nonzero(outside))
            if n_outside:
                raise ValueError(
                    "subtract_bright_sources: brightness_conversion='planck' "
                    f"leaves {n_outside} subtracted pixel(s) outside the "
                    "inpaint mask with a non-positive or non-finite intensity "
                    f"at {float(cube_freqs[fi]) / 1e6:.6g} MHz; the inverse "
                    "Planck law has no temperature for them and they are not "
                    "clipped. Use brightness_conversion='rayleigh-jeans' for "
                    "maps whose kelvin are Rayleigh-Jeans brightness "
                    "temperatures, or enlarge inpaint_mask_sigma."
                )
            temp_changed = np.zeros_like(flux_changed)
            temp_changed[~invalid] = flux_density_to_brightness_temp(
                flux_changed[~invalid],
                frequency=float(cube_freqs[fi]),
                solid_angle=pixel_area_sr,
                method=method,
                dtype=flux_changed.dtype,
            )
        else:
            temp_changed = flux_density_to_brightness_temp(
                flux_changed,
                frequency=float(cube_freqs[fi]),
                solid_angle=pixel_area_sr,
                method=method,
                dtype=flux_changed.dtype,
            )
        new_maps[fi, changed] = temp_changed

    return new_maps, flux_per_channel_jy, inpaint_mask, ledger


def _record_dropped_candidates(
    candidates: _SubtractionCandidates, ledger: _SubtractionLedger
) -> None:
    """Enter the candidates removed by ``max_sources`` in the ledger."""
    n_freq = ledger.removed.size
    for row, center in enumerate(candidates.dropped_pixels.tolist()):
        gate = (
            np.ones(n_freq, dtype=bool)
            if candidates.dropped_gate is None
            else candidates.dropped_gate[row]
        )
        ledger.record_below_threshold(np.flatnonzero(~gate))
        ledger.record_unremoved(
            center,
            "max_sources",
            np.flatnonzero(gate).tolist(),
            expected_jy=(
                None
                if candidates.dropped_flux_jy is None
                else candidates.dropped_flux_jy[row]
            ),
            removed_jy=np.zeros(n_freq),
        )


def _resolve_flux_left_radius(
    flux_left_radius_sigma: float | None, *, detected: bool
) -> float | None:
    """Check ``flux_left_radius_sigma``: required in detection, refused otherwise."""
    if not detected:
        if flux_left_radius_sigma is not None:
            raise ValueError(
                "subtract_bright_sources: flux_left_radius_sigma applies to "
                "automatic detection only; with a catalog the flux left is "
                "judged against the catalogue's flux. Remove it."
            )
        return None
    if flux_left_radius_sigma is None:
        raise ValueError(
            "subtract_bright_sources: flux_left_radius_sigma is required with "
            "automatic detection (catalog=None); there is no default. It is the "
            "radius, in fitted sigmas, of the disc over which the flux each "
            "source left is measured: larger holds more of a source the fit "
            "under-reads, smaller draws the local background from nearer."
        )
    radius = float(flux_left_radius_sigma)
    if not math.isfinite(radius) or radius <= 0.0:
        raise ValueError(
            "subtract_bright_sources: flux_left_radius_sigma must be finite and "
            f"positive, got {flux_left_radius_sigma!r}."
        )
    return radius


def _resolve_inpaint_settings(
    *,
    inpaint_mask_sigma: float,
    inpaint_method: InpaintMethod | str | None,
    inpaint_lmax: int | None,
    inpaint_max_iterations: int | None,
    inpaint_rtol: float | None,
    nside: int,
) -> InpaintSettings | None:
    """Check the inpainting arguments and return what will be recorded."""
    sigma = float(inpaint_mask_sigma)
    if not (math.isfinite(sigma) and sigma >= 0.0):
        raise ValueError(
            "subtract_bright_sources: inpaint_mask_sigma must be finite and >= 0, "
            f"got {inpaint_mask_sigma!r}."
        )
    harmonic_args = {
        "inpaint_lmax": inpaint_lmax,
        "inpaint_max_iterations": inpaint_max_iterations,
        "inpaint_rtol": inpaint_rtol,
    }
    if sigma == 0.0:
        given = [name for name, value in harmonic_args.items() if value is not None]
        if inpaint_method is not None:
            given.insert(0, "inpaint_method")
        if given:
            raise ValueError(
                "subtract_bright_sources: inpainting is off (inpaint_mask_sigma=0), "
                f"so {', '.join(given)} has no effect; remove it."
            )
        return None
    if inpaint_method is None:
        raise ValueError(
            "subtract_bright_sources: inpaint_method is required when inpainting "
            "is on (inpaint_mask_sigma > 0); there is no default. Choose "
            "'minimum_curvature', 'harmonic' (with inpaint_lmax) or "
            "'fitted_background', or pass inpaint_mask_sigma=0 to leave the "
            "subtracted pixels unfilled."
        )
    try:
        method = InpaintMethod(inpaint_method)
    except ValueError:
        raise ValueError(
            f"subtract_bright_sources: inpaint_method must be one of "
            f"{[m.value for m in InpaintMethod]}, got {inpaint_method!r}."
        ) from None
    if method is not InpaintMethod.HARMONIC:
        given = [name for name, value in harmonic_args.items() if value is not None]
        if given:
            raise ValueError(
                f"subtract_bright_sources: {', '.join(given)} belong(s) to "
                f"inpaint_method='harmonic', not {method.value!r}."
            )
        return InpaintSettings(method=method.value, mask_sigma=sigma)
    if inpaint_lmax is None:
        raise ValueError(
            "subtract_bright_sources: inpaint_method='harmonic' needs "
            "inpaint_lmax, the band limit of the fill; there is no default."
        )
    lmax_limit = 3 * nside - 1
    if (
        isinstance(inpaint_lmax, (bool, np.bool_))
        or int(inpaint_lmax) != inpaint_lmax
        or not (0 <= int(inpaint_lmax) <= lmax_limit)
    ):
        raise ValueError(
            "subtract_bright_sources: inpaint_lmax must be an integer from 0 to "
            f"3*nside-1 = {lmax_limit}, got {inpaint_lmax!r}."
        )
    max_iterations = (
        DEFAULT_HARMONIC_MAX_ITERATIONS
        if inpaint_max_iterations is None
        else inpaint_max_iterations
    )
    rtol = DEFAULT_HARMONIC_RTOL if inpaint_rtol is None else float(inpaint_rtol)
    if (
        isinstance(max_iterations, (bool, np.bool_))
        or int(max_iterations) != max_iterations
        or (int(max_iterations) < 1)
    ):
        raise ValueError(
            "subtract_bright_sources: inpaint_max_iterations must be a positive "
            f"integer, got {inpaint_max_iterations!r}."
        )
    if not (math.isfinite(rtol) and rtol > 0.0):
        raise ValueError(
            f"subtract_bright_sources: inpaint_rtol must be positive, got {inpaint_rtol!r}."
        )
    return InpaintSettings(
        method=method.value,
        mask_sigma=sigma,
        lmax=int(inpaint_lmax),
        rtol=rtol,
        max_iterations=int(max_iterations),
        iterations=(),
    )


def _fitted_background_k(
    ledger: _SubtractionLedger,
    *,
    nside: int,
    frequencies: np.ndarray,
    brightness_conversion: str,
    shape: tuple[int, int],
) -> np.ndarray:
    """The fits' planar backgrounds on the masked pixels, in kelvin (NaN elsewhere).

    A pixel in the masked core of several candidates takes the background of
    the candidate whose centre pixel is nearest.
    """
    values_jy = np.full(shape, np.nan)
    distance = np.full(shape, np.inf)
    for item in ledger.subtracted:
        centre = np.asarray(hp.pix2vec(nside, item.center))
        vectors = np.asarray(hp.pix2vec(nside, item.core))
        separation = np.arccos(np.clip(centre @ vectors, -1.0, 1.0))
        for ch in item.channels:
            closer = separation < distance[ch, item.core]
            pixels = item.core[closer]
            distance[ch, pixels] = separation[closer]
            values_jy[ch, pixels] = item.core_background_jy[ch][closer]
    values_k = np.full(shape, np.nan)
    for ch in range(shape[0]):
        known = np.isfinite(values_jy[ch])
        if not np.any(known):
            continue
        if brightness_conversion == "planck" and np.any(values_jy[ch, known] <= 0.0):
            raise InpaintError(
                "subtract_bright_sources: inpaint_method='fitted_background' "
                f"gives a non-positive intensity at {float(frequencies[ch]) / 1e6:.6g} "
                "MHz, which has no Planck temperature."
            )
        values_k[ch, known] = flux_density_to_brightness_temp(
            values_jy[ch, known],
            frequency=float(frequencies[ch]),
            solid_angle=pixel_solid_angle(nside),
            method=brightness_conversion,
        )
    return values_k


def _inpaint_subtracted(
    new_maps: np.ndarray,
    *,
    input_maps: np.ndarray,
    inpaint_mask: np.ndarray,
    settings: InpaintSettings,
    ledger: _SubtractionLedger,
    nside: int,
    frequencies: np.ndarray,
    brightness_conversion: str,
) -> InpaintSettings:
    """Fill each channel's masked pixels in place; return the settings to record.

    A channel whose finite input pixels are all positive must stay positive on
    the filled pixels, or :class:`InpaintError` is raised. A channel with no
    finite pixel, or with a finite pixel at or below zero, is not checked.
    """
    method = InpaintMethod(settings.method)
    background_k = (
        _fitted_background_k(
            ledger,
            nside=nside,
            frequencies=frequencies,
            brightness_conversion=brightness_conversion,
            shape=new_maps.shape,
        )
        if method is InpaintMethod.FITTED_BACKGROUND
        else None
    )
    iterations: list[int] = []
    for channel in range(new_maps.shape[0]):
        mask = inpaint_mask[channel]
        if not np.any(mask):
            iterations.append(0)
            continue
        context = (
            f"subtract_bright_sources ({method.value} fill at "
            f"{float(frequencies[channel]) / 1e6:.6g} MHz)"
        )
        # Each fill changes only the masked pixels and returns the channel in
        # float64; only those pixels are written back, so the others keep the
        # map's own precision.
        if method is InpaintMethod.MINIMUM_CURVATURE:
            filled = fill_minimum_curvature(
                new_maps[channel], nside, mask, context=context
            )
            new_maps[channel, mask] = filled[mask]
        elif method is InpaintMethod.HARMONIC:
            assert settings.lmax is not None
            assert settings.rtol is not None
            assert settings.max_iterations is not None
            result = fill_harmonic(
                new_maps[channel],
                nside,
                mask,
                lmax=settings.lmax,
                rtol=settings.rtol,
                max_iterations=settings.max_iterations,
                context=context,
            )
            new_maps[channel, mask] = result.values[mask]
            iterations.append(result.iterations)
        else:
            assert background_k is not None
            filled = fill_from_values(
                new_maps[channel], nside, mask, background_k[channel], context=context
            )
            new_maps[channel, mask] = filled[mask]
        # Positive means positive at every finite (observed) pixel: a partial
        # map densified with NaN is judged on the pixels it holds.
        observed = input_maps[channel][np.isfinite(input_maps[channel])]
        if observed.size and np.all(observed > 0.0):
            n_bad = int(np.count_nonzero(~(new_maps[channel][mask] > 0.0)))
            if n_bad:
                raise InpaintError(
                    f"{context}: the fill takes {n_bad} pixel(s) of a map that is "
                    "positive at every finite pixel to zero or below. Choose "
                    "another inpaint_method or a smaller inpaint_mask_sigma."
                )
    if method is InpaintMethod.HARMONIC:
        return InpaintSettings(
            method=settings.method,
            mask_sigma=settings.mask_sigma,
            lmax=settings.lmax,
            rtol=settings.rtol,
            max_iterations=settings.max_iterations,
            iterations=tuple(iterations),
        )
    return settings


def subtract_bright_sources(
    sky: SkyModel,
    *,
    flux_limit_jy: float,
    frequency_hz: float,
    gate_mode: SubtractionGateMode | str,
    catalog: SkyModel | None = None,
    patch_radius_rad: float | None = None,
    inpaint_mask_sigma: float = 3.0,
    inpaint_method: InpaintMethod | str | None = None,
    inpaint_lmax: int | None = None,
    inpaint_max_iterations: int | None = None,
    inpaint_rtol: float | None = None,
    flux_left_radius_sigma: float | None = None,
    max_sources: int | None = None,
    detection_peak_fraction: float = _DEFAULT_DETECTION_PEAK_FRACTION,
    frequency_tolerance_hz: float = FREQUENCY_MATCH_TOLERANCE_HZ,
    parallel: bool = False,
) -> SkyModel:
    """Remove bright point sources from a HEALPix diffuse map.

    Implements the Remazeilles, Dickinson & Banday (2015) methodology for
    preparing a source-subtracted all-sky template that can be combined
    with an independent point-source catalog without double-counting:

    1. **Detection.**  Either use the positions in a supplied ``catalog``
       (its fluxes evaluated in the map's channels and compared with
       ``flux_limit_jy``), or auto-detect local maxima in the map.
    2. **Fit.**  For each candidate, project a small tangent-plane patch
       and fit a 2-D *elliptical* Gaussian (independent major/minor σ
       and a position angle) + planar baseline, matching the morphology
       fit by Remazeilles 2015.  Candidates whose patches share a pixel
       (directly or in a chain) are fitted together in one solve, each with
       its own Gaussian and baseline, so flux in the overlap is divided
       between them instead of being subtracted by each.
    3. **Gate and subtract.**  Decide per source, or per source and channel
       (``gate_mode``), whether it reaches ``flux_limit_jy``; where it does,
       evaluate the fitted Gaussian on the patch and subtract it from the
       Stokes-I cube.
    4. **Inpaint.**  In the channels where a source was subtracted, pixels
       within ``inpaint_mask_sigma`` fitted sigmas of its centre are filled by
       ``inpaint_method`` (see *Inpainting* below).
    5. **Provenance.**  Advertise ``source_subtraction=ABOVE_THRESHOLD`` when
       every candidate is accounted for, ``INCOMPLETE`` otherwise, with the
       account in ``source_subtraction_report``.

    Parameters
    ----------
    sky
        Input model.  Must carry a dense HEALPix payload.
    flux_limit_jy
        Flux-density threshold (Jy) above which sources are removed.
    frequency_hz
        Threshold frequency (Hz).  Must be one of the map's channels within
        ``frequency_tolerance_hz``; there is no nearest-channel fallback.  Under
        ``gate_mode="reference"`` it is where every gate decision is made.
        Under ``"per_channel"`` every channel decides for itself and this
        channel only comes first in detection and ranks ``max_sources``.
    gate_mode
        Required; no default.  ``"reference"`` or ``"per_channel"``
        (:class:`SubtractionGateMode`); see *Gate modes* below.
    catalog
        Optional point-source model providing candidate positions.  When
        given, local-maximum detection is skipped and the catalogue fluxes,
        evaluated from each source's declared spectrum, are the gate.  A model
        without point sources (empty, or HEALPix-only) is rejected; pass
        ``None`` for automatic detection.  A sampled ``PointSpectrum`` must
        hold every channel of the map.  Catalogue positions are ICRS; they are
        transformed into the map's ``coordinate_frame`` before they are
        projected onto pixels (see *Coordinate frames* below).  They are used
        in float64, the precision source positions are stored in under every
        precision configuration.
    patch_radius_rad
        Radius of the tangent-plane fitting patch in radians.  Defaults to
        ``3 × hp.nside2resol(nside)`` — three native pixels.
    inpaint_mask_sigma
        Pixels within ``inpaint_mask_sigma`` fitted sigmas (along each axis of
        the fitted ellipse) of a source centre are filled.  ``0`` leaves the
        subtracted pixels unfilled; then no ``inpaint_*`` argument may be given.
    inpaint_method
        Required when ``inpaint_mask_sigma > 0``; no default.
        ``"minimum_curvature"``, ``"harmonic"`` or ``"fitted_background"``
        (:class:`~radiosim.core.sky.InpaintMethod`); see *Inpainting* below.
        Recorded in ``source_subtraction_report.inpaint``.
    inpaint_lmax
        Band limit of the harmonic fill, ``0 <= inpaint_lmax <= 3·nside - 1``.
        Required with ``inpaint_method="harmonic"`` and rejected otherwise.
    inpaint_max_iterations, inpaint_rtol
        Stop criteria of the harmonic fill (defaults 1000 and 1e-6); rejected
        with the other methods.
    flux_left_radius_sigma
        Automatic detection only, and then required (no default): the radius
        of the disc over which the flux each subtracted source left is
        measured, in fitted major-axis sigmas past the fitted centre's offset.
        A larger disc holds more of a source the fit under-reads but draws its
        background from farther out, where the map's own structure differs
        more; a smaller one cuts off the source's wings.  Rejected with a
        ``catalog``.  Recorded in
        ``source_subtraction_report.flux_left_radius_sigma``.
    max_sources
        Cap on the number of candidates fitted.  Those with the brightest pixel
        at ``frequency_hz`` are kept.  The others stay in the map, so the result
        is ``INCOMPLETE``.
    detection_peak_fraction
        Auto-detection uses a permissive *peak-pixel* threshold of
        ``detection_peak_fraction × flux_limit_jy`` to find candidates; the
        integrated fitted flux is then compared to ``flux_limit_jy`` before
        subtraction.  This captures resolved sources whose peak pixel holds
        only a fraction of their total flux.  Default 0.2.
    frequency_tolerance_hz
        Absolute tolerance (Hz) within which ``frequency_hz``, and each channel
        in a sampled catalogue spectrum, must match.  Default 1 Hz.  Recorded in
        the report.

    Returns
    -------
    SkyModel
        A new model with the HEALPix cube updated and provenance advertising
        the subtraction.

    Raises
    ------
    ValueError
        If the input does not carry a dense HEALPix payload; if ``gate_mode``
        is not one of the two modes; if ``frequency_hz`` matches no channel; if
        ``catalog`` has no point sources, or its sampled spectrum lacks a
        channel of the map; if a catalogue
        source above the threshold must be projected onto a map whose
        ``coordinate_frame`` has no ICRS transform here; or, under an
        explicit ``brightness_conversion="planck"``, if the input map has any
        pixel with ``T <= 0`` or a non-finite value, a subtracted pixel
        outside the inpaint mask is left without a positive intensity, or the
        finished (inpainted) map has any pixel with ``T <= 0``; if the
        inpainting arguments are missing or contradict each other.
    InpaintError
        A ``ValueError``: a hole has no known pixel around it, the harmonic fill
        did not converge, or a fill takes a pixel of a channel that was
        positive at every finite pixel to zero or below.

    Notes
    -----
    **Coordinate frames.**  A supplied ``catalog`` stores ICRS right
    ascension and declination.  On an ICRS map they are used as the pixel
    longitude and latitude directly.  On a Galactic map each catalogue
    direction is first transformed to Galactic ``(l, b)`` with astropy (a
    fixed rotation, exact to float64 rounding), so each source is searched
    for in the pixel that contains its true position.  Any other frame
    raises rather than reading RA/Dec as that frame's longitude and latitude.
    Everything after candidate selection -- the tangent-plane patch, the
    Gaussian fit, the subtraction and the inpainting -- works on the map's
    own pixel grid and involves no external direction, so it has no frame
    dependence; the same holds for auto-detection (``catalog=None``).  The
    same physical sky held in ICRS and in Galactic coordinates is pixelised
    on two different grids, so the two subtractions agree to the accuracy of
    the Gaussian fit on each grid, not pixel for pixel.

    **Brightness convention.**  Detection, fitting and subtraction all run in
    intensity (Jy per pixel), converted with the model's own
    ``brightness_conversion``.  Under the default Rayleigh-Jeans convention
    the conversion is linear and sign-preserving: negative pixels of a
    mean-subtracted or interferometric map are valid ``T_RJ`` values and are
    never clipped, and pixels no fit touched keep their input values exactly.
    Under an explicit Planck convention the subtracted map is validated and
    rejected loudly, never clipped, when it leaves the Planck domain.

    **Gate modes.**  A source may cross the threshold inside the band, and
    two readings are both legitimate:

    * ``"reference"``: one decision per source, from its flux at
      ``frequency_hz``.  A source that passes is subtracted and inpainted in
      every channel, including channels where it is fainter than the
      threshold.  A source that fails is left untouched in every channel,
      including channels where it is brighter.  Automatic detection looks at
      the ``frequency_hz`` channel only.  This is the rule of Remazeilles,
      Dickinson & Banday (2015) §3.
    * ``"per_channel"``: a separate decision in every channel, against that
      channel's own flux.  A source is subtracted and inpainted in exactly the
      channels where it passes, and automatic detection looks at every channel.
      A point catalogue added to such a map must be cut the same way;
      :func:`~radiosim.core.sky.prepare_sky_model` does it (a source enters
      channel ``k`` only where its own flux is at or above the threshold).

    With a catalogue the decision uses the catalogue's flux, otherwise the
    fitted Gaussian's integrated flux.  Under both modes the fit itself is joint
    over all channels, and a channel that fails the gate is neither subtracted
    nor inpainted: outside other sources' patches its pixels keep their input
    values exactly.

    **What the report covers.**  ``provenance.source_subtraction_report``
    accounts for every candidate in every channel as removed, below the
    threshold, or not removed.  The status is ``ABOVE_THRESHOLD`` only when no
    candidate is listed as not removed, and ``INCOMPLETE`` otherwise.  A
    candidate is listed when it was dropped by ``max_sources``, its patch was
    too small, its fit failed, ``flux_limit_jy`` or more of it is still in the
    map, or ``flux_limit_jy`` or more too much was taken out.  With a
    catalogue the last two use the net flux removed -- the subtracted Gaussian
    minus what inpainting put back in its core -- against the catalogue's flux
    in that channel, and the fitted Gaussian's flux outside the patch it was
    subtracted from.  A catalogue whose flux for a source differs from the
    map's by the threshold or more is therefore reported too: the report cannot
    tell that from a source left behind.  In automatic detection there is no
    reference flux and the fit cannot vouch for itself (its planar baseline can
    absorb part of the source), so the flux left is measured on the finished
    map: the map less a local background (the thin-plate spline through the
    known pixels around the disc, the surface of ``"minimum_curvature"``),
    summed over the pixels within the fitted centre's offset plus
    ``flux_left_radius_sigma`` fitted major-axis sigmas of the candidate and
    over its patch.  A fit whose width
    ended on its bound is judged the same way and named ``width_at_bound`` when
    not removed; a disc that would reach beyond 60 degrees, or around which
    the known pixels do not span a plane, is ``unmeasured``.  When the measuring
    disc (with a catalogue, the patch) holds pixels another candidate was
    subtracted from and the fluxes do not add up, the candidate is listed as
    ``blended``.  The report does not cover sources that were never
    candidates -- absent from the catalogue, or with a peak pixel below
    ``detection_peak_fraction`` of the threshold -- and in automatic detection
    the gate reads the fit, so it can count a source wider than the fit below
    the threshold and leave it whole.  The measured flux left is only as good
    as the local background: structure in the map around the disc moves it.

    **Inpainting.**  A hole is one connected set of filled pixels in one
    channel; channels are filled separately, each with its own mask.

    * ``"minimum_curvature"``: the minimum-curvature (thin-plate spline)
      surface of Remazeilles, Dickinson & Banday (2015) §3.4.2, which cites
      Franke (1982).  For each hole the unmasked pixels within 3 neighbour
      steps are the data; the spline, with its linear term and no smoothing,
      is solved on the plane tangent to the sphere at the hole's centre (the
      normalized mean of its pixel vectors).  A background that is a uniform
      slope on that plane is returned to rounding.  The paper does not say
      which known pixels its spline used; the 3-step ring is this
      implementation's choice.  The paper offers the spline as an alternative
      to Gaussian fitting; here it fills the core left after the fitted
      Gaussian is subtracted.
    * ``"harmonic"``: each hole starts at the mean of the known pixels
      bordering it; then the channel is taken to spherical harmonics up to
      ``inpaint_lmax`` and back (``healpy.map2alm`` with 3 Jacobi iterations)
      and only the hole pixels are replaced, until converged.  With ``d_k`` the
      largest change of a hole pixel in iteration ``k`` and ``rho = d_k /
      d_{k-1}``, converged means ``d_k · rho / (1 - rho) <= inpaint_rtol × s``,
      where ``s`` is the largest absolute value of the known pixels bordering
      the holes, or ``d_k`` below 100 float64 epsilons of ``s``.  Otherwise it
      raises after ``inpaint_max_iterations``.  The two-step estimate assumes
      the steps shrink geometrically and can stop early.  A map band-limited at
      ``inpaint_lmax`` is a fixed point; a hole much wider than the band limit
      resolves converges slowly or not at all.
    * ``"fitted_background"``: each filled pixel takes the planar background
      ``bx·x + by·y + c`` of its source's own Gaussian fit, evaluated on the
      fit's tangent plane; where cores overlap, the source with the nearest
      centre pixel.  A background that is a uniform slope on that plane is
      returned to the accuracy of the fit.

    Under every method a hole with no known pixel around it raises, and so
    does a fill that takes a pixel of a channel whose input was positive at
    every finite pixel to zero or below (NaN pixels of a partial-sky map are
    not judged; a channel with a finite pixel at or below zero is not
    checked).

    **Cost.** This routine runs one joint multi-frequency
    ``scipy.optimize.least_squares`` call per candidate (geometry shared
    across channels, amplitudes per-channel) — i.e. ``O(N_candidates)``
    nonlinear fits, not the ``O(N_candidates × N_freq)`` cost of the
    older per-channel implementation.  Cap the candidate list with
    ``max_sources=...`` or pre-filter with a higher ``flux_limit_jy``
    when many candidates are expected; a logger warning is emitted when
    the candidate count exceeds 1000.

    **Parallelism (``parallel``).** ``parallel=True`` runs the
    per-candidate joint fits on a :class:`ThreadPoolExecutor`
    (``min(os.cpu_count(), 8)`` threads); scipy MINPACK and the pure-numpy
    model evaluator both release the GIL.  Subtractions are applied
    serially in the input candidate order regardless of ``parallel``, so
    the two modes produce **bit-identical results** — ``parallel`` is
    purely a wall-clock speedup.
    """
    if sky.healpix is None:
        raise ValueError(
            "subtract_bright_sources requires a HEALPix payload; got a "
            "point-only model.  Use materialize_healpix_model(...) first."
        )
    healpix = sky.healpix
    _ = healpix.require_dense("subtract_bright_sources")
    mode = SubtractionGateMode(gate_mode)
    reference_channel = match_channel_index(
        healpix.frequencies,
        frequency_hz,
        tolerance_hz=frequency_tolerance_hz,
        label="subtract_bright_sources frequency_hz",
    )

    # Fitting geometry and alm-based inpainting (map2alm/alm2map) require RING-
    # ordered map rows. Normalize NEST inputs to RING for the duration; all
    # healpy calls below use nest=False explicitly, then restore ordering.
    restore_ordering = healpix.ordering
    if healpix.is_nested:
        healpix = healpix.reordered("ring")
        sky = sky.replace(healpix=healpix)

    nside = healpix.nside
    flux_left_radius_sigma = _resolve_flux_left_radius(
        flux_left_radius_sigma, detected=catalog is None
    )
    inpaint_settings = _resolve_inpaint_settings(
        inpaint_mask_sigma=inpaint_mask_sigma,
        inpaint_method=inpaint_method,
        inpaint_lmax=inpaint_lmax,
        inpaint_max_iterations=inpaint_max_iterations,
        inpaint_rtol=inpaint_rtol,
        nside=nside,
    )
    sigma_init = hp.nside2resol(nside) / _GAUSSIAN_FWHM_TO_SIGMA
    patch_radius = (
        float(patch_radius_rad)
        if patch_radius_rad is not None
        else 3.0 * hp.nside2resol(nside)
    )

    candidates = _select_subtraction_candidates(
        sky,
        reference_channel=reference_channel,
        flux_limit_jy=flux_limit_jy,
        gate_mode=mode,
        catalog=catalog,
        detection_peak_fraction=detection_peak_fraction,
        max_sources=max_sources,
        frequency_tolerance_hz=frequency_tolerance_hz,
        nest=False,
    )

    n_freq_total = int(healpix.frequencies.size)
    if int(candidates.pixels.size) > _SUBTRACT_FIT_COUNT_WARN_THRESHOLD:
        logger.warning(
            "subtract_bright_sources: about to run %d joint multi-frequency "
            "scipy.optimize.least_squares fits (one per candidate; geometry "
            "is shared across %d channel(s), amplitudes are per-channel). "
            "Pass max_sources=... to cap the candidate list, or filter by "
            "flux_limit_jy first.",
            int(candidates.pixels.size),
            n_freq_total,
        )

    healpix_out = healpix
    new_monopole = sky.provenance.monopole_k
    ledger = _SubtractionLedger(n_freq_total, nside)
    if candidates.pixels.size:
        new_maps, subtracted_flux_jy, inpaint_mask, ledger = (
            _fit_and_subtract_per_channel(
                sky,
                candidates,
                patch_radius=patch_radius,
                sigma_init=sigma_init,
                inpaint_mask_sigma=inpaint_mask_sigma,
                flux_limit_jy=flux_limit_jy,
                gate_mode=mode,
                reference_channel=reference_channel,
                flux_left_radius_sigma=flux_left_radius_sigma,
                parallel=parallel,
            )
        )

        if inpaint_settings is not None:
            inpaint_settings = _inpaint_subtracted(
                new_maps,
                input_maps=np.asarray(healpix.maps),
                inpaint_mask=inpaint_mask,
                settings=inpaint_settings,
                ledger=ledger,
                nside=nside,
                frequencies=healpix.frequencies,
                brightness_conversion=sky.brightness_conversion.value,
            )

        if sky.brightness_conversion.value == "planck":
            # Subtraction ran in intensity; the finished thermodynamic map must
            # still be inside the Planck domain everywhere (inpainting may ring).
            require_planck_temperatures(
                new_maps,
                context="subtract_bright_sources (subtracted and inpainted map)",
            )

        final_flux_jy = subtracted_flux_jy.copy()
        for channel in range(n_freq_total):
            filled = inpaint_mask[channel]
            if np.any(filled):
                final_flux_jy[channel, filled] = brightness_temp_to_flux_density(
                    new_maps[channel, filled],
                    frequency=float(healpix.frequencies[channel]),
                    solid_angle=pixel_solid_angle(nside),
                    method=sky.brightness_conversion.value,
                )
        _account_for_subtracted(
            ledger,
            subtracted_flux_jy=subtracted_flux_jy,
            final_flux_jy=final_flux_jy,
            flux_limit_jy=flux_limit_jy,
        )

        healpix_out = healpix.replace(
            maps=new_maps.astype(healpix.maps.dtype, copy=False),
        )
        if new_monopole is not None:
            new_monopole = float(np.mean(new_maps[0]))
    _record_dropped_candidates(candidates, ledger)
    if (
        inpaint_settings is not None
        and inpaint_settings.iterations is not None
        and len(inpaint_settings.iterations) != n_freq_total
    ):
        # No candidate was subtracted, so nothing was filled in any channel.
        inpaint_settings = InpaintSettings(
            method=inpaint_settings.method,
            mask_sigma=inpaint_settings.mask_sigma,
            lmax=inpaint_settings.lmax,
            rtol=inpaint_settings.rtol,
            max_iterations=inpaint_settings.max_iterations,
            iterations=(0,) * n_freq_total,
        )

    report = SourceSubtractionReport(
        candidate_origin="detection" if catalog is None else "catalog",
        coordinate_frame=healpix.coordinate_frame,
        channel_frequencies_hz=tuple(float(f) for f in healpix.frequencies),
        frequency_tolerance_hz=float(frequency_tolerance_hz),
        n_candidates=candidates.n_candidates,
        n_removed=tuple(ledger.removed.tolist()),
        n_below_threshold=tuple(ledger.below_threshold.tolist()),
        n_not_removed=tuple(ledger.not_removed.tolist()),
        inpaint=inpaint_settings,
        flux_left_radius_sigma=flux_left_radius_sigma,
        unremoved=tuple(ledger.unremoved),
    )
    if not report.is_complete:
        logger.warning(
            "subtract_bright_sources: source_subtraction=INCOMPLETE -- %s. See "
            "provenance.source_subtraction_report.unremoved.",
            report.summary(),
        )

    if restore_ordering != healpix_out.ordering:
        healpix_out = healpix_out.reordered(restore_ordering)
    old_prov = sky.provenance
    note = (
        f"subtracted>{flux_limit_jy:g}Jy@{frequency_hz / 1e6:.1f}MHz "
        f"gate_mode={mode.value} ({report.summary()})"
    )
    new_prov = old_prov.replace(
        monopole_k=new_monopole,
        source_subtraction=(
            SourceSubtractionStatus.ABOVE_THRESHOLD
            if report.is_complete
            else SourceSubtractionStatus.INCOMPLETE
        ),
        source_subtraction_threshold_jy=float(flux_limit_jy),
        source_subtraction_freq_hz=float(frequency_hz),
        source_subtraction_gate_mode=mode,
        source_subtraction_report=report,
        source_subtraction_method=(
            "gaussian_fit" if inpaint_settings is None else "gaussian_fit_inpaint"
        ),
        notes=f"{old_prov.notes} + {note}" if old_prov.notes else note,
    )
    return sky.replace(healpix=healpix_out, provenance=new_prov)
