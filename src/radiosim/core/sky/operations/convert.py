"""Bidirectional conversion between point-source and HEALPix representations.

Pure functions that accept and return raw numpy arrays. No SkyModel dependency.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from importlib import import_module
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import numpy.typing as npt

from ..containers import empty_source_arrays as _empty_source_arrays
from ..containers.constants import (
    brightness_temp_to_flux_density,
    flux_density_to_brightness_temp,
    rayleigh_jeans_factor,
    rayleigh_jeans_kelvin_per_jansky,
)
from ..containers.footprint import normalize_coordinate_frame, normalize_ordering
from ..containers.spectral import (
    apply_faraday_rotation,
    compute_spectral_scale,
)
from ..diagnostics.discovery import estimate_healpix_memory
from ..support.allocation import allocate_cube, ensure_scratch_dir, finalize_cube
from ..support.backend_helpers import maybe_asarray, sum_per_pixel, working_float_dtype
from ..support.frequencies import OffGridFrequencyError, match_channel_index
from ..support.healpix_geometry import pixel_solid_angle, point_to_pixel_tangent_angle
from ..support.healpy import lazy_healpy as hp
from ..support.precision import get_sky_storage_dtype

if TYPE_CHECKING:
    from radiosim.backends import ArrayBackend
    from radiosim.core.precision import PrecisionConfig

logger = logging.getLogger(__name__)

#: Polarization values whose magnitude is below this (Jy) are treated as
#: unpolarized when deciding whether to allocate Q/U/V maps. Replaces the
#: brittle ``!= 0.0`` float comparison (spec item F5).
_POLARIZATION_PRESENCE_ATOL: float = 1e-20


def _emitting_pixels(
    named_maps: list[tuple[str, np.ndarray | None]],
) -> npt.NDArray[np.intp]:
    """Return the pixels where any Stokes map is nonzero in any channel.

    A pixel that is exactly zero in every map carries no emission, so leaving
    it out changes no visibility. A non-finite or ``healpy.UNSEEN`` value is
    not a brightness and raises ``ValueError``.
    """
    emitting: npt.NDArray[np.bool_] | None = None
    for name, maps in named_maps:
        if maps is None:
            continue
        rows = np.atleast_2d(maps)
        bad = np.zeros(rows.shape[1], dtype=bool)
        nonzero = np.zeros(rows.shape[1], dtype=bool)
        for row in rows:
            bad |= ~np.isfinite(row) | np.asarray(hp.mask_bad(row))
            nonzero |= row != 0
        if np.any(bad):
            raise ValueError(
                f"HEALPix-to-point-source conversion: {int(bad.sum())} of "
                f"{bad.size} pixels of the {name} map are non-finite or "
                "healpy.UNSEEN, which is not a brightness. Leave unobserved "
                "pixels out of the map (HealpixData.hpx_inds) or set them to 0."
            )
        emitting = nonzero if emitting is None else emitting | nonzero
    assert emitting is not None
    return np.flatnonzero(emitting)


def healpix_map_to_point_arrays(
    temp_map: np.ndarray,
    frequency: float,
    brightness_conversion: str,
    healpix_q_maps: np.ndarray | None = None,
    healpix_u_maps: np.ndarray | None = None,
    healpix_v_maps: np.ndarray | None = None,
    observation_frequencies: np.ndarray | None = None,
    freq_index: int | None = None,
    healpix_maps: np.ndarray | None = None,
    coordinate_frame: str = "icrs",
    ref_freq_out: float | None = None,
    *,
    nest: bool = False,
    polarization_brightness_conversion: str = "rayleigh-jeans",
    warn: bool = True,
    backend: ArrayBackend | None = None,
    precision: PrecisionConfig | None = None,
) -> dict[str, np.ndarray]:
    """Convert a HEALPix brightness temperature map to columnar point-source arrays.

    Every pixel with emission is stored, whatever the sign of its Stokes I:
    zero and negative Rayleigh-Jeans temperatures (mean-subtracted or
    interferometric maps) are converted with their Q/U/V. Only a pixel that is
    exactly zero in every given map and channel is left out. A non-finite or
    ``healpy.UNSEEN`` pixel raises ``ValueError``, and so does any ``T <= 0``
    under an explicit ``brightness_conversion="planck"``. No flux limit is
    applied here; apply one in the caller.

    When ``healpix_maps`` (the Stokes I cube) is given, the sources carry the
    map's own values at every channel as per-channel tables, each converted at
    its own frequency, and no spectral law is fitted: ``spectral_index`` is 0
    and unused. Without the cube there is one plane, no table, and
    ``alpha=0``.

    Q/U are interpreted as IAU North-through-East components in the input
    map's tangent basis. Galactic inputs rotate into the ICRS tangent basis
    at each retained pixel centre, after brightness conversion and before
    storage casts. I and V are unchanged by this basis rotation.

    .. note::

       **Brightness-conversion asymmetry between I and Q/U/V.**  Stokes I
       is converted with the user-selected ``brightness_conversion`` method
       (``"rayleigh-jeans"`` by default, the convention radio maps in kelvin
       are written in; ``"planck"`` only for thermodynamic temperatures, and
       then every Stokes-I pixel must be finite and strictly positive or a
       ``ValueError`` is raised).  Stokes Q/U/V are converted with
       ``polarization_brightness_conversion`` which defaults to
       ``"rayleigh-jeans"`` because polarized brightness can legitimately
       be negative and the Planck inverse is undefined for non-positive
       arguments.  When Stokes I is explicitly Planck, the Planck and
       Rayleigh-Jeans conversions can disagree at the 5–15% level at
       ``ν ≲ 100 MHz`` for cold pixels; a polarized HEALPix→point round-trip
       then shifts fractional polarization by roughly that fraction.  Pass
       ``polarization_brightness_conversion="planck"`` to use the same
       method for I and Q/U/V; this requires every Q/U/V pixel to be
       strictly positive and will ``ValueError`` otherwise.

    Parameters
    ----------
    temp_map : np.ndarray
        Brightness temperature map in Kelvin (reference frequency slice).
    frequency : float
        Frequency in Hz for T_b -> Jy conversion (reference frequency).
    brightness_conversion : str
        Conversion method for Stokes I: ``"planck"`` or ``"rayleigh-jeans"``.
    healpix_q_maps : np.ndarray or None
        Stokes Q maps, shape ``(n_freq, npix)`` or None.
    healpix_u_maps : np.ndarray or None
        Stokes U maps, shape ``(n_freq, npix)`` or None.
    healpix_v_maps : np.ndarray or None
        Stokes V maps, shape ``(n_freq, npix)`` or None.
    observation_frequencies : np.ndarray or None
        Frequency array in Hz, used to find freq_index if not given.
    freq_index : int or None
        Index into the (n_freq, npix) polarization arrays. If None and
        ``observation_frequencies`` is provided, it is the channel that is
        ``frequency`` by the D10 frequency-match rule (1 Hz absolute); a
        ``frequency`` between channels or outside them raises
        :class:`~radiosim.core.sky.support.frequencies.OffGridFrequencyError`.
        Given together with ``observation_frequencies``, that channel must
        itself match ``frequency``, so a plane is never converted at, or
        labelled with, another channel's frequency.
    healpix_maps : np.ndarray or None
        Full Stokes I brightness temperature cube, shape ``(n_freq, npix)``,
        whose channels are ``observation_frequencies`` (required with it). It
        becomes the per-channel flux table, and the Q/U/V maps become the
        per-channel Stokes tables.
    coordinate_frame : {"icrs", "galactic"}, default "icrs"
        Coordinate frame of the input HEALPix pixel indexing. Returned point
        coordinates and linear-polarization components are always ICRS.
    ref_freq_out : float or None
        Reference frequency stored in the output ``ref_freq`` array.
        Defaults to ``frequency`` if not given.
    polarization_brightness_conversion : {"rayleigh-jeans", "planck"}, default "rayleigh-jeans"
        Brightness-conversion method for Stokes Q/U/V.  See the note above.
    precision : PrecisionConfig or None
        Storage precision for the returned point arrays. When ``None`` the
        arrays are float64 (positions, flux, Stokes, ref_freq). When given,
        positions are float64 (the phase path) and
        flux/Stokes use ``precision.sky_model.flux`` so a
        point→HEALPix→point round-trip preserves the caller's dtype policy;
        ``ref_freq`` is float64 under every preset.

    Returns
    -------
    dict
        TypedDict with keys: ``"ra_rad"``, ``"dec_rad"``, ``"flux"``,
        ``"spectral_index"``, ``"ref_freq"``, ``"stokes_q"``, ``"stokes_u"``,
        ``"stokes_v"``, each of shape ``(N,)`` where N is the number of pixels
        kept, and, when ``healpix_maps`` is given, ``"channel_frequencies"``
        (``(n_freq,)``, ascending) with ``"per_channel_flux"`` and, for the
        Stokes maps given, ``"per_channel_stokes_q"``, ``"..._u"`` and
        ``"..._v"`` (``(n_freq, N)``). Optional columns are ``None`` when
        absent.
    """
    if precision is None:
        from radiosim.core.precision import PrecisionConfig

        precision = PrecisionConfig.double()
    pol_method = str(polarization_brightness_conversion).lower()
    if pol_method not in {"rayleigh-jeans", "planck"}:
        raise ValueError(
            "polarization_brightness_conversion must be 'rayleigh-jeans' or "
            f"'planck', got {polarization_brightness_conversion!r}."
        )
    pos_dtype = get_sky_storage_dtype(precision, "source_positions", np.float64)
    flux_dtype = get_sky_storage_dtype(precision, "flux", np.float64)
    si_dtype = get_sky_storage_dtype(precision, "spectral_index", np.float64)

    npix = len(temp_map)
    nside = hp.npix2nside(npix)
    omega = pixel_solid_angle(nside)
    ref_freq_val = ref_freq_out if ref_freq_out is not None else frequency
    frame = normalize_coordinate_frame(coordinate_frame)

    if healpix_maps is not None and observation_frequencies is None:
        raise ValueError(
            "healpix_map_to_point_arrays: healpix_maps needs the frequency of "
            "each channel; pass observation_frequencies."
        )
    fi = freq_index
    if observation_frequencies is not None:
        channels = np.asarray(observation_frequencies, dtype=np.float64)
        matched = match_channel_index(
            channels, frequency, label="healpix_map_to_point_arrays frequency"
        )
        if fi is None:
            fi = matched
        elif int(fi) != matched:
            raise OffGridFrequencyError(
                f"healpix_map_to_point_arrays: freq_index {int(fi)} is the "
                f"{float(channels[int(fi)]):.17g} Hz channel, but frequency is "
                f"{float(frequency):.17g} Hz (channel {matched}); a plane is "
                "converted only at its own frequency."
            )

    given = [
        name
        for name, maps in (
            ("healpix_q_maps", healpix_q_maps),
            ("healpix_u_maps", healpix_u_maps),
            ("healpix_v_maps", healpix_v_maps),
        )
        if maps is not None
    ]
    if given and fi is None:
        raise ValueError(
            f"healpix_map_to_point_arrays: {', '.join(given)} hold one map per "
            "channel, and nothing says which channel temp_map is. Pass "
            "freq_index, or observation_frequencies to match it by frequency."
        )

    # Rayleigh-Jeans is linear and sign-preserving; Planck rejects (never
    # zeroes) any pixel with T <= 0 or a non-finite value.
    # float64, or the map's own dtype when it is wider (float128 maps).
    temp_values = np.asarray(temp_map)
    temp_values = temp_values.astype(working_float_dtype(temp_values), copy=False)
    flux_jy = brightness_temp_to_flux_density(
        temp_values,
        frequency,
        omega,
        method=brightness_conversion,
        dtype=temp_values.dtype,
    )

    def _used_rows(maps: np.ndarray | None) -> np.ndarray | None:
        if maps is None or healpix_maps is not None:
            return maps
        return maps[fi] if fi is not None else None

    valid_idx = _emitting_pixels(
        [
            ("Stokes I", temp_map),
            ("Stokes I", healpix_maps),
            ("Stokes Q", _used_rows(healpix_q_maps)),
            ("Stokes U", _used_rows(healpix_u_maps)),
            ("Stokes V", _used_rows(healpix_v_maps)),
        ]
    )
    if len(valid_idx) == 0:
        logger.warning("No pixels with emission in HEALPix map")
        return _empty_source_arrays()

    theta, phi = hp.pix2ang(nside, valid_idx, nest=nest)
    lat_rad = np.pi / 2 - theta
    galactic_tangent_angle: npt.NDArray[np.float64] | None = None
    if frame == "galactic":
        SkyCoord: Any = import_module("astropy.coordinates").SkyCoord

        galactic = SkyCoord(l=phi, b=lat_rad, unit="rad", frame="galactic")
        icrs = galactic.icrs
        ra_rad = icrs.ra.rad
        dec_rad = icrs.dec.rad
        if healpix_q_maps is not None or healpix_u_maps is not None:
            from radiosim.core.apparent_tangents import (
                icrs_unit_vectors,
                spherical_tangent_basis,
            )

            # Galactic->ICRS is a rigid rotation: rotate Galactic North itself
            # and read its position angle, North through East, in the ICRS
            # basis that the source's RA names. The position angle towards the
            # distant pole loses precision as the pole comes closer.
            _, _, galactic_north = icrs_unit_vectors(galactic)
            _, icrs_east, icrs_north = spherical_tangent_basis(
                cast(npt.NDArray[np.float64], ra_rad),
                cast(npt.NDArray[np.float64], dec_rad),
            )
            galactic_tangent_angle = np.asarray(
                np.arctan2(
                    np.sum(galactic_north * icrs_east, axis=-1),
                    np.sum(galactic_north * icrs_north, axis=-1),
                ),
                dtype=np.float64,
            )
    else:
        ra_rad = phi
        dec_rad = lat_rad
    flux_ref = flux_jy[valid_idx]
    n = len(valid_idx)

    if healpix_maps is None and warn:
        logger.warning(
            "HEALPix-to-point-source conversion of one map plane: no spectrum is "
            "given, so every source gets alpha=0 (flat). Pass healpix_maps and "
            "observation_frequencies to carry the map's own spectrum."
        )

    # Position quantization warning
    resol_arcmin = np.degrees(hp.nside2resol(nside)) * 60
    if warn:
        logger.warning(
            "HEALPix-to-point-source conversion: source positions are quantized "
            "to pixel centers (nside=%d, angular resolution ~%.2f arcmin). "
            "Sub-pixel positions from the original catalog are lost.",
            nside,
            resol_arcmin,
        )

    # Stokes Q/U/V conversion: by default Rayleigh-Jeans (linear,
    # sign-preserving) because polarized brightness can legitimately be
    # negative and the inverse Planck law is undefined for non-positive
    # arguments.  Override with polarization_brightness_conversion="planck"
    # to use the same non-linear conversion as Stokes I — only valid when
    # every Q/U/V pixel is strictly positive (e.g. Stokes-I-only maps in
    # which Q/U/V are not actually polarized observables).
    def _convert_pol_slice(
        temp_slice: np.ndarray, name: str, freq_hz: float
    ) -> np.ndarray:
        if pol_method == "planck":
            if np.any(temp_slice <= 0):
                raise ValueError(
                    "polarization_brightness_conversion='planck' requires "
                    f"strictly positive {name} values; got values <= 0 (Planck "
                    "is undefined for non-positive arguments).  Use "
                    "'rayleigh-jeans' for sign-preserving linear conversion."
                )
            return brightness_temp_to_flux_density(
                temp_slice, freq_hz, omega, method="planck", dtype=temp_slice.dtype
            )
        return temp_slice * rayleigh_jeans_factor(
            freq_hz, omega, dtype=temp_slice.dtype
        )

    def _pol_plane(channel: int | None, freq_hz: float) -> tuple[np.ndarray, ...]:
        """Return the kept pixels' Q, U and V (Jy) in one channel."""
        planes: list[np.ndarray] = []
        for name, maps in (
            ("Stokes Q", healpix_q_maps),
            ("Stokes U", healpix_u_maps),
            ("Stokes V", healpix_v_maps),
        ):
            planes.append(
                np.zeros(n, dtype=np.float64)
                if maps is None or channel is None
                else _convert_pol_slice(
                    maps[channel][valid_idx].astype(working_float_dtype(maps)),
                    name,
                    freq_hz,
                )
            )
        stokes_q, stokes_u, stokes_v = planes
        if galactic_tangent_angle is not None:
            from radiosim.core.polarization_transport import transport_linear_stokes

            # Rotate the native-frame flux densities, not temperatures:
            # explicit Planck conversion is nonlinear. Use full precision
            # before storage casts; an omitted Q or U map supplies zero.
            stokes_q, stokes_u = transport_linear_stokes(
                stokes_q, stokes_u, galactic_tangent_angle, xp=np
            )
        return stokes_q, stokes_u, stokes_v

    stokes_q, stokes_u, stokes_v = _pol_plane(fi, frequency)

    # --- Per-channel tables: the map's own values, no fitted law ---
    tables: dict[str, np.ndarray | None] = {
        "per_channel_flux": None,
        "per_channel_stokes_q": None,
        "per_channel_stokes_u": None,
        "per_channel_stokes_v": None,
        "channel_frequencies": None,
    }
    if healpix_maps is not None:
        channels = np.asarray(observation_frequencies, dtype=np.float64)
        # HEALPix channels may be stored in any order; a table is ascending.
        order = np.argsort(channels)
        shape = (len(order), n)
        has_linear = healpix_q_maps is not None or healpix_u_maps is not None
        flux_table = np.empty(shape, dtype=flux_dtype)
        q_table = np.empty(shape, dtype=flux_dtype) if has_linear else None
        u_table = np.empty(shape, dtype=flux_dtype) if has_linear else None
        v_table = (
            np.empty(shape, dtype=flux_dtype) if healpix_v_maps is not None else None
        )
        for row, channel in enumerate(order):
            freq_hz = float(channels[channel])
            flux_table[row] = brightness_temp_to_flux_density(
                healpix_maps[channel][valid_idx].astype(
                    working_float_dtype(healpix_maps)
                ),
                freq_hz,
                omega,
                method=brightness_conversion,
                dtype=working_float_dtype(healpix_maps),
            )
            if q_table is None and v_table is None:
                continue
            q_row, u_row, v_row = _pol_plane(int(channel), freq_hz)
            if q_table is not None and u_table is not None:
                q_table[row], u_table[row] = q_row, u_row
            if v_table is not None:
                v_table[row] = v_row
        tables = {
            "per_channel_flux": flux_table,
            "per_channel_stokes_q": q_table,
            "per_channel_stokes_u": u_table,
            "per_channel_stokes_v": v_table,
            "channel_frequencies": channels[order],
        }

    return {
        "ra_rad": ra_rad.astype(pos_dtype),
        "dec_rad": dec_rad.astype(pos_dtype),
        "flux": flux_ref.astype(flux_dtype),
        "spectral_index": np.zeros(n, dtype=si_dtype),
        "ref_freq": np.full(n, ref_freq_val, dtype=np.float64),
        "stokes_q": stokes_q.astype(flux_dtype),
        "stokes_u": stokes_u.astype(flux_dtype),
        "stokes_v": stokes_v.astype(flux_dtype),
        "rotation_measure": None,
        "major_arcsec": None,
        "minor_arcsec": None,
        "pa_deg": None,
        "spectral_coeffs": None,
        "ordinary_polynomial_mask": None,
        "fixed_polarization_mask": None,
        **tables,
    }


def bin_per_channel_flux(
    ipix: np.ndarray,
    per_channel_flux: np.ndarray,
    channel_frequencies: np.ndarray | None,
    freq: float,
    npix: int,
    *,
    backend: ArrayBackend | None = None,
) -> np.ndarray:
    """Bin per-channel flux tables into a HEALPix flux density map.

    Selects the tabulated channel that is ``freq`` (the D10 frequency-match
    rule; an off-grid ``freq`` raises) and accumulates the resulting
    per-source flux into HEALPix pixels via ``bincount``.

    Parameters
    ----------
    ipix : np.ndarray
        HEALPix pixel index for each source, shape ``(N_sources,)``.
    per_channel_flux : np.ndarray
        Flux density in Jy at each tabulated channel, shape
        ``(N_channels, N_sources)``.
    channel_frequencies : np.ndarray or None
        Tabulated channel frequencies in Hz, shape ``(N_channels,)``.
    freq : float
        Observation frequency in Hz.
    npix : int
        Total number of HEALPix pixels.

    Returns
    -------
    np.ndarray
        Flux density map in Jy, shape ``(npix,)``.
    """
    if channel_frequencies is None:
        raise ValueError("per-channel flux binning requires channel_frequencies.")
    xp = np if backend is None else backend.xp
    idx = match_channel_index(
        channel_frequencies, freq, label="per-channel flux binning"
    )
    flux_f = xp.asarray(
        per_channel_flux[idx], dtype=working_float_dtype(per_channel_flux)
    )
    return sum_per_pixel(ipix, flux_f, npix, backend)


def bin_scaled_flux(
    ipix: np.ndarray,
    flux: np.ndarray,
    spectral_index: np.ndarray,
    spectral_coeffs: np.ndarray | None,
    freq: float,
    ref_frequency: float | np.ndarray,
    npix: int,
    *,
    scale: np.ndarray | None = None,
    backend: ArrayBackend | None = None,
) -> np.ndarray:
    """Bin spectrally scaled point sources into a HEALPix flux density map.

    Computes the spectral scaling factor for each source (or uses a
    pre-computed ``scale``) and accumulates the scaled flux into HEALPix
    pixels via ``bincount``.

    Parameters
    ----------
    ipix : np.ndarray
        HEALPix pixel index for each source, shape ``(N_sources,)``.
    flux : np.ndarray
        Reference flux density in Jy, shape ``(N_sources,)``.
    spectral_index : np.ndarray
        Spectral index, shape ``(N_sources,)``.
    spectral_coeffs : np.ndarray or None
        Log-polynomial coefficients, shape ``(N_sources, N_terms)``.
    freq : float
        Observation frequency in Hz.
    ref_frequency : float or np.ndarray
        Reference frequency in Hz (scalar or per-source).
    npix : int
        Total number of HEALPix pixels.
    scale : np.ndarray or None, optional
        Pre-computed spectral scale factor, shape ``(N_sources,)``.
        When provided, skips redundant ``compute_spectral_scale`` call.

    Returns
    -------
    np.ndarray
        Flux density map in Jy, shape ``(npix,)``.
    """
    xp = np if backend is None else backend.xp
    if scale is None:
        scale = compute_spectral_scale(
            spectral_index, spectral_coeffs, freq, ref_frequency, xp=xp
        )
    flux_f = xp.asarray(flux, dtype=working_float_dtype(flux)) * scale
    return sum_per_pixel(ipix, flux_f, npix, backend)


# =============================================================================
# point_sources_to_healpix_maps — grouped inputs + per-channel helpers
# =============================================================================


@dataclass(frozen=True)
class PointSourceHealpixInputs:
    """Point-source arrays and spectral data for point-to-HEALPix conversion."""

    ra_rad: np.ndarray
    dec_rad: np.ndarray
    flux: np.ndarray
    spectral_index: np.ndarray
    spectral_coeffs: np.ndarray | None
    stokes_q: np.ndarray | None
    stokes_u: np.ndarray | None
    stokes_v: np.ndarray | None
    rotation_measure: np.ndarray | None
    ref_frequency: float | np.ndarray
    per_channel_flux: np.ndarray | None = None
    per_channel_stokes_q: np.ndarray | None = None
    per_channel_stokes_u: np.ndarray | None = None
    per_channel_stokes_v: np.ndarray | None = None
    channel_frequencies: np.ndarray | None = None


@dataclass(frozen=True)
class HealpixConversionConfig:
    """HEALPix geometry and output policy for point-source conversion."""

    nside: int
    frequencies: np.ndarray
    brightness_conversion: str
    coordinate_frame: str = "icrs"
    ordering: str = "ring"
    output_dtype: npt.DTypeLike = np.float32
    memmap_path: str | None = None
    polarization_brightness_conversion: str = "rayleigh-jeans"


@dataclass(frozen=True)
class _SourceInputs:
    """Reference-frequency per-source arrays cast to the active backend.

    All arrays are backend arrays (float64, or wider when the stored column
    is wider: ``extended``); the optional ones stay ``None``
    when the caller supplied nothing. ``ipix`` is the HEALPix pixel index of
    each source. ``ref_frequency`` is scalar-or-per-source.
    """

    ipix: np.ndarray
    polarization_angle: np.ndarray | None
    flux: np.ndarray
    spectral_index: np.ndarray
    spectral_coeffs: np.ndarray | None
    ref_frequency: np.ndarray
    stokes_q: np.ndarray | None
    stokes_u: np.ndarray | None
    stokes_v: np.ndarray | None
    rotation_measure: np.ndarray | None
    n_sources: int


@dataclass(frozen=True)
class _PerChannelInputs:
    """Per-channel (spectrum table) per-source arrays cast to the backend.

    All entries are ``None`` unless the caller supplied a per-channel
    spectrum. ``channel_frequencies`` stays numpy (used only for the
    channel-match lookups, not arithmetic on the backend).
    """

    flux: np.ndarray | None
    stokes_q: np.ndarray | None
    stokes_u: np.ndarray | None
    stokes_v: np.ndarray | None
    channel_frequencies: np.ndarray | None

    @property
    def active(self) -> bool:
        return self.flux is not None and self.channel_frequencies is not None


@dataclass(frozen=True)
class _ChannelConfig:
    """Shared geometry / method configuration for one HEALPix channel build."""

    nside: int
    npix: int
    omega_pixel: float
    output_dtype: npt.DTypeLike
    brightness_conversion: str
    pol_method: str


def _cast_inputs_to_backend(
    *,
    ipix: np.ndarray,
    polarization_angle: np.ndarray | None,
    flux: np.ndarray,
    spectral_index: np.ndarray,
    spectral_coeffs: np.ndarray | None,
    ref_frequency: float | np.ndarray,
    stokes_q: np.ndarray | None,
    stokes_u: np.ndarray | None,
    stokes_v: np.ndarray | None,
    rotation_measure: np.ndarray | None,
    per_channel_flux: np.ndarray | None,
    per_channel_stokes_q: np.ndarray | None,
    per_channel_stokes_u: np.ndarray | None,
    per_channel_stokes_v: np.ndarray | None,
    channel_frequencies: np.ndarray | None,
    n_sources: int,
    backend: ArrayBackend | None,
) -> tuple[_SourceInputs, _PerChannelInputs]:
    """Cast every per-source array to the active backend once.

    Routes the repeated ``None if x is None else backend.asarray(x)`` ternary
    through :func:`maybe_asarray` (spec item B1) and packs the result into the
    two grouped-input dataclasses consumed by the channel builders.
    """

    def _wide(x: Any) -> Any:
        # float64, or the column's own dtype when it is wider (``extended``).
        return None if x is None else working_float_dtype(x)

    sources = _SourceInputs(
        ipix=ipix,
        polarization_angle=maybe_asarray(backend, polarization_angle, dtype=np.float64),
        flux=maybe_asarray(backend, flux, dtype=_wide(flux)),
        spectral_index=maybe_asarray(
            backend, spectral_index, dtype=_wide(spectral_index)
        ),
        spectral_coeffs=maybe_asarray(
            backend, spectral_coeffs, dtype=_wide(spectral_coeffs)
        ),
        ref_frequency=maybe_asarray(backend, ref_frequency, dtype=np.float64),
        stokes_q=maybe_asarray(backend, stokes_q, dtype=_wide(stokes_q)),
        stokes_u=maybe_asarray(backend, stokes_u, dtype=_wide(stokes_u)),
        stokes_v=maybe_asarray(backend, stokes_v, dtype=_wide(stokes_v)),
        rotation_measure=maybe_asarray(
            backend, rotation_measure, dtype=_wide(rotation_measure)
        ),
        n_sources=n_sources,
    )
    per_channel = _PerChannelInputs(
        flux=maybe_asarray(backend, per_channel_flux, dtype=_wide(per_channel_flux)),
        stokes_q=maybe_asarray(
            backend, per_channel_stokes_q, dtype=_wide(per_channel_stokes_q)
        ),
        stokes_u=maybe_asarray(
            backend, per_channel_stokes_u, dtype=_wide(per_channel_stokes_u)
        ),
        stokes_v=maybe_asarray(
            backend, per_channel_stokes_v, dtype=_wide(per_channel_stokes_v)
        ),
        channel_frequencies=channel_frequencies,
    )
    return sources, per_channel


def _compute_stokes_i_channel(
    freq: float,
    sources: _SourceInputs,
    per_channel: _PerChannelInputs,
    cfg: _ChannelConfig,
    backend: ArrayBackend | None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Build the Stokes-I brightness-temperature row for one channel.

    Returns ``(temp_out, scale)`` where ``temp_out`` is the length-``npix``
    K row (``cfg.output_dtype``) and ``scale`` is the per-source spectral
    scale used by the polarization builder (``None`` on the per-channel path,
    which does not share a scale).
    """
    xp = np if backend is None else backend.xp
    to_numpy = np.asarray if backend is None else backend.to_numpy

    if per_channel.active:
        scale = None
        flux_map = bin_per_channel_flux(
            sources.ipix,
            per_channel.flux,
            per_channel.channel_frequencies,
            float(freq),
            cfg.npix,
            backend=backend,
        )
    else:
        scale = compute_spectral_scale(
            sources.spectral_index,
            sources.spectral_coeffs,
            float(freq),
            sources.ref_frequency,
            xp=xp,
        )
        flux_map = bin_scaled_flux(
            sources.ipix,
            sources.flux,
            sources.spectral_index,
            sources.spectral_coeffs,
            float(freq),
            sources.ref_frequency,
            cfg.npix,
            scale=scale,
            backend=backend,
        )

    # Empty pixels hold exactly 0 Jy and become exactly 0 K. Rayleigh-Jeans is
    # linear and sign-preserving; the Planck inverse rejects a negative or
    # non-finite binned flux instead of zeroing it.
    flux_map_np = to_numpy(flux_map)
    temp_out = flux_density_to_brightness_temp(
        flux_map_np,
        float(freq),
        cfg.omega_pixel,
        method=cfg.brightness_conversion,
        dtype=working_float_dtype(flux_map_np),
        zero_flux_is_empty=True,
    ).astype(cfg.output_dtype)
    return temp_out, scale


def _pol_flux_map_to_K(
    flux_map: np.ndarray,
    name: str,
    freq_hz: float,
    rj_inv: Any,
    cfg: _ChannelConfig,
    backend: ArrayBackend | None,
) -> np.ndarray:
    """Convert a per-pixel Stokes Q/U/V flux map (Jy) to brightness T (K).

    Default Rayleigh-Jeans is linear and sign-preserving; ``"planck"``
    matches Stokes I but requires the per-pixel binned flux to be strictly
    positive.
    """
    to_numpy = np.asarray if backend is None else backend.to_numpy
    flux_map_np = to_numpy(flux_map)
    if cfg.pol_method == "planck":
        if np.any(flux_map_np <= 0):
            raise ValueError(
                "polarization_brightness_conversion='planck' requires "
                f"strictly positive {name} flux per pixel; got values <= 0 "
                f"after binning at {freq_hz / 1e6:.3f} MHz. Use "
                "'rayleigh-jeans' for sign-preserving linear conversion."
            )
        return flux_density_to_brightness_temp(
            flux_map_np,
            freq_hz,
            cfg.omega_pixel,
            method="planck",
            dtype=working_float_dtype(flux_map_np),
        )
    return flux_map_np * rj_inv


def _compute_stokes_pol_channel(
    freq: float,
    scale: np.ndarray | None,
    sources: _SourceInputs,
    per_channel: _PerChannelInputs,
    cfg: _ChannelConfig,
    backend: ArrayBackend | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build the Stokes Q/U/V brightness-temperature rows for one channel.

    Returns ``(q_row, u_row, v_row)``, each length-``npix`` in
    ``cfg.output_dtype``. ``scale`` is the per-source Stokes-I spectral scale
    (used by the Faraday-rotation path); it is ``None`` on the per-channel
    path which reads flux directly from the spectrum table.
    """
    xp = np if backend is None else backend.xp
    freq_hz = float(freq)
    rj_inv = rayleigh_jeans_kelvin_per_jansky(
        freq_hz,
        cfg.omega_pixel,
        dtype=working_float_dtype(
            sources.stokes_q,
            sources.stokes_u,
            sources.stokes_v,
            per_channel.stokes_q,
            per_channel.stokes_u,
            per_channel.stokes_v,
        ),
    )

    if per_channel.active:
        ch_idx = match_channel_index(
            per_channel.channel_frequencies,
            freq_hz,
            label="per-channel polarization",
        )
        # A table without Q/U (or V) gives them at no frequency; the reference
        # values may stand in only when they are zero (owner decision D24: a
        # 'fractional' statement is made explicit before reaching here).
        if per_channel.stokes_q is not None and per_channel.stokes_u is not None:
            q_flux = xp.asarray(
                per_channel.stokes_q[ch_idx],
                dtype=working_float_dtype(per_channel.stokes_q),
            )
            u_flux = xp.asarray(
                per_channel.stokes_u[ch_idx],
                dtype=working_float_dtype(per_channel.stokes_u),
            )
        else:
            for name, values in (("Q", sources.stokes_q), ("U", sources.stokes_u)):
                if values is not None and bool(xp.any(values != 0)):
                    raise ValueError(
                        f"Sampled spectrum without Q/U tables but a nonzero "
                        f"reference Stokes {name}: state PointSpectrum."
                        "polarization_from_reference or give explicit tables."
                    )
            q_flux = xp.zeros(sources.n_sources)
            u_flux = xp.zeros(sources.n_sources)
        if per_channel.stokes_v is not None:
            v_flux = xp.asarray(
                per_channel.stokes_v[ch_idx],
                dtype=working_float_dtype(per_channel.stokes_v),
            )
        else:
            if sources.stokes_v is not None and bool(xp.any(sources.stokes_v != 0)):
                raise ValueError(
                    "Sampled spectrum without a V table but a nonzero reference "
                    "Stokes V: state PointSpectrum.polarization_from_reference or "
                    "give an explicit table."
                )
            v_flux = xp.zeros(sources.n_sources)
    else:
        q_flux, u_flux = apply_faraday_rotation(
            sources.stokes_q,
            sources.stokes_u,
            sources.rotation_measure,
            freq_hz,
            sources.ref_frequency,
            scale,
            xp=xp,
        )
        v_flux = sources.stokes_v * scale

    if sources.polarization_angle is not None:
        from radiosim.core.polarization_transport import transport_linear_stokes

        q_flux, u_flux = transport_linear_stokes(
            q_flux, u_flux, sources.polarization_angle, xp=xp
        )

    q_map = sum_per_pixel(sources.ipix, q_flux, cfg.npix, backend)
    u_map = sum_per_pixel(sources.ipix, u_flux, cfg.npix, backend)
    v_map = sum_per_pixel(sources.ipix, v_flux, cfg.npix, backend)

    q_row = _pol_flux_map_to_K(q_map, "Stokes Q", freq_hz, rj_inv, cfg, backend).astype(
        cfg.output_dtype
    )
    u_row = _pol_flux_map_to_K(u_map, "Stokes U", freq_hz, rj_inv, cfg, backend).astype(
        cfg.output_dtype
    )
    v_row = _pol_flux_map_to_K(v_map, "Stokes V", freq_hz, rj_inv, cfg, backend).astype(
        cfg.output_dtype
    )
    return q_row, u_row, v_row


def _has_polarization(
    stokes_q: np.ndarray | None,
    stokes_u: np.ndarray | None,
    stokes_v: np.ndarray | None,
) -> bool:
    """Decide whether any source carries meaningful polarization.

    Uses a magnitude tolerance (:data:`_POLARIZATION_PRESENCE_ATOL`) instead
    of a brittle ``!= 0.0`` exact comparison (spec item F5), so floating-point
    dust (e.g. a ``1e-30`` Stokes Q) does not force a full Q/U/V allocation.
    """
    if stokes_q is None or stokes_u is None or stokes_v is None:
        return False
    atol = _POLARIZATION_PRESENCE_ATOL
    return bool(
        np.any(np.abs(stokes_q) > atol)
        or np.any(np.abs(stokes_u) > atol)
        or np.any(np.abs(stokes_v) > atol)
    )


def _point_sources_to_healpix_maps_impl(
    sources: PointSourceHealpixInputs,
    config: HealpixConversionConfig,
    *,
    backend: ArrayBackend | None = None,
) -> tuple[
    np.ndarray,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    dict[str, int],
]:
    """Convert point sources to multi-frequency HEALPix brightness temperature maps.

    Vectorized implementation: uses ``np.bincount`` for O(N_sources) memory per
    frequency channel instead of a Python loop over sources.

    Parameters
    ----------
    ra_rad, dec_rad : np.ndarray
        Source coordinates in radians, shape ``(N_sources,)``.
    flux : np.ndarray
        Reference flux density in Jy, shape ``(N_sources,)``.
    spectral_index : np.ndarray
        Spectral index, shape ``(N_sources,)``.
    spectral_coeffs : np.ndarray or None
        Log-polynomial coefficients, shape ``(N_sources, N_terms)``.
    stokes_q, stokes_u, stokes_v : np.ndarray or None
        Stokes polarization, shape ``(N_sources,)``.
    rotation_measure : np.ndarray or None
        Rotation measure in rad/m^2, shape ``(N_sources,)``.
    nside : int
        HEALPix NSIDE parameter.
    frequencies : np.ndarray
        Array of frequencies in Hz.
    ref_frequency : float or np.ndarray
        Reference frequency in Hz. Can be a scalar (shared by all sources)
        or a per-source array of shape ``(N_sources,)`` for correct spectral
        scaling of sources from different catalogs.
    brightness_conversion : str
        ``"planck"`` or ``"rayleigh-jeans"``.
    coordinate_frame : {"icrs", "galactic"}, default "icrs"
        Coordinate frame of the target HEALPix pixel indexing. Input point
        coordinates and Q/U are always interpreted as ICRS. Each source's
        evaluated Q/U is rotated into the map frame's basis (for Galactic
        targets) and parallel-transported along the great circle to its
        pixel's centre, in whose basis a map's Q/U are written, before
        binning and brightness conversion. I/V are unchanged.
    ordering : {"ring", "nest"}, default "ring"
        HEALPix pixel ordering for ``ang2pix`` and the output map layout.
    output_dtype : DTypeLike, default np.float32
        Dtype for output HEALPix arrays. Use ``precision.sky_model.get_dtype("healpix_maps")``
        to respect the user's precision configuration.

    .. note::

       **Brightness-conversion asymmetry between I and Q/U/V.**  Stokes I
       uses ``brightness_conversion`` (Rayleigh-Jeans by default; an
       explicit ``"planck"`` maps an empty 0 Jy pixel to 0 K and rejects a
       negative or non-finite binned flux).  Stokes Q/U/V use
       ``polarization_brightness_conversion`` which defaults to
       ``"rayleigh-jeans"`` because Q/U/V can be negative and the inverse
       Planck law is undefined for non-positive arguments.  When Stokes I is
       explicitly Planck the two conventions can differ by 5–15% at
       ``ν ≲ 100 MHz``; a polarized point→HEALPix→point round-trip then
       changes fractional polarization by roughly that amount.
       Pass ``polarization_brightness_conversion="planck"`` to use the same
       conversion for I and Q/U/V; this requires every binned Q/U/V
       per-pixel sum to be strictly positive and will ``ValueError``
       otherwise.

    Returns
    -------
    i_maps : np.ndarray
        Stokes I brightness temperature maps, shape ``(n_freq, npix)``.
    q_maps : np.ndarray or None
        Stokes Q maps (K), shape ``(n_freq, npix)``, or None.
    u_maps : np.ndarray or None
        Stokes U maps (K), shape ``(n_freq, npix)``, or None.
    v_maps : np.ndarray or None
        Stokes V maps (K), shape ``(n_freq, npix)``, or None.
    collision_stats : dict
        ``{"n_sources": int, "n_collisions": int, "n_merged": int}`` —
        number of pixels that received multiple sources (``n_collisions``)
        and the total source count whose identities were merged
        (``n_merged``).  Both are ``0`` when every source landed in its
        own pixel.  Useful for downstream provenance tagging.
    """
    ra_rad = sources.ra_rad
    dec_rad = sources.dec_rad
    flux = sources.flux
    spectral_index = sources.spectral_index
    spectral_coeffs = sources.spectral_coeffs
    stokes_q = sources.stokes_q
    stokes_u = sources.stokes_u
    stokes_v = sources.stokes_v
    rotation_measure = sources.rotation_measure
    ref_frequency = sources.ref_frequency
    per_channel_flux = sources.per_channel_flux
    per_channel_stokes_q = sources.per_channel_stokes_q
    per_channel_stokes_u = sources.per_channel_stokes_u
    per_channel_stokes_v = sources.per_channel_stokes_v
    channel_frequencies = sources.channel_frequencies

    nside = config.nside
    frequencies = config.frequencies
    brightness_conversion = config.brightness_conversion
    coordinate_frame = config.coordinate_frame
    output_dtype = config.output_dtype
    memmap_path = config.memmap_path

    ra_rad = sources.ra_rad
    dec_rad = sources.dec_rad
    flux = sources.flux
    spectral_index = sources.spectral_index
    spectral_coeffs = sources.spectral_coeffs
    stokes_q = sources.stokes_q
    stokes_u = sources.stokes_u
    stokes_v = sources.stokes_v
    rotation_measure = sources.rotation_measure
    ref_frequency = sources.ref_frequency
    per_channel_flux = sources.per_channel_flux
    per_channel_stokes_q = sources.per_channel_stokes_q
    per_channel_stokes_u = sources.per_channel_stokes_u
    per_channel_stokes_v = sources.per_channel_stokes_v
    channel_frequencies = sources.channel_frequencies

    nside = config.nside
    frequencies = config.frequencies
    brightness_conversion = config.brightness_conversion
    coordinate_frame = config.coordinate_frame
    output_dtype = config.output_dtype
    memmap_path = config.memmap_path

    pol_method = str(config.polarization_brightness_conversion).lower()
    if pol_method not in {"rayleigh-jeans", "planck"}:
        raise ValueError(
            "polarization_brightness_conversion must be 'rayleigh-jeans' or "
            f"'planck', got {config.polarization_brightness_conversion!r}."
        )

    npix = hp.nside2npix(nside)
    n_freq = len(frequencies)
    n_sources = len(ra_rad)

    if n_sources == 0:
        empty = np.zeros((n_freq, npix), dtype=output_dtype)
        return (
            empty,
            None,
            None,
            None,
            {"n_sources": 0, "n_collisions": 0, "n_merged": 0},
        )

    omega_pixel = pixel_solid_angle(nside)
    frame = normalize_coordinate_frame(coordinate_frame)
    ordering = normalize_ordering(config.ordering)
    nest = ordering == "nest"

    has_pol = _has_polarization(stokes_q, stokes_u, stokes_v)
    if per_channel_flux is not None and channel_frequencies is not None:
        # Match the sampled evaluator's admission rules: Q/U are paired,
        # while V is independently optional. Reference values can be zero
        # even when another channel carries meaningful polarization.
        sampled_stokes: list[np.ndarray] = []
        if per_channel_stokes_q is not None and per_channel_stokes_u is not None:
            sampled_stokes.extend((per_channel_stokes_q, per_channel_stokes_u))
        if per_channel_stokes_v is not None:
            sampled_stokes.append(per_channel_stokes_v)
        has_pol = has_pol or any(
            bool(np.any(np.abs(values) > _POLARIZATION_PRESENCE_ATOL))
            for values in sampled_stokes
        )
    n_stokes = 4 if has_pol else 1
    mem_info = estimate_healpix_memory(nside, n_freq, output_dtype, n_stokes)
    logger.info(
        f"Creating {n_freq} HEALPix maps (nside={nside}, "
        f"stokes={'IQUV' if has_pol else 'I'}): "
        f"~{mem_info['total_mb']:.1f} MB"
    )

    if frame == "galactic":
        SkyCoord: Any = import_module("astropy.coordinates").SkyCoord

        galactic = SkyCoord(ra=ra_rad, dec=dec_rad, unit="rad", frame="icrs").galactic
        lon_rad = galactic.l.rad
        lat_rad = galactic.b.rad
    else:
        lon_rad = ra_rad
        lat_rad = dec_rad

    ipix = hp.ang2pix(nside, np.pi / 2 - lat_rad, lon_rad, nest=nest)
    polarization_angle = (
        point_to_pixel_tangent_angle(
            ra_rad, dec_rad, ipix, nside, coordinate_frame=frame, nest=nest
        )
        if has_pol
        else None
    )
    collision_stats = _collision_stats(ipix, n_sources, nside)

    cfg = _ChannelConfig(
        nside=nside,
        npix=npix,
        omega_pixel=omega_pixel,
        output_dtype=output_dtype,
        brightness_conversion=brightness_conversion,
        pol_method=pol_method,
    )
    backend_sources, per_channel = _cast_inputs_to_backend(
        ipix=ipix,
        polarization_angle=polarization_angle,
        flux=flux,
        spectral_index=spectral_index,
        spectral_coeffs=spectral_coeffs,
        ref_frequency=ref_frequency,
        stokes_q=stokes_q,
        stokes_u=stokes_u,
        stokes_v=stokes_v,
        rotation_measure=rotation_measure,
        per_channel_flux=per_channel_flux,
        per_channel_stokes_q=per_channel_stokes_q,
        per_channel_stokes_u=per_channel_stokes_u,
        per_channel_stokes_v=per_channel_stokes_v,
        channel_frequencies=channel_frequencies,
        n_sources=n_sources,
        backend=backend,
    )

    scratch = ensure_scratch_dir(memmap_path) if memmap_path is not None else None
    i_arr = allocate_cube((n_freq, npix), output_dtype, scratch, "i_maps")
    q_arr = (
        allocate_cube((n_freq, npix), output_dtype, scratch, "q_maps")
        if has_pol
        else None
    )
    u_arr = (
        allocate_cube((n_freq, npix), output_dtype, scratch, "u_maps")
        if has_pol
        else None
    )
    v_arr = (
        allocate_cube((n_freq, npix), output_dtype, scratch, "v_maps")
        if has_pol
        else None
    )

    for fi, freq in enumerate(frequencies):
        temp_out, scale = _compute_stokes_i_channel(
            freq, backend_sources, per_channel, cfg, backend
        )
        i_arr[fi] = temp_out
        if has_pol:
            q_row, u_row, v_row = _compute_stokes_pol_channel(
                freq, scale, backend_sources, per_channel, cfg, backend
            )
            q_arr[fi] = q_row
            u_arr[fi] = u_row
            v_arr[fi] = v_row

    logger.info(
        f"Converted {n_sources} point sources to {n_freq} HEALPix maps "
        f"({frequencies[0] / 1e6:.1f}-{frequencies[-1] / 1e6:.1f} MHz)"
    )

    # Flush and re-open read-only if memmap-backed.
    i_arr = finalize_cube(i_arr)
    if q_arr is not None:
        q_arr = finalize_cube(q_arr)
    if u_arr is not None:
        u_arr = finalize_cube(u_arr)
    if v_arr is not None:
        v_arr = finalize_cube(v_arr)

    return i_arr, q_arr, u_arr, v_arr, collision_stats


def point_sources_to_healpix_maps(
    sources: PointSourceHealpixInputs,
    config: HealpixConversionConfig,
    *,
    backend: ArrayBackend | None = None,
) -> tuple[
    np.ndarray,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    dict[str, int],
]:
    """Convert point sources to HEALPix maps using grouped inputs."""
    return _point_sources_to_healpix_maps_impl(sources, config, backend=backend)


def _collision_stats(ipix: np.ndarray, n_sources: int, nside: int) -> dict[str, int]:
    """Count pixel collisions and warn when source identities are merged."""
    _unique_pixels, _counts = np.unique(ipix, return_counts=True)
    _multi = _counts > 1
    n_collisions = int(np.sum(_multi))
    n_merged = int(np.sum(_counts[_multi])) if n_collisions else 0
    if n_collisions:
        logger.warning(
            "HEALPix pixelization: %d sources were merged into %d pixels "
            "(out of %d total sources). Individual source identities and "
            "per-source spectral indices are irreversibly combined. "
            "Increase nside (currently %d) to reduce merging.",
            n_merged,
            n_collisions,
            n_sources,
            nside,
        )
    return {
        "n_sources": int(n_sources),
        "n_collisions": n_collisions,
        "n_merged": n_merged,
    }
