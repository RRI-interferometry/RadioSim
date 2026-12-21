"""Functional sky-model operations.

These helpers keep mutation-free transformations and memory-management
operations outside ``SkyModel`` itself.
"""

from __future__ import annotations

import logging
import os
import tempfile
import warnings
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

from ..containers import (
    HealpixData,
    MonopoleConvention,
    PointSpectrum,
)
from ..containers.constants import BrightnessConversion
from ..containers.spectral import per_source_reference_frequencies
from ..support.allocation import allocate_cube, finalize_cube
from ..support.frequencies import validate_observation_frequencies
from ..support.healpy import lazy_healpy as hp
from ..support.point_builder import point_source_data_from_mapping
from .convert import (
    HealpixConversionConfig,
    PointSourceHealpixInputs,
    healpix_map_to_point_arrays,
    point_sources_to_healpix_maps,
)

if TYPE_CHECKING:
    from radiosim.backends import ArrayBackend

    from ..containers.model import SkyModel

logger = logging.getLogger(__name__)


def materialize_healpix_model(
    sky: SkyModel,
    *,
    nside: int,
    frequencies: Sequence[float] | np.ndarray | None = None,
    ordering: str = "ring",
    memmap_path: str | None = None,
    backend: ArrayBackend | None = None,
) -> SkyModel:
    """Materialize a HEALPix payload from a point-source payload.

    The result is a HEALPix-only model: the new map replaces the point payload
    it was made from. A model holding both would carry the same emission twice,
    because a hybrid sky is the sum of its two payloads. ``sky`` itself is not
    changed, so keep it when the point sources are still needed.

    Each source's Q/U is parallel-transported along the great circle to its
    pixel's centre, in whose North/East basis a map's Q/U are written.

    A model that also holds a HEALPix map is refused, because the result has
    room for one map: ``prepare_sky_model`` bins the sources into that map.

    Extended Gaussian components are rejected: this operation bins delta
    sources into pixels and cannot render their widths or position angles.
    Keep extended components in a point-source or hybrid representation.
    Morphology with both widths exactly zero is treated as a delta source.

    Active per-channel Stokes tables participate in polarization detection even
    when reference Q/U/V are all zero. Sampled Q/U are a pair; sampled V is
    independently optional. A table without Q/U or V and a nonzero reference
    value carries a ``polarization_from_reference`` statement and is made
    explicit first; a piecewise spectrum, validity bounds or a polarization
    table is evaluated on ``frequencies`` (out of bounds raises).

    Stokes I uses ``sky.brightness_conversion``.  Stokes Q/U/V use
    ``sky.polarization_brightness_conversion`` (defaults to Rayleigh-Jeans
    because polarized brightness can be negative; the Planck inverse is
    undefined for non-positive arguments).  Set the policy on the model
    itself via ``sky.replace(polarization_brightness_conversion="planck")``
    when you need Stokes-I-style non-linear conversion for polarised maps.

    ``ordering`` selects RING (default) or NEST pixel indexing for the
    output cube; it is threaded through ``ang2pix`` and stored on the
    resulting :class:`~.containers.HealpixData`.
    """
    if sky.point is None:
        raise ValueError(
            "No point sources available for conversion. "
            "Load a point-source model first, for example with "
            "radiosim.core.sky.loaders.load_gleam()."
        )
    if sky.healpix is not None:
        raise ValueError(
            "materialize_healpix_model converts a point-source model, and this "
            "model also holds a HEALPix map, which the result would not contain. "
            "Use prepare_sky_model([sky], representation='healpix_map', ...) to "
            "bin the sources into the model's own map, or "
            "sky.replace(healpix=None) to convert the sources alone."
        )

    sky.point.reject_gaussian_rasterization("materialize_healpix_model")
    sky.point.reject_ordinary_polynomial("materialize_healpix_model")
    sky.point.reject_fixed_polarization("materialize_healpix_model")
    if frequencies is None:
        raise ValueError("Explicit 'frequencies' in Hz are required.")
    frequencies = validate_observation_frequencies(
        frequencies,
        label="materialize_healpix_model frequencies",
    )

    if len(sky.point.ra_rad) == 0:
        raise ValueError(
            f"Point-source model {sky.model_name!r} holds 0 sources, so there is "
            "nothing to convert to a HEALPix map. Check the flux limit, region "
            "and row selection it was loaded with."
        )

    # A piecewise spectrum, bounds, a polarization table or a 'fractional'
    # table is evaluated exactly on the requested channels.
    point = sky.point.sampled_at(frequencies)
    effective_ref_freq = per_source_reference_frequencies(point)

    spectrum = point.spectrum
    if sky.coherent_brightness_conversion:
        # Force Rayleigh-Jeans for both I and Q/U/V — the only convention
        # that handles the negative values polarised brightness can take
        # and the only one that gives a bit-exact HEALPix↔point round
        # trip for I.
        i_method = "rayleigh-jeans"
        pol_method = "rayleigh-jeans"
    else:
        i_method = sky.brightness_conversion.value
        pol_method = sky.polarization_brightness_conversion.value
    conversion_sources = PointSourceHealpixInputs(
        ra_rad=point.ra_rad,
        dec_rad=point.dec_rad,
        flux=point.flux,
        spectral_index=point.spectral_index,
        spectral_coeffs=point.spectral_coeffs,
        stokes_q=point.stokes_q,
        stokes_u=point.stokes_u,
        stokes_v=point.stokes_v,
        rotation_measure=(
            point.polarization.rotation_measure
            if point.polarization is not None
            else None
        ),
        ref_frequency=effective_ref_freq,
        per_channel_flux=spectrum.flux if spectrum is not None else None,
        per_channel_stokes_q=spectrum.stokes_q if spectrum is not None else None,
        per_channel_stokes_u=spectrum.stokes_u if spectrum is not None else None,
        per_channel_stokes_v=spectrum.stokes_v if spectrum is not None else None,
        channel_frequencies=spectrum.frequencies if spectrum is not None else None,
    )
    conversion_config = HealpixConversionConfig(
        nside=nside,
        frequencies=frequencies,
        brightness_conversion=BrightnessConversion(i_method),
        coordinate_frame="icrs",
        ordering=ordering,
        output_dtype=sky._healpix_dtype(),
        memmap_path=memmap_path,
        polarization_brightness_conversion=pol_method,
    )
    i_maps, q_maps, u_maps, v_maps, collision_stats = point_sources_to_healpix_maps(
        conversion_sources,
        conversion_config,
        backend=backend,
    )

    new_healpix = HealpixData(
        maps=i_maps,
        nside=nside,
        frequencies=frequencies,
        coordinate_frame="icrs",
        ordering=ordering,
        q_maps=q_maps,
        u_maps=u_maps,
        v_maps=v_maps,
        i_brightness_conversion=i_method,
        q_brightness_conversion=pol_method,
        u_brightness_conversion=pol_method,
        v_brightness_conversion=pol_method,
    )

    # Record pixel collisions in provenance.notes so a downstream consumer
    # can detect — programmatically — that per-source identities were
    # merged into individual pixels (and therefore that per-source spectral
    # indices, source IDs, etc. cannot be recovered).
    new_prov = sky.provenance
    n_merged = collision_stats.get("n_merged", 0)
    n_sources = collision_stats.get("n_sources", 0)
    if n_merged > 0 and n_sources > 0:
        pct = n_merged / n_sources
        note = f"pixel_collisions={n_merged}/{n_sources} ({pct:.2%}) at nside={nside}"
        merged_notes = (
            f"{sky.provenance.notes}; {note}" if sky.provenance.notes else note
        )
        new_prov = sky.provenance.replace(notes=merged_notes)

    return sky.replace(point=None, healpix=new_healpix, provenance=new_prov)


def _lossy_conversion_frequency(
    frequency: float | None,
    model_reference_frequency: float | None,
    channels: np.ndarray,
) -> float:
    """The frequency (Hz) whose map becomes the point fluxes.

    ``frequency`` if given, else the model's reference frequency, else the
    map's only channel. A map of several channels with neither is refused:
    no channel is chosen for the caller.
    """
    chosen = frequency if frequency is not None else model_reference_frequency
    if chosen is None:
        if len(channels) != 1:
            shown = ", ".join(f"{float(f):.6g}" for f in channels[:6])
            raise ValueError(
                "HEALPix-to-point-source conversion needs the frequency whose map "
                f"becomes the point fluxes: the map has {len(channels)} channels "
                f"({shown}{', ...' if len(channels) > 6 else ''} Hz) and the model "
                "states no reference_frequency. Pass frequency= (Hz) to "
                "materialize_point_sources_model, or to prepare_sky_model with "
                "allow_lossy=True."
            )
        chosen = float(channels[0])
    chosen = float(chosen)
    if not (np.isfinite(chosen) and chosen > 0.0):
        raise ValueError(
            "HEALPix-to-point-source conversion needs a positive, finite frequency "
            f"(Hz), got {chosen!r}."
        )
    return chosen


def materialize_point_sources_model(
    sky: SkyModel,
    frequency: float | None = None,
    flux_limit: float = 0.0,
    *,
    lossy: bool = False,
    backend: ArrayBackend | None = None,
) -> SkyModel:
    """Materialize a point-source payload from a HEALPix payload.

    The result is a point-only model: the new sources replace the map they were
    made from. A model holding both would carry the same emission twice,
    because a hybrid sky is the sum of its two payloads. ``sky`` itself is not
    changed, so keep it when the map is still needed.

    Every pixel with emission becomes one source at the pixel centre, whatever
    the sign of its Stokes I, with its Q/U/V; only a pixel that is exactly zero
    in every map and channel is left out. A non-finite or ``healpy.UNSEEN``
    pixel raises ``ValueError``. A positive ``flux_limit`` (Jy) keeps only the
    sources with Stokes I at or above it at the reference channel, so it also
    removes zero and negative ones.

    The sources carry the map's own Stokes values at every channel in a
    :class:`~radiosim.core.sky.containers.PointSpectrum`. No spectral law is
    fitted, so they have no value between or outside the map's channels: asking
    for one raises. The ``mmode`` solver refuses sampled spectra
    (``mmode_public_spectrum``), these included.

    The reference fluxes are read from the map channel that is ``frequency`` (Hz);
    without it, the channel that is the model's ``reference_frequency``;
    without either, the map's only channel. The channel is found by the D10
    frequency-match rule (1 Hz absolute): a frequency between channels or
    outside the cube raises
    :class:`~radiosim.core.sky.support.frequencies.OffGridFrequencyError`
    (resample the cube first with
    :func:`~radiosim.core.sky.operations.frequency_grid.resample_sky_frequencies`).
    The channel's own frequency converts its temperature to Jy and becomes the
    sources' reference frequency. A map of several channels with neither
    frequency raises ``ValueError``, as does a frequency that is not positive
    and finite.

    Raw Galactic Q/U are rotated from the map's IAU tangent basis into the
    ICRS basis of the returned point coordinates. I and V are invariant under
    this rotation. Existing restrictions on dropping attached native
    polarization evidence still apply.

    Stokes I uses ``sky.brightness_conversion``.  Stokes Q/U/V use
    ``sky.polarization_brightness_conversion`` (defaults to Rayleigh-Jeans
    because polarized brightness can be negative).  Set the policy on the
    model itself via
    ``sky.replace(polarization_brightness_conversion="planck")`` when you
    need Stokes-I-style non-linear conversion for polarised maps.
    """
    if sky.point is not None:
        logger.info(
            "materialize_point_sources_model: model already has a point payload; "
            "returning it unchanged (no HEALPix-to-point conversion performed)."
        )
        return sky

    if sky.healpix is None:
        raise ValueError("No HEALPix payload available for conversion.")
    if not lossy:
        raise ValueError(
            "HEALPix-to-point-source conversion is lossy. "
            "Call materialize_point_sources_model(..., lossy=True) to opt in."
        )

    healpix = sky.healpix.to_dense() if sky.healpix.is_sparse else sky.healpix
    n_freq = len(healpix.frequencies)
    resolve_freq = _lossy_conversion_frequency(
        frequency, sky.reference_frequency, healpix.frequencies
    )
    resol_arcmin = float(hp.nside2resol(healpix.nside, arcmin=True))
    warnings.warn(
        f"HEALPix-to-point-source conversion is lossy: positions are "
        f"quantized to pixel centers (nside={healpix.nside}, "
        f"~{resol_arcmin:.1f}' resolution) and the sources have values "
        f"only at the map's {n_freq} channel(s). Use 'healpix_map' mode for "
        f"full-fidelity diffuse emission.",
        stacklevel=2,
    )

    # D10: the requested frequency must be one of the map's channels (within
    # the match tolerance); the channel's own frequency then converts its
    # temperature and labels the result, so data and label never disagree.
    fi = healpix.resolve_frequency_index(resolve_freq)
    resolve_freq = float(healpix.frequencies[fi])
    temp_map = healpix.maps[fi]
    if sky.coherent_brightness_conversion:
        i_conversion: BrightnessConversion | str = "rayleigh-jeans"
        pol_conversion = "rayleigh-jeans"
    else:
        i_conversion = sky.brightness_conversion
        pol_conversion = sky.polarization_brightness_conversion.value
    arrays = healpix_map_to_point_arrays(
        temp_map,
        resolve_freq,
        i_conversion,
        healpix_q_maps=healpix.q_maps,
        healpix_u_maps=healpix.u_maps,
        healpix_v_maps=healpix.v_maps,
        observation_frequencies=healpix.frequencies,
        freq_index=fi,
        healpix_maps=healpix.maps,
        coordinate_frame=healpix.coordinate_frame,
        ref_freq_out=resolve_freq,
        nest=healpix.is_nested,
        polarization_brightness_conversion=pol_conversion,
        warn=False,
        backend=backend,
        precision=sky.precision,
    )
    spectrum = None
    if arrays["per_channel_flux"] is not None:
        spectrum = PointSpectrum(
            flux=arrays["per_channel_flux"],
            frequencies=arrays["channel_frequencies"],
            stokes_q=arrays["per_channel_stokes_q"],
            stokes_u=arrays["per_channel_stokes_u"],
            stokes_v=arrays["per_channel_stokes_v"],
        )
    new_point = point_source_data_from_mapping(
        {
            "ra_rad": arrays["ra_rad"],
            "dec_rad": arrays["dec_rad"],
            "flux": arrays["flux"],
            "spectral_index": arrays["spectral_index"],
            "stokes_q": arrays["stokes_q"],
            "stokes_u": arrays["stokes_u"],
            "stokes_v": arrays["stokes_v"],
            "ref_freq": arrays["ref_freq"],
            "rotation_measure": arrays["rotation_measure"],
            "major_arcsec": arrays["major_arcsec"],
            "minor_arcsec": arrays["minor_arcsec"],
            "pa_deg": arrays["pa_deg"],
            "spectral_coeffs": arrays["spectral_coeffs"],
            "spectrum": spectrum,
        },
        precision=sky.precision,
    )
    if flux_limit > 0:
        new_point = new_point.masked(new_point.flux >= flux_limit)

    # Update provenance: the new point catalog has *no* sub-pixel positional
    # information.  Its effective angular resolution is the HEALPix pixel
    # size at the nside used during conversion.  Without this update,
    # downstream code that trusts ``angular_resolution_rad`` would still see
    # the original diffuse template's resolution band, which no longer
    # describes the quantized point catalog we just produced.
    pixel_resolution_rad = float(hp.nside2resol(healpix.nside))
    new_prov = sky.provenance.replace(
        angular_resolution_rad=(pixel_resolution_rad, float(np.pi)),
    )

    return sky.replace(point=new_point, healpix=None, provenance=new_prov)


def with_memmap_backing(
    sky: SkyModel,
    path: str | None = None,
) -> SkyModel:
    """Return a copy with HEALPix maps backed by memory-mapped files.

    The maps go to new files in ``path`` (a new temporary directory when it is
    omitted). Files already there are left alone, whichever model wrote them, so
    one directory can hold several models; delete files you no longer need.
    """
    if sky.healpix is None:
        raise ValueError(
            "No HEALPix maps to back with memmap. Materialize a HEALPix payload first."
        )

    if path is None:
        path = tempfile.mkdtemp(prefix="radiosim_memmap_")

    os.makedirs(path, exist_ok=True)

    def _to_memmap(arr: np.ndarray, name: str) -> np.ndarray:
        n_freq, n_pix = arr.shape
        cube = allocate_cube((n_freq, n_pix), arr.dtype, path, name, zero_fill=False)
        cube[:] = arr
        return finalize_cube(cube)

    healpix = sky.healpix.replace(
        maps=_to_memmap(sky.healpix.maps, "i_maps"),
        q_maps=(
            _to_memmap(sky.healpix.q_maps, "q_maps")
            if sky.healpix.q_maps is not None
            else None
        ),
        u_maps=(
            _to_memmap(sky.healpix.u_maps, "u_maps")
            if sky.healpix.u_maps is not None
            else None
        ),
        v_maps=(
            _to_memmap(sky.healpix.v_maps, "v_maps")
            if sky.healpix.v_maps is not None
            else None
        ),
    )

    return sky.replace(healpix=healpix)


# =============================================================================
# Monopole bookkeeping operations
# =============================================================================


def _coerce_monopole_convention(
    convention: MonopoleConvention | str,
) -> MonopoleConvention:
    if isinstance(convention, MonopoleConvention):
        return convention
    return MonopoleConvention(convention)


def with_monopole(
    sky: SkyModel,
    value_k: float,
    convention: MonopoleConvention | str = MonopoleConvention.ABSOLUTE_NO_CMB,
) -> SkyModel:
    """Return a new :class:`SkyModel` with ``value_k`` added to the sky monopole.

    For HEALPix payloads, ``value_k`` is added uniformly to every pixel of
    the Stokes-I cube (Q/U/V are zero-mean by construction and are not
    touched).  For pure point-source payloads the map arrays are unchanged —
    only the provenance is updated to advertise the new monopole.

    Parameters
    ----------
    sky
        Input sky model.
    value_k
        Brightness-temperature monopole to add, in Kelvin.
    convention
        Monopole convention to declare on the returned model.  Use
        :class:`MonopoleConvention.ABSOLUTE_WITH_CMB` when re-adding the CMB,
        :class:`MonopoleConvention.ABSOLUTE_NO_CMB` otherwise.

    Returns
    -------
    SkyModel
        A new model with the DC level shifted and provenance updated.
    """
    convention = _coerce_monopole_convention(convention)
    if np.ndim(value_k) != 0:
        raise TypeError(
            "with_monopole(value_k=...) must be a scalar (a uniform DC shift "
            "applied to every pixel of the Stokes-I cube); received an "
            f"array-like with shape {np.asarray(value_k).shape}.  Did you "
            "intend to pass a per-channel mean?  with_monopole only supports "
            "a single full-sky scalar."
        )
    value_k = float(value_k)
    if sky.provenance.is_partial_sky:
        raise ValueError(
            "with_monopole requires a full-sky model; partial-sky products do "
            "not have a well-defined global monopole."
        )

    old_prov = sky.provenance
    old_monopole = old_prov.monopole_k
    new_monopole = old_monopole + value_k if old_monopole is not None else value_k
    new_prov = old_prov.replace(
        monopole_convention=convention,
        monopole_k=new_monopole,
    )

    if sky.healpix is None:
        return sky.replace(provenance=new_prov)

    new_maps = sky.healpix.maps + np.asarray(value_k, dtype=sky.healpix.maps.dtype)
    new_healpix = sky.healpix.replace(maps=new_maps)
    return sky.replace(healpix=new_healpix, provenance=new_prov)


def with_monopole_subtracted(sky: SkyModel) -> SkyModel:
    """Return a new :class:`SkyModel` with the per-frequency Stokes-I mean removed.

    For HEALPix payloads, the pixel-weighted mean of each frequency channel is
    subtracted from the Stokes-I cube (Q/U/V channels are left untouched —
    they are already mean-zero by construction).  For pure point-source
    payloads only the provenance is updated (no array modification).  In
    both cases the returned model's ``provenance.monopole_convention`` becomes
    :class:`MonopoleConvention.MEAN_SUBTRACTED` and ``monopole_k`` is set to 0.

    Raises
    ------
    ValueError
        If the input model already has ``monopole_convention = MEAN_SUBTRACTED``
        (idempotent subtraction on an already-zero-mean sky is a user error).
    """
    if sky.provenance.monopole_convention is MonopoleConvention.MEAN_SUBTRACTED:
        raise ValueError(
            "SkyModel is already mean-subtracted "
            "(provenance.monopole_convention=MEAN_SUBTRACTED); "
            "with_monopole_subtracted would subtract the mean twice."
        )
    if sky.provenance.is_partial_sky:
        raise ValueError(
            "with_monopole_subtracted requires a full-sky model; partial-sky "
            "products do not have a well-defined global monopole."
        )

    new_prov = sky.provenance.replace(
        monopole_convention=MonopoleConvention.MEAN_SUBTRACTED,
        monopole_k=0.0,
    )

    if sky.healpix is None:
        return sky.replace(provenance=new_prov)

    # A plain mean over stored pixels equals the solid-angle average only on a
    # full-sky grid (HEALPix pixels are equal-area). Reject sparse cubes rather
    # than silently averaging over a pixel subset.
    _ = sky.healpix.require_dense("with_monopole_subtracted")

    maps = sky.healpix.maps
    # Per-channel pixel-area-weighted mean: pixels are equal-area on the HEALPix
    # grid so a plain mean over stored pixels is the correct solid-angle average.
    means = maps.mean(axis=1, keepdims=True)
    new_maps = maps - means.astype(maps.dtype)

    new_healpix = sky.healpix.replace(maps=new_maps)
    return sky.replace(healpix=new_healpix, provenance=new_prov)
