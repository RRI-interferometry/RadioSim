"""HEALPix regridding and shared frequency-grid helpers."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

from ..containers import PointSourceData
from ..containers.constants import (
    BrightnessConversion,
    brightness_temp_to_flux_density,
    flux_density_to_brightness_temp,
)
from ..support.frequencies import (
    OffGridFrequencyError,
    validate_observation_frequencies,
)
from ..support.healpix_geometry import pixel_solid_angle
from ..support.healpy import lazy_healpy as hp

if TYPE_CHECKING:
    from ..containers.model import SkyModel


def _format_healpix_freq_grid(frequencies: np.ndarray) -> str:
    """Return a compact human-readable summary of a frequency grid."""
    freqs = np.asarray(frequencies, dtype=np.float64)
    if freqs.size == 0:
        return "0 channels"
    if freqs.size == 1:
        return f"1 channel ({freqs[0] / 1e6:.3f} MHz)"
    return f"{len(freqs)} channels ({freqs[0] / 1e6:.3f}–{freqs[-1] / 1e6:.3f} MHz)"


def _resolve_requested_healpix_frequencies(
    frequencies: Sequence[float] | np.ndarray | None,
) -> np.ndarray | None:
    """Resolve an explicit frequency request to a concrete array."""
    if frequencies is None:
        return None
    return validate_observation_frequencies(
        frequencies,
        label="requested HEALPix frequencies",
    )


def _resolve_common_healpix_frame(models: list[SkyModel]) -> str:
    """Return the shared HEALPix frame or raise on mismatches."""
    frames = {m.healpix.coordinate_frame for m in models if m.healpix is not None}
    if not frames:
        return "icrs"
    if len(frames) != 1:
        raise ValueError(
            "Cannot combine HEALPix models with different coordinate_frame "
            f"values: {sorted(frames)}."
        )
    return next(iter(frames))


def _resolve_common_healpix_ordering(models: list[SkyModel]) -> str:
    """Return the shared HEALPix ordering or raise on mismatches."""
    orderings = {m.healpix.ordering for m in models if m.healpix is not None}
    if not orderings:
        return "ring"
    if len(orderings) != 1:
        raise ValueError(
            "Cannot combine HEALPix models with different ordering "
            f"values: {sorted(orderings)}. Reorder one model with "
            "``HealpixData.reordered(...)`` before combining."
        )
    return next(iter(orderings))


def _point_source_healpix_indices(
    point: PointSourceData,
    nside: int,
    *,
    coordinate_frame: str,
    nest: bool = False,
) -> np.ndarray:
    if coordinate_frame == "galactic":
        from astropy.coordinates import SkyCoord

        galactic = SkyCoord(
            ra=point.ra_rad,
            dec=point.dec_rad,
            unit="rad",
            frame="icrs",
        ).galactic
        lon_rad = galactic.l.rad
        lat_rad = galactic.b.rad
    else:
        lon_rad = point.ra_rad
        lat_rad = point.dec_rad
    return hp.ang2pix(nside, np.pi / 2 - lat_rad, lon_rad, nest=nest)


def _validate_requested_healpix_grid(
    models: list[SkyModel],
    nside: int | None,
    frequencies: np.ndarray | None,
) -> None:
    """Reject requests that would silently ignore an existing HEALPix grid."""
    healpix_models = [m for m in models if m.healpix is not None]
    if not healpix_models:
        return

    ref_model = healpix_models[0]
    assert ref_model.healpix is not None
    ref_nside = ref_model.healpix.nside
    ref_freqs = np.asarray(ref_model.healpix.frequencies)

    if nside is not None and nside != ref_nside:
        raise ValueError(
            "Requested HEALPix nside does not match the existing HEALPix payload: "
            f"requested nside={nside}, but model '{ref_model.model_name or 'unnamed'}' "
            f"already carries nside={ref_nside}. "
            "Regrid that model first with "
            "`regrid_healpix_model(model, nside=...)` or omit nside to keep the "
            "existing grid."
        )

    if frequencies is not None and not np.array_equal(frequencies, ref_freqs):
        raise OffGridFrequencyError(
            "Requested HEALPix frequency grid does not match the existing "
            f"payload in model '{ref_model.model_name or 'unnamed'}': "
            f"existing grid = {_format_healpix_freq_grid(ref_freqs)}, "
            f"requested grid = {_format_healpix_freq_grid(frequencies)}. "
            "Put the payload on the requested grid first with "
            "conform_sky_frequencies() (the frequencies are among its channels) "
            "or resample_sky_frequencies() (an explicit cubic, loglog or "
            "nearest rule)."
        )


def regrid_healpix_model(
    model: SkyModel,
    *,
    nside: int | None = None,
    frequencies: Sequence[float] | np.ndarray | None = None,
) -> SkyModel:
    """Regrid a HEALPix SkyModel while preserving Stokes-I intensity.

    Parameters
    ----------
    model : SkyModel
        Model with a dense HEALPix payload.
    nside : int, optional
        Output HEALPix resolution. Omit to retain the existing resolution.
    frequencies : sequence of float or numpy.ndarray, optional
        Requested frequencies in Hz. Each must be one of the existing channels
        under the D10 frequency-match rule (absolute, ``1 Hz``); the matching
        channels are kept, labelled with the requested frequencies, and the
        others dropped. A frequency off the grid raises
        :class:`~radiosim.core.sky.support.frequencies.OffGridFrequencyError`;
        resample explicitly with
        :func:`~radiosim.core.sky.operations.frequency_grid.resample_sky_frequencies`.

    Returns
    -------
    SkyModel
        Regridded model, or the original model when the grid is unchanged.

    Raises
    ------
    ValueError
        If the payload or requested grid is unsupported, attached native
        evidence would be invalidated, or Planck conversion requires invalid
        or numerically unrepresentable temperatures or intensities.

    Notes
    -----
    Planck Stokes I is converted to per-pixel Jy before resampling, with the
    input and output pixel areas accounted for, then converted back to Planck
    temperature. Rayleigh-Jeans maps retain direct temperature resampling,
    including signed and zero values. Q/U/V retain component-wise resampling;
    spin-aware spatial transport is not performed here.
    """
    if model.healpix is None:
        raise ValueError("regrid_healpix_model requires a SkyModel with HEALPix data.")

    requested_freqs = _resolve_requested_healpix_frequencies(frequencies)
    _ = model.healpix.require_dense("regrid_healpix_model")
    if requested_freqs is not None:
        from ..operations.frequency_grid import conform_sky_frequencies

        model = conform_sky_frequencies(
            model, requested_freqs, label="regrid_healpix_model"
        )
    assert model.healpix is not None
    source_healpix = model.healpix
    current_freqs = np.asarray(source_healpix.frequencies, dtype=np.float64)

    target_nside = source_healpix.nside if nside is None else nside
    if target_nside == source_healpix.nside:
        return model

    hp_order = "NESTED" if source_healpix.is_nested else "RING"

    def _regrid_rows(arr: np.ndarray) -> np.ndarray:
        rows = [
            hp.ud_grade(
                row,
                nside_out=target_nside,
                power=0,
                order_in=hp_order,
                order_out=hp_order,
            )
            for row in np.asarray(arr)
        ]
        return np.stack(rows, axis=0)

    def _regrid_planck_intensity() -> np.ndarray:
        rows: list[np.ndarray] = []
        source_area = pixel_solid_angle(source_healpix.nside)
        for channel, (row, frequency) in enumerate(
            zip(source_healpix.maps, current_freqs, strict=True)
        ):
            try:
                with np.errstate(
                    over="raise", divide="raise", invalid="raise", under="ignore"
                ):
                    # Work in float64 Jy per input pixel. Check every child
                    # before averaging can hide an unrepresentable intensity.
                    flux = brightness_temp_to_flux_density(
                        row, float(frequency), source_area, method="planck"
                    )
                    if not np.all(np.isfinite(flux) & (flux > 0)):
                        raise ValueError(
                            "Planck conversion requires finite, strictly positive "
                            "per-pixel flux densities."
                        )
                    regridded_flux = hp.ud_grade(
                        flux,
                        nside_out=target_nside,
                        power=-2,
                        order_in=hp_order,
                        order_out=hp_order,
                    )
                    # power=-2 preserves summed Jy: downgrade sums children,
                    # upgrade partitions the parent's flux among its children.
                    temperature = flux_density_to_brightness_temp(
                        regridded_flux,
                        float(frequency),
                        pixel_solid_angle(target_nside),
                        method="planck",
                    )
                    if not np.all(np.isfinite(temperature) & (temperature > 0)):
                        raise ValueError(
                            "Inverse Planck conversion requires finite, strictly "
                            "positive temperatures."
                        )
            except (ValueError, FloatingPointError, OverflowError) as exc:
                raise ValueError(
                    "regrid_healpix_model: cannot regrid Planck Stokes I "
                    f"at channel {channel} ({frequency:.6g} Hz): {exc}"
                ) from exc
            rows.append(temperature)
        return np.stack(rows, axis=0)

    maps = (
        _regrid_planck_intensity()
        if model.brightness_conversion == BrightnessConversion.PLANCK
        else _regrid_rows(source_healpix.maps)
    )
    q_maps = (
        None if source_healpix.q_maps is None else _regrid_rows(source_healpix.q_maps)
    )
    u_maps = (
        None if source_healpix.u_maps is None else _regrid_rows(source_healpix.u_maps)
    )
    v_maps = (
        None if source_healpix.v_maps is None else _regrid_rows(source_healpix.v_maps)
    )

    # ``require_dense`` let through only a payload whose columns are every
    # pixel in natural order, stated or not. The regridded rows are every
    # pixel of the new grid in that same order, so the old index array (sized
    # for the old nside) is dropped rather than carried over.
    return model.replace(
        healpix=source_healpix.replace(
            maps=maps,
            nside=target_nside,
            frequencies=current_freqs,
            q_maps=q_maps,
            u_maps=u_maps,
            v_maps=v_maps,
            hpx_inds=None,
        )
    )
