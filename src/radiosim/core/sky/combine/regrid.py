"""HEALPix regridding and shared frequency-grid helpers."""

from __future__ import annotations

from collections.abc import Sequence
from importlib import import_module
from typing import TYPE_CHECKING, Any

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


def format_healpix_freq_grid(frequencies: np.ndarray) -> str:
    """Return a compact human-readable summary of a frequency grid."""
    freqs = np.asarray(frequencies, dtype=np.float64)
    if freqs.size == 0:
        return "0 channels"
    if freqs.size == 1:
        return f"1 channel ({freqs[0] / 1e6:.3f} MHz)"
    return f"{len(freqs)} channels ({freqs[0] / 1e6:.3f}–{freqs[-1] / 1e6:.3f} MHz)"


def resolve_requested_healpix_frequencies(
    frequencies: Sequence[float] | np.ndarray | None,
) -> np.ndarray | None:
    """Resolve an explicit frequency request to a concrete array."""
    if frequencies is None:
        return None
    return validate_observation_frequencies(
        frequencies,
        label="requested HEALPix frequencies",
    )


def resolve_common_healpix_frame(models: list[SkyModel]) -> str:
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
        SkyCoord: Any = import_module("astropy.coordinates").SkyCoord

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


def validate_requested_healpix_grid(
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
            f"existing grid = {format_healpix_freq_grid(ref_freqs)}, "
            f"requested grid = {format_healpix_freq_grid(frequencies)}. "
            "Put the payload on the requested grid first with "
            "conform_sky_frequencies() (the frequencies are among its channels) "
            "or resample_sky_frequencies() (an explicit cubic, loglog or "
            "nearest rule)."
        )


def _tangent_north_east(vectors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """IAU North and East unit vectors at unit ``vectors`` of shape ``(3, n)``.

    HEALPix pixel centres never lie on a pole, so the basis is defined at
    every one of them.
    """
    x, y, z = vectors
    rho = np.hypot(x, y)
    north = np.stack([-z * x / rho, -z * y / rho, rho])
    east = np.stack([-y / rho, x / rho, np.zeros_like(rho)])
    return north, east


def _transport_angle(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Position angle of ``source``'s North, carried to ``target``.

    Both are ``(3, n)`` unit vectors, never antipodal here. See
    :func:`~radiosim.core.polarization_transport.great_circle_transport_angle`.
    """
    from radiosim.core.polarization_transport import great_circle_transport_angle

    source_north, _ = _tangent_north_east(source)
    target_north, target_east = _tangent_north_east(target)
    return great_circle_transport_angle(
        source.T, source_north.T, target.T, target_north.T, target_east.T
    )


def _regrid_linear_polarization(
    q_maps: np.ndarray,
    u_maps: np.ndarray,
    *,
    nside_in: int,
    nside_out: int,
    nest: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Regrid dense IAU Q/U rows ``(n_freq, npix)`` as a spin-2 field.

    The same rule as ``healpy.ud_grade(power=0)`` applies to the scalar maps,
    with each value first expressed in the basis it is averaged or copied in.
    A downgrade carries each child's ``Q + iU`` into its parent pixel's
    North/East basis (parallel transport along the great circle between the
    two centres) and averages the children; an upgrade carries the parent's
    value into each child's basis. ``ud_grade`` on Q and U separately skips
    the basis change, which is wrong where the basis turns across a pixel,
    most near the poles.
    """
    from radiosim.core.polarization_transport import transport_linear_stokes

    # float64, or the maps' own dtype when it is wider (float128 maps).
    work = np.result_type(
        np.float64, np.asarray(q_maps).dtype, np.asarray(u_maps).dtype
    )
    q_in = np.asarray(q_maps, dtype=work)
    u_in = np.asarray(u_maps, dtype=work)
    npix_in = int(hp.nside2npix(nside_in))
    npix_out = int(hp.nside2npix(nside_out))
    if not nest:
        # Work in NEST, where the children of parent p are p*f .. p*f+f-1.
        to_nest = hp.nest2ring(nside_in, np.arange(npix_in))
        q_in, u_in = q_in[:, to_nest], u_in[:, to_nest]
    if nside_out < nside_in:
        factor = (nside_in // nside_out) ** 2
        children = np.arange(npix_in)
        angle = _transport_angle(
            np.asarray(hp.pix2vec(nside_in, children, nest=True)),
            np.asarray(hp.pix2vec(nside_out, children // factor, nest=True)),
        )
        q_t, u_t = transport_linear_stokes(q_in, u_in, angle, xp=np)
        q_out = q_t.reshape(q_t.shape[0], npix_out, factor).mean(axis=2)
        u_out = u_t.reshape(u_t.shape[0], npix_out, factor).mean(axis=2)
    else:
        factor = (nside_out // nside_in) ** 2
        children = np.arange(npix_out)
        parents = children // factor
        angle = _transport_angle(
            np.asarray(hp.pix2vec(nside_in, parents, nest=True)),
            np.asarray(hp.pix2vec(nside_out, children, nest=True)),
        )
        q_out, u_out = transport_linear_stokes(
            q_in[:, parents], u_in[:, parents], angle, xp=np
        )
    if not nest:
        to_ring = hp.ring2nest(nside_out, np.arange(npix_out))
        q_out, u_out = q_out[:, to_ring], u_out[:, to_ring]
    return (
        np.asarray(q_out).astype(np.asarray(q_maps).dtype, copy=False),
        np.asarray(u_out).astype(np.asarray(u_maps).dtype, copy=False),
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
    including signed and zero values. V is resampled like a Rayleigh-Jeans
    Stokes-I map. Q and U are a spin-2 field and are resampled together: each
    value is parallel-transported along the great circle into the basis of the
    pixel it is averaged into (downgrade) or copied to (upgrade), then
    averaged or copied as ``healpy.ud_grade(power=0)`` does. Resampling Q and
    U separately would ignore that the North/East basis turns across a pixel,
    which matters most near the poles.
    """
    if model.healpix is None:
        raise ValueError("regrid_healpix_model requires a SkyModel with HEALPix data.")

    requested_freqs = resolve_requested_healpix_frequencies(frequencies)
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
                    # Work in Jy per input pixel, float64 or the map's own
                    # dtype when it is wider. Check every child before
                    # averaging can hide an unrepresentable intensity.
                    work = np.result_type(np.float64, np.asarray(row).dtype)
                    flux = brightness_temp_to_flux_density(
                        row, float(frequency), source_area, method="planck", dtype=work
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
                        dtype=work,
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
    if (source_healpix.q_maps is None) != (source_healpix.u_maps is None):
        raise ValueError(
            "regrid_healpix_model: Stokes Q and U are regridded together as a "
            "spin-2 field; the payload carries only one of them."
        )
    q_maps: np.ndarray | None = None
    u_maps: np.ndarray | None = None
    if source_healpix.q_maps is not None and source_healpix.u_maps is not None:
        q_maps, u_maps = _regrid_linear_polarization(
            source_healpix.q_maps,
            source_healpix.u_maps,
            nside_in=source_healpix.nside,
            nside_out=target_nside,
            nest=source_healpix.is_nested,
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
