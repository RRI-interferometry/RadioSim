"""Linear-polarisation diagnostics for sky models.

Relocated from ``operations/operations.py`` (spec item F2): deriving the
linear-polarisation amplitude, angle, and fraction from a model's Stokes
Q/U is a diagnostic, not a mutation-free transform, so it lives alongside
the other ``diagnostics`` helpers.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np

_FRACTIONAL_POL_I_ATOL = 1e-12

if TYPE_CHECKING:
    from ..containers.model import SkyModel


def compute_linear_polarization(
    sky: SkyModel,
    *,
    frequency: float | None = None,
    payload: Literal["healpix", "point"] | None = None,
) -> dict[str, np.ndarray]:
    """Derive ``(P, χ, P/|I|)`` from a SkyModel's Stokes Q/U.

    For a HEALPix payload, returns maps of the stored pixels: one shaped
    ``(npix,)`` at the channel that is ``frequency`` (within the frequency-match
    tolerance; any other frequency raises), or ``(n_freq, npix)`` when
    ``frequency`` is ``None``.

    For a point-source payload, returns ``(n_sources,)`` arrays. With
    ``frequency`` the Stokes parameters are evaluated there as the solvers
    evaluate them: spectrum, rotation measure, fixed polarization, sampled and
    polarization tables. With ``None`` they are the catalogue's reference
    columns, each at its own source's ``ref_freq`` and not rotated.

    Parameters
    ----------
    sky
        Sky model carrying Stokes Q and U.  ``ValueError`` is raised if
        either is absent.
    frequency
        Optional frequency (Hz) of the returned values.
    payload
        Which payload to read, ``"healpix"`` or ``"point"``. Required when the
        model holds both, because pixels and sources cannot share one array;
        may be omitted otherwise.

    Returns
    -------
    dict
        Keys:

        - ``"P"`` : ``sqrt(Q² + U²)`` (linear polarisation amplitude).
        - ``"chi_deg"`` : ``0.5 · atan2(U, Q)`` in degrees, range
          ``(-90°, 90°]``.
        - ``"frac_pol"`` : ``P / |I|`` (fractional linear polarisation).
          ``nan`` where ``I = 0``.

    Raises
    ------
    ValueError
        If the payload carries no Q and U, is not held by the model, or is not
        named for a model that holds two.
    """
    if payload not in (None, "healpix", "point"):
        raise ValueError(f"payload must be 'healpix' or 'point', got {payload!r}.")
    held = {"healpix": sky.healpix, "point": sky.point}
    if payload is None:
        if sky.healpix is not None and sky.point is not None:
            raise ValueError(
                "This model holds a HEALPix map and point sources. Pass "
                "payload='healpix' or payload='point' to say whose linear "
                "polarization to derive."
            )
    elif held[payload] is None:
        raise ValueError(f"This model holds no {payload} payload.")

    if sky.healpix is not None and payload != "point":
        if sky.healpix.q_maps is None or sky.healpix.u_maps is None:
            raise ValueError(
                "compute_linear_polarization requires Stokes Q and U HEALPix "
                "maps; the input has none.  Load a polarised template (e.g. "
                "PySM3 with synchrotron) or supply Q/U arrays explicitly."
            )
        if frequency is None:
            i_maps = sky.healpix.maps
            q_maps = sky.healpix.q_maps
            u_maps = sky.healpix.u_maps
        else:
            idx = sky.healpix.resolve_frequency_index(float(frequency))
            i_maps = sky.healpix.maps[idx]
            q_maps = sky.healpix.q_maps[idx]
            u_maps = sky.healpix.u_maps[idx]
        return _linear_pol_arrays(i_maps, q_maps, u_maps)

    if sky.point is not None:
        if frequency is None or sky.point.is_empty:
            return _linear_pol_arrays(
                sky.point.flux, sky.point.stokes_q, sky.point.stokes_u
            )
        from ..containers.spectral import evaluate_point_flux_at_freq

        point = sky.point.with_explicit_polarization()
        spectrum = point.spectrum
        stokes_i, stokes_q, stokes_u, _ = evaluate_point_flux_at_freq(
            stokes_i=point.flux,
            stokes_q=point.stokes_q,
            stokes_u=point.stokes_u,
            stokes_v=point.stokes_v,
            spectral_index=point.spectral_index,
            spectral_coeffs=point.spectral_coeffs,
            ref_freq=point.ref_freq,
            rotation_measure=(
                None
                if point.polarization is None
                else point.polarization.rotation_measure
            ),
            per_channel_flux=None if spectrum is None else spectrum.flux,
            per_channel_stokes_q=None if spectrum is None else spectrum.stokes_q,
            per_channel_stokes_u=None if spectrum is None else spectrum.stokes_u,
            per_channel_stokes_v=None if spectrum is None else spectrum.stokes_v,
            channel_frequencies=None if spectrum is None else spectrum.frequencies,
            freq=float(frequency),
            ordinary_polynomial_mask=point.ordinary_polynomial_mask,
            fixed_polarization_mask=point.fixed_polarization_mask,
            piecewise=point.piecewise,
            polarization_table=point.polarization_table,
        )
        return _linear_pol_arrays(stokes_i, stokes_q, stokes_u)

    raise ValueError("SkyModel carries no payload; cannot derive polarisation.")


def _linear_pol_arrays(
    i: np.ndarray,
    q: np.ndarray,
    u: np.ndarray,
) -> dict[str, np.ndarray]:
    q_arr = np.asarray(q, dtype=float)
    u_arr = np.asarray(u, dtype=float)
    i_arr = np.asarray(i, dtype=float)
    p = np.hypot(q_arr, u_arr)
    chi_rad = 0.5 * np.arctan2(u_arr, q_arr)
    chi_deg = np.degrees(chi_rad)
    with np.errstate(divide="ignore", invalid="ignore"):
        frac_pol = p / np.abs(i_arr)
    frac_pol = np.where(
        np.isclose(i_arr, 0.0, rtol=0.0, atol=_FRACTIONAL_POL_I_ATOL),
        np.nan,
        frac_pol,
    )
    return {"P": p, "chi_deg": chi_deg, "frac_pol": frac_pol}
