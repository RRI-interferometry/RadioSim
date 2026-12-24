"""Spectral scaling and Faraday rotation helpers for sky models.

These functions are used by both the sky-model conversion code and the
visibility calculation engine (``visibility.py``). The visibility hot
loop calls :func:`evaluate_point_flux_at_freq` once per
``(timestep × frequency)`` step, so each function accepts an ``xp``
keyword (default ``numpy``) that lets a JAX or Numba backend dispatch
the array math on-device. Data-dependent control flow has been
rewritten as branchless masks so the bodies are JAX-traceable.

``np.<name>`` is still used for dtype literals and for warning side
effects (warnings stay numpy-only — they fire once during tracing on
CPU, not on every per-frequency call).

Spectral representation introspection (which of power-law / log-polynomial /
ordinary-polynomial / per-channel is populated on a
:class:`~.point.PointSourceData` payload) lives on the container:
:attr:`~.point.PointSourceData.populated_spectral_fields` and
:meth:`~.point.PointSourceData.assert_single_spectral_representation`. These
helpers only evaluate flux at runtime and do not enforce representation
exclusivity.
"""

from __future__ import annotations

import logging
from types import ModuleType
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from radiosim.core.precision import prefactor_dtype, real_power

from .constants import C_LIGHT

if TYPE_CHECKING:
    from .point import (
        PointPiecewiseSpectrum,
        PointPolarizationTable,
        PointSourceData,
        SourceArrays,
    )

logger = logging.getLogger(__name__)


def per_source_reference_frequencies(point: PointSourceData) -> np.ndarray:
    """Return each source's own reference frequency (Hz), shape ``(n_sources,)``.

    ``point.ref_freq`` as float64. A row without a positive reference
    frequency keeps its stored value: :class:`~.point.PointSourceData` admits
    such a row only when nothing about it depends on a reference (a flat
    spectrum and no rotation of a nonzero Q or U), and downstream spectral
    code (``compute_spectral_scale``, ``apply_faraday_rotation``) treats values
    <= 0 as "no extrapolation". No model-level frequency stands in for it.

    Numpy-only by design — runs once per simulation start, never in the
    visibility hot loop.
    """
    return point.ref_freq.astype(np.float64, copy=False)


def _frequencies_at_width(
    freq: Any, ref_freq: Any, *values: Any, xp: ModuleType
) -> tuple[Any, Any]:
    """Return ``freq`` and ``ref_freq`` at the width of wider-than-float64 values.

    Frequencies are stored in ``float64``. When the values a frequency ratio
    scales are wider (the ``extended`` preset where ``long double`` is wider
    than ``float64``), the frequencies are converted to that width, exactly,
    so the ratio ``freq / ref_freq`` is rounded once at that width instead of
    at ``float64``. Otherwise both are returned unchanged, so the arithmetic
    of every other preset (and of non-NumPy namespaces) is as it was.
    """
    if xp is not np:
        return freq, ref_freq
    dtypes = [
        np.dtype(v.dtype) for v in values if v is not None and hasattr(v, "dtype")
    ]
    if not dtypes:
        return freq, ref_freq
    work = prefactor_dtype(np.result_type(*dtypes))
    if work == np.float64:
        return freq, ref_freq
    return np.asarray(freq, dtype=work)[()], np.asarray(ref_freq, dtype=work)


def compute_spectral_scale(
    alpha: np.ndarray,
    spectral_coeffs: np.ndarray | None,
    freq: float,
    ref_freq: float | np.ndarray,
    *,
    xp: ModuleType = np,
) -> np.ndarray:
    """Compute frequency scaling factor for each source.

    Uses log-polynomial when *spectral_coeffs* has >1 term, else simple
    power law ``(freq / ref_freq) ** alpha``.

    The log-polynomial form follows the standard radio convention
    (e.g. Remazeilles, Dickinson & Banday 2015 eqn. 7):

    .. math::

       S(\\nu) = S_0 \\cdot 10^{\\sum_k \\alpha_k (\\log_{10} r)^{k+1}},
       \\quad r = \\nu / \\nu_0.

    Parameters
    ----------
    alpha : np.ndarray
        Simple spectral index array, shape ``(N,)``.
    spectral_coeffs : np.ndarray or None
        Log-polynomial coefficients, shape ``(N, N_terms)``.  Column 0 is
        the simple spectral index.  ``None`` => use *alpha* only.
    freq : float
        Observation frequency in Hz.
    ref_freq : float or np.ndarray
        Reference frequency in Hz. Can be a scalar (shared by all sources)
        or a per-source array of shape ``(N,)``.
    xp : module
        Array namespace (numpy by default; pass ``backend.xp`` from the
        visibility hot path so JAX/Numba arrays stay on-device).

    Returns
    -------
    np.ndarray
        Multiplicative scaling factor, shape ``(N,)``.

    Notes
    -----
    Branchless: invalid ``ref_freq`` (zero, negative, or NaN — e.g. test
    sources or mixed-catalog models where some sources lack ``ref_freq``)
    is replaced by 1.0 in the ratio so the scale factor for those
    sources is 1.0 (no spectral extrapolation). Always evaluating the
    ``xp.where`` adds one mask op per call but keeps the function
    JAX-traceable.
    """
    valid = ref_freq > 0
    freq, ref_freq = _frequencies_at_width(
        freq, ref_freq, alpha, spectral_coeffs, xp=xp
    )
    safe_ref = xp.where(valid, ref_freq, 1.0)
    ratio = xp.where(valid, freq / safe_ref, 1.0)
    if spectral_coeffs is not None and spectral_coeffs.shape[1] > 1:
        log_ratio = xp.log10(ratio)
        log_scale = xp.zeros(alpha.shape, dtype=alpha.dtype)
        for k in range(spectral_coeffs.shape[1]):
            log_scale = log_scale + spectral_coeffs[:, k] * real_power(log_ratio, k + 1)
        return real_power(10.0, log_scale)
    return real_power(ratio, alpha)


def evaluate_ordinary_polynomial_flux(
    stokes_i: np.ndarray,
    spectral_coeffs: np.ndarray,
    freq: float,
    ref_freq: float | np.ndarray,
    *,
    xp: ModuleType = np,
) -> np.ndarray:
    """Evaluate the ordinary-polynomial (``LogarithmicSI=false``) Stokes I.

    .. math::

       S(\\nu) = I + \\sum_k c_k \\left(\\frac{\\nu}{\\nu_0} - 1\\right)^{k+1}

    in Jy, the WSClean component-list default and DP3's non-logarithmic
    spectrum (``PointSource::stokes``). The polynomial is evaluated by Horner's
    rule in the same order as DP3, so the result is exact to rounding at every
    frequency. Nothing is clipped: the value may be zero or negative, both for
    a negative reference flux (a CLEAN component) and where the polynomial
    crosses zero. Sources with an invalid ``ref_freq`` (``<= 0``) are flat,
    matching :func:`compute_spectral_scale`.

    Parameters
    ----------
    stokes_i : np.ndarray
        Reference-frequency Stokes I in Jy, shape ``(N,)``.
    spectral_coeffs : np.ndarray
        Ordinary-polynomial coefficients in Jy, shape ``(N, N_terms)``.
    freq : float
        Observation frequency in Hz.
    ref_freq : float or np.ndarray
        Reference frequency ``nu0`` in Hz, scalar or shape ``(N,)``.
    xp : module
        Array namespace.

    Returns
    -------
    np.ndarray
        Stokes I at ``freq`` in Jy, shape ``(N,)``.
    """
    valid = ref_freq > 0
    freq, ref_freq = _frequencies_at_width(
        freq, ref_freq, stokes_i, spectral_coeffs, xp=xp
    )
    safe_ref = xp.where(valid, ref_freq, 1.0)
    offset = xp.where(valid, freq / safe_ref, 1.0) - 1.0
    accumulated = xp.zeros(stokes_i.shape, dtype=stokes_i.dtype)
    for k in range(spectral_coeffs.shape[1] - 1, -1, -1):
        accumulated = accumulated * offset + spectral_coeffs[:, k]
    return stokes_i + accumulated * offset


def evaluate_stokes_i_and_shape(
    stokes_i: np.ndarray,
    spectral_index: np.ndarray,
    spectral_coeffs: np.ndarray | None,
    ordinary_polynomial_mask: np.ndarray | None,
    freq: float,
    ref_freq: float | np.ndarray,
    *,
    xp: ModuleType = np,
) -> tuple[np.ndarray, np.ndarray]:
    """Return Stokes I at ``freq`` and the fractional shape shared by Q/U/V.

    Without an ``ordinary_polynomial_mask`` this is exactly the previous
    power-law / log-polynomial evaluation: ``scale`` from
    :func:`compute_spectral_scale` and ``I = stokes_i * scale``.

    Rows selected by the mask are ordinary polynomials:
    ``I`` comes from :func:`evaluate_ordinary_polynomial_flux` (exact, never
    clipped) and the Q/U/V shape is ``I(nu) / I(nu0)``, so fractional
    polarization is constant across frequency, the same convention every other
    RadioSim spectral form uses. (DP3's ``PointSource::stokes`` scales only
    Stokes I, for both spectral forms; its Q/U follow I only through a
    rotation-measure polarized fraction. RadioSim scales all four.) A row
    with zero reference Stokes I has shape ``1``; the container forbids Q/U/V
    on such a row, so the shape is never applied to a non-zero value there.
    The logarithmic rows ignore the ordinary rows' coefficients entirely.

    Returns
    -------
    (stokes_i_at_freq, shape) : tuple of arrays, each shape ``(N,)``.
    """
    if ordinary_polynomial_mask is None:
        scale = compute_spectral_scale(
            spectral_index, spectral_coeffs, freq, ref_freq, xp=xp
        )
        return stokes_i * scale, scale
    if spectral_coeffs is None:
        raise ValueError(
            "ordinary-polynomial rows require spectral_coeffs; none were given."
        )
    log_coeffs = xp.where(ordinary_polynomial_mask[:, None], 0.0, spectral_coeffs)
    log_scale = compute_spectral_scale(
        spectral_index, log_coeffs, freq, ref_freq, xp=xp
    )
    ordinary_i = evaluate_ordinary_polynomial_flux(
        stokes_i, spectral_coeffs, freq, ref_freq, xp=xp
    )
    nonzero_reference = stokes_i != 0
    safe_reference = xp.where(nonzero_reference, stokes_i, 1.0)
    ordinary_shape = xp.where(nonzero_reference, ordinary_i / safe_reference, 1.0)
    i_out = xp.where(ordinary_polynomial_mask, ordinary_i, stokes_i * log_scale)
    shape = xp.where(ordinary_polynomial_mask, ordinary_shape, log_scale)
    return i_out, shape


def apply_faraday_rotation(
    q_ref: np.ndarray,
    u_ref: np.ndarray,
    rm: np.ndarray | None,
    freq: float,
    ref_freq: float | np.ndarray,
    spectral_scale: np.ndarray,
    *,
    xp: ModuleType = np,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply spectral scaling and Faraday rotation to Q/U arrays.

    When *rm* is ``None``, this reduces to simple power-law scaling.
    When *rm* is provided, the rotation is always evaluated (a zero-RM
    source incurs an identity rotation — branchless, JAX-traceable).

    Parameters
    ----------
    q_ref, u_ref : np.ndarray
        Stokes Q, U at the reference frequency (Jy), shape ``(N,)``.
    rm : np.ndarray or None
        Rotation measure in rad/m^2 per source.
    freq : float
        Observation frequency in Hz.
    ref_freq : float or np.ndarray
        Reference frequency in Hz. Scalar or per-source array ``(N,)``.
    spectral_scale : np.ndarray
        Pre-computed ``(freq / ref_freq) ** alpha`` (or log-poly), shape ``(N,)``.
    xp : module
        Array namespace (numpy by default).

    Returns
    -------
    q_out, u_out : np.ndarray
        Scaled (and optionally Faraday-rotated) Stokes Q, U.
    """
    q_scaled = q_ref * spectral_scale
    u_scaled = u_ref * spectral_scale
    if rm is None:
        return q_scaled, u_scaled
    # Guard against invalid ref_freq (zero, negative, NaN) which would
    # produce inf/nan in (C_LIGHT / ref_freq)**2. Substitute freq there
    # so that delta_chi = 0 (identity rotation) for those sources.
    valid = ref_freq > 0
    safe_ref_freq = xp.where(valid, ref_freq, freq)
    delta_chi = rm * ((C_LIGHT / freq) ** 2 - (C_LIGHT / safe_ref_freq) ** 2)
    cos2 = xp.cos(2.0 * delta_chi)
    sin2 = xp.sin(2.0 * delta_chi)
    q_out = q_scaled * cos2 - u_scaled * sin2
    u_out = q_scaled * sin2 + u_scaled * cos2
    return q_out, u_out


def piecewise_power_law_scale(
    break_frequencies: np.ndarray,
    segment_indices: np.ndarray,
    freq: float,
    ref_freq: float | np.ndarray,
) -> np.ndarray:
    r"""Return ``S(nu) / S_ref`` of piecewise power-law rows, shape ``(N,)``.

    .. math::

       \frac{S(\nu)}{S_{\rm ref}} = \prod_k \left(
       \frac{{\rm clip}(\nu, b_k, b_{k+1})}{{\rm clip}(\nu_{\rm ref}, b_k, b_{k+1})}
       \right)^{\alpha_k}, \quad b_0 = 0,\ b_{K+1} = \infty.

    A segment that lies wholly on one side of both frequencies contributes
    exactly ``1``; the segment holding both contributes
    ``(nu / nu_ref) ** alpha_k``, the same expression as a single power law;
    a segment between them contributes its own power law over its width. The
    value at a break is the same arithmetic from either side, so the result is
    continuous there. A row with no break (all ``NaN``) returns ``1``.

    Host-side numpy only.

    Parameters
    ----------
    break_frequencies : np.ndarray
        ``(N, K)`` Hz, NaN-padded rows.
    segment_indices : np.ndarray
        ``(N, K + 1)``, NaN-padded rows.
    freq : float
        Evaluation frequency in Hz.
    ref_freq : float or np.ndarray
        Reference frequency in Hz, positive on every piecewise row.
    """
    breaks = np.asarray(break_frequencies, dtype=np.float64)
    # float64, or the stored dtype when wider (the ``extended`` preset).
    indices = np.asarray(segment_indices)
    indices = indices.astype(np.result_type(np.float64, indices.dtype), copy=False)
    n = breaks.shape[0]
    filled = np.where(np.isnan(breaks), np.inf, breaks)
    lower = np.concatenate([np.zeros((n, 1)), filled], axis=1)
    upper = np.concatenate([filled, np.full((n, 1), np.inf)], axis=1)
    valid = np.isfinite(indices)
    reference = np.broadcast_to(np.asarray(ref_freq, dtype=np.float64), (n,))
    # The breaks and frequencies are float64; with wider indices (the
    # ``extended`` preset) they are converted to that width, exactly, so each
    # ratio is rounded once at the indices' width.
    work = prefactor_dtype(indices.dtype)
    if work != np.float64:
        lower = lower.astype(work)
        upper = upper.astype(work)
        reference = reference.astype(work)
    with np.errstate(invalid="ignore", divide="ignore"):
        x = np.clip(np.asarray(freq, dtype=work)[()], lower, upper)
        r = np.clip(reference[:, None], lower, upper)
        ratio = np.where(valid, x / r, 1.0)
    alpha = np.where(valid, indices, 0.0)
    return np.prod(real_power(ratio, alpha), axis=1)


def require_within_bounds(piecewise: PointPiecewiseSpectrum, freq: float) -> None:
    """Refuse a frequency outside any row's validity bounds.

    Raises
    ------
    ValueError
        If ``freq`` is below a row's ``lower_bound_hz`` or above its
        ``upper_bound_hz``. Nothing is extrapolated past a bound.
    """
    lower = piecewise.lower_bound_hz
    upper = piecewise.upper_bound_hz
    below = ~np.isnan(lower) & (freq < lower)
    above = ~np.isnan(upper) & (freq > upper)
    outside = below | above
    if not np.any(outside):
        return
    rows = np.flatnonzero(outside)
    shown = ", ".join(str(int(row)) for row in rows[:5])
    raise ValueError(
        f"Point-source spectrum requested at {freq!r} Hz, outside the validity "
        f"bounds of {rows.size} source(s) (row {shown}"
        f"{', ...' if rows.size > 5 else ''}). Nothing is extrapolated past a "
        "stated bound: simulate inside the bounds or widen them."
    )


def interpolate_polarization_table(
    table: PointPolarizationTable,
    freq: float,
    rotation_measure: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return Q, U, V of the table rows at ``freq``; zero on other rows.

    Each Stokes value is ``(1 - t) X_k + t X_{k+1}`` between the table rows
    ``k`` and ``k + 1`` that hold ``freq`` (``t = 0`` and ``t = 1`` return the
    stored values exactly). Q and U of an ``"intrinsic"`` row are then turned
    by ``chi = RM * (c / nu)**2``; a ``"rotated"`` row is returned as stored.

    Raises
    ------
    ValueError
        If ``freq`` is outside a table row's frequency range.
    """
    freqs = table.frequencies
    rows = table.table_rows
    counts = np.sum(np.isfinite(freqs), axis=1)
    n, width = freqs.shape
    zeros = np.zeros(n, dtype=np.float64)
    if not np.any(rows):
        return zeros, zeros.copy(), zeros.copy()
    filled = np.where(np.isnan(freqs), np.inf, freqs)
    last_index = np.maximum(counts - 1, 0)
    first = filled[:, 0]
    last = np.take_along_axis(filled, last_index[:, None], axis=1)[:, 0]
    outside = rows & ((freq < first) | (freq > last))
    if np.any(outside):
        row = int(np.flatnonzero(outside)[0])
        raise ValueError(
            f"Polarization table of source {row} covers {float(first[row])!r} to "
            f"{float(last[row])!r} Hz; {freq!r} Hz is outside it. A polarization "
            "table is not extrapolated."
        )
    k = np.sum(filled <= freq, axis=1) - 1
    k = np.clip(k, 0, np.maximum(counts - 2, 0))
    k = np.minimum(k, max(width - 2, 0))
    k1 = np.minimum(k + 1, width - 1)
    f_k = np.take_along_axis(filled, k[:, None], axis=1)[:, 0]
    f_k1 = np.take_along_axis(filled, k1[:, None], axis=1)[:, 0]
    with np.errstate(invalid="ignore", divide="ignore"):
        t = np.where(rows, (freq - f_k) / (f_k1 - f_k), 0.0)

    def _at(values: np.ndarray) -> np.ndarray:
        table64 = np.asarray(values)
        # float64, or the stored dtype when wider (the ``extended`` preset);
        # a wider table takes its interpolation weight at its own width too.
        work = np.result_type(np.float64, table64.dtype)
        table64 = table64.astype(work, copy=False)
        weight = t
        if work != np.float64:
            with np.errstate(invalid="ignore", divide="ignore"):
                weight = np.where(
                    rows,
                    (work.type(freq) - f_k.astype(work)) / (f_k1 - f_k).astype(work),
                    0.0,
                )
        x_k = np.take_along_axis(table64, k[:, None], axis=1)[:, 0]
        x_k1 = np.take_along_axis(table64, k1[:, None], axis=1)[:, 0]
        return np.where(rows, (1.0 - weight) * x_k + weight * x_k1, 0.0)

    q = _at(table.stokes_q)
    u = _at(table.stokes_u)
    v = _at(table.stokes_v)
    if rotation_measure is not None:
        intrinsic = rows & ~table.rotated_rows
        chi = np.where(
            intrinsic,
            np.asarray(rotation_measure, dtype=np.float64) * (C_LIGHT / freq) ** 2,
            0.0,
        )
        cos2 = np.cos(2.0 * chi)
        sin2 = np.sin(2.0 * chi)
        q, u = (
            np.where(intrinsic, q * cos2 - u * sin2, q),
            np.where(intrinsic, q * sin2 + u * cos2, u),
        )
    return q, u, v


def evaluate_point_flux_at_freq(
    stokes_i: np.ndarray,
    stokes_q: np.ndarray,
    stokes_u: np.ndarray,
    stokes_v: np.ndarray,
    spectral_index: np.ndarray,
    spectral_coeffs: np.ndarray | None,
    ref_freq: float | np.ndarray,
    rotation_measure: np.ndarray | None,
    per_channel_flux: np.ndarray | None,
    per_channel_stokes_q: np.ndarray | None,
    per_channel_stokes_u: np.ndarray | None,
    per_channel_stokes_v: np.ndarray | None,
    channel_frequencies: np.ndarray | None,
    freq: float,
    *,
    ordinary_polynomial_mask: np.ndarray | None = None,
    fixed_polarization_mask: np.ndarray | None = None,
    piecewise: PointPiecewiseSpectrum | None = None,
    polarization_table: PointPolarizationTable | None = None,
    xp: ModuleType = np,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate Stokes I/Q/U/V at a single observation frequency.

    If ``per_channel_flux`` and ``channel_frequencies`` are populated, ``freq``
    must be one of the channels within the D10 frequency-match tolerance
    (:data:`~radiosim.core.sky.support.frequencies.FREQUENCY_MATCH_TOLERANCE_HZ`,
    1 Hz absolute); that channel's values are returned, and an off-grid or
    out-of-band ``freq`` raises
    :class:`~radiosim.core.sky.support.frequencies.OffGridFrequencyError`
    (resample explicitly with
    :func:`~radiosim.core.sky.operations.frequency_grid.resample_sky_frequencies`).
    Per-channel
    Q/U are already observed values at that frequency, so Faraday rotation
    is **not** reapplied on the per-channel path.

    Otherwise, fall back to the spectral-index / log-polynomial /
    ordinary-polynomial path (:func:`evaluate_stokes_i_and_shape`), with
    Faraday rotation applied to Q/U.

    Parameters
    ----------
    stokes_i, stokes_q, stokes_u, stokes_v : np.ndarray
        Reference-frequency Stokes arrays, shape ``(N,)``.
    spectral_index, spectral_coeffs : np.ndarray, np.ndarray or None
        Spectral extrapolation inputs for the fallback path.
    ref_freq : float or np.ndarray
        Reference frequency (Hz).
    rotation_measure : np.ndarray or None
        Per-source rotation measure in rad/m^2 (fallback path only).
    per_channel_flux : np.ndarray or None
        Shape ``(n_channel, N)``. When present, selects the short-circuit path.
    per_channel_stokes_q/u/v : np.ndarray or None
        Per-channel polarization tables.
    channel_frequencies : np.ndarray or None
        Channel grid matching the first axis of ``per_channel_flux``.
    freq : float
        Observation frequency (Hz).
    ordinary_polynomial_mask : np.ndarray or None
        Boolean ``(N,)`` mask of the ``spectral_coeffs`` rows that are ordinary
        polynomials (``LogarithmicSI=false``). ``None`` means every row is
        logarithmic and the evaluation is unchanged.
    fixed_polarization_mask : np.ndarray or None
        Boolean ``(N,)`` mask of the rows whose Q, U and V keep their
        reference values in Jy (DP3, on rows without a rotation measure).
        ``None`` means every row's polarization follows Stokes I.
    piecewise : PointPiecewiseSpectrum or None
        Piecewise power-law rows and validity bounds (host numpy only). Its
        rows' Stokes I and the Q/U/V shape follow
        :func:`piecewise_power_law_scale`; a frequency outside a bound raises.
    polarization_table : PointPolarizationTable or None
        Independent Q/U/V tables (host numpy only); their rows take Q, U and V
        from :func:`interpolate_polarization_table`.
    xp : module
        Array namespace forwarded to the math primitives.

    Returns
    -------
    (I, Q, U, V) : tuple of arrays in the ``xp`` namespace.

    Raises
    ------
    ValueError
        On the sampled path, if the table has no Q/U (or no V) while the
        reference Q/U (or V) is nonzero: such values are defined at no other
        frequency (owner decision D24; the container resolves a stated
        ``polarization_from_reference`` into explicit tables first).
    """
    if per_channel_flux is not None and channel_frequencies is not None:
        from ..support.frequencies import match_channel_index

        idx = match_channel_index(
            channel_frequencies, freq, label="per-channel point-source spectrum"
        )
        i_out = per_channel_flux[idx]
        if per_channel_stokes_q is not None and per_channel_stokes_u is not None:
            q_out = per_channel_stokes_q[idx]
            u_out = per_channel_stokes_u[idx]
        else:
            if bool(xp.any(stokes_q != 0)) or bool(xp.any(stokes_u != 0)):
                raise ValueError(
                    "Sampled spectrum without Q/U tables but with a nonzero "
                    "reference Q or U: state PointSpectrum."
                    "polarization_from_reference or give explicit tables."
                )
            q_out = xp.zeros_like(i_out)
            u_out = xp.zeros_like(i_out)
        if per_channel_stokes_v is not None:
            v_out = per_channel_stokes_v[idx]
        else:
            if bool(xp.any(stokes_v != 0)):
                raise ValueError(
                    "Sampled spectrum without a V table but with a nonzero "
                    "reference V: state PointSpectrum.polarization_from_reference "
                    "or give an explicit table."
                )
            v_out = xp.zeros_like(i_out)
        return i_out, q_out, u_out, v_out

    if piecewise is not None or polarization_table is not None:
        if xp is not np:
            raise ValueError(
                "piecewise spectra and polarization tables are evaluated on the "
                "host with numpy; tabulate them with PointSourceData.sampled_at "
                "first."
            )
        return _evaluate_with_blocks(
            stokes_i,
            stokes_q,
            stokes_u,
            stokes_v,
            spectral_index,
            spectral_coeffs,
            ref_freq,
            rotation_measure,
            freq,
            ordinary_polynomial_mask=ordinary_polynomial_mask,
            fixed_polarization_mask=fixed_polarization_mask,
            piecewise=piecewise,
            polarization_table=polarization_table,
        )

    i_out, scale = evaluate_stokes_i_and_shape(
        stokes_i,
        spectral_index,
        spectral_coeffs,
        ordinary_polynomial_mask,
        freq,
        ref_freq,
        xp=xp,
    )
    polarization_scale = scale
    if fixed_polarization_mask is not None:
        # A fixed row has no rotation measure, so its rotation is the identity.
        polarization_scale = xp.where(
            fixed_polarization_mask, xp.ones_like(scale), scale
        )
    q_out, u_out = apply_faraday_rotation(
        stokes_q,
        stokes_u,
        rotation_measure,
        freq,
        ref_freq,
        polarization_scale,
        xp=xp,
    )
    v_out = stokes_v * polarization_scale
    return i_out, q_out, u_out, v_out


def _evaluate_with_blocks(
    stokes_i: np.ndarray,
    stokes_q: np.ndarray,
    stokes_u: np.ndarray,
    stokes_v: np.ndarray,
    spectral_index: np.ndarray,
    spectral_coeffs: np.ndarray | None,
    ref_freq: float | np.ndarray,
    rotation_measure: np.ndarray | None,
    freq: float,
    *,
    ordinary_polynomial_mask: np.ndarray | None,
    fixed_polarization_mask: np.ndarray | None,
    piecewise: PointPiecewiseSpectrum | None,
    polarization_table: PointPolarizationTable | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The analytic path with piecewise rows, bounds and polarization tables.

    Order: Stokes I and the shared shape (piecewise rows replace theirs), the
    shape applied to the reference Q/U/V, the rotation measure turning Q/U
    from the reference wavelength, then table rows take Q/U/V from their
    table (an intrinsic table turned by the rotation measure from zero
    wavelength).
    """
    if piecewise is not None:
        require_within_bounds(piecewise, float(freq))
    i_out, scale = evaluate_stokes_i_and_shape(
        stokes_i,
        spectral_index,
        spectral_coeffs,
        ordinary_polynomial_mask,
        freq,
        ref_freq,
    )
    if piecewise is not None and bool(np.any(piecewise.piecewise_rows)):
        rows = piecewise.piecewise_rows
        piecewise_scale = piecewise_power_law_scale(
            piecewise.break_frequencies,
            piecewise.segment_indices,
            float(freq),
            np.where(rows, np.asarray(ref_freq, dtype=np.float64), 1.0),
        )
        scale = np.where(rows, piecewise_scale, scale)
        i_out = np.where(rows, stokes_i * piecewise_scale, i_out)
    polarization_scale = scale
    if fixed_polarization_mask is not None:
        polarization_scale = np.where(
            fixed_polarization_mask, np.ones_like(scale), scale
        )
    q_out, u_out = apply_faraday_rotation(
        stokes_q,
        stokes_u,
        rotation_measure,
        freq,
        ref_freq,
        polarization_scale,
    )
    v_out = stokes_v * polarization_scale
    if polarization_table is not None:
        rows = polarization_table.table_rows
        q_t, u_t, v_t = interpolate_polarization_table(
            polarization_table, float(freq), rotation_measure
        )
        q_out = np.where(rows, q_t, q_out)
        u_out = np.where(rows, u_t, u_out)
        v_out = np.where(rows, v_t, v_out)
    return i_out, q_out, u_out, v_out


def tabulate_source_arrays(
    source_arrays: SourceArrays, frequencies: np.ndarray
) -> SourceArrays:
    """Evaluate piecewise spectra and polarization tables on a channel grid.

    A ``SourceArrays`` carrying a ``piecewise`` or ``polarization_table``
    block is evaluated with :func:`evaluate_point_flux_at_freq` at each
    distinct frequency of ``frequencies`` (host numpy, float64, or wider when
    the columns are), and the
    values are returned as per-channel tables on that sorted grid, the
    rotation measure and the blocks removed because they are inside the
    tables. Any other ``SourceArrays`` is returned unchanged.

    The direct-sum solver calls this once per run before its time loop, so a
    run evaluates the same spectrum the host consumers evaluate; the per-time
    loop then reads the table at the exact channel.
    """
    piecewise = source_arrays.get("piecewise")
    table = source_arrays.get("polarization_table")
    if piecewise is None and table is None:
        return source_arrays
    grid = np.unique(np.asarray(frequencies, dtype=np.float64))
    planes = [
        evaluate_point_flux_at_freq(
            source_arrays["flux"],
            source_arrays["stokes_q"],
            source_arrays["stokes_u"],
            source_arrays["stokes_v"],
            source_arrays["spectral_index"],
            source_arrays["spectral_coeffs"],
            source_arrays["ref_freq"],
            source_arrays["rotation_measure"],
            None,
            None,
            None,
            None,
            None,
            float(frequency),
            ordinary_polynomial_mask=source_arrays.get("ordinary_polynomial_mask"),
            fixed_polarization_mask=source_arrays.get("fixed_polarization_mask"),
            piecewise=piecewise,
            polarization_table=table,
        )
        for frequency in grid
    ]
    # float64, or the evaluator's own dtype when it is wider (float128
    # columns): the solver casts these to its own real dtype.
    stacked = [
        np.stack(
            [
                np.asarray(plane[k], dtype=np.result_type(np.float64, plane[k]))
                for plane in planes
            ]
        )
        for k in range(4)
    ]
    tabulated = dict(source_arrays)
    tabulated.update(
        rotation_measure=None,
        spectral_coeffs=None,
        ordinary_polynomial_mask=None,
        fixed_polarization_mask=None,
        per_channel_flux=stacked[0],
        per_channel_stokes_q=stacked[1],
        per_channel_stokes_u=stacked[2],
        per_channel_stokes_v=stacked[3],
        channel_frequencies=grid,
        piecewise=None,
        polarization_table=None,
    )
    return cast("SourceArrays", tabulated)
