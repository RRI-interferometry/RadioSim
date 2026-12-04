"""Point-source Stokes values at one frequency, from the declared spectrum.

One evaluation shared by the bright-source subtraction gate and by the matching
per-channel catalogue cut, so the two decide on identical flux densities.
"""

from __future__ import annotations

import numpy as np

from ..containers.point import PointSourceData
from ..containers.spectral import evaluate_point_flux_at_freq
from .frequencies import FREQUENCY_MATCH_TOLERANCE_HZ, match_channel_index


def point_stokes_at_frequency(
    point: PointSourceData,
    frequency_hz: float,
    ref_freq: np.ndarray,
    *,
    tolerance_hz: float = FREQUENCY_MATCH_TOLERANCE_HZ,
    label: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate I/Q/U/V of every source at ``frequency_hz`` in the stored dtype.

    A sampled :class:`PointSpectrum` must hold ``frequency_hz`` within
    ``tolerance_hz``; otherwise this raises instead of reading the nearest
    sample. A table stated ``polarization_from_reference='fractional'`` is
    made explicit first. The power-law, log-polynomial, ordinary-polynomial
    and piecewise forms are evaluated at ``frequency_hz`` directly, with
    Faraday rotation of Q/U, and polarization tables are interpolated; a
    frequency outside a validity bound raises.
    """
    point = point.with_explicit_polarization()
    spectrum = point.spectrum
    if spectrum is not None:
        _ = match_channel_index(
            spectrum.frequencies, frequency_hz, tolerance_hz=tolerance_hz, label=label
        )
    return evaluate_point_flux_at_freq(
        stokes_i=point.flux,
        stokes_q=point.stokes_q,
        stokes_u=point.stokes_u,
        stokes_v=point.stokes_v,
        spectral_index=point.spectral_index,
        spectral_coeffs=point.spectral_coeffs,
        ref_freq=ref_freq,
        rotation_measure=(
            None if point.polarization is None else point.polarization.rotation_measure
        ),
        per_channel_flux=None if spectrum is None else spectrum.flux,
        per_channel_stokes_q=None if spectrum is None else spectrum.stokes_q,
        per_channel_stokes_u=None if spectrum is None else spectrum.stokes_u,
        per_channel_stokes_v=None if spectrum is None else spectrum.stokes_v,
        channel_frequencies=None if spectrum is None else spectrum.frequencies,
        freq=float(frequency_hz),
        ordinary_polynomial_mask=point.ordinary_polynomial_mask,
        fixed_polarization_mask=point.fixed_polarization_mask,
        piecewise=point.piecewise,
        polarization_table=point.polarization_table,
    )
