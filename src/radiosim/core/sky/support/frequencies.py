"""Explicit observation-frequency validation for lower-level sky APIs."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ..containers._shared import validate_frequency_axis


def validate_observation_frequencies(
    frequencies: Sequence[float] | np.ndarray,
    *,
    label: str = "observation frequencies",
) -> np.ndarray:
    """Copy and validate an explicit ordered frequency sequence in Hz.

    Parameters
    ----------
    frequencies : sequence of float or np.ndarray
        Explicit observation frequencies in Hz.
    label : str, optional
        Boundary-specific label used in validation errors.

    Returns
    -------
    np.ndarray
        A caller-independent, strictly ascending float64 array in Hz.
    """
    resolved = np.array(frequencies, dtype=np.float64, copy=True)
    return validate_frequency_axis(
        resolved,
        label=label,
        ascending=True,
    )


#: Absolute tolerance, in Hz, within which a requested frequency is the same as
#: a channel frequency.
FREQUENCY_MATCH_TOLERANCE_HZ: float = 1.0


def match_channel_index(
    channel_frequencies: np.ndarray,
    frequency_hz: float,
    *,
    tolerance_hz: float = FREQUENCY_MATCH_TOLERANCE_HZ,
    label: str,
) -> int:
    """Return the channel that *is* ``frequency_hz``, or raise.

    A channel matches when it lies within ``tolerance_hz`` (absolute, inclusive)
    of the request; the nearest one wins. There is no nearest-channel fallback.

    Parameters
    ----------
    channel_frequencies : np.ndarray
        Channel frequencies in Hz, any order.
    frequency_hz : float
        Requested frequency in Hz.
    tolerance_hz : float, optional
        Absolute match tolerance in Hz. Must be finite and non-negative.
    label : str
        What is being matched, used at the start of the error.

    Raises
    ------
    ValueError
        If no channel lies within the tolerance, or the tolerance is invalid.
    """
    tolerance = float(tolerance_hz)
    if not np.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError(
            f"{label}: the frequency tolerance must be finite and >= 0 Hz, got "
            f"{tolerance_hz!r}."
        )
    channels = np.asarray(channel_frequencies, dtype=np.float64)
    requested = float(frequency_hz)
    offsets = np.abs(channels - requested)
    if channels.size:
        index = int(np.argmin(offsets))
        if offsets[index] <= tolerance:
            return index
        nearest = (
            f"the nearest of its {channels.size} channel(s) is "
            f"{float(channels[index]):.17g} Hz, {float(offsets[index]):.6g} Hz away"
        )
    else:
        nearest = "there are no channels"
    raise ValueError(
        f"{label}: {requested:.17g} Hz matches no channel within "
        f"{tolerance:g} Hz; {nearest}."
    )
