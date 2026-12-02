"""Explicit observation-frequency validation for lower-level sky APIs."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ..containers._shared import validate_frequency_axis

#: Two frequencies this close (Hz, inclusive) are the same channel. It is the
#: 1 Hz absolute rule of owner decision D10, and pyradiosky's own frequency
#: tolerance.
CHANNEL_MATCH_TOLERANCE_HZ: float = 1.0


def coincident_channels(
    ascending_hz: np.ndarray,
) -> list[tuple[int, int]]:
    """Return the neighbouring channels that are at the same frequency.

    Parameters
    ----------
    ascending_hz : np.ndarray
        Channel frequencies in Hz, in ascending order.

    Returns
    -------
    list of tuple of int
        Positions ``(i, i + 1)`` whose frequencies are at most
        :data:`CHANNEL_MATCH_TOLERANCE_HZ` apart. A request for that frequency
        cannot tell the two channels apart.
    """
    gaps = np.diff(np.asarray(ascending_hz, dtype=np.float64))
    return [
        (int(i), int(i) + 1) for i in np.flatnonzero(gaps <= CHANNEL_MATCH_TOLERANCE_HZ)
    ]


def require_distinct_channels(frequencies_hz: np.ndarray, *, source: str) -> None:
    """Refuse a file with two channels at the same frequency.

    ``source`` names the loader and file and starts the error message.

    Raises
    ------
    ValueError
        If two channels, stored in any order, are at most
        :data:`CHANNEL_MATCH_TOLERANCE_HZ` apart.
    """
    ascending = np.sort(np.asarray(frequencies_hz, dtype=np.float64))
    pairs = coincident_channels(ascending)
    if not pairs:
        return
    shown = "; ".join(
        f"{float(ascending[i])!r} and {float(ascending[j])!r} Hz" for i, j in pairs
    )
    raise ValueError(
        f"{source} stores duplicate channels, at most "
        f"{CHANNEL_MATCH_TOLERANCE_HZ:g} Hz apart ({shown}): the channel for that "
        "frequency is ambiguous. Remove the duplicate channels from the file."
    )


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
