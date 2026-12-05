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


#: Absolute tolerance, in Hz, within which a requested frequency is the same as
#: a channel frequency: the one RadioSim frequency-match rule of owner decision
#: D10 (1 Hz absolute, no relative slack). Every path that reads a sampled
#: spectrum or cube at a requested frequency uses it; a run sets its own value
#: with ``sky_model.frequency_match_tolerance_hz``.
FREQUENCY_MATCH_TOLERANCE_HZ: float = 1.0

#: The explicit frequency-resampling rules (owner decision D10): ``cubic`` is
#: pyradiosky's ``subband`` rule (scipy ``interp1d`` cubic spline in the stored
#: quantity), ``loglog`` WODEN's list-spectrum rule (log-log linear between the
#: bracketing samples, linear where either is <= 0), ``nearest`` the nearest
#: sample (ties to the lower frequency).
FREQUENCY_RESAMPLING_RULES: tuple[str, ...] = ("cubic", "loglog", "nearest")


class OffGridFrequencyError(ValueError):
    """A requested frequency is not a sample of a sampled spectrum or cube.

    Raised by the D10 frequency-match rule. The message names every missing
    frequency and how to resample explicitly.
    """


def validate_match_tolerance(tolerance_hz: float, *, label: str) -> float:
    """Return ``tolerance_hz`` as a float, or raise if not finite and >= 0."""
    tolerance = float(tolerance_hz)
    if not np.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError(
            f"{label}: the frequency tolerance must be finite and >= 0 Hz, got "
            f"{tolerance_hz!r}."
        )
    return tolerance


def _format_hz(values: np.ndarray, limit: int = 8) -> str:
    shown = ", ".join(f"{float(v):.17g}" for v in values[:limit])
    more = f", ... ({values.size} in all)" if values.size > limit else ""
    return f"[{shown}{more}] Hz"


def match_channel_indices(
    channel_frequencies: np.ndarray,
    frequencies_hz: Sequence[float] | np.ndarray,
    *,
    tolerance_hz: float = FREQUENCY_MATCH_TOLERANCE_HZ,
    label: str,
) -> np.ndarray:
    """Return, for each requested frequency, the channel that *is* it, or raise.

    A channel matches a request when it lies within ``tolerance_hz``
    (absolute, inclusive) of it; the nearest one wins, and an exact tie goes
    to the lower channel. There is no nearest-channel fallback and no
    extrapolation: a request that no channel matches -- between channels or
    outside the band -- raises :class:`OffGridFrequencyError` naming every such
    request. Extra channels that no request uses are allowed.

    Parameters
    ----------
    channel_frequencies : np.ndarray
        Channel frequencies in Hz, any order.
    frequencies_hz : sequence of float or np.ndarray
        Requested frequencies in Hz.
    tolerance_hz : float, optional
        Absolute match tolerance in Hz. Must be finite and non-negative.
    label : str
        What is being matched, used at the start of the error.

    Returns
    -------
    np.ndarray
        ``int64`` channel indices, one per request, in request order.

    Raises
    ------
    OffGridFrequencyError
        If a request matches no channel within the tolerance.
    ValueError
        If the tolerance is invalid.
    """
    tolerance = validate_match_tolerance(tolerance_hz, label=label)
    channels = np.asarray(channel_frequencies, dtype=np.float64).reshape(-1)
    requested = np.asarray(frequencies_hz, dtype=np.float64).reshape(-1)
    if channels.size == 0:
        raise OffGridFrequencyError(
            f"{label}: there are no channels to match {_format_hz(requested)}."
        )
    offsets = np.abs(channels[None, :] - requested[:, None])
    # Ties go to the lower channel whatever the stored order.
    order = np.argsort(channels, kind="stable")
    nearest = order[np.argmin(offsets[:, order], axis=1)]
    gaps = offsets[np.arange(requested.size), nearest]
    missing = ~(gaps <= tolerance)
    if np.any(missing):
        low = float(np.min(channels))
        high = float(np.max(channels))
        absent = requested[missing]
        outside = absent[(absent < low - tolerance) | (absent > high + tolerance)]
        band = (
            f" {outside.size} of them lie outside the sampled band "
            f"[{low:.17g}, {high:.17g}] Hz."
            if outside.size
            else ""
        )
        nearest_missing = channels[nearest[missing]]
        gaps_missing = gaps[missing]
        shown = "; ".join(
            f"{float(r):.17g} Hz: nearest channel {float(c):.17g} Hz, "
            f"{float(g):.6g} Hz away"
            for r, c, g in zip(
                absent[:8], nearest_missing[:8], gaps_missing[:8], strict=True
            )
        )
        raise OffGridFrequencyError(
            f"{label}: {missing.sum()} requested frequenc"
            f"{'y matches' if missing.sum() == 1 else 'ies match'} no channel within "
            f"{tolerance:g} Hz: {_format_hz(absent)} ({shown}"
            f"{'; ...' if absent.size > 8 else ''}). The {channels.size} "
            f"channel(s) run from {low:.17g} to {high:.17g} Hz.{band} Off-grid "
            "frequencies are not interpolated silently: declare "
            "frequency_resampling (one of "
            f"{', '.join(FREQUENCY_RESAMPLING_RULES)}) on the sky source, or "
            "resample the model with resample_sky_frequencies(); out of band "
            "also needs frequency_extrapolation: true. To accept a larger "
            "frequency offset as the same channel, set "
            "sky_model.frequency_match_tolerance_hz."
        )
    return nearest.astype(np.int64)


def match_channel_index(
    channel_frequencies: np.ndarray,
    frequency_hz: float,
    *,
    tolerance_hz: float = FREQUENCY_MATCH_TOLERANCE_HZ,
    label: str,
) -> int:
    """Return the channel that *is* ``frequency_hz``, or raise.

    The one-frequency form of :func:`match_channel_indices`.

    Raises
    ------
    OffGridFrequencyError
        If no channel lies within the tolerance.
    ValueError
        If the tolerance is invalid.
    """
    return int(
        match_channel_indices(
            channel_frequencies,
            [float(frequency_hz)],
            tolerance_hz=tolerance_hz,
            label=label,
        )[0]
    )
