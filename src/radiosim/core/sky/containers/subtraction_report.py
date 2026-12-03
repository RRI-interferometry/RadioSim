"""What a bright-source subtraction removed, and what it did not.

:func:`radiosim.core.sky.subtract_bright_sources` attaches one
:class:`SourceSubtractionReport` to the output's
:class:`~.provenance.SkyProvenance`. Every candidate the operation considered
is accounted for once per frequency channel.
"""

from __future__ import annotations

import math
from typing import Any

from pydantic import ConfigDict, model_validator
from pydantic.dataclasses import dataclass

_REPORT_CONFIG = ConfigDict(extra="forbid")

#: Reasons a candidate is listed in ``SourceSubtractionReport.unremoved``.
UNREMOVED_REASONS: dict[str, str] = {
    "max_sources": "dropped by the max_sources cap before fitting",
    "patch_too_small": "fitting patch held fewer than 8 pixels",
    "fit_failed": "the Gaussian fit failed",
    "flux_left": "at least flux_limit_jy of the source is still in the map",
    "over_subtracted": (
        "at least flux_limit_jy more than the catalogue flux, or in automatic "
        "detection than was in the map above the local background, was removed"
    ),
    "blended": (
        "with a catalogue, its fitting patch overlaps another subtracted "
        "candidate's; in automatic detection, the disc its flux left is measured "
        "over holds pixels another candidate was subtracted from; and at least "
        "flux_limit_jy is unaccounted for"
    ),
    "width_at_bound": (
        "automatic detection only: the fitted width ended on its upper bound (FWHM "
        "5 pixels), and at least flux_limit_jy is unaccounted for"
    ),
    "unmeasured": (
        "automatic detection only: the flux left could not be measured (the "
        "measuring disc would reach beyond 60 degrees of the centre, or the known "
        "pixels around it do not span a plane)"
    ),
}

#: The two ways candidates are found.
CANDIDATE_ORIGINS: tuple[str, ...] = ("catalog", "detection")

#: Values of ``InpaintSettings.method`` (``InpaintMethod`` values).
INPAINT_METHODS: tuple[str, ...] = (
    "minimum_curvature",
    "harmonic",
    "fitted_background",
)


@dataclass(frozen=True, config=_REPORT_CONFIG)
class InpaintSettings:
    """How the pixels masked around subtracted sources were filled.

    Attributes
    ----------
    method
        ``"minimum_curvature"``, ``"harmonic"`` or ``"fitted_background"``
        (:class:`~radiosim.core.sky.InpaintMethod`).
    mask_sigma
        Pixels within ``mask_sigma`` fitted sigmas of a source centre were
        filled.
    lmax, rtol, max_iterations
        The band limit and stop criteria of the harmonic fill; ``None`` for the
        other methods.
    iterations
        Iterations the harmonic fill took in each channel of the map (0 where
        nothing was filled); ``None`` for the other methods.
    """

    method: str
    mask_sigma: float
    lmax: int | None = None
    rtol: float | None = None
    max_iterations: int | None = None
    iterations: tuple[int, ...] | None = None

    @model_validator(mode="after")
    def _validate(self) -> InpaintSettings:
        if self.method not in INPAINT_METHODS:
            raise ValueError(
                f"InpaintSettings.method must be one of {INPAINT_METHODS}, got "
                f"{self.method!r}."
            )
        if not self.mask_sigma > 0.0:
            raise ValueError("InpaintSettings.mask_sigma must be positive.")
        harmonic = (self.lmax, self.rtol, self.max_iterations, self.iterations)
        if self.method == "harmonic":
            if any(value is None for value in harmonic):
                raise ValueError(
                    "InpaintSettings: the harmonic fill records lmax, rtol, "
                    "max_iterations and iterations."
                )
        elif any(value is not None for value in harmonic):
            raise ValueError(
                "InpaintSettings: lmax, rtol, max_iterations and iterations "
                "belong to the harmonic fill only."
            )
        return self


@dataclass(frozen=True, config=_REPORT_CONFIG)
class UnremovedSource:
    """One candidate that is not shown to have been removed.

    Attributes
    ----------
    lon_rad, lat_rad
        Centre of the candidate's pixel, longitude and latitude in the map's
        own coordinate frame (``SourceSubtractionReport.coordinate_frame``).
    reason
        A key of :data:`UNREMOVED_REASONS`.
    channels
        Indices of the affected channels.
    expected_jy
        Catalogue flux density in each of ``channels``, summed over the
        catalogue sources at or above the threshold that share the pixel.
        ``None`` for a detected candidate, whose true flux is unknown.
    removed_jy
        Net flux density removed in each of ``channels``: the sum of the fitted
        Gaussian over the fitting patch, minus what inpainting put back in the
        source's core. Negative when inpainting put back more. For a ``blended``
        candidate it includes what the overlapping candidates did to the core.
    """

    lon_rad: float
    lat_rad: float
    reason: str
    channels: tuple[int, ...]
    expected_jy: tuple[float, ...] | None
    removed_jy: tuple[float, ...]

    @model_validator(mode="after")
    def _validate(self) -> UnremovedSource:
        if self.reason not in UNREMOVED_REASONS:
            raise ValueError(
                f"UnremovedSource.reason must be one of {sorted(UNREMOVED_REASONS)}, "
                f"got {self.reason!r}."
            )
        n = len(self.channels)
        if len(self.removed_jy) != n or (
            self.expected_jy is not None and len(self.expected_jy) != n
        ):
            raise ValueError(
                "UnremovedSource: channels, removed_jy and expected_jy must have "
                "the same length."
            )
        return self


@dataclass(frozen=True, config=_REPORT_CONFIG)
class SourceSubtractionReport:
    """Account of one :func:`subtract_bright_sources` run.

    The three ``n_*`` outcome tuples hold one count per channel of the map.
    In every channel they add up to ``n_candidates``.

    With ``candidate_origin="detection"`` the flux each subtracted source left
    is measured on the finished map against a local background (the thin-plate
    spline through the known pixels around a disc of ``flux_left_radius_sigma``
    fitted sigmas); the measurement is only as good as that background, and
    structure in the map around the disc moves it either way. A source wider
    than the fit can be counted in ``n_below_threshold`` and left whole, and a
    source whose peak pixel is below ``detection_peak_fraction`` of the
    threshold is not a candidate at all. With a catalogue the shortfall is
    measured against the catalogue's flux and reported.

    Attributes
    ----------
    candidate_origin
        ``"catalog"`` or ``"detection"``.
    coordinate_frame
        Frame of the positions in ``unremoved``.
    channel_frequencies_hz
        Channel frequencies of the map the counts refer to.
    frequency_tolerance_hz
        Tolerance used to match frequencies to channels (Hz).
    n_candidates
        Candidates considered, including any dropped by ``max_sources``. Catalogue
        sources that share a pixel are one candidate.
    n_removed
        Candidates subtracted in the channel, with nothing of ``flux_limit_jy``
        or more unaccounted for.
    n_below_threshold
        Candidates that failed the gate in the channel and were left untouched.
    n_not_removed
        Candidates listed in ``unremoved`` for the channel.
    inpaint
        How the masked pixels were filled; ``None`` when nothing was inpainted
        (``inpaint_mask_sigma=0``).
    flux_left_radius_sigma
        Automatic detection: the radius, in fitted major-axis sigmas past the
        fitted centre's offset, of the disc over which the flux each source
        left was measured. ``None`` with a catalogue.
    unremoved
        The candidates counted in ``n_not_removed``.
    """

    candidate_origin: str
    coordinate_frame: str
    channel_frequencies_hz: tuple[float, ...]
    frequency_tolerance_hz: float
    n_candidates: int
    n_removed: tuple[int, ...]
    n_below_threshold: tuple[int, ...]
    n_not_removed: tuple[int, ...]
    inpaint: InpaintSettings | None
    flux_left_radius_sigma: float | None
    unremoved: tuple[UnremovedSource, ...] = ()

    @model_validator(mode="after")
    def _validate(self) -> SourceSubtractionReport:
        if self.candidate_origin not in CANDIDATE_ORIGINS:
            raise ValueError(
                "SourceSubtractionReport.candidate_origin must be one of "
                f"{CANDIDATE_ORIGINS}, got {self.candidate_origin!r}."
            )
        detected = self.candidate_origin == "detection"
        radius = self.flux_left_radius_sigma
        if detected and (radius is None or not math.isfinite(radius) or radius <= 0):
            raise ValueError(
                "SourceSubtractionReport: automatic detection needs a finite, "
                f"positive flux_left_radius_sigma, got {radius!r}."
            )
        if not detected and radius is not None:
            raise ValueError(
                "SourceSubtractionReport: flux_left_radius_sigma belongs to "
                "automatic detection; a catalogue run has None."
            )
        n_freq = len(self.channel_frequencies_hz)
        listed = [0] * n_freq
        for source in self.unremoved:
            for channel in source.channels:
                if not 0 <= channel < n_freq:
                    raise ValueError(
                        "SourceSubtractionReport: unremoved channel "
                        f"{channel} is outside the {n_freq} reported channels."
                    )
                listed[channel] += 1
        if tuple(listed) != self.n_not_removed:
            raise ValueError(
                "SourceSubtractionReport: n_not_removed does not match the "
                "unremoved entries."
            )
        for counts in (self.n_removed, self.n_below_threshold):
            if len(counts) != n_freq:
                raise ValueError(
                    "SourceSubtractionReport: outcome counts need one entry per "
                    "channel."
                )
        if (
            self.inpaint is not None
            and self.inpaint.iterations is not None
            and len(self.inpaint.iterations) != n_freq
        ):
            raise ValueError(
                "SourceSubtractionReport: inpaint.iterations needs one entry per "
                "channel."
            )
        if any(
            removed + below + left != self.n_candidates
            for removed, below, left in zip(
                self.n_removed,
                self.n_below_threshold,
                self.n_not_removed,
                strict=True,
            )
        ):
            raise ValueError(
                "SourceSubtractionReport: the outcomes in each channel must add "
                "up to n_candidates."
            )
        return self

    @property
    def is_complete(self) -> bool:
        """True when no candidate is left unaccounted for."""
        return not self.unremoved

    def summary(self) -> str:
        """Return a one-line account, with the unremoved candidates by reason."""
        reasons: dict[str, int] = {}
        for source in self.unremoved:
            reasons[source.reason] = reasons.get(source.reason, 0) + 1
        text = (
            f"{self.n_candidates} {self.candidate_origin} candidate(s) in "
            f"{len(self.channel_frequencies_hz)} channel(s): "
            f"removed={sum(self.n_removed)}, "
            f"below_threshold={sum(self.n_below_threshold)}, "
            f"not_removed={sum(self.n_not_removed)}"
        )
        if reasons:
            detail = ", ".join(f"{name}: {count}" for name, count in reasons.items())
            text += f" ({len(self.unremoved)} candidate(s); {detail})"
        return text

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return {
            "candidate_origin": self.candidate_origin,
            "coordinate_frame": self.coordinate_frame,
            "channel_frequencies_hz": list(self.channel_frequencies_hz),
            "frequency_tolerance_hz": self.frequency_tolerance_hz,
            "n_candidates": self.n_candidates,
            "n_removed": list(self.n_removed),
            "n_below_threshold": list(self.n_below_threshold),
            "n_not_removed": list(self.n_not_removed),
            "inpaint": (
                None
                if self.inpaint is None
                else {
                    "method": self.inpaint.method,
                    "mask_sigma": self.inpaint.mask_sigma,
                    "lmax": self.inpaint.lmax,
                    "rtol": self.inpaint.rtol,
                    "max_iterations": self.inpaint.max_iterations,
                    "iterations": (
                        None
                        if self.inpaint.iterations is None
                        else list(self.inpaint.iterations)
                    ),
                }
            ),
            "flux_left_radius_sigma": self.flux_left_radius_sigma,
            "unremoved": [
                {
                    "lon_rad": source.lon_rad,
                    "lat_rad": source.lat_rad,
                    "reason": source.reason,
                    "channels": list(source.channels),
                    "expected_jy": (
                        None if source.expected_jy is None else list(source.expected_jy)
                    ),
                    "removed_jy": list(source.removed_jy),
                }
                for source in self.unremoved
            ],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SourceSubtractionReport:
        """Rebuild a report from :meth:`to_dict` output."""
        values = dict(data)
        values["unremoved"] = tuple(
            UnremovedSource(**entry) for entry in values.get("unremoved", ())
        )
        if "inpaint" not in values:
            raise ValueError(
                "SourceSubtractionReport.from_dict: the saved report has no "
                "'inpaint' record (it was written before inpaint_method existed); "
                "subtract again to regenerate it."
            )
        if "flux_left_radius_sigma" not in values:
            raise ValueError(
                "SourceSubtractionReport.from_dict: the saved report has no "
                "'flux_left_radius_sigma' (it was written before the flux left "
                "by detected sources was measured); subtract again to regenerate "
                "it."
            )
        inpaint = values["inpaint"]
        if inpaint is not None:
            inpaint = dict(inpaint)
            if inpaint.get("iterations") is not None:
                inpaint["iterations"] = tuple(inpaint["iterations"])
            values["inpaint"] = InpaintSettings(**inpaint)
        return cls(**values)
