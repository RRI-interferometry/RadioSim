"""Point-source columnar payload + per-channel spectrum table.

Provides :class:`PointSourceData` (Nx columns of RA/Dec/flux/Stokes/etc.)
and :class:`PointSpectrum` (lossless per-channel flux samples, used by
catalogues that supply tabulated spectra rather than spectral indices).

``SourceArrays`` is the flat-dict view consumed by the visibility code.

The optional per-source extension fields (Gaussian morphology, rotation
measure, source name/id, extra columns) live in dedicated frozen
sub-dataclasses (:class:`PointMorphology`, :class:`PointPolarization`,
:class:`PointMetadata`) so each block carries its own all-or-nothing
shape rules and so adding a future field — e.g. an RM uncertainty — is
local.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import field
from typing import TypedDict, TypeVar, cast

import numpy as np
from pydantic import ConfigDict, field_validator, model_validator
from pydantic.dataclasses import dataclass
from typing_extensions import ReadOnly, override

from ._shared import (
    FROZEN_NDARRAY_CONFIG,
    _freeze,
    arrays_equal,
    as_float64_column,
    require_floating_array,
    validate_frequency_axis,
    validate_mask,
)
from .constants import SpectralType

#: PointSourceData is nested-only: flat per-source column dicts are packed into
#: the nested sub-blocks by support.point_builder.point_source_data_from_mapping
#: *before* construction. Forbidding extras turns a stray flat kwarg passed to
#: the raw constructor into a loud error instead of a silently-dropped column.
_POINT_SOURCE_DATA_CONFIG = ConfigDict(arbitrary_types_allowed=True, extra="forbid")


def _normalize_row_mask(value: object, *, label: str) -> np.ndarray | None:
    """Validate a boolean per-row mask; an all-false mask is ``None``."""
    if value is None:
        return None
    mask = np.asarray(value)
    if mask.dtype != np.bool_:
        raise ValueError(f"{label} must be a boolean array, got dtype {mask.dtype}.")
    if mask.ndim != 1:
        raise ValueError(f"{label} must be 1-D, got shape {mask.shape}.")
    if not bool(np.any(mask)):
        return None
    return mask


def normalize_ordinary_polynomial_mask(value: object) -> np.ndarray | None:
    """Validate an ordinary-polynomial row mask; an all-false mask is ``None``.

    The mask must be a 1-D boolean array (integer or float masks are rejected
    so a 0/1 array can never be mistaken for row indices). ``None`` and a mask
    selecting no row both mean "every ``spectral_coeffs`` row is logarithmic",
    and are normalized to ``None`` so equality and the log-only solver paths
    stay identical to a payload that never carried a mask.
    """
    return _normalize_row_mask(value, label="ordinary_polynomial_mask")


def normalize_fixed_polarization_mask(value: object) -> np.ndarray | None:
    """Validate a fixed-polarization row mask; an all-false mask is ``None``.

    Same rules as :func:`normalize_ordinary_polynomial_mask`. ``None`` and a
    mask selecting no row both mean that every row's polarization follows its
    Stokes I spectrum.
    """
    return _normalize_row_mask(value, label="fixed_polarization_mask")


# =============================================================================
# SourceArrays TypedDict
# =============================================================================


class SourceArrays(TypedDict):
    """Return type for point-source array extraction.

    Read-only keys match the interface consumed by ``visibility.py``. The flat
    layout is preserved on purpose so the visibility code does not need
    to traverse the nested PointSourceData sub-objects. Extraction returns
    caller-owned dictionaries; public Simulator snapshots additionally enforce
    mapping and array-buffer immutability at runtime.
    """

    ra_rad: ReadOnly[np.ndarray]
    dec_rad: ReadOnly[np.ndarray]
    flux: ReadOnly[np.ndarray]
    spectral_index: ReadOnly[np.ndarray]
    stokes_q: ReadOnly[np.ndarray]
    stokes_u: ReadOnly[np.ndarray]
    stokes_v: ReadOnly[np.ndarray]
    ref_freq: ReadOnly[np.ndarray]
    rotation_measure: ReadOnly[np.ndarray | None]
    major_arcsec: ReadOnly[np.ndarray | None]
    minor_arcsec: ReadOnly[np.ndarray | None]
    pa_deg: ReadOnly[np.ndarray | None]
    spectral_coeffs: ReadOnly[np.ndarray | None]
    ordinary_polynomial_mask: ReadOnly[np.ndarray | None]
    fixed_polarization_mask: ReadOnly[np.ndarray | None]
    per_channel_flux: ReadOnly[np.ndarray | None]
    per_channel_stokes_q: ReadOnly[np.ndarray | None]
    per_channel_stokes_u: ReadOnly[np.ndarray | None]
    per_channel_stokes_v: ReadOnly[np.ndarray | None]
    channel_frequencies: ReadOnly[np.ndarray | None]
    piecewise: ReadOnly[PointPiecewiseSpectrum | None]
    polarization_table: ReadOnly[PointPolarizationTable | None]


def empty_source_arrays() -> SourceArrays:
    """Return an empty ``SourceArrays`` dict (zero-length float64 arrays)."""
    z = np.zeros(0, dtype=np.float64)
    return {
        "ra_rad": z.copy(),
        "dec_rad": z.copy(),
        "flux": z.copy(),
        "spectral_index": z.copy(),
        "stokes_q": z.copy(),
        "stokes_u": z.copy(),
        "stokes_v": z.copy(),
        "ref_freq": z.copy(),
        "rotation_measure": None,
        "major_arcsec": None,
        "minor_arcsec": None,
        "pa_deg": None,
        "spectral_coeffs": None,
        "ordinary_polynomial_mask": None,
        "fixed_polarization_mask": None,
        "per_channel_flux": None,
        "per_channel_stokes_q": None,
        "per_channel_stokes_u": None,
        "per_channel_stokes_v": None,
        "channel_frequencies": None,
        "piecewise": None,
        "polarization_table": None,
    }


# =============================================================================
# PointSpectrum (per-channel flux table)
# =============================================================================


#: The one value of :attr:`PointSpectrum.polarization_from_reference`.
POLARIZATION_FROM_REFERENCE_FRACTIONAL = "fractional"

#: The two declarations of an independent polarization table's Q and U.
FARADAY_INTRINSIC = "intrinsic"
FARADAY_ROTATED = "rotated"
FARADAY_DECLARATIONS: tuple[str, ...] = (FARADAY_INTRINSIC, FARADAY_ROTATED)


def _padded_float_equal(
    a: np.ndarray, b: np.ndarray, *, close: bool, rtol: float, atol: float
) -> bool:
    """Compare NaN-padded float tables: NaN padding counts as equal."""
    if a.shape != b.shape:
        return False
    if close:
        return bool(np.allclose(a, b, rtol=rtol, atol=atol, equal_nan=True))
    return bool(np.array_equal(a, b, equal_nan=True))


def _finite_prefix_counts(table: np.ndarray, *, label: str) -> np.ndarray:
    """Return, per row, the length of a finite prefix followed by NaN padding.

    A row is ``k`` finite values then ``NaN`` to the end. A NaN inside the
    prefix, or a finite value after the padding starts, or an infinity, is
    refused.
    """
    finite = np.isfinite(table)
    padding = np.isnan(table)
    if np.any(~finite & ~padding):
        raise ValueError(f"{label} holds an infinite value.")
    counts = np.sum(finite, axis=1)
    positions: np.ndarray = np.arange(int(table.shape[1]))
    if not np.array_equal(finite, positions[None, :] < counts[:, None]):
        raise ValueError(
            f"{label}: each row must be its values first, then NaN padding to "
            "the end; a NaN between two values, or a value after the padding, "
            "is not allowed."
        )
    return counts.astype(np.int64)


@dataclass(frozen=True, eq=False, config=FROZEN_NDARRAY_CONFIG)
class PointSpectrum:
    """Lossless multi-frequency Stokes-flux samples for point sources.

    All map arrays have shape ``(n_freq, N)``. Q and U are paired (both or
    neither); V is independently optional. ``frequencies`` is 1-D, strictly
    ascending, finite, and positive. When attached to a
    :class:`PointSourceData`, ``N`` matches the source count and consumers
    read the channel that is each observation frequency (the D10
    frequency-match rule, 1 Hz absolute); an off-grid frequency raises
    instead of taking a nearest channel.

    Polarization of a table without Q/U or V
    ----------------------------------------
    A table that has no Q and U (or no V) gives those Stokes parameters at no
    frequency. When the owning source's reference Q, U or V is nonzero, the
    source must state how they follow the table in
    ``polarization_from_reference``; there is no default, and a payload that
    needs the statement and lacks it is refused. Its one value,
    ``"fractional"``, means the missing Stokes parameters keep the reference
    polarized fraction: ``X(nu) = X_ref * I(nu) / I_ref`` for ``X`` in Q, U, V,
    with ``I_ref`` the table value at the channel that matches the reference
    frequency, and the rotation measure turns Q and U by
    ``RM (lambda^2 - lambda_ref^2)`` as on every other spectral form. The
    statement is refused where nothing depends on it (the table carries the
    missing columns, or every reference value they would follow is zero).
    :meth:`from_polarization_fractions` builds explicit Q/U/V tables instead.

    Frequency-axis dtype policy
    ---------------------------
    ``frequencies`` is **always stored as float64**, independent of the flux
    precision (which governs the ``flux`` / ``stokes_*`` arrays). This is the
    same policy as :class:`~.healpix.HealpixData.frequencies`, so a
    HEALPix↔point round-trip leaves the frequency-axis dtype unchanged. The
    policy is enforced by :func:`._shared.validate_frequency_axis`.

    Flux-table dtype policy
    -----------------------
    ``flux`` and optional ``stokes_*`` tables must use a floating dtype
    (``float32`` or ``float64``). Integer, complex, and object arrays are
    rejected at construction via :func:`._shared.require_floating_array`.
    """

    flux: np.ndarray  # shape (n_freq, N), Stokes I in Jy
    frequencies: np.ndarray  # shape (n_freq,), Hz, ascending, always float64
    stokes_q: np.ndarray | None = None  # shape (n_freq, N)
    stokes_u: np.ndarray | None = None  # shape (n_freq, N)
    stokes_v: np.ndarray | None = None  # shape (n_freq, N)
    # How Q/U/V missing from the table follow it ("fractional"), or None.
    polarization_from_reference: str | None = None

    @field_validator("frequencies", mode="before")
    @classmethod
    def _validate_frequencies(cls, value: object) -> np.ndarray:
        return validate_frequency_axis(
            value, label="PointSpectrum.frequencies", ascending=True
        )

    @model_validator(mode="after")
    def _validate_shapes(self) -> PointSpectrum:
        statement = self.polarization_from_reference
        if statement is not None:
            if statement != POLARIZATION_FROM_REFERENCE_FRACTIONAL:
                raise ValueError(
                    "PointSpectrum.polarization_from_reference must be "
                    f"{POLARIZATION_FROM_REFERENCE_FRACTIONAL!r} or None, got "
                    f"{statement!r}."
                )
            if self.stokes_q is not None and self.stokes_v is not None:
                raise ValueError(
                    "PointSpectrum.polarization_from_reference is set but the "
                    "table carries Q, U and V itself: nothing is taken from the "
                    "reference. Remove the statement."
                )
        require_floating_array(self.flux, label="PointSpectrum.flux")
        for name in ("stokes_q", "stokes_u", "stokes_v"):
            require_floating_array(getattr(self, name), label=f"PointSpectrum.{name}")
        if self.flux.ndim != 2 or self.flux.shape[0] != self.frequencies.size:
            raise ValueError(
                f"PointSpectrum.flux shape {self.flux.shape} does not match "
                f"frequencies (expected first axis = {self.frequencies.size})."
            )
        if (self.stokes_q is None) != (self.stokes_u is None):
            raise ValueError(
                "PointSpectrum.stokes_q and stokes_u must be set together."
            )
        for name in ("stokes_q", "stokes_u", "stokes_v"):
            arr = getattr(self, name)
            if arr is not None and arr.shape != self.flux.shape:
                raise ValueError(
                    f"PointSpectrum.{name} shape {arr.shape} does not match "
                    f"flux shape {self.flux.shape}."
                )
        for arr in (
            self.flux,
            self.frequencies,
            self.stokes_q,
            self.stokes_u,
            self.stokes_v,
        ):
            _ = _freeze(arr)
        return self

    @property
    def n_frequencies(self) -> int:
        return int(self.frequencies.size)

    @property
    def n_sources(self) -> int:
        return int(self.flux.shape[1])

    def masked_sources(self, mask: np.ndarray) -> PointSpectrum:
        """Return a new PointSpectrum with a boolean mask applied along sources."""
        mask = validate_mask(mask, self.n_sources, label="PointSpectrum mask")
        return PointSpectrum(
            flux=self.flux[:, mask],
            frequencies=self.frequencies,
            stokes_q=self.stokes_q[:, mask] if self.stokes_q is not None else None,
            stokes_u=self.stokes_u[:, mask] if self.stokes_u is not None else None,
            stokes_v=self.stokes_v[:, mask] if self.stokes_v is not None else None,
            polarization_from_reference=self.polarization_from_reference,
        )

    @classmethod
    def from_polarization_fractions(
        cls,
        flux: np.ndarray,
        frequencies: np.ndarray,
        *,
        fraction_q: np.ndarray,
        fraction_u: np.ndarray,
        fraction_v: np.ndarray,
        rotation_measure: np.ndarray,
        reference_wavelength_m: float | np.ndarray,
    ) -> PointSpectrum:
        r"""Build a table with explicit Q, U and V from polarized fractions.

        For each source ``s`` and channel ``c``, with
        ``Delta = RM_s (lambda_c^2 - lambda_ref^2)`` and
        ``lambda_c = c / nu_c``::

            Q = I (q cos 2 Delta - u sin 2 Delta)
            U = I (q sin 2 Delta + u cos 2 Delta)
            V = I v

        so ``q``, ``u``, ``v`` are the fractions ``Q/I``, ``U/I``, ``V/I`` at the
        stated reference wavelength. The table that comes back carries Q, U and
        V itself, so it is evaluated as an ordinary table: its source must not
        also carry a rotation measure.

        Parameters
        ----------
        flux : np.ndarray
            Stokes I table in Jy, shape ``(n_freq, N)``.
        frequencies : np.ndarray
            Channel frequencies in Hz, shape ``(n_freq,)``, strictly ascending.
        fraction_q, fraction_u, fraction_v : np.ndarray
            Polarized fractions at the reference wavelength, shape ``(N,)``.
        rotation_measure : np.ndarray
            Rotation measure in rad/m^2, shape ``(N,)``.
        reference_wavelength_m : float or np.ndarray
            Wavelength in metres at which the fractions hold, scalar or
            ``(N,)``. Required: it fixes the angle of the linear polarization.
        """
        from .constants import C_LIGHT

        flux_arr = np.asarray(flux)
        freqs = validate_frequency_axis(
            frequencies, label="PointSpectrum.frequencies", ascending=True
        )
        if flux_arr.ndim != 2 or flux_arr.shape[0] != freqs.size:
            raise ValueError(
                f"from_polarization_fractions: flux shape {flux_arr.shape} does not "
                f"match {freqs.size} frequencies."
            )
        n = flux_arr.shape[1]
        columns: dict[str, np.ndarray] = {}
        for name, value in (
            ("fraction_q", fraction_q),
            ("fraction_u", fraction_u),
            ("fraction_v", fraction_v),
            ("rotation_measure", rotation_measure),
        ):
            arr = np.asarray(value, dtype=np.float64)
            if arr.shape != (n,) or not np.all(np.isfinite(arr)):
                raise ValueError(
                    f"from_polarization_fractions: {name} must be {n} finite "
                    f"values, got shape {arr.shape}."
                )
            columns[name] = arr
        wavelength = np.broadcast_to(
            np.asarray(reference_wavelength_m, dtype=np.float64), (n,)
        )
        if not np.all(np.isfinite(wavelength)) or np.any(wavelength <= 0):
            raise ValueError(
                "from_polarization_fractions: reference_wavelength_m must be "
                "finite and positive."
            )
        channel_wavelength = C_LIGHT / freqs[:, None]
        delta = columns["rotation_measure"][None, :] * (
            channel_wavelength**2 - wavelength[None, :] ** 2
        )
        cos2 = np.cos(2.0 * delta)
        sin2 = np.sin(2.0 * delta)
        q_frac = columns["fraction_q"][None, :]
        u_frac = columns["fraction_u"][None, :]
        dtype = flux_arr.dtype
        return cls(
            flux=flux_arr,
            frequencies=freqs,
            stokes_q=(flux_arr * (q_frac * cos2 - u_frac * sin2)).astype(dtype),
            stokes_u=(flux_arr * (q_frac * sin2 + u_frac * cos2)).astype(dtype),
            stokes_v=(flux_arr * columns["fraction_v"][None, :]).astype(dtype),
        )

    __hash__ = None  # type: ignore[assignment]

    def _compare(
        self, other: PointSpectrum, *, close: bool, rtol: float, atol: float
    ) -> bool:
        if self.polarization_from_reference != other.polarization_from_reference:
            return False
        for name in ("flux", "frequencies", "stokes_q", "stokes_u", "stokes_v"):
            if not arrays_equal(
                getattr(self, name),
                getattr(other, name),
                close=close,
                rtol=rtol,
                atol=atol,
            ):
                return False
        return True

    @override
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PointSpectrum):
            return NotImplemented
        return self._compare(other, close=False, rtol=0.0, atol=0.0)

    def is_close(
        self, other: PointSpectrum, *, rtol: float = 1e-7, atol: float = 0.0
    ) -> bool:
        if not isinstance(other, PointSpectrum):
            return False
        return self._compare(other, close=True, rtol=rtol, atol=atol)


# =============================================================================
# Piecewise power-law Stokes I spectrum
# =============================================================================


def _pad_rows(rows: object, *, label: str) -> np.ndarray:
    """Pack a sequence of 1-D rows into a NaN-padded float64 table."""
    if isinstance(rows, np.ndarray) and rows.ndim == 2:
        return np.array(rows, dtype=np.float64)
    if not isinstance(rows, (list, tuple)):
        raise ValueError(f"{label} must be a 2-D array or a sequence of rows.")
    sequence = cast("list[object] | tuple[object, ...]", rows)
    packed = [np.atleast_1d(np.asarray(row, dtype=np.float64)) for row in sequence]
    for row in packed:
        if row.ndim != 1:
            raise ValueError(f"{label}: every row must be 1-D.")
    width = max((row.size for row in packed), default=0)
    table = np.full((len(packed), width), np.nan, dtype=np.float64)
    for i, row in enumerate(packed):
        table[i, : row.size] = row
    return table


@dataclass(frozen=True, eq=False, config=FROZEN_NDARRAY_CONFIG)
class PointPiecewiseSpectrum:
    r"""Piecewise power-law Stokes I spectra and optional validity bounds.

    Row ``s`` has ``K_s`` break frequencies ``b_1 < ... < b_K`` (Hz) and
    ``K_s + 1`` spectral indices ``alpha_0 ... alpha_K``, one per segment:
    segment ``k`` spans ``[b_k, b_{k+1}]`` with ``b_0 = 0`` and
    ``b_{K+1} = infinity``. With the reference flux ``S_ref`` at the reference
    frequency ``nu_ref`` (the owning source's ``flux`` and ``ref_freq``)::

        S(nu) = S_ref * prod_k (clip(nu, b_k, b_{k+1}) / clip(nu_ref, b_k, b_{k+1})) ** alpha_k

    Every segment between ``nu_ref`` and ``nu`` contributes its own power law,
    so the flux is continuous at every break; a segment that holds both
    frequencies contributes ``(nu / nu_ref) ** alpha_k``, the single power law.
    A reference on a break is the shared value of both adjacent segments.
    Q, U and V follow the same scaling (constant polarized fraction and
    angle); the rotation measure then turns Q and U as on every other form.

    Storage: ``break_frequencies`` is ``(N, K)`` and ``segment_indices`` is
    ``(N, K + 1)``, float64, each row its values first and ``NaN`` padding to
    the end. A row with no break (all ``NaN``) is not piecewise: its I
    follows the source's other spectral fields. Two or more segments means
    one or more breaks.

    ``lower_bound_hz`` and ``upper_bound_hz`` (``(N,)``, ``NaN`` = no bound)
    are optional validity bounds, allowed on any row: a requested frequency
    below a lower or above an upper bound raises instead of extrapolating. On
    a piecewise row every break lies strictly inside the bounds, so the outer
    segments extend to the bounds.
    """

    break_frequencies: np.ndarray  # (N, K) Hz, NaN-padded
    segment_indices: np.ndarray  # (N, K + 1), NaN-padded
    lower_bound_hz: np.ndarray  # (N,) Hz, NaN = no bound
    upper_bound_hz: np.ndarray  # (N,) Hz, NaN = no bound

    @field_validator("break_frequencies", "segment_indices", mode="before")
    @classmethod
    def _as_table(cls, value: object) -> np.ndarray:
        return _pad_rows(value, label="PointPiecewiseSpectrum table")

    @field_validator("lower_bound_hz", "upper_bound_hz", mode="before")
    @classmethod
    def _as_bound(cls, value: object) -> np.ndarray:
        return np.array(value, dtype=np.float64)

    @model_validator(mode="after")
    def _validate(self) -> PointPiecewiseSpectrum:
        breaks = self.break_frequencies
        indices = self.segment_indices
        n = breaks.shape[0]
        if breaks.ndim != 2 or indices.ndim != 2 or indices.shape[0] != n:
            raise ValueError(
                "PointPiecewiseSpectrum: break_frequencies and segment_indices "
                "must be 2-D with one row per source."
            )
        for name in ("lower_bound_hz", "upper_bound_hz"):
            bound = getattr(self, name)
            if bound.shape != (n,):
                raise ValueError(
                    f"PointPiecewiseSpectrum.{name} has shape {bound.shape}, "
                    f"expected ({n},)."
                )
            given = ~np.isnan(bound)
            if np.any(given & ~(np.isfinite(bound) & (bound > 0))):
                raise ValueError(
                    f"PointPiecewiseSpectrum.{name} must be finite and positive "
                    "where given (NaN means no bound)."
                )
        n_breaks = _finite_prefix_counts(
            breaks, label="PointPiecewiseSpectrum.break_frequencies"
        )
        n_indices = _finite_prefix_counts(
            indices, label="PointPiecewiseSpectrum.segment_indices"
        )
        expected = np.where(n_breaks > 0, n_breaks + 1, 0)
        wrong = np.flatnonzero(n_indices != expected)
        if wrong.size:
            row = int(wrong[0])
            raise ValueError(
                f"PointPiecewiseSpectrum: row {row} has {int(n_breaks[row])} "
                f"break(s) and {int(n_indices[row])} segment index(es); a "
                "piecewise row needs one index per segment (breaks + 1), and a "
                "row without breaks needs none."
            )
        filled = np.where(np.isnan(breaks), np.inf, breaks)
        if np.any(filled <= 0):
            raise ValueError(
                "PointPiecewiseSpectrum.break_frequencies must be positive."
            )
        if filled.shape[1] > 1:
            with np.errstate(invalid="ignore"):
                steps = np.diff(filled, axis=1)
            finite_pairs = np.isfinite(filled[:, 1:])
            if np.any(finite_pairs & ~(steps > 0)):
                raise ValueError(
                    "PointPiecewiseSpectrum.break_frequencies must be strictly "
                    "increasing in every row."
                )
        lower = self.lower_bound_hz
        upper = self.upper_bound_hz
        both = ~np.isnan(lower) & ~np.isnan(upper)
        if np.any(both & ~(lower < upper)):
            raise ValueError(
                "PointPiecewiseSpectrum: lower_bound_hz must be below upper_bound_hz."
            )
        piecewise = n_breaks > 0
        first = np.where(piecewise, breaks[:, 0] if breaks.shape[1] else np.nan, np.nan)
        last_index = np.maximum(n_breaks - 1, 0)
        last = np.where(
            piecewise,
            np.take_along_axis(filled, last_index[:, None], axis=1)[:, 0]
            if breaks.shape[1]
            else np.nan,
            np.nan,
        )
        low_given = piecewise & ~np.isnan(lower)
        high_given = piecewise & ~np.isnan(upper)
        if np.any(low_given & ~(first > lower)) or np.any(high_given & ~(last < upper)):
            raise ValueError(
                "PointPiecewiseSpectrum: every break must lie strictly inside "
                "the row's validity bounds."
            )
        for arr in (breaks, indices, lower, upper):
            _ = _freeze(arr)
        return self

    @classmethod
    def from_rows(
        cls,
        break_frequencies: object,
        segment_indices: object,
        *,
        lower_bound_hz: object = None,
        upper_bound_hz: object = None,
    ) -> PointPiecewiseSpectrum:
        """Build the block from per-source rows of unequal length.

        ``break_frequencies[s]`` and ``segment_indices[s]`` are sequences (an
        empty break row with an empty index row means "not piecewise"). A
        bound of ``None`` means no bound on any row; otherwise give ``(N,)``
        values with ``NaN`` for no bound.
        """
        breaks = _pad_rows(break_frequencies, label="break_frequencies")
        n = breaks.shape[0]
        return cls(
            break_frequencies=breaks,
            segment_indices=_pad_rows(segment_indices, label="segment_indices"),
            lower_bound_hz=np.asarray(
                np.full(n, np.nan) if lower_bound_hz is None else lower_bound_hz,
                dtype=np.float64,
            ),
            upper_bound_hz=np.asarray(
                np.full(n, np.nan) if upper_bound_hz is None else upper_bound_hz,
                dtype=np.float64,
            ),
        )

    @property
    def n_sources(self) -> int:
        return int(self.break_frequencies.shape[0])

    @property
    def n_breaks(self) -> np.ndarray:
        """Number of breaks per row, shape ``(N,)``."""
        return np.sum(np.isfinite(self.break_frequencies), axis=1)

    @property
    def piecewise_rows(self) -> np.ndarray:
        """Rows with at least one break, shape ``(N,)`` bool."""
        return self.n_breaks > 0

    @property
    def bounded_rows(self) -> np.ndarray:
        """Rows with a lower or an upper validity bound, shape ``(N,)`` bool."""
        return ~np.isnan(self.lower_bound_hz) | ~np.isnan(self.upper_bound_hz)

    @property
    def is_empty(self) -> bool:
        """True when no row is piecewise and no row has a bound."""
        return not bool(np.any(self.piecewise_rows) or np.any(self.bounded_rows))

    def reference_segment_indices(self, ref_freq: np.ndarray) -> np.ndarray:
        """Return each piecewise row's index at ``ref_freq``; NaN elsewhere.

        The segment holding the reference; on a break, the segment above it.
        """
        ref = np.asarray(ref_freq, dtype=np.float64)
        below = np.sum(self.break_frequencies <= ref[:, None], axis=1)
        width = self.segment_indices.shape[1]
        if width == 0:
            return np.full(ref.shape, np.nan)
        picked = np.take_along_axis(
            self.segment_indices, np.minimum(below, width - 1)[:, None], axis=1
        )[:, 0]
        return np.where(self.piecewise_rows, picked, np.nan)

    def masked(self, mask: np.ndarray) -> PointPiecewiseSpectrum:
        mask = validate_mask(mask, self.n_sources, label="PointPiecewiseSpectrum mask")
        return PointPiecewiseSpectrum(
            break_frequencies=self.break_frequencies[mask],
            segment_indices=self.segment_indices[mask],
            lower_bound_hz=self.lower_bound_hz[mask],
            upper_bound_hz=self.upper_bound_hz[mask],
        )

    __hash__ = None  # type: ignore[assignment]

    def _compare(
        self, other: PointPiecewiseSpectrum, *, close: bool, rtol: float, atol: float
    ) -> bool:
        return all(
            _padded_float_equal(
                getattr(self, name),
                getattr(other, name),
                close=close,
                rtol=rtol,
                atol=atol,
            )
            for name in (
                "break_frequencies",
                "segment_indices",
                "lower_bound_hz",
                "upper_bound_hz",
            )
        )

    @override
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PointPiecewiseSpectrum):
            return NotImplemented
        return self._compare(other, close=False, rtol=0.0, atol=0.0)


# =============================================================================
# Independent polarization table
# =============================================================================


@dataclass(frozen=True, eq=False, config=FROZEN_NDARRAY_CONFIG)
class PointPolarizationTable:
    r"""Opt-in Q, U, V spectra that do not follow Stokes I.

    Row ``s`` is a table of ``M_s >= 2`` rows (frequency, Q, U, V) with
    strictly increasing frequencies in Hz and Stokes values in Jy; between
    rows each Stokes value is interpolated linearly in frequency,
    ``X = (1 - t) X_k + t X_{k+1}`` with ``t = (nu - nu_k) / (nu_{k+1} - nu_k)``.
    A frequency outside the row's table raises.

    ``faraday_rotation`` declares, per row with a table, whether its Q and U
    are ``"intrinsic"`` (not Faraday-rotated: the source's rotation measure
    turns them by ``RM * lambda^2``, the full Burn 1966 rotation from
    ``lambda = 0``) or ``"rotated"`` (already as observed: no rotation is
    applied, whatever rotation measure the source carries). There is no
    default. Rows without a table carry ``""`` and all-``NaN`` values.

    Storage: ``frequencies``, ``stokes_q``, ``stokes_u``, ``stokes_v`` are
    ``(N, M)``, each row its values first and ``NaN`` padding to the end.
    Frequencies are float64; the Stokes tables use a floating dtype.
    """

    frequencies: np.ndarray  # (N, M) Hz, NaN-padded
    stokes_q: np.ndarray  # (N, M) Jy
    stokes_u: np.ndarray  # (N, M) Jy
    stokes_v: np.ndarray  # (N, M) Jy
    faraday_rotation: np.ndarray  # (N,) str: "intrinsic" | "rotated" | ""

    @field_validator("frequencies", mode="before")
    @classmethod
    def _as_frequency_table(cls, value: object) -> np.ndarray:
        return _pad_rows(value, label="PointPolarizationTable.frequencies")

    @field_validator("stokes_q", "stokes_u", "stokes_v", mode="before")
    @classmethod
    def _as_stokes_table(cls, value: object) -> np.ndarray:
        if not isinstance(value, np.ndarray):
            return _pad_rows(value, label="PointPolarizationTable Stokes table")
        array = cast("np.ndarray", value)
        if array.ndim == 2:
            return array
        raise ValueError("PointPolarizationTable Stokes tables must be 2-D.")

    @field_validator("faraday_rotation", mode="before")
    @classmethod
    def _as_declarations(cls, value: object) -> np.ndarray:
        return np.asarray(value, dtype=str)

    @model_validator(mode="after")
    def _validate(self) -> PointPolarizationTable:
        freqs = self.frequencies
        if freqs.ndim != 2:
            raise ValueError("PointPolarizationTable.frequencies must be 2-D.")
        n = freqs.shape[0]
        for name in ("stokes_q", "stokes_u", "stokes_v"):
            arr = getattr(self, name)
            require_floating_array(arr, label=f"PointPolarizationTable.{name}")
            if arr.shape != freqs.shape:
                raise ValueError(
                    f"PointPolarizationTable.{name} shape {arr.shape} does not "
                    f"match frequencies {freqs.shape}."
                )
        if self.faraday_rotation.shape != (n,):
            raise ValueError(
                "PointPolarizationTable.faraday_rotation has shape "
                f"{self.faraday_rotation.shape}, expected ({n},)."
            )
        counts = _finite_prefix_counts(
            freqs, label="PointPolarizationTable.frequencies"
        )
        for name in ("stokes_q", "stokes_u", "stokes_v"):
            other = _finite_prefix_counts(
                np.asarray(getattr(self, name), dtype=np.float64),
                label=f"PointPolarizationTable.{name}",
            )
            if not np.array_equal(other, counts):
                raise ValueError(
                    f"PointPolarizationTable.{name} must have a value at every "
                    "table frequency and NaN padding exactly where frequencies do."
                )
        if np.any(counts == 1):
            raise ValueError(
                "PointPolarizationTable: a row with a table needs at least two "
                "frequencies to interpolate between."
            )
        filled = np.where(np.isnan(freqs), np.inf, freqs)
        if np.any(filled <= 0):
            raise ValueError("PointPolarizationTable.frequencies must be positive.")
        if freqs.shape[1] > 1:
            finite_pairs = np.isfinite(filled[:, 1:])
            with np.errstate(invalid="ignore"):
                steps = np.diff(filled, axis=1)
            if np.any(finite_pairs & ~(steps > 0)):
                raise ValueError(
                    "PointPolarizationTable.frequencies must be strictly "
                    "increasing in every row."
                )
        has_table = counts > 0
        declared = np.isin(self.faraday_rotation, FARADAY_DECLARATIONS)
        if np.any(has_table & ~declared):
            row = int(np.flatnonzero(has_table & ~declared)[0])
            raise ValueError(
                f"PointPolarizationTable: row {row} has a table but its "
                "faraday_rotation is "
                f"{str(self.faraday_rotation[row])!r}; declare whether its Q and U "
                f"are {FARADAY_INTRINSIC!r} (the rotation measure is applied) or "
                f"{FARADAY_ROTATED!r} (already as observed). There is no default."
            )
        if np.any(~has_table & (self.faraday_rotation != "")):
            raise ValueError(
                "PointPolarizationTable: a row without a table must carry an "
                "empty faraday_rotation declaration."
            )
        for arr in (
            freqs,
            self.stokes_q,
            self.stokes_u,
            self.stokes_v,
            self.faraday_rotation,
        ):
            _ = _freeze(arr)
        return self

    @classmethod
    def from_rows(
        cls,
        frequencies: object,
        stokes_q: object,
        stokes_u: object,
        stokes_v: object,
        faraday_rotation: object,
    ) -> PointPolarizationTable:
        """Build the block from per-source rows of unequal length.

        An empty row means "no table" and takes ``""`` as its declaration.
        """
        return cls(
            frequencies=_pad_rows(frequencies, label="frequencies"),
            stokes_q=_pad_rows(stokes_q, label="stokes_q"),
            stokes_u=_pad_rows(stokes_u, label="stokes_u"),
            stokes_v=_pad_rows(stokes_v, label="stokes_v"),
            faraday_rotation=np.asarray(faraday_rotation, dtype=str),
        )

    @property
    def n_sources(self) -> int:
        return int(self.frequencies.shape[0])

    @property
    def table_rows(self) -> np.ndarray:
        """Rows that carry a table, shape ``(N,)`` bool."""
        return np.any(np.isfinite(self.frequencies), axis=1)

    @property
    def rotated_rows(self) -> np.ndarray:
        """Rows whose table is declared already Faraday-rotated."""
        return self.faraday_rotation == FARADAY_ROTATED

    @property
    def is_empty(self) -> bool:
        return not bool(np.any(self.table_rows))

    def masked(self, mask: np.ndarray) -> PointPolarizationTable:
        mask = validate_mask(mask, self.n_sources, label="PointPolarizationTable mask")
        return PointPolarizationTable(
            frequencies=self.frequencies[mask],
            stokes_q=self.stokes_q[mask],
            stokes_u=self.stokes_u[mask],
            stokes_v=self.stokes_v[mask],
            faraday_rotation=self.faraday_rotation[mask],
        )

    def with_stokes_dtype(self, dtype: np.dtype) -> PointPolarizationTable:
        """Return the block with its Stokes tables cast to ``dtype``."""
        return PointPolarizationTable(
            frequencies=self.frequencies,
            stokes_q=np.asarray(self.stokes_q, dtype=dtype),
            stokes_u=np.asarray(self.stokes_u, dtype=dtype),
            stokes_v=np.asarray(self.stokes_v, dtype=dtype),
            faraday_rotation=self.faraday_rotation,
        )

    __hash__ = None  # type: ignore[assignment]

    def _compare(
        self, other: PointPolarizationTable, *, close: bool, rtol: float, atol: float
    ) -> bool:
        if not np.array_equal(self.faraday_rotation, other.faraday_rotation):
            return False
        return all(
            _padded_float_equal(
                np.asarray(getattr(self, name), dtype=np.float64),
                np.asarray(getattr(other, name), dtype=np.float64),
                close=close,
                rtol=rtol,
                atol=atol,
            )
            and getattr(self, name).dtype == getattr(other, name).dtype
            for name in ("frequencies", "stokes_q", "stokes_u", "stokes_v")
        )

    @override
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PointPolarizationTable):
            return NotImplemented
        return self._compare(other, close=False, rtol=0.0, atol=0.0)


# =============================================================================
# Per-source extension sub-dataclasses
# =============================================================================


@dataclass(frozen=True, eq=False, config=FROZEN_NDARRAY_CONFIG)
class PointMorphology:
    """Gaussian morphology per source (all three axes are mandatory).

    ``major_arcsec``, ``minor_arcsec`` are FWHMs along the major and
    minor axes; ``pa_deg`` is the position angle of the major axis east
    of north in degrees. The all-or-nothing rule (a source either has
    Gaussian morphology fully specified or is treated as a delta function)
    is enforced here so callers cannot construct a half-specified state.
    """

    major_arcsec: np.ndarray  # shape (N,), FWHM in arcsec
    minor_arcsec: np.ndarray  # shape (N,), FWHM in arcsec
    pa_deg: np.ndarray  # shape (N,), position angle in degrees

    @model_validator(mode="after")
    def _validate_lengths(self) -> PointMorphology:
        for name, arr in (
            ("major_arcsec", self.major_arcsec),
            ("minor_arcsec", self.minor_arcsec),
            ("pa_deg", self.pa_deg),
        ):
            require_floating_array(arr, label=f"PointMorphology.{name}")
        n = len(self.major_arcsec)
        for name, arr in (
            ("minor_arcsec", self.minor_arcsec),
            ("pa_deg", self.pa_deg),
        ):
            if len(arr) != n:
                raise ValueError(
                    f"PointMorphology: {name} has length {len(arr)}, "
                    f"expected {n} (must match major_arcsec)."
                )
        for arr in (self.major_arcsec, self.minor_arcsec, self.pa_deg):
            _ = _freeze(arr)
        return self

    @property
    def n_sources(self) -> int:
        return int(len(self.major_arcsec))

    def masked(self, mask: np.ndarray) -> PointMorphology:
        mask = validate_mask(mask, self.n_sources, label="PointMorphology mask")
        return PointMorphology(
            major_arcsec=self.major_arcsec[mask],
            minor_arcsec=self.minor_arcsec[mask],
            pa_deg=self.pa_deg[mask],
        )

    __hash__ = None  # type: ignore[assignment]

    def _compare(
        self, other: PointMorphology, *, close: bool, rtol: float, atol: float
    ) -> bool:
        for name in ("major_arcsec", "minor_arcsec", "pa_deg"):
            if not arrays_equal(
                getattr(self, name),
                getattr(other, name),
                close=close,
                rtol=rtol,
                atol=atol,
            ):
                return False
        return True

    @override
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PointMorphology):
            return NotImplemented
        return self._compare(other, close=False, rtol=0.0, atol=0.0)


@dataclass(frozen=True, eq=False, config=FROZEN_NDARRAY_CONFIG)
class PointPolarization:
    """Polarisation extras per source.

    Currently only ``rotation_measure`` lives here. The block exists so
    future polarisation-specific fields (RM uncertainties, depolarisation
    parameters) can be added without disturbing the rest of
    :class:`PointSourceData`.
    """

    rotation_measure: np.ndarray  # shape (N,), rad/m^2, always float64

    @model_validator(mode="after")
    def _freeze_arrays(self) -> PointPolarization:
        rotation_measure = as_float64_column(
            self.rotation_measure, label="PointPolarization.rotation_measure"
        )
        object.__setattr__(self, "rotation_measure", _freeze(rotation_measure))
        return self

    @property
    def n_sources(self) -> int:
        return int(len(self.rotation_measure))

    def masked(self, mask: np.ndarray) -> PointPolarization:
        mask = validate_mask(mask, self.n_sources, label="PointPolarization mask")
        return PointPolarization(rotation_measure=self.rotation_measure[mask])

    __hash__ = None  # type: ignore[assignment]

    def _compare(
        self, other: PointPolarization, *, close: bool, rtol: float, atol: float
    ) -> bool:
        return arrays_equal(
            self.rotation_measure,
            other.rotation_measure,
            close=close,
            rtol=rtol,
            atol=atol,
        )

    @override
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PointPolarization):
            return NotImplemented
        return self._compare(other, close=False, rtol=0.0, atol=0.0)


@dataclass(frozen=True, eq=False, config=FROZEN_NDARRAY_CONFIG)
class PointMetadata:
    """Free-form per-source metadata: source_name, source_id, extra_columns.

    Each field is independently optional (no all-or-nothing rule); if
    nothing is set, callers should pass ``metadata=None`` rather than an
    empty PointMetadata.
    """

    source_name: np.ndarray | None = None
    source_id: np.ndarray | None = None
    extra_columns: dict[str, np.ndarray] = field(default_factory=dict)

    @field_validator("source_name", "source_id", mode="before")
    @classmethod
    def _normalize_metadata_array(cls, value: object) -> np.ndarray | None:
        if value is None:
            return None
        return np.asarray(value)

    @field_validator("extra_columns", mode="before")
    @classmethod
    def _normalize_extra_columns(cls, value: object) -> dict[str, np.ndarray]:
        if value is None:
            return {}
        if not isinstance(value, dict):
            raise TypeError(
                "PointMetadata.extra_columns must be a dict, got "
                f"{type(value).__name__}."
            )
        normalized: dict[str, np.ndarray] = {}
        for name, arr in cast("dict[str, object]", value).items():
            arr_np = np.asarray(arr)
            if arr_np.ndim != 1:
                raise ValueError(
                    f"PointMetadata: extra column {name!r} must be 1-D, "
                    f"got shape {arr_np.shape}."
                )
            normalized[name] = arr_np
        return normalized

    @model_validator(mode="after")
    def _validate_lengths(self) -> PointMetadata:
        """Every populated field must have the same per-source length."""
        observed_lengths: dict[str, int] = {}
        if self.source_name is not None:
            observed_lengths["source_name"] = len(self.source_name)
        if self.source_id is not None:
            observed_lengths["source_id"] = len(self.source_id)
        for name, arr in self.extra_columns.items():
            observed_lengths[f"extra_columns[{name!r}]"] = len(arr)
        if not observed_lengths:
            return self
        unique_lengths = set(observed_lengths.values())
        if len(unique_lengths) > 1:
            details = ", ".join(
                f"{name}={length}" for name, length in sorted(observed_lengths.items())
            )
            raise ValueError(
                "PointMetadata: populated fields disagree on per-source length: "
                f"{details}."
            )
        for arr in (self.source_name, self.source_id):
            _ = _freeze(arr)
        for arr in self.extra_columns.values():
            _ = _freeze(arr)
        return self

    def n_sources(self) -> int | None:
        """Return the per-source length implied by populated fields, or None.

        Returns ``None`` when nothing is populated — used by
        :class:`PointSourceData` to decide whether to skip the
        length-check.
        """
        for arr in (self.source_name, self.source_id):
            if arr is not None:
                return int(len(arr))
        for arr in self.extra_columns.values():
            return int(len(arr))
        return None

    def masked(self, mask: np.ndarray) -> PointMetadata:
        n = self.n_sources()
        if n is not None:
            mask = validate_mask(mask, n, label="PointMetadata mask")
        return PointMetadata(
            source_name=self.source_name[mask]
            if self.source_name is not None
            else None,
            source_id=self.source_id[mask] if self.source_id is not None else None,
            extra_columns={name: arr[mask] for name, arr in self.extra_columns.items()},
        )

    @property
    def is_empty(self) -> bool:
        return (
            self.source_name is None
            and self.source_id is None
            and not self.extra_columns
        )

    __hash__ = None  # type: ignore[assignment]

    def _compare(
        self, other: PointMetadata, *, close: bool, rtol: float, atol: float
    ) -> bool:
        for name in ("source_name", "source_id"):
            if not arrays_equal(
                getattr(self, name),
                getattr(other, name),
                close=close,
                rtol=rtol,
                atol=atol,
            ):
                return False
        if self.extra_columns.keys() != other.extra_columns.keys():
            return False
        for name in sorted(self.extra_columns):
            if not arrays_equal(
                self.extra_columns[name],
                other.extra_columns[name],
                close=close,
                rtol=rtol,
                atol=atol,
            ):
                return False
        return True

    @override
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PointMetadata):
            return NotImplemented
        return self._compare(other, close=False, rtol=0.0, atol=0.0)


# =============================================================================
# PointSourceData
# =============================================================================


@dataclass(frozen=True, eq=False, config=_POINT_SOURCE_DATA_CONFIG)
class PointSourceData:
    """Columnar arrays for point-source sky model.

    Core arrays (always populated, possibly zero-length) carry RA/Dec,
    Stokes I/Q/U/V at the reference frequency, the spectral index and
    reference-frequency value. Extension blocks
    (:class:`PointMorphology`, :class:`PointPolarization`,
    :class:`PointMetadata`) are independently optional and grouped so
    each block validates its own shape rules in isolation.

    The constructor is **nested-only**: it accepts the core/spectral arrays
    plus pre-built :class:`PointMorphology` / :class:`PointPolarization` /
    :class:`PointMetadata` / :class:`PointSpectrum` blocks. Flat per-source
    column dicts (e.g. ``major_arcsec=…``, ``rotation_measure=…``,
    ``source_name=…``) are packed into the nested blocks by
    :func:`support.point_builder.point_source_data_from_mapping`, which is the
    single column-oriented construction route used by
    :func:`create_from_arrays` and ``combine/engine.py``.

    Spectral coefficients
    ---------------------
    Row ``i`` of ``spectral_coeffs`` is interpreted by
    ``ordinary_polynomial_mask[i]``. ``False`` (or a ``None`` mask) is the
    log10 polynomial (WSClean/DP3 ``LogarithmicSI=true``)::

        log10 S(nu) = log10 I + sum_k c_k (log10(nu / nu0)) ** (k + 1)

    ``True`` is the ordinary polynomial in Jy (``LogarithmicSI=false``, the
    WSClean component-list default)::

        S(nu) = I + sum_k c_k (nu / nu0 - 1) ** (k + 1)

    An ordinary-polynomial row is evaluated exactly at every frequency, its
    reference flux may be negative or zero (CLEAN components, and the
    polynomial may cross zero), and Q/U/V follow the same fractional shape
    ``S(nu) / I``. ``spectral_index`` on such a row is only the local slope
    ``c_0 / I`` at ``nu0`` (``0`` when ``I == 0``), kept for display; it never
    drives evaluation. Whenever any row is ordinary, ``spectral_coeffs`` is
    required and carries at least two columns, so every consumer that treats a
    single-column payload as a bare power law sees a higher-order spectrum and
    either evaluates the mask or refuses the payload. A row with zero reference
    flux cannot carry Q/U/V (its fractional shape is undefined). An all-false
    mask is normalized to ``None``.

    Reference frequency
    -------------------
    ``ref_freq`` is the frequency (Hz) at which ``flux`` and the Stokes
    columns are defined. It must be positive and finite on every row whose
    spectrum depends on it: a nonzero ``spectral_index``, any nonzero
    ``spectral_coeffs`` term, or a nonzero rotation measure on a row with a
    nonzero Stokes Q or U (at the reference or in the sampled ``spectrum``),
    also when a sampled ``spectrum`` is attached. A rotation measure on a row
    whose Q and U are 0 at every frequency rotates nothing; such a row needs
    no reference frequency and keeps its rotation measure as stored. A row
    with none of these is flat and may carry ``0.0`` for "no reference
    frequency". It is always stored as float64, whatever the flux precision,
    like the rotation measure and the frequency axes.

    Fixed polarization
    ------------------
    By default a row's Q, U and V follow its Stokes I spectrum: they scale by
    ``I(nu) / I(nu0)`` (OSKAR ``define_sky_scale_flux_with_frequency.h``).
    ``fixed_polarization_mask[i]`` set means DP3's reading of a row without a
    rotation measure instead (``base/PointSource.cc`` ``PointSource::stokes``):
    Q, U and V keep their reference values in Jy at every frequency. A row
    with a nonzero rotation measure cannot be fixed. A fixed row may have zero
    reference Stokes I. The mask cannot be combined with a sampled
    ``spectrum``. An all-false mask is normalized to ``None``.
    """

    ra_rad: np.ndarray
    dec_rad: np.ndarray
    flux: np.ndarray
    spectral_index: np.ndarray
    stokes_q: np.ndarray
    stokes_u: np.ndarray
    stokes_v: np.ndarray
    ref_freq: np.ndarray

    spectral_coeffs: np.ndarray | None = None  # shape (N, N_terms) or None
    # Boolean (N,): True where the spectral_coeffs row is an ordinary
    # polynomial (LogarithmicSI=false). None means every row is logarithmic.
    ordinary_polynomial_mask: np.ndarray | None = None
    # Boolean (N,): True where Q, U and V keep their reference values in Jy
    # (DP3, on a row without a rotation measure). None means every row's
    # polarization follows its Stokes I spectrum.
    fixed_polarization_mask: np.ndarray | None = None

    morphology: PointMorphology | None = None
    polarization: PointPolarization | None = None
    metadata: PointMetadata | None = None

    # Optional lossless multi-frequency Stokes-flux table. When populated,
    # consumers read the channel that is the observation frequency (D10 match
    # rule; off-grid raises) rather than spectral-index extrapolation.
    spectrum: PointSpectrum | None = None

    # Optional piecewise power-law Stokes I spectra and validity bounds.
    piecewise: PointPiecewiseSpectrum | None = None
    # Optional independent Q/U/V tables with their Faraday declaration.
    polarization_table: PointPolarizationTable | None = None

    @field_validator("piecewise", mode="after")
    @classmethod
    def _normalize_piecewise(
        cls, value: PointPiecewiseSpectrum | None
    ) -> PointPiecewiseSpectrum | None:
        return None if value is None or value.is_empty else value

    @field_validator("polarization_table", mode="after")
    @classmethod
    def _normalize_polarization_table(
        cls, value: PointPolarizationTable | None
    ) -> PointPolarizationTable | None:
        return None if value is None or value.is_empty else value

    @field_validator("ordinary_polynomial_mask", mode="before")
    @classmethod
    def _normalize_ordinary_polynomial_mask(cls, value: object) -> np.ndarray | None:
        return normalize_ordinary_polynomial_mask(value)

    @field_validator("fixed_polarization_mask", mode="before")
    @classmethod
    def _normalize_fixed_polarization_mask(cls, value: object) -> np.ndarray | None:
        return normalize_fixed_polarization_mask(value)

    @model_validator(mode="after")
    def _validate_lengths(self) -> PointSourceData:
        for name in self._CORE_FIELDS:
            require_floating_array(getattr(self, name), label=f"PointSourceData.{name}")
        require_floating_array(
            self.spectral_coeffs, label="PointSourceData.spectral_coeffs"
        )

        if self.ra_rad.ndim != 1:
            raise ValueError(
                f"PointSourceData: ra_rad must be 1-D, got shape {self.ra_rad.shape}."
            )
        n = len(self.ra_rad)
        for name, arr in (
            ("dec_rad", self.dec_rad),
            ("flux", self.flux),
            ("spectral_index", self.spectral_index),
            ("stokes_q", self.stokes_q),
            ("stokes_u", self.stokes_u),
            ("stokes_v", self.stokes_v),
            ("ref_freq", self.ref_freq),
        ):
            if arr.ndim != 1:
                raise ValueError(
                    f"PointSourceData: {name} must be 1-D, got shape {arr.shape}."
                )
            if len(arr) != n:
                raise ValueError(
                    f"PointSourceData: {name} has length {len(arr)}, "
                    f"expected {n} (must match ra_rad)."
                )

        if self.spectral_coeffs is not None and self.spectral_coeffs.shape[0] != n:
            raise ValueError(
                f"PointSourceData: spectral_coeffs has {self.spectral_coeffs.shape[0]} "
                f"rows, expected {n}."
            )

        if self.morphology is not None and self.morphology.n_sources != n:
            raise ValueError(
                f"PointSourceData: morphology has {self.morphology.n_sources} "
                f"sources, expected {n}."
            )
        if self.polarization is not None and self.polarization.n_sources != n:
            raise ValueError(
                f"PointSourceData: polarization has {self.polarization.n_sources} "
                f"sources, expected {n}."
            )
        if self.metadata is not None:
            meta_n = self.metadata.n_sources()
            if meta_n is not None and meta_n != n:
                raise ValueError(
                    f"PointSourceData: metadata has {meta_n} sources, expected {n}."
                )

        if self.spectrum is not None and self.spectrum.n_sources != n:
            raise ValueError(
                f"PointSourceData: spectrum has {self.spectrum.n_sources} "
                f"sources, expected {n}."
            )

        fixed = self.fixed_polarization_mask
        if fixed is not None:
            if fixed.shape != (n,):
                raise ValueError(
                    "PointSourceData: fixed_polarization_mask has shape "
                    f"{fixed.shape}, expected ({n},)."
                )
            if self.spectrum is not None:
                raise ValueError(
                    "PointSourceData: fixed_polarization_mask cannot be combined "
                    "with a sampled spectrum, which gives Q, U and V at every "
                    "channel itself."
                )
            if self.polarization is not None and np.any(
                fixed & (self.polarization.rotation_measure != 0)
            ):
                raise ValueError(
                    "PointSourceData: a source with a nonzero rotation measure "
                    "cannot have fixed polarization: its Q and U follow Stokes I "
                    "through the polarized fraction."
                )

        mask = self.ordinary_polynomial_mask
        if mask is not None:
            if mask.shape != (n,):
                raise ValueError(
                    "PointSourceData: ordinary_polynomial_mask has shape "
                    f"{mask.shape}, expected ({n},)."
                )
            if self.spectral_coeffs is None or self.spectral_coeffs.shape[1] < 2:
                raise ValueError(
                    "PointSourceData: ordinary-polynomial rows require "
                    "spectral_coeffs with at least two columns (pad with zero "
                    "terms), so no consumer can read them as a bare power law."
                )
            # Fixed polarization does not depend on Stokes I.
            zero_reference = mask & (self.flux == 0)
            if fixed is not None:
                zero_reference = zero_reference & ~fixed
            if np.any(zero_reference) and (
                np.any(self.stokes_q[zero_reference] != 0)
                or np.any(self.stokes_u[zero_reference] != 0)
                or np.any(self.stokes_v[zero_reference] != 0)
            ):
                raise ValueError(
                    "PointSourceData: an ordinary-polynomial source with zero "
                    "reference Stokes I cannot carry Q/U/V: polarization "
                    "follows the fractional shape S(nu)/I, which is undefined "
                    "when I == 0."
                )

        object.__setattr__(
            self,
            "ref_freq",
            as_float64_column(self.ref_freq, label="PointSourceData.ref_freq"),
        )
        self._require_reference_frequencies()
        self._validate_sampled_polarization()
        self._validate_piecewise()
        self._validate_polarization_table()

        for name in (
            *self._CORE_FIELDS,
            "spectral_coeffs",
            "ordinary_polynomial_mask",
            "fixed_polarization_mask",
        ):
            _ = _freeze(getattr(self, name))
        return self

    def _require_reference_frequencies(self) -> None:
        """Refuse a frequency-dependent row without a reference frequency.

        Raises
        ------
        ValueError
            If any row has a nonzero spectral index or spectral coefficient,
            or a nonzero rotation measure together with a nonzero Q or U (at
            the reference or in the sampled ``spectrum``), and a ``ref_freq``
            that is not positive and finite.
        """
        without_reference = ~(np.isfinite(self.ref_freq) & (self.ref_freq > 0))
        if not np.any(without_reference):
            return
        # NaN compares unequal to zero, so a NaN term counts as a spectrum.
        terms: dict[str, np.ndarray] = {
            "spectral_index": self.spectral_index != 0,
        }
        if self.spectral_coeffs is not None:
            terms["spectral_coeffs"] = np.any(self.spectral_coeffs != 0, axis=1)
        if self.polarization is not None:
            # A rotation measure turns linear polarization only; a row whose Q
            # and U are 0 at every frequency has nothing to rotate.
            terms["rotation_measure"] = (
                self.polarization.rotation_measure != 0
            ) & self._linearly_polarized_rows()
        undefined = {
            name: without_reference & nonzero
            for name, nonzero in terms.items()
            if np.any(without_reference & nonzero)
        }
        if not undefined:
            return
        rows = np.flatnonzero(np.any(list(undefined.values()), axis=0))
        shown = ", ".join(str(int(row)) for row in rows[:5])
        raise ValueError(
            f"PointSourceData: {rows.size} of {self.n_sources} source(s) (row "
            f"{shown}{', ...' if rows.size > 5 else ''}) have a nonzero "
            f"{' / '.join(undefined)} and no positive reference frequency. Their "
            "flux is defined at no frequency. Give each such row its own "
            "reference frequency: the ref_freq argument of create_from_arrays, "
            "or the row's reference-frequency field in the file it was read from."
        )

    def _linearly_polarized_rows(self) -> np.ndarray:
        """Rows with a nonzero Q or U at the reference or in the sampled table.

        NaN compares unequal to zero, so a NaN value counts as polarized.
        """
        polarized = (self.stokes_q != 0) | (self.stokes_u != 0)
        spectrum = self.spectrum
        if spectrum is not None and spectrum.stokes_q is not None:
            polarized = polarized | np.any(spectrum.stokes_q != 0, axis=0)
        if spectrum is not None and spectrum.stokes_u is not None:
            polarized = polarized | np.any(spectrum.stokes_u != 0, axis=0)
        return polarized

    def _rows_needing_reference_polarization(self) -> np.ndarray:
        """Rows whose sampled table lacks a Stokes column they have a value for.

        A row needs ``polarization_from_reference`` when the table has no Q/U
        and its reference Q or U is nonzero, or no V and its reference V is
        nonzero. NaN compares unequal to zero, so it counts as a value.
        """
        spectrum = self.spectrum
        needs = np.zeros(self.n_sources, dtype=bool)
        if spectrum is None:
            return needs
        if spectrum.stokes_q is None:
            needs |= (self.stokes_q != 0) | (self.stokes_u != 0)
        if spectrum.stokes_v is None:
            needs |= self.stokes_v != 0
        return needs

    def _reference_channel_indices(self, rows: np.ndarray) -> np.ndarray:
        """Return the table channel matching each selected row's ``ref_freq``.

        Raises
        ------
        ValueError
            If a selected row has no positive reference frequency, no channel
            within the D10 match tolerance of it, a non-positive table Stokes I
            there, or a scalar ``flux`` that disagrees with the table there.
        """
        from ..support.frequencies import CHANNEL_MATCH_TOLERANCE_HZ

        spectrum = self.spectrum
        assert spectrum is not None
        selected = np.flatnonzero(rows)
        ref = self.ref_freq[selected].astype(np.float64)
        bad_ref = ~(np.isfinite(ref) & (ref > 0))
        if np.any(bad_ref):
            row = int(selected[np.flatnonzero(bad_ref)[0]])
            raise ValueError(
                f"PointSourceData: source {row} takes its polarization from the "
                "reference (polarization_from_reference='fractional') but has no "
                "positive reference frequency."
            )
        gaps = np.abs(spectrum.frequencies[None, :] - ref[:, None])
        channel = np.argmin(gaps, axis=1)
        unmatched = gaps[np.arange(selected.size), channel] > CHANNEL_MATCH_TOLERANCE_HZ
        if np.any(unmatched):
            k = int(np.flatnonzero(unmatched)[0])
            raise ValueError(
                f"PointSourceData: source {int(selected[k])} takes its polarization "
                "from the reference (polarization_from_reference='fractional'), "
                f"but no table channel lies within {CHANNEL_MATCH_TOLERANCE_HZ:g} Hz "
                f"of its reference frequency {float(ref[k])!r} Hz, so its reference "
                "Stokes I is not in the table."
            )
        table_i = spectrum.flux[channel, selected]
        if np.any(~(table_i > 0)):
            k = int(np.flatnonzero(~(table_i > 0))[0])
            raise ValueError(
                f"PointSourceData: source {int(selected[k])} takes its polarization "
                "from the reference, but its table Stokes I at the reference "
                f"channel is {float(table_i[k])!r} Jy; the polarized fraction is "
                "defined only for a positive Stokes I."
            )
        scalar = self.flux[selected]
        eps = float(np.finfo(np.result_type(scalar.dtype, table_i.dtype)).eps)
        disagree = np.abs(scalar - table_i) > 4.0 * eps * np.abs(table_i)
        if np.any(disagree):
            k = int(np.flatnonzero(disagree)[0])
            raise ValueError(
                f"PointSourceData: source {int(selected[k])} takes its polarization "
                f"from the reference, but its scalar flux {float(scalar[k])!r} Jy "
                f"disagrees with the table value {float(table_i[k])!r} Jy at the "
                "reference channel, so the reference polarized fraction is "
                "ambiguous."
            )
        return channel

    def _validate_sampled_polarization(self) -> None:
        """Apply the sampled-table polarization rules (owner decision D24)."""
        spectrum = self.spectrum
        if spectrum is None:
            return
        rotation = (
            self.polarization.rotation_measure
            if self.polarization is not None
            else None
        )
        if spectrum.stokes_q is not None and rotation is not None:
            # A row whose table Q and U are 0 at every channel has nothing to
            # rotate and keeps its rotation measure as stored.
            carried = np.any(spectrum.stokes_q != 0, axis=0) | np.any(
                spectrum.stokes_u != 0, axis=0
            )
            rotating = (rotation != 0) & carried
            if np.any(rotating):
                raise ValueError(
                    f"PointSourceData: {int(np.sum(rotating))} source(s) carry a "
                    "rotation measure and a sampled spectrum whose table already "
                    "carries Q and U. Table values are as observed, so a rotation "
                    "measure would rotate them twice. Remove the rotation measure, "
                    "or build the table with "
                    "PointSpectrum.from_polarization_fractions."
                )
        needs = self._rows_needing_reference_polarization()
        statement = spectrum.polarization_from_reference
        if statement is None:
            if np.any(needs):
                rows = np.flatnonzero(needs)
                shown = ", ".join(str(int(row)) for row in rows[:5])
                raise ValueError(
                    f"PointSourceData: {rows.size} source(s) (row {shown}"
                    f"{', ...' if rows.size > 5 else ''}) have a nonzero reference "
                    "Stokes Q/U or V that their sampled spectrum does not carry, so "
                    "it is defined at no other frequency. State how it follows the "
                    "table with PointSpectrum.polarization_from_reference="
                    f"{POLARIZATION_FROM_REFERENCE_FRACTIONAL!r} (constant "
                    "polarized fraction, rotation measure applied), or give "
                    "explicit tables with PointSpectrum.from_polarization_fractions."
                )
            return
        if not np.any(needs):
            raise ValueError(
                "PointSpectrum.polarization_from_reference is set, but no source "
                "takes anything from it: every reference Stokes value the table "
                "lacks is zero. Remove the statement."
            )
        _ = self._reference_channel_indices(needs)

    def _validate_piecewise(self) -> None:
        """Apply the piecewise power-law rules (owner decision D29 addenda 3-5)."""
        block = self.piecewise
        if block is None:
            return
        n = self.n_sources
        if block.n_sources != n:
            raise ValueError(
                f"PointSourceData: piecewise has {block.n_sources} sources, "
                f"expected {n}."
            )
        if self.spectrum is not None:
            raise ValueError(
                "PointSourceData: a piecewise spectrum or validity bounds cannot be "
                "combined with a sampled spectrum, which gives Stokes I at every "
                "channel itself."
            )
        rows = block.piecewise_rows
        ref = self.ref_freq.astype(np.float64)
        no_reference = rows & ~(np.isfinite(ref) & (ref > 0))
        if np.any(no_reference):
            raise ValueError(
                f"PointSourceData: {int(np.sum(no_reference))} piecewise source(s) "
                "have no positive reference frequency; the reference flux is "
                "given at that frequency."
            )
        conflicts: list[str] = []
        if self.spectral_coeffs is not None and self.spectral_coeffs.shape[1] > 1:
            if np.any(rows & np.any(self.spectral_coeffs[:, 1:] != 0, axis=1)):
                conflicts.append("higher-order spectral_coeffs")
        if self.ordinary_polynomial_mask is not None and np.any(
            rows & self.ordinary_polynomial_mask
        ):
            conflicts.append("an ordinary polynomial")
        if self.fixed_polarization_mask is not None and np.any(
            rows & self.fixed_polarization_mask
        ):
            conflicts.append("fixed polarization")
        if conflicts:
            raise ValueError(
                "PointSourceData: a piecewise source cannot also carry "
                f"{' or '.join(conflicts)}; its Stokes I is the piecewise power law."
            )
        expected = block.reference_segment_indices(ref)
        # Compared in the stored dtype: a float32 index of -0.8 is the float32
        # nearest -0.8, not the float64 one.
        with np.errstate(invalid="ignore"):
            expected_stored = expected.astype(self.spectral_index.dtype)
        wrong = rows & (self.spectral_index != expected_stored)
        if np.any(wrong):
            row = int(np.flatnonzero(wrong)[0])
            raise ValueError(
                f"PointSourceData: piecewise source {row} has spectral_index "
                f"{float(self.spectral_index[row])!r}, but the index of the "
                "segment holding its reference frequency is "
                f"{float(expected[row])!r} (on a break, the segment above). "
                "spectral_index must equal it."
            )
        lower = block.lower_bound_hz
        upper = block.upper_bound_hz
        with_reference = np.isfinite(ref) & (ref > 0)
        outside = with_reference & (
            (~np.isnan(lower) & (ref < lower)) | (~np.isnan(upper) & (ref > upper))
        )
        if np.any(outside):
            row = int(np.flatnonzero(outside)[0])
            raise ValueError(
                f"PointSourceData: source {row} has its reference frequency "
                f"{float(ref[row])!r} Hz outside its validity bounds."
            )

    def _validate_polarization_table(self) -> None:
        """Apply the independent polarization-table rules (D29 addendum 5)."""
        table = self.polarization_table
        if table is None:
            return
        if table.n_sources != self.n_sources:
            raise ValueError(
                f"PointSourceData: polarization_table has {table.n_sources} "
                f"sources, expected {self.n_sources}."
            )
        if self.spectrum is not None:
            raise ValueError(
                "PointSourceData: a polarization table cannot be combined with a "
                "sampled spectrum, which gives Q, U and V at every channel itself."
            )
        rows = table.table_rows
        if self.fixed_polarization_mask is not None and np.any(
            rows & self.fixed_polarization_mask
        ):
            raise ValueError(
                "PointSourceData: a source with a polarization table cannot also "
                "have fixed polarization."
            )
        scalar = (self.stokes_q != 0) | (self.stokes_u != 0) | (self.stokes_v != 0)
        if np.any(rows & scalar):
            row = int(np.flatnonzero(rows & scalar)[0])
            raise ValueError(
                f"PointSourceData: source {row} has a polarization table and a "
                "nonzero reference Stokes Q, U or V. Its polarization comes from "
                "the table alone; set its reference Q, U and V to zero."
            )

    def with_explicit_polarization(self) -> PointSourceData:
        """Return the payload with a ``fractional`` table made explicit.

        A sampled spectrum stated ``polarization_from_reference='fractional'``
        is replaced by one that carries Q, U (rotated by the rotation measure)
        and V at every channel, and the rotation measure, now inside the
        table, is removed. Any other payload is returned unchanged.
        """
        spectrum = self.spectrum
        if spectrum is None or spectrum.polarization_from_reference is None:
            return self
        from .spectral import apply_faraday_rotation

        needs = self._rows_needing_reference_polarization()
        channel = self._reference_channel_indices(needs)
        selected = np.flatnonzero(needs)
        dtype = spectrum.flux.dtype
        # float64, or wider when a column is (a float128 sky precision).
        work = np.result_type(
            np.float64,
            spectrum.flux.dtype,
            self.stokes_q.dtype,
            self.stokes_u.dtype,
            self.stokes_v.dtype,
            self.ref_freq.dtype,
            *(
                [self.polarization.rotation_measure.dtype]
                if self.polarization is not None
                else []
            ),
        )
        shape = np.zeros(spectrum.flux.shape, dtype=work)
        reference_i = spectrum.flux[channel, selected].astype(work)
        shape[:, selected] = spectrum.flux[:, selected].astype(work) / reference_i
        rotation = (
            self.polarization.rotation_measure.astype(work)
            if self.polarization is not None
            else None
        )
        stokes_q = spectrum.stokes_q
        stokes_u = spectrum.stokes_u
        if stokes_q is None:
            q_rows: list[np.ndarray] = []
            u_rows: list[np.ndarray] = []
            for c, frequency in enumerate(spectrum.frequencies):
                q_c, u_c = apply_faraday_rotation(
                    self.stokes_q.astype(work),
                    self.stokes_u.astype(work),
                    rotation,
                    float(frequency),
                    self.ref_freq.astype(work),
                    shape[c],
                )
                q_rows.append(q_c)
                u_rows.append(u_c)
            stokes_q = np.asarray(q_rows, dtype=work).astype(dtype)
            stokes_u = np.asarray(u_rows, dtype=work).astype(dtype)
            rotation = None
        stokes_v = spectrum.stokes_v
        if stokes_v is None:
            stokes_v = (self.stokes_v.astype(work)[None, :] * shape).astype(dtype)
        explicit = PointSpectrum(
            flux=spectrum.flux,
            frequencies=spectrum.frequencies,
            stokes_q=stokes_q,
            stokes_u=stokes_u,
            stokes_v=stokes_v,
        )
        return self._rebuilt(
            spectrum=explicit,
            polarization=(None if rotation is None else self.polarization),
        )

    def requires_frequency_evaluation(self) -> bool:
        """True when a piecewise spectrum, bounds or a polarization table is set.

        Such a payload has no single-reference closed form that the per-row
        power-law consumers know; they evaluate it at their frequencies with
        :meth:`sampled_at`.
        """
        return self.piecewise is not None or self.polarization_table is not None

    def sampled_at(self, frequencies: np.ndarray) -> PointSourceData:
        """Return the payload as explicit Stokes tables at ``frequencies``.

        For a payload with a piecewise spectrum, validity bounds or a
        polarization table, every source is evaluated at each frequency by
        :func:`.spectral.evaluate_point_flux_at_freq` (the one evaluator both
        solver paths use), and the values are stored as a sampled spectrum
        on those frequencies, sorted ascending. The rotation measure and the
        two blocks are then inside the table and are removed. A frequency
        outside a bound or a polarization table's range raises. Any other
        payload is returned with :meth:`with_explicit_polarization`.
        """
        if not self.requires_frequency_evaluation():
            return self.with_explicit_polarization()
        return self.tabulated_at(frequencies)

    def tabulated_at(self, frequencies: np.ndarray) -> PointSourceData:
        """Return the payload as Stokes tables at ``frequencies``, any spectrum.

        :meth:`sampled_at` without its shortcut for payloads that need no
        table: a power law or polynomial is tabulated too. A payload that
        already carries a ``spectrum`` is refused, since its values exist only
        at its own channels.
        """
        if self.spectrum is not None:
            raise ValueError(
                "PointSourceData.tabulated_at: the payload already carries a "
                "per-channel spectrum, which has values only at its own channels."
            )
        from .spectral import evaluate_point_flux_at_freq

        grid = np.unique(np.asarray(frequencies, dtype=np.float64))
        rotation = (
            self.polarization.rotation_measure
            if self.polarization is not None
            else None
        )
        planes: list[tuple[np.ndarray, ...]] = []
        for frequency in grid:
            planes.append(
                tuple(
                    # float64, or the evaluator's own dtype when it is wider.
                    np.asarray(values, dtype=np.result_type(np.float64, values))
                    for values in evaluate_point_flux_at_freq(
                        self.flux,
                        self.stokes_q,
                        self.stokes_u,
                        self.stokes_v,
                        self.spectral_index,
                        self.spectral_coeffs,
                        self.ref_freq,
                        rotation,
                        None,
                        None,
                        None,
                        None,
                        None,
                        float(frequency),
                        ordinary_polynomial_mask=self.ordinary_polynomial_mask,
                        fixed_polarization_mask=self.fixed_polarization_mask,
                        piecewise=self.piecewise,
                        polarization_table=self.polarization_table,
                    )
                )
            )
        dtype = self.flux.dtype
        stacked = [
            np.stack([plane[k] for plane in planes]).astype(dtype) for k in range(4)
        ]
        return self._rebuilt(
            spectrum=PointSpectrum(
                flux=stacked[0],
                frequencies=grid,
                stokes_q=stacked[1],
                stokes_u=stacked[2],
                stokes_v=stacked[3],
            ),
            spectral_coeffs=None,
            ordinary_polynomial_mask=None,
            fixed_polarization_mask=None,
            polarization=None,
            piecewise=None,
            polarization_table=None,
        )

    def with_stokes_tables(self, names: Sequence[str]) -> PointSourceData:
        """Return the payload with every named Stokes table present.

        A sampled spectrum without a table for a Stokes parameter, and without
        a statement that it follows Stokes I, has none of it at any channel;
        each such table in ``names`` (``"stokes_q"``, ``"stokes_u"``,
        ``"stokes_v"``) is written out as zeros. A ``fractional`` statement is
        made explicit first. A payload without a spectrum is refused.
        """
        explicit = self.with_explicit_polarization()
        spectrum = explicit.spectrum
        if spectrum is None:
            raise ValueError(
                "PointSourceData.with_stokes_tables: the payload carries no "
                "per-channel spectrum."
            )
        tables = {
            name: getattr(spectrum, name)
            for name in ("stokes_q", "stokes_u", "stokes_v")
        }
        missing = [name for name in names if tables[name] is None]
        if not missing:
            return explicit
        for name in missing:
            tables[name] = np.zeros_like(spectrum.flux)
        return explicit._rebuilt(
            spectrum=PointSpectrum(
                flux=spectrum.flux, frequencies=spectrum.frequencies, **tables
            )
        )

    def _rebuilt(self, **changes: object) -> PointSourceData:
        """Return a copy with the named fields replaced."""
        fields: dict[str, object] = {
            name: getattr(self, name)
            for name in (
                *self._CORE_FIELDS,
                "spectral_coeffs",
                "ordinary_polynomial_mask",
                "fixed_polarization_mask",
                "morphology",
                "polarization",
                "metadata",
                "spectrum",
                "piecewise",
                "polarization_table",
            )
        }
        fields.update(changes)
        return PointSourceData(**fields)  # type: ignore[arg-type]

    def reject_piecewise_spectrum(self, operation: str) -> None:
        """Refuse an operation that cannot keep a piecewise spectrum or bounds."""
        if self.piecewise is None:
            return
        raise ValueError(
            f"{operation} cannot preserve a piecewise power-law spectrum or "
            f"validity bounds; {int(np.sum(self.piecewise.piecewise_rows))} "
            "source(s) are piecewise and "
            f"{int(np.sum(self.piecewise.bounded_rows))} bounded. It is refused "
            "rather than approximated. Save with save_skyh5, which keeps the full "
            "spectrum, or sample it explicitly with PointSourceData.sampled_at."
        )

    def reject_polarization_table(self, operation: str) -> None:
        """Refuse an operation that cannot keep an independent polarization table."""
        if self.polarization_table is None:
            return
        raise ValueError(
            f"{operation} cannot preserve an independent polarization table; "
            f"{int(np.sum(self.polarization_table.table_rows))} source(s) carry "
            "one. It is refused rather than approximated. Save with save_skyh5, "
            "which keeps the full spectrum, or sample it explicitly with "
            "PointSourceData.sampled_at."
        )

    @property
    def n_sources(self) -> int:
        """Number of point sources."""
        return len(self.ra_rad)

    @property
    def spectral_type(self) -> SpectralType:
        """Which spectral model drives flux evaluation (see :class:`SpectralType`).

        Precedence: per-channel ``spectrum`` > ordinary polynomial (any row
        selected by ``ordinary_polynomial_mask``) > log-polynomial
        ``spectral_coeffs`` (>1 term) > power-law ``spectral_index``.
        """
        if self.spectrum is not None:
            return SpectralType.PER_CHANNEL
        if self.piecewise is not None and bool(np.any(self.piecewise.piecewise_rows)):
            return SpectralType.PIECEWISE_POWER_LAW
        if self.ordinary_polynomial_mask is not None:
            return SpectralType.ORDINARY_POLYNOMIAL
        if self.spectral_coeffs is not None and self.spectral_coeffs.shape[1] > 1:
            return SpectralType.LOG_POLYNOMIAL
        return SpectralType.POWER_LAW

    @property
    def populated_spectral_fields(self) -> frozenset[SpectralType]:
        """Every spectral representation actually carried by this payload.

        Unlike :attr:`spectral_type` (which names only the *driving*
        representation by precedence), this lists *all* populated ones. The
        power law (``spectral_index``) is always term 0 of any spectral model,
        so :attr:`SpectralType.POWER_LAW` is always present.
        :attr:`SpectralType.LOG_POLYNOMIAL` is added when ``spectral_coeffs``
        carries more than one term on at least one logarithmic row,
        :attr:`SpectralType.ORDINARY_POLYNOMIAL` when any row is an ordinary
        polynomial, and :attr:`SpectralType.PER_CHANNEL` when a
        :class:`PointSpectrum` is attached.

        This is the introspection surface for the opt-in exclusivity gate
        :meth:`assert_single_spectral_representation`.
        """
        present = {SpectralType.POWER_LAW}
        mask = self.ordinary_polynomial_mask
        if (
            self.spectral_coeffs is not None
            and self.spectral_coeffs.shape[1] > 1
            and (mask is None or not bool(np.all(mask)))
        ):
            present.add(SpectralType.LOG_POLYNOMIAL)
        if mask is not None:
            present.add(SpectralType.ORDINARY_POLYNOMIAL)
        if self.spectrum is not None:
            present.add(SpectralType.PER_CHANNEL)
        if self.piecewise is not None and bool(np.any(self.piecewise.piecewise_rows)):
            present.add(SpectralType.PIECEWISE_POWER_LAW)
        return frozenset(present)

    def assert_single_spectral_representation(self) -> None:
        """Assert at most one higher-order spectral representation is populated.

        Opt-in exclusivity gate for callers that require single-representation
        mode. The bare power law (``spectral_index``) is always allowed; this
        only forbids co-populating more than one of the *higher-order*
        representations (log-polynomial ``spectral_coeffs``, ordinary-polynomial
        rows, and per-channel ``spectrum``). Construction itself never enforces
        this — the layered design permits co-population — so call this
        explicitly where a single representation is contractually required.

        Raises
        ------
        ValueError
            If more than one higher-order representation is populated, naming
            the co-populated representations.
        """
        extra = self.populated_spectral_fields - {SpectralType.POWER_LAW}
        if len(extra) > 1:
            names = ", ".join(sorted(member.value for member in extra))
            raise ValueError(
                "PointSourceData carries multiple higher-order spectral "
                f"representations ({names}); only one higher-order "
                "representation may be populated in single-representation mode. "
                "Use populated_spectral_fields to inspect which are present."
            )

    def reject_gaussian_rasterization(self, operation: str) -> None:
        """Refuse point-pixel binning that would discard Gaussian morphology.

        Parameters
        ----------
        operation : str
            Operation name used in the failure message.

        Raises
        ------
        ValueError
            If morphology is present and either width is not exactly zero.
            Only zero-width components can be treated as delta sources.
        """
        morphology = self.morphology
        if morphology is None:
            return
        if np.all(morphology.major_arcsec == 0) and np.all(
            morphology.minor_arcsec == 0
        ):
            return
        raise ValueError(
            f"{operation} cannot rasterize extended Gaussian sources into "
            "HEALPix pixels: Gaussian widths and position angles would be "
            "discarded. Keep these components in the point-source payload; "
            "use hybrid mode (visibility.sky_representation: hybrid) to "
            "combine them with HEALPix maps."
        )

    def reject_fixed_polarization(self, operation: str) -> None:
        """Refuse an operation that cannot keep polarization fixed in Jy.

        Raises
        ------
        ValueError
            If any row's polarization is fixed (``fixed_polarization_mask``).
        """
        if self.fixed_polarization_mask is None:
            return
        n_fixed = int(np.sum(self.fixed_polarization_mask))
        raise ValueError(
            f"{operation} does not support polarization fixed in Jy "
            f"(fixed_polarization_mask); {n_fixed} source(s) carry it. Their Q, "
            "U or V does not follow Stokes I across frequency. Simulate the "
            "point payload directly with execution.simulator: rime."
        )

    def reject_ordinary_polynomial(self, operation: str) -> None:
        """Refuse an operation that cannot evaluate ordinary-polynomial rows.

        Paths that only understand power laws or log10 polynomials (HEALPix
        materialization, catalog-guided subtraction, pyradiosky export) call
        this instead of silently reading an ordinary polynomial as something
        else.

        Raises
        ------
        ValueError
            If any row is an ordinary polynomial (``LogarithmicSI=false``).
        """
        if self.ordinary_polynomial_mask is None:
            return
        n_ordinary = int(np.sum(self.ordinary_polynomial_mask))
        raise ValueError(
            f"{operation} does not support ordinary-polynomial "
            f"(LogarithmicSI=false) point spectra; {n_ordinary} source(s) carry "
            "one. Their flux S = I + sum_k c_k (nu/nu0 - 1)**(k+1) is not a "
            "power law or log10 polynomial and may be zero or negative. "
            "Simulate the point payload directly with execution.simulator: rime."
        )

    @property
    def is_empty(self) -> bool:
        """True if no sources are present."""
        return len(self.ra_rad) == 0

    @classmethod
    def empty(cls) -> PointSourceData:
        """Create an empty PointSourceData (zero-length arrays)."""
        z = np.zeros(0, dtype=np.float64)
        return cls(
            ra_rad=z.copy(),
            dec_rad=z.copy(),
            flux=z.copy(),
            spectral_index=z.copy(),
            stokes_q=z.copy(),
            stokes_u=z.copy(),
            stokes_v=z.copy(),
            ref_freq=z.copy(),
        )

    def masked(self, mask: np.ndarray) -> PointSourceData:
        """Return new instance with boolean mask applied to all arrays."""
        mask = validate_mask(mask, self.n_sources, label="PointSourceData mask")
        return PointSourceData(
            ra_rad=self.ra_rad[mask],
            dec_rad=self.dec_rad[mask],
            flux=self.flux[mask],
            spectral_index=self.spectral_index[mask],
            stokes_q=self.stokes_q[mask],
            stokes_u=self.stokes_u[mask],
            stokes_v=self.stokes_v[mask],
            ref_freq=self.ref_freq[mask],
            spectral_coeffs=(
                self.spectral_coeffs[mask] if self.spectral_coeffs is not None else None
            ),
            ordinary_polynomial_mask=(
                self.ordinary_polynomial_mask[mask]
                if self.ordinary_polynomial_mask is not None
                else None
            ),
            fixed_polarization_mask=(
                self.fixed_polarization_mask[mask]
                if self.fixed_polarization_mask is not None
                else None
            ),
            morphology=(
                self.morphology.masked(mask) if self.morphology is not None else None
            ),
            polarization=(
                self.polarization.masked(mask)
                if self.polarization is not None
                else None
            ),
            metadata=(
                self.metadata.masked(mask) if self.metadata is not None else None
            ),
            spectrum=_masked_spectrum(self, mask),
            piecewise=(
                self.piecewise.masked(mask) if self.piecewise is not None else None
            ),
            polarization_table=(
                self.polarization_table.masked(mask)
                if self.polarization_table is not None
                else None
            ),
        )

    def as_source_arrays(self, flux_limit: float = 0.0) -> SourceArrays:
        """Convert to SourceArrays dict for visibility calculation.

        Parameters
        ----------
        flux_limit : float, default 0.0
            Minimum flux in Jy.
        """
        if self.is_empty:
            return empty_source_arrays()
        if (
            self.spectrum is not None
            and self.spectrum.polarization_from_reference is not None
        ):
            return self.with_explicit_polarization().as_source_arrays(flux_limit)

        if flux_limit > 0:
            mask = self.flux >= flux_limit
            if not np.any(mask):
                return empty_source_arrays()
        else:
            mask = np.ones(self.n_sources, dtype=bool)

        rotation_measure = (
            self.polarization.rotation_measure
            if self.polarization is not None
            else None
        )
        major_arcsec = (
            self.morphology.major_arcsec if self.morphology is not None else None
        )
        minor_arcsec = (
            self.morphology.minor_arcsec if self.morphology is not None else None
        )
        pa_deg = self.morphology.pa_deg if self.morphology is not None else None

        return {
            "ra_rad": self.ra_rad[mask],
            "dec_rad": self.dec_rad[mask],
            "flux": self.flux[mask],
            "spectral_index": self.spectral_index[mask],
            "stokes_q": self.stokes_q[mask],
            "stokes_u": self.stokes_u[mask],
            "stokes_v": self.stokes_v[mask],
            "ref_freq": self.ref_freq[mask],
            "rotation_measure": (
                rotation_measure[mask] if rotation_measure is not None else None
            ),
            "major_arcsec": major_arcsec[mask] if major_arcsec is not None else None,
            "minor_arcsec": minor_arcsec[mask] if minor_arcsec is not None else None,
            "pa_deg": pa_deg[mask] if pa_deg is not None else None,
            "spectral_coeffs": (
                self.spectral_coeffs[mask] if self.spectral_coeffs is not None else None
            ),
            "ordinary_polynomial_mask": normalize_ordinary_polynomial_mask(
                self.ordinary_polynomial_mask[mask]
                if self.ordinary_polynomial_mask is not None
                else None
            ),
            "fixed_polarization_mask": normalize_fixed_polarization_mask(
                self.fixed_polarization_mask[mask]
                if self.fixed_polarization_mask is not None
                else None
            ),
            "per_channel_flux": (
                self.spectrum.flux[:, mask] if self.spectrum is not None else None
            ),
            "per_channel_stokes_q": (
                self.spectrum.stokes_q[:, mask]
                if self.spectrum is not None and self.spectrum.stokes_q is not None
                else None
            ),
            "per_channel_stokes_u": (
                self.spectrum.stokes_u[:, mask]
                if self.spectrum is not None and self.spectrum.stokes_u is not None
                else None
            ),
            "per_channel_stokes_v": (
                self.spectrum.stokes_v[:, mask]
                if self.spectrum is not None and self.spectrum.stokes_v is not None
                else None
            ),
            "channel_frequencies": (
                self.spectrum.frequencies if self.spectrum is not None else None
            ),
            "piecewise": _nonempty(
                self.piecewise.masked(mask) if self.piecewise is not None else None
            ),
            "polarization_table": _nonempty(
                self.polarization_table.masked(mask)
                if self.polarization_table is not None
                else None
            ),
        }

    # Tuple of all per-source 1-D core array field names (for iteration).
    _CORE_FIELDS: tuple[str, ...] = (
        "ra_rad",
        "dec_rad",
        "flux",
        "spectral_index",
        "stokes_q",
        "stokes_u",
        "stokes_v",
        "ref_freq",
    )

    __hash__ = None  # type: ignore[assignment]

    def _compare(
        self, other: PointSourceData, *, close: bool, rtol: float, atol: float
    ) -> bool:
        for name in (
            *self._CORE_FIELDS,
            "spectral_coeffs",
            "ordinary_polynomial_mask",
            "fixed_polarization_mask",
        ):
            if not arrays_equal(
                getattr(self, name),
                getattr(other, name),
                close=close,
                rtol=rtol,
                atol=atol,
            ):
                return False
        for name in (
            "morphology",
            "polarization",
            "metadata",
            "spectrum",
            "piecewise",
            "polarization_table",
        ):
            mine = getattr(self, name)
            theirs = getattr(other, name)
            if (mine is None) != (theirs is None):
                return False
            if mine is not None and not mine._compare(
                theirs, close=close, rtol=rtol, atol=atol
            ):
                return False
        return True

    @override
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PointSourceData):
            return NotImplemented
        return self._compare(other, close=False, rtol=0.0, atol=0.0)

    def is_close(
        self, other: PointSourceData, *, rtol: float = 1e-7, atol: float = 0.0
    ) -> bool:
        if not isinstance(other, PointSourceData):
            return False
        return self._compare(other, close=True, rtol=rtol, atol=atol)


_Block = TypeVar("_Block", "PointPiecewiseSpectrum", "PointPolarizationTable")


def _nonempty(block: _Block | None) -> _Block | None:
    """``None`` for an absent or empty block, else the block."""
    return None if block is None or block.is_empty else block


def _masked_spectrum(point: PointSourceData, mask: np.ndarray) -> PointSpectrum | None:
    """Mask a payload's spectrum; drop a statement the kept rows no longer need."""
    spectrum = point.spectrum
    if spectrum is None:
        return None
    kept = spectrum.masked_sources(mask)
    if kept.polarization_from_reference is None:
        return kept
    needs = point._rows_needing_reference_polarization()[mask]  # pyright: ignore[reportPrivateUsage]
    if np.any(needs):
        return kept
    return PointSpectrum(
        flux=kept.flux,
        frequencies=kept.frequencies,
        stokes_q=kept.stokes_q,
        stokes_u=kept.stokes_u,
        stokes_v=kept.stokes_v,
    )


# ---------------------------------------------------------------------------
# Canonical tangent-polarization metadata
# ---------------------------------------------------------------------------

#: The exact schema literal.
TANGENT_POLARIZATION_SCHEMA = "radiosim.sky-tangent-polarization.v1"

#: The exact six-key surface, in canonical order.
TANGENT_POLARIZATION_KEYS: tuple[str, ...] = (
    "schema_version",
    "coordinate_frame",
    "axes",
    "position_angle",
    "linear_complex",
    "stokes_v",
)

#: The two admitted coordinate frames.
TANGENT_COORDINATE_FRAMES: frozenset[str] = frozenset({"icrs", "galactic"})

#: The canonical position-angle convention, and the HEALPix/CMB one that must be
#: converted into it before canonical storage.
POSITION_ANGLE_NORTH_THROUGH_EAST = "north_through_east"
POSITION_ANGLE_NORTH_THROUGH_WEST = "north_through_west"


@dataclass(frozen=True, config=ConfigDict(arbitrary_types_allowed=True))
class TangentPolarizationFrame:
    """The strict frozen tangent-polarization record.

    Exactly six fields are required, and every point or HEALPix payload with
    non-zero ``Q`` or ``U`` must carry them: numerical ``Q``/``U`` arrays alone
    are not a complete tangent-basis record, which spin harmonics need.

    Point ``Q``/``U`` are defined in the local tangent plane of each catalogue
    direction and HEALPix ``Q``/``U`` in the local tangent plane of each pixel.
    A HEALPix/CMB ``U`` convention -- position angle measured North *through
    West* -- is converted explicitly to RadioSim IAU North-through-East before
    canonical storage; relabelling the payload is forbidden.  An ``I``/``V``-only
    payload may omit the block entirely.

    Examples
    --------
    >>> frame = TangentPolarizationFrame.canonical("icrs")
    >>> tuple(frame.as_mapping())
    ('schema_version', 'coordinate_frame', 'axes', 'position_angle', 'linear_complex', 'stokes_v')
    >>> frame.position_angle
    'north_through_east'
    """

    schema_version: str = TANGENT_POLARIZATION_SCHEMA
    coordinate_frame: str = "icrs"
    axes: str = "north_east"
    position_angle: str = POSITION_ANGLE_NORTH_THROUGH_EAST
    linear_complex: str = "q_plus_i_u"
    stokes_v: str = "iau_incoming_r_minus_l"

    @model_validator(mode="after")
    def _validate_literals(self) -> TangentPolarizationFrame:
        if self.schema_version != TANGENT_POLARIZATION_SCHEMA:
            raise ValueError(
                f"tangent frame schema_version must be {TANGENT_POLARIZATION_SCHEMA!r}"
            )
        if self.coordinate_frame not in TANGENT_COORDINATE_FRAMES:
            raise ValueError(
                "tangent frame coordinate_frame must be 'icrs' or 'galactic'"
            )
        if self.axes != "north_east":
            raise ValueError("tangent frame axes must be 'north_east'")
        if self.position_angle != POSITION_ANGLE_NORTH_THROUGH_EAST:
            raise ValueError(
                "a stored tangent frame is canonical IAU north_through_east; a "
                "HEALPix/CMB payload is converted with to_canonical() first"
            )
        if self.linear_complex != "q_plus_i_u":
            raise ValueError("tangent frame linear_complex must be 'q_plus_i_u'")
        if self.stokes_v != "iau_incoming_r_minus_l":
            raise ValueError("tangent frame stokes_v must be 'iau_incoming_r_minus_l'")
        return self

    @classmethod
    def canonical(cls, coordinate_frame: str = "icrs") -> TangentPolarizationFrame:
        """Return the canonical frame for one coordinate system."""
        return cls(coordinate_frame=str(coordinate_frame))

    def as_mapping(self) -> dict[str, str]:
        """Return the exact six-key object, in canonical order."""
        return {
            "schema_version": self.schema_version,
            "coordinate_frame": self.coordinate_frame,
            "axes": self.axes,
            "position_angle": self.position_angle,
            "linear_complex": self.linear_complex,
            "stokes_v": self.stokes_v,
        }

    @classmethod
    def from_mapping(cls, payload: object) -> TangentPolarizationFrame:
        """Build a frame from a declared mapping, rejecting unknown keys."""
        if isinstance(payload, TangentPolarizationFrame):
            return payload
        if not isinstance(payload, Mapping):
            raise ValueError("a declared tangent frame must be a mapping")
        declared = cast("Mapping[str, object]", payload)
        unknown = set(declared) - set(TANGENT_POLARIZATION_KEYS)
        if unknown:
            raise ValueError(f"unknown tangent frame keys {sorted(unknown)}")
        missing = set(TANGENT_POLARIZATION_KEYS) - set(declared)
        if missing:
            raise ValueError(f"missing tangent frame keys {sorted(missing)}")
        return cls(**{key: str(declared[key]) for key in TANGENT_POLARIZATION_KEYS})

    @staticmethod
    def to_canonical(
        *,
        stokes_q: object,
        stokes_u: object,
        position_angle: str,
    ) -> tuple[object, object]:
        r"""Convert a declared source convention to IAU North-through-East.

        A HEALPix/CMB ``U`` convention is converted explicitly to RadioSim IAU
        North-through-East before canonical storage.  A position angle ``chi`` measured
        North through East gives ``Q = p cos(2 chi)``, ``U = p sin(2 chi)``;
        measuring it North through West reverses the sense of ``chi`` and
        therefore the sign of ``U`` alone, leaving ``Q`` untouched.

        Copying ``U`` through unchanged, or rotating only pixel indices, is a
        different sky object and is forbidden.
        """
        convention = str(position_angle)
        if convention == POSITION_ANGLE_NORTH_THROUGH_EAST:
            return (stokes_q, stokes_u)
        if convention == POSITION_ANGLE_NORTH_THROUGH_WEST:
            return (
                stokes_q,
                -np.asarray(stokes_u)
                if isinstance(stokes_u, np.ndarray)
                else -stokes_u,
            )
        raise ValueError(
            "position_angle must be 'north_through_east' or 'north_through_west'"
        )

    @staticmethod
    def require_for(
        *,
        stokes_q: object,
        stokes_u: object,
        stokes_v: object = 0.0,
        frame: object = None,
    ) -> TangentPolarizationFrame | None:
        """Resolve the frame a payload must carry, or reject an undeclared one.

        Every point or HEALPix payload with non-zero ``Q`` or ``U`` must carry it.
        A programmatic polarized input without a declared source convention is
        rejected. An I/V-only payload may omit the tangent block.  ``V`` is deliberately not part of the trigger: it is a scalar
        (spin-0) field with no tangent-basis dependence.
        """
        del stokes_v
        linear = _has_nonzero_component(stokes_q) or _has_nonzero_component(stokes_u)
        if not linear:
            return (
                TangentPolarizationFrame.from_mapping(frame)
                if frame is not None
                else None
            )
        if frame is None:
            raise ValueError(
                "a polarized sky payload with non-zero Q or U requires an explicit "
                "canonical tangent-polarization frame"
            )
        return TangentPolarizationFrame.from_mapping(frame)


def _has_nonzero_component(value: object) -> bool:
    """Return whether a Stokes payload has any finite non-zero element."""
    if value is None:
        return False
    array = np.atleast_1d(np.asarray(value, dtype=np.float64))
    if array.size == 0:
        return False
    finite = array[np.isfinite(array)]
    return bool(np.any(finite != 0.0))
