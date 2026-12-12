"""Point-source concatenation and extra-column metadata helpers."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np

from ..containers import empty_source_arrays
from ..containers.constants import BrightnessConversion
from ..containers.point import (
    PointPiecewiseSpectrum,
    PointPolarizationTable,
    PointSpectrum,
)
from ..containers.spectral import per_source_reference_frequencies
from ..operations.operations import materialize_point_sources_model
from ..support.precision import get_sky_storage_dtype, resolve_combine_precision

if TYPE_CHECKING:
    from radiosim.core.precision import PrecisionConfig

    from ..containers.model import SkyModel
    from ..containers.point import PointSourceData

logger = logging.getLogger(__name__)


class PointSpectrumConcatError(ValueError):
    """Point models cannot be concatenated without dropping or inventing spectra.

    Raised when some inputs carry a per-channel :class:`PointSpectrum` and
    others do not, when their channel axes differ, or when they disagree on
    which per-channel Stokes tables (Q/U pair, V) are present.
    """


def _model_label(index: int, model: SkyModel) -> str:
    return f"#{index} {model.model_name!r}" if model.model_name else f"#{index}"


def _concat_point_spectra(models: list[SkyModel]) -> PointSpectrum | None:
    """Concatenate per-channel spectra along the source axis, exactly.

    Returns ``None`` when no model carries a spectrum, so spectrum-free inputs
    are unaffected. Otherwise every model must carry one on an identical
    channel axis with the same Stokes tables; anything else raises
    :class:`PointSpectrumConcatError` rather than fabricating a per-channel
    table for the models without one or dropping the tables that exist.
    """
    entries = [
        (_model_label(i, m), m.point.spectrum)
        for i, m in enumerate(models)
        if m.point is not None
    ]
    with_spec = [label for label, spec in entries if spec is not None]
    if not with_spec:
        return None
    without_spec = [label for label, spec in entries if spec is None]
    if without_spec:
        raise PointSpectrumConcatError(
            "Cannot concatenate point models when only some carry a per-channel "
            f"PointSpectrum (with: {', '.join(with_spec)}; without: "
            f"{', '.join(without_spec)}). Concatenating would either drop the "
            "per-channel tables or invent them for the other models. Give every "
            "model a spectrum on the same channel axis, or remove the spectra "
            "explicitly before combining."
        )

    spectra = [spec for _, spec in entries if spec is not None]
    labels = [label for label, _ in entries]
    reference = spectra[0].frequencies
    for label, spec in zip(labels[1:], spectra[1:], strict=True):
        if not np.array_equal(spec.frequencies, reference):
            raise PointSpectrumConcatError(
                "Cannot concatenate point spectra on different channel axes: "
                f"{labels[0]} has {reference.size} channels "
                f"[{reference[0]:.6g}..{reference[-1]:.6g}] Hz, {label} has "
                f"{spec.frequencies.size} channels "
                f"[{spec.frequencies[0]:.6g}..{spec.frequencies[-1]:.6g}] Hz. "
                "Resample the spectra onto one identical channel axis first."
            )

    def _stack(name: str) -> np.ndarray | None:
        tables = [getattr(spec, name) for spec in spectra]
        if all(table is None for table in tables):
            return None
        if any(table is None for table in tables):
            present = [
                lab for lab, t in zip(labels, tables, strict=True) if t is not None
            ]
            absent = [lab for lab, t in zip(labels, tables, strict=True) if t is None]
            pair = "stokes_q/stokes_u" if name in ("stokes_q", "stokes_u") else name
            raise PointSpectrumConcatError(
                f"Cannot concatenate point spectra that disagree on per-channel "
                f"{pair} (present: {', '.join(present)}; absent: "
                f"{', '.join(absent)}). Give every spectrum the same Stokes tables."
            )
        return np.concatenate(tables, axis=1)

    return PointSpectrum(
        flux=np.concatenate([spec.flux for spec in spectra], axis=1),
        frequencies=reference,
        stokes_q=_stack("stokes_q"),
        stokes_u=_stack("stokes_u"),
        stokes_v=_stack("stokes_v"),
    )


def _on_converted_channels(
    models: list[SkyModel], converted: list[SkyModel]
) -> list[SkyModel]:
    """Tabulate every model on the channels of the maps converted to points.

    Sources converted from a HEALPix map have values only at the map's
    channels. A model with a closed-form spectrum is evaluated exactly at those
    channels, by the evaluator the solvers use, so the concatenation keeps
    both. Models that already carry a table keep it (a different channel axis
    is refused by :func:`_concat_point_spectra`). A Stokes table that one model
    has and another lacks is zero there: the lacking model has no such
    polarization, or it would have been refused at construction.
    """
    channels = next(
        (
            m.point.spectrum.frequencies
            for m in converted
            if m.point is not None and m.point.spectrum is not None
        ),
        None,
    )
    if channels is None:
        return models
    points = [
        point if point.spectrum is not None else point.tabulated_at(channels)
        for point in (m.point for m in models)
        if point is not None
    ]
    spectra = [point.spectrum for point in points if point.spectrum is not None]
    names = [
        name
        for name in ("stokes_q", "stokes_u", "stokes_v")
        if any(getattr(spectrum, name) is not None for spectrum in spectra)
    ]
    return [
        model.replace(
            point=replace(
                point,
                spectrum=replace(
                    spectrum,
                    **{
                        name: np.zeros_like(spectrum.flux)
                        for name in names
                        if getattr(spectrum, name) is None
                    },
                ),
            )
        )
        for model, point, spectrum in zip(models, points, spectra, strict=True)
    ]


def _metadata_field(
    point: PointSourceData,
    field_name: str,
) -> np.ndarray | None:
    if point.metadata is None:
        return None
    return getattr(point.metadata, field_name)


def _extra_columns(point: PointSourceData) -> dict[str, np.ndarray]:
    return point.metadata.extra_columns if point.metadata is not None else {}


def _concat_optional_field(
    models: list[SkyModel],
    extractor: Callable[[PointSourceData], np.ndarray | None],
    *,
    dtype: np.dtype,
) -> np.ndarray | None:
    """Concatenate an optional per-source column across models.

    Returns ``None`` when no model carries the column (so the caller can leave
    the corresponding payload sub-block unpopulated). When at least one model
    carries it, models that lack it contribute a zero-filled block of their own
    source count, cast to ``dtype`` (the precision dtype), so the result is
    always full length and precision-consistent.
    """
    if not any(m.point is not None and extractor(m.point) is not None for m in models):
        return None
    parts: list[np.ndarray] = []
    for model in models:
        if model.point is None:
            continue
        values = extractor(model.point)
        if values is None:
            parts.append(np.zeros(model.point.n_sources, dtype=dtype))
            continue
        parts.append(np.asarray(values, dtype=dtype))
    return np.concatenate(parts) if parts else None


def _concat_string_metadata(
    models: list[SkyModel],
    field_name: str,
) -> np.ndarray | None:
    """Concatenate per-source string metadata, filling missing values with blanks."""
    if not any(
        m.point is not None and _metadata_field(m.point, field_name) is not None
        for m in models
    ):
        return None
    parts: list[np.ndarray] = []
    for model in models:
        if model.point is None:
            continue
        values = _metadata_field(model.point, field_name)
        if values is None:
            parts.append(np.full(model.point.n_sources, "", dtype=str))
            continue
        parts.append(np.asarray(values, dtype=str))
    return np.concatenate(parts) if parts else None


def _concat_object_metadata(
    models: list[SkyModel],
    field_name: str,
) -> np.ndarray | None:
    """Concatenate per-source metadata with a permissive object dtype."""
    if not any(
        m.point is not None and _metadata_field(m.point, field_name) is not None
        for m in models
    ):
        return None
    parts: list[np.ndarray] = []
    for model in models:
        if model.point is None:
            continue
        values = _metadata_field(model.point, field_name)
        if values is None:
            parts.append(np.full(model.point.n_sources, None, dtype=object))
            continue
        parts.append(np.asarray(values, dtype=object))
    return np.concatenate(parts) if parts else None


def _concat_extra_columns(models: list[SkyModel]) -> dict[str, np.ndarray]:
    """Concatenate arbitrary metadata columns across models.

    Per-column dtype is preserved when possible: if every populated part has a
    compatible numeric dtype (via ``np.result_type``) and missing values can be
    represented in that dtype (i.e. floating: filled with NaN), the resulting
    column keeps its native dtype. When a column is absent from any contributing
    model and the resolved dtype cannot represent a sentinel (e.g. integer,
    bool), the column falls back to ``dtype=object`` filled with ``None`` at the
    full combined length.
    """
    keys = sorted(
        {
            key
            for model in models
            if model.point is not None
            for key in _extra_columns(model.point)
        }
    )
    if not keys:
        return {}

    # Full combined source count, used to size a fully-missing column correctly.
    total_n = sum(model.point.n_sources for model in models if model.point is not None)

    extra_columns: dict[str, np.ndarray] = {}
    for key in keys:
        present_arrays: list[np.ndarray] = []
        contributing_models: list[SkyModel] = []
        any_missing = False
        for model in models:
            if model.point is None:
                continue
            contributing_models.append(model)
            values = _extra_columns(model.point).get(key)
            if values is None:
                any_missing = True
                continue
            present_arrays.append(np.asarray(values))

        if not present_arrays:
            # No model actually carries data for this key. Size the sentinel to
            # the full combined length (a ``np.zeros(0)`` here was a footgun:
            # it produced a length-0 column misattributed against ``total_n``).
            extra_columns[key] = np.full(total_n, None, dtype=object)
            continue

        try:
            common_dtype = np.result_type(*[a.dtype for a in present_arrays])
        except TypeError:
            common_dtype = np.dtype(object)

        use_native = True
        if any_missing:
            if np.issubdtype(common_dtype, np.floating) or np.issubdtype(
                common_dtype, np.complexfloating
            ):
                fill_value: Any = np.nan
            else:
                use_native = False
                fill_value = None
        else:
            fill_value = None  # unused

        if not use_native:
            common_dtype = np.dtype(object)

        parts: list[np.ndarray] = []
        present_iter = iter(present_arrays)
        for model in contributing_models:
            values = _extra_columns(model.point).get(key)
            if values is None:
                parts.append(
                    np.full(model.point.n_sources, fill_value, dtype=common_dtype)
                )
                continue
            parts.append(next(present_iter).astype(common_dtype, copy=False))

        extra_columns[key] = (
            np.concatenate(parts) if parts else np.full(total_n, None, dtype=object)
        )
    return extra_columns


def concat_point_sources(
    models: list[SkyModel],
    conversion_frequency: float | None = None,
    brightness_conversion: BrightnessConversion | str | None = None,
    precision: PrecisionConfig | None = None,
    allow_lossy_point_materialization: bool = False,
) -> dict[str, Any]:
    """Concatenate columnar arrays from multiple point-source SkyModels.

    Each model that lacks point-source arrays must either opt in to
    lossy HEALPix-to-point conversion or be excluded before calling this
    function. Empty models are silently skipped.

    Parameters
    ----------
    models : list of SkyModel
        Models to concatenate.
    conversion_frequency : float, optional
        Channel (Hz) of a lossy HEALPix-to-point-source conversion. It is never
        the reference frequency of a source that has none.
    brightness_conversion : str, default ``"rayleigh-jeans"``
        Brightness conversion method (carried through to the result).
    precision : PrecisionConfig, optional
        Precision configuration. Core columns (positions, flux/Stokes,
        spectral index) and the optional float fallbacks are cast to the
        corresponding precision dtypes.

    Returns
    -------
    dict
        Raw data dict with keys ``ra_rad``, ``dec_rad``, ``flux``,
        ``spectral_index``, ``stokes_q``, ``stokes_u``, ``stokes_v``,
        ``ref_freq``, ``rotation_measure``, ``major_arcsec``,
        ``minor_arcsec``, ``pa_deg``, ``spectral_coeffs``,
        ``ordinary_polynomial_mask``, ``fixed_polarization_mask``, ``source_name``,
        ``source_id``, ``extra_columns``, ``spectrum``, and
        ``reference_frequency``. When a HEALPix input was converted, every
        other model is evaluated at the map's channels, the only ones the
        converted sources have values at. Array values are ``np.ndarray``; optional
        fields are ``None`` when no model contributes data.  An empty-model
        result has zero-length arrays. ``spectrum`` is the source-axis
        concatenation of every input's :class:`PointSpectrum`, unchanged.

    Raises
    ------
    PointSpectrumConcatError
        If only some inputs carry a per-channel spectrum, or the spectra
        differ in channel axis or in which Stokes tables they hold.
    """
    precision = resolve_combine_precision(precision, models)
    src_dt = get_sky_storage_dtype(precision, "source_positions")
    flux_dt = get_sky_storage_dtype(precision, "flux")
    si_dt = get_sky_storage_dtype(precision, "spectral_index")

    # Ensure each model has point-source arrays populated; skip empties
    populated: list[SkyModel] = []
    converted: list[SkyModel] = []
    for m in models:
        if m.point is None and m.healpix is not None:
            if not allow_lossy_point_materialization:
                raise ValueError(
                    "Point-source combination requires converting a HEALPix-only "
                    "model to point sources, which is lossy. Request "
                    "visibility.sky_representation=hybrid to sum a point "
                    "component and a HEALPix component without converting "
                    "either, or re-run with "
                    "allow_lossy_point_materialization=True to opt in."
                )
            m = materialize_point_sources_model(
                m,
                frequency=conversion_frequency,
                lossy=True,
            )
            converted.append(m)
        if m.point is not None and not m.point.is_empty:
            # A table stated polarization_from_reference='fractional' is made
            # explicit, so its rows keep their polarization next to rows of
            # other models.
            explicit = m.point.with_explicit_polarization()
            if explicit is not m.point:
                m = m.replace(point=explicit)
            populated.append(m)

    if not populated:
        return {
            **empty_source_arrays(),
            "source_name": None,
            "source_id": None,
            "extra_columns": {},
            "spectrum": None,
            "reference_frequency": None,
        }

    if converted:
        populated = _on_converted_channels(populated, converted)

    # Checked before any concatenation so an incompatible mix fails fast.
    spectrum = _concat_point_spectra(populated)

    # --- Required arrays (cast to precision dtypes) ---
    ra = np.concatenate(
        [m.point.ra_rad for m in populated if m.point is not None]
    ).astype(src_dt)
    dec = np.concatenate(
        [m.point.dec_rad for m in populated if m.point is not None]
    ).astype(src_dt)
    flux = np.concatenate(
        [m.point.flux for m in populated if m.point is not None]
    ).astype(flux_dt)
    si = np.concatenate(
        [m.point.spectral_index for m in populated if m.point is not None]
    ).astype(si_dt)
    sq = np.concatenate(
        [m.point.stokes_q for m in populated if m.point is not None]
    ).astype(flux_dt)
    su = np.concatenate(
        [m.point.stokes_u for m in populated if m.point is not None]
    ).astype(flux_dt)
    sv = np.concatenate(
        [m.point.stokes_v for m in populated if m.point is not None]
    ).astype(flux_dt)

    ref_freq_arr = np.concatenate(
        [
            per_source_reference_frequencies(m.point)
            for m in populated
            if m.point is not None
        ]
    ).astype(flux_dt)

    n = len(ra)

    # --- Optional: rotation measure ---
    rm = _concat_optional_field(
        populated,
        lambda p: (
            p.polarization.rotation_measure if p.polarization is not None else None
        ),
        dtype=flux_dt,
    )

    # --- Optional: Gaussian morphology ---
    major = _concat_optional_field(
        populated,
        lambda p: p.morphology.major_arcsec if p.morphology is not None else None,
        dtype=flux_dt,
    )
    minor = _concat_optional_field(
        populated,
        lambda p: p.morphology.minor_arcsec if p.morphology is not None else None,
        dtype=flux_dt,
    )
    pa = _concat_optional_field(
        populated,
        lambda p: p.morphology.pa_deg if p.morphology is not None else None,
        dtype=flux_dt,
    )

    # --- Optional: spectral coefficients (may differ in N_terms) ---
    sp_coeffs: np.ndarray | None = None
    if any(
        m.point is not None and m.point.spectral_coeffs is not None for m in populated
    ):
        max_terms = max(
            m.point.spectral_coeffs.shape[1]
            for m in populated
            if m.point is not None and m.point.spectral_coeffs is not None
        )
        parts: list[np.ndarray] = []
        for m in populated:
            if m.point is None:
                continue
            n_m = m.point.n_sources
            if m.point.spectral_coeffs is not None:
                arr = np.asarray(m.point.spectral_coeffs, dtype=flux_dt)
                if arr.shape[1] < max_terms:
                    pad = np.zeros((n_m, max_terms - arr.shape[1]), dtype=flux_dt)
                    arr = np.concatenate([arr, pad], axis=1)
                parts.append(arr)
            else:
                # Default: column 0 = alpha, rest zero
                fallback = np.zeros((n_m, max_terms), dtype=flux_dt)
                fallback[:, 0] = m.point.spectral_index
                parts.append(fallback)
        sp_coeffs = np.concatenate(parts, axis=0)

    # --- Optional: ordinary-polynomial row mask (False = logarithmic row) ---
    ordinary_mask: np.ndarray | None = None
    if any(
        m.point is not None and m.point.ordinary_polynomial_mask is not None
        for m in populated
    ):
        ordinary_mask = np.concatenate(
            [
                (
                    m.point.ordinary_polynomial_mask
                    if m.point.ordinary_polynomial_mask is not None
                    else np.zeros(m.point.n_sources, dtype=bool)
                )
                for m in populated
                if m.point is not None
            ]
        )

    # --- Optional: fixed-polarization row mask (False = follows Stokes I) ---
    fixed_mask: np.ndarray | None = None
    if any(
        m.point is not None and m.point.fixed_polarization_mask is not None
        for m in populated
    ):
        fixed_mask = np.concatenate(
            [
                (
                    m.point.fixed_polarization_mask
                    if m.point.fixed_polarization_mask is not None
                    else np.zeros(m.point.n_sources, dtype=bool)
                )
                for m in populated
                if m.point is not None
            ]
        )

    piecewise = _concat_piecewise(populated)
    polarization_table = _concat_polarization_tables(populated, flux_dt)

    # A label for the model, when every source that has a reference frequency
    # shares it: never the frequency a caller asked for, and no spectrum is read
    # from it.
    ref_freq_val: float | None = None
    positive = ref_freq_arr[ref_freq_arr > 0]
    if positive.size > 0 and np.allclose(positive, positive[0]):
        ref_freq_val = float(positive[0])

    logger.info(f"Concatenated {len(populated)} models: {n} total sources")

    return {
        "ra_rad": ra,
        "dec_rad": dec,
        "flux": flux,
        "spectral_index": si,
        "stokes_q": sq,
        "stokes_u": su,
        "stokes_v": sv,
        "ref_freq": ref_freq_arr,
        "rotation_measure": rm,
        "major_arcsec": major,
        "minor_arcsec": minor,
        "pa_deg": pa,
        "spectral_coeffs": sp_coeffs,
        "ordinary_polynomial_mask": ordinary_mask,
        "fixed_polarization_mask": fixed_mask,
        "source_name": _concat_string_metadata(populated, "source_name"),
        "source_id": _concat_object_metadata(populated, "source_id"),
        "extra_columns": _concat_extra_columns(populated),
        "spectrum": spectrum,
        "piecewise": piecewise,
        "polarization_table": polarization_table,
        "reference_frequency": ref_freq_val,
    }


def _padded(table: np.ndarray, width: int) -> np.ndarray:
    """Pad a NaN-padded row table with NaN columns up to ``width``."""
    extra = width - table.shape[1]
    if extra <= 0:
        return np.asarray(table)
    return np.concatenate(
        [table, np.full((table.shape[0], extra), np.nan, dtype=table.dtype)], axis=1
    )


def _concat_piecewise(models: list[SkyModel]) -> PointPiecewiseSpectrum | None:
    """Concatenate piecewise blocks; sources of models without one get none."""
    blocks = [m.point.piecewise for m in models if m.point is not None]
    present = [block for block in blocks if block is not None]
    if not present:
        return None
    width = max(block.break_frequencies.shape[1] for block in present)
    breaks: list[np.ndarray] = []
    indices: list[np.ndarray] = []
    lower: list[np.ndarray] = []
    upper: list[np.ndarray] = []
    for model in models:
        if model.point is None:
            continue
        block = model.point.piecewise
        n_m = model.point.n_sources
        if block is None:
            breaks.append(np.full((n_m, width), np.nan))
            indices.append(np.full((n_m, width + 1), np.nan))
            lower.append(np.full(n_m, np.nan))
            upper.append(np.full(n_m, np.nan))
            continue
        breaks.append(_padded(block.break_frequencies, width))
        indices.append(_padded(block.segment_indices, width + 1))
        lower.append(block.lower_bound_hz)
        upper.append(block.upper_bound_hz)
    return PointPiecewiseSpectrum(
        break_frequencies=np.concatenate(breaks, axis=0),
        segment_indices=np.concatenate(indices, axis=0),
        lower_bound_hz=np.concatenate(lower),
        upper_bound_hz=np.concatenate(upper),
    )


def _concat_polarization_tables(
    models: list[SkyModel], flux_dt: np.dtype
) -> PointPolarizationTable | None:
    """Concatenate polarization tables; sources of models without one get none."""
    tables = [m.point.polarization_table for m in models if m.point is not None]
    present = [table for table in tables if table is not None]
    if not present:
        return None
    width = max(table.frequencies.shape[1] for table in present)
    columns: dict[str, list[np.ndarray]] = {
        name: [] for name in ("frequencies", "stokes_q", "stokes_u", "stokes_v")
    }
    declarations: list[np.ndarray] = []
    for model in models:
        if model.point is None:
            continue
        table = model.point.polarization_table
        n_m = model.point.n_sources
        for name, parts in columns.items():
            if table is None:
                parts.append(np.full((n_m, width), np.nan))
            else:
                parts.append(
                    _padded(np.asarray(getattr(table, name), dtype=np.float64), width)
                )
        declarations.append(
            np.full(n_m, "", dtype=str) if table is None else table.faraday_rotation
        )
    return PointPolarizationTable(
        frequencies=np.concatenate(columns["frequencies"], axis=0),
        stokes_q=np.concatenate(columns["stokes_q"], axis=0).astype(flux_dt),
        stokes_u=np.concatenate(columns["stokes_u"], axis=0).astype(flux_dt),
        stokes_v=np.concatenate(columns["stokes_v"], axis=0).astype(flux_dt),
        faraday_rotation=np.concatenate(declarations).astype(str),
    )
