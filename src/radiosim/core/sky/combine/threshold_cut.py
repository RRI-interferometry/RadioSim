"""Catalogue side of a per-channel bright-source subtraction.

A HEALPix map subtracted with ``gate_mode="per_channel"`` lacks a source only
in the channels where that source reaches the threshold. A point catalogue
added to it must therefore enter channel ``k`` only with the sources at or
above the threshold in channel ``k``; everything fainter is still in the map.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..containers import (
    PointSourceData,
    PointSpectrum,
    SourceSubtractionStatus,
    SubtractionGateMode,
)
from ..containers.spectral import per_source_reference_frequencies
from ..support.frequencies import FREQUENCY_MATCH_TOLERANCE_HZ
from ..support.point_flux import point_stokes_at_frequency

if TYPE_CHECKING:
    from ..containers.model import SkyModel


def _subtracted_gate_mode(model: SkyModel) -> SubtractionGateMode | None:
    """The gate mode of a HEALPix map subtracted above a threshold, else None."""
    prov = model.provenance
    if model.healpix is None or prov.source_subtraction not in (
        SourceSubtractionStatus.ABOVE_THRESHOLD,
        SourceSubtractionStatus.INCOMPLETE,
    ):
        return None
    return prov.source_subtraction_gate_mode


def _is_per_channel_subtracted(model: SkyModel) -> bool:
    return _subtracted_gate_mode(model) == SubtractionGateMode.PER_CHANNEL


def _has_polarization(model: SkyModel) -> bool:
    point = model.point
    if point is None:
        return False
    columns: list[np.ndarray | None] = [point.stokes_q, point.stokes_u, point.stokes_v]
    if point.spectrum is not None:
        columns += [
            point.spectrum.stokes_q,
            point.spectrum.stokes_u,
            point.spectrum.stokes_v,
        ]
    if point.polarization_table is not None:
        columns += [
            point.polarization_table.stokes_q,
            point.polarization_table.stokes_u,
            point.polarization_table.stokes_v,
        ]
    return any(column is not None and bool(np.any(column != 0)) for column in columns)


def cut_catalogs_per_channel(models: list[SkyModel]) -> list[SkyModel]:
    """Cut every point payload to match per-channel subtracted maps.

    Returns ``models`` itself when no input map was subtracted with
    ``gate_mode="per_channel"`` or no input carries point sources. Otherwise
    each point payload is replaced by one whose :class:`PointSpectrum` samples
    the map's channels: the source's own Stokes values where its Stokes I is at
    or above the map's threshold in that channel, zero in all four Stokes
    parameters elsewhere. Sources below the threshold in every channel are
    dropped. The cut is recorded in the catalogue's ``provenance.notes``.

    Each source's spectrum is evaluated at its own reference frequency, which
    :class:`PointSourceData` requires of every row whose spectrum depends on
    one; a flat row has none and needs none, so no other frequency stands in.

    Parameters
    ----------
    models
        Models about to be combined.

    Raises
    ------
    ValueError
        If two per-channel subtracted maps carry different thresholds or
        channel grids, or a per-channel subtracted map comes with a map
        subtracted with ``gate_mode="reference"``, so that no single cut matches
        both; or if a sampled catalogue spectrum lacks one of the map's channels.
    """
    maps = [m for m in models if _is_per_channel_subtracted(m)]
    if not maps or all(m.point is None or m.point.is_empty for m in models):
        return models
    if any(_subtracted_gate_mode(m) == SubtractionGateMode.REFERENCE for m in models):
        raise ValueError(
            "Cannot cut a point catalogue for a per_channel-subtracted map combined "
            "with a reference-subtracted map: the first lacks a source only in the "
            "channels where it reaches the threshold, the second in every channel "
            "once it reaches it at the threshold frequency, so no single catalogue "
            "matches both. Combine each map with its own catalogue."
        )

    thresholds = {m.provenance.source_subtraction_threshold_jy for m in maps}
    if len(thresholds) > 1:
        raise ValueError(
            "Cannot cut a point catalogue for several per_channel-subtracted maps "
            f"with different thresholds ({sorted(t for t in thresholds if t)} Jy)."
        )
    threshold = next(iter(thresholds))
    assert threshold is not None  # SkyProvenance requires it for these statuses
    first = maps[0].healpix
    assert first is not None
    channels = np.sort(np.asarray(first.frequencies, dtype=np.float64))
    for model in maps[1:]:
        assert model.healpix is not None
        if not np.array_equal(np.sort(model.healpix.frequencies), channels):
            raise ValueError(
                "Cannot cut a point catalogue for per_channel-subtracted maps on "
                "different channel grids."
            )
    tolerances = [
        m.provenance.source_subtraction_report.frequency_tolerance_hz
        for m in maps
        if m.provenance.source_subtraction_report is not None
    ]
    tolerance = min(tolerances) if tolerances else FREQUENCY_MATCH_TOLERANCE_HZ
    with_polarization = any(_has_polarization(m) for m in models)
    return [
        _cut_one(
            m,
            channels,
            threshold,
            tolerance_hz=tolerance,
            with_polarization=with_polarization,
        )
        for m in models
    ]


def _cut_one(
    model: SkyModel,
    channels: np.ndarray,
    threshold_jy: float,
    *,
    tolerance_hz: float,
    with_polarization: bool,
) -> SkyModel:
    point = model.point
    if point is None or point.is_empty:
        return model
    ref_freq = per_source_reference_frequencies(point)
    label = f"per-channel cut of catalogue {model.model_name or 'unnamed'!r}"

    def stokes(
        channel_hz: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return point_stokes_at_frequency(
            point, channel_hz, ref_freq, tolerance_hz=tolerance_hz, label=label
        )

    enters = np.zeros(point.n_sources, dtype=bool)
    for channel_hz in channels:
        enters |= stokes(float(channel_hz))[0] >= threshold_jy

    n_tables = 4 if with_polarization else 1
    tables = [
        np.zeros((channels.size, int(enters.sum())), dtype=point.flux.dtype)
        for _ in range(n_tables)
    ]
    for k, channel_hz in enumerate(channels):
        values = stokes(float(channel_hz))
        above = values[0] >= threshold_jy
        for table, value in zip(tables, values, strict=False):
            table[k] = np.where(above, value, 0.0)[enters]

    kept = point.masked(enters)
    cut_point = PointSourceData(
        ra_rad=kept.ra_rad,
        dec_rad=kept.dec_rad,
        flux=kept.flux,
        spectral_index=kept.spectral_index,
        stokes_q=kept.stokes_q,
        stokes_u=kept.stokes_u,
        stokes_v=kept.stokes_v,
        ref_freq=kept.ref_freq,
        spectral_coeffs=kept.spectral_coeffs,
        ordinary_polynomial_mask=kept.ordinary_polynomial_mask,
        fixed_polarization_mask=kept.fixed_polarization_mask,
        morphology=kept.morphology,
        # A table with Q/U holds them as evaluated, rotation included; the
        # rotation measure would turn them a second time.
        polarization=None if with_polarization else kept.polarization,
        metadata=kept.metadata,
        # The cut table replaces any spectrum the catalogue carried, and the
        # piecewise spectrum and polarization table it was evaluated from.
        spectrum=PointSpectrum(
            flux=tables[0],
            frequencies=channels,
            stokes_q=tables[1] if with_polarization else None,
            stokes_u=tables[2] if with_polarization else None,
            stokes_v=tables[3] if with_polarization else None,
        ),
    )
    note = (
        f"cut per channel at >= {threshold_jy:g} Jy to match a "
        f"per_channel-subtracted map ({int(enters.sum())} of {point.n_sources} "
        "sources enter at least one channel)"
    )
    prov = model.provenance
    return model.replace(
        point=cut_point,
        provenance=prov.replace(
            notes=note if not prov.notes else f"{prov.notes} + {note}"
        ),
    )
