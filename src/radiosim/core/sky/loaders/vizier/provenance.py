"""Provenance builder for point-source catalogs loaded from VizieR or CASDA."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ...containers import (
    MonopoleConvention,
    SkyCoverage,
    SkyProvenance,
    SourceSubtractionStatus,
)
from ...operations.region import SkyRegion
from ...registry import (
    RacsCatalogEntry,
    VizierCatalogEntry,
    load_catalog_footprint_asset,
)


def _build_point_catalog_provenance(
    *,
    info: VizierCatalogEntry | RacsCatalogEntry,
    flux_limit_jy: float,
    flux_jy: np.ndarray | None,
    catalog_key: str,
    region: SkyRegion | None = None,
    row_selection: str | None = None,
    freq_mhz: float | None = None,
    row_limit_note: str | None = None,
    host: str | None = None,
    settings: Sequence[str] = (),
    reports: Sequence[str] = (),
) -> SkyProvenance:
    """Build a ``SkyProvenance`` for a point-source catalog from its metadata.

    The returned provenance declares the catalog's flux-completeness band
    (unless the load stopped at its row limit, see ``row_limit_note``),
    angular resolution, and ABSOLUTE_NO_CMB monopole (point catalogs carry no
    isotropic background).  ``flux_completeness_jy`` uses ``flux_limit_jy``
    as the lower bound (the requested loader cut, also the catalog's effective
    detection floor for this query) and the catalog's saturation/brightest-
    sources cutoff (``info.flux_saturation_jy`` if known, else ``inf``) as the
    upper bound.  This is a metadata band, not a sample statistic — the
    brightest source actually present in the loaded subset is irrelevant.

    ``row_selection`` names the catalog row selection the rows were loaded
    with (VizieR entries with ``row_selections`` only), and ``host`` the
    VizieR server that was asked (the ``vizier_host`` setting); both are
    recorded in ``notes``, as ``vizier/<key> (host=<host>, row_selection=<name>)``,
    so a loaded model says where and with which selection it was loaded.

    ``freq_mhz`` is the frequency (MHz) of the flux limit and so of the
    completeness band: the nominal frequency of the row selection loaded
    (:meth:`VizierCatalogEntry.resolve_freq_mhz`), or, for a catalog of
    separately observed parts (``info.survey_parts``), the highest frequency
    of the parts the loaded rows come from. ``None`` uses ``info.freq_mhz``.

    ``settings`` are the load's stated conventions as ``name=value`` items
    (``flux_quantity=integrated``, ...), recorded with the host and the row
    selection; ``reports`` are the load-time reports (what a rule removed, how
    many rows used a fallback column, ...), each appended to ``notes`` after a
    ``; ``.

    ``row_limit_note`` says that the server stopped at the row limit (a load
    with ``max_rows``); it is appended to ``notes``, and no completeness band
    is declared (``flux_completeness_jy`` and its frequency are ``None``): the
    rows are not every catalogued source down to the flux cut, so the band
    would let the combiner treat the catalogue as complete where it is not.
    """
    saturation = getattr(info, "flux_saturation_jy", None)
    upper = float(saturation) if saturation is not None else float("inf")
    flux_completeness: tuple[float, float] | None = (
        None if row_limit_note is not None else (float(flux_limit_jy), upper)
    )
    completeness_freq_hz = (
        None
        if flux_completeness is None
        else float(info.freq_mhz if freq_mhz is None else freq_mhz) * 1e6
    )

    # Angular resolution: beam FWHM at the low end, full sky at the high end.
    beam_arcsec = getattr(info, "beam_fwhm_arcsec", None)
    if beam_arcsec is not None:
        beam_rad = float(beam_arcsec) * (np.pi / 180.0) / 3600.0
        angular_resolution_rad: tuple[float, float] | None = (
            beam_rad,
            float(np.pi),
        )
    else:
        angular_resolution_rad = None

    coverage_footprint = None
    # A VizieR row selection may cover its own sky (MALS DR1's two spectral
    # windows); the selection's footprint then replaces the catalog's.
    footprint_asset = (
        info.resolve_footprint_asset(row_selection)
        if isinstance(info, VizierCatalogEntry)
        else info.footprint_asset
    )
    if footprint_asset:
        coverage_footprint = load_catalog_footprint_asset(
            footprint_asset,
            expected_hpx_sha256=(
                info.resolve_footprint_hpx_sha256(row_selection)
                if isinstance(info, VizierCatalogEntry)
                else info.footprint_hpx_sha256
            ),
        )
        if region is not None:
            coverage_footprint = coverage_footprint.intersect_mask(
                region.healpix_mask(
                    coverage_footprint.nside,
                    coordinate_frame=coverage_footprint.coordinate_frame,
                )
            )

    if coverage_footprint is None:
        sky_coverage = SkyCoverage.PARTIAL_SKY
        coverage_fraction = None
    else:
        sky_coverage = (
            SkyCoverage.FULL_SKY
            if coverage_footprint.is_full_sky
            else SkyCoverage.PARTIAL_SKY
        )
        coverage_fraction = coverage_footprint.coverage_fraction

    # Monopole: treat the point catalog's integrated I flux over 4π sr as the
    # contribution of discrete sources to the sky mean (in Jy/sr), which is a
    # separate bookkeeping axis from the diffuse-map monopole. ``monopole_k``
    # stays None here and is filled by the combiner once a frequency is known.
    details = [] if host is None else [f"host={host}"]
    if row_selection is not None:
        details.append(f"row_selection={row_selection}")
    details.extend(settings)
    prefix = "vizier" if isinstance(info, VizierCatalogEntry) else "racs"
    notes = f"{prefix}/{catalog_key}"
    if details:
        notes += f" ({', '.join(details)})"
    for report in reports:
        notes += f"; {report}"
    if row_limit_note is not None:
        notes += f"; {row_limit_note}"
    return SkyProvenance(
        flux_completeness_jy=flux_completeness,
        flux_completeness_freq_hz=completeness_freq_hz,
        angular_resolution_rad=angular_resolution_rad,
        sky_coverage=sky_coverage,
        coverage_fraction=coverage_fraction,
        coverage_footprint=coverage_footprint,
        monopole_convention=MonopoleConvention.ABSOLUTE_NO_CMB,
        monopole_k=None,
        source_subtraction=SourceSubtractionStatus.NONE,
        notes=notes,
    )
