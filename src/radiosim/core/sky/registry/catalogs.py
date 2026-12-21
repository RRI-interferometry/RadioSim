"""Catalog metadata for VizieR, CASDA TAP, and diffuse sky models.

Each catalog entry is a frozen Pydantic model that validates required
fields at import time rather than raising runtime ``KeyError``s.
"""

from __future__ import annotations

import math
import re
from typing import Literal, NotRequired, TypedDict, cast

from pydantic import BaseModel, Field, model_validator

from ..containers import MonopoleConvention

# Re-exported here so existing import sites keep working; the filesystem IO
# itself lives in ``registry.footprint_assets`` (no IO in this metadata module).
from .core import LoaderCategory, LoaderRepresentation
from .footprint_assets import load_catalog_footprint_asset
from .mals_dr1_pointings import (
    MALS_DR1_FLAGGED_POINTINGS,
    MALS_DR1_POINTINGS,
    MALS_DR1_SIGMA20_SPW2,
    MALS_DR1_SIGMA20_SPW9,
)
from .mals_dr2_pointings import MALS_DR2_POINTINGS, MALS_DR2_SIGMA20
from .wenss_overlap import WENSS_MAIN_ROWS_LISTED_BY_POLAR

# Power of ten of a catalog's native flux unit in Jy.  It is an exponent and not
# a factor because 0.001 is not a double: a printed value times 0.001 can land
# one ulp from the double nearest the value in Jy.
_FLUX_UNIT_DECIMAL_EXPONENT: dict[str, int] = {
    "Jy": 0,
    "Jy/beam": 0,
    "mJy": -3,
    "mJy/beam": -3,
}

#: The two flux-density quantities a catalogue can publish, one of which every
#: catalogue load names (``flux_quantity``): the integrated (total) flux
#: density of a source, or its peak brightness per beam.
FLUX_QUANTITIES: tuple[str, ...] = ("integrated", "peak")


def _check_flux_unit(flux_unit: str, entry_type_name: str) -> None:
    """Raise ``ValueError`` if ``flux_unit`` is not a known catalog flux unit.

    Shared by every catalog entry's ``flux_unit`` validator so the supported-
    unit set lives in exactly one place (:data:`_FLUX_UNIT_DECIMAL_EXPONENT`).
    """
    if flux_unit not in _FLUX_UNIT_DECIMAL_EXPONENT:
        raise ValueError(
            f"{entry_type_name}: unknown flux_unit {flux_unit!r}; "
            f"supported: {sorted(_FLUX_UNIT_DECIMAL_EXPONENT)}"
        )


__all__ = [
    "CASDA_TAP_URL",
    "FLUX_QUANTITIES",
    "BeamConvolvedSizes",
    "CatalogFluxColumn",
    "CatalogPolarization",
    "CatalogSizes",
    "DuplicatePartnerRule",
    "GMRT_LATITUDE_DEG",
    "LINEAR_POLARIZATION",
    "POSITION_FRAMES",
    "RESOLVED_TESTS",
    "SIZE_UPPER_LIMIT_RULES",
    "SOURCE_SIZES",
    "VLASS_QUALITY_BITS",
    "VLASS_QUALITY_MAX",
    "flag_values_without_bits",
    "FLAGGED_POINTING_RULES",
    "FlaggedImage",
    "SCREENING_CRITERIA",
    "SPECTRAL_INDEX_POLICIES",
    "CatalogSpectralIndex",
    "IndexScreening",
    "index_config_fields",
    "size_config_fields",
    "OuterFluxReport",
    "DIFFUSE_MODELS",
    "DIFFUSE_SKY_LOADER_REGISTRY",
    "RACS_CATALOGS",
    "RACS_TABLE_KINDS",
    "RacsTable",
    "VIZIER_POINT_CATALOGS",
    "DiffuseModelEntry",
    "RacsCatalogEntry",
    "VizierCatalogEntry",
    "VizierRepeatDetections",
    "VizierRowRule",
    "VizierRowSelection",
    "VizierSurveyPart",
    "VizierSurveyParts",
    "build_diffuse_sky_aliases",
    "build_racs_aliases",
    "build_vizier_family_aliases",
    "diffuse_sky_loader_registration",
    "j2000_name_position_deg",
    "load_catalog_footprint_asset",
    "racs_loader_registration",
    "resolve_flux_column",
    "vizier_family_loader_registration",
    "vizier_simple_loader_registration",
]


class _CatalogBase(BaseModel):
    """Base class for all catalog metadata entries."""

    model_config = {"frozen": True}

    description: str = Field(
        ..., description="Short catalog description (1-2 sentences)"
    )
    reference_url: str = Field(default="", description="ADS or documentation URL")
    loader_name: str = Field(..., description="Canonical registry loader name")
    config_section: str | None = Field(
        default=None,
        description="YAML config section (defaults to loader_name)",
    )
    use_flag: str | None = Field(
        default=None,
        description="Config enable flag (defaults to use_{loader_name})",
    )
    alias: str | None = Field(
        default=None, description="Registry alias for this catalog entry"
    )
    alias_defaults: dict[str, object] = Field(
        default_factory=dict, description="Registry defaults bound to the alias"
    )
    representations: tuple[str, ...] = Field(
        default=("point_sources",), description="Canonical loader representations"
    )
    category: str = Field(default="catalog", description="Registry loader category")
    network_services: tuple[str, ...] = Field(
        default=(),
        description="Network services required by this catalog loader",
    )
    config_fields: dict[str, str] = Field(
        default_factory=dict, description="Config field to loader kwarg mapping"
    )


class DiffuseModelEntry(_CatalogBase):
    """Metadata for a diffuse sky model (pygdsm)."""

    loader_name: str = Field(
        default="diffuse_sky", description="Canonical registry loader name"
    )
    representations: tuple[str, ...] = Field(
        default=("healpix_map",), description="Canonical loader representations"
    )
    category: str = Field(default="diffuse", description="Registry loader category")
    network_services: tuple[str, ...] = Field(
        default=("pygdsm_data",),
        description="Network services required by this catalog loader",
    )
    config_fields: dict[str, str] = Field(
        default_factory=lambda: {
            "model": "model",
            "nside": "nside",
            "include_cmb": "include_cmb",
            "basemap": "basemap",
            "interpolation": "interpolation",
            "output_frame": "output_frame",
            "working_nside": "working_nside",
            "haslam_spectral_index": "haslam_spectral_index",
            "cmb_brightness": "cmb_brightness",
        },
        description="Config field to loader kwarg mapping",
    )
    class_path: str = Field(..., description="Fully qualified Python class path")
    template_cmb: Literal[
        "none", "subtracted_at_reference", "subtracted_per_frequency"
    ] = Field(
        default="none",
        description=(
            "Whether pygdsm removed the CMB (T0 = 2.725 K) from the template: "
            "not at all, once from the reference map before scaling it "
            "(``template_cmb_frequency_hz``), or from each generated map."
        ),
    )
    template_cmb_frequency_hz: float | None = Field(
        default=None,
        description="Frequency of the map pygdsm removed the CMB from (Hz).",
    )
    freq_range: tuple[float, float] = Field(
        ..., description="Valid frequency range in Hz (min, max)"
    )
    init_kwargs: dict[str, object] = Field(
        default_factory=dict, description="Constructor keyword arguments"
    )
    native_resolution_arcmin: float | None = Field(
        default=None,
        description=(
            "Native angular resolution (arcmin, FWHM) of the underlying template "
            "under the model's own ``init_kwargs`` — used as the lower bound of "
            "``SkyProvenance.angular_resolution_rad``."
        ),
    )
    basemap_resolution_arcmin: dict[str, float] = Field(
        default_factory=dict,
        description=(
            "Native resolution (arcmin) per ``basemap``, for a model that "
            "offers several (GSM2008); empty otherwise"
        ),
    )
    high_frequency_resolution: tuple[float, float] | None = Field(
        default=None,
        description=(
            "(frequency in Hz, resolution in arcmin) above which the model is "
            "finer than ``native_resolution_arcmin`` (GSM2016), or None"
        ),
    )
    default_monopole_convention: MonopoleConvention = Field(
        default=MonopoleConvention.ABSOLUTE_NO_CMB,
        description=(
            "Monopole convention of the model when ``include_cmb=False``. "
            "Loader switches to ABSOLUTE_WITH_CMB if the user passes include_cmb=True."
        ),
    )
    source_subtracted_above_jy: float | None = Field(
        default=None,
        description=(
            "Flux-density cut (Jy) above which discrete sources were removed "
            "from the diffuse template at construction time (None = not source-subtracted)."
        ),
    )
    source_subtraction_freq_hz: float | None = Field(
        default=None,
        description=(
            "Reference frequency (Hz) at which ``source_subtracted_above_jy`` was evaluated."
        ),
    )

    @model_validator(mode="after")
    def _validate_resolutions(self) -> DiffuseModelEntry:
        if self.basemap_resolution_arcmin:
            basemap = self.init_kwargs.get("basemap")
            own = self.basemap_resolution_arcmin.get(str(basemap))
            if own is None or own != self.native_resolution_arcmin:
                raise ValueError(
                    f"DiffuseModelEntry({self.class_path}): native_resolution_arcmin "
                    f"{self.native_resolution_arcmin} is not the resolution of "
                    f"its own basemap {basemap!r} ({own})"
                )
        return self

    def resolve_native_resolution_arcmin(
        self, *, basemap: str | None = None, max_frequency_hz: float | None = None
    ) -> float | None:
        """Finest native resolution (arcmin, FWHM) of a load of this model.

        ``basemap`` is the load's basemap (``None``: the model's own) and
        ``max_frequency_hz`` its highest frequency, which decides whether the
        model's finer high-frequency templates enter. A basemap the model
        does not list raises.
        """
        resolution = self.native_resolution_arcmin
        if basemap is not None:
            if basemap not in self.basemap_resolution_arcmin:
                raise ValueError(
                    f"{self.class_path}: no resolution for basemap {basemap!r}; "
                    f"known: {sorted(self.basemap_resolution_arcmin)}"
                )
            resolution = self.basemap_resolution_arcmin[basemap]
        if (
            self.high_frequency_resolution is not None
            and max_frequency_hz is not None
            and max_frequency_hz > self.high_frequency_resolution[0]
        ):
            resolution = self.high_frequency_resolution[1]
        return resolution


class CatalogFluxColumn(BaseModel):
    """One flux-density column of a catalogue, for one ``flux_quantity``.

    ``column`` is read in ``unit``. An integrated column may name a
    ``fallback_column`` (same unit) that a row's integrated flux is taken from
    where ``column`` is blank: GLEAM's fitted 200 MHz flux ``Fintfit200`` is
    missing where the spectral fit failed, and those rows have the wideband
    image's ``Fintwide``. The two are different normalisations in one sky, so
    a load reports how many rows used the fallback. ``faintest`` is the
    smallest positive value the catalogue lists in ``column`` (in ``unit``,
    measured on the CfA mirror, 2026-12-03; None where not measured), the
    survey's depth as a flux-limit error message names it; some catalogues
    also list zero or negative fluxes.
    """

    model_config = {"frozen": True}

    column: str = Field(..., min_length=1, description="Flux column name")
    unit: str = Field(..., description="Unit of the column ('Jy', 'mJy', ...)")
    integer: bool = Field(
        default=False,
        description=(
            "True when the server serves the column as integers (WENSS, int32 "
            "mJy). VizieR rejects a constraint with a fraction on such a column "
            "(``Unrecognisable token``), so the loader sends the flux cut as an "
            "integer; a load raises if the served type is not the declared one."
        ),
    )
    fallback_column: str | None = Field(
        default=None,
        min_length=1,
        description=(
            "Column (same unit) a row's flux is read from where ``column`` is "
            "blank; integrated columns only"
        ),
    )
    faintest: float | None = Field(
        default=None,
        allow_inf_nan=False,
        description=(
            "Smallest positive value the catalogue lists in ``column``, in ``unit``"
        ),
    )
    description: str = Field(
        ..., min_length=1, description="What the column holds, with its source"
    )

    @model_validator(mode="after")
    def _validate_unit(self) -> CatalogFluxColumn:
        _check_flux_unit(self.unit, f"CatalogFluxColumn({self.column!r})")
        if self.fallback_column == self.column:
            raise ValueError(
                f"CatalogFluxColumn({self.column!r}): fallback_column repeats column"
            )
        return self

    @property
    def decimal_exponent(self) -> int:
        """Power of ten that converts the column's unit to Jy (or Jy/beam)."""
        return _FLUX_UNIT_DECIMAL_EXPONENT[self.unit]

    @property
    def conversion_factor(self) -> float:
        """Nearest double to the factor that converts the column's unit to Jy."""
        return float(f"1e{self.decimal_exponent}")

    @property
    def columns(self) -> tuple[str, ...]:
        """The column and, when set, its fallback column."""
        if self.fallback_column is None:
            return (self.column,)
        return (self.column, self.fallback_column)


def _first_sentence(text: str) -> str:
    """The first sentence of a description, for a short error message."""
    head, _, _ = text.partition(". ")
    return head.rstrip(".")


def _check_fluxes(fluxes: dict[str, CatalogFluxColumn], where: str) -> None:
    """Refuse a flux map without a column or with a key other than a quantity."""
    if not fluxes:
        raise ValueError(f"{where}: fluxes needs at least one flux quantity")
    unknown = sorted(set(fluxes) - set(FLUX_QUANTITIES))
    if unknown:
        raise ValueError(
            f"{where}: fluxes keys must be among {FLUX_QUANTITIES}, got {unknown}"
        )
    peak = fluxes.get("peak")
    if peak is not None and peak.fallback_column is not None:
        raise ValueError(f"{where}: a peak column takes no fallback_column")


def resolve_flux_column(
    fluxes: dict[str, CatalogFluxColumn], flux_quantity: object, *, catalog: str
) -> CatalogFluxColumn:
    """The column of ``flux_quantity`` in ``fluxes``; raises naming what exists.

    ``flux_quantity`` is required, with no default: ``None`` raises, naming the
    quantities the catalogue offers.
    """
    offered = [q for q in FLUX_QUANTITIES if q in fluxes]
    if flux_quantity is None:
        raise ValueError(
            f"{catalog}: flux_quantity is required, with no default: give "
            f"{' or '.join(repr(q) for q in offered)} ("
            + "; ".join(f"{q}: {fluxes[q].column}" for q in offered)
            + ")"
        )
    if flux_quantity not in FLUX_QUANTITIES:
        raise ValueError(
            f"{catalog}: flux_quantity must be 'integrated' or 'peak', got "
            f"{flux_quantity!r}"
        )
    column = fluxes.get(str(flux_quantity))
    if column is None:
        raise ValueError(
            f"{catalog}: the catalogue has no {flux_quantity} flux column; it "
            f"publishes {' and '.join(offered)} flux only ("
            + ", ".join(fluxes[q].column for q in offered)
            + ")"
        )
    return column


class DuplicatePartnerRule(BaseModel):
    """How a catalogue marks the two entries of a component it lists twice,
    for the stated option of loading the non-preferred entry instead.

    A row whose ``flag_column`` is ``preferred_value`` is the authors'
    preferred entry of a duplicated component, one with ``other_value`` the
    other entry; the two lie within ``radius_arcsec`` of each other. With the
    option on, a load takes the other entry where the preferred one is an
    empty island (``empty_column`` = ``empty_value``) or fails the row
    selection and the other entry would pass it.
    """

    model_config = {"frozen": True}

    flag_column: str = Field(..., min_length=1)
    preferred_value: int
    other_value: int
    radius_arcsec: float = Field(..., gt=0.0, allow_inf_nan=False)
    empty_column: str = Field(..., min_length=1)
    empty_value: str = Field(..., min_length=1)
    description: str = Field(..., min_length=1)


class OuterFluxReport(BaseModel):
    """What a load reports about rows far from their pointing centre.

    A load of the catalogue reports how many loaded rows, and how much of
    their flux, have ``column`` above ``max_value`` (in ``unit``), and states
    ``statement``; the report is logged and recorded in provenance ``notes``.
    """

    model_config = {"frozen": True}

    column: str = Field(..., min_length=1)
    max_value: float = Field(..., gt=0.0, allow_inf_nan=False)
    unit: str = Field(..., min_length=1)
    statement: str = Field(..., min_length=1)


#: ``source_sizes``: load each row's intrinsic (beam-deconvolved) Gaussian
#: size, or load every row as a point.
SOURCE_SIZES = ("intrinsic", "none")
#: ``size_upper_limits``: how an axis the catalogue gives only as an upper
#: limit loads: as 0, as half the limit, or as the limit.
SIZE_UPPER_LIMIT_RULES = ("zero", "half", "limit")
#: ``resolved_test``: how a row of a catalogue whose sizes include the beam is
#: judged resolved (and so deconvolved) or unresolved (and so a point).
RESOLVED_TESTS = ("size_errors", "flux_ratio")

#: ``position_frame``: the celestial frame a load reads a catalogue's J2000
#: positions in (``fk4`` is the one reading of a B1950 table).
POSITION_FRAMES = ("fk5", "icrs", "fk4")

#: Latitude of the GMRT in degrees (19 deg 05' 47.5"), the declination that
#: divides the TGSS ADR1 circular mosaic beam from its elongated one.
GMRT_LATITUDE_DEG = 19.0 + 5.0 / 60.0 + 47.5 / 3600.0


class BeamConvolvedSizes(BaseModel):
    """How a catalogue whose fitted sizes include the restoring beam is
    deconvolved (TGSS ADR1).

    North of ``min_dec_deg`` the beam is a circle of FWHM ``beam_arcsec``, so a
    resolved row's intrinsic axes are ``sqrt(fitted**2 - beam_arcsec**2)``
    (0 where the fitted axis is not above the beam) at the fitted position
    angle. South of it the catalogue's mosaic beam is elongated by a factor
    set by each mosaic centre's declination; the table names each row's
    mosaic (``Mosaic``) but not where its centre lies. That beam is never
    smaller than the circle, so a row judged unresolved against the circle
    is a point there too; a load that would deconvolve a row there is
    refused.

    A row is judged resolved by one of two stated tests (``resolved_test``):

    - ``size_errors``: the fitted major axis exceeds the beam by more than a
      stated multiple (``resolved_error_multiple``) of its error
      ``major_error_col``.
    - ``flux_ratio``: the survey paper's test, ``total / peak > ratio_centre
      + 2 sigma`` with ``sigma**2 = ratio_floor**2 + (snr_coefficient *
      SNR**snr_exponent)**2`` and ``SNR = peak / noise``.
    """

    model_config = {"frozen": True}

    beam_arcsec: float = Field(..., gt=0.0, allow_inf_nan=False)
    min_dec_deg: float = Field(..., ge=-90.0, le=90.0)
    major_error_col: str = Field(..., min_length=1)
    total_col: str = Field(..., min_length=1)
    peak_col: str = Field(..., min_length=1)
    noise_col: str = Field(..., min_length=1)
    ratio_centre: float = Field(..., gt=0.0, allow_inf_nan=False)
    ratio_floor: float = Field(..., gt=0.0, allow_inf_nan=False)
    snr_coefficient: float = Field(..., gt=0.0, allow_inf_nan=False)
    snr_exponent: float = Field(..., allow_inf_nan=False)
    description: str = Field(..., min_length=1)


class CatalogSizes(BaseModel):
    """A catalogue's Gaussian size columns, and what they mean.

    ``major_col`` / ``minor_col`` are FWHM in arcsec and ``pa_col`` the major
    axis position angle in degrees. With ``beam_convolved`` None the columns
    are already intrinsic (deconvolved by the catalogue). ``major_limit_col``
    and ``minor_limit_col`` (given together) are flag columns marking an axis
    the catalogue gives only as an upper limit (``<``).
    """

    model_config = {"frozen": True}

    major_col: str = Field(..., min_length=1)
    minor_col: str = Field(..., min_length=1)
    pa_col: str = Field(..., min_length=1)
    major_limit_col: str | None = None
    minor_limit_col: str | None = None
    beam_convolved: BeamConvolvedSizes | None = None
    description: str = Field(..., min_length=1)

    @model_validator(mode="after")
    def _check_limits(self) -> CatalogSizes:
        if (self.major_limit_col is None) != (self.minor_limit_col is None):
            raise ValueError(
                "CatalogSizes: major_limit_col and minor_limit_col are given "
                "together or not at all"
            )
        if self.beam_convolved is not None and self.major_limit_col is not None:
            raise ValueError(
                "CatalogSizes: beam-convolved sizes with upper-limit flags are "
                "not supported"
            )
        return self

    @property
    def has_upper_limits(self) -> bool:
        """Whether the catalogue flags axes that are only upper limits."""
        return self.major_limit_col is not None


#: ``linear_polarization``: load the published linear polarization as Stokes Q
#: and U, or load every row unpolarized.
LINEAR_POLARIZATION = ("catalogue", "none")


class CatalogPolarization(BaseModel):
    """A catalogue's linear polarization columns.

    ``flux_col`` is the linearly polarized flux density (in ``unit``) and
    ``angle_col`` the position angle of the electric vector in degrees, from
    the catalogue frame's north through east. A row without a detection has a
    zero or negative flux density (its noise bias is subtracted) and a blank
    angle.
    """

    model_config = {"frozen": True}

    flux_col: str = Field(..., min_length=1)
    unit: str = Field(..., description="Unit of the flux column ('mJy', ...)")
    angle_col: str = Field(..., min_length=1)
    description: str = Field(..., min_length=1)

    @model_validator(mode="after")
    def _validate_unit(self) -> CatalogPolarization:
        _check_flux_unit(self.unit, f"CatalogPolarization({self.flux_col!r})")
        return self

    @property
    def columns(self) -> tuple[str, str]:
        """The polarized flux and angle columns."""
        return (self.flux_col, self.angle_col)

    @property
    def decimal_exponent(self) -> int:
        """Power of ten that converts the flux column's unit to Jy."""
        return _FLUX_UNIT_DECIMAL_EXPONENT[self.unit]


#: ``spectral_index``: the catalogue's published index, one stated index
#: for every row, or the published index where it passes stated criteria.
SPECTRAL_INDEX_POLICIES = ("catalogue", "fixed", "screened")

#: The stated criteria of ``spectral_index: screened``.
SCREENING_CRITERIA = (
    "max_spectral_index_error",
    "min_signal_to_noise",
    "max_pointing_distance_arcmin",
)


class IndexScreening(BaseModel):
    """The columns ``spectral_index: screened`` reads (MALS DR2).

    A row's catalogue index is kept only if it passes every stated criterion:
    its error (the index's ``error_col``) at most ``max_spectral_index_error``,
    ``peak_col / noise_col`` (the catalogue's signal-to-noise) at least
    ``min_signal_to_noise``, and ``distance_col`` (arcmin from the pointing
    centre) at most ``max_pointing_distance_arcmin``. Otherwise
    ``fallback_col`` is used where it is present, its error
    ``fallback_error_col`` is not ``failed_fit_error`` (the catalogue's flag
    for a failed fit) and, under an error criterion, within it.
    """

    model_config = {"frozen": True}

    peak_col: str = Field(..., min_length=1)
    noise_col: str = Field(..., min_length=1)
    distance_col: str = Field(..., min_length=1)
    fallback_col: str = Field(..., min_length=1)
    fallback_error_col: str = Field(..., min_length=1)
    failed_fit_error: float = Field(..., allow_inf_nan=False)
    description: str = Field(..., min_length=1)


class CatalogSpectralIndex(BaseModel):
    """A catalogue's published spectral index column, its error column, and
    the columns that screen it (or None)."""

    model_config = {"frozen": True}

    column: str = Field(..., min_length=1)
    error_col: str | None = None
    screening: IndexScreening | None = None
    description: str = Field(..., min_length=1)


def index_config_fields(index: CatalogSpectralIndex | None) -> dict[str, str]:
    """The spectral-index config fields of a catalogue whose published index
    is ``index``: ``spectral_index`` and ``fixed_spectral_index`` on every
    catalogue, ``missing_spectral_index`` where it publishes an index, and
    the screening criteria where it can be screened."""
    names = ["spectral_index", "fixed_spectral_index"]
    if index is not None:
        names.append("missing_spectral_index")
        if index.screening is not None:
            names.extend(SCREENING_CRITERIA)
    return {name: name for name in names}


def _with_index_fields(data: object, index_key: str = "spectral_index") -> object:
    """Entry data whose ``config_fields`` also name the spectral-index fields
    its published index implies (every catalogue states a policy)."""
    if not isinstance(data, dict):
        return data
    raw: dict[str, object] = dict(cast("dict[str, object]", data))
    index = raw.get(index_key)
    fields = raw.get("config_fields")
    if fields is None:
        return raw
    assert isinstance(fields, dict)
    merged: dict[str, str] = dict(cast("dict[str, str]", fields))
    merged.update(
        index_config_fields(index if isinstance(index, CatalogSpectralIndex) else None)
    )
    raw["config_fields"] = merged
    return raw


_SIZE_CONFIG_FIELDS = (
    "source_sizes",
    "size_upper_limits",
    "limit_sizes_with_angle",
    "resolved_test",
    "resolved_error_multiple",
)


def size_config_fields(sizes: CatalogSizes | None) -> dict[str, str]:
    """The config fields a catalogue with ``sizes`` exposes: ``source_sizes``
    on any catalogue with size columns, ``size_upper_limits`` and
    ``limit_sizes_with_angle`` where axes may be upper limits, and
    ``resolved_test`` / ``resolved_error_multiple`` where the sizes include the
    beam."""
    if sizes is None:
        return {}
    names = ["source_sizes"]
    if sizes.has_upper_limits:
        names.extend(["size_upper_limits", "limit_sizes_with_angle"])
    if sizes.beam_convolved is not None:
        names.extend(["resolved_test", "resolved_error_multiple"])
    return {name: name for name in names}


#: ``flagged_pointings``: load the rows of the pointings the catalogue's
#: authors flag, or drop them.
FLAGGED_POINTING_RULES = ("include", "exclude")


class FlaggedImage(BaseModel):
    """An image (pointing) the catalogue's authors flag, the row selections
    (spectral windows) the flag concerns, and why."""

    model_config = {"frozen": True}

    name: str = Field(..., min_length=1)
    flag: str = Field(..., min_length=1)
    selections: tuple[str, ...] = Field(..., min_length=1)
    reason: str = Field(..., min_length=1)


class VizierRowRule(BaseModel):
    """Keep a VizieR row only when one column has an allowed value.

    The column is either an integer flag column (``keep_values`` integers,
    e.g. VLASS ``DupFlag``), a text column (exactly one ``keep_values``
    string, e.g. the MALS DR1 spectral-window column ``SPW/WB``, or one
    ``exclude_value`` string whose rows are dropped, e.g. the WENSS source
    type ``flg1``), or a number column with an upper bound (``max_value``,
    e.g. the MALS DR2 distance from the pointing centre ``DistPtg``). A rule
    gives exactly one of ``keep_values``, ``exclude_value`` and
    ``max_value``.

    The loader sends the rule to VizieR as a column constraint, so
    ``max_rows`` counts rows that already satisfy it. It also applies the rule
    to the rows it receives, so a server that ignores the constraint cannot
    let a rejected row through. A row whose value is masked (or, for a
    ``max_value`` rule, not finite) fails the rule.

    A text rule keeps exactly one value: VizieR answers ``=LSPW_2`` with the
    rows whose text is exactly ``LSPW_2``, but the list forms ``=A,B`` and
    ``A|B`` select nothing on a text column (checked on the IDIA mirror,
    2026-11-20), so a list of text values could not be sent to the server.
    VizieR answers ``<=66.0`` on a number column with the rows at most 66.0
    (checked on the IDIA mirror, 2026-11-21). It answers ``!=C`` on a text
    column with the rows whose text is not exactly ``C`` (checked on the
    IDIA and CfA mirrors, 2026-11-25), which is how a text rule keeps
    several values: by dropping the one it rejects.
    """

    model_config = {"frozen": True}

    column: str = Field(
        ..., min_length=1, description="Flag, text or number column name"
    )
    keep_values: tuple[int, ...] | tuple[str, ...] = Field(
        default=(),
        description=(
            "Values whose rows are kept: sorted, distinct integers, or one "
            "string (empty for a ``max_value`` or ``exclude_value`` rule)"
        ),
    )
    max_value: float | None = Field(
        default=None,
        allow_inf_nan=False,
        description="Largest value of a kept row (None for a ``keep_values`` rule)",
    )
    exclude_value: str | None = Field(
        default=None,
        min_length=1,
        description=(
            "Text value whose rows are dropped; every other value is kept "
            "(None unless the rule is an exclusion rule)"
        ),
    )
    allowed_values: tuple[str, ...] = Field(
        default=(),
        description=(
            "Every value the catalogue documents for an exclusion rule's "
            "column, ``exclude_value`` among them (required with "
            "``exclude_value``, empty otherwise): a returned row with any other "
            "value, blank or masked, raises instead of being kept"
        ),
    )
    description: str = Field(
        ..., min_length=1, description="What the rule keeps, with its source"
    )

    @model_validator(mode="after")
    def _validate_keep_values(self) -> VizierRowRule:
        values = self.keep_values
        given = [
            name
            for name, present in (
                ("keep_values", bool(values)),
                ("max_value", self.max_value is not None),
                ("exclude_value", self.exclude_value is not None),
            )
            if present
        ]
        if len(given) > 1:
            raise ValueError(
                f"VizierRowRule({self.column!r}): give one of keep_values, "
                f"max_value and exclude_value, not both {given[0]} and {given[1]}"
            )
        if self.exclude_value is not None:
            allowed = self.allowed_values
            if (
                self.exclude_value not in allowed
                or len(set(allowed)) != len(allowed)
                or not all(allowed)
            ):
                raise ValueError(
                    f"VizierRowRule({self.column!r}): an exclusion rule needs "
                    "allowed_values, the column's distinct non-empty documented "
                    f"values including {self.exclude_value!r}, got {allowed!r}"
                )
            return self
        if self.allowed_values:
            raise ValueError(
                f"VizierRowRule({self.column!r}): allowed_values goes with "
                "exclude_value only"
            )
        if self.max_value is not None:
            return self
        if not values:
            raise ValueError(
                f"VizierRowRule({self.column!r}): keep_values is empty and "
                "max_value and exclude_value are None"
            )
        text = [value for value in values if isinstance(value, str)]
        if text:
            if len(values) != 1 or not text[0]:
                raise ValueError(
                    f"VizierRowRule({self.column!r}): a text rule keeps exactly "
                    f"one non-empty value, got {values!r}"
                )
            return self
        integers = [value for value in values if isinstance(value, int)]
        if integers != sorted(set(integers)):
            raise ValueError(
                f"VizierRowRule({self.column!r}): keep_values must be sorted "
                f"and distinct, got {values!r}"
            )
        return self

    @property
    def vizier_constraint(self) -> str:
        """The VizieR column constraint: ``"=0,1"`` (integers), ``"=LSPW_2"``
        (text), ``"!=C"`` (text exclusion) or ``"<=66.0"`` (upper bound)."""
        if self.max_value is not None:
            return f"<={self.max_value!r}"
        if self.exclude_value is not None:
            return f"!={self.exclude_value}"
        return "=" + ",".join(str(value) for value in self.keep_values)


_J2000_NAME = re.compile(r"J(\d{2})(\d{2})(\d{2}\.\d+)([+-])(\d{2})(\d{2})(\d{2}\.\d+)")


def j2000_name_position_deg(name: str) -> tuple[float, float]:
    """(RA, Dec) in degrees encoded by a ``JHHMMSS.ss+DDMMSS.s`` name.

    Raises ``ValueError`` for a name that does not have that form.
    """
    match = _J2000_NAME.fullmatch(name)
    if match is None:
        raise ValueError(f"{name!r} is not a JHHMMSS.ss+DDMMSS.s position name")
    hours, minutes, seconds, sign, degrees, arcmin, arcsec = match.groups()
    ra_deg = 15.0 * (int(hours) + int(minutes) / 60.0 + float(seconds) / 3600.0)
    dec_deg = int(degrees) + int(arcmin) / 60.0 + float(arcsec) / 3600.0
    return ra_deg, -dec_deg if sign == "-" else dec_deg


class VizierRepeatDetections(BaseModel):
    """How a catalog that lists a source once per image keeps one image of it.

    Some survey catalogues are the concatenation of per-image source lists, so
    emission in the overlap of two images is listed once per image, with no
    column that links the rows (MALS DR1: one row per pointing in which the
    source was detected). Each row has a match radius: ``radius_arcsec``, or,
    for a row whose ``extended_col`` value is one of ``extended_values`` (an
    extended source), the larger of that and ``size_fraction`` times its
    ``size_col`` value. Two rows from different images (different
    ``image_col`` values) whose separation is within the larger of their two
    radii are detections of the same emission. Rows linked this way, directly
    or through other rows, form one group, and the loader keeps, of each
    group, only the rows from the image of the row with the smallest
    ``preferred_min_col`` value (for MALS DR1, the detection nearest its own
    pointing centre), breaking a tie by the image name that sorts first. Rows
    of one image are never linked to each other: the catalogue lists them as
    separate sources, and if a group holds several rows of the kept image all
    of them are kept.

    With ``image_centres`` (every image's name, which encodes its centre as
    ``JHHMMSS.ss+DDMMSS.s``) and a footprint, each piece of sky is also taken
    from one image: a row kept by the groups above is dropped when another
    image covers its position and has its centre nearer to it than the row's
    own image has, unless that image has a row in the row's group (which
    already chose between them). Positions are placed in each image's
    orthographic (SIN) projection about its centre, axes along RA (east) and
    Dec (north), on the near hemisphere. The footprint is either the square of
    half side ``image_half_side_arcsec`` (MALS DR2) or the ellipse of semi-axes
    ``image_semi_axes_arcsec`` (east, north; MALS DR1, whose images end where
    the primary-beam correction stops). This removes what no match radius
    can: an image far from its centre lists one source as several rows tens
    of arcseconds from where a nearer image lists it.

    With ``image_noise`` (one value per image, in ``image_centres`` order) and
    ``claim_noise_ratio``, an image claims a row only if its noise is at most
    ``claim_noise_ratio`` times the noise of the row's own image: a much
    noisier image lists little of the sky it covers, and would otherwise
    remove the quieter image's sources there.
    """

    model_config = {"frozen": True}

    image_col: str = Field(
        ..., min_length=1, description="Column naming the image a row was found in"
    )
    radius_arcsec: float = Field(
        ...,
        gt=0.0,
        description="Match radius of every row (arcsec)",
    )
    preferred_min_col: str = Field(
        ...,
        min_length=1,
        description="Column whose smallest value in a group picks the image kept",
    )
    extended_col: str | None = Field(
        default=None,
        description="Column that marks an extended source (None: no size rule)",
    )
    extended_values: tuple[str, ...] = Field(
        default=(),
        description="``extended_col`` values of an extended source",
    )
    size_col: str | None = Field(
        default=None,
        description="Column with an extended source's size (arcsec)",
    )
    size_fraction: float | None = Field(
        default=None,
        gt=0.0,
        description="Fraction of ``size_col`` that is an extended row's match radius",
    )
    image_centres: tuple[str, ...] = Field(
        default=(),
        description=(
            "Every image's name, each a JHHMMSS.ss+DDMMSS.s centre (empty: no "
            "coverage rule)"
        ),
    )
    image_half_side_arcsec: float | None = Field(
        default=None,
        gt=0.0,
        description="Half side of each image's square footprint (arcsec)",
    )
    image_semi_axes_arcsec: tuple[float, float] | None = Field(
        default=None,
        description=(
            "East and north semi-axes of each image's elliptical footprint (arcsec)"
        ),
    )
    image_noise: tuple[float, ...] = Field(
        default=(),
        description=(
            "Noise of each image, in ``image_centres`` order (empty: every "
            "image may claim)"
        ),
    )
    claim_noise_ratio: float | None = Field(
        default=None,
        gt=0.0,
        allow_inf_nan=False,
        description=(
            "Largest ratio of a claiming image's noise to the row's own image's noise"
        ),
    )
    winner_noise_ratio: float | None = Field(
        default=None,
        gt=0.0,
        allow_inf_nan=False,
        description=(
            "With ``image_noise``: before a repeat group keeps the image of its "
            "nearest-centre detection, an image whose noise exceeds this ratio "
            "times the quietest member image's noise is dropped from the "
            "choice. None: the nearest-centre detection alone decides"
        ),
    )
    description: str = Field(
        ...,
        min_length=1,
        description="Why these rows are repeats and why this one is kept, with sources",
    )

    @model_validator(mode="after")
    def _validate_coverage_rule(self) -> VizierRepeatDetections:
        if self.winner_noise_ratio is not None and not self.image_noise:
            raise ValueError(
                "VizierRepeatDetections: winner_noise_ratio needs image_noise"
            )
        footprints = [
            footprint
            for footprint in (self.image_half_side_arcsec, self.image_semi_axes_arcsec)
            if footprint is not None
        ]
        if len(footprints) > 1:
            raise ValueError(
                "VizierRepeatDetections: give image_half_side_arcsec or "
                "image_semi_axes_arcsec, not both"
            )
        if bool(self.image_centres) != bool(footprints):
            raise ValueError(
                "VizierRepeatDetections: image_centres and a footprint "
                "(image_half_side_arcsec or image_semi_axes_arcsec) are given "
                "together or not at all"
            )
        if self.image_semi_axes_arcsec is not None and not all(
            math.isfinite(axis) and axis > 0.0 for axis in self.image_semi_axes_arcsec
        ):
            raise ValueError(
                "VizierRepeatDetections: image_semi_axes_arcsec must be finite "
                f"and positive, got {self.image_semi_axes_arcsec}"
            )
        if len(set(self.image_centres)) != len(self.image_centres):
            raise ValueError("VizierRepeatDetections: image_centres repeat a name")
        for name in self.image_centres:
            _ = j2000_name_position_deg(name)
        if bool(self.image_noise) != (self.claim_noise_ratio is not None):
            raise ValueError(
                "VizierRepeatDetections: image_noise and claim_noise_ratio are "
                "given together or not at all"
            )
        if self.image_noise:
            if len(self.image_noise) != len(self.image_centres):
                raise ValueError(
                    "VizierRepeatDetections: image_noise needs one value per "
                    f"image_centres name ({len(self.image_centres)}), got "
                    f"{len(self.image_noise)}"
                )
            if not all(math.isfinite(v) and v > 0.0 for v in self.image_noise):
                raise ValueError(
                    "VizierRepeatDetections: image_noise values must be finite "
                    "and positive"
                )
        return self

    @model_validator(mode="after")
    def _validate_size_rule(self) -> VizierRepeatDetections:
        parts = (self.extended_col, self.size_col, self.size_fraction)
        named = [part is not None for part in parts]
        if any(named) and not (all(named) and self.extended_values):
            raise ValueError(
                "VizierRepeatDetections: extended_col, extended_values, size_col "
                "and size_fraction are given together or not at all"
            )
        if not any(named) and self.extended_values:
            raise ValueError(
                "VizierRepeatDetections: extended_values needs extended_col"
            )
        return self


class VizierSurveyPart(BaseModel):
    """One separately observed part of a survey whose catalogue joins several.

    A row belongs to the part whose ``prefix`` starts its value in the
    catalog's part column (:attr:`VizierSurveyParts.column`). The part's
    rows were measured at ``freq_mhz``. Where two parts cover the same sky,
    ``superseded_rows`` names the rows of this part whose sources another part
    lists too; they are not loaded unless the row selection keeps both
    (:attr:`VizierRowSelection.keep_part_overlap`). Each is ``(RA, Dec,
    flux)``: the row's right ascension in units of 0.01 s of time and
    declination in units of 0.1 arcsec, as VizieR prints them (``hh mm
    ss.ss``, ``+dd mm ss.s``), and its flux as an integer in the unit of the
    parts' ``key_flux_column``. The list is packaged rather than worked out from the rows a
    load fetches, so the rows a region loads do not depend on what lies
    just outside it.
    """

    model_config = {"frozen": True}

    name: str = Field(..., min_length=1, description="Short name of the part")
    prefix: str = Field(
        ..., min_length=1, description="Start of the part column's value"
    )
    freq_mhz: float = Field(
        ...,
        gt=0.0,
        allow_inf_nan=False,
        description="Frequency (MHz) at which the part's fluxes were measured",
    )
    superseded_rows: tuple[tuple[int, int, int], ...] = Field(
        default=(),
        description=(
            "Rows of this part whose sources another part lists too, as (RA in "
            "0.01 s of time, Dec in 0.1 arcsec, flux in key_flux_column units)"
        ),
    )

    @model_validator(mode="after")
    def _validate_superseded_rows(self) -> VizierSurveyPart:
        if len(set(self.superseded_rows)) != len(self.superseded_rows):
            raise ValueError(
                f"VizierSurveyPart({self.name!r}): superseded_rows repeat a row"
            )
        return self


class VizierSurveyParts(BaseModel):
    """How a catalogue that joins separately observed survey parts is read.

    Each row's part is read from ``column`` (e.g. the WENSS ``Frame``, whose
    value starts ``WNH`` in the main part and ``WNP`` in the polar part), and
    the row's ``ref_freq`` is that part's frequency; a row whose value starts
    with no part's prefix raises. Where the parts overlap, a source that two
    parts list loads from one: each part's ``superseded_rows``
    (:class:`VizierSurveyPart`) are dropped, unless the row selection keeps
    both (:attr:`VizierRowSelection.keep_part_overlap`). They are dropped
    from the rows VizieR returns, not sent to it.
    """

    model_config = {"frozen": True}

    column: str = Field(
        ..., min_length=1, description="Column whose value names a row's part"
    )
    key_flux_column: str = Field(
        ...,
        min_length=1,
        description=(
            "Integer flux column whose value, with the row's printed position, "
            "names a row in ``superseded_rows`` (whatever flux_quantity a load "
            "uses)"
        ),
    )
    parts: tuple[VizierSurveyPart, ...] = Field(
        ..., min_length=2, description="The survey parts the catalogue joins"
    )
    description: str = Field(
        ...,
        min_length=1,
        description="The parts, their frequencies and overlap rule, with sources",
    )

    @model_validator(mode="after")
    def _validate_parts(self) -> VizierSurveyParts:
        names = [part.name for part in self.parts]
        if len(set(names)) != len(names):
            raise ValueError(f"VizierSurveyParts: part names repeat: {names}")
        prefixes = [part.prefix for part in self.parts]
        for i, first in enumerate(prefixes):
            for j, second in enumerate(prefixes):
                if i != j and second.startswith(first):
                    raise ValueError(
                        "VizierSurveyParts: a part prefix starts another "
                        f"part's prefix ({first!r}, {second!r}), so a row "
                        "could belong to both"
                    )
        return self


class VizierRowSelection(BaseModel):
    """A named, documented set of row rules a user can select for a catalog."""

    model_config = {"frozen": True}

    description: str = Field(
        ..., min_length=1, description="What the selection keeps, with its source"
    )
    rules: tuple[VizierRowRule, ...] = Field(
        default=(), description="Rules applied on top of the required rules"
    )
    freq_mhz: float | None = Field(
        default=None,
        gt=0.0,
        description=(
            "Nominal frequency in MHz of the rows this selection keeps, when it "
            "is not the catalog's ``freq_mhz`` (e.g. one spectral window of a "
            "catalogue that lists several). It is the frequency of the flux "
            "limit, of the loaded model's ``reference_frequency`` and of its "
            "provenance flux-completeness band. Each row's own ``ref_freq`` "
            "comes from the catalog's ``freq_col`` when it has one."
        ),
    )
    repeat_detections: VizierRepeatDetections | None = Field(
        default=None,
        description=(
            "How to keep one detection of the rows this selection keeps, when "
            "it is not the catalog's ``repeat_detections`` (e.g. one spectral "
            "window of a catalogue whose windows have different image "
            "footprints and noise)."
        ),
    )
    partner_rules: tuple[VizierRowRule, ...] | None = Field(
        default=None,
        description=(
            "The rules a non-preferred duplicate entry must pass to stand in "
            "for its preferred entry under ``load_duplicate_partners``, where "
            "the selection's own rules cannot apply to it (VLASS MainSample "
            "requires DupFlag < 2); None: the selection's own rules"
        ),
    )
    keep_part_overlap: bool = Field(
        default=False,
        description=(
            "True loads the rows of every survey part, including the "
            "``superseded_rows`` whose sources another part lists too; False "
            "loads such a source from one part only."
        ),
    )
    footprint_asset: str | None = Field(
        default=None,
        description=(
            "Packaged NPZ footprint asset of the sky these rows cover, when it "
            "differs between selections (MALS DR1's two spectral windows); "
            "None: the catalog's ``footprint_asset``."
        ),
    )
    footprint_hpx_sha256: str | None = Field(
        default=None,
        description=(
            "SHA-256 of ``footprint_asset``'s pixel list, as for the catalog's "
            "``footprint_hpx_sha256``."
        ),
    )


class VizierCatalogEntry(_CatalogBase):
    """Metadata for a VizieR point-source catalog."""

    model_config = {"frozen": True}

    vizier_id: str = Field(
        ..., description="VizieR catalog identifier (e.g. 'VIII/97')"
    )
    vizier_table: str = Field(
        ...,
        min_length=1,
        description=(
            "Full VizieR identifier of the one table the loader reads, exactly "
            "as VizieR names it in its answers (e.g. 'J/ApJS/255/30/comp'). "
            "Only this table is requested, and only a table of this name is read."
        ),
    )
    description: str = Field(
        ..., description="Short catalog description (1-2 sentences)"
    )
    reference_url: str = Field(default="", description="ADS or documentation URL")
    loader_name: str = Field(
        default="custom", description="Canonical registry loader name"
    )
    alias: str | None = Field(
        default=None, description="Registry alias for this catalog entry"
    )
    alias_defaults: dict[str, object] = Field(
        default_factory=dict, description="Registry defaults bound to the alias"
    )
    network_services: tuple[str, ...] = Field(
        default=("vizier",),
        description="Network services required by this catalog loader",
    )
    config_fields: dict[str, str] = Field(
        default_factory=lambda: {
            "flux_limit": "flux_limit",
            "flux_quantity": "flux_quantity",
            "max_rows": "max_rows",
            "allow_full_catalog": "allow_full_catalog",
            "vizier_host": "vizier_host",
        },
        description="Config field to loader kwarg mapping",
    )
    ra_col: str = Field(..., description="RA column name in the catalog")
    dec_col: str = Field(..., description="Declination column name")
    fluxes: dict[str, CatalogFluxColumn] = Field(
        ...,
        description=(
            "The catalogue's flux columns by ``flux_quantity`` ('integrated', "
            "'peak'); a load names the quantity, and a quantity the catalogue "
            "does not publish is refused"
        ),
    )
    spectral_index: CatalogSpectralIndex | None = Field(
        default=None,
        description=(
            "The catalogue's published spectral index, or None (a load then "
            "states ``spectral_index: fixed``); no catalogue has a built-in index"
        ),
    )
    freq_mhz: float = Field(
        ...,
        description=(
            "Survey reference frequency in MHz: the frequency of the flux limit "
            "and the model reference frequency, unless the row selection used "
            "names its own ``freq_mhz``; also every row's ``ref_freq`` when "
            "neither ``freq_col`` nor ``survey_parts`` is set"
        ),
    )
    freq_col: str | None = Field(
        default=None,
        description=(
            "Column holding, for each row, the frequency at which its flux was "
            "measured (converted from the column's VizieR unit). When set, it "
            "is every loaded row's ``ref_freq``; None means every row was "
            "measured at the catalog's frequency."
        ),
    )
    coords_sexagesimal: bool = Field(
        default=False, description="True if coordinates are sexagesimal strings"
    )
    position_frames: tuple[str, ...] = Field(
        default=("fk5", "icrs"),
        description=(
            "The celestial frames the table's positions may be read in. A "
            "J2000 table has two: VizieR declares its ``RAJ2000``/``DEJ2000`` "
            "columns FK5 (``eq_FK5``), while the survey papers say J2000, "
            "so a load names one (``position_frame``). A single frame is the "
            "one reading, used without being asked for."
        ),
    )
    sizes: CatalogSizes | None = Field(
        default=None,
        description=(
            "The catalogue's Gaussian size columns and what they mean, or None "
            "(every row loads as a point, and ``source_sizes`` is refused)"
        ),
    )
    polarization: CatalogPolarization | None = Field(
        default=None,
        description=(
            "The catalogue's linear polarization columns, or None (every row "
            "loads unpolarized, and ``linear_polarization`` is refused)"
        ),
    )
    duplicate_partners: DuplicatePartnerRule | None = Field(
        default=None,
        description=(
            "How duplicated entries pair up, for the stated option "
            "``load_duplicate_partners`` (VLASS), or None"
        ),
    )
    flagged_images: tuple[FlaggedImage, ...] = Field(
        default=(),
        description=(
            "Images the authors flag (MALS DR1), for the required "
            "``flagged_pointings`` statement; empty: the statement is refused"
        ),
    )
    outer_flux_report: OuterFluxReport | None = Field(
        default=None,
        description=(
            "A load-time report of how much of the loaded flux lies beyond a "
            "distance from the row's pointing centre (MALS DR2), or None"
        ),
    )
    beam_fwhm_arcsec: float | None = Field(
        default=None,
        description=(
            "Synthesized-beam FWHM in arcseconds for this survey — "
            "sets the lower bound of ``SkyProvenance.angular_resolution_rad``."
        ),
    )
    flux_saturation_jy: float | None = Field(
        default=None,
        description=(
            "Catalog saturation / brightest-sources cutoff in Jy at "
            "``freq_mhz`` — the upper bound of the catalog's completeness band. "
            "Distinct from the brightest source actually present in any loaded "
            "subset; reflects the survey's intrinsic dynamic range. ``None`` "
            "means no upper limit is known and ``SkyProvenance.flux_completeness_jy`` "
            "uses ``inf`` for the upper bound."
        ),
    )
    footprint_asset: str | None = Field(
        default=None,
        description=(
            "Packaged NPZ footprint asset for this release. When present the "
            "loader attaches it as ``SkyProvenance.coverage_footprint``."
        ),
    )
    footprint_hpx_sha256: str | None = Field(
        default=None,
        description=(
            "SHA-256 of the asset's pixel list (``hpx_inds`` as little-endian "
            "int64 bytes), for the assets of ``catalog_footprints_v2`` "
            "(``scripts/generate_catalog_footprints.py``), whose files record "
            "their source, its SHA-256, the retrieval date and the citation, "
            "and for the earlier cut assets of ``catalog_footprints_v1``, whose "
            "files store no hash of their own. A load checks it."
        ),
    )
    required_row_rules: tuple[VizierRowRule, ...] = Field(
        default=(),
        description=(
            "Row rules applied on every load, with no option to turn them off "
            "(e.g. dropping the non-preferred copy of a duplicated component)."
        ),
    )
    row_selections: dict[str, VizierRowSelection] = Field(
        default_factory=dict,
        description=(
            "Named row selections the user chooses between with the loader's "
            "``row_selection`` argument; empty when the catalog offers none."
        ),
    )
    repeat_detections: VizierRepeatDetections | None = Field(
        default=None,
        description=(
            "How to keep one detection of emission the catalog lists once per "
            "image (None: every row is a distinct source)"
        ),
    )
    survey_parts: VizierSurveyParts | None = Field(
        default=None,
        description=(
            "The separately observed parts the catalogue joins, each at its "
            "own frequency (every row's ``ref_freq`` is its part's); None: "
            "one survey"
        ),
    )

    @model_validator(mode="after")
    def _validate_fluxes(self) -> VizierCatalogEntry:
        _check_fluxes(self.fluxes, f"VizierCatalogEntry({self.vizier_id})")
        return self

    def resolve_flux(self, flux_quantity: object) -> CatalogFluxColumn:
        """The flux column of ``flux_quantity`` (:func:`resolve_flux_column`)."""
        return resolve_flux_column(
            self.fluxes, flux_quantity, catalog=f"Catalog {self.vizier_id}"
        )

    @property
    def flux_columns(self) -> tuple[str, ...]:
        """Every flux column the entry names, fallbacks included."""
        return tuple(
            dict.fromkeys(c for flux in self.fluxes.values() for c in flux.columns)
        )

    @model_validator(mode="after")
    def _validate_vizier_table(self) -> VizierCatalogEntry:
        if self.vizier_table != self.vizier_id and not self.vizier_table.startswith(
            f"{self.vizier_id}/"
        ):
            raise ValueError(
                f"VizierCatalogEntry({self.vizier_id}): vizier_table "
                f"{self.vizier_table!r} is not a table of that catalogue"
            )
        return self

    @model_validator(mode="before")
    @classmethod
    def _add_index_fields(cls, data: object) -> object:
        if isinstance(data, dict) and "config_fields" not in data:
            data = {
                **cast("dict[str, object]", data),
                "config_fields": {
                    "flux_limit": "flux_limit",
                    "flux_quantity": "flux_quantity",
                    "max_rows": "max_rows",
                    "allow_full_catalog": "allow_full_catalog",
                    "vizier_host": "vizier_host",
                },
            }
        merged = _with_index_fields(cast(object, data))
        if not isinstance(merged, dict):
            return merged
        raw = cast("dict[str, object]", merged)
        frames = cast(
            "tuple[str, ...]", raw.get("position_frames", POSITION_FRAMES[:2])
        )
        if len(frames) > 1:
            fields = cast("dict[str, str]", raw["config_fields"])
            raw["config_fields"] = {**fields, "position_frame": "position_frame"}
        if raw.get("polarization") is not None:
            fields = cast("dict[str, str]", raw["config_fields"])
            raw["config_fields"] = {
                **fields,
                "linear_polarization": "linear_polarization",
            }
        return raw

    @model_validator(mode="after")
    def _validate_position_frames(self) -> VizierCatalogEntry:
        frames = self.position_frames
        if (
            not frames
            or len(set(frames)) != len(frames)
            or not set(frames) <= set(POSITION_FRAMES)
        ):
            raise ValueError(
                f"VizierCatalogEntry({self.vizier_id}): position_frames must be "
                f"distinct frames among {POSITION_FRAMES}, got {frames}"
            )
        return self

    def resolve_position_frame(self, position_frame: object) -> str:
        """The frame a load reads the table's positions in.

        A table with two readings requires ``position_frame``, with no
        default; a table with one reading uses it and refuses the option.
        """
        frames = self.position_frames
        if len(frames) == 1:
            if position_frame is not None:
                raise ValueError(
                    f"Catalog {self.vizier_id}: the positions have one reading "
                    f"({frames[0]}), so position_frame is refused"
                )
            return frames[0]
        if position_frame is None:
            raise ValueError(
                f"Catalog {self.vizier_id}: position_frame is required, with no "
                "default: give 'fk5' (the frame VizieR declares for its J2000 "
                "columns; positions are rotated to ICRS, by at most 32 mas) or "
                "'icrs' (the positions are taken as ICRS as they stand)"
            )
        if position_frame not in frames:
            raise ValueError(
                f"Catalog {self.vizier_id}: position_frame must be one of "
                f"{list(frames)}, got {position_frame!r}"
            )
        return str(position_frame)

    @model_validator(mode="after")
    def _validate_size_fields(self) -> VizierCatalogEntry:
        expected = size_config_fields(self.sizes)
        present = {
            name: field
            for name, field in self.config_fields.items()
            if name in _SIZE_CONFIG_FIELDS
        }
        if present != expected:
            raise ValueError(
                f"VizierCatalogEntry({self.vizier_id}): the size config fields "
                f"{present} do not match its sizes, which need {expected}"
            )
        return self

    @model_validator(mode="after")
    def _validate_survey_parts(self) -> VizierCatalogEntry:
        if self.survey_parts is not None and self.freq_col is not None:
            raise ValueError(
                f"VizierCatalogEntry({self.vizier_id}): give freq_col or "
                "survey_parts, not both (each sets every row's ref_freq)"
            )
        if self.survey_parts is None and any(
            selection.keep_part_overlap for selection in self.row_selections.values()
        ):
            raise ValueError(
                f"VizierCatalogEntry({self.vizier_id}): keep_part_overlap needs "
                "survey_parts"
            )
        if (
            self.survey_parts is not None
            and any(part.superseded_rows for part in self.survey_parts.parts)
            and not self.coords_sexagesimal
        ):
            raise ValueError(
                f"VizierCatalogEntry({self.vizier_id}): superseded_rows name rows "
                "by their sexagesimal positions, which needs coords_sexagesimal"
            )
        return self

    @model_validator(mode="after")
    def _validate_row_selections(self) -> VizierCatalogEntry:
        if self.row_selections:
            if self.config_fields.get("row_selection") != "row_selection":
                raise ValueError(
                    f"VizierCatalogEntry({self.vizier_id}): a catalog with "
                    "row_selections must expose config field 'row_selection'"
                )
        else:
            if "row_selection" in self.config_fields:
                raise ValueError(
                    f"VizierCatalogEntry({self.vizier_id}): config field "
                    "'row_selection' needs row_selections"
                )
        # Each rule becomes one VizieR column constraint keyed by column name,
        # so two rules (or a rule and the flux cut) on one column would collide.
        candidate_sets = [()] + [s.rules for s in self.row_selections.values()]
        for extra in candidate_sets:
            columns = [rule.column for rule in (*self.required_row_rules, *extra)]
            if set(self.flux_columns) & set(columns) or len(columns) != len(
                set(columns)
            ):
                raise ValueError(
                    f"VizierCatalogEntry({self.vizier_id}): row rule columns "
                    f"{columns} repeat a column or a flux column "
                    f"{list(self.flux_columns)}"
                )
        # Selections that cover different sky each name their own footprint,
        # all of them, with no catalog-level footprint to fall back to.
        selection_assets = [s.footprint_asset for s in self.row_selections.values()]
        if any(asset is not None for asset in selection_assets):
            if any(asset is None for asset in selection_assets):
                raise ValueError(
                    f"VizierCatalogEntry({self.vizier_id}): when one row "
                    "selection names a footprint_asset, every selection must"
                )
            if self.footprint_asset is not None:
                raise ValueError(
                    f"VizierCatalogEntry({self.vizier_id}): give the footprint "
                    "on every row selection or on the catalog, not both"
                )
        for name, selection in self.row_selections.items():
            if (selection.footprint_asset is None) != (
                selection.footprint_hpx_sha256 is None
            ):
                raise ValueError(
                    f"VizierCatalogEntry({self.vizier_id}): row selection "
                    f"{name!r} gives one of footprint_asset and "
                    "footprint_hpx_sha256 without the other"
                )
        return self

    def resolve_selection_name(self, row_selection: str | None) -> str | None:
        """The name of the row selection a load uses.

        A catalogue offering more than one selection requires it, with no
        default: ``None`` raises, naming each selection and what it keeps. A
        catalogue with one selection uses it; one with none accepts only
        ``None`` and gives ``None``. An unknown name raises.
        """
        if not self.row_selections:
            if row_selection is not None:
                raise ValueError(
                    f"Catalog {self.vizier_id} has no row selections; "
                    f"got row_selection={row_selection!r}"
                )
            return None
        if row_selection is None:
            if len(self.row_selections) == 1:
                return next(iter(self.row_selections))
            raise ValueError(
                f"Catalog {self.vizier_id}: row_selection is required, with no "
                "default; give one of: "
                + "; ".join(
                    f"{name!r} ({_first_sentence(selection.description)})"
                    for name, selection in self.row_selections.items()
                )
            )
        if row_selection not in self.row_selections:
            raise ValueError(
                f"Unknown row_selection {row_selection!r} for catalog "
                f"{self.vizier_id}. Available: {sorted(self.row_selections)}"
            )
        return row_selection

    def resolve_row_rules(self, row_selection: str | None) -> tuple[VizierRowRule, ...]:
        """Return the required rules plus the rules of ``row_selection``,
        resolved by :meth:`resolve_selection_name`."""
        name = self.resolve_selection_name(row_selection)
        if name is None:
            return self.required_row_rules
        return (*self.required_row_rules, *self.row_selections[name].rules)

    def resolve_freq_mhz(self, row_selection: str | None) -> float:
        """Nominal frequency (MHz) of the rows ``row_selection`` keeps.

        The selection's own ``freq_mhz`` when it names one, else the catalog's
        ``freq_mhz``. ``row_selection`` is resolved as in
        :meth:`resolve_selection_name`, which validates it.
        """
        name = self.resolve_selection_name(row_selection)
        for key, selection in self.row_selections.items():
            if key == name and selection.freq_mhz is not None:
                return selection.freq_mhz
        return self.freq_mhz

    def resolve_repeat_detections(
        self, row_selection: str | None
    ) -> VizierRepeatDetections | None:
        """Repeat rule of the rows ``row_selection`` keeps.

        The selection's own ``repeat_detections`` when it names one, else the
        catalog's. ``row_selection`` is resolved as in
        :meth:`resolve_selection_name`, which validates it.
        """
        name = self.resolve_selection_name(row_selection)
        selection = self.row_selections.get(name) if name is not None else None
        if selection is not None and selection.repeat_detections is not None:
            return selection.repeat_detections
        return self.repeat_detections

    def resolve_footprint_asset(self, row_selection: str | None) -> str | None:
        """Packaged footprint asset of the sky the rows ``row_selection`` keeps.

        The selection's own ``footprint_asset`` when it names one, else the
        catalog's. ``row_selection`` is resolved as in
        :meth:`resolve_selection_name`, which validates it.
        """
        name = self.resolve_selection_name(row_selection)
        selection = self.row_selections.get(name) if name is not None else None
        if selection is not None and selection.footprint_asset is not None:
            return selection.footprint_asset
        return self.footprint_asset

    def resolve_footprint_hpx_sha256(self, row_selection: str | None) -> str | None:
        """Pixel-list SHA-256 of :meth:`resolve_footprint_asset`'s asset.

        Taken from the same record (selection or catalog) that names the
        asset, so the two never come from different places.
        """
        name = self.resolve_selection_name(row_selection)
        selection = self.row_selections.get(name) if name is not None else None
        if selection is not None and selection.footprint_asset is not None:
            return selection.footprint_hpx_sha256
        return self.footprint_hpx_sha256

    def resolve_splits_part_overlap(self, row_selection: str | None) -> bool:
        """Whether a load with ``row_selection`` takes the overlap of the
        catalog's ``survey_parts`` from one part (False without parts).

        ``row_selection`` is resolved as in :meth:`resolve_row_rules`, which
        validates it.
        """
        name = self.resolve_selection_name(row_selection)
        if self.survey_parts is None:
            return False
        selection = self.row_selections.get(name) if name is not None else None
        return selection is None or not selection.keep_part_overlap


#: The two kinds of RACS catalogue table a load chooses between (``table``):
#: one row per source, or one row per fitted Gaussian component.
RACS_TABLE_KINDS: tuple[str, ...] = ("sources", "components")

_ADQL_TABLE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)?")


class RacsTable(BaseModel):
    """One kind of RACS catalogue table (sources or components) of one band.

    ``tap_tables`` are the CASDA TAP tables that together hold the rows: one,
    or (RACS-Low DR1) the catalogue outside the Galactic plane and the one
    inside it, which cover disjoint sky (``|b| >= 5.000002`` deg and
    ``|b| <= 4.999959`` deg in the v02 tables, CASDA, 2026-12-03), so a load reads both.
    """

    model_config = {"frozen": True}

    tap_tables: tuple[str, ...] = Field(..., min_length=1)
    ra_col: str = Field(default="ra", description="RA column (deg)")
    dec_col: str = Field(default="dec", description="Declination column (deg)")
    fluxes: dict[str, CatalogFluxColumn] = Field(
        ..., description="Flux columns by flux quantity"
    )
    description: str = Field(..., min_length=1)

    @model_validator(mode="after")
    def _validate(self) -> RacsTable:
        _check_fluxes(self.fluxes, f"RacsTable({self.tap_tables[0]})")
        for table in self.tap_tables:
            if not _ADQL_TABLE.fullmatch(table):
                raise ValueError(f"RacsTable: {table!r} is not a TAP table name")
        if any(flux.fallback_column for flux in self.fluxes.values()):
            raise ValueError("RacsTable: a RACS flux column takes no fallback")
        return self


class RacsCatalogEntry(_CatalogBase):
    """Metadata for a RACS catalog accessed via CASDA TAP."""

    loader_name: str = Field(
        default="racs", description="Canonical registry loader name"
    )
    config_section: str | None = Field(
        default="racs", description="YAML config section (defaults to loader_name)"
    )
    use_flag: str | None = Field(
        default="use_racs",
        description="Config enable flag (defaults to use_{loader_name})",
    )
    network_services: tuple[str, ...] = Field(
        default=("casda",),
        description="Network services required by this catalog loader",
    )
    config_fields: dict[str, str] = Field(
        default_factory=lambda: {
            "flux_limit": "flux_limit",
            "band": "band",
            "table": "table",
            "flux_quantity": "flux_quantity",
            "max_rows": "max_rows",
            "spectral_index": "spectral_index",
            "fixed_spectral_index": "fixed_spectral_index",
        },
        description="Config field to loader kwarg mapping",
    )
    freq_mhz: float = Field(..., description="Survey frequency in MHz")
    tables: dict[str, RacsTable] = Field(
        ...,
        description="The band's source and component tables (``table``)",
    )
    beam_fwhm_arcsec: float | None = Field(
        default=None,
        description=(
            "Synthesized-beam FWHM in arcseconds for this survey — "
            "sets the lower bound of ``SkyProvenance.angular_resolution_rad``."
        ),
    )
    flux_saturation_jy: float | None = Field(
        default=None,
        description=(
            "Catalog saturation / brightest-sources cutoff in Jy at "
            "``freq_mhz`` — the upper bound of the catalog's completeness band. "
            "Distinct from the brightest source actually present in any loaded "
            "subset; reflects the survey's intrinsic dynamic range. ``None`` "
            "means no upper limit is known and ``SkyProvenance.flux_completeness_jy`` "
            "uses ``inf`` for the upper bound."
        ),
    )
    footprint_asset: str | None = Field(
        default=None,
        description=(
            "Packaged NPZ footprint asset for this release. When present the "
            "loader attaches it as ``SkyProvenance.coverage_footprint``."
        ),
    )

    footprint_hpx_sha256: str | None = Field(
        default=None,
        description=(
            "SHA-256 of the asset's pixel list (``hpx_inds`` as little-endian "
            "int64 bytes); a load checks it."
        ),
    )

    @model_validator(mode="after")
    def _validate_tables(self) -> RacsCatalogEntry:
        if set(self.tables) != set(RACS_TABLE_KINDS):
            raise ValueError(
                f"RacsCatalogEntry: tables must be exactly {RACS_TABLE_KINDS}, "
                f"got {sorted(self.tables)}"
            )
        return self

    def resolve_table(self, table: object) -> RacsTable:
        """The ``table`` kind's tables; required, with no default."""
        if table is None:
            raise ValueError(
                "RACS: table is required, with no default: give 'sources' (one "
                "row per source) or 'components' (one row per fitted Gaussian "
                "component)"
            )
        if table not in self.tables:
            raise ValueError(
                f"RACS: table must be 'sources' or 'components', got {table!r}"
            )
        return self.tables[str(table)]


def _effective_config_section(entry: _CatalogBase) -> str:
    return entry.config_section or entry.loader_name


def _effective_use_flag(entry: _CatalogBase) -> str:
    return entry.use_flag or f"use_{entry.loader_name}"


def _loader_category(entry: _CatalogBase) -> LoaderCategory:
    # Catalog entries store the category as a plain string. This cast is
    # unchecked: nothing validates the value at run time.
    return cast("LoaderCategory", entry.category)


class LoaderRegistrationKwargs(TypedDict):
    """Keyword arguments of ``register_loader`` derived from catalog metadata."""

    config_section: str
    use_flag: str
    network_services: tuple[str, ...]
    category: LoaderCategory
    representations: NotRequired[tuple[LoaderRepresentation, ...]]
    aliases: NotRequired[dict[str, dict[str, object]]]
    config_fields: dict[str, str]


class _DiffuseSkyLoaderRegistry(TypedDict):
    """Registry identity of the ``diffuse_sky`` loader."""

    loader_name: str
    config_section: str
    use_flag: str
    category: LoaderCategory
    network_services: tuple[str, ...]
    representations: tuple[LoaderRepresentation, ...]


class _VizierRegistryIdentity(TypedDict):
    """Registry identity fields shared by every entry of one VizieR loader."""

    loader_name: str
    config_section: str
    use_flag: str
    alias: str
    alias_defaults: NotRequired[dict[str, object]]
    config_fields: NotRequired[dict[str, str]]


def _vizier_registry_identity(
    catalog_key: str,
    *,
    config_fields: dict[str, str] | None = None,
) -> _VizierRegistryIdentity:
    """Registry identity for ``catalog_key``.

    ``config_fields`` overrides the default config field mapping of a
    single-key loader or of a MALS release (gleam/lotss families fix their
    own).
    """
    if catalog_key.startswith("gleam"):
        return {
            "loader_name": "gleam",
            "config_section": "gleam",
            "use_flag": "use_gleam",
            "alias": catalog_key,
            "alias_defaults": {"catalog": catalog_key},
            "config_fields": {
                "flux_limit": "flux_limit",
                "flux_quantity": "flux_quantity",
                "catalog": "catalog",
                "max_rows": "max_rows",
                "allow_full_catalog": "allow_full_catalog",
                "vizier_host": "vizier_host",
            },
        }
    if catalog_key.startswith("mals_"):
        release = catalog_key.removeprefix("mals_")
        return {
            "loader_name": "mals",
            "config_section": "mals",
            "use_flag": "use_mals",
            "alias": catalog_key,
            "alias_defaults": {"release": release},
            "config_fields": config_fields
            or {
                "flux_limit": "flux_limit",
                "flux_quantity": "flux_quantity",
                "release": "release",
                "max_rows": "max_rows",
                "allow_full_catalog": "allow_full_catalog",
                "vizier_host": "vizier_host",
            },
        }
    if catalog_key.startswith("lotss_"):
        release = catalog_key.removeprefix("lotss_")
        return {
            "loader_name": "lotss",
            "config_section": "lotss",
            "use_flag": "use_lotss",
            "alias": catalog_key,
            "alias_defaults": {"release": release},
            "config_fields": {
                "flux_limit": "flux_limit",
                "flux_quantity": "flux_quantity",
                "release": "release",
                "max_rows": "max_rows",
                "allow_full_catalog": "allow_full_catalog",
                "vizier_host": "vizier_host",
                "source_sizes": "source_sizes",
            },
        }
    identity: _VizierRegistryIdentity = {
        "loader_name": catalog_key,
        "config_section": "three_c" if catalog_key == "3c" else catalog_key,
        "use_flag": f"use_{catalog_key}",
        "alias": catalog_key,
    }
    if config_fields is not None:
        identity["config_fields"] = config_fields
    return identity


def _vizier_entries_for_loader(loader_name: str) -> list[VizierCatalogEntry]:
    return [
        entry
        for entry in VIZIER_POINT_CATALOGS.values()
        if entry.loader_name == loader_name
    ]


def build_vizier_family_aliases(loader_name: str) -> dict[str, dict[str, object]]:
    """Build registry alias defaults for a VizieR family loader from catalog entries."""
    aliases: dict[str, dict[str, object]] = {}
    for entry in _vizier_entries_for_loader(loader_name):
        if entry.alias is None:
            continue
        aliases[entry.alias] = dict(entry.alias_defaults)
    return aliases


def vizier_family_loader_registration(
    loader_name: str,
    *,
    config_fields: dict[str, str] | None = None,
) -> LoaderRegistrationKwargs:
    """Registry kwargs for gleam/mals/lotss derived from catalog metadata."""
    entries = _vizier_entries_for_loader(loader_name)
    if not entries:
        raise KeyError(f"No VizieR catalog entries for loader {loader_name!r}")
    representative = entries[0]
    fields = config_fields or dict(representative.config_fields)
    aliases = build_vizier_family_aliases(loader_name)
    return {
        "config_section": _effective_config_section(representative),
        "use_flag": _effective_use_flag(representative),
        "network_services": representative.network_services,
        "category": _loader_category(representative),
        "aliases": aliases,
        "config_fields": fields,
    }


def vizier_simple_loader_registration(catalog_key: str) -> LoaderRegistrationKwargs:
    """Registry kwargs for a single-key VizieR loader derived from its catalog entry."""
    entry = VIZIER_POINT_CATALOGS[catalog_key]
    return {
        "config_section": _effective_config_section(entry),
        "use_flag": _effective_use_flag(entry),
        "network_services": entry.network_services,
        "category": _loader_category(entry),
        "config_fields": dict(entry.config_fields),
    }


def build_racs_aliases() -> dict[str, dict[str, object]]:
    aliases: dict[str, dict[str, object]] = {}
    for entry in RACS_CATALOGS.values():
        if entry.alias is None:
            continue
        aliases[entry.alias] = dict(entry.alias_defaults)
    return aliases


def racs_loader_registration(
    *,
    config_fields: dict[str, str] | None = None,
) -> LoaderRegistrationKwargs:
    representative = next(iter(RACS_CATALOGS.values()))
    fields = config_fields or dict(representative.config_fields)
    aliases = build_racs_aliases()
    return {
        "config_section": _effective_config_section(representative),
        "use_flag": _effective_use_flag(representative),
        "network_services": representative.network_services,
        "category": _loader_category(representative),
        "aliases": aliases,
        "config_fields": fields,
    }


DIFFUSE_SKY_LOADER_REGISTRY: _DiffuseSkyLoaderRegistry = {
    "loader_name": "diffuse_sky",
    "config_section": "gsm_healpix",
    "use_flag": "use_gsm",
    "category": "diffuse",
    "network_services": ("pygdsm_data",),
    "representations": ("healpix_map",),
}


def build_diffuse_sky_aliases() -> dict[str, dict[str, object]]:
    aliases: dict[str, dict[str, object]] = {"gsm": {"model": "gsm2008"}}
    for entry in DIFFUSE_MODELS.values():
        if entry.alias is None:
            continue
        aliases[entry.alias] = dict(entry.alias_defaults)
    return aliases


def diffuse_sky_loader_registration(
    *,
    config_fields: dict[str, str] | None = None,
) -> LoaderRegistrationKwargs:
    representative = DIFFUSE_MODELS["gsm2008"]
    fields = config_fields or dict(representative.config_fields)
    aliases = build_diffuse_sky_aliases()
    return {
        "config_section": DIFFUSE_SKY_LOADER_REGISTRY["config_section"],
        "use_flag": DIFFUSE_SKY_LOADER_REGISTRY["use_flag"],
        "network_services": DIFFUSE_SKY_LOADER_REGISTRY["network_services"],
        "category": DIFFUSE_SKY_LOADER_REGISTRY["category"],
        "representations": DIFFUSE_SKY_LOADER_REGISTRY["representations"],
        "aliases": aliases,
        "config_fields": fields,
    }


# =============================================================================
# Diffuse sky model metadata (pygdsm)
# =============================================================================

DIFFUSE_MODELS: dict[str, DiffuseModelEntry] = {
    "gsm2008": DiffuseModelEntry(
        alias="gsm2008",
        alias_defaults={"model": "gsm2008"},
        class_path="pygdsm.GlobalSkyModel",
        description=(
            "Global Sky Model 2008 (de Oliveira-Costa et al. 2008). "
            "PCA-based all-sky diffuse Galactic emission, 10 MHz - 94 GHz, "
            "nside=512. Basemaps: haslam (1 deg), wmap (2 deg), 5deg (5.1 deg)."
        ),
        reference_url="https://ui.adsabs.harvard.edu/abs/2008MNRAS.388..247D/abstract",
        freq_range=(10e6, 94e9),
        init_kwargs={
            "freq_unit": "Hz",
            "basemap": "haslam",
            "interpolation": "pchip",
            "include_cmb": False,
        },
        # de Oliveira-Costa et al. 2008: the maps are fitted at a common 5.1
        # deg (Sect. 2). pygdsm's ``basemap`` docstring: locking to the Haslam
        # map gives 1 deg, locking to the WMAP 23 GHz map 2 deg.
        native_resolution_arcmin=60.0,
        basemap_resolution_arcmin={"haslam": 60.0, "wmap": 120.0, "5deg": 306.0},
        default_monopole_convention=MonopoleConvention.ABSOLUTE_NO_CMB,
    ),
    "gsm2016": DiffuseModelEntry(
        alias="gsm2016",
        alias_defaults={"model": "gsm2016"},
        class_path="pygdsm.GlobalSkyModel16",
        description=(
            "Global Sky Model 2016 (Zheng et al. 2017). "
            "Improved PCA model from 29 maps, 10 MHz - 5 THz, "
            "including Planck data. Supersedes GSM2008."
        ),
        reference_url="https://ui.adsabs.harvard.edu/abs/2017MNRAS.464.3486Z/abstract",
        freq_range=(10e6, 5e12),
        init_kwargs={"freq_unit": "Hz", "data_unit": "TRJ", "include_cmb": False},
        # Zheng et al. 2017, conclusions: "56' resolution at frequencies below
        # 10 GHz, and 24' resolution above 10 GHz". pygdsm's docstring says 48
        # arcmin below 10 GHz for the same templates; its synchrotron map falls
        # off with multipole as the 56 arcmin Haslam map does, not as a 48
        # arcmin one would.
        native_resolution_arcmin=56.0,
        high_frequency_resolution=(10e9, 24.0),
        default_monopole_convention=MonopoleConvention.ABSOLUTE_NO_CMB,
    ),
    "lfsm": DiffuseModelEntry(
        alias="lfsm",
        alias_defaults={"model": "lfsm"},
        class_path="pygdsm.LowFrequencySkyModel",
        description=(
            "Low Frequency Sky Model (Dowell et al. 2017). "
            "PCA model optimized for 10-408 MHz using LWA1 data. "
            "Best for EoR / 21-cm / low-frequency interferometry."
        ),
        reference_url="https://ui.adsabs.harvard.edu/abs/2017MNRAS.469.4537D/abstract",
        freq_range=(10e6, 408e6),
        init_kwargs={"freq_unit": "Hz", "include_cmb": False},
        template_cmb="subtracted_per_frequency",
        # pygdsm reads the file's 3.0 deg component maps
        # (``lfsm_component_maps_3.0deg.dat``), not its 5.1 deg ones, the
        # resolution Dowell et al. state for the published model.
        native_resolution_arcmin=180.0,
        default_monopole_convention=MonopoleConvention.ABSOLUTE_NO_CMB,
    ),
    "haslam": DiffuseModelEntry(
        alias="haslam",
        alias_defaults={"model": "haslam"},
        class_path="pygdsm.HaslamSkyModel",
        description=(
            "Haslam 408 MHz all-sky survey (Haslam et al. 1982, "
            "reprocessed Remazeilles et al. 2015). "
            "Single power-law extrapolation with a stated index, nside=512. "
            "The pygdsm version uses the Remazeilles 2015 source-subtracted, "
            "destriped map: extragalactic sources brighter than ~2 Jy at 408 MHz "
            "have been removed and the holes inpainted via 2D Gaussian fitting "
            "+ minimum curvature spline."
        ),
        reference_url="https://ui.adsabs.harvard.edu/abs/1982A%26AS...47....1H/abstract",
        freq_range=(10e6, 100e9),
        # No spectral index: the load must state it (haslam_spectral_index).
        init_kwargs={"freq_unit": "Hz", "include_cmb": False},
        template_cmb="subtracted_at_reference",
        template_cmb_frequency_hz=408e6,
        native_resolution_arcmin=56.0,
        default_monopole_convention=MonopoleConvention.ABSOLUTE_NO_CMB,
        source_subtracted_above_jy=2.0,
        source_subtraction_freq_hz=408e6,
    ),
}

# CASDA TAP endpoint for RACS catalogs
CASDA_TAP_URL = "https://casda.csiro.au/casda_vo_tools/tap"


# =============================================================================
# VizieR point-source catalogs
# =============================================================================

# The WENSS source types (VizieR ReadMe of VIII/62, note on flg1).
_WENSS_SOURCE_TYPES = ("S", "M", "C", "E")
# The MALS DR2 flag rule, shared by the selections that keep real rows only.
_MALS_DR2_REAL = VizierRowRule(
    column="Real",
    keep_values=("true",),
    description="Real = true (VizieR: 'False detection flag (False: artifact, True: ok)')",
)


#: The VLASS Quick Look Quality_flag bits (Gordon et al. 2021, Sect. II.3:
#: "three different parameters which are combined into a single integer flag
#: value", "an integer value between 0 and 7"): each adds its value.
VLASS_QUALITY_BITS: dict[int, str] = {
    1: "possible sidelobe (Peak_to_ring < 2 and more than 20 arcsec from "
    "another component)",
    2: "peak brightness below 5 times the local rms",
    4: "peak brightness above the total flux density",
}
#: The largest Quality_flag (all three bits).
VLASS_QUALITY_MAX = 7


def flag_values_without_bits(bits: int, largest: int) -> tuple[int, ...]:
    """The values 0..``largest`` of a bit-sum flag that carry none of ``bits``
    (VizieR is sent these values; a bitwise test is not one of its
    constraints)."""
    return tuple(value for value in range(largest + 1) if not value & bits)


def _mals_dr1_repeats(
    *,
    window: str,
    semi_axes_arcsec: tuple[float, float],
    sigma20: tuple[float, ...],
) -> VizierRepeatDetections:
    """The MALS DR1 repeat rule of one spectral window.

    The merge is the same in both windows; the image footprint and the noise
    of each image are the window's own.
    """
    east_arcmin, north_arcmin = (axis / 60.0 for axis in semi_axes_arcsec)
    return VizierRepeatDetections(
        image_col="Pointing",
        radius_arcsec=6.0,
        preferred_min_col="SepPtg",
        extended_col="Scode",
        extended_values=("M",),
        size_col="MajFWHM",
        size_fraction=0.5,
        image_centres=MALS_DR1_POINTINGS,
        image_semi_axes_arcsec=semi_axes_arcsec,
        image_noise=sigma20,
        claim_noise_ratio=3.0,
        winner_noise_ratio=3.0,
        description=(
            "Each spectral-window catalogue lists a source once per "
            "pointing that detected it, and no DR1 column links the "
            "repeats (ID is a row number, 735647-1471292). Rows of "
            "different pointings are one source within 6 arcsec, the "
            "paper's SPW2-SPW9 match radius (Sect. 5.2) and the smallest "
            "separation of two sources within one image (SepNN >= 0.1 "
            "arcmin), or, for a multi-Gaussian (Scode = M) row, within half "
            "its fitted major axis MajFWHM, the paper's rule for M-type "
            "sources ('a crossmatching radius equal to half the Maj "
            "parameter', Sect. 5). The rows of the pointing whose "
            "detection is nearest its pointing centre (smallest SepPtg; "
            "ties: pointing name first) are kept, since rms noise and "
            "systematic errors grow with distance from the pointing "
            "centre (Sect. 3.2). A row is also dropped when another "
            f"pointing's {window} image covers it, that pointing's centre is "
            "nearer, its sigma20 is at most 3 times that of the row's own "
            "pointing, and it has no row in the row's group: far from its "
            "centre an image lists a bright source as several rows tens of "
            "arcseconds from where the nearer image lists it, which no match "
            "radius links. The primary-beam-corrected images end where the "
            "beam falls to 0.05 ('images of extent ~1.92 deg and ~2.73 deg "
            "in diameter', SPW9 and SPW2, Sect. 3.2); the rows of every "
            f"pointing fill an ellipse of {east_arcmin:.2f} x "
            f"{north_arcmin:.2f} arcmin semi-axes (east x north) in its SIN "
            "plane, the footprint used. Each Pointing name is its centre "
            "(it equals SepPtg to 1.01 arcsec on every row)."
        ),
    )


_GLEAM_ALPHA = CatalogSpectralIndex(
    column="alpha",
    error_col="e_alpha",
    description="Fitted power-law spectral index (alpha) and its error",
)
_GLEAM_X_ALPHA = CatalogSpectralIndex(
    column="alpha-SP",
    error_col="e_alpha-SP",
    description="Fitted power-law spectral index (alpha-SP) and its error",
)


# Both LoTSS releases publish the same three columns.
_LOTSS_SIZES = CatalogSizes(
    major_col="DCMaj",
    minor_col="DCMin",
    pa_col="DCPA",
    description=(
        "Axes after deconvolution from the 6 arcsec LOFAR beam, 0 where the "
        "catalogue gives no extent (VizieR DCMaj, DCMin, DCPA, east of north)"
    ),
)


VIZIER_POINT_CATALOGS: dict[str, VizierCatalogEntry] = {
    "vlssr": VizierCatalogEntry(
        **_vizier_registry_identity("vlssr"),
        vizier_id="VIII/97",
        vizier_table="VIII/97/catalog",
        description=(
            "VLSSr: VLA Low-Frequency Sky Survey Redux (Lane et al. 2014). "
            "73.8 MHz, ~93k sources, 75 arcsec resolution."
        ),
        reference_url="https://ui.adsabs.harvard.edu/abs/2014MNRAS.440..327L/abstract",
        ra_col="RAJ2000",
        dec_col="DEJ2000",
        fluxes={
            "peak": CatalogFluxColumn(
                column="Sp",
                unit="Jy/beam",
                faintest=0.26,
                description=(
                    "Peak intensity at 74 MHz, in Jy/beam (PEAK_INT); the "
                    "catalogue publishes no integrated flux density"
                ),
            ),
        },
        freq_mhz=73.8,
        coords_sexagesimal=True,
        beam_fwhm_arcsec=75.0,
        footprint_asset="vlssr.npz",
        footprint_hpx_sha256="2f766a06b0614b2ecec4946f5137f14757fc09305ba737dbbd742fdbff4504b5",
    ),
    "tgss": VizierCatalogEntry(
        **_vizier_registry_identity(
            "tgss",
            config_fields={
                "flux_limit": "flux_limit",
                "flux_quantity": "flux_quantity",
                "max_rows": "max_rows",
                "allow_full_catalog": "allow_full_catalog",
                "vizier_host": "vizier_host",
                "source_sizes": "source_sizes",
                "resolved_test": "resolved_test",
                "resolved_error_multiple": "resolved_error_multiple",
            },
        ),
        vizier_id="J/A+A/598/A78",
        vizier_table="J/A+A/598/A78/table3",
        description=(
            "TGSS ADR1: GMRT 150 MHz Sky Survey (Intema et al. 2017). "
            "~624k sources, 25 arcsec resolution north of dec +19.1 deg, "
            "elongated north-south below it."
        ),
        reference_url="https://ui.adsabs.harvard.edu/abs/2017A&A...598A..78I/abstract",
        ra_col="RAJ2000",
        dec_col="DEJ2000",
        fluxes={
            "integrated": CatalogFluxColumn(
                column="Stotal",
                unit="mJy",
                faintest=11.0,
                description=("Total (integrated) flux density at 150 MHz"),
            ),
            "peak": CatalogFluxColumn(
                column="Speak",
                unit="mJy/beam",
                faintest=10.1,
                description=("Peak flux at 150 MHz, mJy/beam"),
            ),
        },
        freq_mhz=150.0,
        sizes=CatalogSizes(
            major_col="Maj",
            minor_col="Min",
            pa_col="PA",
            beam_convolved=BeamConvolvedSizes(
                beam_arcsec=25.0,
                min_dec_deg=GMRT_LATITUDE_DEG,
                major_error_col="e_Maj",
                total_col="Stotal",
                peak_col="Speak",
                noise_col="Noise",
                ratio_centre=1.071,
                ratio_floor=0.027,
                snr_coefficient=0.784,
                snr_exponent=-0.925,
                description=(
                    "Intema et al. 2017: a circular 25 arcsec mosaic beam north "
                    "of the GMRT latitude (19 deg 05' 47.5\"), and south of it "
                    "a north-south elongated 25 x 25/cos(DEC - 19.1 deg) arcsec "
                    "beam, DEC being the mosaic centre's declination (Sect. "
                    "3.3.3). The resolved test is the paper's Sect. 4.3 Eq. 3, "
                    "fitted above DEC 19 deg."
                ),
            ),
            description=(
                "Gaussian fit axes and position angle, which include the "
                "restoring beam (VizieR: 'Gaussian fit major axis')"
            ),
        ),
        # The beam's minor axis: 25 arcsec everywhere. Its major axis is 25
        # arcsec north of the GMRT latitude and 25/cos(DEC - 19.1 deg) arcsec
        # south of it (see ``sizes.beam_convolved``).
        beam_fwhm_arcsec=25.0,
        footprint_asset="tgss.npz",
        footprint_hpx_sha256="958fe66972d68e7e5018b83f875308f4c9cca755a4fc3d4a60e7f04069ba2e1e",
    ),
    # The table (229,420 rows) joins the main catalogue (211,234 rows, Frame
    # WNH..., dec +28.6 to +75.8) and the polar catalogue (18,186 rows, Frame
    # WNP..., dec +74.5 to +89.8). Each multicomponent source is listed once
    # as a whole (flg1 = M) and once per component (flg1 = C), so a load picks
    # one of the two (``row_selection``). Each row loads at its own part's
    # frequency, and a source both parts list loads from the polar part.
    "wenss": VizierCatalogEntry(
        **_vizier_registry_identity(
            "wenss",
            config_fields={
                "flux_limit": "flux_limit",
                "flux_quantity": "flux_quantity",
                "max_rows": "max_rows",
                "allow_full_catalog": "allow_full_catalog",
                "vizier_host": "vizier_host",
                "row_selection": "row_selection",
            },
        ),
        vizier_id="VIII/62",
        vizier_table="VIII/62/wenss",
        description=(
            "WENSS: Westerbork Northern Sky Survey (Rengelink et al. 1997). "
            "229,420 rows north of dec +28.6 deg: the main part at 325 MHz and "
            "the polar part (Frame WNP...) at 352 MHz (VizieR ReadMe), each row "
            "loaded at its own part's frequency. Each source loads once (as a "
            "whole or as its components, the stated row selection), and a "
            "source both parts list loads from the polar part."
        ),
        reference_url="https://ui.adsabs.harvard.edu/abs/1997A&AS..124..259R/abstract",
        ra_col="RAJ2000",
        dec_col="DEJ2000",
        fluxes={
            "integrated": CatalogFluxColumn(
                column="Sint",
                unit="mJy",
                integer=True,
                description=(
                    "Integrated flux density, int32 mJy (an M source's is "
                    "the sum of its components')"
                ),
            ),
            "peak": CatalogFluxColumn(
                column="Speak",
                unit="mJy/beam",
                faintest=4.0,
                integer=True,
                description=("Peak flux density, int32 mJy/beam"),
            ),
        },
        # The main part's frequency: the model reference frequency. The flux
        # limit applies to each row's Sint as catalogued, at its own part's
        # frequency (``survey_parts``).
        freq_mhz=325.0,
        coords_sexagesimal=True,
        beam_fwhm_arcsec=54.0,
        footprint_asset="wenss.npz",
        footprint_hpx_sha256="0d8236b94dea71e974d97e1895f2b79a21940ff8b804accf218d58ff3663a3ff",
        survey_parts=VizierSurveyParts(
            column="Frame",
            key_flux_column="Sint",
            parts=(
                VizierSurveyPart(
                    name="main",
                    prefix="WNH",
                    freq_mhz=325.0,
                    superseded_rows=WENSS_MAIN_ROWS_LISTED_BY_POLAR,
                ),
                VizierSurveyPart(name="polar", prefix="WNP", freq_mhz=352.0),
            ),
            description=(
                "Frame names the 6 x 6 deg frame a row was taken from: WNH... "
                "in the main catalogue and WNP... in the polar catalogue "
                "(VizieR ReadMe: main.dat and polar.dat). 'The frequency is "
                "325MHz in the main part, and 352MHz in the polar part' (ReadMe, "
                "note on Speak, Sint); the polar cap was observed in 8 bands "
                "of 5 MHz whose centres average 352.0 MHz (De Breuck et al. "
                "2002, Sect. 2.2: the WISH bands, 'used before for the WENSS "
                "polar cap area'). The parts overlap from dec +74.5 to +75.8 "
                "deg, with edges that wander in RA, and there both list the "
                "same sources. The polar part is the quieter one there (median "
                "Nse 2.4 against 6.7 mJy/beam over each part's rows at +74.5 "
                "to +75.8 deg), so where it lists a main-part source the main "
                "part's rows of that source are not loaded: the 638 rows of "
                "the 602 main sources with a polar row within 60 arcsec "
                "(``wenss_overlap``). Every other row of both parts loads."
            ),
        ),
        row_selections={
            # Rengelink et al. 1997 (open copy: Leiden University Scholarly
            # Publications, hdl 1887/7485), Sect. 2.5 (p. 263): S, M and E
            # islands have 1, 2-4 and more than 4 local maxima; p. 264: an M
            # source's integrated flux is the sum of its components'; Sect.
            # 3.2 (p. 265): each M source has 'one entry for the source as a
            # whole' and one per component; E sources are not modelled.
            "sources": VizierRowSelection(
                description=(
                    "Each source once, as a whole: the single-component (flg1 "
                    "= S), multicomponent (M: 2-4 local maxima, flux the sum "
                    "of its components') and extended (E: more than four "
                    "maxima) rows; the component rows (C) of M sources are "
                    "dropped (Rengelink et al. 1997, Sects. 2.5 and 3.2)."
                ),
                rules=(
                    VizierRowRule(
                        column="flg1",
                        exclude_value="C",
                        allowed_values=_WENSS_SOURCE_TYPES,
                        description=(
                            "Drop the component rows (flg1 = C) of "
                            "multicomponent sources."
                        ),
                    ),
                ),
            ),
            "components": VizierRowSelection(
                description=(
                    "Each source once, as its components: the S, C and E "
                    "rows; the M rows, which repeat their 2-4 C components as "
                    "one source, are dropped. E sources have no component rows "
                    "and load whole. For an M source the fit failed on (flg2 = "
                    "``*``), the catalogue does not establish its components' "
                    "flux (Rengelink et al. 1997, Sect. 3.2, p. 266): the 576 C "
                    "rows with flg2 = ``*`` carry 171.1 Jy, the 272 M rows with "
                    "flg2 = ``*`` 270.6 Jy."
                ),
                rules=(
                    VizierRowRule(
                        column="flg1",
                        exclude_value="M",
                        allowed_values=_WENSS_SOURCE_TYPES,
                        description=(
                            "Drop the whole-source rows (flg1 = M) of "
                            "multicomponent sources."
                        ),
                    ),
                ),
            ),
            "all": VizierRowSelection(
                description=(
                    "Every row of both parts, including both the M row and "
                    "the C rows of each multicomponent source and both parts' "
                    "rows of a source both list, so that emission is counted "
                    "twice."
                ),
                keep_part_overlap=True,
            ),
        },
    ),
    "sumss": VizierCatalogEntry(
        **_vizier_registry_identity(
            "sumss",
            config_fields={
                "flux_limit": "flux_limit",
                "flux_quantity": "flux_quantity",
                "max_rows": "max_rows",
                "allow_full_catalog": "allow_full_catalog",
                "vizier_host": "vizier_host",
                "source_sizes": "source_sizes",
            },
        ),
        vizier_id="VIII/81B",
        vizier_table="VIII/81B/sumss212",
        description=(
            "SUMSS: Sydney University Molonglo Sky Survey (Mauch et al. 2003). "
            "843 MHz, ~211k sources, dec < -30 deg."
        ),
        reference_url="https://ui.adsabs.harvard.edu/abs/2003MNRAS.342.1117M/abstract",
        ra_col="RAJ2000",
        dec_col="DEJ2000",
        fluxes={
            "integrated": CatalogFluxColumn(
                column="St",
                unit="mJy",
                faintest=6.0,
                description=("Total flux density at 843 MHz"),
            ),
            "peak": CatalogFluxColumn(
                column="Sp",
                unit="mJy/beam",
                description=("Peak brightness at 843 MHz, mJy/beam"),
            ),
        },
        freq_mhz=843.0,
        sizes=CatalogSizes(
            major_col="dMajAxis",
            minor_col="dMinAxis",
            pa_col="dPA",
            description=(
                "Fitted axes after deconvolution, 0 where unresolved "
                "(VizieR dMajAxis, dMinAxis, dPA)"
            ),
        ),
        beam_fwhm_arcsec=45.0,
        footprint_asset="sumss.npz",
        footprint_hpx_sha256="2b4fb47e1dfdda4f5dc6958ba966f564de631200614925ef4127eae160e5050d",
    ),
    "nvss": VizierCatalogEntry(
        **_vizier_registry_identity(
            "nvss",
            config_fields={
                "flux_limit": "flux_limit",
                "flux_quantity": "flux_quantity",
                "max_rows": "max_rows",
                "allow_full_catalog": "allow_full_catalog",
                "vizier_host": "vizier_host",
                "source_sizes": "source_sizes",
                "size_upper_limits": "size_upper_limits",
                "limit_sizes_with_angle": "limit_sizes_with_angle",
            },
        ),
        vizier_id="VIII/65",
        vizier_table="VIII/65/nvss",
        description=(
            "NVSS: NRAO VLA Sky Survey (Condon et al. 1998). "
            "1.4 GHz, ~1.8M sources, 45 arcsec resolution."
        ),
        reference_url="https://ui.adsabs.harvard.edu/abs/1998AJ....115.1693C/abstract",
        ra_col="RAJ2000",
        dec_col="DEJ2000",
        fluxes={
            "integrated": CatalogFluxColumn(
                column="S1.4",
                unit="mJy",
                faintest=2.0,
                description=(
                    "Integrated 1.4 GHz flux density; the catalogue "
                    "publishes no peak brightness column"
                ),
            ),
        },
        freq_mhz=1400.0,
        sizes=CatalogSizes(
            major_col="MajAxis",
            minor_col="MinAxis",
            pa_col="PA",
            major_limit_col="l_MajAxis",
            minor_limit_col="l_MinAxis",
            description=(
                "Fitted (deconvolved) axes; an axis flagged '<' in l_MajAxis "
                "or l_MinAxis is only an upper limit"
            ),
        ),
        polarization=CatalogPolarization(
            flux_col="polFlux",
            unit="mJy",
            angle_col="polPA",
            description=(
                "Integrated linearly polarized flux density at 1.4 GHz, its "
                "noise bias subtracted (so some values are negative), and the "
                "position angle of its electric vector (Condon et al. 1998; "
                "VizieR polFlux, polPA)"
            ),
        ),
        beam_fwhm_arcsec=45.0,
        footprint_asset="nvss.npz",
        footprint_hpx_sha256="9837fbc7885293f3f1f0c24dc3ee4a397c564333e4455f545e07d0212a5dd3bf",
    ),
    "vlass": VizierCatalogEntry(
        **_vizier_registry_identity(
            "vlass",
            config_fields={
                "flux_limit": "flux_limit",
                "flux_quantity": "flux_quantity",
                "max_rows": "max_rows",
                "allow_full_catalog": "allow_full_catalog",
                "vizier_host": "vizier_host",
                "row_selection": "row_selection",
                "load_duplicate_partners": "load_duplicate_partners",
                "source_sizes": "source_sizes",
            },
        ),
        vizier_id="J/ApJS/255/30",
        vizier_table="J/ApJS/255/30/comp",
        description=(
            "VLASS QL Ep.1: VLA Sky Survey Quick Look (Gordon et al. 2021). "
            "3 GHz, ~1.9M components in the authors' main sample (row "
            "selection main_sample), 2.5 arcsec resolution."
        ),
        # Gordon et al. 2021, Sect. 2.2, and VizieR note (9): tile overlaps put
        # some components in the table twice; DupFlag 1 marks the preferred
        # entry and 2 "is not the preferred version of this component". The
        # authors use only DupFlag < 2; loading a 2 counts its emission twice.
        required_row_rules=(
            VizierRowRule(
                column="DupFlag",
                keep_values=(0, 1),
                description=(
                    "Drop the non-preferred copy (DupFlag = 2) of a component "
                    "detected in two overlapping images (Gordon et al. 2021, "
                    "Sect. 2.2)."
                ),
            ),
        ),
        duplicate_partners=DuplicatePartnerRule(
            flag_column="DupFlag",
            preferred_value=1,
            other_value=2,
            radius_arcsec=2.0,
            empty_column="SCode",
            empty_value="E",
            description=(
                "Neighbouring Quick Look images overlap by about 2 arcmin, and "
                "'we use a 2'' search radius around each component to identify "
                "duplicates'; the preferred entry (DupFlag 1) is the one with "
                "the higher ratio of peak brightness to local rms (Gordon et al. "
                "2021, Sect. II.2)."
            ),
        ),
        row_selections={
            # VizieR note (11): MainSample "Suitable for most users, satisfies
            # Duplicate_flag < 2, Quality_flag = (0|4), S_Code != E" -- the
            # primary sample of Gordon et al. 2021, Sect. 3.4.
            "main_sample": VizierRowSelection(
                description=(
                    "The authors' main sample (MainSample = 1): unflagged "
                    "components plus those flagged only for peak > total flux, "
                    "excluding empty islands (Gordon et al. 2021, Sect. 3.4)."
                ),
                rules=(
                    VizierRowRule(
                        column="MainSample",
                        keep_values=(1,),
                        description="Keep rows with MainSample = 1.",
                    ),
                ),
                # MainSample is QualFlag 0 or 4 and not an empty island among
                # the DupFlag < 2 rows (VizieR note 11), the test a
                # non-preferred entry is held to.
                partner_rules=(
                    VizierRowRule(
                        column="QualFlag",
                        keep_values=(0, 4),
                        description="QualFlag 0 or 4 (VizieR note 11)",
                    ),
                    VizierRowRule(
                        column="SCode",
                        exclude_value="E",
                        allowed_values=("S", "C", "M", "E"),
                        description="Not an empty island, SCode != E (VizieR note 11)",
                    ),
                ),
            ),
            # Gordon et al. 2021, Sect. 2.3 and VizieR note (10): "to select
            # only the most reliable measurements, we recommend using
            # Quality flag == 0".
            "most_reliable": VizierRowSelection(
                description=(
                    "Only components with no quality flag (QualFlag = 0), the "
                    "authors' most reliable measurements (Gordon et al. 2021, "
                    "Sect. 2.3)."
                ),
                rules=(
                    VizierRowRule(
                        column="QualFlag",
                        keep_values=(0,),
                        description="Keep rows with QualFlag = 0.",
                    ),
                ),
            ),
            # Owner D26 item 3: the main sample's rules with the possible
            # sidelobes (bit 1) kept: only the sub-5-sigma bit (2) and empty
            # islands are dropped. Quality_flag is a bit sum (VLASS_QUALITY_BITS).
            "main_with_sidelobes": VizierRowSelection(
                description=(
                    "Components without the sub-5-sigma quality bit (QualFlag "
                    "0, 1, 4 or 5: unflagged, possible sidelobe, peak > total, "
                    "or both) and not empty islands: the authors' main sample "
                    "plus the possible sidelobes (Gordon et al. 2021, Sects. "
                    "II.3, III.4)."
                ),
                rules=(
                    VizierRowRule(
                        column="QualFlag",
                        keep_values=flag_values_without_bits(2, VLASS_QUALITY_MAX),
                        description=(
                            "QualFlag without bit 2 (peak below 5 times the "
                            "local rms): 0, 1, 4 or 5"
                        ),
                    ),
                    VizierRowRule(
                        column="SCode",
                        exclude_value="E",
                        allowed_values=("S", "C", "M", "E"),
                        description="Not an empty island, SCode != E",
                    ),
                ),
            ),
            "all": VizierRowSelection(
                description=(
                    "Every component, including quality-flagged components "
                    "and empty islands; non-preferred duplicates are still "
                    "dropped."
                ),
            ),
        },
        reference_url="https://ui.adsabs.harvard.edu/abs/2021ApJS..255...30G/abstract",
        ra_col="RAJ2000",
        dec_col="DEJ2000",
        fluxes={
            "integrated": CatalogFluxColumn(
                column="Ftot",
                unit="mJy",
                description=(
                    "Integrated flux density of the component, 2-4 GHz (Total_flux)"
                ),
            ),
            "peak": CatalogFluxColumn(
                column="Fpeak",
                unit="mJy/beam",
                description=("Peak brightness of the component, 2-4 GHz (Peak_flux)"),
            ),
        },
        freq_mhz=3000.0,
        sizes=CatalogSizes(
            major_col="DCMaj",
            minor_col="DCMin",
            pa_col="DCPA",
            description=(
                "Component axes after deconvolution from the VLASS beam, 0 "
                "where unresolved (VizieR DCMaj, DCMin, DCPA)"
            ),
        ),
        beam_fwhm_arcsec=2.5,
        footprint_asset="vlass.npz",
        footprint_hpx_sha256="9837fbc7885293f3f1f0c24dc3ee4a397c564333e4455f545e07d0212a5dd3bf",
    ),
    "lotss_dr1": VizierCatalogEntry(
        **_vizier_registry_identity("lotss_dr1"),
        vizier_id="J/A+A/622/A1",
        vizier_table="J/A+A/622/A1/lotssdr1",
        description=(
            "LoTSS DR1: LOFAR Two-metre Sky Survey (Shimwell et al. 2019). "
            "120-168 MHz, ~326k sources, 6 arcsec resolution."
        ),
        reference_url="https://ui.adsabs.harvard.edu/abs/2019A&A...622A...1S/abstract",
        ra_col="RAJ2000",
        dec_col="DEJ2000",
        fluxes={
            "integrated": CatalogFluxColumn(
                column="Sint",
                unit="mJy",
                description=("Total flux at 120-168 MHz"),
            ),
            "peak": CatalogFluxColumn(
                column="Speak",
                unit="mJy/beam",
                description=("Peak flux at 120-168 MHz, mJy/beam"),
            ),
        },
        freq_mhz=144.0,
        sizes=_LOTSS_SIZES,
        beam_fwhm_arcsec=6.0,
        footprint_asset="lotss_dr1.npz",
        footprint_hpx_sha256="11a514d25ed856858e57dfbb9761ba68ce30b63c83e842fbf10e836f4f698c6b",
    ),
    "lotss_dr2": VizierCatalogEntry(
        **_vizier_registry_identity("lotss_dr2"),
        vizier_id="J/A+A/659/A1",
        vizier_table="J/A+A/659/A1/catalog",
        description=(
            "LoTSS DR2: LOFAR Two-metre Sky Survey (Shimwell et al. 2022). "
            "120-168 MHz, ~4.4M sources, 27% of northern sky."
        ),
        reference_url="https://ui.adsabs.harvard.edu/abs/2022A&A...659A...1S/abstract",
        ra_col="RAJ2000",
        dec_col="DEJ2000",
        fluxes={
            "integrated": CatalogFluxColumn(
                column="SpeakTot",
                unit="mJy",
                description=(
                    "The total, integrated Stokes I flux density of the "
                    "source at the reference frequency (Total_flux)"
                ),
            ),
            "peak": CatalogFluxColumn(
                column="Speak",
                unit="mJy/beam",
                description=("The peak Stokes I flux density per beam (Peak_flux)"),
            ),
        },
        freq_mhz=144.0,
        sizes=_LOTSS_SIZES,
        beam_fwhm_arcsec=6.0,
        footprint_asset="lotss_dr2.npz",
        footprint_hpx_sha256="6e27704b7397103f4f25c2ede0ec58eeef7f003bdf40ad5bcd7a7aef905dc91a",
    ),
    "3c": VizierCatalogEntry(
        **_vizier_registry_identity("3c"),
        vizier_id="VIII/1A",
        vizier_table="VIII/1A/3cr",
        description=(
            "3CR: Revised Third Cambridge Catalogue (Bennett 1962). "
            "178 MHz, 328 sources. B1950 FK4 coords, converted to ICRS."
        ),
        reference_url="https://ui.adsabs.harvard.edu/abs/1962MmRAS..68..163B/abstract",
        ra_col="RA1950",
        dec_col="DE1950",
        fluxes={
            "integrated": CatalogFluxColumn(
                column="S178MHz",
                unit="Jy",
                description=(
                    "Flux density at 178 MHz (whole-source flux; the "
                    "catalogue publishes no peak brightness)"
                ),
            ),
        },
        freq_mhz=178.0,
        coords_sexagesimal=True,
        position_frames=("fk4",),
        beam_fwhm_arcsec=300.0,
    ),
    # --- GLEAM family ---
    "gleam_egc": VizierCatalogEntry(
        **_vizier_registry_identity("gleam_egc"),
        vizier_id="VIII/100/gleamegc",
        vizier_table="VIII/100/gleamegc",
        description=(
            "GLEAM EGC: MWA Extragalactic Catalogue (Hurley-Walker et al. 2017). "
            "72-231 MHz, ~307k sources. Per-source spectral indices."
        ),
        reference_url="https://ui.adsabs.harvard.edu/abs/2017MNRAS.464.1146H/abstract",
        ra_col="RAJ2000",
        dec_col="DEJ2000",
        fluxes={
            "integrated": CatalogFluxColumn(
                column="Fintfit200",
                unit="Jy",
                fallback_column="Fintwide",
                description=(
                    "Fitted 200 MHz integrated flux density (Fintfit200); where "
                    "the spectral fit is missing, the wideband image's "
                    "integrated flux Fintwide"
                ),
            ),
            "peak": CatalogFluxColumn(
                column="Fpwide",
                unit="Jy/beam",
                description=("Peak flux in the wideband (170-231 MHz) image, Jy/beam"),
            ),
        },
        spectral_index=_GLEAM_ALPHA,
        freq_mhz=200.0,
        beam_fwhm_arcsec=120.0,
        footprint_asset="gleam_egc.npz",
        footprint_hpx_sha256="5013b70ea57373c273d2a2ed3fcc6d6527d8baf86e4d8bf0e39f25305c4b7639",
    ),
    "gleam_x_dr1": VizierCatalogEntry(
        **_vizier_registry_identity("gleam_x_dr1"),
        vizier_id="VIII/110/catalog",
        vizier_table="VIII/110/catalog",
        description=(
            "GLEAM-X DR1: MWA Extended DR1 (Hurley-Walker et al. 2022). "
            "72-231 MHz, ~79k sources, higher resolution than GLEAM."
        ),
        reference_url="https://ui.adsabs.harvard.edu/abs/2022PASA...39...35H/abstract",
        ra_col="RAJ2000",
        dec_col="DEJ2000",
        fluxes={
            "integrated": CatalogFluxColumn(
                column="Fintfit200-SP",
                unit="Jy",
                fallback_column="Fintwide",
                description=(
                    "Fitted 200 MHz integrated flux density (Fintfit200-SP); where "
                    "the spectral fit is missing, the wideband image's "
                    "integrated flux Fintwide"
                ),
            ),
            "peak": CatalogFluxColumn(
                column="Fpwide",
                unit="Jy/beam",
                description=("Peak flux in the wideband (170-231 MHz) image, Jy/beam"),
            ),
        },
        spectral_index=_GLEAM_X_ALPHA,
        freq_mhz=200.0,
        beam_fwhm_arcsec=45.0,
        footprint_asset="gleam_x_dr1.npz",
        footprint_hpx_sha256="22c53c6e9c3b6037bacea4983475ab98d8378acf899a092776e8dc74926d599d",
    ),
    "gleam_x_dr2": VizierCatalogEntry(
        **_vizier_registry_identity("gleam_x_dr2"),
        vizier_id="VIII/113/catalog2",
        vizier_table="VIII/113/catalog2",
        description=(
            "GLEAM-X DR2: MWA Extended DR2 (Ross et al. 2024). "
            "72-231 MHz, ~625k sources, South Galactic Pole."
        ),
        reference_url="https://ui.adsabs.harvard.edu/abs/2024PASA...41...54R/abstract",
        ra_col="RAJ2000",
        dec_col="DEJ2000",
        fluxes={
            "integrated": CatalogFluxColumn(
                column="Fintfit200-SP",
                unit="Jy",
                fallback_column="Fintwide",
                description=(
                    "Fitted 200 MHz integrated flux density (Fintfit200-SP); where "
                    "the spectral fit is missing, the wideband image's "
                    "integrated flux Fintwide"
                ),
            ),
            "peak": CatalogFluxColumn(
                column="Fpwide",
                unit="Jy/beam",
                description=("Peak flux in the wideband (170-231 MHz) image, Jy/beam"),
            ),
        },
        spectral_index=_GLEAM_X_ALPHA,
        freq_mhz=200.0,
        beam_fwhm_arcsec=45.0,
        footprint_asset="gleam_x_dr2.npz",
        footprint_hpx_sha256="b11446f754f9d974da11aa4e894626671156c88f6f5b37e6cd14d6be97158b6c",
    ),
    "gleam_gal": VizierCatalogEntry(
        **_vizier_registry_identity("gleam_gal"),
        vizier_id="VIII/102/gleamgal",
        vizier_table="VIII/102/gleamgal",
        description=(
            "GLEAM Galactic Plane: MWA Galactic component (Hurley-Walker et al. 2019). "
            "72-231 MHz, ~22k sources, |b| < 10 deg."
        ),
        reference_url="https://ui.adsabs.harvard.edu/abs/2019PASA...36...47H/abstract",
        ra_col="RAJ2000",
        dec_col="DEJ2000",
        fluxes={
            "integrated": CatalogFluxColumn(
                column="Fintfit200",
                unit="Jy",
                fallback_column="Fintwide",
                description=(
                    "Fitted 200 MHz integrated flux density (Fintfit200); where "
                    "the spectral fit is missing, the wideband image's "
                    "integrated flux Fintwide"
                ),
            ),
            "peak": CatalogFluxColumn(
                column="Fpwide",
                unit="Jy/beam",
                description=("Peak flux in the wideband (170-231 MHz) image, Jy/beam"),
            ),
        },
        spectral_index=_GLEAM_ALPHA,
        freq_mhz=200.0,
        beam_fwhm_arcsec=120.0,
        footprint_asset="gleam_gal.npz",
        footprint_hpx_sha256="d3f59d09fd38c0728aa373001005efcfdc1fd2c627a908d13ec9a83455c374b7",
    ),
    # --- MALS family ---
    # The DR1 table (735,646 rows) is the SPW2 catalogue (495,325 sources at
    # 1006.0 MHz) followed by the SPW9 catalogue (240,321 sources at
    # 1380.9 MHz) of Deka et al. 2024, each listing a source once per pointing
    # in which it was detected. A load therefore reads one spectral window
    # (``row_selection``) and takes each source and each piece of sky from one
    # pointing (the window's own ``repeat_detections``: its images' footprint
    # and noise differ); each row's ``Freq`` is its ``ref_freq``.
    "mals_dr1": VizierCatalogEntry(
        **_vizier_registry_identity(
            "mals_dr1",
            config_fields={
                "flux_limit": "flux_limit",
                "flux_quantity": "flux_quantity",
                "release": "release",
                "max_rows": "max_rows",
                "allow_full_catalog": "allow_full_catalog",
                "vizier_host": "vizier_host",
                "row_selection": "row_selection",
                "coverage_noise_ratio": "coverage_noise_ratio",
                "winner_noise_ratio": "winner_noise_ratio",
                "flagged_pointings": "flagged_pointings",
                "max_pointing_noise_ujy": "max_pointing_noise_ujy",
            },
        ),
        vizier_id="J/ApJS/270/33",
        vizier_table="J/ApJS/270/33/catalog",
        flagged_images=tuple(
            FlaggedImage(
                name=name,
                flag=flag,
                selections=windows,
                reason=(
                    "unusually high rms in the SPW2 images (Deka et al. 2024, "
                    "Sect. 5.2.1, Table 5)"
                    if flag == "*"
                    else "extreme flux density offsets, ~30% median (Deka et "
                    "al. 2024, Sects. 4.2, 5.3, Table 5)"
                ),
            )
            for name, flag, windows in MALS_DR1_FLAGGED_POINTINGS
        ),
        description=(
            "MALS DR1: MeerKAT Absorption Line Survey (Deka et al. 2024), "
            "391 L-band pointings imaged in two spectral windows: SPW2 at "
            "1006.0 MHz (495,325 sources, 2289 deg2) and SPW9 at 1380.9 MHz "
            "(240,321 sources, 1132 deg2). One window is loaded at a time, "
            "each row at its own catalogued frequency, and each source and "
            "each piece of sky is loaded from one pointing."
        ),
        reference_url="https://ui.adsabs.harvard.edu/abs/2024ApJS..270...33D/abstract",
        ra_col="RAJ2000",
        dec_col="DEJ2000",
        fluxes={
            "integrated": CatalogFluxColumn(
                column="Flux",
                unit="mJy",
                description=(
                    "Total integrated flux density of the source from its "
                    "Gaussian components (total_flux)"
                ),
            ),
            "peak": CatalogFluxColumn(
                column="FluxPk",
                unit="mJy/beam",
                description=("Peak flux density of the source (peak_flux)"),
            ),
        },
        spectral_index=CatalogSpectralIndex(
            column="SpMALS",
            error_col="e_SpMALS",
            description=(
                "Spectral index from the MALS narrowband fluxes and literature "
                "measurements (spectral_index_mals_lit), present for about 10% "
                "of rows"
            ),
        ),
        # SPW2's; each selection (spectral window) names its own frequency.
        freq_mhz=1006.0,
        freq_col="Freq",
        beam_fwhm_arcsec=8.0,
        row_selections={
            "spw2": VizierRowSelection(
                description=(
                    "The SPW2 catalogue, SPW/WB = LSPW_2 (976.4-1036.5 MHz; "
                    "continuum image reference frequency 1006.0 MHz, per-row "
                    "Freq 1005.88-1006.14 MHz). The paper's reference "
                    "catalogue: 495,325 sources over 2289 deg2, the one its "
                    "spectral indices are reported in (Deka et al. 2024, "
                    "Sects. 2 and 5.2)."
                ),
                rules=(
                    VizierRowRule(
                        column="SPW/WB",
                        keep_values=("LSPW_2",),
                        description="SPW/WB = LSPW_2 (VizieR note 2: SPW2)",
                    ),
                ),
                freq_mhz=1006.0,
                repeat_detections=_mals_dr1_repeats(
                    window="SPW2",
                    semi_axes_arcsec=(4920.0, 5146.0),
                    sigma20=MALS_DR1_SIGMA20_SPW2,
                ),
                footprint_asset="mals_dr1_spw2.npz",
                footprint_hpx_sha256="c1f0fd0eb0aa27b964f8afc2ec3547e15413d6c74faa99271381f0fccd2a6762",
            ),
            "spw9": VizierRowSelection(
                description=(
                    "The SPW9 catalogue, SPW/WB = LSPW_9 (1350.9-1411.0 MHz; "
                    "continuum image reference frequency 1380.9 MHz, per-row "
                    "Freq 1380.75-1381.11 MHz): 240,321 sources over 1132 "
                    "deg2, the window the paper checks against NVSS for "
                    "astrometry and flux scale (Deka et al. 2024, Sects. 2, 4)."
                ),
                rules=(
                    VizierRowRule(
                        column="SPW/WB",
                        keep_values=("LSPW_9",),
                        description="SPW/WB = LSPW_9 (VizieR note 2: SPW9)",
                    ),
                ),
                freq_mhz=1380.9,
                repeat_detections=_mals_dr1_repeats(
                    window="SPW9",
                    semi_axes_arcsec=(3465.0, 3618.0),
                    sigma20=MALS_DR1_SIGMA20_SPW9,
                ),
                footprint_asset="mals_dr1_spw9.npz",
                footprint_hpx_sha256="d10394f418dcd2648c91ce1789a4edca3a79e29a41526520fc1e0252689a5975",
            ),
        },
    ),
    # The DR2 table (971,980 rows) is the wideband catalogue of Wagenveld et
    # al. 2024: one PyBDSF source per row and per pointing that detected it,
    # 58,122 rows flagged as false detections (``Real = false``). A load keeps
    # the real rows (``row_selection``), each at its image's ``RefFreq``, and
    # each source and each piece of sky from one pointing
    # (``repeat_detections``).
    "mals_dr2": VizierCatalogEntry(
        **_vizier_registry_identity(
            "mals_dr2",
            config_fields={
                "flux_limit": "flux_limit",
                "flux_quantity": "flux_quantity",
                "release": "release",
                "max_rows": "max_rows",
                "allow_full_catalog": "allow_full_catalog",
                "vizier_host": "vizier_host",
                "row_selection": "row_selection",
                "coverage_noise_ratio": "coverage_noise_ratio",
                "winner_noise_ratio": "winner_noise_ratio",
            },
        ),
        vizier_id="J/A+A/690/A163",
        vizier_table="J/A+A/690/A163/all",
        description=(
            "MALS DR2: MeerKAT Absorption Line Survey wideband continuum "
            "catalogue (Wagenveld et al. 2024), 391 L-band pointings imaged "
            "at a central frequency of 1.27 GHz, 971,980 rows over 4344 deg2, "
            "depth 10 uJy/beam. The row selection states whether rows flagged "
            "as false detections load, each row loads at its image's own reference "
            "frequency, and each source and each piece of sky is loaded from "
            "one pointing."
        ),
        reference_url="https://ui.adsabs.harvard.edu/abs/2024A&A...690A.163W/abstract",
        ra_col="RAJ2000",
        dec_col="DEJ2000",
        fluxes={
            "integrated": CatalogFluxColumn(
                column="FluxTot",
                unit="mJy",
                description=(
                    "Total flux density of the Gaussian components (Total_flux)"
                ),
            ),
            "peak": CatalogFluxColumn(
                column="FluxP",
                unit="mJy/beam",
                description=("Peak flux density (Peak_flux)"),
            ),
        },
        spectral_index=CatalogSpectralIndex(
            column="SpIndex",
            error_col="e_SpIndex",
            screening=IndexScreening(
                peak_col="FluxP",
                noise_col="Islrms",
                distance_col="DistPtg",
                fallback_col="SpIndexfit",
                fallback_error_col="e_SpIndexfit",
                failed_fit_error=-999.0,
                description=(
                    "Wagenveld et al. 2024: S/N is Peak_flux / Isl_rms (Sect. "
                    "2.1.2); below S/N 50 the spectral-window fit "
                    "(Spectral_index_spwfit) is the recommended index, flagged "
                    "-999 in its error where the fit failed (Sect. 2.1.5); "
                    "caution beyond about a degree from the pointing centre "
                    "(Sect. 2.1.1). The suggested criteria: "
                    "min_signal_to_noise 50, max_pointing_distance_arcmin 60."
                ),
            ),
            description=(
                "Spectral index from the wideband MFS image (Spectral_index), "
                "with its error"
            ),
        ),
        # The paper's central frequency of the wideband images; each row's
        # ``ref_freq`` is its own ``RefFreq``.
        freq_mhz=1270.0,
        freq_col="RefFreq",
        beam_fwhm_arcsec=8.0,
        row_selections={
            "real": VizierRowSelection(
                description=(
                    "Rows with Real = true. The catalogue flags as false "
                    "detections (Real = false) the sources within 10 "
                    "restoring-beam major axes of a bright source whose peak "
                    "flux density is below 5% of that source's, artefacts "
                    "that PyBDSF mistakenly extracts around bright sources: "
                    "58,122 rows (6%), 76% of them at S/N < 8. The paper "
                    "removes them from its own analysis sample (Wagenveld et "
                    "al. 2024, Sects. 2.1.4, 2.1.6 and 4.1)."
                ),
                rules=(_MALS_DR2_REAL,),
                footprint_asset="mals_dr2.npz",
                footprint_hpx_sha256="29574f977d475601da2227dc9a36efc706982445346789af154d75d93eed61f9",
            ),
            "real_within_1.1deg": VizierRowSelection(
                description=(
                    "Rows with Real = true within 66 arcmin (1.1 deg) of their "
                    "pointing centre, the paper's own sample: 'we limit the "
                    "inclusion of sources out to a radius of 1.1 deg from "
                    "each MALS pointing centre ... With this cut and false "
                    "detections removed, we are left with 780,224 sources' "
                    "(Wagenveld et al. 2024, Sect. 4.1), where the primary "
                    "beam is above 5%. It drops the sky that only the outer "
                    "parts of the images cover, where fluxes read high."
                ),
                rules=(
                    _MALS_DR2_REAL,
                    VizierRowRule(
                        column="DistPtg",
                        max_value=66.0,
                        description=(
                            "DistPtg <= 66 arcmin (Wagenveld et al. 2024, "
                            "Sect. 4.1: 1.1 deg from the pointing centre)"
                        ),
                    ),
                ),
                footprint_asset="mals_dr2_within_1p1deg.npz",
                footprint_hpx_sha256="9dfac194db7bb8edeaa9b7dcc27855c8fcc995654fb7fed4c4585464f7b48e94",
            ),
            "all": VizierRowSelection(
                description=(
                    "Every row, including the 58,122 the catalogue flags as "
                    "false detections (Real = false). The flag is a "
                    "position-and-brightness heuristic around bright sources "
                    "(Wagenveld et al. 2024, Sect. 2.1.4), so it can also "
                    "flag a faint real source near a bright one."
                ),
                footprint_asset="mals_dr2.npz",
                footprint_hpx_sha256="29574f977d475601da2227dc9a36efc706982445346789af154d75d93eed61f9",
            ),
        },
        outer_flux_report=OuterFluxReport(
            column="DistPtg",
            max_value=66.0,
            unit="arcmin",
            statement=(
                "where fluxes read high, outside the 1.1 deg the paper's own "
                "sample keeps (Wagenveld et al. 2024, Sect. 4.1)"
            ),
        ),
        repeat_detections=VizierRepeatDetections(
            image_col="Pointing",
            radius_arcsec=8.0,
            preferred_min_col="DistPtg",
            extended_col="SCode",
            extended_values=("M",),
            size_col="MajFWHM",
            size_fraction=1.0,
            image_centres=MALS_DR2_POINTINGS,
            # 6000 x 6000 pixels of 2 arcsec (Wagenveld et al. 2024, Sect. 2);
            # every row lies within it in its own image's SIN plane.
            image_half_side_arcsec=6000.0,
            image_noise=MALS_DR2_SIGMA20,
            claim_noise_ratio=5.0,
            description=(
                "The catalogue lists a source once per pointing that detected "
                "it ('The catalogue structure matches the one defined for "
                "MALS DR1', Sect. 2.1.6), and no column links the repeats. "
                "Rows of different pointings are one source within 8 arcsec, "
                "the closest two real single-Gaussian rows of one image come "
                "(8.33 arcsec), or, for a multi-Gaussian (SCode = M) row, "
                "within its fitted major axis MajFWHM; a group keeps the rows "
                "of the pointing whose detection is nearest its pointing "
                "centre (smallest DistPtg; ties: pointing name first). A row "
                "is also dropped when another pointing's 3.3 x 3.3 deg image "
                "covers it, that pointing's centre is nearer, its sigma20 is "
                "at most 5 times that of the row's own pointing, and it has no "
                "row in the row's group: far from its centre an "
                "image lists a bright source as several rows 20-75 arcsec "
                "from where the nearer image lists it, which no match radius "
                "links, while a much noisier image lists little of the sky it "
                "covers (sigma20: 'the rms value at 20% of the cumulative rms "
                "coverage', uJy/beam, Sect. 2.2 and Table B.1; one value per "
                "pointing). Each Pointing name is its centre (it equals "
                "DistPtg to 0.74 arcsec on every row)."
            ),
        ),
    ),
}

# =============================================================================
# RACS catalogs (CASDA TAP)
# =============================================================================

RACS_CATALOGS: dict[str, RacsCatalogEntry] = {
    "low": RacsCatalogEntry(
        alias="racs_low",
        alias_defaults={"band": "low"},
        freq_mhz=887.5,
        tables={
            "sources": RacsTable(
                tap_tables=(
                    "AS110.racs_dr1_sources_galacticcut_v2021_08_v02",
                    "AS110.racs_dr1_sources_galacticregion_v2021_08_v02",
                ),
                fluxes={
                    "integrated": CatalogFluxColumn(
                        column="total_flux_source",
                        unit="mJy",
                        description="Total flux density (total_flux_source, mJy)",
                    ),
                    "peak": CatalogFluxColumn(
                        column="peak_flux",
                        unit="mJy/beam",
                        description="Peak flux density (peak_flux, mJy/beam)",
                    ),
                },
                description=(
                    "Source catalogue (Hale et al. 2021), outside and inside "
                    "|b| = 5 deg, version v02 of 2021-08"
                ),
            ),
            "components": RacsTable(
                tap_tables=(
                    "AS110.racs_dr1_gaussians_galacticcut_v2021_08_v02",
                    "AS110.racs_dr1_gaussians_galacticregion_v2021_08_v02",
                ),
                fluxes={
                    "integrated": CatalogFluxColumn(
                        column="total_flux_gaussian",
                        unit="mJy",
                        description="Total flux density (total_flux_gaussian, mJy)",
                    ),
                    "peak": CatalogFluxColumn(
                        column="peak_flux",
                        unit="mJy/beam",
                        description="Peak flux density (peak_flux, mJy/beam)",
                    ),
                },
                description=(
                    "Gaussian-component catalogue (Hale et al. 2021), outside "
                    "and inside |b| = 5 deg, version v02 of 2021-08"
                ),
            ),
        },
        description=(
            "RACS-Low DR1: ASKAP 887.5 MHz first all-sky survey "
            "(McConnell et al. 2020). ~2.1M sources, dec -80 to +30 deg."
        ),
        reference_url="https://ui.adsabs.harvard.edu/abs/2020PASA...37...48M/abstract",
        beam_fwhm_arcsec=25.0,
        footprint_asset="racs_low.npz",
        footprint_hpx_sha256="3a846c5534aa72ad6ad72ee793962e16b3fe89e8c3570d85024d684dd4a2c8a8",
    ),
    "mid": RacsCatalogEntry(
        alias="racs_mid",
        alias_defaults={"band": "mid"},
        freq_mhz=1367.5,
        tables={
            "sources": RacsTable(
                tap_tables=("AS110.racs_mid_sources_v01",),
                fluxes={
                    "integrated": CatalogFluxColumn(
                        column="total_flux",
                        unit="mJy",
                        description="Total flux density (total_flux, mJy)",
                    ),
                    "peak": CatalogFluxColumn(
                        column="peak_flux",
                        unit="mJy/beam",
                        description="Peak flux density (peak_flux, mJy.beam-1)",
                    ),
                },
                description="Source catalogue at native resolution, v01",
            ),
            "components": RacsTable(
                tap_tables=("AS110.racs_mid_components_v01",),
                fluxes={
                    "integrated": CatalogFluxColumn(
                        column="total_flux",
                        unit="mJy",
                        description="Total flux density (total_flux, mJy)",
                    ),
                    "peak": CatalogFluxColumn(
                        column="peak_flux",
                        unit="mJy/beam",
                        description="Peak flux density (peak_flux, mJy.beam-1)",
                    ),
                },
                description="Gaussian-component catalogue at native resolution, v01",
            ),
        },
        description=(
            "RACS-Mid DR1: ASKAP 1367.5 MHz survey "
            "(Duchesne et al. 2024). Dec south of +49 deg."
        ),
        reference_url="https://ui.adsabs.harvard.edu/abs/2024PASA...41....3D/abstract",
        beam_fwhm_arcsec=10.0,
        footprint_asset="racs_mid.npz",
        footprint_hpx_sha256="bdd22eb81f1d7c9a710d7efa49202bfa01afa4f02ee9cdf0bd70c9374094dc75",
    ),
    "high": RacsCatalogEntry(
        alias="racs_high",
        alias_defaults={"band": "high"},
        freq_mhz=1655.5,
        tables={
            "sources": RacsTable(
                tap_tables=("AS110.racs_high_sources_v01",),
                fluxes={
                    "integrated": CatalogFluxColumn(
                        column="total_flux",
                        unit="mJy",
                        description="Total flux density (total_flux, mJy)",
                    ),
                    "peak": CatalogFluxColumn(
                        column="peak_flux",
                        unit="mJy/beam",
                        description="Peak flux density (peak_flux, mJy.beam-1)",
                    ),
                },
                description="Source catalogue at native resolution, v01",
            ),
            "components": RacsTable(
                tap_tables=("AS110.racs_high_components_v01",),
                fluxes={
                    "integrated": CatalogFluxColumn(
                        column="total_flux",
                        unit="mJy",
                        description="Total flux density (total_flux, mJy)",
                    ),
                    "peak": CatalogFluxColumn(
                        column="peak_flux",
                        unit="mJy/beam",
                        description="Peak flux density (peak_flux, mJy.beam-1)",
                    ),
                },
                description="Gaussian-component catalogue at native resolution, v01",
            ),
        },
        description=(
            "RACS-High DR1: ASKAP 1655.5 MHz survey "
            "(Duchesne et al. 2025). ~2.7M sources, 99.2% reliability."
        ),
        reference_url="https://ui.adsabs.harvard.edu/abs/2025PASA...42...38D/abstract",
        beam_fwhm_arcsec=8.0,
        footprint_asset="racs_high.npz",
        footprint_hpx_sha256="fb88b0b839d836767d5ae246fe82788834ea77a5b96091b0deccf0ff5d57d6cf",
    ),
}
