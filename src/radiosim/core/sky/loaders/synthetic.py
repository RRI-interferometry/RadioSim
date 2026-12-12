"""Synthetic sky-model loaders.

Optional ``region`` arguments use the client-side convention: sources or
maps are generated first, then trimmed to the requested sky region.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from importlib import import_module
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from ..containers import (
    MonopoleConvention,
    SkyProvenance,
    SourceSubtractionStatus,
)
from ..containers.constants import (
    DEFAULT_CONFUSION_SPECTRAL_INDEX_DIST,
    BrightnessConversion,
)
from ..containers.model import SkyFormat, _coerce_format
from ..registry import loader_registry
from ..support.dnds import DNDSModel, resolve_dn_ds
from ..support.provenance_coverage import coverage_provenance
from ..support.random_streams import population_generator

if TYPE_CHECKING:
    from radiosim.core.precision import PrecisionConfig

    from ..containers.model import SkyModel
    from ..operations.region import SkyRegion

logger = logging.getLogger(__name__)

#: Bounds of the spectral indices ``poisson_confusion`` draws.
CONFUSION_SPECTRAL_INDEX_BOUNDS = (-2.5, 0.5)


@loader_registry.register_loader(
    "test_sources",
    config_section="test_sources",
    use_flag="use_test_sources",
    category="synthetic",
    aliases={"test": {}, "test_healpix": {"representation": "healpix_map"}},
    config_fields=[
        "num_sources",
        "distribution",
        "seed",
        "flux_min",
        "flux_max",
        "dec_deg",
        "dec_range_deg",
        "spectral_index",
        "reference_frequency_hz",
        "representation",
        "nside",
        "polarization_fraction",
        "polarization_angle_deg",
        "stokes_v_fraction",
    ],
)
def load_test_sources(
    num_sources: int = 100,
    flux_min: float | None = None,
    flux_max: float | None = None,
    dec_deg: float = -30.0,
    spectral_index: float = 0.0,
    distribution: str = "uniform",
    seed: int | None = None,
    dec_range_deg: float | None = None,
    representation: str = "point_sources",
    nside: int = 64,
    frequencies: Sequence[float] | np.ndarray | None = None,
    reference_frequency_hz: float | None = None,
    brightness_conversion: str = "rayleigh-jeans",
    *,
    precision: PrecisionConfig,
    polarization_fraction: float = 0.0,
    polarization_angle_deg: float = 0.0,
    stokes_v_fraction: float = 0.0,
    region: SkyRegion | None = None,
    memmap_path: str | None = None,
    provenance: SkyProvenance | None = None,
) -> SkyModel:
    """Generate synthetic test sources in point or HEALPix form.

    The sources come from :func:`create_test_sources`: ``distribution="uniform"``
    is a deterministic ring at ``dec_deg``; ``distribution="random"`` draws
    positions uniform on the sphere (``sin(dec)`` uniform) inside the band
    ``[max(-90, dec_deg - w), min(90, dec_deg + w)]``, ``w = dec_range_deg``
    (default 10 deg), with flux uniform on ``[flux_min, flux_max]`` (1 to 10 Jy
    when neither bound is given; giving only one is an error).
    Every source has the spectrum
    ``S(nu) = S (nu / reference_frequency_hz) ** spectral_index``; a nonzero
    ``spectral_index`` needs ``reference_frequency_hz``, and the default is
    flat. ``polarization_fraction`` and the signed ``stokes_v_fraction`` must
    satisfy ``p**2 + v**2 <= 1``. ``representation="healpix_map"`` then rasterizes the catalog at
    ``nside`` over ``frequencies``, with the same spectrum.

    Raises
    ------
    ValueError
        If only one of ``flux_min`` and ``flux_max`` is given or
        ``flux_min`` exceeds ``flux_max``, if HEALPix
        output is requested without ``frequencies``, or for any argument
        :func:`create_test_sources` refuses.
    """
    from ..operations.factories import create_test_sources
    from ..operations.operations import materialize_healpix_model
    from ..support.frequencies import validate_observation_frequencies

    brightness = BrightnessConversion(brightness_conversion)
    if flux_min is not None and flux_max is not None:
        if flux_min > flux_max:
            raise ValueError(
                f"test_sources got flux_min={flux_min!r} above "
                f"flux_max={flux_max!r}. Give the lower bound as flux_min."
            )
        flux_range = (flux_min, flux_max)
    elif flux_min is None and flux_max is None:
        flux_range = (1.0, 10.0)
    else:
        given, missing = (
            ("flux_min", "flux_max") if flux_max is None else ("flux_max", "flux_min")
        )
        raise ValueError(
            f"test_sources got {given}={flux_min if flux_max is None else flux_max!r} "
            f"without {missing}. Give both flux bounds, or neither for 1 to 10 Jy."
        )
    sky = create_test_sources(
        num_sources=num_sources,
        flux_range=flux_range,
        dec_deg=dec_deg,
        spectral_index=spectral_index,
        distribution=distribution,
        seed=seed,
        dec_range_deg=dec_range_deg,
        brightness_conversion=brightness,
        precision=precision,
        polarization_fraction=polarization_fraction,
        polarization_angle_deg=polarization_angle_deg,
        stokes_v_fraction=stokes_v_fraction,
        reference_frequency=reference_frequency_hz,
    )

    if region is not None:
        sky = sky.filter_region(region)

    if provenance is not None:
        sky = sky.replace(provenance=provenance)

    target = _coerce_format(representation)
    if target == SkyFormat.HEALPIX:
        if frequencies is None:
            raise ValueError(
                "load_test_sources requires explicit 'frequencies' in Hz for "
                "HEALPix output."
            )
        frequencies = validate_observation_frequencies(
            frequencies,
            label="load_test_sources frequencies",
        )
        sky = materialize_healpix_model(
            sky,
            nside=nside,
            frequencies=frequencies,
            memmap_path=memmap_path,
            clear_other=True,
        )

    return sky


# =============================================================================
# Poisson confusion loader
# =============================================================================


def _region_area_sr(region: SkyRegion | None) -> float:
    """Return the solid angle (sr) covered by ``region``.

    Delegates to ``region.area_sr()``, which is the closed form for a sky
    circle, coordinate range or sky rectangle and the exact union solid angle
    for a union. When ``region`` is
    None, returns the full-sphere ``4π`` sr.
    """
    if region is None:
        return 4.0 * np.pi
    return float(region.area_sr())


def _bounded_spectral_indices(
    n: int,
    dist: tuple[float, float],
    rule: str | None,
    rng: np.random.Generator,
) -> tuple[np.ndarray, int]:
    """Draw ``n`` indices from ``N(mean, sigma)`` held to the confusion bounds.

    Returns them and how many of the normal draws fell outside. Those become
    the nearer bound (``"clip"``) or a new draw from the truncated normal
    (``"truncate"``), which leaves the whole sample truncated-normal. Without
    a ``rule`` a draw outside raises, since the two give different samples.
    """
    mean, sigma = (float(value) for value in dist)
    low, high = CONFUSION_SPECTRAL_INDEX_BOUNDS
    if rule is not None and rule not in ("clip", "truncate"):
        raise ValueError(
            f"spectral_index_bounds must be 'clip' or 'truncate', got {rule!r}."
        )
    alpha = rng.normal(mean, sigma, size=n) if sigma > 0 else np.full(n, mean)
    outside = (alpha < low) | (alpha > high)
    n_outside = int(np.count_nonzero(outside))
    if not n_outside:
        return alpha, 0
    if rule is None:
        raise ValueError(
            f"{n_outside} of {n} spectral indices drawn from N({mean:g}, {sigma:g}) "
            f"lie outside [{low:g}, {high:g}]. State spectral_index_bounds: 'clip' "
            "(each becomes the nearer bound) or 'truncate' (redrawn, so the sample "
            "is a truncated normal). There is no default."
        )
    if rule == "clip":
        alpha = np.clip(alpha, low, high)
    elif sigma > 0:
        # scipy ships no type information; loaded by name it is typed ``Any``.
        scipy_stats: Any = import_module("scipy.stats")
        redrawn: np.ndarray = scipy_stats.truncnorm.rvs(
            (low - mean) / sigma,
            (high - mean) / sigma,
            loc=mean,
            scale=sigma,
            size=n_outside,
            random_state=rng,
        )
        alpha[outside] = np.clip(redrawn, low, high)
    else:
        raise ValueError(
            f"spectral_index_bounds='truncate' cannot truncate the single index "
            f"{mean:g} (sigma = 0), which lies outside [{low:g}, {high:g}]."
        )
    return alpha, n_outside


def _sample_points_on_region(
    n: int,
    region: SkyRegion | None,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw ``n`` positions uniformly on the unit sphere (optionally inside ``region``).

    Returns ``(ra_rad, dec_rad)``.  Positions outside ``region`` are rejected
    and re-drawn until ``n`` accepted samples have been produced.  A cap of
    100× ``n`` trial draws is enforced to avoid infinite loops on degenerate
    regions.
    """
    if n <= 0:
        empty = np.zeros(0, dtype=np.float64)
        return empty, empty

    accepted_ra = np.empty(0, dtype=np.float64)
    accepted_dec = np.empty(0, dtype=np.float64)
    if region is None:
        coverage_fraction = 1.0
        trial_cap = max(100 * n, 1_000_000)
    else:
        coverage_fraction = max(
            float(region.area_sr() / (4.0 * np.pi)),
            1.0e-6,
        )
        trial_cap = max(int(np.ceil(20.0 * n / coverage_fraction)), 1_000_000)
    total_trials = 0

    while accepted_ra.size < n:
        remaining = max(n - accepted_ra.size, 1)
        if region is None:
            n_try = remaining
        else:
            expected_needed = int(np.ceil(1.5 * remaining / coverage_fraction))
            n_try = min(max(expected_needed, 4096), 1_000_000)
        # Uniform on the sphere: u ∈ [0, 1) → dec = arcsin(2u − 1).
        u_dec = rng.uniform(0.0, 1.0, size=n_try)
        dec = np.arcsin(2.0 * u_dec - 1.0)
        ra = rng.uniform(0.0, 2.0 * np.pi, size=n_try)
        if region is None:
            accepted_ra = np.concatenate([accepted_ra, ra])
            accepted_dec = np.concatenate([accepted_dec, dec])
        else:
            inside = region.contains(ra, dec)
            accepted_ra = np.concatenate([accepted_ra, ra[inside]])
            accepted_dec = np.concatenate([accepted_dec, dec[inside]])
        total_trials += n_try
        if total_trials > trial_cap and accepted_ra.size < n:
            raise RuntimeError(
                "Region-constrained sampling did not reach the requested "
                f"count ({accepted_ra.size}/{n} after {total_trials} trials)."
            )

    return accepted_ra[:n], accepted_dec[:n]


@loader_registry.register_loader(
    "poisson_confusion",
    config_section="poisson_confusion",
    use_flag="use_poisson_confusion",
    category="synthetic",
    aliases={"confusion_background": {}},
    config_fields=[
        "flux_range_jy",
        "reference_frequency",
        "dn_ds",
        "area_sr",
        "representation",
        "nside",
        "seed",
        "spectral_index_dist",
        "spectral_index_bounds",
    ],
)
def load_poisson_confusion(
    *,
    flux_range_jy: tuple[float, float],
    reference_frequency: float,
    dn_ds: str | DNDSModel = "franzen2019_gleam_154mhz",
    area_sr: float | None = None,
    region: SkyRegion | None = None,
    representation: str = "point_sources",
    nside: int = 64,
    frequencies: Sequence[float] | np.ndarray | None = None,
    seed: int | None = None,
    spectral_index_dist: tuple[float, float] = DEFAULT_CONFUSION_SPECTRAL_INDEX_DIST,
    spectral_index_bounds: Literal["clip", "truncate"] | None = None,
    brightness_conversion: str = "rayleigh-jeans",
    precision: PrecisionConfig,
    memmap_path: str | None = None,
) -> SkyModel:
    """Sample a Poisson realisation of the sub-threshold confusion background.

    Fills the flux band ``flux_range_jy`` at ``reference_frequency`` using
    a validated differential-count model ``dN/dS``. The expected source count
    in the band is ``λ = ∫ dN/dS · dS · area_sr``; the actual count is drawn
    from ``Poisson(λ)``.  Fluxes are sampled from the validated ``dN/dS`` PDF
    via inverse-CDF sampling, positions drawn uniformly on the sphere
    (restricted by ``region`` if supplied), and spectral indices from a normal
    ``N(mean, σ)`` held to ``[-2.5, +0.5]`` as ``spectral_index_bounds`` states.

    Parameters
    ----------
    flux_range_jy
        ``(S_min, S_max)`` band in Jy at ``reference_frequency``.
    reference_frequency
        Frequency (Hz) at which ``flux_range_jy`` is evaluated.  Must match the
        model's calibration frequency exactly.
    dn_ds
        Validated preset name or validated :class:`DNDSModel`.
    area_sr
        Sphere area to populate.  Defaults to the solid angle of ``region``
        (``region.area_sr()``, or ``4π`` when ``region`` is None).
    region
        Optional :class:`SkyRegion` restricting the position draw.
    representation
        ``"point_sources"`` (default) or ``"healpix_map"``.
    nside, frequencies
        Forwarded to :func:`materialize_healpix_model` when
        ``representation == "healpix_map"``.
    seed
        RNG seed.  Set for reproducible confusion realisations.  The stream
        also depends on this loader, ``dn_ds`` and ``flux_range_jy``
        (:mod:`~radiosim.core.sky.support.random_streams`), so another band or
        loader under the same seed is an independent draw.
    spectral_index_dist
        ``(mean, σ)`` of the per-source spectral-index draw.
    spectral_index_bounds
        What an index drawn outside ``[-2.5, +0.5]`` becomes: ``"clip"``, the
        nearer bound, which piles those sources up there, or ``"truncate"``, a
        new draw, which makes the sample a truncated normal.  Required, with no
        default, when an index falls outside; at the default distribution that
        has probability 4e-11 per source.
    brightness_conversion, precision
        Standard RadioSim loader arguments.

    Returns
    -------
    SkyModel
        Sampled confusion population with provenance
        ``flux_completeness_jy=flux_range_jy``,
        ``source_subtraction=NONE``, ``monopole_convention=ABSOLUTE_NO_CMB``.
    """
    from ..operations.factories import create_from_arrays
    from ..operations.operations import materialize_healpix_model

    brightness = BrightnessConversion(brightness_conversion)
    if flux_range_jy[0] <= 0.0 or flux_range_jy[1] <= flux_range_jy[0]:
        raise ValueError(
            f"flux_range_jy must satisfy 0 < S_min < S_max; got {flux_range_jy!r}."
        )
    if area_sr is not None and region is None and not np.isclose(area_sr, 4.0 * np.pi):
        raise ValueError(
            "area_sr without an explicit region is scientifically ambiguous. "
            "Provide region=... or omit area_sr for a full-sky realization."
        )

    model = resolve_dn_ds(dn_ds)
    model_freq = model.reference_frequency_hz
    if not np.isclose(reference_frequency, model_freq, rtol=0.0, atol=1.0):
        raise ValueError(
            "load_poisson_confusion requires reference_frequency to match the "
            f"validated dN/dS calibration frequency exactly. Requested "
            f"{reference_frequency / 1e6:.3f} MHz, but model '{model.name}' is "
            f"calibrated at {model_freq / 1e6:.3f} MHz."
        )

    effective_area = float(area_sr) if area_sr is not None else _region_area_sr(region)
    if effective_area <= 0.0:
        raise ValueError(
            f"Effective area must be positive, got {effective_area!r}. "
            "Check the supplied region or area_sr."
        )

    expected_n = (
        float(model.integrated_counts(flux_range_jy[0], flux_range_jy[1]))
        * effective_area
    )
    # Resolve seed=None to a concrete drawn seed *before* use so the resulting
    # realization is reproducible from its own recorded provenance.
    resolved_seed = seed if seed is not None else int(np.random.SeedSequence().entropy)
    rng = population_generator(
        resolved_seed, "poisson_confusion", model.name, flux_range_jy
    )
    n = int(rng.poisson(expected_n))
    logger.info(
        "load_poisson_confusion: dn_ds=%s, band=%.3g–%.3g Jy, area=%.3g sr, "
        "λ=%.1f, drew N=%d sources.",
        model.name,
        flux_range_jy[0],
        flux_range_jy[1],
        effective_area,
        expected_n,
        n,
    )

    if n == 0:
        # Empty realisation — build an empty point catalog with provenance.
        from ..operations.factories import create_empty

        coverage = coverage_provenance(is_full_sky=region is None, region=region)
        empty_prov = SkyProvenance(
            flux_completeness_jy=flux_range_jy,
            flux_completeness_freq_hz=float(reference_frequency),
            angular_resolution_rad=(0.0, float(np.pi)),
            sky_coverage=coverage.sky_coverage,
            coverage_fraction=coverage.coverage_fraction,
            coverage_footprint=coverage.coverage_footprint,
            monopole_convention=MonopoleConvention.ABSOLUTE_NO_CMB,
            monopole_k=None,
            source_subtraction=SourceSubtractionStatus.NONE,
            notes=f"poisson_{model.name}",
            rng_seed=resolved_seed,
        )
        return create_empty(
            f"poisson_{model.name}",
            brightness,
            precision=precision,
            reference_frequency=float(reference_frequency),
            provenance=empty_prov,
        )

    # Sample fluxes from the dN/dS PDF, positions uniformly on the sphere.
    flux_jy = model.sample_flux(n, rng, flux_range_jy[0], flux_range_jy[1])
    ra_rad, dec_rad = _sample_points_on_region(n, region, rng)

    alpha, n_outside = _bounded_spectral_indices(
        n, spectral_index_dist, spectral_index_bounds, rng
    )
    bounds_note = (
        f"; spectral_index_bounds={spectral_index_bounds} decided {n_outside} of "
        f"{n} indices"
        if n_outside
        else ""
    )

    sky = create_from_arrays(
        ra_rad=ra_rad,
        dec_rad=dec_rad,
        flux=flux_jy,
        spectral_index=alpha,
        ref_freq=np.full(n, float(reference_frequency), dtype=np.float64),
        model_name=f"poisson_{model.name}",
        reference_frequency=float(reference_frequency),
        brightness_conversion=brightness,
        precision=precision,
    )

    coverage = coverage_provenance(is_full_sky=region is None, region=region)
    provenance = SkyProvenance(
        flux_completeness_jy=(float(flux_range_jy[0]), float(flux_range_jy[1])),
        flux_completeness_freq_hz=float(reference_frequency),
        angular_resolution_rad=(0.0, float(np.pi)),
        sky_coverage=coverage.sky_coverage,
        coverage_fraction=coverage.coverage_fraction,
        coverage_footprint=coverage.coverage_footprint,
        monopole_convention=MonopoleConvention.ABSOLUTE_NO_CMB,
        monopole_k=None,
        source_subtraction=SourceSubtractionStatus.NONE,
        notes=f"poisson_{model.name} (λ={expected_n:.1f}, N={n}){bounds_note}",
        rng_seed=resolved_seed,
    )
    sky = sky.replace(provenance=provenance)

    target = _coerce_format(representation)
    if target == SkyFormat.HEALPIX:
        if frequencies is None:
            raise ValueError(
                "load_poisson_confusion requires explicit 'frequencies' in Hz "
                "for HEALPix output."
            )
        sky = materialize_healpix_model(
            sky,
            nside=nside,
            frequencies=np.asarray(frequencies, dtype=np.float64),
            memmap_path=memmap_path,
            clear_other=True,
        )

    return sky
