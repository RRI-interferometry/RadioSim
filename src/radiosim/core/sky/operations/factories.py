"""Factory functions for SkyModel creation.

Extracted from model.py to keep SkyModel focused on data access and conversion.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np

from ..containers import (
    HealpixData,
    MonopoleConvention,
    PointSourceData,
    SkyCoverage,
    SkyProvenance,
    SourceSubtractionStatus,
)
from ..containers.constants import BrightnessConversion
from ..containers.model import SkyModel
from ..support.point_builder import point_source_data_from_mapping
from ..support.precision import require_precision as _require_precision

if TYPE_CHECKING:
    from radiosim.core.precision import PrecisionConfig

logger = logging.getLogger(__name__)


def create_empty(
    model_name: str,
    brightness_conversion: BrightnessConversion
    | str = BrightnessConversion.RAYLEIGH_JEANS,
    *,
    precision: PrecisionConfig,
    reference_frequency: float | None = None,
    provenance: SkyProvenance | None = None,
) -> SkyModel:
    """Return an empty point-source SkyModel (zero-length arrays).

    Parameters
    ----------
    model_name : str
        Name for the model.
    brightness_conversion : BrightnessConversion
        Brightness conversion method.
    precision : PrecisionConfig
        Precision configuration.
    reference_frequency : float, optional
        Reference frequency in Hz.
    provenance : SkyProvenance, optional
        Physical-correctness metadata.  Defaults to an UNKNOWN-sentinel.

    Returns
    -------
    SkyModel
    """
    precision = _require_precision(precision)
    brightness_conversion = BrightnessConversion(brightness_conversion)

    return SkyModel(
        point=PointSourceData.empty(),
        model_name=model_name,
        brightness_conversion=brightness_conversion,
        precision=precision,
        reference_frequency=reference_frequency,
        provenance=provenance if provenance is not None else SkyProvenance(),
    )


def create_from_arrays(
    ra_rad: np.ndarray,
    dec_rad: np.ndarray,
    flux: np.ndarray,
    spectral_index: np.ndarray | None = None,
    stokes_q: np.ndarray | None = None,
    stokes_u: np.ndarray | None = None,
    stokes_v: np.ndarray | None = None,
    rotation_measure: np.ndarray | None = None,
    major_arcsec: np.ndarray | None = None,
    minor_arcsec: np.ndarray | None = None,
    pa_deg: np.ndarray | None = None,
    spectral_coeffs: np.ndarray | None = None,
    ordinary_polynomial_mask: np.ndarray | None = None,
    ref_freq: np.ndarray | None = None,
    source_name: np.ndarray | None = None,
    source_id: np.ndarray | None = None,
    extra_columns: dict[str, np.ndarray] | None = None,
    model_name: str = "custom",
    reference_frequency: float | None = None,
    brightness_conversion: BrightnessConversion
    | str = BrightnessConversion.RAYLEIGH_JEANS,
    *,
    precision: PrecisionConfig,
    provenance: SkyProvenance | None = None,
) -> SkyModel:
    """Create a SkyModel from numpy arrays.

    This is the preferred numpy-native constructor for point-source models.
    Pass ``provenance=`` to declare physical-correctness metadata (flux
    completeness, angular resolution, monopole convention).

    ``ordinary_polynomial_mask`` (boolean, shape ``(N,)``) marks the rows of
    ``spectral_coeffs`` that are ordinary polynomials in Jy
    (``S = I + sum_k c_k (nu/nu0 - 1)**(k+1)``, WSClean/DP3
    ``LogarithmicSI=false``); unmarked rows are log10 polynomials. See
    :class:`~radiosim.core.sky.containers.PointSourceData`.
    """
    precision = _require_precision(precision)
    brightness_conversion = BrightnessConversion(brightness_conversion)

    # Resolve dtypes from precision config (defaults for omitted columns; the
    # core-column recast is applied centrally by point_source_data_from_mapping).
    flux_dt = precision.sky_model.get_dtype("flux")
    si_dt = precision.sky_model.get_dtype("spectral_index")

    n = len(ra_rad)
    if spectral_index is None:
        spectral_index = np.full(n, -0.7, dtype=si_dt)
    if stokes_q is None:
        stokes_q = np.zeros(n, dtype=flux_dt)
    if stokes_u is None:
        stokes_u = np.zeros(n, dtype=flux_dt)
    if stokes_v is None:
        stokes_v = np.zeros(n, dtype=flux_dt)
    if ref_freq is None and reference_frequency is not None:
        ref_freq = np.full(n, reference_frequency, dtype=flux_dt)
    if ref_freq is None:
        ref_freq = np.full(n, reference_frequency or 0.0, dtype=flux_dt)

    point = point_source_data_from_mapping(
        {
            "ra_rad": ra_rad,
            "dec_rad": dec_rad,
            "flux": flux,
            "spectral_index": spectral_index,
            "stokes_q": stokes_q,
            "stokes_u": stokes_u,
            "stokes_v": stokes_v,
            "ref_freq": ref_freq,
            "rotation_measure": rotation_measure,
            "major_arcsec": major_arcsec,
            "minor_arcsec": minor_arcsec,
            "pa_deg": pa_deg,
            "spectral_coeffs": spectral_coeffs,
            "ordinary_polynomial_mask": ordinary_polynomial_mask,
            "source_name": source_name,
            "source_id": source_id,
            "extra_columns": {} if extra_columns is None else extra_columns,
        },
        precision=precision,
    )

    return SkyModel(
        point=point,
        model_name=model_name,
        reference_frequency=reference_frequency,
        brightness_conversion=brightness_conversion,
        precision=precision,
        provenance=provenance if provenance is not None else SkyProvenance(),
    )


def create_from_freq_dict_maps(
    i_maps: dict[float, np.ndarray],
    q_maps: dict[float, np.ndarray] | None,
    u_maps: dict[float, np.ndarray] | None,
    v_maps: dict[float, np.ndarray] | None,
    nside: int,
    *,
    precision: PrecisionConfig,
    coordinate_frame: str = "icrs",
    model_name: str | None = None,
    reference_frequency: float | None = None,
    brightness_conversion: BrightnessConversion
    | str = BrightnessConversion.RAYLEIGH_JEANS,
    provenance: SkyProvenance | None = None,
) -> SkyModel:
    """Create a SkyModel from frequency-keyed dicts of HEALPix maps.

    Standard constructor for loaders that build dict[float, ndarray]
    during generation (pygdsm, pysm3, etc.).

    Parameters
    ----------
    i_maps, q_maps, u_maps, v_maps : dict[float, np.ndarray] or None
        Frequency-keyed HEALPix maps (Kelvin). ``i_maps`` is required;
        the polarized cubes are optional.
    nside : int
        HEALPix NSIDE resolution of the maps.
    precision : PrecisionConfig
        Precision configuration.
    coordinate_frame : str, default "icrs"
        Coordinate frame of the HEALPix pixelization.
    model_name : str, optional
        Name for the model.
    reference_frequency : float, optional
        Reference frequency in Hz.
    brightness_conversion : BrightnessConversion or str
        Brightness conversion method for Stokes I.
    provenance : SkyProvenance, optional
        Physical-correctness metadata. Defaults to an UNKNOWN sentinel.
    """
    precision = _require_precision(precision)
    brightness_conversion = BrightnessConversion(brightness_conversion)

    sorted_freqs = np.sort(np.array(list(i_maps.keys()), dtype=np.float64))
    i_arr = np.stack([i_maps[f] for f in sorted_freqs])
    q_arr = np.stack([q_maps[f] for f in sorted_freqs]) if q_maps else None
    u_arr = np.stack([u_maps[f] for f in sorted_freqs]) if u_maps else None
    v_arr = np.stack([v_maps[f] for f in sorted_freqs]) if v_maps else None

    healpix = HealpixData(
        maps=i_arr,
        nside=nside,
        frequencies=sorted_freqs,
        coordinate_frame=coordinate_frame,
        q_maps=q_arr,
        u_maps=u_arr,
        v_maps=v_arr,
    )

    return SkyModel(
        healpix=healpix,
        precision=precision,
        model_name=model_name,
        reference_frequency=reference_frequency,
        brightness_conversion=brightness_conversion,
        provenance=provenance if provenance is not None else SkyProvenance(),
    )


def _uniform_on_sphere_dec_deg(
    rng: np.random.Generator, dec_lo_deg: float, dec_hi_deg: float, n: int
) -> np.ndarray:
    """Draw ``n`` declinations (deg) uniform per unit solid angle in a band.

    Solid angle in a declination band is proportional to ``d(sin dec)``, so
    the draw is uniform in ``sin dec`` on ``[sin dec_lo, sin dec_hi]`` and
    mapped back through ``arcsin``. It takes exactly one ``size=n`` uniform
    draw from ``rng``, the same stream consumption as a draw uniform in
    degrees. The ``arcsin`` argument is clipped to ``[-1, 1]`` and the result
    to the closed band, so rounding can never place a source outside it.
    """
    sin_lo = float(np.sin(np.deg2rad(dec_lo_deg)))
    sin_hi = float(np.sin(np.deg2rad(dec_hi_deg)))
    sin_dec = rng.uniform(sin_lo, sin_hi, size=n)
    dec_deg = np.rad2deg(np.arcsin(np.clip(sin_dec, -1.0, 1.0)))
    return np.clip(dec_deg, dec_lo_deg, dec_hi_deg)


def create_test_sources(
    num_sources: int = 100,
    flux_range: tuple[float, float] = (1.0, 10.0),
    dec_deg: float = -30.0,
    spectral_index: float = -0.7,
    distribution: str = "uniform",
    seed: int | None = None,
    dec_range_deg: float | None = None,
    brightness_conversion: BrightnessConversion
    | str = BrightnessConversion.RAYLEIGH_JEANS,
    *,
    precision: PrecisionConfig,
    polarization_fraction: float = 0.0,
    polarization_angle_deg: float = 0.0,
    stokes_v_fraction: float = 0.0,
    reference_frequency: float | None = None,
    provenance: SkyProvenance | None = None,
) -> SkyModel:
    """Generate synthetic test sources.

    Parameters
    ----------
    num_sources : int, default 100
        Number of sources.
    flux_range : tuple of float, default (1.0, 10.0)
        Stokes I flux bounds (Jy).
    dec_deg : float, default -30.0
        Declination of the ring (``"uniform"``) or centre of the band
        (``"random"``), in degrees.
    spectral_index : float, default -0.7
        Spectral index shared by every source.
    distribution : {"uniform", "random"}, default "uniform"
        ``"uniform"`` is deterministic: a ring at ``dec_deg`` with right
        ascensions ``360 i / n`` deg and fluxes evenly spaced over
        ``flux_range`` (its midpoint when ``n = 1``). ``"random"`` draws
        positions uniform per unit solid angle (uniform on the sphere) inside
        the declination band
        ``[max(-90, dec_deg - w), min(90, dec_deg + w)]``, where ``w`` is
        ``dec_range_deg`` (default 10 deg): right ascension uniform on
        ``[0, 360)`` deg, ``sin(dec)`` uniform between the sines of the band
        edges (density proportional to ``cos dec``), and flux uniform on
        ``flux_range``. The three are drawn in that order, one ``size=n``
        draw each, from ``numpy.random.default_rng(seed)``.
    seed : int, optional
        Seed for ``"random"``. ``None`` draws fresh OS entropy; the seed used
        is recorded in ``provenance.rng_seed``.
    dec_range_deg : float, optional
        Half-width ``w`` of the ``"random"`` declination band (deg); default
        10. Ignored for ``"uniform"``.
    brightness_conversion : BrightnessConversion or str
        Brightness conversion recorded on the model.
    precision : PrecisionConfig
        Precision configuration.
    polarization_fraction, polarization_angle_deg, stokes_v_fraction : float
        Linear polarization fraction and angle, and circular fraction, shared
        by every source.
    reference_frequency : float, optional
        Reference frequency in Hz.
    provenance : SkyProvenance, optional
        Physical-correctness metadata; a synthetic default when omitted.

    Raises
    ------
    ValueError
        If ``distribution`` is unknown, or if the ``"random"`` declination
        band is empty (a negative ``dec_range_deg``, or a ``dec_deg`` more
        than ``dec_range_deg`` beyond a pole).
    """
    precision = _require_precision(precision)
    brightness_conversion = BrightnessConversion(brightness_conversion)

    if distribution not in ("uniform", "random"):
        raise ValueError(
            f"distribution must be 'uniform' or 'random', got '{distribution}'"
        )

    n = num_sources

    resolved_seed: int | None = None
    if distribution == "random":
        half_width = dec_range_deg if dec_range_deg is not None else 10.0
        dec_lo = max(-90.0, dec_deg - half_width)
        dec_hi = min(90.0, dec_deg + half_width)
        # Checked on the band in degrees, before any draw: sin() folds back
        # beyond the poles, so an empty band can look ordered in sin(dec).
        if not dec_lo <= dec_hi:
            raise ValueError(
                "distribution='random' has an empty declination band: "
                "dec_range_deg must be >= 0 and dec_deg must lie in "
                "[-90 - dec_range_deg, 90 + dec_range_deg] degrees, got "
                f"dec_deg={dec_deg!r} and dec_range_deg={half_width!r}."
            )
        resolved_seed = (
            seed if seed is not None else int(np.random.SeedSequence().entropy)
        )
        rng = np.random.default_rng(resolved_seed)
        ra_deg_arr = rng.uniform(0.0, 360.0, size=n)
        dec_deg_arr = _uniform_on_sphere_dec_deg(rng, dec_lo, dec_hi, n)
        flux_arr = rng.uniform(flux_range[0], flux_range[1], size=n)
        logger.debug(
            f"Generated {n} random test sources "
            f"(seed={seed}, dec=[{dec_lo:.1f}, {dec_hi:.1f}]deg)"
        )
    else:
        if n == 1:
            ra_deg_arr = np.array([0.0])
            flux_arr = np.array([(flux_range[0] + flux_range[1]) / 2])
        else:
            ra_deg_arr = np.array([(360.0 / n) * i for i in range(n)])
            flux_arr = np.linspace(flux_range[0], flux_range[1], n)
        dec_deg_arr = np.full(n, dec_deg)
        logger.debug(f"Generated {n} uniform test sources")

    if polarization_fraction > 0:
        chi_rad = np.deg2rad(polarization_angle_deg)
        stokes_q_arr = flux_arr * polarization_fraction * np.cos(2.0 * chi_rad)
        stokes_u_arr = flux_arr * polarization_fraction * np.sin(2.0 * chi_rad)
    else:
        stokes_q_arr = np.zeros(n, dtype=np.float64)
        stokes_u_arr = np.zeros(n, dtype=np.float64)

    if stokes_v_fraction > 0:
        stokes_v_arr = flux_arr * stokes_v_fraction
    else:
        stokes_v_arr = np.zeros(n, dtype=np.float64)

    if provenance is None:
        provenance = SkyProvenance(
            flux_completeness_jy=(float(flux_range[0]), float(flux_range[1])),
            flux_completeness_freq_hz=reference_frequency,
            angular_resolution_rad=(0.0, float(np.pi)),
            sky_coverage=SkyCoverage.FULL_SKY,
            monopole_convention=MonopoleConvention.ABSOLUTE_NO_CMB,
            source_subtraction=SourceSubtractionStatus.NONE,
            notes="synthetic/test_sources",
            rng_seed=resolved_seed,
        )

    return create_from_arrays(
        ra_rad=SkyModel.deg_to_rad_at_precision(ra_deg_arr, precision),
        dec_rad=SkyModel.deg_to_rad_at_precision(dec_deg_arr, precision),
        flux=flux_arr.astype(np.float64),
        spectral_index=np.full(n, float(spectral_index)),
        stokes_q=stokes_q_arr,
        stokes_u=stokes_u_arr,
        stokes_v=stokes_v_arr,
        model_name="test_sources",
        reference_frequency=reference_frequency,
        brightness_conversion=brightness_conversion,
        precision=precision,
        provenance=provenance,
    )
