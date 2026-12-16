"""Factory functions for SkyModel creation.

Extracted from model.py to keep SkyModel focused on data access and conversion.
"""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, cast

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
    fixed_polarization_mask: np.ndarray | None = None,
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

    An omitted ``spectral_index`` is flat (0). Any row with a nonzero spectral
    index, spectral coefficient or rotation measure needs a positive reference
    frequency: ``ref_freq`` (Hz, one per source) or ``reference_frequency``
    (Hz, for every source when ``ref_freq`` is omitted). Neither is needed for
    a flat row, and none is filled in from the observation.

    Raises
    ------
    ValueError
        If such a row has no positive, finite reference frequency.
    """
    precision = _require_precision(precision)
    brightness_conversion = BrightnessConversion(brightness_conversion)

    # Resolve dtypes from precision config (defaults for omitted columns; the
    # core-column recast is applied centrally by point_source_data_from_mapping).
    flux_dt = precision.sky_model.get_dtype("flux")
    si_dt = precision.sky_model.get_dtype("spectral_index")

    n = len(ra_rad)
    if spectral_index is None:
        spectral_index = np.zeros(n, dtype=si_dt)
    if stokes_q is None:
        stokes_q = np.zeros(n, dtype=flux_dt)
    if stokes_u is None:
        stokes_u = np.zeros(n, dtype=flux_dt)
    if stokes_v is None:
        stokes_v = np.zeros(n, dtype=flux_dt)
    if ref_freq is None:
        ref_freq = np.full(n, reference_frequency or 0.0, dtype=np.float64)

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
            "fixed_polarization_mask": fixed_polarization_mask,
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


def _dec_from_edge_deg(
    fraction: np.ndarray, edge_deg: float, width_deg: float
) -> np.ndarray:
    """Angle (deg) from a band edge into the band enclosing ``fraction`` of it.

    ``edge_deg`` is the edge's declination measured toward its own pole
    (``dec_hi`` for the upper edge, ``-dec_lo`` for the lower one) and
    ``fraction`` the share of the band's solid angle between that edge and
    the source. See :func:`_uniform_on_sphere_dec_deg`.
    """
    polar_distance = np.deg2rad(90.0 - edge_deg)
    half_width = 0.5 * np.deg2rad(width_deg)
    sin_c = np.sin(polar_distance)
    t = 2.0 * fraction * np.sin(polar_distance + half_width) * np.sin(half_width)
    sin_squared = sin_c * sin_c + t * (2.0 * np.cos(polar_distance) - t)
    return np.rad2deg(
        2.0 * np.arctan2(t, sin_c + np.sqrt(np.maximum(sin_squared, 0.0)))
    )


def _uniform_on_sphere_dec_deg(
    rng: np.random.Generator, dec_lo_deg: float, dec_hi_deg: float, n: int
) -> np.ndarray:
    """Draw ``n`` declinations (deg) uniform per unit solid angle in a band.

    Solid angle in a declination band is proportional to ``d(sin dec)``, so
    ``u`` uniform on ``[0, 1)`` maps to the declination where
    ``sin dec = sin dec_lo + u (sin dec_hi - sin dec_lo)``. Evaluating that
    through ``arcsin`` loses resolution where the sine is flat (near a pole),
    so the angle ``delta`` from the band edge nearer a pole is solved for
    instead. With ``c`` the polar distance of that edge, ``w`` the band width
    and ``v`` the fraction of the band's solid angle between the edge and the
    source::

        t = cos c - cos(c + delta) = 2 v sin(c + w/2) sin(w/2)
        delta = 2 atan2(t, sin c + sin(c + delta))
        sin(c + delta)**2 = sin(c)**2 + t (2 cos c - t)

    which keeps the relative precision of ``delta`` for every band, including
    one that touches a pole. In a band that crosses the equator each source is
    measured from the edge in its own hemisphere (the one on the side of the
    equator where the source's solid-angle fraction places it), so ``delta``
    never spans the equator. The draw takes one ``size=n`` uniform draw from
    ``rng`` and the result is clipped to the closed band.
    """
    u = rng.random(size=n)
    sin_lo = np.sin(np.deg2rad(dec_lo_deg))
    sin_hi = np.sin(np.deg2rad(dec_hi_deg))
    if sin_lo < 0.0 < sin_hi:
        # Fraction of the band's solid angle south of the equator.
        north = u >= -sin_lo / (sin_hi - sin_lo)
    else:
        # Measured from the upper edge of a band whose upper edge is nearer
        # a pole; the mirror band is measured from its lower edge.
        north = np.full(n, abs(dec_hi_deg) >= abs(dec_lo_deg))
    width_deg = dec_hi_deg - dec_lo_deg
    dec_deg = np.empty(n, dtype=np.float64)
    south = ~north
    dec_deg[north] = dec_hi_deg - _dec_from_edge_deg(
        1.0 - u[north], dec_hi_deg, width_deg
    )
    dec_deg[south] = dec_lo_deg + _dec_from_edge_deg(u[south], -dec_lo_deg, width_deg)
    return np.clip(dec_deg, dec_lo_deg, dec_hi_deg)


def _checked_source_count(num_sources: object) -> int:
    """Return ``num_sources`` as an ``int``, refusing what config validation
    refuses: anything but an integer of at least 1 (``bool`` included)."""
    message = f"num_sources must be an integer of at least 1, got {num_sources!r}."
    if isinstance(num_sources, bool) or not isinstance(num_sources, int | np.integer):
        raise ValueError(message)
    count = int(cast(int, num_sources))
    if count < 1:
        raise ValueError(message)
    return count


def _checked_flux_range(flux_range: object) -> tuple[float, float]:
    """Return ``flux_range`` as ``(low, high)`` Jy, refusing what config
    validation refuses: anything but two finite, non-negative bounds with
    ``low <= high``."""
    try:
        low, high = (float(bound) for bound in flux_range)  # type: ignore[union-attr]
    except (TypeError, ValueError):
        raise ValueError(
            f"flux_range must be two numbers (low, high) in Jy, got {flux_range!r}."
        ) from None
    if not (np.isfinite(low) and np.isfinite(high) and 0.0 <= low <= high):
        raise ValueError(
            "flux_range must be two finite, non-negative bounds with low <= high "
            f"(Jy), got {flux_range!r}."
        )
    return low, high


def polarization_fraction_message(linear: float, circular: float) -> str | None:
    """Why ``linear`` and ``circular`` are not a source's polarized fractions.

    ``None`` when ``linear >= 0`` and ``linear**2 + circular**2 <= 1``: no wave
    has ``Q**2 + U**2 + V**2 > I**2``. A pair that is 1 in exact arithmetic,
    such as 0.6 and 0.8, may round two units in the last place above it.
    """
    if not (math.isfinite(linear) and linear >= 0.0):
        return (
            "polarization_fraction must be a finite number of at least 0, got "
            f"{linear!r}."
        )
    if not math.isfinite(circular):
        return f"stokes_v_fraction must be finite, got {circular!r}."
    total = math.hypot(linear, circular)
    if total > 1.0 + 2.0 * math.ulp(1.0):
        return (
            f"polarization_fraction={linear!r} and stokes_v_fraction={circular!r} "
            f"give a total polarized fraction of {total:.6g}, above 1: no source "
            "has Q^2 + U^2 + V^2 > I^2."
        )
    return None


def create_test_sources(
    num_sources: int = 100,
    flux_range: tuple[float, float] = (1.0, 10.0),
    dec_deg: float = -30.0,
    spectral_index: float = 0.0,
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
        Number of sources, at least 1.
    flux_range : tuple of float, default (1.0, 10.0)
        Stokes I flux bounds ``(low, high)`` (Jy): finite, non-negative,
        ``low <= high``.
    dec_deg : float, default -30.0
        Declination of the ring (``"uniform"``, within ``[-90, 90]``) or
        centre of the band (``"random"``), in degrees. A band centre beyond a
        pole is accepted when the band reaches the sphere.
    spectral_index : float, default 0.0
        Spectral index shared by every source. A nonzero value needs
        ``reference_frequency``.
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
        is recorded in ``provenance.rng_seed``. Ignored for ``"uniform"``.
    dec_range_deg : float, optional
        Half-width ``w`` of the ``"random"`` declination band (deg), finite
        and not negative; default 10. Ignored, and not checked, for
        ``"uniform"``.
    brightness_conversion : BrightnessConversion or str
        Brightness conversion recorded on the model.
    precision : PrecisionConfig
        Precision configuration.
    polarization_fraction, polarization_angle_deg, stokes_v_fraction : float
        Linear polarization fraction ``p`` (at least 0) and angle, and
        circular fraction ``v`` (signed as Stokes V is), shared by every
        source. ``p**2 + v**2`` must not exceed 1.
    reference_frequency : float, optional
        Frequency (Hz) at which the fluxes are defined; required when
        ``spectral_index`` is nonzero.
    provenance : SkyProvenance, optional
        Physical-correctness metadata; a synthetic default when omitted. The
        default declares full-sky coverage whatever the declination band: a
        synthetic sky is the whole sky it describes, and no source exists
        outside the ring or band. Pass ``provenance`` to declare otherwise.

    Raises
    ------
    ValueError
        If ``distribution`` is unknown; if ``num_sources`` is not an integer
        of at least 1; if ``p`` is negative, or ``p`` or ``v`` is not finite, or
        ``p**2 + v**2`` exceeds 1; if ``flux_range`` is not two finite, non-negative bounds
        in order; if ``reference_frequency`` is given
        and not positive and finite, or is missing with a nonzero
        ``spectral_index``; if ``dec_deg`` is not finite, or lies
        outside ``[-90, 90]`` with ``"uniform"``; or, with ``"random"``, if
        ``dec_range_deg`` is negative or not finite, or the band lies entirely
        beyond a pole. Raised before anything is drawn.
    """
    precision = _require_precision(precision)
    brightness_conversion = BrightnessConversion(brightness_conversion)

    if distribution not in ("uniform", "random"):
        raise ValueError(
            f"distribution must be 'uniform' or 'random', got '{distribution}'"
        )

    n = _checked_source_count(num_sources)
    flux_range = _checked_flux_range(flux_range)
    message = polarization_fraction_message(polarization_fraction, stokes_v_fraction)
    if message is not None:
        raise ValueError(message)

    if not np.isfinite(dec_deg):
        raise ValueError(f"dec_deg must be a finite declination, got {dec_deg!r}.")

    if reference_frequency is not None and not (
        np.isfinite(reference_frequency) and reference_frequency > 0.0
    ):
        raise ValueError(
            "reference_frequency must be positive and finite (Hz), got "
            f"{reference_frequency!r}."
        )
    if spectral_index != 0 and reference_frequency is None:
        raise ValueError(
            f"spectral_index={spectral_index!r} needs a reference frequency: the "
            "frequency (Hz) at which the test-source fluxes are defined. Set "
            "reference_frequency (reference_frequency_hz in a test_sources "
            "config), or spectral_index=0 for a flat spectrum."
        )

    resolved_seed: int | None = None
    if distribution == "random":
        half_width = dec_range_deg if dec_range_deg is not None else 10.0
        if not np.isfinite(half_width) or half_width < 0.0:
            raise ValueError(
                "distribution='random' needs a finite dec_range_deg >= 0, got "
                f"dec_range_deg={half_width!r}."
            )
        dec_lo = max(-90.0, dec_deg - half_width)
        dec_hi = min(90.0, dec_deg + half_width)
        if not dec_lo <= dec_hi:
            raise ValueError(
                "distribution='random' has an empty declination band: "
                "dec_deg must lie in "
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
            f"(seed={resolved_seed}, dec=[{dec_lo!r}, {dec_hi!r}] deg)"
        )
    else:
        if not -90.0 <= dec_deg <= 90.0:
            raise ValueError(
                "distribution='uniform' places every source at dec_deg, which "
                f"must lie in [-90, 90] degrees, got dec_deg={dec_deg!r}."
            )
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

    stokes_v_arr = (
        flux_arr * stokes_v_fraction
        if stokes_v_fraction != 0
        else np.zeros(n, dtype=np.float64)
    )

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
