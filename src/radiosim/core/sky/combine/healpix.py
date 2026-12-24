"""HEALPix map combination — one accumulation loop, per-map brightness labels.

Every HEALPix input is read through **its own** Stokes-I brightness label
(``SkyModel.brightness_conversion`` of that input, the label the solver also
reads), converted to flux density, summed with the binned point sources, and
the sum is converted once into the *target* label. When every HEALPix input
and the target are Rayleigh-Jeans the accumulation stays in kelvin, which is
exact because ``T_RJ`` is linear in intensity. Stokes Q/U/V maps are K_RJ by
convention under either label. The working space and the per-map entry and
read-back rules are bundled into a :class:`_BrightnessStrategy`; the loop is
written once.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypedDict

import numpy as np

from ..containers import PointSourceData, PointSpectrum
from ..containers.constants import (
    BrightnessConversion,
    brightness_temp_to_flux_density,
    flux_density_to_brightness_temp,
    rayleigh_jeans_factor,
    rayleigh_jeans_kelvin_per_jansky,
    require_planck_temperatures,
)
from ..containers.spectral import (
    evaluate_point_flux_at_freq,
    per_source_reference_frequencies,
)
from ..support.allocation import allocate_cube, ensure_scratch_dir, finalize_cube
from ..support.backend_helpers import maybe_asarray, sum_per_pixel, working_float_dtype
from ..support.healpix_geometry import pixel_solid_angle, point_to_pixel_tangent_angle
from ..support.healpy import lazy_healpy as hp
from ..support.precision import get_sky_storage_dtype, resolve_combine_precision
from .regrid import (
    _point_source_healpix_indices,
    _resolve_common_healpix_ordering,
    format_healpix_freq_grid,
    resolve_common_healpix_frame,
)

if TYPE_CHECKING:
    from radiosim.backends import ArrayBackend
    from radiosim.core.precision import PrecisionConfig

    from ..containers.model import SkyModel


def _point_contributions_at_freq(
    ipix: np.ndarray,
    point: PointSourceData,
    spectrum: PointSpectrum | None,
    ref_freq: float | np.ndarray,
    freq_hz: float,
    npix: int,
    backend: ArrayBackend | None = None,
    *,
    polarization_angle: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Bin a point-source model's I/Q/U/V into HEALPix flux-density (Jy) maps.

    Uses the per-channel ``PointSpectrum`` table when populated (the channel
    that is each frequency, by the D10 match rule); otherwise falls back to power-law extrapolation
    plus Faraday rotation on the reference Stokes arrays.  Mirrors the
    behaviour of :func:`evaluate_point_flux_at_freq`, then accumulates by
    pixel via :func:`sum_per_pixel`.
    """
    xp = np if backend is None else backend.xp
    stokes_i = maybe_asarray(backend, point.flux)
    stokes_q = maybe_asarray(backend, point.stokes_q)
    stokes_u = maybe_asarray(backend, point.stokes_u)
    stokes_v = maybe_asarray(backend, point.stokes_v)
    spectral_index = maybe_asarray(backend, point.spectral_index)
    spectral_coeffs = maybe_asarray(backend, point.spectral_coeffs)
    ref_freq_eval = maybe_asarray(backend, ref_freq)
    rotation_measure = (
        point.polarization.rotation_measure if point.polarization is not None else None
    )
    rotation_measure = maybe_asarray(backend, rotation_measure)
    per_channel_flux = maybe_asarray(
        backend, None if spectrum is None else spectrum.flux
    )
    per_channel_stokes_q = maybe_asarray(
        backend, spectrum.stokes_q if spectrum is not None else None
    )
    per_channel_stokes_u = maybe_asarray(
        backend, spectrum.stokes_u if spectrum is not None else None
    )
    per_channel_stokes_v = maybe_asarray(
        backend, spectrum.stokes_v if spectrum is not None else None
    )
    i_f, q_f, u_f, v_f = evaluate_point_flux_at_freq(
        stokes_i=stokes_i,
        stokes_q=stokes_q,
        stokes_u=stokes_u,
        stokes_v=stokes_v,
        spectral_index=spectral_index,
        spectral_coeffs=spectral_coeffs,
        ref_freq=ref_freq_eval,
        rotation_measure=rotation_measure,
        per_channel_flux=per_channel_flux,
        per_channel_stokes_q=per_channel_stokes_q,
        per_channel_stokes_u=per_channel_stokes_u,
        per_channel_stokes_v=per_channel_stokes_v,
        channel_frequencies=spectrum.frequencies if spectrum is not None else None,
        freq=freq_hz,
        xp=xp,
    )
    if polarization_angle is not None:
        from radiosim.core.polarization_transport import transport_linear_stokes

        q_f, u_f = transport_linear_stokes(q_f, u_f, polarization_angle, xp=xp)
    return (
        sum_per_pixel(ipix, i_f, npix, backend),
        sum_per_pixel(ipix, q_f, npix, backend),
        sum_per_pixel(ipix, u_f, npix, backend),
        sum_per_pixel(ipix, v_f, npix, backend),
    )


logger = logging.getLogger(__name__)


class CombineHealpixData(TypedDict):
    """Return type for combine_healpix."""

    healpix_maps: np.ndarray
    healpix_q_maps: np.ndarray | None
    healpix_u_maps: np.ndarray | None
    healpix_v_maps: np.ndarray | None
    healpix_nside: int
    observation_frequencies: np.ndarray
    coordinate_frame: str
    ordering: str


@dataclass(frozen=True)
class _BrightnessStrategy:
    """Per-channel accumulation policy for one combination.

    The Stokes-I and polarization accumulators work either in *brightness
    temperature* (Kelvin, Rayleigh-Jeans) or in *flux density* (Jy).

    * The Kelvin space is used only when every HEALPix input **and** the
      target carry the Rayleigh-Jeans label. T_RJ is linear in intensity, so
      adding kelvins is exact and the output is bit-exact (no
      ``rj_factor * 1/rj_factor`` round-trip noise).
    * Otherwise the accumulators work in Jy. Each diffuse Stokes-I map enters
      through **its own** label (linear RJ factor for ``rayleigh-jeans``, the
      exact Planck law for ``planck``), point flux densities are added as
      they are, and the summed intensity is converted once into the target
      label. Polarization shares the same Jy working space.

    Attributes
    ----------
    kelvin_space : bool
        True for the bit-exact Rayleigh-Jeans Kelvin accumulator.
    target : BrightnessConversion
        Output Stokes-I label.
    """

    kelvin_space: bool
    target: BrightnessConversion

    def diffuse_i_to_accum(
        self,
        t_map: np.ndarray,
        label: BrightnessConversion,
        freq: float,
        omega: float,
        rj_factor: float,
        *,
        model_name: str | None,
    ) -> np.ndarray:
        """Map one diffuse Stokes-I map (K, in ``label``) onto the accumulator."""
        if self.kelvin_space:
            # Only reachable when every input is Rayleigh-Jeans.
            assert label is BrightnessConversion.RAYLEIGH_JEANS
            return t_map
        if label is BrightnessConversion.RAYLEIGH_JEANS:
            # Linear and sign-preserving: negative T_RJ pixels stay negative.
            return t_map * rj_factor
        # Planck input: reject (never zero) T <= 0 or non-finite pixels.
        require_planck_temperatures(
            t_map,
            context=(
                f"combine_healpix, model {model_name or 'unnamed'!r} "
                f"(brightness_conversion='planck'), Stokes I at "
                f"{freq / 1e6:.6g} MHz"
            ),
        )
        return brightness_temp_to_flux_density(
            t_map, freq, omega, method=BrightnessConversion.PLANCK, dtype=t_map.dtype
        )

    def point_i_scale(self, kelvin_per_jansky: float) -> float:
        """Multiplier applied to binned point Stokes-I flux (Jy)."""
        return kelvin_per_jansky if self.kelvin_space else 1.0

    def accum_i_to_tb(
        self, accum: np.ndarray, freq: float, omega: float, kelvin_per_jansky: float
    ) -> np.ndarray:
        """Read the finished Stokes-I accumulator back in the target label."""
        if self.kelvin_space:
            return accum
        if self.target is BrightnessConversion.RAYLEIGH_JEANS:
            return accum * kelvin_per_jansky
        # Planck target: an exactly empty pixel (0 Jy) reads back as exactly
        # 0 K; a negative or non-finite accumulated flux raises.
        try:
            return flux_density_to_brightness_temp(
                accum,
                freq,
                omega,
                method=BrightnessConversion.PLANCK,
                zero_flux_is_empty=True,
                dtype=accum.dtype,
            )
        except ValueError as exc:
            raise ValueError(
                f"combine_healpix: the summed Stokes-I intensity at "
                f"{freq / 1e6:.6g} MHz has no Planck brightness temperature "
                "under the 'planck' target (a Rayleigh-Jeans input with "
                "T <= 0 pixels, or negative point flux, makes it negative); "
                f"combine into 'rayleigh-jeans' instead. {exc}"
            ) from exc

    def diffuse_pol_scale(self, rj_factor: float) -> float:
        """Multiplier applied to a diffuse polarized map (always K_RJ)."""
        return 1.0 if self.kelvin_space else rj_factor

    def point_pol_scale(self, kelvin_per_jansky: float) -> float:
        """Multiplier applied to binned point polarized flux (Jy)."""
        return kelvin_per_jansky if self.kelvin_space else 1.0

    def pol_accum_to_k(self, kelvin_per_jansky: float) -> float:
        """Multiplier converting the polarization accumulator back to K_RJ."""
        return 1.0 if self.kelvin_space else kelvin_per_jansky


def _make_strategy(
    target: BrightnessConversion,
    input_labels: list[BrightnessConversion],
) -> _BrightnessStrategy:
    """Return the accumulation strategy for these input labels and target."""
    rj = BrightnessConversion.RAYLEIGH_JEANS
    kelvin_space = target is rj and all(label is rj for label in input_labels)
    return _BrightnessStrategy(kelvin_space=kelvin_space, target=target)


def combine_healpix(
    models: list[SkyModel],
    ref_nside: int,
    ref_freqs: np.ndarray,
    brightness_conversion: str = "rayleigh-jeans",
    precision: PrecisionConfig | None = None,
    memmap_path: str | None = None,
    backend: ArrayBackend | None = None,
) -> CombineHealpixData:
    """Combine models by adding intensities per frequency channel.

    All ``healpix_map`` models must share the same nside and frequency
    grid.  Point-source models are binned into the same grid via
    ``np.bincount``.  Each HEALPix input's Stokes-I map is read in **its own**
    ``SkyModel.brightness_conversion`` label and converted to flux density
    (Rayleigh-Jeans: linear, sign-preserving; Planck: the exact Planck law,
    defined only for finite ``T > 0``); intensities are summed and the sum is
    converted once into the target ``brightness_conversion``. When every
    HEALPix input and the target are Rayleigh-Jeans the sum is taken directly
    in kelvin, which is exact and bit-identical to adding the maps. Stokes
    Q/U/V maps are K_RJ by convention under either label and are converted with
    the linear Rayleigh-Jeans factor.

    Point Q/U are evaluated in ICRS, then rotated per source into the target
    Galactic tangent basis when needed, before accumulation. This does not
    transport source directions to pixel centres or lift native-evidence guards
    enforced by public preparation.

    Every input's point payload is binned, a hybrid input's included: its
    map and its point sources both enter the sum, so the combined map holds
    the input's whole flux density. The binning is the same nearest-pixel rule
    (``ang2pix`` then ``bincount``) as ``materialize_healpix_model``. Inputs
    with extended Gaussian components are rejected before pixel binning or
    output allocation. The hybrid orchestrator passes map-only projections
    here and preserves point components separately. Components with both
    Gaussian widths exactly zero remain eligible for delta-source binning.

    Parameters
    ----------
    models : list of SkyModel
        Models to combine.
    ref_nside : int
        Common HEALPix nside (from first ``healpix_map`` model).
    ref_freqs : np.ndarray
        Common frequency grid in Hz, shape ``(n_freq,)``.
    brightness_conversion : str, default ``"rayleigh-jeans"``
        Stokes-I brightness convention of the **output** maps. It does not
        relabel the inputs: each input map is interpreted in its own label.
        ``"rayleigh-jeans"`` (default) keeps zero and negative summed
        intensities. ``"planck"`` requires every summed intensity to be
        non-negative (an exactly empty pixel reads back as 0 K) and raises
        ``ValueError`` otherwise. Under either target, every Stokes-I pixel of
        a ``planck``-labelled input must be finite and strictly positive.
    precision : PrecisionConfig, optional
        Precision configuration.  Controls the output dtype of HEALPix
        arrays via the shared ``get_sky_storage_dtype`` helper.

    Returns
    -------
    dict
        Raw data dict with keys: ``healpix_maps`` (``np.ndarray`` of shape
        ``(n_freq, npix)``), ``healpix_q_maps``, ``healpix_u_maps``,
        ``healpix_v_maps`` (same shape or ``None``), ``healpix_nside`` (int),
        ``observation_frequencies`` (``np.ndarray``), ``coordinate_frame``
        (str), and ``ordering`` (str).

    Raises
    ------
    ValueError
        If an input carries extended Gaussian morphology, if HEALPix models have
        mismatched nside or frequency grids, if the target or an input label is
        not a known brightness convention, or if a value lies outside the
        Planck domain (a ``planck`` input pixel with
        ``T <= 0`` / non-finite, or a negative summed intensity under a
        ``planck`` target).
    """
    precision = resolve_combine_precision(precision, models)
    for model in models:
        if model.point is not None:
            model.point.reject_gaussian_rasterization("HEALPix combination")
    # Validate all healpix_map models share the same nside and
    # frequency grid before doing element-wise arithmetic.
    healpix_models = [m for m in models if m.healpix is not None]
    coordinate_frame = resolve_common_healpix_frame(healpix_models)
    ordering = _resolve_common_healpix_ordering(healpix_models)
    nest = ordering == "nest"
    # A hybrid input contributes its map above and its point sources here.
    point_models = [m for m in models if m.point is not None and not m.point.is_empty]

    for m in healpix_models:
        if m.healpix is None:
            continue
        m_nside = m.healpix.nside
        m_freqs = m.healpix.frequencies
        if m_nside != ref_nside:
            raise ValueError(
                f"Cannot combine HEALPix models with different nside values: "
                f"reference has nside={ref_nside}, model '{m.model_name}' has "
                f"nside={m_nside}. Regrid one of the models first with "
                f"`regrid_healpix_model(model, nside=...)` before combining."
            )
        if not np.array_equal(m_freqs, ref_freqs):
            raise ValueError(
                f"Cannot combine HEALPix models with different frequency grids: "
                f"reference has {format_healpix_freq_grid(ref_freqs)}, "
                f"model '{m.model_name}' has {format_healpix_freq_grid(m_freqs)}. "
                "Frequency interpolation is not implemented; align the grids "
                "exactly before combining."
            )

    npix = hp.nside2npix(ref_nside)
    n_freq = len(ref_freqs)
    omega_pixel = pixel_solid_angle(ref_nside)

    # Collect point-source data for pixel-binning. Each entry carries the
    # pre-computed pixel indices, a stable handle to the PointSourceData, the
    # optional PointSpectrum table, and the per-source reference frequency
    # (with fallback to the model-level frequency).
    ps_models_data: list[
        tuple[
            np.ndarray,
            PointSourceData,
            PointSpectrum | None,
            np.ndarray,
            np.ndarray | None,
        ]
    ] = []
    for m in point_models:
        if m.has_point_sources and m.point is not None:
            m.point.reject_ordinary_polynomial("HEALPix combination")
            m.point.reject_fixed_polarization("HEALPix combination")
            # A piecewise spectrum, bounds, a polarization table or a
            # 'fractional' table is evaluated exactly on the output channels.
            point = m.point.sampled_at(ref_freqs)
            ipix_m = _point_source_healpix_indices(
                point,
                ref_nside,
                coordinate_frame=coordinate_frame,
                nest=nest,
            )
            ps_ref_freq = per_source_reference_frequencies(point)
            polarization_angle = None
            linear_columns: list[np.ndarray | None] = [
                point.stokes_q,
                point.stokes_u,
            ]
            if point.spectrum is not None:
                linear_columns += [
                    point.spectrum.stokes_q,
                    point.spectrum.stokes_u,
                ]
            if any(
                column is not None and bool(np.any(column != 0))
                for column in linear_columns
            ):
                polarization_angle = maybe_asarray(
                    backend,
                    point_to_pixel_tangent_angle(
                        point.ra_rad,
                        point.dec_rad,
                        ipix_m,
                        ref_nside,
                        coordinate_frame=coordinate_frame,
                        nest=nest,
                    ),
                    dtype=np.float64,
                )
            ps_models_data.append(
                (ipix_m, point, point.spectrum, ps_ref_freq, polarization_angle)
            )

    # Check if any model has polarized maps. A populated PointSpectrum.stokes_*
    # axis is enough to require IQUV output even when the reference Stokes
    # arrays are all zero.
    any_pol = any(m.has_polarized_healpix_maps for m in healpix_models) or any(
        m.point is not None
        and (
            np.any(m.point.stokes_q != 0)
            or np.any(m.point.stokes_u != 0)
            or np.any(m.point.stokes_v != 0)
            or m.point.polarization_table is not None
            or (
                m.point.spectrum is not None
                and (
                    m.point.spectrum.stokes_q is not None
                    or m.point.spectrum.stokes_u is not None
                    or m.point.spectrum.stokes_v is not None
                )
            )
        )
        for m in point_models
    )

    # Resolve output dtype from precision config (single source of truth).
    hp_dtype = get_sky_storage_dtype(precision, "healpix_maps")
    # Accumulate in float64, or wider when the map storage or a point flux
    # column is wider (the ``extended`` preset), so its precision is kept.
    work_dtype = working_float_dtype(
        np.empty(0, dtype=hp_dtype),
        *(m.healpix.maps for m in healpix_models if m.healpix is not None),
        *(point.flux for _, point, _, _, _ in ps_models_data),
    )

    scratch = ensure_scratch_dir(memmap_path) if memmap_path is not None else None
    combined_I = allocate_cube((n_freq, npix), hp_dtype, scratch, "i_maps")
    combined_Q: np.ndarray | None = (
        allocate_cube((n_freq, npix), hp_dtype, scratch, "q_maps") if any_pol else None
    )
    combined_U: np.ndarray | None = (
        allocate_cube((n_freq, npix), hp_dtype, scratch, "u_maps") if any_pol else None
    )
    combined_V: np.ndarray | None = (
        allocate_cube((n_freq, npix), hp_dtype, scratch, "v_maps") if any_pol else None
    )

    # Each HEALPix input is read in its own label; the target only governs the
    # read-back. An unknown name raises here instead of falling through.
    target_conversion = BrightnessConversion(brightness_conversion)
    input_labels = [
        BrightnessConversion(m.brightness_conversion) for m in healpix_models
    ]
    # Q/U/V are summed as K_RJ; an input whose polarized maps are labelled
    # otherwise would be misread, so refuse it instead.
    for m in healpix_models:
        if (
            m.has_polarized_healpix_maps
            and m.polarization_brightness_conversion
            != BrightnessConversion.RAYLEIGH_JEANS
        ):
            raise ValueError(
                f"combine_healpix: model {m.model_name or 'unnamed'!r} has "
                "polarized maps labelled "
                f"polarization_brightness_conversion="
                f"{BrightnessConversion(m.polarization_brightness_conversion).value!r}"
                "; combination sums Q/U/V as K_RJ and accepts only "
                "'rayleigh-jeans' polarized maps."
            )
    strategy = _make_strategy(target_conversion, input_labels)

    for freq_idx, freq_hz in enumerate(ref_freqs):
        freq = float(freq_hz)
        # Each direction has its own factor, rounded once: K -> Jy multiplies
        # by ``rj_factor`` and Jy -> K by ``kelvin_per_jansky``, never by
        # ``1 / rj_factor``.
        rj_factor = rayleigh_jeans_factor(freq, omega_pixel, dtype=work_dtype)
        kelvin_per_jansky = rayleigh_jeans_kelvin_per_jansky(
            freq, omega_pixel, dtype=work_dtype
        )
        point_i_scale = strategy.point_i_scale(kelvin_per_jansky)
        diffuse_pol_scale = strategy.diffuse_pol_scale(rj_factor)
        point_pol_scale = strategy.point_pol_scale(kelvin_per_jansky)

        # The accumulators work in the strategy's units: Kelvin when every
        # input and the target are RJ (bit-exact, no round-trip), Jy otherwise.
        accum_i = np.zeros(npix, dtype=work_dtype)
        accum_q = np.zeros(npix, dtype=work_dtype) if any_pol else None
        accum_u = np.zeros(npix, dtype=work_dtype) if any_pol else None
        accum_v = np.zeros(npix, dtype=work_dtype) if any_pol else None

        # --- Diffuse HEALPix maps ---
        for m, label in zip(healpix_models, input_labels, strict=True):
            if m.healpix is None:
                continue
            pixel_indices = m.healpix.pixel_indices
            t_map = m.healpix.maps[freq_idx].astype(work_dtype)
            accum_i[pixel_indices] += strategy.diffuse_i_to_accum(
                t_map,
                label,
                freq,
                omega_pixel,
                rj_factor,
                model_name=m.model_name,
            )
            if any_pol and m.has_polarized_healpix_maps:
                # Polarized diffuse maps are in K_RJ whatever the Stokes-I
                # label; the strategy scales them into the pol accumulator's
                # working units (K in the Kelvin space, Jy otherwise).
                if m.healpix.q_maps is not None:
                    accum_q[pixel_indices] += (
                        m.healpix.q_maps[freq_idx].astype(work_dtype)
                        * diffuse_pol_scale
                    )
                if m.healpix.u_maps is not None:
                    accum_u[pixel_indices] += (
                        m.healpix.u_maps[freq_idx].astype(work_dtype)
                        * diffuse_pol_scale
                    )
                if m.healpix.v_maps is not None:
                    accum_v[pixel_indices] += (
                        m.healpix.v_maps[freq_idx].astype(work_dtype)
                        * diffuse_pol_scale
                    )

        # --- Point-source contributions (binned flux in Jy) ---
        for ipix_m, point_m, spectrum_m, ps_ref_freq, pol_angle in ps_models_data:
            i_map, q_map, u_map, v_map = _point_contributions_at_freq(
                ipix_m,
                point_m,
                spectrum_m,
                ps_ref_freq,
                freq,
                npix,
                backend=backend,
                polarization_angle=pol_angle,
            )
            if backend is not None:
                i_map = backend.to_numpy(i_map)
                q_map = backend.to_numpy(q_map)
                u_map = backend.to_numpy(u_map)
                v_map = backend.to_numpy(v_map)
            accum_i += i_map * point_i_scale
            if any_pol:
                accum_q += q_map * point_pol_scale
                accum_u += u_map * point_pol_scale
                accum_v += v_map * point_pol_scale

        # --- Read back Stokes I as brightness temperature ---
        combined_I[freq_idx] = strategy.accum_i_to_tb(
            accum_i, freq, omega_pixel, kelvin_per_jansky
        ).astype(hp_dtype)

        # --- Polarization: accumulator → K_RJ (identity in K, ÷rj from Jy)
        if any_pol:
            pol_to_k = strategy.pol_accum_to_k(kelvin_per_jansky)
            combined_Q[freq_idx] = (accum_q * pol_to_k).astype(hp_dtype)
            combined_U[freq_idx] = (accum_u * pol_to_k).astype(hp_dtype)
            combined_V[freq_idx] = (accum_v * pol_to_k).astype(hp_dtype)

    logger.info(
        f"Combined {len(models)} models into healpix_map "
        f"({n_freq} channels, nside={ref_nside}"
        f"{', stokes=IQUV' if any_pol else ''})"
    )

    # Flush and re-open read-only if memmap-backed.
    combined_I = finalize_cube(combined_I)
    if combined_Q is not None:
        combined_Q = finalize_cube(combined_Q)
    if combined_U is not None:
        combined_U = finalize_cube(combined_U)
    if combined_V is not None:
        combined_V = finalize_cube(combined_V)

    return {
        "healpix_maps": combined_I,
        "healpix_q_maps": combined_Q,
        "healpix_u_maps": combined_U,
        "healpix_v_maps": combined_V,
        "healpix_nside": ref_nside,
        "observation_frequencies": ref_freqs,
        "coordinate_frame": coordinate_frame,
        "ordering": ordering,
    }
