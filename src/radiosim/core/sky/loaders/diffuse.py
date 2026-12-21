"""Diffuse sky model loader functions (pygdsm, PySM3) for SkyModel.

Spatial ``region`` arguments use the client-side convention: maps are built
(or reprojected) first, then cropped to in-region HEALPix pixels via mask
selection in :mod:`radiosim.core.sky.loaders._healpix_builder`.
"""

from __future__ import annotations

import importlib
import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal
from urllib.error import URLError

import numpy as np

from radiosim.utils.network import (
    CachedDataUnavailableError,
    offline_policy,
    pygdsm_data_host,
    require_service,
    third_party_data_policy,
)

from ..containers import (
    MonopoleConvention,
    SkyProvenance,
    SourceSubtractionStatus,
    SubtractionGateMode,
    TangentPolarizationFrame,
)
from ..containers.constants import C_LIGHT, H_PLANCK, K_BOLTZMANN
from ..containers.point import POSITION_ANGLE_NORTH_THROUGH_WEST
from ..operations.frame_conversion import (
    HealpixFrame,
    require_healpix_frame,
    require_working_nside,
    resample_stokes_to_frame,
    warn_if_working_below_output,
)
from ..registry import DIFFUSE_MODELS, diffuse_sky_loader_registration, loader_registry
from ..support.frequencies import validate_observation_frequencies
from ..support.healpy import lazy_healpy as hp
from ..support.provenance_coverage import coverage_provenance
from ._healpix_builder import build_healpix_from_stokes_cube

if TYPE_CHECKING:
    from radiosim.core.precision import PrecisionConfig

    from ..containers.model import SkyModel
    from ..operations.region import SkyRegion
    from ..registry import DiffuseModelEntry

logger = logging.getLogger(__name__)


def _pysm3() -> Any:
    """Import ``pysm3`` (and its units) on demand with a friendly error.

    PySM3 is an optional dependency; this lazy helper keeps the sky package
    importable without it and mirrors ``_pyradiosky_cls()``.

    Returns
    -------
    tuple
        ``(pysm3, pysm3.units)``.
    """
    try:
        pysm3: Any = importlib.import_module("pysm3")
        pysm3_units: Any = importlib.import_module("pysm3.units")
    except ImportError as exc:
        raise ImportError(
            "Loading PySM3 sky models requires the optional 'pysm3' package. "
            "Install it with `pip install pysm3`."
        ) from exc
    return pysm3, pysm3_units


def _resolve_model_class(class_path: str) -> type:
    """Resolve a dotted class path to the actual class object.

    Parameters
    ----------
    class_path : str
        Fully qualified class name (e.g. ``"pygdsm.GlobalSkyModel"``).

    Returns
    -------
    type
        The resolved class.
    """
    import importlib

    module_name, class_name = class_path.rsplit(".", 1)
    module = importlib.import_module(module_name)
    return getattr(module, class_name)


# =========================================================================
# Listing helpers (module-level functions)
# =========================================================================


def list_diffuse_models() -> dict[str, str]:
    """List available diffuse sky models with their descriptions.

    Returns
    -------
    dict[str, str]
        Mapping of model name to description string.

    Examples
    --------
    >>> models = list_diffuse_models()
    >>> sorted(models)
    ['gsm2008', 'gsm2016', 'haslam', 'lfsm']
    >>> models["haslam"].startswith("Haslam 408 MHz")
    True
    """
    return {name: info.description for name, info in DIFFUSE_MODELS.items()}


def get_diffuse_model_info(model_name: str) -> dict[str, Any]:
    """Get configuration parameters and metadata for a diffuse sky model.

    Parameters
    ----------
    model_name : str
        Model name: ``"gsm2008"``, ``"gsm2016"``, ``"lfsm"``, ``"haslam"``.

    Returns
    -------
    dict
        Keys:

        - ``"parameters"`` : dict -- constructor keyword arguments and defaults
        - ``"freq_range_hz"`` : tuple[float, float] -- valid frequency range
        - ``"description"`` : str -- model description
        - ``"class_name"`` : str -- pygdsm class name

    Raises
    ------
    ValueError
        If ``model_name`` is not recognized.

    Examples
    --------
    >>> info = get_diffuse_model_info("gsm2008")
    >>> print(info["parameters"])
    {'freq_unit': 'Hz', 'basemap': 'haslam', 'interpolation': 'pchip', 'include_cmb': False}
    """
    model_name = model_name.lower()
    if model_name not in DIFFUSE_MODELS:
        raise ValueError(
            f"Unknown diffuse model '{model_name}'. "
            f"Available: {sorted(DIFFUSE_MODELS.keys())}"
        )

    info = DIFFUSE_MODELS[model_name]
    return {
        "parameters": dict(info.init_kwargs),
        "freq_range_hz": info.freq_range,
        "description": info.description,
        "class_name": info.class_path.rsplit(".", 1)[-1],
    }


def declared_diffuse_provenance(model: str) -> SkyProvenance | None:
    """Provenance ``load_diffuse_sky(model)`` declares for the whole sky.

    Built from registry metadata alone; nothing is downloaded or read, so the
    monopole temperature is ``None``. ``None`` for an unknown model name.
    """
    model = model.lower()
    if model not in DIFFUSE_MODELS:
        return None
    info = DIFFUSE_MODELS[model]
    return _build_diffuse_provenance(
        model=model,
        info=info,
        init_kwargs=dict(info.init_kwargs),
        include_cmb=bool(info.init_kwargs.get("include_cmb", False)),
        region=None,
        first_full_sky_mean=None,
    )


# =========================================================================
# Registered loader functions
# =========================================================================


@loader_registry.register_loader(
    "diffuse_sky",
    **diffuse_sky_loader_registration(
        config_fields=DIFFUSE_MODELS["gsm2008"].config_fields,
    ),
)
def load_diffuse_sky(
    model: str = "gsm2008",
    nside: int = 32,
    frequencies: Sequence[float] | np.ndarray | None = None,
    include_cmb: bool | None = None,
    basemap: str | None = None,
    interpolation: str | None = None,
    *,
    output_frame: HealpixFrame,
    precision: PrecisionConfig,
    working_nside: int | None = None,
    haslam_spectral_index: float | None = None,
    cmb_brightness: CmbBrightness | None = None,
    region: SkyRegion | None = None,
    memmap_path: str | None = None,
    brightness_conversion: str = "rayleigh-jeans",
    provenance: SkyProvenance | None = None,
) -> SkyModel:  # noqa: F821
    """
    Load a diffuse sky model (GSM, LFSM, Haslam) as multi-frequency HEALPix maps.

    Calls ``pygdsm.generate(freq)`` for each observation frequency and stores
    the results as a ``{freq: T_b_map}`` dictionary. This preserves the native
    PCA spectral model of pygdsm without any two-point power-law approximation.

    Parameters
    ----------
    model : str, default="gsm2008"
        Model name: "gsm2008", "gsm2016", "lfsm", "haslam".
    nside : int, default=32
        HEALPix NSIDE resolution.
    frequencies : np.ndarray, optional
        Explicit ordered observation frequencies in Hz.
    output_frame : {"icrs", "galactic"}
        Required; no default. pygdsm writes every model on Galactic HEALPix
        pixels. ``"galactic"`` keeps them: the native map is averaged down to
        ``nside`` (``healpy.ud_grade``) with no rotation and no interpolation,
        and the map is labelled Galactic. ``"icrs"`` rotates the map into ICRS
        at ``working_nside`` with astropy's Galactic-to-ICRS matrix (bilinear
        pixel rotation, :func:`radiosim.core.sky.rotate_scalar_map`), then
        averages it down to ``nside``. See :func:`convert_healpix_frame` for
        moving a Galactic map to ICRS later.
    working_nside : int or None, default=None
        NSIDE the native map is set to before rotation (``"icrs"``) or before
        the final average (both routes). ``None`` uses the model's native
        NSIDE (GSM2008 and Haslam 512, GSM2016 1024, LFSM 256).
    include_cmb : bool or None, default=None
        Add the CMB to the map. If None, uses the default from the model's
        ``init_kwargs`` (False for all models). RadioSim adds it itself, in
        the form ``cmb_brightness`` names; pygdsm's own ``include_cmb`` is
        never used.
    haslam_spectral_index : float or None
        Required for ``"haslam"``, refused for the other models: the
        brightness-temperature index ``beta`` of the single power law
        ``T(nu) = T_408 (nu / 408 MHz)**beta`` that carries the 408 MHz map
        to every frequency. There is no default; pygdsm's own -2.6 is one
        choice, measured values run from about -2.5 to -2.9 with frequency
        and sky position.
    cmb_brightness : {"rayleigh_jeans", "thermodynamic", "linearized"} or None
        How the CMB at ``T0 = 2.725 K`` (pygdsm's value) enters the
        Rayleigh-Jeans map, with ``x = h nu / (k T0)`` (CODATA 2018
        constants). ``"rayleigh_jeans"``: as its Rayleigh-Jeans brightness
        ``T0 x / (exp(x) - 1)``. ``"thermodynamic"``: as ``T0`` itself, which
        is what pygdsm adds for GSM2008 and removes from Haslam and LFSM.
        ``"linearized"``: as ``T0 x**2 exp(x) / (exp(x) - 1)**2``, the
        brightness of a small CMB temperature change scaled to ``T0``, which
        is what pygdsm's GSM2016 ``include_cmb`` adds (2.1795 K at 94 GHz).
        The three agree to 0.01 K up to 408 MHz. Required when ``include_cmb`` is
        True, and for ``"haslam"`` and ``"lfsm"`` always, because pygdsm
        removes the CMB from those templates (from the 408 MHz Haslam map
        before scaling, from each LFSM map); refused otherwise.
    basemap : str or None, default=None
        GSM2008-only: resolution basemap to use for PCA reconstruction.
        ``"haslam"`` (1 deg, best <1 GHz), ``"wmap"`` (2 deg, best for
        CMB frequencies), or ``"5deg"`` (native 5.1 deg PCA resolution).
        Raises ``ValueError`` if set for non-GSM2008 models.
        When None, uses the default from ``DIFFUSE_MODELS`` (``"haslam"``).
    interpolation : str or None, default=None
        GSM2008-only: frequency interpolation method.
        ``"pchip"`` (monotone, no overshoot) or ``"cubic"`` (cubic spline,
        closer to the original paper but can overshoot).
        Raises ``ValueError`` if set for non-GSM2008 models.
        When None, uses the default from ``DIFFUSE_MODELS`` (``"pchip"``).
    brightness_conversion : str, default="rayleigh-jeans"
        Temperature definition the maps carry, used for T -> Jy:
        ``"rayleigh-jeans"`` or ``"planck"``. Every pygdsm model returns
        Rayleigh-Jeans (antenna) temperature: GSM2008, LFSM and Haslam document
        "antenna temperature units (K)", and GSM2016 is requested with
        ``data_unit="TRJ"``. ``"planck"`` would reinterpret those RJ values as
        Planck brightness temperatures.
    provenance : SkyProvenance, optional
        Explicit provenance override. When omitted, provenance is generated
        from diffuse-catalog metadata and the selected region.

    Returns
    -------
    SkyModel
        Sky model in healpix_map mode with one T_b map per frequency.

    Raises
    ------
    ValueError
        If ``frequencies`` is missing or invalid, if the model name is unknown,
        or if ``basemap``/``interpolation`` are set for a non-GSM2008 model,
        if a frequency lies outside the model's range (``freq_range_hz`` of
        :func:`get_diffuse_model_info`), or if ``haslam_spectral_index`` or
        ``cmb_brightness`` is missing where required or set where it has no
        effect.

    Examples
    --------
    >>> freqs = np.linspace(100e6, 120e6, 20)
    >>> from radiosim.core.precision import PrecisionConfig
    >>> precision = PrecisionConfig.double()
    >>> sky = load_diffuse_sky(
    ...     model="gsm2008",
    ...     nside=32,
    ...     frequencies=freqs,
    ...     output_frame="galactic",
    ...     precision=precision,
    ... )
    >>> sky.healpix.coordinate_frame
    'galactic'

    >>> sky = load_diffuse_sky(
    ...     model="gsm2008",
    ...     nside=32,
    ...     frequencies=freqs,
    ...     basemap="wmap",
    ...     interpolation="cubic",
    ...     output_frame="icrs",
    ...     precision=precision,
    ... )

    """
    from ..containers.model import SkyModel

    model = model.lower()
    info = _validate_diffuse_model_args(model, basemap, interpolation)
    frame = require_healpix_frame(output_frame, label="load_diffuse_sky output_frame")
    working = require_working_nside(working_nside, label="working_nside")
    if frequencies is None:
        raise ValueError("load_diffuse_sky requires explicit 'frequencies' in Hz.")
    frequencies = validate_observation_frequencies(
        frequencies,
        label="load_diffuse_sky frequencies",
    )
    add_cmb = bool(
        info.init_kwargs.get("include_cmb", False)
        if include_cmb is None
        else include_cmb
    )
    issues = diffuse_convention_issues(
        model,
        include_cmb=add_cmb,
        haslam_spectral_index=haslam_spectral_index,
        cmb_brightness=cmb_brightness,
    )
    if issues:
        raise ValueError(f"load_diffuse_sky({model!r}): " + "; ".join(issues))
    _require_model_frequencies(model, info, frequencies)

    model_class = _resolve_model_class(info.class_path)
    n_freq = len(frequencies)

    logger.info(
        f"Loading {model.upper()}: {n_freq} frequencies "
        f"({frequencies[0] / 1e6:.1f}\u2013{frequencies[-1] / 1e6:.1f} MHz), nside={nside}"
    )
    logger.info(f"Model info: {info.description}")

    init_kwargs = dict(info.init_kwargs)
    # The CMB is added below, in the form cmb_brightness names.
    init_kwargs["include_cmb"] = False
    if haslam_spectral_index is not None:
        init_kwargs["spectral_index"] = float(haslam_spectral_index)
    if basemap is not None:
        init_kwargs["basemap"] = basemap
    if interpolation is not None:
        init_kwargs["interpolation"] = interpolation

    require_service(
        "pygdsm_data",
        f"load {model.upper()}",
        strict=False,
        host=pygdsm_data_host(model),
    )
    cache_note = _offline_pygdsm_note(model) if offline_policy() else None
    pygdsm_instance = _instantiate_pygdsm(model, model_class, init_kwargs)

    npix = hp.nside2npix(nside)
    first_full_sky_mean: float | None = None
    used_working_nside: int | None = working

    def _iter_stokes_rows():
        nonlocal first_full_sky_mean, used_working_nside
        for fi, freq in enumerate(frequencies):
            native = _pygdsm_rayleigh_jeans(model, pygdsm_instance, float(freq))
            native = native + _cmb_adjustment_k(
                info,
                float(freq),
                include_cmb=add_cmb,
                cmb_brightness=cmb_brightness,
                haslam_spectral_index=haslam_spectral_index,
            )
            work = int(hp.get_nside(native)) if working is None else working
            used_working_nside = work
            if fi == 0:
                warn_if_working_below_output(work, nside, label="load_diffuse_sky")
            temp_map, _, _, _ = resample_stokes_to_frame(
                (native, None, None, None),
                source_frame="galactic",
                target_frame=frame,
                working_nside=work,
                nside_out=nside,
            )
            if fi == 0:
                first_full_sky_mean = float(np.mean(temp_map))
            yield (temp_map,)

    healpix = build_healpix_from_stokes_cube(
        stokes_rows=_iter_stokes_rows(),
        nside=nside,
        frequencies=frequencies,
        coordinate_frame=frame,
        region=region,
        precision=precision,
        memmap_path=memmap_path,
        ordering="ring",
    )

    logger.info(
        f"{model.upper()} loaded: {healpix.n_pixels}/{npix} pixels "
        f"\u00d7 {n_freq} frequencies"
    )

    if provenance is None:
        provenance = _build_diffuse_provenance(
            model=model,
            info=info,
            init_kwargs=init_kwargs,
            include_cmb=add_cmb,
            region=region,
            first_full_sky_mean=first_full_sky_mean,
        )
        provenance = provenance.replace(
            notes="; ".join(
                [
                    f"{provenance.notes}",
                    *_convention_notes(
                        model,
                        include_cmb=add_cmb,
                        haslam_spectral_index=haslam_spectral_index,
                        cmb_brightness=cmb_brightness,
                    ),
                    _frame_note(frame, used_working_nside),
                    *([cache_note] if cache_note is not None else []),
                ]
            )
        )

    return SkyModel(
        healpix=healpix,
        model_name=model,
        brightness_conversion=brightness_conversion,
        provenance=provenance,
        precision=precision,
    )


#: How the CMB enters a Rayleigh-Jeans map (``cmb_brightness``).
CmbBrightness = Literal["rayleigh_jeans", "thermodynamic", "linearized"]
_CMB_BRIGHTNESS: tuple[str, ...] = ("rayleigh_jeans", "thermodynamic", "linearized")

#: The CMB temperature pygdsm adds and subtracts (K).
PYGDSM_T_CMB_K = 2.725


def cmb_rayleigh_jeans_k(frequency_hz: float, t_cmb_k: float = PYGDSM_T_CMB_K) -> float:
    """Rayleigh-Jeans brightness of a blackbody at ``t_cmb_k`` (K).

    ``T x / (exp(x) - 1)`` with ``x = h nu / (k T)``, CODATA 2018 constants;
    ``expm1`` keeps it exact to rounding at low frequency.
    """
    x = H_PLANCK * frequency_hz / (K_BOLTZMANN * t_cmb_k)
    return float(t_cmb_k * x / np.expm1(x))


def cmb_linearized_k(frequency_hz: float, t_cmb_k: float = PYGDSM_T_CMB_K) -> float:
    """``T dB/dT`` of a blackbody at ``t_cmb_k``, in Rayleigh-Jeans kelvin.

    ``T x**2 exp(x) / (exp(x) - 1)**2``: the brightness of a small temperature
    change, applied to the whole of ``t_cmb_k``. This is pygdsm's GSM2016
    ``include_cmb`` term (``K_CMB2MJysr(T0, nu)``), with CODATA 2018 constants.
    """
    x = H_PLANCK * frequency_hz / (K_BOLTZMANN * t_cmb_k)
    return float(t_cmb_k * x * x * np.exp(x) / np.expm1(x) ** 2)


def cmb_brightness_k(form: str, frequency_hz: float) -> float:
    """The CMB at ``T0 = 2.725 K`` in Rayleigh-Jeans kelvin, in a named form."""
    if form == "rayleigh_jeans":
        return cmb_rayleigh_jeans_k(frequency_hz)
    if form == "linearized":
        return cmb_linearized_k(frequency_hz)
    if form == "thermodynamic":
        return PYGDSM_T_CMB_K
    raise ValueError(f"unknown cmb_brightness {form!r}")


def diffuse_convention_issues(
    model: str,
    *,
    include_cmb: bool,
    haslam_spectral_index: float | None,
    cmb_brightness: str | None,
) -> list[str]:
    """What a pygdsm load leaves unstated or states without effect.

    Empty when the load is fully stated. ``haslam_spectral_index`` belongs to
    ``"haslam"`` alone. ``cmb_brightness`` is needed when the CMB is added
    (``include_cmb``) or when pygdsm removed it from the template (Haslam,
    LFSM), and refused when neither holds.
    """
    model = model.lower()
    if model not in DIFFUSE_MODELS:
        return []
    info = DIFFUSE_MODELS[model]
    issues: list[str] = []
    if model == "haslam":
        if haslam_spectral_index is None:
            issues.append(
                "'haslam_spectral_index' is required (no default): the "
                "brightness-temperature index beta of the power law from 408 "
                "MHz, for example -2.6 (pygdsm's value)"
            )
        elif not np.isfinite(float(haslam_spectral_index)):
            issues.append("'haslam_spectral_index' must be finite")
    elif haslam_spectral_index is not None:
        issues.append(
            f"'haslam_spectral_index' applies only to 'haslam', not {model!r}"
        )
    needs_cmb = include_cmb or info.template_cmb != "none"
    if needs_cmb and cmb_brightness is None:
        why = (
            "include_cmb adds the CMB"
            if include_cmb
            else f"pygdsm removed the CMB from the {model} template"
        )
        issues.append(
            f"'cmb_brightness' is required ({why}): 'rayleigh_jeans' (the CMB's "
            "Rayleigh-Jeans brightness T0 x/(exp(x)-1)), 'thermodynamic' "
            "(T0 = 2.725 K itself, as pygdsm's GSM2008, Haslam and LFSM) or "
            "'linearized' (T0 x^2 e^x/(e^x-1)^2, as pygdsm's GSM2016)"
        )
    elif cmb_brightness is not None and cmb_brightness not in _CMB_BRIGHTNESS:
        issues.append(
            f"'cmb_brightness' must be one of {list(_CMB_BRIGHTNESS)}, "
            f"got {cmb_brightness!r}"
        )
    elif not needs_cmb and cmb_brightness is not None:
        issues.append(
            f"'cmb_brightness' has no effect on {model!r} without include_cmb; "
            "remove it"
        )
    return issues


def _require_model_frequencies(
    model: str, info: DiffuseModelEntry, frequencies: np.ndarray
) -> None:
    """Refuse frequencies outside the model's stated range."""
    low, high = info.freq_range
    outside = [float(f) for f in frequencies if not low <= float(f) <= high]
    if outside:
        raise ValueError(
            f"{model} is defined from {low / 1e6:g} to {high / 1e6:g} MHz; "
            f"{len(outside)} frequenc{'y' if len(outside) == 1 else 'ies'} "
            f"outside it (first {outside[0] / 1e6:g} MHz)"
        )


#: K_RJ per MJy/sr at 1 Hz: ``1e-20 c^2 / (2 k)``, CODATA 2018.
_K_RJ_PER_MJYSR_HZ2 = 1e-20 * float(C_LIGHT) ** 2 / (2.0 * K_BOLTZMANN)


def gsm2016_mjysr_float64(instance: Any, frequency_hz: float) -> np.ndarray:
    """pygdsm's GSM2016 intensity (MJy/sr, RING) at one frequency, in float64.

    The same PCA as ``GlobalSkyModel16.generate``: the component spectra and
    the overall scaling interpolated in log frequency (pchip or cubic, as the
    instance is set), then summed over the six component maps. pygdsm rounds
    that sum to float32 (``np.single``), a floor of 6e-8 relative; it is
    kept in float64 here. The frequency is converted to GHz through astropy
    units, as pygdsm does: ``150e6 / 1e9`` is 0.15 but astropy gives
    0.15000000000000002, and that last bit moved 2 of 12.6 million
    float32 pixels by one ulp (hi resolution, cubic, 150 MHz). With the same
    conversion, ``np.single`` of this result equals pygdsm's ``generate``
    bit for bit in every case measured: both resolutions, pchip and cubic,
    15 frequencies from 10 MHz to 5 THz.
    """
    import importlib

    # scipy.interpolate and astropy.units ship no usable type information.
    interpolate: Any = importlib.import_module("scipy.interpolate")
    units: Any = importlib.import_module("astropy.units")
    interp1d, pchip = interpolate.interp1d, interpolate.pchip
    spec = np.asarray(instance.spec_nf, dtype=np.float64)
    ln_freqs = np.log(spec[0])
    if instance.interpolation_method == "cubic":
        scaling_fn = interp1d(ln_freqs, np.log(spec[1]), kind="cubic")
        component_fns = [
            interp1d(ln_freqs, spec[2 + i], kind="cubic") for i in range(6)
        ]
    else:
        scaling_fn = pchip(ln_freqs, np.log(spec[1]))
        component_fns = [pchip(ln_freqs, spec[2 + i]) for i in range(6)]
    frequency_ghz = (np.array(frequency_hz) * units.Unit("Hz")).to("GHz").value
    ln_f = np.log(np.array([frequency_ghz], dtype=np.float64))
    components: np.ndarray = np.vstack(
        [np.asarray(fn(ln_f), dtype=np.float64) for fn in component_fns]
    )
    scaling = np.exp(np.asarray(scaling_fn(ln_f), dtype=np.float64))
    nested = np.einsum("cf,pc,f->fp", components, instance.map_ni.T, scaling)[0]
    return np.asarray(hp.reorder(nested, n2r=True), dtype=np.float64)


def _pygdsm_rayleigh_jeans(
    model: str, instance: Any, frequency_hz: float
) -> np.ndarray:
    """A pygdsm model's CMB-free map at one frequency, in K_RJ, float64."""
    if model == "gsm2016":
        mjysr = gsm2016_mjysr_float64(instance, frequency_hz)
        return mjysr * (_K_RJ_PER_MJYSR_HZ2 / frequency_hz**2)
    return np.asarray(instance.generate(frequency_hz), dtype=np.float64)


def _cmb_adjustment_k(
    info: DiffuseModelEntry,
    frequency_hz: float,
    *,
    include_cmb: bool,
    cmb_brightness: str | None,
    haslam_spectral_index: float | None,
) -> float:
    """What RadioSim adds (K) to pygdsm's CMB-free map at one frequency.

    pygdsm removed ``T0`` (thermodynamic) from the Haslam 408 MHz map and from
    each LFSM map; under another form the removed amount becomes that form's
    brightness (carried by the Haslam power law), and under ``thermodynamic``
    nothing changes. ``include_cmb`` then adds the CMB in the stated form.
    """
    if cmb_brightness is None:
        return 0.0
    t0 = PYGDSM_T_CMB_K
    adjustment = 0.0
    if cmb_brightness != "thermodynamic":
        if info.template_cmb == "subtracted_at_reference":
            reference = info.template_cmb_frequency_hz
            assert reference is not None and haslam_spectral_index is not None
            adjustment += (t0 - cmb_brightness_k(cmb_brightness, reference)) * (
                frequency_hz / reference
            ) ** float(haslam_spectral_index)
        elif info.template_cmb == "subtracted_per_frequency":
            adjustment += t0 - cmb_brightness_k(cmb_brightness, frequency_hz)
    if include_cmb:
        adjustment += cmb_brightness_k(cmb_brightness, frequency_hz)
    return adjustment


def _convention_notes(
    model: str,
    *,
    include_cmb: bool,
    haslam_spectral_index: float | None,
    cmb_brightness: str | None,
) -> list[str]:
    """Provenance notes stating the conventions a pygdsm load used."""
    notes: list[str] = []
    if haslam_spectral_index is not None:
        notes.append(f"haslam_spectral_index={float(haslam_spectral_index)!r}")
    if cmb_brightness is not None:
        notes.append(
            f"cmb_brightness={cmb_brightness}, T_CMB={PYGDSM_T_CMB_K} K, "
            f"CMB {'added' if include_cmb else 'not added'}"
        )
    if model == "gsm2016":
        notes.append("PCA summed in float64; MJy/sr to K_RJ with CODATA 2018")
    return notes


def _validate_diffuse_model_args(
    model: str,
    basemap: str | None,
    interpolation: str | None,
) -> DiffuseModelEntry:
    """Validate the model name and GSM2008-only options; return its entry."""
    if model not in DIFFUSE_MODELS:
        raise ValueError(
            f"Unknown model '{model}'. Available: {list(DIFFUSE_MODELS.keys())}"
        )
    if basemap is not None and model != "gsm2008":
        raise ValueError(
            f"'basemap' is only supported for gsm2008, not '{model}'. "
            f"Remove the basemap parameter or use model='gsm2008'."
        )
    if interpolation is not None and model != "gsm2008":
        raise ValueError(
            f"'interpolation' is only supported for gsm2008, not '{model}'. "
            f"Remove the interpolation parameter or use model='gsm2008'."
        )
    return DIFFUSE_MODELS[model]


def _frame_note(frame: HealpixFrame, working_nside: int | None) -> str:
    """The provenance note recording a diffuse load's frame choice."""
    route = (
        "rotated Galactic->ICRS (astropy matrix) at"
        if frame == "icrs"
        else "kept Galactic, averaged from"
    )
    return f"output_frame={frame}, {route} working_nside={working_nside}"


def pygdsm_data_urls(model: str) -> tuple[str, ...]:
    """The URLs pygdsm tries for the data file of ``model``, in its order.

    Read from ``pygdsm.component_data``; astropy's download cache files a
    data file under the URL it came from.
    """
    import importlib

    # pygdsm ships no type information.
    data: Any = importlib.import_module("pygdsm.component_data")
    name = {
        "gsm2008": "GSM_DATA_URL",
        "gsm2016": "GSM2016_DATA_URL",
        "lfsm": "LFSM_DATA_URL",
        "haslam": "HASLAM_DATA_URL",
    }[model]
    return tuple(str(url) for url in getattr(data, name))


def _offline_pygdsm_note(model: str) -> str:
    """Provenance note naming the cached file an offline load reads.

    Raises :class:`CachedDataUnavailableError` when none of the model's URLs
    is in astropy's download cache, before pygdsm is entered.
    """
    import importlib

    # astropy.utils.data ships no type information.
    data: Any = importlib.import_module("astropy.utils.data")
    urls = pygdsm_data_urls(model)
    for url in urls:
        if data.is_url_in_cache(url):
            return f"offline: pygdsm data read from the astropy download cache ({url})"
    raise CachedDataUnavailableError(
        f"Cannot load {model.upper()}: its pygdsm data file is not in the astropy "
        f"download cache and the offline policy forbids fetching it. Load the "
        f"model once with network access; the cache is searched for "
        f"{' and '.join(urls)}."
    )


def _instantiate_pygdsm(
    model: str, model_class: type, init_kwargs: dict[str, Any]
) -> Any:
    """Construct a pygdsm model instance, mapping network failures cleanly."""
    try:
        with third_party_data_policy():
            return model_class(**init_kwargs)
    except (TypeError, ValueError, KeyError, ImportError):
        # Bad basemap/version/argument or a missing optional dependency is a
        # configuration error, not a network failure: surface it as-is rather
        # than mislabeling it as a ConnectionError.
        raise
    except Exception as e:
        raise ConnectionError(
            f"Failed to initialize {model.upper()}: {e}\n"
            "This model requires internet access to download data files "
            "on first use. Check your network connection, or verify that "
            f"{pygdsm_data_host(model)} is reachable."
        ) from e


def _build_diffuse_provenance(
    *,
    model: str,
    info: DiffuseModelEntry,
    init_kwargs: dict[str, Any],
    include_cmb: bool,
    region: SkyRegion | None,
    first_full_sky_mean: float | None,
) -> SkyProvenance:
    """Assemble pygdsm provenance from catalog metadata + runtime choices."""
    del init_kwargs
    if include_cmb:
        monopole_convention = MonopoleConvention.ABSOLUTE_WITH_CMB
    else:
        monopole_convention = info.default_monopole_convention

    native_res_rad = (
        float(info.native_resolution_arcmin) * (np.pi / 180.0) / 60.0
        if info.native_resolution_arcmin is not None
        else None
    )
    angular_resolution_rad = (
        (native_res_rad, float(np.pi)) if native_res_rad is not None else None
    )

    if info.source_subtracted_above_jy is not None:
        src_sub = SourceSubtractionStatus.ABOVE_THRESHOLD
        src_sub_threshold = float(info.source_subtracted_above_jy)
        src_sub_freq = (
            float(info.source_subtraction_freq_hz)
            if info.source_subtraction_freq_hz is not None
            else None
        )
        src_sub_method = "gaussian_fit_inpaint"
        # Subtracted once, on the single-frequency survey map the model scales
        # to every other frequency.
        src_sub_gate = SubtractionGateMode.REFERENCE
    else:
        src_sub = SourceSubtractionStatus.NONE
        src_sub_threshold = None
        src_sub_freq = None
        src_sub_method = None
        src_sub_gate = None

    coverage = coverage_provenance(is_full_sky=True, region=region)
    monopole_k = first_full_sky_mean if region is None else None

    return SkyProvenance(
        flux_completeness_jy=None,
        flux_completeness_freq_hz=None,
        angular_resolution_rad=angular_resolution_rad,
        sky_coverage=coverage.sky_coverage,
        coverage_fraction=coverage.coverage_fraction,
        coverage_footprint=coverage.coverage_footprint,
        monopole_convention=monopole_convention,
        monopole_k=monopole_k,
        source_subtraction=src_sub,
        source_subtraction_threshold_jy=src_sub_threshold,
        source_subtraction_freq_hz=src_sub_freq,
        source_subtraction_gate_mode=src_sub_gate,
        source_subtraction_method=src_sub_method,
        notes=f"pygdsm/{model}",
    )


def create_pygdsm_model(
    model: str = "gsm2008",
    include_cmb: bool | None = None,
    basemap: str | None = None,
    interpolation: str | None = None,
    haslam_spectral_index: float | None = None,
) -> Any:
    """Create a pygdsm model instance for standalone use.

    Use this when you need direct access to pygdsm functionality
    (e.g. ``generate()``, ``view()``, ``write_fits()``) without
    going through SkyModel.

    Parameters
    ----------
    model : str, default="gsm2008"
        Model name: "gsm2008", "gsm2016", "lfsm", "haslam".
    include_cmb : bool or None
        Include CMB. None uses model default.
    basemap : str or None
        GSM2008-only basemap parameter.
    interpolation : str or None
        GSM2008-only interpolation parameter.
    haslam_spectral_index : float or None
        Required for ``"haslam"`` (pygdsm's ``spectral_index``), refused
        otherwise; there is no default.

    Returns
    -------
    object
        A pygdsm model instance (e.g. GlobalSkyModel). It is pygdsm's own
        object: ``include_cmb`` is pygdsm's (thermodynamic 2.725 K, and for
        GSM2016 a linearised term), and GSM2016 returns float32.
    """
    model = model.lower()
    if model not in DIFFUSE_MODELS:
        raise ValueError(
            f"Unknown model '{model}'. Available: {list(DIFFUSE_MODELS.keys())}"
        )
    info = DIFFUSE_MODELS[model]
    model_class = _resolve_model_class(info.class_path)
    init_kwargs = dict(info.init_kwargs)
    if include_cmb is not None:
        init_kwargs["include_cmb"] = include_cmb
    if basemap is not None:
        init_kwargs["basemap"] = basemap
    if interpolation is not None:
        init_kwargs["interpolation"] = interpolation
    if (model == "haslam") != (haslam_spectral_index is not None):
        raise ValueError(
            "'haslam_spectral_index' is required for 'haslam' and refused for "
            f"other models (model={model!r})"
        )
    if haslam_spectral_index is not None:
        init_kwargs["spectral_index"] = float(haslam_spectral_index)
    with third_party_data_policy():
        return model_class(**init_kwargs)


def create_gsm_observer(
    basemap: str = "haslam",
    interpolation: str = "pchip",
    include_cmb: bool = False,
) -> Any:
    """Create a ``GSMObserver08`` with configurable GSM2008 parameters.

    The returned observer can be used to generate simulated sky views for
    a specific location, time, and frequency using the ``pygdsm``
    observation framework.

    Parameters
    ----------
    basemap : str, default="haslam"
        Resolution basemap: ``"haslam"`` (1 deg), ``"wmap"`` (2 deg),
        or ``"5deg"`` (native 5.1 deg PCA resolution).
    interpolation : str, default="pchip"
        Frequency interpolation: ``"pchip"`` (monotone, no overshoot)
        or ``"cubic"`` (cubic spline).
    include_cmb : bool, default=False
        Include CMB contribution (2.725 K).

    Returns
    -------
    GSMObserver08
        A pygdsm observer ready for ``.generate()`` after setting
        location and time via ``.lat``, ``.lon``, ``.date``.

    Examples
    --------
    Not executed: building the observer downloads and reads the ``pygdsm``
    basemap data, and ``pyephem`` dates use ``YYYY/MM/DD hh:mm:ss``, not ISO
    8601.

    .. code-block:: python

        obs = create_gsm_observer(basemap="wmap")
        obs.lat = "-30.72"
        obs.lon = "21.43"
        obs.date = "2025/01/15 00:00:00"
        sky = obs.generate(150e6)
    """
    pygdsm: Any = importlib.import_module("pygdsm")
    GlobalSkyModel: Any = pygdsm.GlobalSkyModel
    GSMObserver08: Any = pygdsm.GSMObserver08

    with third_party_data_policy():
        gsm = GlobalSkyModel(
            freq_unit="Hz",
            basemap=basemap,
            interpolation=interpolation,
            include_cmb=include_cmb,
        )
        observer = GSMObserver08()
    observer.gsm = gsm
    return observer


def pysm3_native_nside(components: Sequence[str]) -> int:
    """The largest native NSIDE PySM3 declares for ``components``.

    PySM3 3.x gives each preset a ``max_nside`` in its ``presets.cfg``, the
    resolution of its templates, and uses 512 for a preset that names none.
    """
    import importlib

    # PySM3 ships no type information.
    presets: dict[str, dict[str, Any]] = importlib.import_module(
        "pysm3.sky"
    ).PRESET_MODELS
    native: list[int] = []
    for name in components:
        if name not in presets:
            raise ValueError(f"Unknown PySM3 preset {name!r}; known: {sorted(presets)}")
        native.append(int(presets[name].get("max_nside", 512)))
    return max(native)


def pysm3_evaluation_note(version: str, n_float32_exact: int, n_values: int) -> str:
    """Provenance note: the PySM3 release, and how many of the emitted values
    (native units, every Stokes row and frequency of this load) are exact
    float32 numbers.

    Measured, not inferred from the release: on PySM3 3.4.0 every ``s1`` and
    ``d1`` value is an exact float32 number (NSIDE 64 and 512, 150 MHz and
    30 GHz), although the returned array is float64, while no ``c1`` value
    is. A load whose values are all float32 numbers carries no more than
    float32 precision (about 6e-8 relative), whatever the precision preset.
    PySM3's changelog lists "Make sure models are evaluated in double
    precision" (galsci/pysm pull request 196) under 3.4.1; that release is
    not installed here and was not measured.
    """
    if n_values > 0 and n_float32_exact == n_values:
        return (
            f"pysm3 {version}: all {n_values} emitted values are exact float32 "
            "numbers (float32-limited, about 6e-8 relative)"
        )
    return (
        f"pysm3 {version}: {n_float32_exact} of {n_values} emitted values are "
        "exact float32 numbers"
    )


#: PySM3 classes whose presets (``c1``-``c4`` in PySM3 3.4) are CMB maps:
#: lensed or unlensed anisotropy with no monopole.
PYSM3_CMB_CLASSES = frozenset({"CMBLensed", "CMBMap", "WebSkyCMB"})


def pysm3_cmb_presets(components: Sequence[str]) -> list[str]:
    """The presets in ``components`` that PySM3 builds from a CMB class.

    Decided by each preset's ``class`` in PySM3's ``presets.cfg``, not by its
    name: ``co1`` (CO lines) and ``cib1`` (CIB) are not CMB.
    """
    import importlib

    presets: dict[str, dict[str, Any]] = importlib.import_module(
        "pysm3.sky"
    ).PRESET_MODELS
    found: list[str] = []
    for name in components:
        if name not in presets:
            raise ValueError(f"Unknown PySM3 preset {name!r}; known: {sorted(presets)}")
        if presets[name].get("class") in PYSM3_CMB_CLASSES:
            found.append(name)
    return found


#: Provenance note of a PySM3 load under the offline policy.
PYSM3_OFFLINE_NOTE = (
    "offline: PySM3 data read from local files only (the astropy download "
    "cache or a PySM3 data folder)"
)


def _pysm3_cache_error(
    components: Sequence[str], error: Exception
) -> CachedDataUnavailableError:
    """Name the data file an offline PySM3 load did not find."""
    return CachedDataUnavailableError(
        f"Cannot load PySM3 {list(components)}: a data file is not in the astropy "
        f"download cache and the offline policy forbids fetching it ({error}). "
        "Load the components once with network access at the same "
        "'working_nside' and frequencies, which decide the files some "
        "components need."
    )


@loader_registry.register_loader(
    "pysm3",
    config_section="pysm3",
    use_flag="use_pysm3",
    representations=("healpix_map",),
    category="diffuse",
    network_services=("pysm3_data",),
    config_fields=[
        "components",
        "nside",
        "include_polarization",
        "output_frame",
        "working_nside",
    ],
)
def load_pysm3(
    components: str | list[str] = "s1",
    nside: int = 64,
    frequencies: Sequence[float] | np.ndarray | None = None,
    include_polarization: bool = False,
    *,
    output_frame: HealpixFrame,
    precision: PrecisionConfig,
    working_nside: int | None = None,
    region: SkyRegion | None = None,
    memmap_path: str | None = None,
    brightness_conversion: str = "rayleigh-jeans",
    provenance: SkyProvenance | None = None,
) -> SkyModel:  # noqa: F821
    """
    Load a PySM3 diffuse sky model as multi-frequency HEALPix maps.

    Generates one brightness temperature map per observation frequency
    using PySM3's native per-channel computation, on PySM's Galactic pixels,
    and stores it in ``output_frame`` using the configured HEALPix precision.

    Parameters
    ----------
    components : str or list of str, default="s1"
        PySM3 preset string(s) (e.g. "s1", "d1", ["s1", "d1", "f1"]).
        See PySM3 documentation for available presets.
    nside : int, default=64
        HEALPix NSIDE resolution.
    frequencies : np.ndarray, optional
        Explicit ordered observation frequencies in Hz.
    output_frame : {"icrs", "galactic"}
        Required; no default. PySM3 computes on Galactic HEALPix pixels.
        ``"galactic"`` keeps them: the map is averaged down to ``nside`` with
        ``healpy.ud_grade``, with no rotation and no interpolation.
        ``"icrs"`` rotates it into ICRS at ``working_nside`` with astropy's
        Galactic-to-ICRS matrix and then averages it down: Stokes I by pixel
        rotation on both the polarized and unpolarized paths (so they give
        the same I), Q/U by spin-2 harmonic rotation
        (:func:`radiosim.core.sky.rotate_linear_polarization`).
    working_nside : int or None, default=None
        NSIDE PySM3 computes the emission at, before any rotation and the
        final average. ``None`` uses the components' native NSIDE: the
        largest ``max_nside`` PySM3's ``presets.cfg`` gives them (512 for a
        preset that names none, up to 8192), which can be large and slow.
    include_polarization : bool, default=False
        If True, extract Stokes Q and U maps from PySM3 in addition to
        Stokes I. The data is in K_RJ units; ``brightness_conversion``
        is forced to ``"rayleigh-jeans"`` when polarization is included.
        PySM3 writes Q/U in the HEALPix/COSMO convention (position angle
        North through West); ``U`` is negated to RadioSim's IAU
        North-through-East sense, and the payload carries the canonical
        tangent frame of ``output_frame``.  A ``tangent_polarization_frame``
        declared on this source describes this IAU output, so only that
        canonical declaration is accepted.
    brightness_conversion : str, default="rayleigh-jeans"
        Temperature definition the maps carry, used for T -> Jy. PySM3
        emission is converted to ``K_RJ`` here, so the default matches the
        data; ``"planck"`` would reinterpret RJ values as Planck brightness
        temperatures. Forced to ``"rayleigh-jeans"`` when
        ``include_polarization=True``.
    provenance : SkyProvenance, optional
        Explicit provenance override. When omitted, provenance is generated
        from PySM component metadata and the selected region.

    Returns
    -------
    SkyModel
        Sky model in healpix_map mode.

    Raises
    ------
    ValueError
        If ``frequencies`` is missing or invalid.
    """
    pysm3, pysm3_u = _pysm3()

    from ..containers.model import SkyModel

    frame = require_healpix_frame(output_frame, label="load_pysm3 output_frame")
    working = require_working_nside(working_nside, label="working_nside")
    if frequencies is None:
        raise ValueError("load_pysm3 requires explicit 'frequencies' in Hz.")
    frequencies = validate_observation_frequencies(
        frequencies,
        label="load_pysm3 frequencies",
    )

    if include_polarization:
        if brightness_conversion != "rayleigh-jeans":
            logger.info(
                "Using Rayleigh-Jeans conversion (required: polarized K_RJ data)"
            )
        brightness_conversion = "rayleigh-jeans"
    else:
        if brightness_conversion == "planck":
            logger.debug("Using Planck conversion (Stokes I only, user override)")
        else:
            logger.debug("Using Rayleigh-Jeans conversion (K_RJ data, default)")

    components_list = [components] if isinstance(components, str) else list(components)
    n_freq = len(frequencies)

    logger.info(
        f"Loading PySM3 components {components_list}: {n_freq} frequencies "
        f"({frequencies[0] / 1e6:.1f}\u2013{frequencies[-1] / 1e6:.1f} MHz), "
        f"nside={nside}, polarization={'IQUV' if include_polarization else 'I'}"
    )

    require_service("pysm3_data", f"load PySM3 {components_list}", strict=False)

    if working is None:
        working = pysm3_native_nside(components_list)
    warn_if_working_below_output(working, nside, label="load_pysm3")

    try:
        with third_party_data_policy():
            pysm_sky = pysm3.Sky(nside=working, preset_strings=components_list)
    except Exception as e:
        if offline_policy() and isinstance(e, URLError):
            raise _pysm3_cache_error(components_list, e) from e
        raise ConnectionError(
            f"Failed to initialize PySM3 with components {components_list}: {e}\n"
            "PySM3 requires internet access to download data files on "
            "first use. Check your network connection, or verify that "
            "NERSC portal (portal.nersc.gov) is reachable."
        ) from e
    npix = hp.nside2npix(nside)
    first_full_sky_mean: float | None = None
    # (exact float32 values, all values) over the native emission of the load.
    float32_census = [0, 0]

    def _iter_stokes_rows():
        nonlocal first_full_sky_mean
        for fi, freq in enumerate(frequencies):
            # Some components (the WebSky ones) read data files here.
            try:
                with third_party_data_policy():
                    emission = pysm_sky.get_emission(freq * pysm3_u.Hz)
            except URLError as e:
                if offline_policy():
                    raise _pysm3_cache_error(components_list, e) from e
                raise
            native = np.asarray(emission.value, dtype=np.float64)
            float32_census[0] += int(
                np.count_nonzero(native == native.astype(np.float32))
            )
            float32_census[1] += int(native.size)
            emission_krj = emission.to(
                pysm3_u.K_RJ,
                equivalencies=pysm3_u.cmb_equivalencies(freq * pysm3_u.Hz),
            )
            i_gal = np.asarray(emission_krj[0], dtype=np.float64)
            q_gal: np.ndarray | None = None
            u_gal: np.ndarray | None = None
            if include_polarization and emission_krj.shape[0] >= 3:
                # PySM3 writes Q/U in the HEALPix/COSMO convention (angle North
                # through West, U_COSMO = -U_IAU); converted to IAU here, in
                # the Galactic basis, before any rotation of the basis.
                q_iau, u_iau = TangentPolarizationFrame.to_canonical(
                    stokes_q=np.asarray(emission_krj[1], dtype=np.float64),
                    stokes_u=np.asarray(emission_krj[2], dtype=np.float64),
                    position_angle=POSITION_ANGLE_NORTH_THROUGH_WEST,
                )
                q_gal = np.asarray(q_iau, dtype=np.float64)
                u_gal = np.asarray(u_iau, dtype=np.float64)
            i_row, q_row, u_row, _ = resample_stokes_to_frame(
                (i_gal, q_gal, u_gal, None),
                source_frame="galactic",
                target_frame=frame,
                working_nside=working,
                nside_out=nside,
            )
            if include_polarization and q_row is None:
                q_row = np.zeros_like(i_row)
                u_row = np.zeros_like(i_row)

            if fi == 0:
                first_full_sky_mean = float(np.mean(i_row))
            yield (i_row, q_row, u_row, None)

    healpix = build_healpix_from_stokes_cube(
        stokes_rows=_iter_stokes_rows(),
        nside=nside,
        frequencies=frequencies,
        coordinate_frame=frame,
        region=region,
        precision=precision,
        memmap_path=memmap_path,
        ordering="ring",
    )

    model_name = f"pysm3:{'+'.join(components_list)}"
    logger.info(
        f"PySM3 {components_list} loaded: {healpix.n_pixels}/{npix} pixels "
        f"\u00d7 {n_freq} frequencies"
        f"{', stokes=IQU' if include_polarization else ''}"
    )

    # No PySM3 preset carries the 2.725 K CMB monopole: the CMB presets are
    # anisotropy maps with zero mean, every other preset an absolute,
    # CMB-free brightness.
    cmb_presets = pysm3_cmb_presets(components_list)
    monopole_convention = (
        MonopoleConvention.MEAN_SUBTRACTED
        if len(cmb_presets) == len(components_list)
        else MonopoleConvention.ABSOLUTE_NO_CMB
    )
    cmb_note = (
        f"; CMB anisotropy only ({'+'.join(cmb_presets)}), no 2.725 K monopole"
        if cmb_presets
        else ""
    )

    # PySM3's native resolution depends on the chosen preset; as a conservative
    # lower bound take ~1.5 * pixel-scale at the chosen nside.
    pixel_res_rad = float(hp.nside2resol(nside))
    angular_resolution_rad = (pixel_res_rad, float(np.pi))

    coverage = coverage_provenance(is_full_sky=True, region=region)
    monopole_k = first_full_sky_mean if region is None else None

    evaluation_note = pysm3_evaluation_note(
        str(getattr(pysm3, "__version__", "unknown")), *float32_census
    )
    generated_provenance = SkyProvenance(
        angular_resolution_rad=angular_resolution_rad,
        sky_coverage=coverage.sky_coverage,
        coverage_fraction=coverage.coverage_fraction,
        coverage_footprint=coverage.coverage_footprint,
        monopole_convention=monopole_convention,
        monopole_k=monopole_k,
        source_subtraction=SourceSubtractionStatus.NONE,
        notes=(
            f"pysm3:{'+'.join(components_list)}; {_frame_note(frame, working)}"
            f"{cmb_note}; {evaluation_note}"
            f"{f'; {PYSM3_OFFLINE_NOTE}' if offline_policy() else ''}"
        ),
    )
    model_provenance = generated_provenance if provenance is None else provenance

    model = SkyModel(
        healpix=healpix,
        model_name=model_name,
        brightness_conversion=brightness_conversion,
        provenance=model_provenance,
        precision=precision,
    )
    if not include_polarization:
        return model
    # Q/U were converted to IAU north-through-east above, in the tangent basis
    # of ``frame`` (rotated by the spin-2 harmonic rotation for ICRS), so the
    # payload carries that canonical frame through the container's own
    # attachment API.
    from ..containers._polarization_materialization import (
        complete_model_native_identity,
    )

    return complete_model_native_identity(
        model,
        source_profile="radiosim_ne_iau_v1",
        tangent_frame=TangentPolarizationFrame.canonical(frame),
    )
