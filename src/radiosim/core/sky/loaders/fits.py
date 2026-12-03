"""FITS image sky model reader.

Reads WCS-projected FITS images (2D, 3D frequency cubes, or 4D Stokes+freq)
and reprojects them onto HEALPix maps using the ``reproject`` package.

Spatial ``region`` filtering follows the file-loader convention documented in
:mod:`radiosim.core.sky.support.region_filter`: the image is reprojected
first, then HEALPix pixels outside the region are dropped.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from ..containers import SkyProvenance
from ..containers.constants import UNIT_SCALE
from ..registry import loader_registry
from ..support.brightness import (
    ParsedBrightnessUnit,
    healpix_flux_row_to_brightness_temp,
    parse_brightness_unit,
)
from ..support.healpix_geometry import pixel_solid_angle
from ..support.healpy import lazy_healpy as hp
from ..support.provenance_coverage import coverage_provenance
from ._healpix_builder import build_healpix_from_stokes_cube

if TYPE_CHECKING:
    from radiosim.core.precision import PrecisionConfig

    from ..containers.model import SkyModel
    from ..operations.region import SkyRegion

logger = logging.getLogger(__name__)


def _find_axis(header: Any, prefix: str) -> int | None:
    """Find FITS axis number (1-based) whose CTYPE starts with *prefix*."""
    for i in range(1, header.get("NAXIS", 0) + 1):
        ctype = header.get(f"CTYPE{i}", "").upper()
        if ctype.startswith(prefix):
            return i
    return None


def _axis_values(header: Any, axis: int, n: int) -> np.ndarray:
    """Compute world-coordinate values along a FITS axis."""
    crval = header.get(f"CRVAL{axis}", 0.0)
    cdelt = header.get(f"CDELT{axis}", 1.0)
    crpix = header.get(f"CRPIX{axis}", 1.0)
    return crval + (np.arange(n) + 1 - crpix) * cdelt


@dataclass(frozen=True)
class _FitsAxesAndUnits:
    ndim: int
    freq_ax: int | None
    stokes_ax: int | None
    freq_vals: np.ndarray
    stokes_vals: np.ndarray
    n_stokes: int
    wcs_2d: Any
    brightness_unit: ParsedBrightnessUnit
    beam_area_sr: float | None
    pixel_area_sr: float | None
    omega_pixel: float

    @property
    def is_jy_beam(self) -> bool:
        return self.brightness_unit.kind == "Jy/beam"

    @property
    def is_jy_pixel(self) -> bool:
        return self.brightness_unit.kind == "Jy/pixel"

    @property
    def is_flux_unit(self) -> bool:
        return self.brightness_unit.is_flux_unit


def _fits_to_python_axis(ndim: int, fits_ax: int) -> int:
    """Map a 1-based FITS axis number onto NumPy's 0-based array axis."""
    return ndim - fits_ax


def _frequency_axis_scale_to_hz(cunit: Any, *, axis: int, filename: str) -> float:
    """Return the factor that converts a FREQ axis in ``cunit`` onto Hz.

    A missing or empty CUNITn is Hz (the FITS WCS default for FREQ). The
    upper-case spellings HZ/KHZ/MHZ/GHZ are accepted by table; anything else
    is parsed with :mod:`astropy.units` and must be a frequency unit.
    """
    import astropy.units as u

    text = "" if cunit is None else str(cunit).strip()
    if not text:
        return 1.0
    table = {"HZ": 1.0, "KHZ": 1e3, "MHZ": 1e6, "GHZ": 1e9}
    if text == text.upper() and text in table:
        return table[text]
    try:
        unit = u.Unit(text, format="fits", parse_strict="raise")
    except ValueError:
        unit = None
    if unit is None or not unit.is_equivalent(u.Hz):
        raise ValueError(
            f"FITS image {filename!r}: frequency axis CUNIT{axis}={cunit!r} "
            "is not a recognised frequency unit (e.g. Hz, kHz, MHz, GHz)."
        )
    return float(unit.to(u.Hz))


def _parse_fits_axes_and_units(
    *,
    header: Any,
    data: np.ndarray,
    frequencies: np.ndarray | None,
    nside: int,
    filename: str = "<FITS header>",
) -> _FitsAxesAndUnits:
    from astropy.wcs import WCS

    full_wcs = WCS(header)
    ndim = data.ndim
    freq_ax = _find_axis(header, "FREQ")
    stokes_ax = _find_axis(header, "STOKES")

    if freq_ax is not None:
        n_freq = header[f"NAXIS{freq_ax}"]
        freq_vals = _axis_values(header, freq_ax, n_freq)
        freq_vals *= _frequency_axis_scale_to_hz(
            header.get(f"CUNIT{freq_ax}"), axis=freq_ax, filename=filename
        )
    elif frequencies is not None:
        freq_vals = np.asarray(frequencies, dtype=np.float64)
    else:
        restfrq = header.get("RESTFRQ") or header.get("RESTFREQ")
        if restfrq:
            freq_vals = np.array([float(restfrq)])
        else:
            raise ValueError(
                "Cannot determine frequency from FITS header. "
                "Provide the 'frequencies' parameter."
            )

    if stokes_ax is not None:
        n_stokes = header[f"NAXIS{stokes_ax}"]
        stokes_vals = _axis_values(header, stokes_ax, n_stokes)
        stokes_vals = np.round(stokes_vals).astype(int)
    else:
        stokes_vals = np.array([1])
        n_stokes = 1

    # BUNIT is parsed with astropy.units, so SI prefixes (mK, uJy/beam,
    # MJy/sr) carry their exact scale onto the canonical unit. A missing or
    # unrecognised BUNIT is an error: it is never assumed to be Kelvin.
    brightness_unit = parse_brightness_unit(
        header.get("BUNIT"),
        source=f"FITS image {filename!r} header BUNIT",
    )
    bunit = brightness_unit.original

    # Input FITS pixel solid angle (steradians), computed unconditionally so
    # Jy/pixel and Jy/beam can be normalized to surface brightness (Jy/sr)
    # before reprojection — bilinear resampling conserves surface brightness
    # but NOT flux-per-pixel when the input and output pixel areas differ.
    from astropy.wcs.utils import proj_plane_pixel_area

    pixel_area_sr = float(
        proj_plane_pixel_area(full_wcs.celestial) * (np.pi / 180.0) ** 2
    )

    beam_area_sr = None
    if brightness_unit.kind == "Jy/beam":
        bmaj = header.get("BMAJ")
        bmin = header.get("BMIN")
        if bmaj is None or bmin is None:
            raise ValueError(
                f"BUNIT='{bunit}' but BMAJ/BMIN not found in header. "
                "Cannot convert Jy/beam to Jy/pixel."
            )
        bmaj_rad = np.deg2rad(bmaj)
        bmin_rad = np.deg2rad(bmin)
        beam_area_sr = math.pi * bmaj_rad * bmin_rad / (4 * math.log(2))

    return _FitsAxesAndUnits(
        ndim=ndim,
        freq_ax=freq_ax,
        stokes_ax=stokes_ax,
        freq_vals=np.asarray(freq_vals, dtype=np.float64),
        stokes_vals=stokes_vals,
        n_stokes=n_stokes,
        wcs_2d=full_wcs.celestial,
        brightness_unit=brightness_unit,
        beam_area_sr=beam_area_sr,
        pixel_area_sr=pixel_area_sr,
        omega_pixel=pixel_solid_angle(nside),
    )


def _extract_fits_spatial_slice(
    data: np.ndarray,
    spec: _FitsAxesAndUnits,
    *,
    stokes_idx: int | None,
    freq_idx: int | None,
) -> np.ndarray:
    """Extract a 2D spatial image from a FITS image or cube."""
    if spec.ndim == 2:
        return data
    if spec.ndim == 3:
        if spec.freq_ax is not None:
            py_axis = _fits_to_python_axis(spec.ndim, spec.freq_ax)
            return np.take(data, freq_idx or 0, axis=py_axis)
        if spec.stokes_ax is not None:
            py_axis = _fits_to_python_axis(spec.ndim, spec.stokes_ax)
            return np.take(data, stokes_idx or 0, axis=py_axis)
        return data[freq_idx or 0]
    if spec.ndim == 4:
        si = stokes_idx or 0
        fi = freq_idx or 0
        if spec.stokes_ax and spec.freq_ax:
            stokes_py = _fits_to_python_axis(spec.ndim, spec.stokes_ax)
            freq_py = _fits_to_python_axis(spec.ndim, spec.freq_ax)
            stokes_slice = np.take(data, si, axis=stokes_py)
            freq_py_adjusted = freq_py if freq_py < stokes_py else freq_py - 1
            return np.take(stokes_slice, fi, axis=freq_py_adjusted)
        return data[si, fi]

    spatial_slice = data
    while spatial_slice.ndim > 2:
        spatial_slice = spatial_slice[0]
    return spatial_slice


def _resolve_fits_output_frequencies(
    spec: _FitsAxesAndUnits,
    frequencies: np.ndarray | None,
) -> tuple[np.ndarray, list[int], bool]:
    freq_vals_raw = np.asarray(spec.freq_vals, dtype=np.float64)
    single_freq_replicate = (
        spec.freq_ax is None and frequencies is not None and len(freq_vals_raw) == 1
    )
    if single_freq_replicate:
        final_freqs = np.asarray(frequencies, dtype=np.float64)
        sort_idx = np.argsort(final_freqs)
        final_freqs = final_freqs[sort_idx]
        src_row_for_out = [0] * len(final_freqs)
    else:
        sort_idx = np.argsort(freq_vals_raw)
        final_freqs = freq_vals_raw[sort_idx]
        src_row_for_out = sort_idx.tolist()
    return final_freqs, src_row_for_out, single_freq_replicate


def _reproject_fits_stokes(
    *,
    data: np.ndarray,
    spec: _FitsAxesAndUnits,
    nside: int,
    frequencies: np.ndarray | None,
    brightness_conversion: str,
    filename: str,
    reproject_to_healpix: Any,
    nested: bool,
):
    final_freqs, src_row_for_out, single_freq_replicate = (
        _resolve_fits_output_frequencies(spec, frequencies)
    )

    def _reproject_slice(image_2d: np.ndarray) -> np.ndarray:
        hp_array, _footprint = reproject_to_healpix(
            (image_2d.astype(np.float64), spec.wcs_2d),
            "icrs",
            nside=nside,
            order="bilinear",
            nested=nested,
        )
        hp_array = np.asarray(hp_array, dtype=np.float64)
        hp_array[~np.isfinite(hp_array)] = 0.0
        return hp_array

    cached_stokes_row: (
        tuple[
            np.ndarray,
            np.ndarray | None,
            np.ndarray | None,
            np.ndarray | None,
        ]
        | None
    ) = None

    def _iter_stokes_rows():
        nonlocal cached_stokes_row
        for out_fi, src_fi in enumerate(src_row_for_out):
            freq_hz = float(final_freqs[out_fi])

            if single_freq_replicate and cached_stokes_row is not None:
                yield cached_stokes_row
                continue

            i_row: np.ndarray | None = None
            q_row: np.ndarray | None = None
            u_row: np.ndarray | None = None
            v_row: np.ndarray | None = None

            for si, stokes_code in enumerate(spec.stokes_vals):
                if si >= spec.n_stokes:
                    break

                fits_fi = src_fi if spec.freq_ax is not None else None
                fits_si = si if spec.stokes_ax is not None else None

                image_2d = _extract_fits_spatial_slice(
                    data,
                    spec,
                    stokes_idx=fits_si,
                    freq_idx=fits_fi,
                )

                # Convert the input image to surface brightness (Jy/sr) on its
                # native FITS pixel grid *before* reprojecting, so bilinear
                # resampling conserves total flux regardless of the input-vs-
                # HEALPix pixel-area ratio.
                # The BUNIT prefix scale (mK -> K, mJy/beam -> Jy/beam, MJy/sr
                # -> Jy/sr) is applied first, on the native pixel values, for a
                # temperature unit and for a Planck Stokes-I row. A
                # Rayleigh-Jeans row keeps its stored values and the exact scale
                # enters the Rayleigh-Jeans factor instead, rounded once with it.
                is_stokes_i = stokes_code == 1 or spec.n_stokes == 1
                exact_scale = spec.brightness_unit.exact_scale
                prescale = not spec.is_flux_unit or (
                    is_stokes_i and brightness_conversion != "rayleigh-jeans"
                )
                scaled_2d = image_2d
                if prescale:
                    if spec.brightness_unit.scale != 1.0:
                        scaled_2d = image_2d * spec.brightness_unit.scale
                    exact_scale = UNIT_SCALE
                sb_2d = scaled_2d
                if spec.is_jy_beam:
                    assert spec.beam_area_sr is not None
                    sb_2d = scaled_2d / spec.beam_area_sr  # Jy/beam -> Jy/sr
                elif spec.is_jy_pixel:
                    assert spec.pixel_area_sr is not None
                    sb_2d = scaled_2d / spec.pixel_area_sr  # Jy/pixel -> Jy/sr

                hp_map = _reproject_slice(sb_2d)

                hp_map = healpix_flux_row_to_brightness_temp(
                    hp_map,
                    freq_hz=freq_hz,
                    omega_pixel=spec.omega_pixel,
                    is_stokes_i=is_stokes_i,
                    is_flux_unit=spec.is_flux_unit,
                    brightness_conversion=brightness_conversion,
                    scale=exact_scale,
                )

                if is_stokes_i:
                    i_row = hp_map
                elif stokes_code == 2:
                    q_row = hp_map
                elif stokes_code == 3:
                    u_row = hp_map
                elif stokes_code == 4:
                    v_row = hp_map

            if i_row is None:
                raise ValueError(f"No Stokes I data found in {filename}")
            stokes_row = (i_row, q_row, u_row, v_row)
            if single_freq_replicate:
                cached_stokes_row = stokes_row
            yield stokes_row

    return final_freqs, _iter_stokes_rows()


def _infer_fits_provenance(
    *,
    header: Any,
    spec: _FitsAxesAndUnits,
    filename: str,
) -> SkyProvenance:
    """Infer basic provenance from the FITS WCS / beam metadata.

    A FITS image is reprojected onto a full ICRS HEALPix grid, so coverage
    is recorded as full-sky. The angular resolution is taken from the
    restoring beam (``BMAJ``/``BMIN``) when present, otherwise from the
    native pixel scale; ``theta_max`` is ``pi`` (full sky). The source
    coordinate frame and file origin are recorded in ``notes``.

    Parameters
    ----------
    header : astropy FITS header
        The image HDU header.
    spec : _FitsAxesAndUnits
        Parsed axis/unit metadata (carries beam and pixel solid angles).
    filename : str
        Source file path (recorded in ``notes``).

    Returns
    -------
    SkyProvenance
        Inferred provenance for the reprojected HEALPix model.
    """
    import os

    # Angular resolution: prefer the restoring-beam geometric mean, else the
    # native pixel scale. Both are stored as solid angles; convert to a linear
    # angular scale via sqrt(Omega).
    if spec.beam_area_sr is not None:
        theta_min = float(np.sqrt(spec.beam_area_sr))
    elif spec.pixel_area_sr is not None:
        theta_min = float(np.sqrt(spec.pixel_area_sr))
    else:
        theta_min = None
    angular_resolution_rad = (
        (theta_min, float(np.pi)) if theta_min is not None else None
    )

    # Source coordinate frame (informational; the payload itself is ICRS).
    radesys = header.get("RADESYS") or header.get("RADECSYS") or "ICRS"
    frame = str(radesys).strip().upper() or "ICRS"

    return SkyProvenance(
        angular_resolution_rad=angular_resolution_rad,
        sky_coverage=coverage_provenance(is_full_sky=True, region=None).sky_coverage,
        coverage_fraction=1.0,
        notes=f"fits:{os.path.basename(filename)} (source frame {frame})",
    )


@loader_registry.register_loader(
    "fits_image",
    config_section="fits_image",
    use_flag="use_fits_image",
    representations=("healpix_map",),
    category="file",
    requires_file=True,
    network_services=(),
    config_fields=["filename", "nside"],
)
def load_fits_image(
    filename: str,
    *,
    nside: int = 128,
    frequencies: np.ndarray | None = None,
    region: SkyRegion | None = None,
    brightness_conversion: str = "rayleigh-jeans",
    precision: PrecisionConfig,
    memmap_path: str | None = None,
    provenance: SkyProvenance | None = None,
    nested: bool = False,
) -> SkyModel:
    """Load a FITS image and reproject to HEALPix multi-frequency maps.

    Supports 2D images (single frequency, Stokes I), 3D cubes
    (frequency axis), and 4D cubes (Stokes + frequency).

    The header ``BUNIT`` is required and is parsed with
    :mod:`astropy.units` (see
    :func:`radiosim.core.sky.support.brightness.parse_brightness_unit`): any
    SI-prefixed temperature (``K``, ``mK``, ``uK``, ``K_RJ``) or flux unit
    (``Jy/sr``, ``MJy/sr``, ``Jy/beam``, ``mJy/beam``, ``uJy/beam``,
    ``Jy/pixel``) is scaled exactly onto its canonical unit. A missing, empty
    or unrecognised ``BUNIT`` raises ``ValueError``; it is never assumed to be
    Kelvin.

    Parameters
    ----------
    filename : str
        Path to the FITS file.
    nside : int, default 128
        HEALPix NSIDE parameter.
    frequencies : np.ndarray, optional
        Observation frequencies in Hz. Required if the FITS file has no
        frequency axis.
    region : SkyRegion, optional
        Spatial filter applied after reprojection.
    brightness_conversion : str, default "rayleigh-jeans"
        Conversion method: "planck" or "rayleigh-jeans".
    precision : PrecisionConfig
        Precision configuration.
    nested : bool, default False
        Return the output HEALPix payload in NEST order. The default remains
        RING order.

    Returns
    -------
    SkyModel
        In ``healpix_map`` mode.

    Raises
    ------
    ValueError
        If ``BUNIT`` is missing, empty, unparseable or not a brightness unit,
        or a Jy/beam image lacks ``BMAJ``/``BMIN``.
    """
    from ..containers.model import SkyModel

    try:
        from reproject import reproject_to_healpix
    except ImportError as e:
        raise ImportError(
            "The 'reproject' package is required for FITS image loading. "
            "Install it with: pixi add reproject"
        ) from e

    from astropy.io import fits

    try:
        hdul = fits.open(filename)
    except OSError as e:
        raise OSError(f"Could not open FITS image file {filename!r}: {e}") from e

    with hdul:
        # Find the image HDU
        hdu = hdul[0]
        if hdu.data is None:
            for h in hdul[1:]:
                if h.data is not None:
                    hdu = h
                    break
        if hdu.data is None:
            raise ValueError(f"No image data found in {filename}")

        data = np.array(hdu.data, dtype=np.float64)
        header = hdu.header

    spec = _parse_fits_axes_and_units(
        header=header,
        data=data,
        frequencies=frequencies,
        nside=nside,
        filename=filename,
    )
    obs_freqs, stokes_rows = _reproject_fits_stokes(
        data=data,
        spec=spec,
        nside=nside,
        frequencies=frequencies,
        brightness_conversion=brightness_conversion,
        filename=filename,
        reproject_to_healpix=reproject_to_healpix,
        nested=nested,
    )

    hpx_inds = np.arange(hp.nside2npix(nside), dtype=np.int64) if nested else None
    healpix = build_healpix_from_stokes_cube(
        stokes_rows=stokes_rows,
        nside=nside,
        frequencies=obs_freqs,
        coordinate_frame="icrs",
        hpx_inds=hpx_inds,
        region=None,
        precision=precision,
        memmap_path=memmap_path,
        ordering="nest" if nested else "ring",
    )

    sky = SkyModel(
        healpix=healpix,
        model_name=f"fits:{filename.split('/')[-1]}",
        brightness_conversion=brightness_conversion,
        precision=precision,
    )

    if region is not None:
        # FITS reprojection always builds the full ICRS HEALPix grid first;
        # keep the single existing model-level crop here to avoid double-cropping.
        sky = sky.filter_region(region)

    logger.info(
        f"Loaded FITS image {filename} -> HEALPix nside={nside}, "
        f"{len(obs_freqs)} freq channels"
    )

    if provenance is None:
        inferred = _infer_fits_provenance(header=header, spec=spec, filename=filename)
        if region is not None:
            # The crop above made this partial-sky; align the coverage fields.
            coverage = coverage_provenance(is_full_sky=False, region=region)
            inferred = SkyProvenance(
                angular_resolution_rad=inferred.angular_resolution_rad,
                sky_coverage=coverage.sky_coverage,
                coverage_fraction=coverage.coverage_fraction,
                coverage_footprint=coverage.coverage_footprint,
                notes=inferred.notes,
            )
        provenance = inferred

    sky = sky.replace(provenance=provenance)
    return sky
