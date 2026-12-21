"""FITS image sky model reader.

Reads WCS-projected FITS images (2D, 3D frequency cubes, or 4D Stokes+freq)
and loads them by one of two routes, chosen with ``representation`` (required,
no default):

``healpix_map``
    The image is resampled onto a full-sky HEALPix grid at ``nside`` in the
    frame ``output_frame`` names, by the method ``resampling`` names (both
    required on this route, no default):

    * ``interpolate``: each HEALPix pixel takes the image's surface
      brightness at its centre, by bilinear interpolation in the image's
      pixel grid (``reproject.reproject_to_healpix`` with
      ``order="bilinear"``). Total flux is not conserved for structure the
      HEALPix pixel does not resolve.
    * ``flux_conserving``: each image pixel's flux (brightness times its own
      projected solid angle) is split equally over ``k x k`` sub-pixels, and
      each sub-pixel's flux is shared among the four HEALPix pixels around
      its centre with healpy's bilinear interpolation weights (the transpose
      of bilinear interpolation), then divided by the HEALPix pixel solid
      angle. The total flux is conserved up to rounding; the flux still sits
      at HEALPix pixel centres.

    The HEALPix solver places each pixel's flux at the pixel centre, so both
    methods misplace structure finer than a few HEALPix pixels. The route
    therefore refuses an image whose resolution (the restoring beam's minor
    axis ``BMIN`` when the header records a beam, else the smaller image
    pixel side at the reference pixel) is less than ``resolution_limit``
    HEALPix pixel widths (``sqrt`` of the HEALPix pixel solid angle). The
    starting values, :data:`RESOLUTION_LIMIT_STARTING_VALUES`, are measured
    against visibility error over the whole sphere, the HEALPix poles
    included (see the user guide).

``point_sources``
    Every image pixel that carries a nonzero value becomes one point source
    at the exact sky position of its centre, converted to ICRS, with a
    per-channel flux table: the pixel's brightness times its own projected
    solid angle (a ``Jy/pixel`` value is the flux itself). No resampling and
    no HEALPix grid.

Frames and linear polarization
    The image frame is read from its WCS (``RADESYS``/``EQUINOX`` and the
    axis types: ICRS, FK5, FK4, FK4-NO-E, Galactic, ...). A HEALPix map is
    ICRS or Galactic; ``output_frame`` (``icrs``, ``galactic`` or ``native``,
    the image's own frame when that is ICRS or Galactic) is required for any
    image that is not ICRS. A linearly polarized image (any nonzero Stokes Q
    or U) must state, in ``polarization_reference``, what its Q/U angle is
    measured from: ``frame_north`` (the local North of the WCS frame) or
    ``image_vertical`` (the image's ``+y`` pixel axis), both in the sky's
    North-through-East sense. Q and U are resampled in the image's own basis
    and then turned, at each output pixel (each HEALPix pixel centre, or each
    point source), into the output frame's North-through-East basis: the
    rotation is the position angle of the image's reference direction there
    (:func:`~radiosim.core.sky.support.point_frames.frame_north_position_angle`
    for the frame, plus the image axis's angle under ``image_vertical``). A
    polarized image in a frame whose transform has no exact rotation of the
    tangent basis (one whose path to ICRS is neither a chain of rotation
    matrices nor FK4's, such as ITRS) is refused, the rule point files
    follow.

Axes
    Every axis is read through ``astropy.wcs``, so ``CDELTi``, ``PCi_j`` and
    ``CDi_j`` headers and non-linear algorithm codes give the same result as
    the standard. A spectral axis may be ``FREQ``, ``WAVE``, ``WAVN``,
    ``AFRQ``, or a velocity (``VRAD``, ``VOPT``, ``ZOPT``, ``VELO``, ``BETA``)
    with ``RESTFRQ`` or ``RESTWAV``; it is converted to frequency and the
    conversion is written to provenance. Frequencies stay in the header's
    ``SPECSYS``. Any other spectral type raises
    :class:`FitsSpectralAxisError`, and an axis of several planes that is not
    celestial, spectral or ``STOKES`` raises :class:`FitsAxisError`. Each plane
    is the Stokes parameter its ``STOKES`` code names; a file of Q, U or V
    alone loads with zero Stokes I, and one without any of the four raises
    :class:`FitsStokesAxisError`.

Coverage
    The provenance carries the image's footprint: ``PARTIAL_SKY`` for a patch,
    on both routes, ``FULL_SKY`` for an image of the whole sphere. Blank
    (``NaN``) pixels are not covered, zeros are.

Spatial ``region`` filtering follows the file-loader convention documented in
:mod:`radiosim.core.sky.support.region_filter`: the image is loaded first,
then HEALPix pixels or sources outside the region are dropped.
"""

from __future__ import annotations

import importlib
import logging
import math
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import numpy.typing as npt

from ..containers import SkyFootprint, SkyProvenance, TangentPolarizationFrame
from ..containers.constants import (
    C_LIGHT,
    UNIT_SCALE,
    BrightnessConversion,
    brightness_temp_to_flux_density,
    flux_density_to_brightness_temp,
)
from ..containers.footprint import DEFAULT_COVERAGE_FOOTPRINT_NSIDE
from ..operations.frequency_grid import place_on_observation_grid
from ..registry import loader_registry
from ..support.brightness import (
    ParsedBrightnessUnit,
    healpix_flux_row_to_brightness_temp,
    parse_brightness_unit,
    scale_by_unit,
)
from ..support.frequencies import FREQUENCY_MATCH_TOLERANCE_HZ, match_channel_indices
from ..support.healpix_geometry import pixel_solid_angle
from ..support.healpy import lazy_healpy as hp
from ..support.provenance_coverage import footprint_coverage
from ._fits_geometry import (
    flux_deposit_operator,
    image_coverage_mask,
    image_vertical_position_angle,
    pixel_solid_angles,
    subpixels_per_axis,
)
from ._healpix_builder import build_healpix_from_stokes_cube

if TYPE_CHECKING:
    from radiosim.core.precision import PrecisionConfig

    from ..containers.model import SkyModel
    from ..operations.region import SkyRegion

logger = logging.getLogger(__name__)


def _astropy(name: str) -> Any:
    """Import an astropy (or reproject) module; they ship no type information."""
    return importlib.import_module(name)


FitsRepresentation = Literal["healpix_map", "point_sources"]
FitsResampling = Literal["flux_conserving", "interpolate"]
FitsOutputFrame = Literal["icrs", "galactic", "native"]
FitsPolarizationReference = Literal["frame_north", "image_vertical"]

FITS_REPRESENTATIONS: tuple[FitsRepresentation, ...] = ("healpix_map", "point_sources")
FITS_RESAMPLINGS: tuple[FitsResampling, ...] = ("flux_conserving", "interpolate")
FITS_OUTPUT_FRAMES: tuple[FitsOutputFrame, ...] = ("icrs", "galactic", "native")
FITS_POLARIZATION_REFERENCES: tuple[FitsPolarizationReference, ...] = (
    "frame_north",
    "image_vertical",
)

#: Starting value of ``resolution_limit`` per resampling method, in HEALPix
#: pixel widths. Each is the smallest measured ratio at which the largest
#: visibility error of the HEALPix route, over baselines up to the inverse
#: resolution and every measured position (both HEALPix poles, Galactic-pole
#: images under ``output_frame: galactic``, polar-cap seams and vertices, the
#: equator, random positions; NSIDE 128 to 2048), is at most 6.7e-4 of the
#: source's flux: a third below 1e-3 (user guide, "FITS images"). The
#: ``interpolate`` value is set by the HEALPix poles, the ``flux_conserving``
#: value by the bilinear deposit's smoothing.
RESOLUTION_LIMIT_STARTING_VALUES: dict[FitsResampling, float] = {
    "interpolate": 24.0,
    "flux_conserving": 36.0,
}

#: The largest NSIDE healpy supports.
_MAX_NSIDE = 1 << 29

_POSITION_ANGLES = ("north_through_east", "north_through_west")


class FitsAxisError(ValueError):
    """An axis of a FITS image has no meaning the loader can use."""


class FitsSpectralAxisError(FitsAxisError):
    """A spectral axis that cannot be turned into frequencies."""


class FitsStokesAxisError(FitsAxisError):
    """A STOKES axis that names no Stokes parameter the loader reads."""


#: FITS STOKES codes (FITS standard 4.0, table 29).
_STOKES_CODES = {1: "I", 2: "Q", 3: "U", 4: "V"}
_CORRELATION_CODES = {
    -1: "RR",
    -2: "LL",
    -3: "RL",
    -4: "LR",
    -5: "XX",
    -6: "YY",
    -7: "XY",
    -8: "YX",
}

#: Velocity-like spectral types, which need the line's rest frequency.
_VELOCITY_AXES = ("VRAD", "VOPT", "ZOPT", "VELO", "BETA")

#: Largest relative disagreement of RESTFRQ and c / RESTWAV taken as rounding.
_REST_AGREEMENT = 1e-6


def _image_wcs(header: Any, *, filename: str) -> Any:
    """astropy's WCS of the whole header, set up (units converted to SI)."""
    wcs_module = _astropy("astropy.wcs")
    try:
        full_wcs: Any = wcs_module.WCS(header)
        full_wcs.wcs.set()
    except (ValueError, wcs_module.WcsError) as exc:
        raise FitsAxisError(
            f"FITS image {filename!r}: astropy cannot read its WCS: {exc}"
        ) from exc
    return full_wcs


def _world_values(
    full_wcs: Any, axis: int, n: int, *, what: str, filename: str
) -> npt.NDArray[np.float64]:
    """World coordinates of pixels ``1 .. n`` of one uncoupled WCS axis.

    Computed by ``astropy.wcs`` from whatever the header uses (``CDELTi``,
    ``PCi_j``, ``CDi_j``, a non-linear algorithm code) in SI units.
    """
    wcs_module = _astropy("astropy.wcs")
    try:
        one: Any = full_wcs.wcs.sub([axis])
        pixels = np.arange(1, n + 1, dtype=np.float64)[:, None]
        world = one.p2s(pixels, 1)["world"]
    except wcs_module.WcsError as exc:
        raise FitsAxisError(
            f"FITS image {filename!r}: the {what} axis (axis {axis}) has no "
            f"coordinate of its own, as when its PCi_j or CDi_j matrix mixes it "
            f"with another axis: {exc}"
        ) from exc
    return np.asarray(world[:, 0], dtype=np.float64)


def _rest_frequency_hz(wcsprm: Any, *, ctype: str, filename: str) -> float:
    """The rest frequency (Hz) of a velocity axis, from RESTFRQ or RESTWAV."""
    restfrq, restwav = float(wcsprm.restfrq), float(wcsprm.restwav)
    if restfrq <= 0 and restwav <= 0:
        raise FitsSpectralAxisError(
            f"FITS image {filename!r}: its spectral axis is {ctype}, a velocity, "
            "and the header has no RESTFRQ or RESTWAV, so its frequencies are "
            "undefined."
        )
    if restfrq <= 0:
        return float(C_LIGHT) / restwav
    if restwav > 0:
        implied = float(C_LIGHT) / restwav
        if abs(implied - restfrq) > _REST_AGREEMENT * restfrq:
            raise FitsSpectralAxisError(
                f"FITS image {filename!r}: RESTFRQ={restfrq!r} Hz and "
                f"RESTWAV={restwav!r} m ({implied!r} Hz) disagree; its "
                f"{ctype} axis needs one rest frequency."
            )
    return restfrq


def _spectral_axis_hz(
    world: npt.NDArray[np.float64], full_wcs: Any, *, ctype: str, filename: str
) -> tuple[npt.NDArray[np.float64], float | None]:
    """Frequencies (Hz) of spectral world coordinates, and the rest frequency.

    The relations of FITS WCS paper III (Greisen et al. 2006, table 3), with
    ``nu0`` the rest frequency: ``FREQ``; ``WAVE`` ``c / lambda``; ``WAVN``
    ``c * k``; ``AFRQ`` ``omega / 2 pi``; ``VRAD`` ``nu0 (1 - v/c)``; ``VOPT``
    ``nu0 / (1 + v/c)``; ``ZOPT`` ``nu0 / (1 + z)``; ``VELO``
    ``nu0 sqrt((1 - v/c) / (1 + v/c))``; ``BETA`` the same with ``v/c``.
    """
    kind = ctype[:4]
    c = float(C_LIGHT)
    rest: float | None = None
    with np.errstate(divide="ignore", invalid="ignore"):
        if kind == "FREQ":
            hz = world
        elif kind == "WAVE":
            hz = c / world
        elif kind == "WAVN":
            hz = c * world
        elif kind == "AFRQ":
            hz = world / (2.0 * math.pi)
        elif kind in _VELOCITY_AXES:
            rest = _rest_frequency_hz(full_wcs.wcs, ctype=ctype, filename=filename)
            if kind == "VRAD":
                hz = rest * (1.0 - world / c)
            elif kind == "VOPT":
                hz = rest / (1.0 + world / c)
            elif kind == "ZOPT":
                hz = rest / (1.0 + world)
            else:
                beta = world if kind == "BETA" else world / c
                hz = rest * np.sqrt((1.0 - beta) / (1.0 + beta))
        else:
            raise FitsSpectralAxisError(
                f"FITS image {filename!r}: its spectral axis is {ctype}, which the "
                "loader does not convert. Write the axis as FREQ, or as WAVE, "
                f"WAVN, AFRQ, {', '.join(_VELOCITY_AXES)}."
            )
    if not bool(np.all(np.isfinite(hz) & (hz > 0.0))):
        raise FitsSpectralAxisError(
            f"FITS image {filename!r}: its {ctype} axis gives frequencies that "
            f"are not positive and finite ({hz.tolist()[:4]} Hz ...)."
        )
    return np.asarray(hz, dtype=np.float64), rest


@dataclass(frozen=True)
class _SpectralAxis:
    """The header's spectral axis."""

    #: 1-based FITS axis of the data array; ``None`` when the header describes
    #: a spectral axis the data array does not have.
    axis: int | None
    frequencies_hz: npt.NDArray[np.float64]
    #: Provenance statement of a conversion to frequency, if one was made.
    statement: str | None


def _read_spectral_axis(
    header: Any, full_wcs: Any, *, filename: str
) -> _SpectralAxis | None:
    index = int(full_wcs.wcs.spec)
    if index < 0:
        return None
    axis = index + 1
    written = str(header.get(f"CTYPE{axis}", "")).upper()
    if written.startswith("FREQ"):
        _require_frequency_unit(
            header.get(f"CUNIT{axis}"), axis=axis, filename=filename
        )
    if written.startswith("VELO-") and header.get("VELREF") is None:
        raise FitsSpectralAxisError(
            f"FITS image {filename!r}: CTYPE{axis}={written!r} is the AIPS "
            "spelling of a velocity axis, whose VELREF card says whether the "
            "velocity is optical or radio, and the header has no VELREF. Add it, "
            "or write CTYPE as VRAD, VOPT or VELO."
        )
    # astropy has translated the AIPS spellings (FREQ-LSR, VELO-LSR, FELO-HEL).
    ctype = str(full_wcs.wcs.ctype[index])
    in_data = axis <= int(header.get("NAXIS", 0))
    n = int(header[f"NAXIS{axis}"]) if in_data else 1
    world = _world_values(full_wcs, axis, n, what=ctype, filename=filename)
    hz, rest = _spectral_axis_hz(world, full_wcs, ctype=ctype, filename=filename)
    statement = None
    if not ctype.startswith("FREQ"):
        statement = f"frequencies from the {ctype} axis"
        if rest is not None:
            statement += f" with rest frequency {rest!r} Hz"
        specsys = str(full_wcs.wcs.specsys).strip()
        if specsys:
            statement += f", in SPECSYS={specsys} (not corrected)"
    return _SpectralAxis(axis if in_data else None, hz, statement)


def _read_stokes_codes(
    header: Any, full_wcs: Any, *, filename: str
) -> tuple[int | None, npt.NDArray[np.int64]]:
    """The STOKES axis of the data (or ``None``) and its codes.

    A STOKES axis the header describes beyond the data array's axes still
    names the one plane. No STOKES axis at all is Stokes I.
    """
    stokes = [
        i + 1
        for i, ctype in enumerate(full_wcs.wcs.ctype)
        if str(ctype).strip().upper() == "STOKES"
    ]
    if not stokes:
        return None, np.array([1], dtype=np.int64)
    if len(stokes) > 1:
        raise FitsStokesAxisError(
            f"FITS image {filename!r} has {len(stokes)} STOKES axes ({stokes})."
        )
    [axis] = stokes
    in_data = axis <= int(header.get("NAXIS", 0))
    n = int(header[f"NAXIS{axis}"]) if in_data else 1
    world = _world_values(full_wcs, axis, n, what="STOKES", filename=filename)
    codes = np.round(world)
    if not bool(np.all(np.abs(world - codes) < 1e-3)):
        raise FitsStokesAxisError(
            f"FITS image {filename!r}: its STOKES axis has values "
            f"{world.tolist()}, which are not integer Stokes codes."
        )
    return (axis if in_data else None), codes.astype(np.int64)


def _refuse_unknown_axes(
    header: Any, full_wcs: Any, known: set[int], *, filename: str
) -> None:
    """Refuse a data axis of more than one plane that is not understood."""
    for axis in range(1, int(header.get("NAXIS", 0)) + 1):
        n = int(header[f"NAXIS{axis}"])
        if axis in known or n == 1:
            continue
        ctype = str(header.get(f"CTYPE{axis}", "")).strip()
        raise FitsAxisError(
            f"FITS image {filename!r}: axis {axis} has {n} planes and "
            f"CTYPE{axis}={ctype!r}, which is neither a celestial, a spectral nor "
            "a STOKES axis, so which plane is which is unknown. Name the axis "
            "(FREQ, VRAD, VOPT, WAVE, ..., or STOKES, in capitals) or select one "
            "plane."
        )


@dataclass(frozen=True)
class _FitsAxesAndUnits:
    ndim: int
    freq_ax: int | None
    stokes_ax: int | None
    freq_vals: np.ndarray
    #: FITS STOKES code of each plane of the STOKES axis (one code without it).
    stokes_vals: np.ndarray
    #: How a spectral axis that is not FREQ became frequencies.
    spectral_statement: str | None
    #: 1-based FITS axes of the image plane, columns first.
    celestial_axes: tuple[int, int]
    wcs_2d: Any
    brightness_unit: ParsedBrightnessUnit
    #: Restoring beam FWHM ``(BMAJ, BMIN)`` in radians, when recorded.
    beam_fwhm_rad: tuple[float, float] | None
    beam_area_sr: float | None
    #: Solid angle of the reference pixel (provenance only).
    reference_pixel_area_sr: float
    #: The image frame (astropy frame instance, no data) and its label.
    frame: Any
    frame_label: str

    @property
    def is_jy_beam(self) -> bool:
        return self.brightness_unit.kind == "Jy/beam"

    @property
    def is_jy_pixel(self) -> bool:
        return self.brightness_unit.kind == "Jy/pixel"

    @property
    def is_flux_unit(self) -> bool:
        return self.brightness_unit.is_flux_unit

    @property
    def frame_name(self) -> str:
        return str(self.frame.name)

    @property
    def image_shape(self) -> tuple[int, int]:
        ny, nx = self.wcs_2d.array_shape
        return int(ny), int(nx)


def _fits_to_python_axis(ndim: int, fits_ax: int) -> int:
    """Map a 1-based FITS axis number onto NumPy's 0-based array axis."""
    return ndim - fits_ax


def _require_frequency_unit(cunit: Any, *, axis: int, filename: str) -> None:
    """Refuse a FREQ axis whose ``cunit`` is not a frequency unit.

    A missing or empty CUNITn is Hz (the FITS WCS default for FREQ). The
    upper-case spellings HZ/KHZ/MHZ/GHZ are accepted by name; anything else
    is parsed with :mod:`astropy.units` and must be a frequency unit.
    """
    u: Any = importlib.import_module("astropy.units")

    text = "" if cunit is None else str(cunit).strip()
    if not text:
        return
    if text in ("HZ", "KHZ", "MHZ", "GHZ"):
        return
    try:
        unit = u.Unit(text, format="fits", parse_strict="raise")
    except ValueError:
        unit = None
    if unit is None or not unit.is_equivalent(u.Hz):
        raise FitsSpectralAxisError(
            f"FITS image {filename!r}: frequency axis CUNIT{axis}={cunit!r} "
            "is not a recognised frequency unit (e.g. Hz, kHz, MHz, GHz)."
        )


def _image_frame(wcs_2d: Any, *, filename: str) -> tuple[Any, str]:
    """The astropy frame of an image's celestial WCS, and its label.

    Raises ``ValueError`` when astropy cannot name the frame, or when the frame
    is time-dependent and the header stores no observation epoch.
    """
    coordinates = _astropy("astropy.coordinates")
    wcs_utils = _astropy("astropy.wcs.utils")

    from ..support.point_frames import frame_label

    try:
        frame: Any = wcs_utils.wcs_to_celestial_frame(wcs_2d)
    except ValueError as exc:
        raise ValueError(
            f"FITS image {filename!r}: astropy cannot determine the celestial "
            f"frame of its WCS (CTYPE {list(wcs_2d.wcs.ctype)}, RADESYS "
            f"{wcs_2d.wcs.radesys!r}): {exc}"
        ) from exc
    label = frame_label(frame)
    if (
        "obstime" in frame.frame_attributes
        and frame.is_frame_attr_default("obstime")
        and not isinstance(frame, coordinates.FK4 | coordinates.FK4NoETerms)
    ):
        raise ValueError(
            f"FITS image {filename!r} is in the time-dependent frame {label} "
            "but its header stores no observation epoch (DATE-OBS or MJD-OBS), "
            "so its sky positions are undefined."
        )
    return frame, label


def _parse_fits_axes_and_units(
    *,
    header: Any,
    data: np.ndarray,
    frequencies: np.ndarray | None,
    filename: str = "<FITS header>",
) -> _FitsAxesAndUnits:
    wcs_utils = _astropy("astropy.wcs.utils")
    for i in range(1, int(header.get("NAXIS", 0)) + 1):
        if str(header.get(f"CTYPE{i}", "")).upper().startswith("FREQ"):
            # Before astropy reads the header, which names no card it refuses.
            _require_frequency_unit(header.get(f"CUNIT{i}"), axis=i, filename=filename)
    full_wcs = _image_wcs(header, filename=filename)
    ndim = data.ndim
    spectral = _read_spectral_axis(header, full_wcs, filename=filename)
    freq_ax = None if spectral is None else spectral.axis
    stokes_ax, stokes_vals = _read_stokes_codes(header, full_wcs, filename=filename)

    if spectral is not None and freq_ax is not None:
        freq_vals = spectral.frequencies_hz
    elif frequencies is not None:
        freq_vals = np.asarray(frequencies, dtype=np.float64)
    elif spectral is not None:
        # The one plane's frequency, kept in the header of a 2-D image.
        freq_vals = spectral.frequencies_hz
    else:
        restfrq = header.get("RESTFRQ") or header.get("RESTFREQ")
        if restfrq:
            freq_vals = np.array([float(restfrq)])
        else:
            raise ValueError(
                "Cannot determine frequency from FITS header. "
                "Provide the 'frequencies' parameter."
            )

    # BUNIT is parsed with astropy.units, so SI prefixes (mK, uJy/beam,
    # MJy/sr) carry their exact scale onto the canonical unit. A missing or
    # unrecognised BUNIT is an error: it is never assumed to be Kelvin.
    brightness_unit = parse_brightness_unit(
        header.get("BUNIT"),
        source=f"FITS image {filename!r} header BUNIT",
    )
    bunit = brightness_unit.original

    celestial: Any = full_wcs.celestial
    if celestial.naxis != 2:
        raise ValueError(
            f"FITS image {filename!r} has no pair of celestial axes in its WCS."
        )
    # The celestial WCS keeps the file's axis order, so its first pixel axis
    # is the lower-numbered celestial FITS axis: the image plane's columns.
    low, high = sorted((int(full_wcs.wcs.lng), int(full_wcs.wcs.lat)))
    known = {low + 1, high + 1}
    known.update(axis for axis in (freq_ax, stokes_ax) if axis is not None)
    _refuse_unknown_axes(header, full_wcs, known, filename=filename)
    celestial.array_shape = (
        int(header[f"NAXIS{high + 1}"]),
        int(header[f"NAXIS{low + 1}"]),
    )
    frame, label = _image_frame(celestial, filename=filename)

    beam_fwhm_rad: tuple[float, float] | None = None
    bmaj = header.get("BMAJ")
    bmin = header.get("BMIN")
    if bmaj is not None and bmin is not None:
        bmaj_rad = float(np.deg2rad(float(bmaj)))
        bmin_rad = float(np.deg2rad(float(bmin)))
        if not (
            math.isfinite(bmaj_rad)
            and math.isfinite(bmin_rad)
            and bmaj_rad > 0
            and bmin_rad > 0
        ):
            raise ValueError(
                f"FITS image {filename!r}: BMAJ={bmaj!r} and BMIN={bmin!r} must "
                "be positive and finite (degrees)."
            )
        beam_fwhm_rad = (bmaj_rad, bmin_rad)

    beam_area_sr = None
    if brightness_unit.kind == "Jy/beam":
        if beam_fwhm_rad is None:
            raise ValueError(
                f"BUNIT='{bunit}' but BMAJ/BMIN not found in header. "
                "Cannot convert Jy/beam to Jy/pixel."
            )
        beam_area_sr = math.pi * beam_fwhm_rad[0] * beam_fwhm_rad[1] / (4 * math.log(2))

    return _FitsAxesAndUnits(
        ndim=ndim,
        freq_ax=freq_ax,
        stokes_ax=stokes_ax,
        freq_vals=np.asarray(freq_vals, dtype=np.float64),
        stokes_vals=stokes_vals,
        spectral_statement=(
            spectral.statement if spectral is not None and freq_ax is not None else None
        ),
        celestial_axes=(low + 1, high + 1),
        wcs_2d=celestial,
        brightness_unit=brightness_unit,
        beam_fwhm_rad=beam_fwhm_rad,
        beam_area_sr=beam_area_sr,
        reference_pixel_area_sr=float(
            wcs_utils.proj_plane_pixel_area(celestial) * (np.pi / 180.0) ** 2
        ),
        frame=frame,
        frame_label=label,
    )


def _extract_fits_spatial_slice(
    data: np.ndarray,
    spec: _FitsAxesAndUnits,
    *,
    stokes_idx: int | None,
    freq_idx: int | None,
) -> np.ndarray:
    """Extract a 2D spatial image from a FITS image or cube.

    Any axis that is not celestial, spectral or STOKES has one plane
    (:func:`_refuse_unknown_axes`).
    """
    index: list[int | slice] = [0] * spec.ndim
    for axis in spec.celestial_axes:
        index[_fits_to_python_axis(spec.ndim, axis)] = slice(None)
    for axis, plane in ((spec.freq_ax, freq_idx), (spec.stokes_ax, stokes_idx)):
        if axis is not None:
            index[_fits_to_python_axis(spec.ndim, axis)] = plane or 0
    return data[tuple(index)]


@dataclass(frozen=True, slots=True)
class _ImageSpectrum:
    """The stated spectrum of a 2-D image (owner decision D10, point 9)."""

    kind: Literal["flat", "power_law"] | None = None
    frequency_hz: float | None = None
    spectral_index: float | None = None

    def statement(self) -> str | None:
        if self.kind is None:
            return None
        if self.kind == "flat":
            return "image_spectrum=flat"
        return (
            f"image_spectrum=power_law (image_frequency_hz={self.frequency_hz!r}, "
            f"image_spectral_index={self.spectral_index!r})"
        )


@dataclass(frozen=True, slots=True)
class _ChannelPlan:
    """Which image plane makes each output channel, and its scale."""

    frequencies: np.ndarray
    source_rows: list[int]
    #: The one plane is reused unchanged at every channel (a flat 2-D image).
    replicate: bool
    #: Per-channel factor on the plane's BUNIT values (a power-law 2-D image).
    scales: np.ndarray | None = None


def _validate_image_spectrum(image: _ImageSpectrum) -> None:
    if image.kind not in (None, "flat", "power_law"):
        raise ValueError(
            f"image_spectrum must be 'flat' or 'power_law', got {image.kind!r}."
        )
    stated = [
        name
        for name, value in (
            ("image_frequency_hz", image.frequency_hz),
            ("image_spectral_index", image.spectral_index),
        )
        if value is not None
    ]
    if image.kind == "power_law":
        if len(stated) != 2:
            raise ValueError(
                "image_spectrum 'power_law' needs image_frequency_hz and "
                "image_spectral_index."
            )
        if not _positive_finite(image.frequency_hz):
            raise ValueError(
                "image_frequency_hz must be a positive finite number, got "
                f"{image.frequency_hz!r}."
            )
        if not np.isfinite(float(image.spectral_index)):  # type: ignore[arg-type]
            raise ValueError(
                f"image_spectral_index must be finite, got {image.spectral_index!r}."
            )
    elif stated:
        raise ValueError(
            f"{' and '.join(stated)} belong(s) to image_spectrum 'power_law'; "
            f"got image_spectrum={image.kind!r}."
        )


def _resolve_fits_output_frequencies(
    spec: _FitsAxesAndUnits,
    frequencies: np.ndarray | None,
    *,
    image: _ImageSpectrum = _ImageSpectrum(),
    tolerance_hz: float = FREQUENCY_MATCH_TOLERANCE_HZ,
    resampling_declared: bool = False,
    filename: str = "<FITS image>",
) -> _ChannelPlan:
    """The output channels of the image (owner decision D10).

    A cube (spectral axis) keeps its own planes, sorted by frequency, when no
    ``frequencies`` are given or a resampling is declared (the loader resamples
    afterwards). Otherwise each requested frequency must be one of its planes
    within ``tolerance_hz``; only those planes are read, and extra planes are
    allowed. A 2-D image has one plane at no stated frequency: it serves one
    requested channel as it is, and several only under a stated spectrum,
    ``flat`` (the same BUNIT value at every channel) or ``power_law``
    (``value * (nu / image_frequency_hz) ** image_spectral_index``).
    """
    _validate_image_spectrum(image)
    source = f"FITS image {filename!r}"
    if spec.freq_ax is not None:
        if image.kind is not None:
            raise ValueError(
                f"{source} has a spectral axis of {len(spec.freq_vals)} plane(s); "
                "image_spectrum and its fields apply only to a 2-D image."
            )
        raw = np.asarray(spec.freq_vals, dtype=np.float64)
        order = np.argsort(raw, kind="stable")
        grid = raw[order]
        if frequencies is None or resampling_declared:
            return _ChannelPlan(grid, order.tolist(), replicate=False)
        index = match_channel_indices(
            grid,
            np.asarray(frequencies, dtype=np.float64),
            tolerance_hz=tolerance_hz,
            label=f"{source} spectral axis",
        )
        return _ChannelPlan(grid[index], order[index].tolist(), replicate=False)
    if resampling_declared:
        raise ValueError(
            f"{source} is a 2-D image (no spectral axis): it has one plane, so "
            "frequency_resampling does not apply. State its spectrum with "
            "image_spectrum (flat, or power_law with image_frequency_hz and "
            "image_spectral_index) instead."
        )
    if frequencies is None:
        if image.kind == "power_law":
            assert image.frequency_hz is not None
            return _ChannelPlan(
                np.array([float(image.frequency_hz)]), [0], replicate=False
            )
        return _ChannelPlan(
            np.asarray(spec.freq_vals, dtype=np.float64)[:1], [0], replicate=False
        )
    requested = np.sort(np.asarray(frequencies, dtype=np.float64))
    n = requested.size
    if image.kind is None:
        if n != 1:
            raise ValueError(
                f"{source} is a 2-D image (no spectral axis) and the observation has "
                f"{n} channels: state its spectrum with image_spectrum -- flat "
                "(the same BUNIT value at every channel) or power_law with "
                "image_frequency_hz and image_spectral_index (the spectral index "
                "of the image's BUNIT quantity). There is no default."
            )
        return _ChannelPlan(requested, [0], replicate=False)
    if image.kind == "flat":
        return _ChannelPlan(requested, [0] * n, replicate=True)
    assert image.frequency_hz is not None and image.spectral_index is not None
    scales = (requested / float(image.frequency_hz)) ** float(image.spectral_index)
    return _ChannelPlan(requested, [0] * n, replicate=False, scales=scales)


def _stokes_planes(spec: _FitsAxesAndUnits, *, filename: str) -> list[tuple[int, str]]:
    """``(stokes axis index, 'I'|'Q'|'U'|'V')`` for the planes the loader reads.

    Each plane is what its code says, a single plane included. Planes of other
    codes (correlation products, polarized intensity, ...) are not read;
    :class:`FitsStokesAxisError` when that leaves none, or when one Stokes
    parameter has two planes.
    """
    codes = [int(code) for code in spec.stokes_vals]
    planes = [
        (si, _STOKES_CODES[code])
        for si, code in enumerate(codes)
        if code in _STOKES_CODES
    ]
    if not planes:
        named = ", ".join(
            f"{code} ({_CORRELATION_CODES[code]})"
            if code in _CORRELATION_CODES
            else str(code)
            for code in codes
        )
        raise FitsStokesAxisError(
            f"FITS image {filename!r} holds no Stokes I, Q, U or V plane: its "
            f"STOKES axis has code(s) {named}. A correlation product depends on "
            "the feeds and is not a sky brightness; write the image in Stokes "
            "parameters."
        )
    names = [name for _, name in planes]
    if len(set(names)) != len(names):
        raise FitsStokesAxisError(
            f"FITS image {filename!r}: its STOKES axis names the same parameter "
            f"twice (codes {codes})."
        )
    return planes


def _stokes_statements(
    spec: _FitsAxesAndUnits, planes: list[tuple[int, str]]
) -> list[str]:
    """What provenance says about planes that are absent or were not read."""
    statements: list[str] = []
    names = "".join(name for _, name in planes)
    if "I" not in names:
        statements.append(f"file holds Stokes {names} only, Stokes I is zero")
    skipped = [int(code) for code in spec.stokes_vals if int(code) not in _STOKES_CODES]
    if skipped:
        statements.append(f"planes of STOKES code(s) {skipped} not read")
    return statements


def _plane(
    data: np.ndarray, spec: _FitsAxesAndUnits, si: int, src_fi: int
) -> np.ndarray:
    return _extract_fits_spatial_slice(
        data,
        spec,
        stokes_idx=si if spec.stokes_ax is not None else None,
        freq_idx=src_fi if spec.freq_ax is not None else None,
    )


def _has_linear_polarization(
    data: np.ndarray, spec: _FitsAxesAndUnits, planes: list[tuple[int, str]]
) -> bool:
    """Whether any Stokes Q or U plane holds a finite nonzero value."""
    n_src = len(spec.freq_vals) if spec.freq_ax is not None else 1
    for si, name in planes:
        if name not in ("Q", "U"):
            continue
        for src_fi in range(n_src):
            values = np.asarray(_plane(data, spec, si, src_fi), dtype=np.float64)
            if bool(np.any(values[np.isfinite(values)] != 0.0)):
                return True
    return False


def _require_choice(value: object, choices: tuple[str, ...], *, label: str) -> None:
    if value not in choices:
        raise ValueError(f"{label} must be one of {list(choices)}, got {value!r}.")


def _resolve_output_frame(
    output_frame: object, spec: _FitsAxesAndUnits, *, filename: str
) -> Literal["icrs", "galactic"]:
    """The HEALPix frame of the HEALPix route."""
    name = spec.frame_name
    if output_frame is None:
        if name == "icrs":
            return "icrs"
        raise ValueError(
            f"FITS image {filename!r} is in the {spec.frame_label} frame, not "
            "ICRS, so output_frame is required: 'icrs' (resample onto ICRS "
            "HEALPix pixels and rotate Q/U into the ICRS basis), 'galactic' "
            "(Galactic HEALPix pixels, Galactic basis) or 'native' (the image's "
            "own frame, for an ICRS or Galactic image)."
        )
    _require_choice(output_frame, FITS_OUTPUT_FRAMES, label="output_frame")
    if output_frame != "native":
        return "icrs" if output_frame == "icrs" else "galactic"
    if name in ("icrs", "galactic"):
        return "icrs" if name == "icrs" else "galactic"
    raise ValueError(
        f"output_frame 'native' keeps the image's own frame, but a HEALPix map "
        f"is ICRS or Galactic and FITS image {filename!r} is in the "
        f"{spec.frame_label} frame. Choose output_frame 'icrs' or 'galactic'."
    )


def _require_polarization_reference(
    reference: object, *, linear: bool, filename: str
) -> FitsPolarizationReference | None:
    if not linear:
        if reference is not None:
            raise ValueError(
                f"polarization_reference is set, but FITS image {filename!r} "
                "carries no linear polarization (no nonzero Stokes Q or U); "
                "remove it."
            )
        return None
    if reference is None:
        raise ValueError(
            f"FITS image {filename!r} is linearly polarized (nonzero Stokes Q or "
            "U), so polarization_reference is required: 'frame_north' (the "
            "image's Q/U angle is measured from the local North of its WCS "
            "frame) or 'image_vertical' (from the image's +y pixel axis), both "
            "North through East."
        )
    _require_choice(
        reference, FITS_POLARIZATION_REFERENCES, label="polarization_reference"
    )
    return "frame_north" if reference == "frame_north" else "image_vertical"


def _require_beam_statement(
    beam_convolved: object, spec: _FitsAxesAndUnits, *, filename: str
) -> None:
    unit = spec.brightness_unit.original
    if spec.is_jy_beam:
        if beam_convolved is None:
            raise ValueError(
                f"FITS image {filename!r} is in {unit}: it is the sky convolved "
                "with its restoring beam, and RadioSim loads it as it is (blurred, "
                "converted with the beam area). State this with beam_convolved: "
                "true; a model image of the unblurred sky is written in Jy/pixel."
            )
        if beam_convolved is not True:
            raise ValueError(
                f"beam_convolved must be true for the {unit} image {filename!r}: "
                "a Jy/beam image is convolved with its restoring beam, and "
                "RadioSim does not deconvolve it."
            )
        return
    if beam_convolved is not None:
        raise ValueError(
            f"beam_convolved applies only to a Jy/beam image; FITS image "
            f"{filename!r} is in {unit}. Remove it."
        )


def _resolution_rad(spec: _FitsAxesAndUnits) -> tuple[float, str]:
    """The image resolution the HEALPix route checks, and what it is."""
    if spec.beam_fwhm_rad is not None:
        return min(spec.beam_fwhm_rad), "the restoring beam's minor axis BMIN"
    scales = _astropy("astropy.wcs.utils").proj_plane_pixel_scales(spec.wcs_2d)
    scale_deg = float(np.min(np.abs(np.asarray(scales, dtype=np.float64))))
    return float(np.deg2rad(scale_deg)), "the image pixel scale (no beam recorded)"


def _positive_finite(value: object) -> bool:
    """Whether ``value`` is a real number (not a bool), finite and positive."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return False
    return math.isfinite(value) and value > 0


def _healpix_width_rad(nside: int) -> float:
    return math.sqrt(pixel_solid_angle(nside))


def _check_resolution(
    *,
    spec: _FitsAxesAndUnits,
    nside: int,
    limit: float,
    n_channels: int,
    n_planes: int,
    itemsize: int,
    filename: str,
) -> None:
    resolution, what = _resolution_rad(spec)
    width = _healpix_width_rad(nside)
    ratio = resolution / width
    if ratio >= limit:
        return
    needed = math.ceil(limit * _healpix_width_rad(1) / resolution)
    passing = 1
    while passing < needed and passing < _MAX_NSIDE:
        passing *= 2
    npix = 12 * passing * passing
    memory = npix * n_channels * n_planes * itemsize
    arcmin = 60.0 * 180.0 / math.pi
    raise ValueError(
        f"FITS image {filename!r} is too fine for the HEALPix route at nside "
        f"{nside}: its resolution, {what}, is {resolution * arcmin:.4g} arcmin, "
        f"{ratio:.4g} HEALPix pixel widths ({width * arcmin:.4g} arcmin), and "
        f"resolution_limit is {limit:g}. nside {passing} would pass; its maps "
        f"take {memory / 2**30:.4g} GiB ({npix} pixels x {n_channels} "
        f"channel(s) x {n_planes} Stokes plane(s) x {itemsize} bytes). "
        "Alternatively load the image with representation: point_sources (one "
        "source per image pixel, at its exact position), or set a smaller "
        "resolution_limit (written to provenance)."
    )


def _to_target_lonlat(frame: Any, target: Literal["icrs", "galactic"]) -> Any:
    """``(lon_deg, lat_deg) in frame -> (lon_deg, lat_deg) in target``."""

    def convert(
        lon_deg: npt.NDArray[np.float64], lat_deg: npt.NDArray[np.float64]
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        if frame.name == target:
            return lon_deg, lat_deg
        coordinates = _astropy("astropy.coordinates")
        coord: Any = coordinates.SkyCoord(
            lon_deg, lat_deg, unit="deg", frame=frame
        ).transform_to(target)
        spherical: Any = coord.spherical
        return (
            np.asarray(spherical.lon.deg, dtype=np.float64),
            np.asarray(spherical.lat.deg, dtype=np.float64),
        )

    return convert


def _from_icrs_lonlat(frame: Any) -> Any:
    """``(ra_deg, dec_deg) -> (lon_deg, lat_deg) in frame``."""

    def convert(
        ra_deg: npt.NDArray[np.float64], dec_deg: npt.NDArray[np.float64]
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        if frame.name == "icrs":
            return ra_deg, dec_deg
        coordinates = _astropy("astropy.coordinates")
        coord: Any = coordinates.SkyCoord(
            ra_deg, dec_deg, unit="deg", frame="icrs"
        ).transform_to(frame)
        spherical: Any = coord.spherical
        return (
            np.asarray(spherical.lon.deg, dtype=np.float64),
            np.asarray(spherical.lat.deg, dtype=np.float64),
        )

    return convert


def _basis_angle(
    *,
    spec: _FitsAxesAndUnits,
    reference: FitsPolarizationReference,
    target: Literal["icrs", "galactic"],
    lon_deg: npt.NDArray[np.float64],
    lat_deg: npt.NDArray[np.float64],
    filename: str,
) -> npt.NDArray[np.float64]:
    """Rotation from the image's Q/U basis into ``target``'s at directions
    given in the ``target`` frame.

    ``Q + iU`` in the image basis gains ``exp(2i angle)`` in the target basis:
    ``angle`` is the position angle of the image's reference direction (frame
    North, or the ``+y`` image axis), North through East in the target basis.
    """
    from ..support.point_frames import frame_north_position_angle

    coordinates = _astropy("astropy.coordinates")
    n = np.asarray(lon_deg).size
    angle = np.zeros(n, dtype=np.float64)
    if n == 0:
        return angle
    coord_target: Any = coordinates.SkyCoord(lon_deg, lat_deg, unit="deg", frame=target)
    image_frame: Any = spec.frame
    if image_frame.name != target:
        icrs: Any = coord_target.transform_to(coordinates.ICRS())
        ra = np.asarray(icrs.ra.rad, dtype=np.float64)
        dec = np.asarray(icrs.dec.rad, dtype=np.float64)
        in_image: Any = coord_target.transform_to(image_frame)
        if image_frame.name == "icrs":
            image_north = np.zeros(n, dtype=np.float64)
        else:
            image_north, reason = frame_north_position_angle(in_image.frame, ra, dec)
            if image_north is None:
                raise ValueError(
                    f"FITS image {filename!r} is linearly polarized (nonzero "
                    f"Stokes Q/U) and its frame is {spec.frame_label}: {reason}. "
                    "Convert the image (positions and Q/U) to ICRS, FK5 or "
                    "Galactic before loading it."
                )
        if target == "icrs":
            target_north = np.zeros(n, dtype=np.float64)
        else:
            target_north, _ = frame_north_position_angle(coord_target.frame, ra, dec)
            assert target_north is not None
        # Both bases are North-through-East bases of the same tangent plane:
        # the image North's angle in the target basis is the difference of
        # their ICRS position angles.
        angle = angle + image_north - target_north
        image_lonlat: Any = in_image.spherical
        image_lon = np.asarray(image_lonlat.lon.deg, dtype=np.float64)
        image_lat = np.asarray(image_lonlat.lat.deg, dtype=np.float64)
    else:
        image_lon = np.asarray(lon_deg, dtype=np.float64)
        image_lat = np.asarray(lat_deg, dtype=np.float64)
    if reference == "image_vertical":
        x, y = spec.wcs_2d.wcs_world2pix(image_lon, image_lat, 0)
        angle = angle + image_vertical_position_angle(spec.wcs_2d, x, y)
    return angle


def _rotate(
    q: np.ndarray, u: np.ndarray, angle: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    from radiosim.core.polarization_transport import transport_linear_stokes

    q_out, u_out = transport_linear_stokes(q, u, angle, xp=np)
    return np.asarray(q_out, dtype=np.float64), np.asarray(u_out, dtype=np.float64)


def _surface_brightness(
    image_2d: np.ndarray,
    *,
    spec: _FitsAxesAndUnits,
    is_stokes_i: bool,
    brightness_conversion: str,
    pixel_area: Any,
) -> tuple[np.ndarray, Any]:
    """Native-grid surface brightness (Jy/sr, or K) and the exact scale left.

    The BUNIT prefix scale (mK -> K, mJy/beam -> Jy/beam, MJy/sr -> Jy/sr) is
    applied first, on the native pixel values, for a temperature unit and for
    a Planck Stokes-I row. A Rayleigh-Jeans row keeps its stored values and
    the exact scale enters the Rayleigh-Jeans factor instead, rounded once
    with it. ``pixel_area()`` returns the per-pixel solid angles (Jy/pixel).
    """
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
        sb_2d = scaled_2d / pixel_area()  # Jy/pixel -> Jy/sr, per pixel
    return np.asarray(sb_2d, dtype=np.float64), exact_scale


def _healpix_stokes_rows(
    *,
    data: np.ndarray,
    spec: _FitsAxesAndUnits,
    planes: list[tuple[int, str]],
    nside: int,
    target: Literal["icrs", "galactic"],
    resampling: FitsResampling,
    plan: _ChannelPlan,
    brightness_conversion: str,
    reference: FitsPolarizationReference | None,
    negate_u: bool,
    filename: str,
    reproject_to_healpix: Any,
    nested: bool,
):
    """RING (or NEST) HEALPix Stokes rows of the image, one tuple per channel."""
    final_freqs = plan.frequencies
    src_row_for_out = plan.source_rows
    single_freq_replicate = plan.replicate
    omega_hpx = pixel_solid_angle(nside)
    shape = spec.image_shape
    areas: list[np.ndarray] = []

    def pixel_area() -> np.ndarray:
        if not areas:
            areas.append(pixel_solid_angles(spec.wcs_2d, shape))
        return areas[0]

    operator: list[Any] = []

    def deposit() -> Any:
        if not operator:
            area = pixel_area()
            scales = _astropy("astropy.wcs.utils").proj_plane_pixel_scales(spec.wcs_2d)
            image_pixel = float(
                np.deg2rad(np.max(np.abs(np.asarray(scales, dtype=np.float64))))
            )
            operator.append(
                flux_deposit_operator(
                    spec.wcs_2d,
                    shape,
                    to_target=_to_target_lonlat(spec.frame, target),
                    nside=nside,
                    subpixels=subpixels_per_axis(
                        image_pixel, _healpix_width_rad(nside)
                    ),
                    valid=np.isfinite(area),
                )
            )
        return operator[0]

    def resample(
        sb_2d: np.ndarray, *, freq_hz: float, planck_kelvin: bool
    ) -> np.ndarray:
        if resampling == "interpolate":
            row, _footprint = reproject_to_healpix(
                (sb_2d, spec.wcs_2d), target, nside=nside, order="bilinear"
            )
            row = np.asarray(row, dtype=np.float64)
            row[~np.isfinite(row)] = 0.0
            return row
        area = pixel_area()
        values = sb_2d
        if planck_kelvin:
            # A Planck temperature is not linear in intensity: bin intensity.
            nonzero = np.isfinite(values) & (values != 0.0)
            values = np.zeros_like(sb_2d)
            values[nonzero] = brightness_temp_to_flux_density(
                sb_2d[nonzero], freq_hz, 1.0, method="planck"
            )
        flux = np.where(np.isfinite(values) & np.isfinite(area), values * area, 0.0)
        row = np.asarray(deposit() @ flux.ravel(), dtype=np.float64) / omega_hpx
        if planck_kelvin:
            row = flux_density_to_brightness_temp(
                row * omega_hpx,
                freq_hz,
                omega_hpx,
                method="planck",
                zero_flux_is_empty=True,
            )
        return row

    cached: list[tuple[Any, Any, Any, Any]] = []

    def rows():
        for out_fi, src_fi in enumerate(src_row_for_out):
            freq_hz = float(final_freqs[out_fi])
            if single_freq_replicate and cached:
                yield cached[0]
                continue
            values: dict[str, np.ndarray] = {}
            for si, name in planes:
                image_2d = np.asarray(_plane(data, spec, si, src_fi), dtype=np.float64)
                if plan.scales is not None:
                    image_2d = image_2d * plan.scales[out_fi]
                is_stokes_i = name == "I"
                sb_2d, exact_scale = _surface_brightness(
                    image_2d,
                    spec=spec,
                    is_stokes_i=is_stokes_i,
                    brightness_conversion=brightness_conversion,
                    pixel_area=pixel_area,
                )
                planck_kelvin = (
                    resampling == "flux_conserving"
                    and is_stokes_i
                    and not spec.is_flux_unit
                    and brightness_conversion == "planck"
                )
                hp_row = resample(sb_2d, freq_hz=freq_hz, planck_kelvin=planck_kelvin)
                values[name] = healpix_flux_row_to_brightness_temp(
                    hp_row,
                    freq_hz=freq_hz,
                    omega_pixel=omega_hpx,
                    is_stokes_i=is_stokes_i,
                    is_flux_unit=spec.is_flux_unit,
                    brightness_conversion=brightness_conversion,
                    scale=exact_scale,
                )
            if "I" not in values:
                # A file of Q, U or V alone says nothing about I.
                values["I"] = np.zeros_like(next(iter(values.values())))
            q_row = values.get("Q")
            u_row = values.get("U")
            if reference is not None and (q_row is not None or u_row is not None):
                q_row = np.zeros_like(values["I"]) if q_row is None else q_row
                u_row = np.zeros_like(values["I"]) if u_row is None else u_row
                if negate_u:
                    u_row = -u_row
                q_row, u_row = _rotate_healpix_rows(
                    q_row,
                    u_row,
                    spec=spec,
                    reference=reference,
                    target=target,
                    nside=nside,
                    filename=filename,
                )
            i_out = _ordered(values["I"], nested)
            row = (
                i_out,
                _ordered(q_row, nested),
                _ordered(u_row, nested),
                _ordered(values.get("V"), nested),
            )
            if single_freq_replicate:
                cached.append(row)
            yield row

    return final_freqs, rows()


def _ordered(row: np.ndarray | None, nested: bool) -> np.ndarray | None:
    if row is None or not nested:
        return row
    return np.asarray(hp.reorder(row, r2n=True), dtype=np.float64)


def _rotate_healpix_rows(
    q_row: np.ndarray,
    u_row: np.ndarray,
    *,
    spec: _FitsAxesAndUnits,
    reference: FitsPolarizationReference,
    target: Literal["icrs", "galactic"],
    nside: int,
    filename: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Turn RING Q/U rows from the image basis into ``target``'s, per pixel."""
    pixels = np.flatnonzero((q_row != 0.0) | (u_row != 0.0))
    if pixels.size == 0:
        return q_row, u_row
    if reference == "frame_north" and spec.frame_name == target:
        return q_row, u_row
    lon, lat = hp.pix2ang(nside, pixels, lonlat=True)
    angle = _basis_angle(
        spec=spec,
        reference=reference,
        target=target,
        lon_deg=np.asarray(lon, dtype=np.float64),
        lat_deg=np.asarray(lat, dtype=np.float64),
        filename=filename,
    )
    q_out = q_row.copy()
    u_out = u_row.copy()
    q_out[pixels], u_out[pixels] = _rotate(q_row[pixels], u_row[pixels], angle)
    return q_out, u_out


def _point_flux(
    values: np.ndarray,
    *,
    spec: _FitsAxesAndUnits,
    is_stokes_i: bool,
    brightness_conversion: str,
    freq_hz: float,
    area: np.ndarray,
) -> np.ndarray:
    """Flux density (Jy) of image pixels from their stored values."""
    scaled = scale_by_unit(values, spec.brightness_unit.scale)
    if spec.is_jy_pixel:
        return scaled
    if spec.is_jy_beam:
        assert spec.beam_area_sr is not None
        return scaled / spec.beam_area_sr * area
    if spec.is_flux_unit:  # Jy/sr
        return scaled * area
    method = brightness_conversion if is_stokes_i else "rayleigh-jeans"
    if method == "planck":
        nonzero = scaled != 0.0
        jy_per_sr = np.zeros_like(scaled)
        jy_per_sr[nonzero] = brightness_temp_to_flux_density(
            scaled[nonzero], freq_hz, 1.0, method="planck"
        )
        return jy_per_sr * area
    return brightness_temp_to_flux_density(scaled, freq_hz, 1.0, method=method) * area


def _load_point_sources(
    *,
    data: np.ndarray,
    spec: _FitsAxesAndUnits,
    planes: list[tuple[int, str]],
    plan: _ChannelPlan,
    brightness_conversion: str,
    reference: FitsPolarizationReference | None,
    negate_u: bool,
    filename: str,
    precision: PrecisionConfig,
) -> tuple[SkyModel, int]:
    from ..containers.model import SkyModel
    from ..containers.point import PointSpectrum
    from ..support.point_builder import point_source_data_from_mapping
    from ..support.point_frames import frame_north_position_angle

    final_freqs = plan.frequencies
    src_row_for_out = plan.source_rows
    ny, nx = spec.image_shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    x = xx.ravel().astype(np.float64)
    y = yy.ravel().astype(np.float64)
    lon, lat = spec.wcs_2d.wcs_pix2world(x, y, 0)
    lon = np.asarray(lon, dtype=np.float64)
    lat = np.asarray(lat, dtype=np.float64)
    valid = np.isfinite(lon) & np.isfinite(lat)
    area = np.ones(x.size, dtype=np.float64)
    if not spec.is_jy_pixel:
        area = pixel_solid_angles(spec.wcs_2d, (ny, nx)).ravel()
        valid &= np.isfinite(area)

    n_freq = len(final_freqs)
    tables: dict[str, np.ndarray] = {
        name: np.zeros((n_freq, x.size), dtype=np.float64) for _, name in planes
    }
    for out_fi, src_fi in enumerate(src_row_for_out):
        freq_hz = float(final_freqs[out_fi])
        for si, name in planes:
            values = np.asarray(_plane(data, spec, si, src_fi), dtype=np.float64)
            if plan.scales is not None:
                values = values * plan.scales[out_fi]
            values = values.ravel()
            finite = np.isfinite(values) & valid
            flux = np.zeros(x.size, dtype=np.float64)
            flux[finite] = _point_flux(
                values[finite],
                spec=spec,
                is_stokes_i=name == "I",
                brightness_conversion=brightness_conversion,
                freq_hz=freq_hz,
                area=area[finite],
            )
            tables[name][out_fi] = flux
    if "I" not in tables:
        # A file of Q, U or V alone says nothing about I.
        tables["I"] = np.zeros((n_freq, x.size), dtype=np.float64)

    keep = valid & np.any(
        np.stack([np.any(t != 0.0, axis=0) for t in tables.values()]), axis=0
    )
    idx = np.flatnonzero(keep)
    coordinates = _astropy("astropy.coordinates")
    image_coord: Any = coordinates.SkyCoord(
        lon[idx], lat[idx], unit="deg", frame=spec.frame
    )
    if spec.frame_name == "icrs":
        ra = np.deg2rad(lon[idx])
        dec = np.deg2rad(lat[idx])
    else:
        icrs: Any = image_coord.transform_to(coordinates.ICRS())
        ra = np.asarray(icrs.ra.rad, dtype=np.float64)
        dec = np.asarray(icrs.dec.rad, dtype=np.float64)

    stokes_i = tables["I"][:, idx]
    stokes_q = tables["Q"][:, idx] if "Q" in tables else None
    stokes_u = tables["U"][:, idx] if "U" in tables else None
    stokes_v = tables["V"][:, idx] if "V" in tables else None
    if reference is not None and (stokes_q is not None or stokes_u is not None):
        stokes_q = np.zeros_like(stokes_i) if stokes_q is None else stokes_q
        stokes_u = np.zeros_like(stokes_i) if stokes_u is None else stokes_u
        if negate_u:
            stokes_u = -stokes_u
        angle = np.zeros(idx.size, dtype=np.float64)
        if spec.frame_name != "icrs":
            north, reason = frame_north_position_angle(image_coord.frame, ra, dec)
            if north is None:
                raise ValueError(
                    f"FITS image {filename!r} is linearly polarized (nonzero "
                    f"Stokes Q/U) and its frame is {spec.frame_label}: {reason}. "
                    "Convert the image (positions and Q/U) to ICRS, FK5 or "
                    "Galactic before loading it."
                )
            angle = angle + north
        if reference == "image_vertical":
            angle = angle + image_vertical_position_angle(spec.wcs_2d, x[idx], y[idx])
        stokes_q, stokes_u = _rotate(stokes_q, stokes_u, angle)
    elif stokes_q is not None or stokes_u is not None:
        # All-zero Q/U: keep them out of the payload as the HEALPix route does
        # for a basis it does not need to state.
        stokes_q = stokes_u = None

    spectrum = PointSpectrum(
        flux=stokes_i,
        frequencies=final_freqs,
        stokes_q=stokes_q,
        stokes_u=stokes_u,
        stokes_v=stokes_v,
    )
    zeros = np.zeros(idx.size, dtype=np.float64)
    point = point_source_data_from_mapping(
        {
            "ra_rad": ra,
            "dec_rad": dec,
            "flux": stokes_i[0],
            "spectral_index": zeros,
            "stokes_q": zeros if stokes_q is None else stokes_q[0],
            "stokes_u": zeros if stokes_u is None else stokes_u[0],
            "stokes_v": zeros if stokes_v is None else stokes_v[0],
            "ref_freq": np.full(idx.size, final_freqs[0], dtype=np.float64),
            "spectrum": spectrum,
        },
        precision=precision,
    )
    sky = SkyModel(
        point=point,
        model_name=f"fits:{os.path.basename(filename)}",
        reference_frequency=float(final_freqs[0]),
        brightness_conversion=BrightnessConversion(brightness_conversion),
        precision=precision,
    )
    return sky, int(idx.size)


def _image_footprint(
    data: np.ndarray,
    spec: _FitsAxesAndUnits,
    planes: list[tuple[int, str]],
    plan: _ChannelPlan,
) -> SkyFootprint:
    """The sky the image covers: its pixels that are not blank in every plane
    read. A pixel that holds zero is covered: the image says it is empty."""
    seen = np.zeros(spec.image_shape, dtype=bool)
    for src_fi in sorted(set(plan.source_rows)):
        for si, _ in planes:
            seen |= np.isfinite(_plane(data, spec, si, src_fi))
    return SkyFootprint.from_mask(
        image_coverage_mask(
            spec.wcs_2d,
            seen,
            to_icrs=_to_target_lonlat(spec.frame, "icrs"),
            from_icrs=_from_icrs_lonlat(spec.frame),
            nside=DEFAULT_COVERAGE_FOOTPRINT_NSIDE,
        ),
        nside=DEFAULT_COVERAGE_FOOTPRINT_NSIDE,
    )


def _infer_fits_provenance(
    *,
    spec: _FitsAxesAndUnits,
    filename: str,
    footprint: SkyFootprint,
    region: SkyRegion | None,
    statement: str,
) -> SkyProvenance:
    """Infer basic provenance from the FITS WCS / beam metadata.

    The angular resolution is taken from the restoring beam (``BMAJ``/``BMIN``)
    when present, otherwise from the reference pixel; ``theta_max`` is ``pi``.
    The coverage is the image's own footprint (:func:`_image_footprint`), cut to
    ``region``: ``PARTIAL_SKY`` for a patch, ``FULL_SKY`` only for an image that
    covers the sphere. ``notes`` records the file, the image's WCS frame and the route's
    statements (representation, frame, resampling and resolution limit,
    polarization reference, beam statement).
    """
    if spec.beam_area_sr is not None:
        theta_min = float(np.sqrt(spec.beam_area_sr))
    elif spec.beam_fwhm_rad is not None:
        bmaj, bmin = spec.beam_fwhm_rad
        theta_min = float(np.sqrt(math.pi * bmaj * bmin / (4 * math.log(2))))
    else:
        theta_min = float(np.sqrt(spec.reference_pixel_area_sr))
    if region is not None:
        # Every footprint pixel that meets the region: a region smaller than
        # one of them must not leave an empty footprint, which would claim that
        # the image shares no sky with anything.
        footprint = footprint.intersect_mask(
            region.healpix_cover(
                footprint.nside, coordinate_frame=footprint.coordinate_frame
            )
        )
    coverage = footprint_coverage(footprint)
    return SkyProvenance(
        angular_resolution_rad=(theta_min, float(np.pi)),
        sky_coverage=coverage.sky_coverage,
        coverage_fraction=coverage.coverage_fraction,
        coverage_footprint=coverage.coverage_footprint,
        notes=(
            f"fits:{os.path.basename(filename)} (source frame {spec.frame_label}; "
            f"{statement})"
        ),
    )


@loader_registry.register_loader(
    "fits_image",
    config_section="fits_image",
    use_flag="use_fits_image",
    representations=("healpix_map", "point_sources"),
    category="file",
    requires_file=True,
    network_services=(),
    config_fields=[
        "filename",
        "representation",
        "nside",
        "resampling",
        "resolution_limit",
        "output_frame",
        "polarization_reference",
        "beam_convolved",
        "image_spectrum",
        "image_frequency_hz",
        "image_spectral_index",
        "frequency_resampling",
        "frequency_extrapolation",
    ],
)
def load_fits_image(
    filename: str,
    *,
    representation: FitsRepresentation,
    nside: int | None = None,
    resampling: FitsResampling | None = None,
    resolution_limit: float | None = None,
    output_frame: FitsOutputFrame | None = None,
    polarization_reference: FitsPolarizationReference | None = None,
    polarization_position_angle: str = "north_through_east",
    beam_convolved: bool | None = None,
    frequencies: np.ndarray | None = None,
    region: SkyRegion | None = None,
    brightness_conversion: str = "rayleigh-jeans",
    precision: PrecisionConfig,
    memmap_path: str | None = None,
    provenance: SkyProvenance | None = None,
    nested: bool = False,
    image_spectrum: Literal["flat", "power_law"] | None = None,
    image_frequency_hz: float | None = None,
    image_spectral_index: float | None = None,
    frequency_resampling: str | None = None,
    frequency_extrapolation: bool = False,
    frequency_match_tolerance_hz: float = FREQUENCY_MATCH_TOLERANCE_HZ,
) -> SkyModel:
    """Load a FITS image as a HEALPix map or as one point source per pixel.

    Supports 2D images (single frequency), 3D cubes (spectral or Stokes
    axis), and 4D cubes (Stokes + spectral). See the module docstring for the
    two routes, the axes, and the frame and polarization rules.

    The header ``BUNIT`` is required and is parsed with
    :mod:`astropy.units` (see
    :func:`radiosim.core.sky.support.brightness.parse_brightness_unit`): any
    SI-prefixed temperature (``K``, ``mK``, ``uK``, ``K_RJ``) or flux unit
    (``Jy/sr``, ``MJy/sr``, ``Jy/beam``, ``mJy/beam``, ``uJy/beam``,
    ``Jy/pixel``) is scaled exactly onto its canonical unit. A missing, empty
    or unrecognised ``BUNIT`` raises ``ValueError``; it is never assumed to be
    Kelvin. ``Jy/pixel`` is converted with each pixel's own projected solid
    angle; ``Jy/beam`` with the beam area ``pi BMAJ BMIN / (4 ln 2)``.

    Parameters
    ----------
    filename : str
        Path to the FITS file.
    representation : {"healpix_map", "point_sources"}
        The route; required, no default.
    nside : int, optional
        HEALPix NSIDE; required on the HEALPix route, refused on the other.
    resampling : {"flux_conserving", "interpolate"}, optional
        The HEALPix route's method; required there, refused on the other.
    resolution_limit : float, optional
        Smallest accepted image resolution, in HEALPix pixel widths, on the
        HEALPix route (refused on the other). Omitted, it is the method's
        starting value in :data:`RESOLUTION_LIMIT_STARTING_VALUES`.
    output_frame : {"icrs", "galactic", "native"}, optional
        HEALPix frame; required for an image that is not ICRS, refused on the
        point-source route (point sources are ICRS).
    polarization_reference : {"frame_north", "image_vertical"}, optional
        What the image's Q/U angle is measured from; required for a linearly
        polarized image, refused for an image without linear polarization.
    polarization_position_angle : {"north_through_east", "north_through_west"}
        The sense of the image's Q/U angle, as a source's
        ``tangent_polarization_frame.position_angle`` declares it; a
        ``north_through_west`` image has its U negated before the basis
        rotation. The configuration passes the declared value.
    beam_convolved : bool, optional
        Must be ``True`` for a ``Jy/beam`` image (the statement that the
        pixels carry the restoring-beam blur); refused for any other unit.
    frequencies : np.ndarray, optional
        Observation frequencies in Hz (owner decision D10). For a cube (a
        spectral axis) each must be one of its planes within
        ``frequency_match_tolerance_hz`` (absolute, 1 Hz by default); only
        those planes are read, labelled with the requested frequencies, and
        extra planes are allowed. A frequency off the cube's grid raises
        :class:`~radiosim.core.sky.support.frequencies.OffGridFrequencyError`
        unless ``frequency_resampling`` is given. Without ``frequencies`` a
        cube keeps all its planes. A 2-D image with no spectral axis serves one
        requested frequency as it is; several need ``image_spectrum``.
    image_spectrum : {"flat", "power_law"}, optional
        The spectrum of a 2-D image across several requested frequencies:
        ``flat`` repeats its BUNIT values at every channel; ``power_law``
        scales them by ``(nu / image_frequency_hz) ** image_spectral_index``
        (the index of the image's BUNIT quantity: a temperature index for a
        kelvin image, a flux index for a Jy image). No default; refused for a
        cube.
    image_frequency_hz, image_spectral_index : float, optional
        The frequency the 2-D image is at and its spectral index; both
        required with ``power_law``, refused otherwise.
    frequency_resampling : {"cubic", "loglog", "nearest"}, optional
        Resample a cube onto ``frequencies`` with this rule after loading (in
        the loaded units: the held kelvin on the HEALPix route, Jy on the
        point route), recorded in the provenance. Refused for a 2-D image. No
        default.
    frequency_extrapolation : bool, default False
        Let the rule extend past the cube's band; needs a rule.
    frequency_match_tolerance_hz : float, default 1.0
        The match tolerance in Hz (``sky_model.frequency_match_tolerance_hz``).
    region : SkyRegion, optional
        Spatial filter applied after loading.
    brightness_conversion : str, default "rayleigh-jeans"
        Conversion method: "planck" or "rayleigh-jeans".
    precision : PrecisionConfig
        Precision configuration.
    memmap_path : str, optional
        Scratch directory for the HEALPix cube; HEALPix route only.
    provenance : SkyProvenance, optional
        Replaces the inferred provenance.
    nested : bool, default False
        Return the HEALPix payload in NEST order; HEALPix route only.

    Returns
    -------
    SkyModel
        In ``healpix_map`` or ``point_sources`` mode.

    Raises
    ------
    FitsAxisError
        On an axis the loader cannot use, as :class:`FitsSpectralAxisError` or
        :class:`FitsStokesAxisError` for those axes (all are ``ValueError``).
    ValueError
        On a missing or refused statement (see above), a resolution finer
        than ``resolution_limit`` on the HEALPix route, a missing, empty,
        unparseable or non-brightness ``BUNIT``, a Jy/beam image without
        ``BMAJ``/``BMIN``, a frame astropy cannot name, or a polarized image
        in a frame without an exact basis rotation.
    """
    from ..containers.model import SkyModel

    _require_choice(representation, FITS_REPRESENTATIONS, label="representation")
    _require_choice(
        polarization_position_angle,
        _POSITION_ANGLES,
        label="polarization_position_angle",
    )
    healpix_route = representation == "healpix_map"
    if healpix_route:
        if nside is None:
            raise ValueError(
                "fits_image with representation 'healpix_map' requires nside."
            )
        if resampling is None:
            raise ValueError(
                "fits_image with representation 'healpix_map' requires resampling: "
                "'flux_conserving' (each HEALPix pixel holds the image flux it "
                "contains, total flux conserved) or 'interpolate' (each HEALPix "
                "pixel takes the image brightness at its centre)."
            )
        _require_choice(resampling, FITS_RESAMPLINGS, label="resampling")
        if resolution_limit is not None and not _positive_finite(resolution_limit):
            raise ValueError(
                f"resolution_limit must be a positive finite number, got "
                f"{resolution_limit!r}."
            )
    else:
        refused = [
            name
            for name, value in (
                ("nside", nside),
                ("resampling", resampling),
                ("resolution_limit", resolution_limit),
                ("output_frame", output_frame),
                ("memmap_path", memmap_path),
            )
            if value is not None
        ]
        if nested:
            refused.append("nested")
        if refused:
            raise ValueError(
                "fits_image with representation 'point_sources' does not take "
                f"{', '.join(refused)}: those belong to the HEALPix route, and "
                "point sources are always ICRS."
            )

    try:
        from reproject import reproject_to_healpix
    except ImportError as e:
        raise ImportError(
            "The 'reproject' package is required for FITS image loading. "
            "Install it with: pixi add reproject"
        ) from e

    fits: Any = importlib.import_module("astropy.io.fits")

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

    image = _ImageSpectrum(image_spectrum, image_frequency_hz, image_spectral_index)
    _validate_image_spectrum(image)
    if frequency_extrapolation and frequency_resampling is None:
        raise ValueError(
            f"FITS image {filename!r}: frequency_extrapolation needs "
            "frequency_resampling (cubic, loglog or nearest)."
        )
    spec = _parse_fits_axes_and_units(
        header=header,
        data=data,
        frequencies=(
            frequencies
            if frequencies is not None or image_frequency_hz is None
            else np.array([float(image_frequency_hz)])
        ),
        filename=filename,
    )
    plan = _resolve_fits_output_frequencies(
        spec,
        frequencies,
        image=image,
        tolerance_hz=frequency_match_tolerance_hz,
        resampling_declared=frequency_resampling is not None,
        filename=filename,
    )
    _require_beam_statement(beam_convolved, spec, filename=filename)
    planes = _stokes_planes(spec, filename=filename)
    linear = _has_linear_polarization(data, spec, planes)
    reference = _require_polarization_reference(
        polarization_reference, linear=linear, filename=filename
    )
    negate_u = linear and polarization_position_angle == "north_through_west"
    statements = [f"representation={representation}"]
    if image.statement() is not None:
        statements.append(str(image.statement()))
    if spec.spectral_statement is not None:
        statements.append(spec.spectral_statement)
    stokes_statements = _stokes_statements(spec, planes)
    statements += stokes_statements
    if stokes_statements:
        logger.warning(f"FITS image {filename}: {'; '.join(stokes_statements)}")

    if healpix_route:
        assert nside is not None and resampling is not None
        target = _resolve_output_frame(output_frame, spec, filename=filename)
        limit = (
            float(resolution_limit)
            if resolution_limit is not None
            else RESOLUTION_LIMIT_STARTING_VALUES[resampling]
        )
        from ..support.precision import get_sky_storage_dtype

        n_channels = len(plan.frequencies)
        n_planes = (
            1 + (2 if linear else 0) + (1 if any(n == "V" for _, n in planes) else 0)
        )
        _check_resolution(
            spec=spec,
            nside=nside,
            limit=limit,
            n_channels=n_channels,
            n_planes=n_planes,
            itemsize=get_sky_storage_dtype(precision, "healpix_maps").itemsize,
            filename=filename,
        )
        resolution, _ = _resolution_rad(spec)
        statements += [
            f"nside={nside}",
            f"output_frame={output_frame if output_frame is not None else 'icrs'}"
            f" ({target})",
            f"resampling={resampling}",
            f"resolution_limit={limit:g} (resolution {resolution:.6g} rad from "
            f"{'BMIN' if spec.beam_fwhm_rad is not None else 'pixel scale'}, "
            f"{resolution / _healpix_width_rad(nside):.6g} HEALPix pixel widths)",
        ]
        obs_freqs, stokes_rows = _healpix_stokes_rows(
            data=data,
            spec=spec,
            planes=[(si, n) for si, n in planes if linear or n not in ("Q", "U")]
            or planes[:1],
            nside=nside,
            target=target,
            resampling=resampling,
            plan=plan,
            brightness_conversion=brightness_conversion,
            reference=reference,
            negate_u=negate_u,
            filename=filename,
            reproject_to_healpix=reproject_to_healpix,
            nested=nested,
        )
        hpx_inds = np.arange(hp.nside2npix(nside), dtype=np.int64) if nested else None
        healpix = build_healpix_from_stokes_cube(
            stokes_rows=stokes_rows,
            nside=nside,
            frequencies=obs_freqs,
            coordinate_frame=target,
            hpx_inds=hpx_inds,
            region=None,
            precision=precision,
            memmap_path=memmap_path,
            ordering="nest" if nested else "ring",
        )
        sky = SkyModel(
            healpix=healpix,
            model_name=f"fits:{os.path.basename(filename)}",
            brightness_conversion=BrightnessConversion(brightness_conversion),
            precision=precision,
        )
        summary = f"HEALPix nside={nside} ({target}), {len(obs_freqs)} freq channels"
    else:
        sky, n_sources = _load_point_sources(
            data=data,
            spec=spec,
            planes=planes,
            plan=plan,
            brightness_conversion=brightness_conversion,
            reference=reference,
            negate_u=negate_u,
            filename=filename,
            precision=precision,
        )
        summary = f"{n_sources} point sources (one per nonzero pixel)"

    if reference is not None:
        statements.append(f"polarization_reference={reference}")
        if negate_u:
            statements.append("polarization_position_angle=north_through_west")
    if spec.is_jy_beam:
        statements.append("beam_convolved=true")

    if region is not None:
        sky = sky.filter_region(region)
    if healpix_route and reference is not None:
        # Q/U are IAU North-through-East in the basis of the output frame now;
        # the identity is attached after any crop, which rebuilds the payload.
        from ..containers._polarization_materialization import (
            complete_model_native_identity,
        )

        assert sky.healpix is not None
        sky = complete_model_native_identity(
            sky,
            source_profile="radiosim_ne_iau_v1",
            tangent_frame=TangentPolarizationFrame.canonical(
                sky.healpix.coordinate_frame
            ),
        )

    logger.info(f"Loaded FITS image {filename} -> {summary}")

    if provenance is None:
        provenance = _infer_fits_provenance(
            spec=spec,
            filename=filename,
            footprint=_image_footprint(data, spec, planes, plan),
            region=region,
            statement=", ".join(statements),
        )
    return place_on_observation_grid(
        sky.replace(provenance=provenance),
        frequencies,
        frequency_resampling=frequency_resampling,
        frequency_extrapolation=frequency_extrapolation,
        tolerance_hz=frequency_match_tolerance_hz,
        label=f"fits_image:{os.path.basename(filename)}",
    )
