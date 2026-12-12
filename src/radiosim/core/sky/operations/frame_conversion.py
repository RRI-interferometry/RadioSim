"""Galactic <-> ICRS conversion of HEALPix maps.

The rotation between the two frames is astropy's Galactic-to-ICRS matrix
(true ICRS, including the FK5-to-ICRS frame bias), not healpy's built-in
``coord=["G", "C"]`` matrix, whose equatorial frame is FK5 (J2000) and
differs from ICRS by that bias, 1.5356e-7 rad (31.67 mas).

A map is rotated at a *working resolution* and then brought to its output
NSIDE with ``healpy.ud_grade``, which averages child pixels on a downgrade:

* Stokes I (and V) by pixel rotation: each output pixel centre is carried
  back into the source frame and the source map is read there by healpy's
  bilinear interpolation (``get_interp_val``);
* linear polarization (Q/U) by spin-2 harmonic rotation: the I/Q/U map is
  expanded in T/E/B harmonics (``map2alm`` with pixel weights,
  ``lmax = 3 * nside - 1``), the
  coefficients are rotated (``rotate_alm``) and synthesized again, so the
  Q/U basis turns with the frame. healpy's polarization convention is
  HEALPix/COSMO (angle North through West); RadioSim's IAU ``U`` (North
  through East) is negated on the way in and on the way out.

Rotating before degrading keeps the interpolation at the finest resolution:
on pygdsm's Haslam map at 150 MHz, an NSIDE-64 ICRS map built from the
native NSIDE-512 map differs from its native area average (64 x 64 samples
per pixel) by 1.8e-4 rms when rotated at NSIDE 512 first, and by 1.7e-2 rms
when averaged to 64 first.
"""

from __future__ import annotations

import functools
import importlib
import logging
from typing import Any, Literal

import numpy as np

from ..containers import TangentPolarizationFrame
from ..containers.constants import (
    BrightnessConversion,
    brightness_temp_to_flux_density,
    flux_density_to_brightness_temp,
)
from ..containers.model import SkyModel
from ..support.healpix_geometry import pixel_solid_angle
from ..support.healpy import lazy_healpy as hp

logger = logging.getLogger(__name__)

HealpixFrame = Literal["icrs", "galactic"]
HEALPIX_FRAMES: tuple[HealpixFrame, ...] = ("icrs", "galactic")

#: Output pixels evaluated per block in a pixel rotation (bounds memory).
_ROTATION_BLOCK = 1 << 20

__all__ = [
    "HEALPIX_FRAMES",
    "HealpixFrame",
    "convert_healpix_frame",
    "frame_rotation_matrix",
    "galactic_to_icrs_matrix",
    "rotate_linear_polarization",
    "PixelWeightsUnavailableError",
    "PIXEL_WEIGHTS_MIN_NSIDE",
    "require_pixel_weights",
    "rotate_scalar_map",
]


def require_healpix_frame(value: object, *, label: str) -> HealpixFrame:
    """Return ``value`` if it names a HEALPix frame, else raise ``ValueError``."""
    if value not in HEALPIX_FRAMES:
        raise ValueError(
            f"{label} must be 'icrs' or 'galactic', got {value!r}. 'icrs' rotates "
            "the map from its Galactic source frame into ICRS at the working "
            "resolution, then degrades it; 'galactic' keeps the source frame "
            "(no rotation, no interpolation) and degrades only."
        )
    return value


def require_working_nside(value: object, *, label: str) -> int | None:
    """Return a valid HEALPix NSIDE or ``None``; raise ``ValueError`` otherwise."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} must be a power-of-two integer NSIDE, got {value!r}")
    nside = value
    if nside < 1 or nside & (nside - 1):
        raise ValueError(f"{label} must be a power-of-two integer NSIDE, got {nside}")
    return nside


def warn_if_working_below_output(working_nside: int, nside: int, *, label: str) -> None:
    """Log a warning when a map is worked on coarser than its output NSIDE."""
    if working_nside < nside:
        logger.warning(
            "%s: working_nside %d is below the output NSIDE %d; the map is "
            "rotated at %d and then upgraded by pixel duplication.",
            label,
            working_nside,
            nside,
            working_nside,
        )


@functools.cache
def galactic_to_icrs_matrix() -> np.ndarray:
    """The 3x3 rotation ``R`` with ``v_icrs = R @ v_galactic`` (astropy).

    Each column is the ICRS unit vector of one Galactic cartesian axis, as
    astropy's frame graph transforms it (Galactic to FK5 J2000 to ICRS).
    """
    # astropy ships no type information.
    coordinates: Any = importlib.import_module("astropy.coordinates")
    axes = np.eye(3)
    icrs: Any = (
        coordinates.Galactic(
            coordinates.CartesianRepresentation(axes[0], axes[1], axes[2])
        )
        .transform_to(coordinates.ICRS())
        .cartesian
    )
    matrix = np.vstack(
        [
            np.asarray(icrs.x.value, dtype=np.float64),
            np.asarray(icrs.y.value, dtype=np.float64),
            np.asarray(icrs.z.value, dtype=np.float64),
        ]
    )
    matrix.setflags(write=False)
    return matrix


def frame_rotation_matrix(source: HealpixFrame, target: HealpixFrame) -> np.ndarray:
    """``R`` with ``v_target = R @ v_source`` for two HEALPix frames."""
    source = require_healpix_frame(source, label="source frame")
    target = require_healpix_frame(target, label="target frame")
    if source == target:
        return np.eye(3)
    matrix = galactic_to_icrs_matrix()
    return np.array(matrix if source == "galactic" else matrix.T)


def rotate_scalar_map(values: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Pixel rotation of a full-sky RING map, at its own NSIDE.

    The output pixel with centre ``s`` takes the input map's bilinear
    interpolation (``healpy.get_interp_val``) at ``matrix.T @ s``, so a
    feature at ``v`` in the input appears at ``matrix @ v``.
    """
    row = np.asarray(values, dtype=np.float64)
    nside = int(hp.get_nside(row))
    npix = row.shape[-1]
    rotation = np.asarray(matrix, dtype=np.float64)
    out = np.empty(npix, dtype=np.float64)
    for start in range(0, npix, _ROTATION_BLOCK):
        pixels = np.arange(start, min(start + _ROTATION_BLOCK, npix))
        target = np.asarray(hp.pix2vec(nside, pixels), dtype=np.float64)
        source = rotation.T @ target
        theta, phi = hp.vec2ang(source.T)
        out[start : start + pixels.size] = hp.get_interp_val(row, theta, phi)
    return out


#: The smallest NSIDE for which healpy publishes a pixel-weight file.
PIXEL_WEIGHTS_MIN_NSIDE = 32

#: Where healpy's ``map2alm`` fetches its pixel-weight files from.
_HEALPY_DATA_URL = "https://healpy.github.io/healpy-data/"
_HEALPY_DATA_MIRROR = "https://github.com/healpy/healpy-data/releases/download/"


class PixelWeightsUnavailableError(RuntimeError):
    """healpy's pixel-weight file for an NSIDE is neither cached nor fetchable."""


def require_pixel_weights(nside: int) -> str:
    """Path of healpy's pixel-weight file for ``nside``, or raise.

    The lookup is the one ``healpy.map2alm(use_pixel_weights=True)`` makes
    (the package data, then the astropy download cache, then healpy's data
    server and its mirror), so a file found here is the file healpy then
    reads. Raises :class:`PixelWeightsUnavailableError` where healpy would log
    a warning and drop the weights. Under RadioSim's offline policy
    (:func:`radiosim.utils.network.third_party_data_policy`) astropy's
    ``allow_internet`` is off for the lookup: the package data and the cache
    are read, and no network attempt is made.
    """
    from radiosim.utils.network import offline_policy, third_party_data_policy

    # astropy.utils.data ships no type information.
    data: Any = importlib.import_module("astropy.utils.data")
    filename = f"full_weights/healpix_full_weights_nside_{nside:04d}.fits"
    offline = offline_policy()
    try:
        with (
            data.conf.set_temp("dataurl", _HEALPY_DATA_URL),
            data.conf.set_temp("dataurl_mirror", _HEALPY_DATA_MIRROR),
            data.conf.set_temp("remote_timeout", 30),
            third_party_data_policy(),
        ):
            return str(data.get_pkg_data_filename(filename, package="healpy"))
    except Exception as exc:
        where = (
            "and the offline policy forbids fetching it"
            if offline
            else f"and could not be fetched from {_HEALPY_DATA_URL}"
        )
        raise PixelWeightsUnavailableError(
            f"healpy's pixel-weight file for NSIDE {nside} ({filename}) is not "
            f"in the astropy download cache {where}: {exc}. "
            "The spin-2 rotation of Q/U needs it; "
            "without it the result would depend on what the cache holds. "
            "Fetch it once with network access (the files are 14 kB at NSIDE "
            "32, 1.6 MB at 512, 25 MB at 2048), or rotate at a working NSIDE "
            "below 32, or keep the Galactic frame."
        ) from exc


def rotate_linear_polarization(
    stokes_i: np.ndarray,
    stokes_q: np.ndarray,
    stokes_u: np.ndarray,
    matrix: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Spin-2 harmonic rotation of IAU ``Q``/``U`` on a full-sky RING map.

    ``Q``/``U`` are RadioSim's IAU North-through-East values in the input
    frame's tangent basis; the result is in the output frame's basis.
    ``lmax = 3 * nside - 1``, and ``map2alm`` integrates with healpy's pixel
    weights: on an exact l = 2 spin-2 field (a constant tensor projected on
    the local North/East basis) the transform round trip then holds to
    1.4e-11 of the field's peak at NSIDE 256, against 2.5e-3 at NSIDE 64 and
    256 with healpy's default of three Jacobi iterations. The l = 2 field
    rotates to 4.1e-13 of its peak at NSIDE 32 to 128. A field with more
    structure does less well at this band limit: over 20 random fields of the
    form tensor field times ``(a.n)**3`` (l up to 5), the largest error is a
    median 1.2e-3 of the peak at NSIDE 32 (2.4e-3 at worst), 5.4e-4 at 64
    (2.2e-3) and 2.3e-4 at 128 (6.9e-4), largest near the poles.

    The weight file for the NSIDE comes from the astropy download cache, or
    is downloaded unless RadioSim's offline policy is on (see
    :func:`require_pixel_weights`). From NSIDE 32,
    where healpy publishes weight files, the file is required: when it is
    neither cached nor downloadable this raises
    :class:`PixelWeightsUnavailableError` instead of letting healpy drop the
    weights. Dropping them moves the result by, as max|unweighted - weighted|
    over max|weighted| for Q and for U (PySM3 3.4.0 ``s1``, 150 MHz, K_RJ,
    Galactic to ICRS through ``resample_stokes_to_frame``): 5.1e-3 and
    5.2e-3 at working and output NSIDE 64; 1.7e-3 and 1.9e-3 at working
    NSIDE 64, output 32; 3.8e-3 and 4.8e-3 at NSIDE 128. The result
    therefore does not depend on what the cache holds. Below NSIDE 32 no weight file exists and the transform runs
    unweighted every time: the l = 2 field then rotates only to 3.9e-3 of its
    peak at NSIDE 16 (4.3e-3 at NSIDE 8).
    """
    i_row = np.asarray(stokes_i, dtype=np.float64)
    nside = int(hp.get_nside(i_row))
    lmax = 3 * nside - 1
    use_weights = nside >= PIXEL_WEIGHTS_MIN_NSIDE
    if use_weights:
        _ = require_pixel_weights(nside)
    alms = hp.map2alm(
        [
            i_row,
            np.asarray(stokes_q, dtype=np.float64),
            -np.asarray(stokes_u, dtype=np.float64),  # IAU -> COSMO
        ],
        lmax=lmax,
        pol=True,
        use_pixel_weights=use_weights,
    )
    hp.rotate_alm(alms, matrix=np.asarray(matrix, dtype=np.float64), lmax=lmax)
    _, q_row, u_cosmo = hp.alm2map(alms, nside, lmax=lmax, pol=True)
    return np.asarray(q_row, dtype=np.float64), -np.asarray(u_cosmo, dtype=np.float64)


def _to_working(
    row: np.ndarray, working_nside: int, *, power: float | None
) -> np.ndarray:
    if int(hp.get_nside(row)) == working_nside:
        return np.asarray(row, dtype=np.float64)
    return np.asarray(
        hp.ud_grade(
            row,
            nside_out=working_nside,
            power=power,
            order_in="RING",
            order_out="RING",
        ),
        dtype=np.float64,
    )


def resample_stokes_to_frame(
    stokes: tuple[np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None],
    *,
    source_frame: HealpixFrame,
    target_frame: HealpixFrame,
    working_nside: int,
    nside_out: int,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Bring full-sky RING I/Q/U/V rows into ``target_frame`` at ``nside_out``.

    Each row is first set to ``working_nside`` with ``ud_grade``, rotated
    there when the frames differ (pixel rotation for I and V, spin-2 harmonic
    rotation for IAU Q/U), then set to ``nside_out`` with ``ud_grade``.
    ``Q`` and ``U`` must be given together.
    """
    i_row, q_row, u_row, v_row = stokes
    if (q_row is None) != (u_row is None):
        raise ValueError("Stokes Q and U must be given together")
    rows = [
        None if row is None else _to_working(row, working_nside, power=None)
        for row in (i_row, q_row, u_row, v_row)
    ]
    i_w, q_w, u_w, v_w = rows
    assert i_w is not None
    if source_frame != target_frame:
        matrix = frame_rotation_matrix(source_frame, target_frame)
        if q_w is not None and u_w is not None:
            q_w, u_w = rotate_linear_polarization(i_w, q_w, u_w, matrix)
        i_w = rotate_scalar_map(i_w, matrix)
        if v_w is not None:
            v_w = rotate_scalar_map(v_w, matrix)
    i_out = _to_working(i_w, nside_out, power=None)
    q_out = None if q_w is None else _to_working(q_w, nside_out, power=None)
    u_out = None if u_w is None else _to_working(u_w, nside_out, power=None)
    v_out = None if v_w is None else _to_working(v_w, nside_out, power=None)
    return i_out, q_out, u_out, v_out


def convert_healpix_frame(
    model: SkyModel,
    frame: HealpixFrame,
    *,
    working_nside: int | None = None,
) -> SkyModel:
    """Return ``model`` with its HEALPix payload converted to ``frame``.

    Converts a dense, full-sky HEALPix map between Galactic and ICRS, so a
    map loaded with ``output_frame="galactic"`` can be combined with ICRS
    components. Every channel is rotated at ``working_nside`` (default: the
    map's own NSIDE; a larger value first upgrades the map by pixel
    duplication) and then set back to the map's NSIDE with
    ``healpy.ud_grade``: Stokes I and V by pixel rotation, Q/U by spin-2
    harmonic rotation (see the module docstring). A Planck-labelled Stokes I
    is rotated and averaged as per-pixel flux density, as
    :func:`regrid_healpix_model` does. The ordering (RING or NEST), the
    frequency axis, the point payload and the provenance are kept; a
    full-sky monopole is re-measured on the first channel, and the note
    records the conversion.

    Converting a map that was already averaged down rotates it after the
    average, the order the diffuse loaders' ``icrs`` route avoids: a Haslam
    150 MHz map loaded with ``output_frame="galactic"`` at NSIDE 64 and
    converted here differs from the ``icrs`` load by 1.7e-2 rms relative
    (1.5e-2 with ``working_nside=512``), while the native NSIDE-512 Galactic
    map converted and then averaged to 64 equals it. Convert at the native
    NSIDE, or load in the frame you need.

    Raises
    ------
    ValueError
        If the model has no HEALPix payload, the payload is sparse (a region
        crop cannot be rotated without the sky outside it), ``frame`` or
        ``working_nside`` is invalid, or a polarized payload's tangent frame
        is not the canonical frame of its coordinate frame.
    """
    from ..loaders._healpix_builder import build_healpix_from_stokes_cube

    target = require_healpix_frame(frame, label="frame")
    working = require_working_nside(working_nside, label="working_nside")
    if model.healpix is None:
        raise ValueError("convert_healpix_frame requires a SkyModel with HEALPix data.")
    healpix = model.healpix
    if healpix.is_sparse:
        raise ValueError(
            "convert_healpix_frame requires a dense full-sky map: a rotation reads "
            "the sky outside a cropped region. Convert the full-sky map, then "
            "select the region."
        )
    source = require_healpix_frame(healpix.coordinate_frame, label="coordinate_frame")
    if source == target:
        return model
    polarized = healpix.q_maps is not None or healpix.u_maps is not None
    if polarized and healpix.tangent_polarization_frame not in (
        None,
        TangentPolarizationFrame.canonical(source),
    ):
        raise ValueError(
            "convert_healpix_frame rotates canonical IAU north-through-east Q/U; "
            f"this payload declares {healpix.tangent_polarization_frame!r}."
        )

    precision = model.precision
    if precision is None:
        raise ValueError("convert_healpix_frame requires a model with a precision.")
    nside = healpix.nside
    working = nside if working is None else working
    warn_if_working_below_output(working, nside, label="convert_healpix_frame")
    nested = healpix.is_nested
    planck = model.brightness_conversion == BrightnessConversion.PLANCK
    frequencies = np.asarray(healpix.frequencies, dtype=np.float64)

    def _ring(arr: np.ndarray | None, channel: int) -> np.ndarray | None:
        if arr is None:
            return None
        row = np.asarray(arr[channel], dtype=np.float64)
        return np.asarray(hp.reorder(row, n2r=True)) if nested else row

    def _back(row: np.ndarray | None) -> np.ndarray | None:
        if row is None:
            return None
        return np.asarray(hp.reorder(row, r2n=True)) if nested else row

    def _rows():
        for channel, frequency in enumerate(frequencies):
            i_row = _ring(healpix.maps, channel)
            assert i_row is not None
            if planck:
                i_row = brightness_temp_to_flux_density(
                    i_row, float(frequency), pixel_solid_angle(nside), method="planck"
                )
            q_row = _ring(healpix.q_maps, channel)
            u_row = _ring(healpix.u_maps, channel)
            if (q_row is None) != (u_row is None):
                zeros = np.zeros_like(i_row)
                q_row = zeros if q_row is None else q_row
                u_row = zeros if u_row is None else u_row
            i_out, q_out, u_out, v_out = resample_stokes_to_frame(
                (i_row, q_row, u_row, _ring(healpix.v_maps, channel)),
                source_frame=source,
                target_frame=target,
                working_nside=working,
                nside_out=nside,
            )
            if planck:
                # The rows above are intensity times one constant area (the
                # map's own pixel), so rotating and averaging them act on
                # intensity; the same area converts them back.
                i_out = flux_density_to_brightness_temp(
                    i_out, float(frequency), pixel_solid_angle(nside), method="planck"
                )
            yield (_back(i_out), _back(q_out), _back(u_out), _back(v_out))

    converted = build_healpix_from_stokes_cube(
        stokes_rows=_rows(),
        nside=nside,
        frequencies=frequencies,
        coordinate_frame=target,
        precision=precision,
        ordering=healpix.ordering,
    )
    provenance = model.provenance
    if provenance.monopole_k is not None:
        first: np.ndarray = np.asarray(converted.maps[0], dtype=np.float64)
        provenance = provenance.replace(monopole_k=float(np.mean(first)))
    note = (
        f"frame converted {source}->{target} at working_nside={working} "
        "(astropy matrix; pixel rotation for I/V, spin-2 harmonic for Q/U)"
    )
    provenance = provenance.replace(
        notes=note if not provenance.notes else f"{provenance.notes}; {note}"
    )
    # A fresh model, not ``model.replace``: the converted payload is new data,
    # so an attached polarization identity of the input is not carried over
    # (``replace`` refuses that) and is issued again below.
    result = SkyModel(
        point=model.point,
        healpix=converted,
        reference_frequency=model.reference_frequency,
        model_name=model.model_name,
        brightness_conversion=model.brightness_conversion,
        polarization_brightness_conversion=model.polarization_brightness_conversion,
        coherent_brightness_conversion=model.coherent_brightness_conversion,
        provenance=provenance,
        precision=precision,
    )
    if not polarized:
        return result
    from ..containers._polarization_materialization import (
        complete_model_native_identity,
    )

    return complete_model_native_identity(
        result,
        source_profile="radiosim_ne_iau_v1",
        tangent_frame=TangentPolarizationFrame.canonical(target),
    )
