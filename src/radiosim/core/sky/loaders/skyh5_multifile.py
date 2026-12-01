"""Multi-file skyh5 loader.

Reads a set of single-frequency skyh5 files (each representing one channel
of the same simulation cube) and stacks them along the frequency axis into
a single :class:`SkyModel`.  Supports both ``component_type='healpix'`` and
``component_type='point'`` branches.

Point-source branch: populates ``PointSourceData.per_channel_flux`` (and
Q/U/V tables) for lossless per-channel storage; downstream consumers use
nearest-channel lookup instead of spectral-index extrapolation.

HEALPix branch: mirrors the behaviour of ``load_pyradiosky_file`` but
stacks multiple single-frequency files into one ``(n_files, npix)`` cube.

Spatial ``region`` filtering follows the file-loader client-side convention
(see :mod:`radiosim.core.sky.support.region_filter`).
"""

from __future__ import annotations

import glob as _glob
import logging
import os
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import astropy.units as u
import numpy as np

from ..containers.model import SkyModel
from ..registry import loader_registry
from ..support.allocation import allocate_cube, ensure_scratch_dir, finalize_cube
from ..support.brightness import (
    HEALPIX_STOKES_UNIT_KINDS,
    parse_brightness_unit,
    skyh5_stokes_slice_to_kelvin,
)
from ..support.frequencies import validate_observation_frequencies
from ..support.healpix_geometry import ordered_row
from ..support.healpy import lazy_healpy as hp
from ..support.point_builder import point_source_data_from_mapping
from ..support.point_frames import IcrsPointFrame, point_frame_to_icrs
from ..support.precision import get_sky_storage_dtype
from ..support.quantities import to_value
from ._healpix_builder import build_healpix_from_stokes_cube, extract_stokes_component

if TYPE_CHECKING:
    from radiosim.core.precision import PrecisionConfig

    from ..containers import SkyProvenance
    from ..operations.region import SkyRegion

logger = logging.getLogger(__name__)

# astropy creates its unit attributes (``u.Hz``, ``u.Jy``, ...) at import time,
# so a static type checker cannot see them. ``u.Unit(name)`` returns the same
# registered unit object (``u.Unit("Hz") is u.Hz``) with a declared type.
_HERTZ = u.Unit("Hz")
_JANSKY = u.Unit("Jy")
_RADIAN = u.Unit("rad")

_FREQ_DUPLICATE_TOL_HZ = 1.0


def _h5py() -> Any:
    """Import ``h5py`` on demand with a friendly error (optional dependency)."""
    try:
        import h5py
    except ImportError as exc:
        raise ImportError(
            "Reading skyh5 files requires the optional 'h5py' package. "
            "Install it with `pip install h5py`."
        ) from exc
    return h5py


def _pyradiosky_cls() -> Any:
    """Import ``pyradiosky.SkyModel`` on demand with a friendly error."""
    try:
        from pyradiosky import SkyModel as _cls
    except ImportError as exc:
        raise ImportError(
            "Reading skyh5 multi-file sets requires the optional 'pyradiosky' "
            "package. Install it with `pip install pyradiosky`."
        ) from exc
    return _cls


def _decode_bytes(value: Any) -> Any:
    """Decode numpy/HDF5 bytes scalars to ``str`` when applicable."""
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.ndarray) and value.dtype.kind == "S":
        return value.astype(str)
    return value


def _read_header_frequency_hz(dataset: Any, *, filename: str) -> np.ndarray:
    """Read a skyh5 header frequency dataset and express it in hertz.

    pyradiosky writes ``freq_array`` as a ``Quantity`` in whatever unit the
    writer used and records that unit in the dataset's ``unit`` attribute.
    The stored number is meaningless without it, so this mirrors pyradiosky's
    own reader: a missing attribute, an unparseable unit, or a unit that is
    not convertible to hertz is rejected rather than assumed to be hertz.
    The conversion goes through ``Quantity.to_value(u.Hz)`` exactly as
    ``load_pyradiosky_file`` does, so both loaders give identical bytes.
    """
    name = dataset.name
    if "unit" not in dataset.attrs:
        raise ValueError(
            f"load_skyh5_multifile: {filename!r} {name} has no 'unit' "
            "attribute. skyh5 stores frequencies as a quantity in the unit "
            "they were written in, so the number cannot be read without it "
            "(pyradiosky rejects such a file too). Rewrite the file with a "
            "frequency unit."
        )
    raw_unit = str(_decode_bytes(dataset.attrs["unit"]))
    try:
        unit = u.Unit(raw_unit)
    except ValueError as exc:
        raise ValueError(
            f"load_skyh5_multifile: {filename!r} {name} unit {raw_unit!r} "
            "is not a recognised astropy unit."
        ) from exc
    values = np.asarray(dataset[()], dtype=np.float64)
    try:
        return np.asarray(to_value(values * unit, _HERTZ), dtype=np.float64)
    except u.UnitConversionError as exc:
        raise ValueError(
            f"load_skyh5_multifile: {filename!r} {name} unit {raw_unit!r} "
            "is not convertible to Hz."
        ) from exc


def _read_header(filename: str) -> dict[str, Any]:
    """Peek at a skyh5 file's Header group without a full pyradiosky read."""
    info: dict[str, Any] = {"filename": filename}
    with _h5py().File(filename, "r") as f:
        header = f["Header"]
        info["component_type"] = _decode_bytes(header["component_type"][()])
        spectral_type = _decode_bytes(header["spectral_type"][()])
        info["spectral_type"] = spectral_type
        # Before any frequency is read: pyradiosky writes no ``freq_array`` for
        # a 'flat' or 'spectral_index' sky, which has no sampled channel.
        if spectral_type not in ("full", "subband"):
            raise ValueError(
                f"load_skyh5_multifile: {filename!r} has spectral_type "
                f"{spectral_type!r}; spectral_type must be 'full' or 'subband'. "
                "'flat'/'spectral_index' files describe a model not a sampled "
                "channel."
            )
        info["Nfreqs"] = int(header["Nfreqs"][()])
        info["Ncomponents"] = int(header["Ncomponents"][()])
        if "freq_array" not in header:
            raise ValueError(
                f"load_skyh5_multifile: {filename!r} has no Header/freq_array, "
                f"which a spectral_type {spectral_type!r} file must store. The "
                "file is incomplete; rewrite it with its channel frequency."
            )
        info["freq_array"] = _read_header_frequency_hz(
            header["freq_array"], filename=filename
        )
        if info["component_type"] == "healpix":
            info["nside"] = int(header["nside"][()])
            info["hpx_order"] = _decode_bytes(header["hpx_order"][()]).lower()
            raw_inds = np.asarray(header["hpx_inds"][()])
            if raw_inds.dtype.kind not in "iu":
                raise ValueError(
                    f"load_skyh5_multifile: {filename!r} Header/hpx_inds has "
                    f"dtype {raw_inds.dtype}; HEALPix pixel indices must be "
                    "integers."
                )
            info["hpx_inds"] = raw_inds.astype(np.int64, copy=False)
            if "hpx_frame" in header:
                frame = _decode_bytes(header["hpx_frame/frame"][()])
                info["coordinate_frame"] = str(frame).lower()
            else:
                info["coordinate_frame"] = "icrs"
        stokes = f["Data/stokes"]
        info["stokes_shape"] = tuple(stokes.shape)
        info["stokes_unit"] = _decode_bytes(stokes.attrs.get("unit", ""))
    return info


def _resolve_file_list(
    file_glob: str | None,
    filenames: list[str] | None,
) -> list[str]:
    """Expand ``file_glob`` or validate ``filenames``; return a concrete list."""
    if (file_glob is None) == (filenames is None):
        raise ValueError(
            "load_skyh5_multifile: specify exactly one of `file_glob` or `filenames`."
        )
    if file_glob is not None:
        matches = sorted(_glob.glob(file_glob))
        if not matches:
            raise ValueError(
                f"load_skyh5_multifile: file_glob {file_glob!r} matched no files."
            )
        return matches
    assert filenames is not None
    if len(filenames) == 0:
        raise ValueError("load_skyh5_multifile: filenames list is empty.")
    for fn in filenames:
        if not os.path.exists(fn):
            raise FileNotFoundError(f"Sky model file not found: {fn}")
    return list(filenames)


def _validate_shared_metadata(headers: list[dict[str, Any]]) -> dict[str, Any]:
    """Cross-file invariants; returns the shared metadata for the whole set."""
    ref = headers[0]
    for h in headers[1:]:
        if h["component_type"] != ref["component_type"]:
            raise ValueError(
                "load_skyh5_multifile: mixed component_type across files "
                f"({ref['filename']}={ref['component_type']!r}, "
                f"{h['filename']}={h['component_type']!r})."
            )
        if h["spectral_type"] != ref["spectral_type"]:
            raise ValueError(
                "load_skyh5_multifile: mixed spectral_type across files "
                f"({ref['filename']}={ref['spectral_type']!r}, "
                f"{h['filename']}={h['spectral_type']!r})."
            )
        if h["Nfreqs"] != 1:
            raise ValueError(
                "load_skyh5_multifile: each file must hold exactly one "
                f"frequency (Nfreqs=1); {h['filename']} has Nfreqs="
                f"{h['Nfreqs']}. For multi-channel files, use the "
                "`pyradiosky_file` loader."
            )
        if h["stokes_shape"][0] != ref["stokes_shape"][0]:
            raise ValueError(
                "load_skyh5_multifile: inconsistent Stokes axis length "
                f"({ref['filename']} has {ref['stokes_shape'][0]}, "
                f"{h['filename']} has {h['stokes_shape'][0]})."
            )
    if ref["Nfreqs"] != 1:
        raise ValueError(
            "load_skyh5_multifile: each file must hold exactly one "
            f"frequency; {ref['filename']} has Nfreqs={ref['Nfreqs']}."
        )
    return ref


def _sort_and_validate_frequencies(headers: list[dict[str, Any]]) -> list[int]:
    """Return indices into ``headers`` that produce strictly ascending freqs."""
    freqs = np.array([h["freq_array"][0] for h in headers], dtype=np.float64)
    order = np.argsort(freqs)
    sorted_freqs = freqs[order]
    if sorted_freqs.size > 1:
        gaps = np.diff(sorted_freqs)
        if np.any(gaps <= _FREQ_DUPLICATE_TOL_HZ):
            dup_pairs = [
                (headers[order[i]]["filename"], headers[order[i + 1]]["filename"])
                for i, g in enumerate(gaps)
                if g <= _FREQ_DUPLICATE_TOL_HZ
            ]
            raise ValueError(
                "load_skyh5_multifile: duplicate or near-duplicate frequencies "
                f"(<{_FREQ_DUPLICATE_TOL_HZ} Hz apart): {dup_pairs}."
            )
    return [int(i) for i in order]


def _resolve_expected_frequency_grid(
    frequencies: Sequence[float] | np.ndarray | None,
) -> np.ndarray | None:
    """Resolve the caller-supplied cross-check frequency grid.

    The multi-file loader never resamples: an explicit array is only used to
    assert that the file-derived channel grid matches. When it is omitted the
    file grid is authoritative.
    """
    if frequencies is None:
        return None
    return validate_observation_frequencies(
        frequencies,
        label="load_skyh5_multifile frequencies",
    )


def _maybe_cross_check_frequencies(
    sorted_freqs: np.ndarray,
    frequencies: np.ndarray | None,
) -> None:
    if frequencies is None:
        return
    requested = np.asarray(frequencies, dtype=np.float64)
    if requested.shape != sorted_freqs.shape or not np.allclose(
        requested, sorted_freqs, atol=_FREQ_DUPLICATE_TOL_HZ
    ):
        raise ValueError(
            "load_skyh5_multifile: requested `frequencies` do not match the "
            "file-derived channel grid within 1 Hz. Omit the argument to use "
            "the file grid, or align it exactly."
        )


@loader_registry.register_loader(
    "skyh5_multifile",
    representations=("point_sources", "healpix_map"),
    config_section="skyh5_multifile",
    use_flag="use_skyh5_multifile",
    category="file",
    requires_file=True,
    network_services=(),
    aliases=["pyradiosky_multifile"],
    config_fields=[
        "file_glob",
        "filenames",
        "brightness_conversion",
        "reference_frequency_hz",
    ],
)
def load_skyh5_multifile(
    file_glob: str | None = None,
    filenames: list[str] | None = None,
    brightness_conversion: str = "rayleigh-jeans",
    reference_frequency_hz: float | None = None,
    *,
    precision: PrecisionConfig,
    frequencies: Sequence[float] | np.ndarray | None = None,
    region: SkyRegion | None = None,
    memmap_path: str | None = None,
    provenance: SkyProvenance | None = None,
) -> SkyModel:
    """Load and stack a set of single-frequency skyh5 files along frequency.

    Each input file must hold exactly one frequency channel
    (``Nfreqs==1``) of the same underlying sky cube.  The loader branches
    on ``component_type``: HEALPix inputs become one ``HealpixData``
    cube of shape ``(n_files, n_stored_pix)``; point-source inputs
    become a ``PointSourceData`` carrying a lossless per-channel flux
    table.

    Parameters
    ----------
    file_glob : str, optional
        Glob pattern matching the input files (mutually exclusive with
        ``filenames``).
    filenames : list[str], optional
        Explicit list of file paths (mutually exclusive with
        ``file_glob``).
    brightness_conversion : str, default ``"rayleigh-jeans"``
        Brightness conversion for HEALPix data (matching the sibling
        loaders). Forced to ``"rayleigh-jeans"`` when polarization is
        present.
    reference_frequency_hz : float, optional
        Observation frequency to use as the reference channel for
        ``PointSourceData.flux`` / ``ref_freq``.  Defaults to the lowest
        channel frequency.
    frequencies : np.ndarray, optional
        Explicit observation-frequency grid (Hz). When given, it is
        cross-checked against the file-derived channel grid (must match
        within 1 Hz); it does not resample the data.

    Point-source files may store their coordinates in any astropy frame
    (all files the same). Positions are converted to ICRS and Q/U rotated
    into the ICRS tangent basis exactly as :func:`load_pyradiosky_file`
    does, before the region filter is applied.

    Returns
    -------
    SkyModel

    Raises
    ------
    ValueError
        If the cross-file invariants are violated (mixed component_type,
        mixed nside/frame/hpx_order/hpx_inds, mismatched source list,
        duplicate frequencies, etc.), if a file's ``spectral_type`` is not
        ``'full'`` or ``'subband'``, or if its ``Header/freq_array`` is
        missing, has no ``unit`` attribute or has a unit not convertible to
        Hz. The channel frequency is read in its stored unit and converted
        to Hz.
        Also raised when a HEALPix file's ``Header/hpx_inds`` is not a 1-D,
        non-empty integer array of distinct pixels in ``[0, npix)`` (so a
        full-length array must be a permutation), or when its length differs
        from the ``Data/stokes`` component count. Every stored row is placed
        at the pixel its ``hpx_inds`` entry names, whatever their order.
    UnsupportedPointFrameError
        A ``ValueError`` subclass, naming the file and its frame, if a point
        file's frame cannot be transformed to ICRS (or is time-dependent and
        stores no ``obstime``), or if a file has nonzero Q/U in a frame
        without an exact tangent-basis rotation.
    FileNotFoundError
        If any explicit filename does not exist.
    """
    paths = _resolve_file_list(file_glob, filenames)
    headers = [_read_header(p) for p in paths]
    shared = _validate_shared_metadata(headers)
    order = _sort_and_validate_frequencies(headers)
    sorted_headers = [headers[i] for i in order]
    sorted_paths = [paths[i] for i in order]
    sorted_freqs = np.array(
        [h["freq_array"][0] for h in sorted_headers], dtype=np.float64
    )
    expected_grid = _resolve_expected_frequency_grid(frequencies)
    _maybe_cross_check_frequencies(sorted_freqs, expected_grid)

    component_type = shared["component_type"]
    n_stokes_avail = int(shared["stokes_shape"][0])
    if component_type == "healpix":
        return _load_healpix_branch(
            sorted_paths=sorted_paths,
            sorted_headers=sorted_headers,
            sorted_freqs=sorted_freqs,
            n_stokes_avail=n_stokes_avail,
            brightness_conversion=brightness_conversion,
            precision=precision,
            region=region,
            memmap_path=memmap_path,
            provenance=provenance,
        )
    if component_type == "point":
        return _load_point_branch(
            sorted_paths=sorted_paths,
            sorted_freqs=sorted_freqs,
            n_stokes_avail=n_stokes_avail,
            reference_frequency_hz=reference_frequency_hz,
            precision=precision,
            region=region,
            memmap_path=memmap_path,
            provenance=provenance,
        )
    raise ValueError(
        f"load_skyh5_multifile: unsupported component_type={component_type!r}. "
        "Only 'healpix' and 'point' are supported."
    )


def _validate_hpx_inds(
    hpx_inds: np.ndarray,
    *,
    nside: int,
    hpx_order: str,
    filename: str,
) -> None:
    """Reject a stored ``hpx_inds`` that cannot place every row on one pixel.

    Every stored Stokes row is placed at the pixel its ``hpx_inds`` entry
    names, so the array must be 1-D, non-empty, inside ``[0, npix)`` in the
    file's own ``hpx_order`` and free of duplicates. A full-length array that
    passes these checks is therefore a permutation of ``arange(npix)``. An
    array that fails is rejected rather than loaded: a duplicate or
    out-of-range entry would silently drop, overwrite or wrap a pixel.
    """
    npix = hp.nside2npix(nside)
    where = f"load_skyh5_multifile: {filename!r} Header/hpx_inds"
    if hpx_inds.ndim != 1:
        raise ValueError(f"{where} must be 1-D; got shape {hpx_inds.shape}.")
    if hpx_inds.size == 0:
        raise ValueError(f"{where} is empty; the file stores no HEALPix pixels.")
    lo, hi = int(hpx_inds.min()), int(hpx_inds.max())
    if lo < 0 or hi >= npix:
        raise ValueError(
            f"{where} must lie within [0, {npix}) for nside={nside} "
            f"({hpx_order}); got range [{lo}, {hi}]."
        )
    unique = np.unique(hpx_inds)
    if unique.size != hpx_inds.size:
        values, counts = np.unique(hpx_inds, return_counts=True)
        repeated = values[counts > 1]
        shown = ", ".join(str(int(v)) for v in repeated[:5])
        more = "" if repeated.size <= 5 else f" and {repeated.size - 5} more"
        kind = (
            "is full-length but not a permutation of the pixel grid"
            if hpx_inds.size >= npix
            else "has duplicate pixels"
        )
        raise ValueError(
            f"{where} {kind}: {hpx_inds.size} entries name {unique.size} "
            f"distinct pixels of {npix} (repeated: {shown}{more})."
        )


def _load_healpix_branch(
    *,
    sorted_paths: list[str],
    sorted_headers: list[dict[str, Any]],
    sorted_freqs: np.ndarray,
    n_stokes_avail: int,
    brightness_conversion: str,
    precision: PrecisionConfig,
    region: SkyRegion | None,
    memmap_path: str | None,
    provenance: SkyProvenance | None,
) -> SkyModel:
    ref = sorted_headers[0]
    nside = int(ref["nside"])
    npix = hp.nside2npix(nside)
    hpx_order = ref["hpx_order"]
    coordinate_frame = ref["coordinate_frame"]
    hpx_inds_ref = np.asarray(ref["hpx_inds"], dtype=np.int64)
    _validate_hpx_inds(
        hpx_inds_ref, nside=nside, hpx_order=hpx_order, filename=ref["filename"]
    )

    for h in sorted_headers[1:]:
        if int(h["nside"]) != nside:
            raise ValueError(
                "load_skyh5_multifile: mismatched nside "
                f"({ref['filename']}={nside}, {h['filename']}={h['nside']})."
            )
        if h["hpx_order"] != hpx_order:
            raise ValueError(
                "load_skyh5_multifile: mismatched hpx_order "
                f"({ref['filename']}={hpx_order!r}, "
                f"{h['filename']}={h['hpx_order']!r})."
            )
        if h["coordinate_frame"] != coordinate_frame:
            raise ValueError(
                "load_skyh5_multifile: mismatched coordinate_frame "
                f"({ref['filename']}={coordinate_frame!r}, "
                f"{h['filename']}={h['coordinate_frame']!r})."
            )
        if not np.array_equal(h["hpx_inds"], hpx_inds_ref):
            raise ValueError(
                "load_skyh5_multifile: hpx_inds differ between "
                f"{ref['filename']} and {h['filename']}. All HEALPix files "
                "must share the same pixel index array."
            )

    # Reject an undeclared or unsupported Stokes unit in any file before
    # reading data; the per-file conversion below re-parses the same string.
    # Each file must also store exactly one Stokes row per hpx_inds entry,
    # because row j is placed at pixel hpx_inds[j].
    for h in sorted_headers:
        if h["stokes_shape"][-1] != hpx_inds_ref.size:
            raise ValueError(
                f"load_skyh5_multifile: {h['filename']!r} Data/stokes holds "
                f"{h['stokes_shape'][-1]} components but Header/hpx_inds has "
                f"{hpx_inds_ref.size} entries; they must match one to one."
            )
        parse_brightness_unit(
            h["stokes_unit"],
            allowed=HEALPIX_STOKES_UNIT_KINDS,
            source=f"skyh5_multifile: {h['filename']!r} Data/stokes unit",
        )

    is_sparse = hpx_inds_ref.size < npix
    is_nested = hpx_order == "nested"
    has_pol = n_stokes_avail >= 3
    has_v = n_stokes_avail >= 4

    if has_pol and brightness_conversion != "rayleigh-jeans":
        logger.info(
            "load_skyh5_multifile: forcing rayleigh-jeans conversion for "
            "polarized HEALPix data."
        )
        brightness_conversion = "rayleigh-jeans"

    # Stored Stokes rows are in file order: row j belongs at pixel
    # ``hpx_inds_ref[j]`` (in the file's ``hpx_order``). ``ring_pix[j]`` is the
    # same pixel in RING order, the ordering this loader always emits.
    ring_pix = hp.nest2ring(nside, hpx_inds_ref) if is_nested else hpx_inds_ref.copy()
    is_arange = not is_sparse and np.array_equal(
        hpx_inds_ref, np.arange(npix, dtype=np.int64)
    )

    # Three ways to place the rows, all honouring ``hpx_inds``:
    # * sparse, or any region: the cube builder is handed ``ring_pix`` and
    #   selects and records the pixels itself (rows stay in file order);
    # * full sky in arange order, no region: the row already is the dense map
    #   (RING passes through, NEST is reordered to RING), unchanged fast path;
    # * full sky permuted, no region: each row is scattered by ``ring_pix``
    #   into a dense RING map, so the builder receives an ordered dense map.
    builder_hpx_inds: np.ndarray | None = (
        ring_pix if is_sparse or region is not None else None
    )
    scatter_pix: np.ndarray | None = (
        ring_pix if builder_hpx_inds is None and not is_arange else None
    )

    def _ring_ordered_row(row: np.ndarray) -> np.ndarray:
        return ordered_row(
            row,
            builder_handles_scatter=builder_hpx_inds is not None,
            pix=scatter_pix,
            npix=npix,
            is_nested=is_nested,
        )

    def _iter_stokes_rows():
        for fi, path in enumerate(sorted_paths):
            with _h5py().File(path, "r") as f:
                stokes = f["Data/stokes"]
                unit = _decode_bytes(stokes.attrs.get("unit", ""))
                stokes_slice = np.asarray(stokes[:, 0, :], dtype=np.float64)
            stokes_slice = skyh5_stokes_slice_to_kelvin(
                stokes_slice,
                unit=unit,
                freq_hz=float(sorted_freqs[fi]),
                source=f"skyh5_multifile: {path!r} Data/stokes unit",
            )

            i_row = extract_stokes_component(stokes_slice, "I", n_stokes_avail)
            if i_row is None:
                raise ValueError(
                    "load_skyh5_multifile: HEALPix data is missing Stokes I."
                )
            q_row = (
                extract_stokes_component(stokes_slice, "Q", n_stokes_avail)
                if has_pol
                else None
            )
            u_row = (
                extract_stokes_component(stokes_slice, "U", n_stokes_avail)
                if has_pol
                else None
            )
            v_row = (
                extract_stokes_component(stokes_slice, "V", n_stokes_avail)
                if has_v
                else None
            )
            yield (
                _ring_ordered_row(i_row),
                _ring_ordered_row(q_row) if q_row is not None else None,
                _ring_ordered_row(u_row) if u_row is not None else None,
                _ring_ordered_row(v_row) if v_row is not None else None,
            )

    healpix = build_healpix_from_stokes_cube(
        stokes_rows=_iter_stokes_rows(),
        nside=nside,
        frequencies=sorted_freqs,
        coordinate_frame=coordinate_frame,
        hpx_inds=builder_hpx_inds,
        region=region,
        precision=precision,
        memmap_path=memmap_path,
    )

    stokes_label = "I" + ("QU" if has_pol else "") + ("V" if has_v else "")
    model_name = "skyh5_multifile:" + os.path.basename(
        os.path.dirname(sorted_paths[0]) or sorted_paths[0]
    )
    logger.info(
        "load_skyh5_multifile: HEALPix cube %d freq x %d pix, stokes=%s",
        len(sorted_paths),
        healpix.n_pixels,
        stokes_label,
    )

    sky = SkyModel(
        healpix=healpix,
        model_name=model_name,
        brightness_conversion=brightness_conversion,
        precision=precision,
    )
    if provenance is not None:
        sky = sky.replace(provenance=provenance)
    return sky


@dataclass
class _PointChannelCubes:
    """Per-channel Stokes cubes plus the shared source geometry.

    ``flux``/``q``/``u``/``v`` are ``(n_freq, n_components)`` arrays (Q/U/V
    are ``None`` when the inputs carry no polarization). ``ra_rad`` /
    ``dec_rad`` / ``source_name`` describe the (shared) source list.
    """

    ra_rad: np.ndarray
    dec_rad: np.ndarray
    source_name: np.ndarray | None
    flux: np.ndarray
    q: np.ndarray | None
    u: np.ndarray | None
    v: np.ndarray | None


def _read_point_geometry(
    ref_psky: Any, filename: str
) -> tuple[IcrsPointFrame, np.ndarray | None]:
    """Convert the first file's shared source list to ICRS; return its names.

    The file may store any frame: see
    :func:`~radiosim.core.sky.support.point_frames.point_frame_to_icrs`.
    """
    icrs_frame = point_frame_to_icrs(ref_psky.skycoord, filename=filename)
    source_name = (
        np.asarray(ref_psky.name)
        if getattr(ref_psky, "name", None) is not None
        else None
    )
    return icrs_frame, source_name


def _file_frame_lon_lat(psky: Any) -> tuple[np.ndarray, np.ndarray]:
    """Return a point file's longitude and latitude in its own frame (rad)."""
    from astropy.coordinates import UnitSphericalRepresentation

    spherical = psky.skycoord.frame.represent_as(UnitSphericalRepresentation)
    return (
        np.array(spherical.lon.to_value(_RADIAN), dtype=np.float64),
        np.array(spherical.lat.to_value(_RADIAN), dtype=np.float64),
    )


def _read_point_channel_cubes(
    *,
    sorted_paths: list[str],
    n_stokes_avail: int,
    precision: PrecisionConfig,
    memmap_path: str | None,
) -> _PointChannelCubes:
    """Read every channel file into per-frequency Stokes cubes.

    Validates that all files share the same source list (Ncomponents, and
    the same coordinate frame and coordinates) and stacks the per-channel
    Stokes tables along the freq axis. Positions are converted to ICRS once,
    from the first file, and each file's Q/U are rotated into the ICRS
    tangent basis in float64 before the storage cast.
    """
    ref_psky = _pyradiosky_cls()()
    ref_psky.read(sorted_paths[0])
    n_components = int(ref_psky.Ncomponents)
    ref_frame = ref_psky.skycoord.frame
    ref_lon, ref_lat = _file_frame_lon_lat(ref_psky)
    icrs_frame, source_name = _read_point_geometry(ref_psky, sorted_paths[0])

    has_pol = n_stokes_avail >= 3
    has_v = n_stokes_avail >= 4

    flux_dt = get_sky_storage_dtype(precision, "flux")
    n_freq = len(sorted_paths)

    scratch = ensure_scratch_dir(memmap_path) if memmap_path is not None else None
    pc_flux = allocate_cube((n_freq, n_components), flux_dt, scratch, "pc_flux")
    pc_q = (
        allocate_cube((n_freq, n_components), flux_dt, scratch, "pc_q")
        if has_pol
        else None
    )
    pc_u = (
        allocate_cube((n_freq, n_components), flux_dt, scratch, "pc_u")
        if has_pol
        else None
    )
    pc_v = (
        allocate_cube((n_freq, n_components), flux_dt, scratch, "pc_v")
        if has_v
        else None
    )

    # First file already loaded as ref_psky; iterate for consistency.
    for fi, path in enumerate(sorted_paths):
        psky = ref_psky if fi == 0 else _pyradiosky_cls()()
        if fi != 0:
            psky.read(path)
        if int(psky.Ncomponents) != n_components:
            raise ValueError(
                "load_skyh5_multifile: Ncomponents differs between "
                f"{sorted_paths[0]} ({n_components}) and {path} "
                f"({int(psky.Ncomponents)})."
            )
        if not psky.skycoord.frame.is_equivalent_frame(ref_frame):
            raise ValueError(
                "load_skyh5_multifile: mismatched point-source coordinate "
                f"frame ({sorted_paths[0]}={icrs_frame.frame_label!r}, "
                f"{path}={psky.skycoord.frame.name!r}). All point-source files "
                "must share the same source list."
            )
        lon_f, lat_f = _file_frame_lon_lat(psky)
        if not np.allclose(lon_f, ref_lon, atol=1e-9) or not np.allclose(
            lat_f, ref_lat, atol=1e-9
        ):
            raise ValueError(
                "load_skyh5_multifile: source RA/Dec differ between "
                f"{sorted_paths[0]} and {path}. All point-source files must "
                "share the same source list."
            )
        stokes_arr = np.asarray(
            to_value(psky.stokes, _JANSKY), dtype=np.float64
        )  # (n_stokes, 1, N)
        pc_flux[fi] = stokes_arr[0, 0, :].astype(flux_dt)
        if pc_q is not None and pc_u is not None:
            q_icrs, u_icrs = icrs_frame.linear_polarization_to_icrs(
                stokes_arr[1, 0, :], stokes_arr[2, 0, :], filename=path
            )
            pc_q[fi] = q_icrs.astype(flux_dt)
            pc_u[fi] = u_icrs.astype(flux_dt)
        if pc_v is not None:
            pc_v[fi] = stokes_arr[3, 0, :].astype(flux_dt)

    pc_flux = finalize_cube(pc_flux, scratch, "pc_flux")
    if pc_q is not None:
        pc_q = finalize_cube(pc_q, scratch, "pc_q")
    if pc_u is not None:
        pc_u = finalize_cube(pc_u, scratch, "pc_u")
    if pc_v is not None:
        pc_v = finalize_cube(pc_v, scratch, "pc_v")

    return _PointChannelCubes(
        ra_rad=icrs_frame.ra_rad,
        dec_rad=icrs_frame.dec_rad,
        source_name=source_name,
        flux=pc_flux,
        q=pc_q,
        u=pc_u,
        v=pc_v,
    )


def _select_reference_channel(
    sorted_freqs: np.ndarray,
    reference_frequency_hz: float | None,
) -> tuple[int, float]:
    """Return the (index, frequency) of the reference channel."""
    if reference_frequency_hz is None:
        ref_idx = 0
    else:
        ref_idx = int(np.argmin(np.abs(sorted_freqs - float(reference_frequency_hz))))
    return ref_idx, float(sorted_freqs[ref_idx])


def _point_region_mask(
    cubes: _PointChannelCubes,
    region: SkyRegion | None,
) -> np.ndarray:
    """Boolean keep-mask over sources for an optional spatial region."""
    if region is not None:
        return np.asarray(region.contains(cubes.ra_rad, cubes.dec_rad), dtype=bool)
    return np.ones(cubes.ra_rad.shape[0], dtype=bool)


def _assemble_point_sky(
    *,
    cubes: _PointChannelCubes,
    sorted_freqs: np.ndarray,
    ref_idx: int,
    ref_freq_hz: float,
    mask: np.ndarray,
    sorted_paths: list[str],
    precision: PrecisionConfig,
    provenance: SkyProvenance | None,
) -> SkyModel:
    """Mask the cubes and build the final point-source :class:`SkyModel`."""
    from ..containers import PointSpectrum

    flux_dt = get_sky_storage_dtype(precision, "flux")
    src_dt = get_sky_storage_dtype(precision, "source_positions")
    si_dt = get_sky_storage_dtype(precision, "spectral_index")
    n_components = cubes.ra_rad.shape[0]

    def _ref_row(cube: np.ndarray | None) -> np.ndarray:
        if cube is not None:
            return np.asarray(cube[ref_idx], dtype=flux_dt)
        return np.zeros(n_components, dtype=flux_dt)

    flux_ref = _ref_row(cubes.flux)
    q_ref = _ref_row(cubes.q)
    u_ref = _ref_row(cubes.u)
    v_ref = _ref_row(cubes.v)

    def _masked_cube(cube: np.ndarray | None) -> np.ndarray | None:
        if cube is None:
            return None
        return np.ascontiguousarray(np.asarray(cube)[:, mask])

    ra_rad = cubes.ra_rad[mask].astype(src_dt, copy=False)
    dec_rad = cubes.dec_rad[mask].astype(src_dt, copy=False)
    source_name = cubes.source_name[mask] if cubes.source_name is not None else None
    n_kept = int(mask.sum())

    model_name = "skyh5_multifile:" + os.path.basename(
        os.path.dirname(sorted_paths[0]) or sorted_paths[0]
    )
    logger.info(
        "load_skyh5_multifile: point cube %d freq x %d sources",
        len(sorted_paths),
        n_kept,
    )

    sky = SkyModel(
        point=point_source_data_from_mapping(
            {
                "ra_rad": ra_rad,
                "dec_rad": dec_rad,
                "flux": flux_ref[mask],
                "spectral_index": np.zeros(n_kept, dtype=si_dt),
                "stokes_q": q_ref[mask],
                "stokes_u": u_ref[mask],
                "stokes_v": v_ref[mask],
                "ref_freq": np.full(n_kept, ref_freq_hz, dtype=flux_dt),
                "source_name": source_name,
                "spectrum": PointSpectrum(
                    flux=_masked_cube(cubes.flux),
                    frequencies=sorted_freqs.astype(np.float64),
                    stokes_q=_masked_cube(cubes.q),
                    stokes_u=_masked_cube(cubes.u),
                    stokes_v=_masked_cube(cubes.v),
                ),
            },
            precision=precision,
        ),
        model_name=model_name,
        reference_frequency=ref_freq_hz,
        precision=precision,
    )
    if provenance is not None:
        sky = sky.replace(provenance=provenance)
    return sky


def _load_point_branch(
    *,
    sorted_paths: list[str],
    sorted_freqs: np.ndarray,
    n_stokes_avail: int,
    reference_frequency_hz: float | None,
    precision: PrecisionConfig,
    region: SkyRegion | None,
    memmap_path: str | None,
    provenance: SkyProvenance | None,
) -> SkyModel:
    cubes = _read_point_channel_cubes(
        sorted_paths=sorted_paths,
        n_stokes_avail=n_stokes_avail,
        precision=precision,
        memmap_path=memmap_path,
    )
    ref_idx, ref_freq_hz = _select_reference_channel(
        sorted_freqs, reference_frequency_hz
    )
    mask = _point_region_mask(cubes, region)
    return _assemble_point_sky(
        cubes=cubes,
        sorted_freqs=sorted_freqs,
        ref_idx=ref_idx,
        ref_freq_hz=ref_freq_hz,
        mask=mask,
        sorted_paths=sorted_paths,
        precision=precision,
        provenance=provenance,
    )
