"""Multi-file skyh5 loader.

Reads a set of single-frequency skyh5 files (each representing one channel
of the same simulation cube) and stacks them along the frequency axis into
a single :class:`SkyModel`.  Supports both ``component_type='healpix'`` and
``component_type='point'`` branches.

Point-source branch: populates ``PointSourceData.per_channel_flux`` (and
Q/U/V tables) for lossless per-channel storage; downstream consumers read
the channel that is each observation frequency (owner decision D10).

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
from importlib import import_module
from typing import TYPE_CHECKING, Any

import numpy as np

from ..containers._shared import validate_frequency_axis
from ..containers.model import SkyModel
from ..operations.frequency_grid import place_on_observation_grid
from ..registry import loader_registry
from ..support.allocation import allocate_cube, ensure_scratch_dir, finalize_cube
from ..support.brightness import (
    HEALPIX_STOKES_UNIT_KINDS,
    parse_brightness_unit,
    skyh5_stokes_slice_to_kelvin,
)
from ..support.frequencies import (
    CHANNEL_MATCH_TOLERANCE_HZ,
    FREQUENCY_MATCH_TOLERANCE_HZ,
    coincident_channels,
    match_channel_index,
    match_channel_indices,
    validate_observation_frequencies,
)
from ..support.healpix_geometry import (
    ordered_row,
    require_integer_hpx_inds,
    require_one_row_per_hpx_ind,
    validate_hpx_inds,
)
from ..support.healpy import lazy_healpy as hp
from ..support.point_builder import point_source_data_from_mapping
from ..support.point_frames import IcrsPointFrame, frame_label, point_frame_to_icrs
from ..support.precision import get_sky_storage_dtype
from ._healpix_builder import build_healpix_from_stokes_cube, extract_stokes_component
from ._skyh5 import (
    fallback_spectral_index,
    open_skyh5,
    point_stokes_to_jansky,
    read_frequency_hz,
    read_healpix_frame,
    read_hpx_order,
    read_integer,
    read_nside,
    read_text,
    read_with_pyradiosky,
    require_dataset,
    require_stated_frame,
    skyh5_healpix_unit,
)
from ._skyh5_conventions import NATIVE_MATERIALIZATION_ATTRIBUTE, read_skyh5_conventions
from ._skyh5_laws import (
    FileTemperatureLaw,
    apply_file_laws,
    nonzero_polarization,
    refuse_law_on_rayleigh_jeans_file,
    resolve_file_law,
)

if TYPE_CHECKING:
    from radiosim.core.precision import PrecisionConfig

    from ..containers import SkyProvenance
    from ..operations.region import SkyRegion

logger = logging.getLogger(__name__)

# astropy ships no type stubs: its units module enters as ``Any`` here.
u: Any = import_module("astropy.units")

# astropy creates its unit attributes (``u.Hz``, ``u.Jy``, ...) at import time,
# so a static type checker cannot see them. ``u.Unit(name)`` returns the same
# registered unit object (``u.Unit("rad") is u.rad``) with a declared type.
_RADIAN = u.Unit("rad")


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


def _source(filename: str) -> str:
    """The loader and file, which start every error about a file."""
    return f"load_skyh5_multifile: {filename!r}"


def _read_header(filename: str) -> dict[str, Any]:
    """Peek at a skyh5 file's Header group without a full pyradiosky read."""
    source = _source(filename)
    info: dict[str, Any] = {"filename": filename}
    with open_skyh5(filename, source=source) as handle:
        info["conventions"] = read_skyh5_conventions(handle, source=source)
        info["native"] = NATIVE_MATERIALIZATION_ATTRIBUTE in handle.attrs

        def required(name: str, needed_by: str = "a skyh5 file") -> Any:
            return require_dataset(handle, name, source=source, needed_by=needed_by)

        component_type = read_text(
            required("Header/component_type"),
            name="Header/component_type",
            source=source,
        )
        info["component_type"] = component_type
        spectral_type = read_text(
            required("Header/spectral_type"), name="Header/spectral_type", source=source
        )
        info["spectral_type"] = spectral_type
        # Before any frequency is read: a 'spectral_index' sky has no sampled
        # channel and pyradiosky writes no ``freq_array`` for it; for a 'flat'
        # sky it writes one only when the sky was given one.
        if spectral_type not in ("full", "subband"):
            raise ValueError(
                f"{source} has spectral_type "
                f"{spectral_type!r}; spectral_type must be 'full' or 'subband'. "
                "'flat'/'spectral_index' files describe a model not a sampled "
                "channel."
            )
        for name in ("Nfreqs", "Ncomponents"):
            info[name] = read_integer(
                required(f"Header/{name}"), name=f"Header/{name}", source=source
            )
        info["freq_array"] = read_frequency_hz(
            required("Header/freq_array", f"a spectral_type {spectral_type!r} file"),
            name="Header/freq_array",
            source=source,
        )
        stokes = required("Data/stokes")
        info["stokes_shape"] = tuple(stokes.shape)
        require_stated_frame(handle, source=source)
        if component_type == "healpix":
            info["nside"] = read_nside(handle, source=source)
            info["hpx_order"] = read_hpx_order(handle, source=source)
            raw_inds = np.asarray(
                required("Header/hpx_inds", "a HEALPix skyh5 file")[()]
            )
            require_integer_hpx_inds(raw_inds, source=source)
            info["hpx_inds"] = raw_inds.astype(np.int64, copy=False)
            info["coordinate_frame"] = read_healpix_frame(handle, source=source)
            info["stokes_unit"] = skyh5_healpix_unit(
                stokes.attrs.get("unit", ""),
                source=f"skyh5_multifile: {filename!r} Data/stokes unit",
            )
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
        if h["stokes_shape"][:1] != ref["stokes_shape"][:1]:
            raise ValueError(
                "load_skyh5_multifile: inconsistent Stokes axis length "
                f"({ref['filename']} has Data/stokes shape {ref['stokes_shape']}, "
                f"{h['filename']} has {h['stokes_shape']})."
            )
    if ref["Nfreqs"] != 1:
        raise ValueError(
            "load_skyh5_multifile: each file must hold exactly one "
            f"frequency; {ref['filename']} has Nfreqs={ref['Nfreqs']}."
        )
    return ref


def _sort_and_validate_frequencies(headers: list[dict[str, Any]]) -> list[int]:
    """Return indices into ``headers`` that produce strictly ascending freqs."""
    for h in headers:
        source = _source(h["filename"])
        channel = validate_frequency_axis(
            h["freq_array"], label=f"{source} Header/freq_array", ascending=False
        )
        if channel.size != 1:
            raise ValueError(
                f"{source} Header/freq_array holds {channel.size} frequencies but "
                f"Header/Nfreqs is {h['Nfreqs']}."
            )
    freqs = np.array([h["freq_array"][0] for h in headers], dtype=np.float64)
    order = np.argsort(freqs)
    coincident = coincident_channels(freqs[order])
    if coincident:
        dup_pairs = [
            (str(headers[order[i]]["filename"]), str(headers[order[j]]["filename"]))
            for i, j in coincident
        ]
        raise ValueError(
            "load_skyh5_multifile: duplicate or near-duplicate frequencies (at "
            f"most {CHANNEL_MATCH_TOLERANCE_HZ:g} Hz apart): {dup_pairs}. The "
            "channel for that frequency is ambiguous."
        )
    return [int(i) for i in order]


def _resolve_expected_frequency_grid(
    frequencies: Sequence[float] | np.ndarray | None,
) -> np.ndarray | None:
    """Resolve the caller-supplied cross-check frequency grid.

    When it is omitted the file grid is authoritative.
    """
    if frequencies is None:
        return None
    return validate_observation_frequencies(
        frequencies,
        label="load_skyh5_multifile frequencies",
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
        "file_temperature_law",
        "cmb_temperature_k",
        "frequency_resampling",
        "frequency_extrapolation",
    ],
)
def load_skyh5_multifile(
    file_glob: str | None = None,
    filenames: list[str] | None = None,
    brightness_conversion: str = "rayleigh-jeans",
    reference_frequency_hz: float | None = None,
    file_temperature_law: FileTemperatureLaw = "rayleigh_jeans",
    cmb_temperature_k: float | None = None,
    *,
    precision: PrecisionConfig,
    frequencies: Sequence[float] | np.ndarray | None = None,
    region: SkyRegion | None = None,
    memmap_path: str | None = None,
    provenance: SkyProvenance | None = None,
    frequency_resampling: str | None = None,
    frequency_extrapolation: bool = False,
    frequency_match_tolerance_hz: float = FREQUENCY_MATCH_TOLERANCE_HZ,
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
        The Stokes-I label a HEALPix cube is held under, as in
        :func:`load_pyradiosky_file`: ``"planck"`` holds Stokes I as the
        Planck temperature of the same intensity (every value a finite
        ``T > 0``) and never reinterprets the stored numbers.
    file_temperature_law : {"rayleigh_jeans", "thermodynamic", "k_cmb"}
        How the files' stored kelvin are read, as in
        :func:`load_pyradiosky_file`; Rayleigh-Jeans when not written.
    cmb_temperature_k : float, optional
        The CMB temperature in K; required with ``k_cmb``, refused otherwise.
    reference_frequency_hz : float, optional
        Observation frequency to use as the reference channel for
        ``PointSourceData.flux`` / ``ref_freq``.  Defaults to the lowest
        channel frequency. It must be one of the files' channels within
        ``frequency_match_tolerance_hz``; otherwise
        :class:`~radiosim.core.sky.support.frequencies.OffGridFrequencyError`
        is raised (it is never replaced by the nearest channel).
    frequencies : np.ndarray, optional
        Explicit observation-frequency grid (Hz). When given, each frequency
        must be one of the files' channels within
        ``frequency_match_tolerance_hz`` (the D10 rule, absolute, 1 Hz by
        default); the matching channels are returned, labelled with the
        requested frequencies, and the other files' channels are dropped. A
        frequency off the grid raises
        :class:`~radiosim.core.sky.support.frequencies.OffGridFrequencyError`
        unless ``frequency_resampling`` is given.
    frequency_resampling : {"cubic", "loglog", "nearest"}, optional
        Resample the stacked cube or per-channel table onto ``frequencies``
        with this rule instead (see
        :func:`~radiosim.core.sky.operations.frequency_grid.resample_sky_frequencies`);
        recorded in the model's provenance. No default.
    frequency_extrapolation : bool, default False
        Let the rule extend past the files' band; needs a rule.
    frequency_match_tolerance_hz : float, default 1.0
        The match tolerance in Hz (``sky_model.frequency_match_tolerance_hz``).

    Notes
    -----
    Stokes U is read as IAU North through East in each file frame's (North,
    East) basis. Every file's ``radiosim_skyh5_conventions`` record is
    checked, and every native polarization record is verified (a retired
    ``-U`` profile is refused); a cube of native files carries their common
    tangent polarization frame. Q/U and V rows that are exactly zero in every
    file are dropped.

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
        two files at most 1 Hz apart, etc.), if a file's ``spectral_type``
        is not ``'full'`` or ``'subband'``, or if a file lacks an entry it
        must store, stores a value of the wrong kind, or cannot be read by
        pyradiosky. Every message about one file names it.
        Also raised when ``Header/freq_array`` has no ``unit`` attribute, has
        a unit not convertible to Hz or is not one finite, positive
        frequency. The channel frequency is read in its stored unit and
        converted to Hz.
        Also raised when a HEALPix file's frame is not ICRS or Galactic, or
        when its ``Data/stokes`` is not shaped ``(4, 1, Ncomponents)``.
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
    law, cmb_t0, brightness_conversion = resolve_file_law(
        file_temperature_law,
        cmb_temperature_k,
        brightness_conversion,
        source="load_skyh5_multifile",
    )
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
    if expected_grid is not None and frequency_resampling is None:
        # Fail before any file is read when a channel is missing.
        _ = match_channel_indices(
            sorted_freqs,
            expected_grid,
            tolerance_hz=frequency_match_tolerance_hz,
            label="load_skyh5_multifile frequencies",
        )

    def _on_grid(sky: SkyModel) -> SkyModel:
        return place_on_observation_grid(
            sky,
            expected_grid,
            frequency_resampling=frequency_resampling,
            frequency_extrapolation=frequency_extrapolation,
            tolerance_hz=frequency_match_tolerance_hz,
            label="load_skyh5_multifile",
        )

    component_type = shared["component_type"]
    n_stokes_avail = int(shared["stokes_shape"][0]) if shared["stokes_shape"] else 0
    if component_type == "healpix":
        return _on_grid(
            _load_healpix_branch(
                sorted_paths=sorted_paths,
                sorted_headers=sorted_headers,
                sorted_freqs=sorted_freqs,
                n_stokes_avail=n_stokes_avail,
                brightness_conversion=brightness_conversion,
                precision=precision,
                region=region,
                memmap_path=memmap_path,
                provenance=provenance,
                file_temperature_law=law,
                cmb_temperature_k=cmb_t0,
            )
        )
    if component_type == "point":
        if law != "rayleigh_jeans":
            raise ValueError(
                f"{_source(shared['filename'])} stores point-source flux "
                "densities, which have no temperature law; file_temperature_law="
                f"{law!r} applies only to HEALPix files that store kelvin."
            )
        return _on_grid(
            _load_point_branch(
                sorted_paths=sorted_paths,
                sorted_freqs=sorted_freqs,
                n_stokes_avail=n_stokes_avail,
                reference_frequency_hz=reference_frequency_hz,
                precision=precision,
                region=region,
                memmap_path=memmap_path,
                provenance=provenance,
                frequency_match_tolerance_hz=frequency_match_tolerance_hz,
            )
        )
    raise ValueError(
        f"{_source(shared['filename'])} has unsupported "
        f"component_type={component_type!r}. "
        "Only 'healpix' and 'point' are supported."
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
    file_temperature_law: FileTemperatureLaw = "rayleigh_jeans",
    cmb_temperature_k: float | None = None,
) -> SkyModel:
    ref = sorted_headers[0]
    nside = int(ref["nside"])
    npix = hp.nside2npix(nside)
    hpx_order = ref["hpx_order"]
    coordinate_frame = ref["coordinate_frame"]
    hpx_inds_ref = np.asarray(ref["hpx_inds"], dtype=np.int64)
    validate_hpx_inds(
        hpx_inds_ref,
        nside=nside,
        hpx_order=hpx_order,
        source=_source(ref["filename"]),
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
        source = _source(h["filename"])
        shape = h["stokes_shape"]
        if len(shape) != 3 or shape[0] != 4 or shape[1] != 1:
            raise ValueError(
                f"{source} Data/stokes must be shaped (4, 1, Ncomponents): a skyh5 "
                "file stores all four Stokes parameters (I, Q, U, V), and "
                f"pyradiosky cannot read one with fewer; got {shape}."
            )
        require_one_row_per_hpx_ind(shape[-1], hpx_inds_ref.size, source=source)
        if h["Ncomponents"] != hpx_inds_ref.size:
            raise ValueError(
                f"{source} Header/Ncomponents is {h['Ncomponents']} but "
                f"Header/hpx_inds has {hpx_inds_ref.size} entries."
            )
        unit = parse_brightness_unit(
            h["stokes_unit"],
            allowed=HEALPIX_STOKES_UNIT_KINDS,
            source=f"skyh5_multifile: {h['filename']!r} Data/stokes unit",
        )
        refuse_law_on_rayleigh_jeans_file(
            file_temperature_law,
            radiosim_record=h["conventions"] is not None or h["native"],
            surface_brightness=unit.kind == "Jy/sr",
            source=source,
        )

    # Native files: every record is verified (a retired -U profile is
    # refused) and the cube carries their one tangent polarization frame.
    native_frame = _native_frame(sorted_headers)

    is_sparse = hpx_inds_ref.size < npix
    is_nested = hpx_order == "nested"
    # pyradiosky always stores four Stokes rows (checked above); a Q/U pair,
    # or V, exactly zero in every file is dropped so I-only stays I-only.
    has_pol = False
    has_v = False
    for path in sorted_paths:
        with open_skyh5(path, source=_source(path)) as handle:
            keep_qu, keep_v = nonzero_polarization(handle["Data/stokes"][:, 0, :])
        has_pol = has_pol or keep_qu
        has_v = has_v or keep_v
        if has_pol and has_v:
            break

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
            with open_skyh5(path, source=_source(path)) as handle:
                stokes_slice = np.asarray(
                    handle["Data/stokes"][:, 0, :], dtype=np.float64
                )
            stokes_slice = skyh5_stokes_slice_to_kelvin(
                stokes_slice,
                unit=sorted_headers[fi]["stokes_unit"],
                freq_hz=float(sorted_freqs[fi]),
                source=f"skyh5_multifile: {path!r} Data/stokes unit",
            )
            if (
                file_temperature_law != "rayleigh_jeans"
                or brightness_conversion == "planck"
            ):
                stokes_slice = apply_file_laws(
                    stokes_slice[:, np.newaxis, :],
                    sorted_freqs[fi : fi + 1],
                    file_temperature_law=file_temperature_law,
                    cmb_temperature_k=cmb_temperature_k,
                    brightness_conversion=brightness_conversion,
                    source=_source(path),
                )[:, 0, :]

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
    if native_frame is not None and has_pol:
        from ..containers._polarization_materialization import (
            complete_model_native_identity,
        )
        from .pyradiosky import with_explicit_pixel_ids

        sky = complete_model_native_identity(
            with_explicit_pixel_ids(sky),
            source_profile="radiosim_ne_iau_v1",
            tangent_frame=native_frame,
        )
    if provenance is not None:
        sky = sky.replace(provenance=provenance)
    return sky


def _native_frame(headers: list[dict[str, Any]]) -> Any:
    """Verify every native record of the set; return their tangent frame.

    Returns ``None`` when no file carries a native record. A set that mixes
    native and other files, or native files with different tangent frames,
    is refused.
    """
    native = [h for h in headers if h["native"]]
    if not native:
        return None
    if len(native) != len(headers):
        names = [h["filename"] for h in headers if not h["native"]]
        raise ValueError(
            "load_skyh5_multifile: some files carry RadioSim's native "
            f"polarization record and others ({names}) do not; the cube's "
            "tangent polarization frame would be ambiguous. Load files of one "
            "kind together."
        )
    from .pyradiosky import restore_native_healpix

    frames = [
        restore_native_healpix(h["filename"]).tangent_polarization_frame for h in native
    ]
    first = frames[0]
    for h, frame in zip(native, frames, strict=True):
        if frame != first:
            raise ValueError(
                "load_skyh5_multifile: the native files state different "
                f"tangent polarization frames ({native[0]['filename']}: {first}, "
                f"{h['filename']}: {frame})."
            )
    return first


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


def _read_point_file(filename: str) -> Any:
    """Read one point file with pyradiosky, whatever its name's extension."""
    psky = _pyradiosky_cls()()
    read_with_pyradiosky(psky, filename, source=_source(filename), filetype="skyh5")
    return psky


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


#: Largest angle, in radians (about 0.2 milliarcsecond), by which a source may
#: move between the files of a point set and still be the same source. It is
#: an angle on the sky, so it is the same at every longitude and latitude.
_POSITION_MATCH_TOLERANCE_RAD = 1e-9


def _largest_separation_rad(
    lon_a: np.ndarray, lat_a: np.ndarray, lon_b: np.ndarray, lat_b: np.ndarray
) -> float:
    """Largest great-circle angle between paired positions (radians).

    The haversine form, which keeps its precision for small angles and does
    not see a jump in longitude across 0 or 2 pi. ``nan`` positions give
    ``nan``, which no tolerance accepts.
    """
    if lon_a.size == 0:
        return 0.0
    half = (
        np.sin((lat_b - lat_a) / 2.0) ** 2
        + np.cos(lat_a) * np.cos(lat_b) * np.sin((lon_b - lon_a) / 2.0) ** 2
    )
    angles = 2.0 * np.arcsin(np.sqrt(np.clip(half, 0.0, 1.0)))
    return float(np.max(angles)) if not np.isnan(angles).any() else float("nan")


def _file_frame_lon_lat(psky: Any) -> tuple[np.ndarray, np.ndarray]:
    """Return a point file's longitude and latitude in its own frame (rad)."""
    UnitSphericalRepresentation: Any = import_module(
        "astropy.coordinates"
    ).UnitSphericalRepresentation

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
    ref_psky = _read_point_file(sorted_paths[0])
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
        psky = ref_psky if fi == 0 else _read_point_file(path)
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
                f"{path}={frame_label(psky.skycoord.frame)!r}). All point-source files "
                "must share the same source list."
            )
        lon_f, lat_f = _file_frame_lon_lat(psky)
        separation = _largest_separation_rad(ref_lon, ref_lat, lon_f, lat_f)
        if not separation <= _POSITION_MATCH_TOLERANCE_RAD:
            raise ValueError(
                "load_skyh5_multifile: source positions differ between "
                f"{sorted_paths[0]} and {path} by up to "
                f"{np.rad2deg(separation) * 3600.0:.3g} arcsec (at most "
                f"{_POSITION_MATCH_TOLERANCE_RAD:g} rad is allowed). All "
                "point-source files must share the same source list."
            )
        # (n_stokes, 1, N)
        stokes_arr = point_stokes_to_jansky(psky.stokes, source=_source(path))
        pc_flux[fi] = stokes_arr[0, 0, :].astype(flux_dt)
        if pc_q is not None and pc_u is not None:
            q_icrs, u_icrs = icrs_frame.linear_polarization_to_icrs(
                stokes_arr[1, 0, :], stokes_arr[2, 0, :], filename=path
            )
            pc_q[fi] = q_icrs.astype(flux_dt)
            pc_u[fi] = u_icrs.astype(flux_dt)
        if pc_v is not None:
            pc_v[fi] = stokes_arr[3, 0, :].astype(flux_dt)

    pc_flux = finalize_cube(pc_flux)
    if pc_q is not None:
        pc_q = finalize_cube(pc_q)
    if pc_u is not None:
        pc_u = finalize_cube(pc_u)
    if pc_v is not None:
        pc_v = finalize_cube(pc_v)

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
    *,
    tolerance_hz: float = FREQUENCY_MATCH_TOLERANCE_HZ,
) -> tuple[int, float]:
    """Return the (index, frequency) of the reference channel.

    A stated reference frequency must be one of the channels (the D10 match
    rule); it is never replaced by the nearest channel.
    """
    if reference_frequency_hz is None:
        ref_idx = 0
    else:
        ref_idx = match_channel_index(
            sorted_freqs,
            float(reference_frequency_hz),
            tolerance_hz=tolerance_hz,
            label="load_skyh5_multifile reference_frequency_hz",
        )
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
                "spectral_index": fallback_spectral_index(cubes.flux, sorted_freqs)[
                    mask
                ].astype(si_dt),
                "stokes_q": q_ref[mask],
                "stokes_u": u_ref[mask],
                "stokes_v": v_ref[mask],
                "ref_freq": np.full(n_kept, ref_freq_hz, dtype=np.float64),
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
    frequency_match_tolerance_hz: float = FREQUENCY_MATCH_TOLERANCE_HZ,
) -> SkyModel:
    cubes = _read_point_channel_cubes(
        sorted_paths=sorted_paths,
        n_stokes_avail=n_stokes_avail,
        precision=precision,
        memmap_path=memmap_path,
    )
    ref_idx, ref_freq_hz = _select_reference_channel(
        sorted_freqs,
        reference_frequency_hz,
        tolerance_hz=frequency_match_tolerance_hz,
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
