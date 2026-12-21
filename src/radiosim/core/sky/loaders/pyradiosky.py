"""Pyradiosky file loader functions for SkyModel.

Point-source ``region`` filtering uses the client-side convention documented
in :mod:`radiosim.core.sky.support.region_filter`. HEALPix payloads crop to
region masks during cube assembly in :mod:`radiosim.core.sky.loaders._healpix_builder`.
"""

from __future__ import annotations

import logging
import os
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from importlib import import_module
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from ..containers._shared import validate_frequency_axis
from ..containers.constants import BrightnessConversion
from ..containers.model import SkyModel
from ..containers.point import PointSpectrum
from ..operations.frequency_grid import (
    place_on_observation_grid,
    resample_sky_frequencies,
)
from ..registry import loader_registry
from ..support.brightness import (
    HEALPIX_STOKES_UNIT_KINDS,
    parse_brightness_unit,
    scale_by_unit,
    surface_brightness_to_kelvin,
)
from ..support.frequencies import (
    FREQUENCY_MATCH_TOLERANCE_HZ,
    OffGridFrequencyError,
    match_channel_index,
    match_channel_indices,
    require_distinct_channels,
    validate_observation_frequencies,
)
from ..support.healpix_geometry import (
    ordered_row,
    ordering_from_hpx_order,
    require_integer_hpx_inds,
    require_one_row_per_hpx_ind,
    validate_hpx_inds,
)
from ..support.healpy import lazy_healpy as hp
from ..support.point_builder import point_source_data_from_mapping
from ..support.point_frames import point_frame_to_icrs
from ..support.quantities import to_value
from ..support.region_filter import apply_point_region_filter
from ._healpix_builder import build_healpix_from_stokes_cube, extract_stokes_component
from ._skyh5 import (
    fallback_spectral_index,
    h5py_module,
    healpix_coordinate_frame,
    open_skyh5,
    parse_skyh5_healpix_unit,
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
)
from ._skyh5_conventions import (
    NATIVE_MATERIALIZATION_ATTRIBUTE,
    Skyh5Conventions,
    read_skyh5_conventions,
)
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
# registered unit object (``u.Unit("Hz") is u.Hz``) with a declared type.
_HERTZ = u.Unit("Hz")

#: Lazily-populated ``pyradiosky.SkyModel`` class. Kept as a module attribute
#: (not a top-level import) so the sky package imports cleanly even when the
#: optional ``pyradiosky`` dependency is absent; tests may monkeypatch this.
PyRadioSkyModel: Any = None


def _pyradiosky_cls() -> Any:
    """Return the ``pyradiosky.SkyModel`` class, importing it on first use."""
    global PyRadioSkyModel
    if PyRadioSkyModel is None:
        try:
            from pyradiosky import SkyModel as _cls
        except ImportError as exc:
            raise ImportError(
                "Reading pyradiosky files requires the optional 'pyradiosky' "
                "package. Install it with `pip install pyradiosky`."
            ) from exc
        PyRadioSkyModel = _cls
    return PyRadioSkyModel


class LossyConversionWarning(UserWarning):
    """Warn when pyradiosky import drops higher-order spectral information."""


@loader_registry.register_loader(
    "pyradiosky_file",
    config_section="pyradiosky",
    use_flag="use_pyradiosky",
    category="file",
    requires_file=True,
    network_services=(),
    # pyradiosky files can carry point or HEALPix payloads; declare both
    # explicitly rather than relying on a loader-name special-case in the
    # registry.
    representations=("point_sources", "healpix_map"),
    aliases=["pyradiosky"],
    config_fields=[
        "filename",
        "filetype",
        "flux_limit",
        "reference_frequency_hz",
        "spectral_loss_policy",
        "file_temperature_law",
        "cmb_temperature_k",
        "frequency_resampling",
        "frequency_extrapolation",
    ],
)
def load_pyradiosky_file(
    filename: str,
    filetype: str | None = None,
    flux_limit: float | None = None,
    reference_frequency_hz: float | None = None,
    spectral_loss_policy: Literal["warn", "error"] = "warn",
    brightness_conversion: str = "rayleigh-jeans",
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
    """
    Load a local sky model file via pyradiosky.

    Supports SkyH5, VOTable, text, and FHD formats (as handled by
    pyradiosky). Both ``component_type='point'`` and
    ``component_type='healpix'`` are supported.

    For HEALPix files, observation frequencies can be provided explicitly via
    ``frequencies``. If the file has ``spectral_type='full'`` or ``'subband'``
    and no explicit frequencies are given, the file's own frequency array is
    used, in ascending order. The file may store its channels in any
    frequency order: they are sorted into ascending order, with every
    per-channel array reordered together, before any channel is selected, so
    each returned map is the file's map for the frequency it is labelled
    with. A file, HEALPix or point, with two channels at the same frequency
    is rejected; channels at most 1 Hz apart are at the same frequency, as in
    :func:`load_skyh5_multifile`.

    A point-source file may store its coordinates in any astropy frame. They
    are converted to ICRS with astropy (honouring the stored ``equinox`` and
    ``obstime``) before the flux cut and region filter, and linear
    polarization is rotated from the file frame's North/East basis into the
    ICRS basis by the exact position-angle offset at each source; Stokes I
    and V are unchanged. An ICRS file is read exactly as stored. See
    :mod:`radiosim.core.sky.support.point_frames` for which frames admit
    polarized sources.

    Parameters
    ----------
    filename : str
        Path to the sky model file.
    filetype : str, optional
        File format: "skyh5", "votable", "text", "fhd", etc.
        If None, pyradiosky infers from the file extension.
    flux_limit : float, optional
        Keep the sources whose Stokes I at the reference frequency is at least
        this many Jy; ``0.0`` removes the negative ones. Without it every
        source with a finite Stokes I is kept, negative ones (CLEAN components,
        a zero-mean map's pixels) included. Only used for point-source files.
    reference_frequency_hz : float, optional
        Reference frequency for Stokes I extraction (Hz).
        If None, uses the lowest frequency channel in the file, whatever
        the order the channels are stored in, as :func:`load_skyh5_multifile`
        does. For a ``full`` or ``subband`` file it must be one of the file's
        channels within ``frequency_match_tolerance_hz``; otherwise
        :class:`~radiosim.core.sky.support.frequencies.OffGridFrequencyError`
        is raised.
        Only used for point-source files.
    spectral_loss_policy : {"warn", "error"}, default="warn"
        What to do with a point file whose sampled spectrum cannot be kept: a
        one-channel ``subband`` file, whose single value is a band average.
        ``"warn"`` loads it flat with a :class:`LossyConversionWarning`,
        ``"error"`` refuses it. A ``full`` file keeps its samples, however
        many channels it has, so neither applies.
    brightness_conversion : str, default="rayleigh-jeans"
        The Stokes-I label a HEALPix map is held under. The file's kelvin
        are always read by ``file_temperature_law`` first; ``"planck"`` then
        holds Stokes I as the Planck temperature of the same intensity
        (every value must be a finite ``T > 0``). It never reinterprets the
        stored numbers.
    file_temperature_law : {"rayleigh_jeans", "thermodynamic", "k_cmb"}
        How a HEALPix file's stored kelvin are read. When not written they
        are Rayleigh-Jeans, as pyradiosky defines them. ``"thermodynamic"``
        reads Stokes I as Planck temperatures (``T > 0``; Q/U/V stay
        Rayleigh-Jeans). ``"k_cmb"`` reads all four Stokes parameters as
        linearised CMB-anisotropy kelvin about ``cmb_temperature_k`` and
        multiplies them by ``x^2 e^x / (e^x - 1)^2``, ``x = h nu / (k T_0)``.
        Refused on a file RadioSim wrote (it already holds Rayleigh-Jeans
        kelvin), on a ``Jy/sr`` file and on a point-source file.
    cmb_temperature_k : float, optional
        The CMB temperature ``T_0`` in K; required with ``k_cmb`` and refused
        otherwise.
    frequencies : np.ndarray, optional
        Explicit ordered observation frequencies in Hz. The D10 frequency
        policy applies to a file's sampled spectrum (``spectral_type`` ``full``
        or ``subband``), point or HEALPix:

        * ``full``: each frequency must be one of the file's channels within
          ``frequency_match_tolerance_hz`` (absolute, 1 Hz by default). The
          matching channels are returned, labelled with the requested
          frequencies; the others are dropped. A frequency off the grid or out
          of band raises
          :class:`~radiosim.core.sky.support.frequencies.OffGridFrequencyError`.
        * ``subband``: interpolated at load with pyradiosky's own rule (a cubic
          spline in frequency, ``scipy.interpolate.interp1d``), as pyuvsim does;
          out of band raises. The rule is recorded in the provenance.
        * ``spectral_index`` / ``flat``: evaluated at the frequencies (HEALPix;
          a point file keeps its analytic spectrum).

        Without ``frequencies`` a sampled file keeps its own grid.
    frequency_resampling : {"cubic", "loglog", "nearest"}, optional
        Resample a ``full`` or ``subband`` file's spectrum or cube onto
        ``frequencies`` with this rule instead, in the loaded units (Jy for
        points, the held kelvin for HEALPix), recorded in the provenance (see
        :func:`~radiosim.core.sky.operations.frequency_grid.resample_sky_frequencies`).
        Refused for a file with no sampled spectrum. No default.
    frequency_extrapolation : bool, default False
        Let the rule extend past the file's band; needs a rule.
    frequency_match_tolerance_hz : float, default 1.0
        The match tolerance in Hz (``sky_model.frequency_match_tolerance_hz``).

    Notes
    -----
    Stokes U in a skyh5 file is read as the IAU position-angle convention,
    North through East, in the file frame's (North, East) basis. A file
    written by RadioSim records that convention, the pyradiosky version it
    was validated against and its kelvin law in ``radiosim_skyh5_conventions``,
    which is checked. A HEALPix file written through RadioSim's native
    polarization route carries ``radiosim_polarization_materialization``: its
    record is verified, its tangent polarization frame is attached and, when
    no ``frequencies`` are given, its channels come back in the order they
    were saved in. A file written with the retired ``-U`` native profile is
    refused. Q/U and V rows that are exactly zero in every channel and pixel
    are dropped, so an I-only map stays I-only.

    Returns
    -------
    SkyModel

    Raises
    ------
    FileNotFoundError
        If ``filename`` does not exist.
    ValueError
        If the file has an unsupported ``component_type``, if a
        HEALPix file with ``spectral_type='spectral_index'`` or
        ``'flat'`` is loaded without explicit frequencies, if the file
        stores two channels at most 1 Hz apart or a channel frequency that is
        not finite and positive, if a HEALPix file is in a frame other than
        ICRS or Galactic, if a HEALPix file's ``Header/hpx_inds`` is not a
        1-D, non-empty integer array of distinct pixels inside ``[0, npix)``
        with one entry per component of ``Data/stokes``, if a point file's
        Stokes values are not flux densities, or if pyradiosky cannot read the
        file or evaluate it at the requested frequencies. Every message about
        the contents of the file names it.
    UnsupportedPointFrameError
        A ``ValueError`` subclass, naming the file and its frame, if a point
        file's frame cannot be transformed to ICRS (or is time-dependent and
        stores no ``obstime``), or if the file has nonzero Q/U in a frame
        without an exact tangent-basis rotation.
    """
    if not os.path.exists(filename):
        raise FileNotFoundError(f"Sky model file not found: {filename}")

    law, cmb_t0, brightness_conversion = resolve_file_law(
        file_temperature_law,
        cmb_temperature_k,
        brightness_conversion,
        source=f"pyradiosky file {filename!r}",
    )
    sky = _pyradiosky_cls()()
    header = _Skyh5Header(conventions=None, native=False)
    if filetype is None or filetype == "skyh5":
        header = _check_skyh5_header(filename)
    read_with_pyradiosky(
        sky, filename, source=f"pyradiosky file {filename!r}", filetype=filetype
    )

    if frequency_extrapolation and frequency_resampling is None:
        raise ValueError(
            f"pyradiosky file {filename!r}: frequency_extrapolation needs "
            "frequency_resampling (cubic, loglog or nearest)."
        )
    if sky.component_type == "healpix":
        return _load_pyradiosky_healpix(
            sky,
            filename,
            frequencies,
            brightness_conversion,
            precision,
            region=region,
            memmap_path=memmap_path,
            file_temperature_law=law,
            cmb_temperature_k=cmb_t0,
            header=header,
            provenance=provenance,
            frequency_resampling=frequency_resampling,
            frequency_extrapolation=frequency_extrapolation,
            frequency_match_tolerance_hz=frequency_match_tolerance_hz,
        )
    elif sky.component_type != "point":
        raise ValueError(
            f"pyradiosky file {filename!r} has unsupported component_type "
            f"'{sky.component_type}'. Only 'point' and 'healpix' are supported."
        )

    source = f"pyradiosky point file {filename!r}"
    if law != "rayleigh_jeans":
        raise ValueError(
            f"{source} stores flux densities, which have no temperature law; "
            f"file_temperature_law={law!r} applies only to a HEALPix file that "
            "stores kelvin."
        )
    # A file RadioSim wrote with a piecewise spectrum, validity bounds, a
    # polarization table or a rotation measure carries them in its native
    # group; they are restored below, never silently dropped (queue row 141).
    native_spectrum = _native_point_spectrum(filename)
    freq_vals: np.ndarray | None = None
    if sky.freq_array is not None and len(sky.freq_array) > 0:
        freq_vals = np.asarray(to_value(sky.freq_array, _HERTZ), dtype=np.float64)
        if sky.spectral_type in ("full", "subband"):
            freq_vals = validate_frequency_axis(
                freq_vals, label=f"{source} frequencies", ascending=False
            )
            require_distinct_channels(freq_vals, source=source)

    ref_freq_hz = reference_frequency_hz
    if ref_freq_hz is None:
        if freq_vals is not None:
            ref_freq_hz = float(np.min(freq_vals))
        elif sky.reference_frequency is not None and len(sky.reference_frequency) > 0:
            # spectral_index type: frequency stored per-component
            ref_freq_hz = float(to_value(sky.reference_frequency, _HERTZ)[0])
        else:
            raise ValueError(
                f"{source} states no reference frequency. "
                "Provide reference_frequency_hz explicitly."
            )

    if freq_vals is not None and sky.spectral_type in ("full", "subband"):
        # D10: the reference frequency must be one of the file's channels; the
        # channel's values are never labelled with another frequency.
        ref_chan_idx = match_channel_index(
            freq_vals,
            ref_freq_hz,
            tolerance_hz=frequency_match_tolerance_hz,
            label=f"{source} reference_frequency_hz",
        )
    else:
        ref_chan_idx = 0

    # stokes shape: (4, Nfreqs, Ncomponents) or (4, 1, Ncomponents)
    stokes = point_stokes_to_jansky(sky.stokes, source=source)

    # Positions and the Q/U tangent basis come into ICRS before anything
    # (flux cut, region filter, spectrum) reads them. An ICRS file is read as
    # stored; another frame is transformed or rejected (see point_frames).
    icrs_frame = point_frame_to_icrs(sky.skycoord, filename=filename)
    if native_spectrum is not None:
        _check_native_point_spectrum(native_spectrum, sky, icrs_frame, source)
    if stokes.shape[0] >= 3:
        file_q, file_u = stokes[1], stokes[2]
        stokes_q_icrs, stokes_u_icrs = icrs_frame.linear_polarization_to_icrs(
            file_q, file_u
        )
        if stokes_q_icrs is not file_q:
            stokes = stokes.copy()
            stokes[1] = stokes_q_icrs
            stokes[2] = stokes_u_icrs
    stokes_i_ref = np.array(stokes[0, ref_chan_idx, :], dtype=np.float64)

    n_stokes = stokes.shape[0]
    stokes_q = (
        np.array(stokes[1, ref_chan_idx, :], dtype=np.float64)
        if n_stokes > 1
        else np.zeros_like(stokes_i_ref)
    )
    stokes_u = (
        np.array(stokes[2, ref_chan_idx, :], dtype=np.float64)
        if n_stokes > 2
        else np.zeros_like(stokes_i_ref)
    )
    stokes_v = (
        np.array(stokes[3, ref_chan_idx, :], dtype=np.float64)
        if n_stokes > 3
        else np.zeros_like(stokes_i_ref)
    )

    point_spectrum: PointSpectrum | None = None
    if sky.spectral_type == "spectral_index":
        spectral_indices = np.asarray(sky.spectral_index, dtype=np.float64)
    elif sky.spectral_type == "flat":
        spectral_indices = np.zeros(sky.Ncomponents, dtype=np.float64)
    else:
        # "full" / "subband": preserve the per-channel spectrum losslessly in a
        # PointSpectrum (put on the observation grid below, by the D10 rule)
        # rather than collapsing it to a single fitted index. The fallback index
        # is still stored for code paths that ignore the spectrum. One "full"
        # channel is a spectrum of one exact sample; one "subband" channel is
        # a band average, which no single frequency holds.
        if freq_vals is not None and (
            freq_vals.size >= 2 or sky.spectral_type == "full"
        ):
            order = np.argsort(freq_vals)  # PointSpectrum requires ascending
            sorted_freqs = freq_vals[order]
            spec_i = np.asarray(stokes[0], dtype=np.float64)[order]
            spec_q = (
                np.asarray(stokes[1], dtype=np.float64)[order] if n_stokes > 1 else None
            )
            spec_u = (
                np.asarray(stokes[2], dtype=np.float64)[order] if n_stokes > 2 else None
            )
            spec_v = (
                np.asarray(stokes[3], dtype=np.float64)[order] if n_stokes > 3 else None
            )
            # PointSpectrum pairs Q and U (both or neither).
            if (spec_q is None) != (spec_u is None):
                spec_q = spec_u = None
            point_spectrum = PointSpectrum(
                flux=spec_i,
                frequencies=sorted_freqs,
                stokes_q=spec_q,
                stokes_u=spec_u,
                stokes_v=spec_v,
            )
            spectral_indices = fallback_spectral_index(spec_i, sorted_freqs)
        else:
            spectral_indices = np.zeros(sky.Ncomponents, dtype=np.float64)

        if point_spectrum is None:
            # No usable channel axis to preserve — this is the genuinely lossy
            # case the policy guards.
            message = (
                "Loading a pyradiosky point file with spectral_type="
                f"{sky.spectral_type!r} but no usable multi-channel frequency "
                "axis; the spectrum cannot be preserved."
            )
            if spectral_loss_policy == "error":
                raise ValueError(message)
            warnings.warn(message, LossyConversionWarning, stacklevel=2)

    # Build per-source reference frequency array
    per_source_ref_freq = None
    if sky.spectral_type == "spectral_index" and sky.reference_frequency is not None:
        per_source_ref_freq = np.asarray(
            to_value(sky.reference_frequency, _HERTZ), dtype=np.float64
        )

    ra_arr = icrs_frame.ra_rad
    dec_arr = icrs_frame.dec_rad
    source_name = None
    if getattr(sky, "name", None) is not None:
        source_name = np.asarray(sky.name)

    source_id = None
    extra_columns: dict[str, np.ndarray] = {}
    extra = getattr(sky, "extra_columns", None)
    if extra is not None and getattr(extra.dtype, "names", None) is not None:
        for name in extra.dtype.names:
            values = np.asarray(extra[name])
            if name == "source_id":
                source_id = values
            else:
                extra_columns[name] = values

    flux_valid = np.isfinite(stokes_i_ref)
    n_not_finite = int(flux_valid.size - np.count_nonzero(flux_valid))
    if n_not_finite:
        logger.warning(
            "%s: dropped %d source(s) whose Stokes I at the reference frequency "
            "is not finite.",
            source,
            n_not_finite,
        )
    if flux_limit is not None:
        flux_valid &= stokes_i_ref >= flux_limit
    cols = apply_point_region_filter(
        {
            "ra_rad": ra_arr[flux_valid],
            "dec_rad": dec_arr[flux_valid],
            "flux": stokes_i_ref[flux_valid],
            "spectral_index": spectral_indices[flux_valid],
            "stokes_q": stokes_q[flux_valid],
            "stokes_u": stokes_u[flux_valid],
            "stokes_v": stokes_v[flux_valid],
            "ref_freq": (
                per_source_ref_freq[flux_valid]
                if per_source_ref_freq is not None
                else np.full(int(flux_valid.sum()), ref_freq_hz, dtype=np.float64)
            ),
            "source_name": (
                source_name[flux_valid] if source_name is not None else None
            ),
            "source_id": source_id[flux_valid] if source_id is not None else None,
            **{name: values[flux_valid] for name, values in extra_columns.items()},
        },
        region,
    )
    n = len(cols["flux"])

    model_name = f"pyradiosky:{os.path.basename(filename)}"
    logger.info(f"pyradiosky file loaded: {n:,} sources from {filename}")

    if n == 0:
        from ..operations.factories import create_empty

        empty = create_empty(
            model_name,
            brightness_conversion,
            precision=precision,
            reference_frequency=ref_freq_hz,
        )
        if frequency_resampling is not None:
            raise ValueError(
                f"{source}: frequency_resampling={frequency_resampling!r} has no "
                "rows to resample (the flux limit and region kept none)."
            )
        return _with_provenance(empty, provenance)

    spectrum = None
    if point_spectrum is not None:
        spectrum = point_spectrum.masked_sources(flux_valid)
        if region is not None:
            # Same mask apply_point_region_filter used on the scalar columns;
            # spectrum.flux is (n_freq, n_sources), so never compare its length.
            region_on_flux = np.asarray(
                region.contains(ra_arr[flux_valid], dec_arr[flux_valid]), dtype=bool
            )
            spectrum = spectrum.masked_sources(region_on_flux)

    sky_model = SkyModel(
        point=point_source_data_from_mapping(
            {
                "ra_rad": cols["ra_rad"],
                "dec_rad": cols["dec_rad"],
                "flux": cols["flux"],
                "spectral_index": cols["spectral_index"],
                "stokes_q": cols["stokes_q"],
                "stokes_u": cols["stokes_u"],
                "stokes_v": cols["stokes_v"],
                "ref_freq": cols["ref_freq"],
                "source_name": cols["source_name"],
                "source_id": cols["source_id"],
                "extra_columns": {name: cols[name] for name in extra_columns},
                "spectrum": spectrum,
            },
            precision=precision,
        ),
        model_name=model_name,
        reference_frequency=ref_freq_hz,
        brightness_conversion=brightness_conversion,
        precision=precision,
    )
    if native_spectrum is not None:
        kept = np.flatnonzero(flux_valid)
        if region is not None:
            kept = kept[
                np.asarray(
                    region.contains(ra_arr[flux_valid], dec_arr[flux_valid]),
                    dtype=bool,
                )
            ]
        sky_model = sky_model.replace(
            point=_restore_native_point_spectrum(
                sky_model, native_spectrum, kept, filename
            )
        )
    sky_model = _with_provenance(sky_model, provenance)
    return _point_model_on_grid(
        sky_model,
        spectral_type=str(sky.spectral_type),
        sampled=point_spectrum is not None,
        frequencies=frequencies,
        frequency_resampling=frequency_resampling,
        frequency_extrapolation=frequency_extrapolation,
        frequency_match_tolerance_hz=frequency_match_tolerance_hz,
        filename=filename,
    )


def _with_provenance(sky_model: SkyModel, provenance: SkyProvenance | None) -> SkyModel:
    """Apply a provenance override, keeping the loader's reader conventions."""
    if provenance is None:
        return sky_model
    merged = list(provenance.reader_conventions)
    for triple in sky_model.provenance.reader_conventions:
        if triple not in merged:
            merged.append(triple)
    return sky_model.replace(
        provenance=provenance.replace(reader_conventions=tuple(merged))
    )


def _subband_label(filename: str) -> str:
    return f"pyradiosky_file:{os.path.basename(filename)}"


def _record_pyradiosky_subband(
    sky_model: SkyModel, filename: str, source_grid: np.ndarray | None = None
) -> SkyModel:
    """Record that a ``subband`` file was interpolated with pyradiosky's rule."""
    label = _subband_label(filename)
    record = [
        (label, "frequency_resampling", "cubic"),
        (label, "frequency_extrapolation", "false"),
        (
            label,
            "frequency_resampling_rule_source",
            "pyradiosky subband default (scipy interp1d kind='cubic')",
        ),
    ]
    if source_grid is not None:
        record.append(
            (
                label,
                "frequency_resampling_source_grid_hz",
                f"{source_grid.size} samples, {float(source_grid[0]):.17g} to "
                f"{float(source_grid[-1]):.17g}",
            )
        )
    merged = list(sky_model.provenance.reader_conventions)
    for triple in record:
        if triple not in merged:
            merged.append(triple)
    return sky_model.replace(
        provenance=sky_model.provenance.replace(reader_conventions=tuple(merged))
    )


def _point_model_on_grid(
    sky_model: SkyModel,
    *,
    spectral_type: str,
    sampled: bool,
    frequencies: Sequence[float] | np.ndarray | None,
    frequency_resampling: str | None,
    frequency_extrapolation: bool,
    frequency_match_tolerance_hz: float,
    filename: str,
) -> SkyModel:
    """Put a pyradiosky point file's sampled spectrum on the frequencies (D10)."""
    source = f"pyradiosky point file {filename!r}"
    if not sampled:
        if frequency_resampling is not None:
            raise ValueError(
                f"{source} has spectral_type {spectral_type!r} and no sampled "
                "spectrum: frequency_resampling applies only to a 'full' or "
                "'subband' file that keeps its samples (a one-channel 'subband' "
                "file does not)."
            )
        return sky_model
    if (
        frequency_resampling is None
        and frequencies is not None
        and spectral_type == "subband"
    ):
        # pyradiosky's own rule for a subband file, as pyuvsim applies it.
        resampled = resample_sky_frequencies(
            sky_model, frequencies, rule="cubic", label=_subband_label(filename)
        )
        return _record_pyradiosky_subband(resampled, filename)
    return place_on_observation_grid(
        sky_model,
        frequencies,
        frequency_resampling=frequency_resampling,
        frequency_extrapolation=frequency_extrapolation,
        tolerance_hz=frequency_match_tolerance_hz,
        label=_subband_label(filename),
    )


def _native_point_spectrum(filename: str) -> dict[str, Any] | None:
    """The ``radiosim_point_spectrum`` group of a skyh5 file, or ``None``."""
    if not os.path.isfile(filename) or not h5py_module().is_hdf5(filename):
        return None
    from ..io.serialization import (
        _read_native_point_spectrum,  # pyright: ignore[reportPrivateUsage]
    )

    return _read_native_point_spectrum(filename)


def _check_native_point_spectrum(
    payload: dict[str, Any], psky: Any, icrs_frame: Any, source: str
) -> None:
    """Refuse a native group that cannot be restored exactly."""
    if payload["n_sources"] != int(psky.Ncomponents):
        raise ValueError(
            f"{source}: its radiosim_point_spectrum group describes "
            f"{payload['n_sources']} sources, the pyradiosky tables "
            f"{int(psky.Ncomponents)}."
        )
    if psky.spectral_type != "spectral_index":
        raise ValueError(
            f"{source}: its radiosim_point_spectrum group belongs to a "
            "spectral_index table (RadioSim writes one), but the file has "
            f"spectral_type {psky.spectral_type!r}."
        )
    if "table_frequencies" in payload and not icrs_frame.is_icrs:
        raise ValueError(
            f"{source}: its polarization table is in the file's "
            f"{icrs_frame.frame_label} basis and RadioSim restores one only from "
            "an ICRS file (the table is not rotated)."
        )


def _restore_native_point_spectrum(
    sky_model: SkyModel, payload: dict[str, Any], kept: np.ndarray, filename: str
) -> Any:
    """The point payload with its native spectrum restored on the kept rows."""
    from ..io.serialization import (
        _attach_native_point_spectrum,  # pyright: ignore[reportPrivateUsage]
    )

    subset: dict[str, Any] = {"n_sources": int(kept.size)}
    for name, values in payload.items():
        if name != "n_sources":
            subset[name] = np.asarray(values)[kept]
    return _attach_native_point_spectrum(sky_model, subset, filename)


@dataclass(frozen=True, slots=True)
class _Skyh5Header:
    """What the header check learned that the HEALPix branch needs."""

    conventions: Skyh5Conventions | None
    native: bool


def _check_skyh5_header(filename: str) -> _Skyh5Header:
    """Refuse a skyh5 file by name before pyradiosky's reader meets it.

    The checks are the ones :func:`load_skyh5_multifile` applies, made on the
    stored entries: what the file must store, the units, and a HEALPix file's
    pixels. pyradiosky reports these problems without naming the file, and for
    a full-length ``hpx_inds`` read without a ``region`` it accepts repeated
    and negative entries (an entry of ``npix`` or more fails later, as a bare
    ``IndexError``). A 0-d ``hpx_inds`` it reads as one index.

    A file that is not HDF5 is left to pyradiosky's reader.

    It also reads (and checks) the ``radiosim_skyh5_conventions`` record and
    notes whether the file carries the native polarization record.

    Raises
    ------
    ValueError
        If a required entry is missing, is a group, or holds a value of the
        wrong kind, if a unit cannot be read, if a frame group states no
        frame, if a HEALPix file's ``Header/hpx_inds`` is not a 1-D,
        non-empty integer array of distinct pixels inside ``[0, npix)`` with
        one entry per component of ``Data/stokes``, or if the conventions
        record is not one this build reads.
    """
    if not os.path.isfile(filename) or not h5py_module().is_hdf5(filename):
        return _Skyh5Header(conventions=None, native=False)
    source = f"pyradiosky file {filename!r}"
    with open_skyh5(filename, source=source) as handle:
        conventions = read_skyh5_conventions(handle, source=source)
        native = NATIVE_MATERIALIZATION_ATTRIBUTE in handle.attrs
        header = _Skyh5Header(conventions=conventions, native=native)

        def required(name: str, needed_by: str = "a skyh5 file") -> Any:
            return require_dataset(handle, name, source=source, needed_by=needed_by)

        component_type = read_text(
            required("Header/component_type"),
            name="Header/component_type",
            source=source,
        )
        spectral_type = read_text(
            required("Header/spectral_type"), name="Header/spectral_type", source=source
        )
        for name in ("Header/Nfreqs", "Header/Ncomponents"):
            _ = read_integer(required(name), name=name, source=source)
        stokes = required("Data/stokes")
        needed_by = f"a spectral_type {spectral_type!r} file"
        if spectral_type in ("full", "subband"):
            _ = required("Header/freq_array", needed_by)
        elif spectral_type == "spectral_index":
            _ = required("Header/spectral_index", needed_by)
            _ = required("Header/reference_frequency", needed_by)
        if "freq_array" in handle["Header"]:
            _ = read_frequency_hz(
                required("Header/freq_array"), name="Header/freq_array", source=source
            )
        require_stated_frame(handle, source=source)
        if component_type == "point":
            _ = required("Header/name", "a point-source skyh5 file")
        if component_type != "healpix":
            return header

        source = f"pyradiosky HEALPix file {filename!r}"
        # Before pyradiosky reads it: pyradiosky reads a file without a frame
        # as ICRS, and refuses a frame name not in lower case without naming
        # the file.
        _ = read_healpix_frame(handle, source=source)
        nside = read_nside(handle, source=source)
        hpx_order = read_hpx_order(handle, source=source)
        hpx_inds = np.asarray(required("Header/hpx_inds", "a HEALPix skyh5 file")[()])
        stokes_shape = tuple(stokes.shape)
        _ = parse_skyh5_healpix_unit(
            stokes.attrs.get("unit"), source=f"{source} stokes unit"
        )

    require_integer_hpx_inds(hpx_inds, source=source)
    validate_hpx_inds(hpx_inds, nside=nside, hpx_order=hpx_order, source=source)
    # Only a (4, Nfreqs, Ncomponents) array has a pixel axis to compare:
    # pyradiosky also reads a one-pixel sky stored without that axis.
    if len(stokes_shape) == 3:
        require_one_row_per_hpx_ind(stokes_shape[-1], hpx_inds.size, source=source)
    return header


def _frequency_sorted_healpix(psky: Any, filename: str) -> Any:
    """Return ``psky`` with its frequency axis in strictly ascending order.

    pyradiosky's ``at_frequencies`` selects ``full``-spectrum channels in the
    file's stored order but labels them with the requested order, so a
    non-ascending file evaluated at ascending observation frequencies would
    have its channels silently mislabelled. Sorting the file axis first (as
    the point branch does for its spectrum) makes the selection order and the
    label order agree for every spectral type.

    Every pyradiosky parameter declared with an ``Nfreqs`` axis (``freq_array``,
    ``freq_edge_array``, ``stokes``, ``stokes_error``, ``beam_amp``,
    ``frame_coherency``) is reordered together by one stable permutation. A
    file that is already ascending, or carries no multi-channel frequency
    axis, is returned unchanged (the same object), so it loads exactly as
    before.

    Raises
    ------
    ValueError
        If the file's frequencies are not finite and positive, or if two
        channels are at most 1 Hz apart: no channel can then be chosen
        unambiguously for that frequency.
    """
    freq_array = getattr(psky, "freq_array", None)
    if freq_array is None or np.size(freq_array) < 2:
        return psky
    file_freqs = validate_frequency_axis(
        np.asarray(to_value(freq_array, _HERTZ), dtype=np.float64),
        label=f"pyradiosky HEALPix file {filename!r} frequencies",
        ascending=False,
    )
    require_distinct_channels(
        file_freqs, source=f"pyradiosky HEALPix file {filename!r}"
    )
    order = np.argsort(file_freqs, kind="stable")
    if np.array_equal(order, np.arange(order.size)):
        return psky

    sorted_psky = _take_channels(psky, order)
    logger.info(
        "pyradiosky HEALPix file %s stores its %d channels out of frequency "
        "order; sorted them into ascending order before evaluation.",
        filename,
        order.size,
    )
    return sorted_psky


def _take_channels(psky: Any, index: np.ndarray) -> Any:
    """A copy of ``psky`` holding the channels ``index``, in that order.

    Every pyradiosky parameter declared with an ``Nfreqs`` axis is indexed
    together, and ``Nfreqs`` follows.
    """
    taken = psky.copy()
    for attr in taken:
        param = getattr(taken, attr)
        form = getattr(param, "form", None)
        if not isinstance(form, tuple) or "Nfreqs" not in form:
            continue
        if param.value is None:
            continue
        axis = form.index("Nfreqs")
        selector = (slice(None),) * axis + (np.asarray(index),)
        param.value = param.value[selector]
    taken.Nfreqs = int(np.size(index))
    taken.check()
    return taken


def _require_subband_request(
    file_grid: np.ndarray, requested: np.ndarray, source: str
) -> None:
    """Refuse what pyradiosky's cubic rule cannot do, in the D10 terms.

    The same checks the point route's resampling makes: out-of-band frequencies
    raise :class:`OffGridFrequencyError` naming the rules, and a file of fewer
    than 4 channels names the rules that need fewer.
    """
    outside = (requested < file_grid[0]) | (requested > file_grid[-1])
    if np.any(outside):
        shown = ", ".join(f"{float(f):.17g}" for f in requested[outside][:8])
        raise OffGridFrequencyError(
            f"{source} is a 'subband' file sampled from {float(file_grid[0]):.17g} "
            f"to {float(file_grid[-1]):.17g} Hz; [{shown}] Hz lie(s) outside it. "
            "pyradiosky's cubic rule does not extrapolate: declare "
            "frequency_resampling (cubic, loglog or nearest) with "
            "frequency_extrapolation: true to extend past the band."
        )
    if file_grid.size < 4:
        raise ValueError(
            f"{source} is a 'subband' file of {file_grid.size} channel(s); "
            "pyradiosky's cubic rule needs at least 4. Declare a rule that needs "
            "fewer (loglog needs 2, nearest 1) as frequency_resampling instead."
        )


def _evaluated_at_frequencies(psky: Any, obs_freqs: np.ndarray, filename: str) -> Any:
    """Return ``psky.at_frequencies(obs_freqs)``, naming the file in errors."""
    try:
        return psky.at_frequencies(obs_freqs * _HERTZ, inplace=False)
    except MemoryError:
        raise
    except Exception as exc:  # pyradiosky and scipy raise unrelated types
        n_channels = int(np.size(psky.freq_array)) if psky.freq_array is not None else 0
        hint = (
            " pyradiosky interpolates a 'subband' sky with a cubic spline, which "
            f"needs at least 4 channels; this file has {n_channels}."
            if psky.spectral_type == "subband" and n_channels < 4
            else ""
        )
        raise ValueError(
            f"pyradiosky HEALPix file {filename!r} (spectral_type "
            f"{psky.spectral_type!r}) could not be evaluated at the requested "
            f"frequencies: {exc}{hint}"
        ) from exc


def _load_pyradiosky_healpix(
    psky: Any,
    filename: str,
    frequencies: Sequence[float] | np.ndarray | None,
    brightness_conversion: str,
    precision: PrecisionConfig,
    region: SkyRegion | None = None,
    memmap_path: str | None = None,
    *,
    file_temperature_law: FileTemperatureLaw = "rayleigh_jeans",
    cmb_temperature_k: float | None = None,
    header: _Skyh5Header | None = None,
    provenance: SkyProvenance | None = None,
    frequency_resampling: str | None = None,
    frequency_extrapolation: bool = False,
    frequency_match_tolerance_hz: float = FREQUENCY_MATCH_TOLERANCE_HZ,
) -> SkyModel:
    """
    Load a pyradiosky HEALPix sky model as multi-frequency HEALPix maps.

    This is called internally by ``load_pyradiosky_file()`` when the file
    has ``component_type='healpix'``.

    Parameters
    ----------
    psky : pyradiosky.SkyModel
        Already-read pyradiosky SkyModel with ``component_type='healpix'``.
    filename : str
        Original file path (for logging and model_name).
    frequencies : np.ndarray or None
        Explicit observation frequencies in Hz.
    brightness_conversion : str
        Conversion method: "planck" or "rayleigh-jeans".
    precision : PrecisionConfig
        Precision configuration.

    Returns
    -------
    SkyModel
        Sky model in healpix_map mode.

    Raises
    ------
    ValueError
        If frequencies cannot be determined.
    """
    source = f"pyradiosky HEALPix file {filename!r}"
    header = header if header is not None else _Skyh5Header(None, False)

    # --- A file written through RadioSim's native polarization route ---
    # Its record is verified (a retired -U profile is refused) and restored
    # exactly as load_skyh5 restores it; with loader options the record's
    # tangent frame and channel order are carried onto the loaded payload.
    native_owner = None
    if header.native:
        native_owner = restore_native_healpix(filename)
        healpix_dtype = np.dtype(precision.sky_model.get_dtype("healpix_maps"))
        frequencies_kept = frequencies is None or (
            np.shape(frequencies) == native_owner.frequencies.shape
            and np.array_equal(
                np.asarray(frequencies, dtype=np.float64), native_owner.frequencies
            )
        )
        if (
            frequencies_kept
            and frequency_resampling is None
            and region is None
            and memmap_path is None
            and file_temperature_law == "rayleigh_jeans"
            and brightness_conversion == "rayleigh-jeans"
            and healpix_dtype == np.dtype(np.float64)
        ):
            return _with_provenance(
                SkyModel(
                    healpix=native_owner,
                    model_name=f"pyradiosky:{os.path.basename(filename)}",
                    brightness_conversion=BrightnessConversion.RAYLEIGH_JEANS,
                    precision=precision,
                ),
                provenance,
            )

    # --- Put the file's channels in ascending frequency order ---
    # Done before any channel is selected or labelled, so both the explicit
    # and the file-axis paths below see the same ordered axis.
    psky = _frequency_sorted_healpix(psky, filename)

    # --- Determine the frequencies to evaluate at (owner decision D10) ---
    # The file's own (sorted) frequency array remains authoritative when the
    # caller does not provide an explicit materialization axis. A 'full' file
    # is matched by RadioSim's rule (absolute tolerance, no relative slack),
    # never by pyradiosky's own isclose; a 'subband' file is interpolated with
    # pyradiosky's cubic rule; a declared resampling evaluates the file grid
    # and resamples afterwards.
    requested = (
        None
        if frequencies is None
        else validate_observation_frequencies(
            frequencies,
            label="load_pyradiosky_file frequencies",
        )
    )
    sampled = (
        psky.spectral_type in ("full", "subband")
        and psky.freq_array is not None
        and len(psky.freq_array) > 0
    )
    file_grid = (
        validate_observation_frequencies(
            to_value(psky.freq_array, _HERTZ),
            label=f"pyradiosky HEALPix file {filename!r} frequencies",
        )
        if sampled
        else None
    )
    evaluate = True
    if frequency_resampling is not None:
        if file_grid is None:
            raise ValueError(
                f"{source} has spectral_type {psky.spectral_type!r} and no sampled "
                "grid: frequency_resampling applies only to a 'full' or "
                "'subband' file."
            )
        obs_freqs = file_grid
        evaluate = False
    elif requested is not None and psky.spectral_type == "full":
        assert file_grid is not None
        index = match_channel_indices(
            file_grid,
            requested,
            tolerance_hz=frequency_match_tolerance_hz,
            label=source,
        )
        psky = _take_channels(psky, index)
        obs_freqs = file_grid[index]
        evaluate = False
    elif requested is not None:
        if psky.spectral_type == "subband":
            assert file_grid is not None
            _require_subband_request(file_grid, requested, source)
        obs_freqs = requested
    elif file_grid is not None:
        obs_freqs = file_grid
        evaluate = False
    else:
        raise ValueError(
            f"Cannot determine observation frequencies for pyradiosky HEALPix file "
            f"{filename!r} with spectral_type='{psky.spectral_type}'. "
            "Provide 'frequencies' explicitly."
        )

    n_freq = len(obs_freqs)
    nside = psky.nside

    logger.info(
        f"Loading pyradiosky HEALPix file: {n_freq} frequencies "
        f"({obs_freqs[0] / 1e6:.1f}\u2013{obs_freqs[-1] / 1e6:.1f} MHz), "
        f"nside={nside}, from {filename}"
    )

    # --- Evaluate stokes at observation frequencies ---
    psky_eval = (
        _evaluated_at_frequencies(psky, obs_freqs, filename) if evaluate else psky
    )

    # --- Convert units to Kelvin ---
    # The declared stokes unit is parsed with astropy.units: any temperature
    # unit (K, mK, uK) is scaled onto K in float64, whatever the stored dtype,
    # and any surface-brightness unit (Jy/sr with any SI prefix) goes through
    # the Rayleigh-Jeans conversion. ``skyh5_multifile`` does the same
    # arithmetic. Anything else is rejected.
    stokes_unit = parse_brightness_unit(
        getattr(psky_eval.stokes, "unit", None),
        allowed=HEALPIX_STOKES_UNIT_KINDS,
        source=f"pyradiosky HEALPix file {filename!r} stokes unit",
    )
    refuse_law_on_rayleigh_jeans_file(
        file_temperature_law,
        radiosim_record=header.conventions is not None or header.native,
        surface_brightness=stokes_unit.kind == "Jy/sr",
        source=source,
    )
    # shape: (n_stokes, Nfreqs, Ncomponents)
    if stokes_unit.kind == "Jy/sr":
        stokes_data = surface_brightness_to_kelvin(
            psky_eval.stokes.value,
            scale=stokes_unit.exact_scale,
            freq_hz=obs_freqs[:, np.newaxis],
        )
    else:
        stokes_data = np.asarray(psky_eval.stokes.value)
        if stokes_unit.scale != 1.0:
            stokes_data = scale_by_unit(stokes_data, stokes_unit.scale)

    # --- The file's temperature law, then the held Stokes-I label ---
    if file_temperature_law != "rayleigh_jeans" or brightness_conversion == "planck":
        stokes_data = apply_file_laws(
            stokes_data,
            obs_freqs,
            file_temperature_law=file_temperature_law,
            cmb_temperature_k=cmb_temperature_k,
            brightness_conversion=brightness_conversion,
            source=source,
        )

    # --- Determine coordinate frame and pixel handling ---
    coordinate_frame = "icrs"
    if hasattr(psky_eval, "frame") and psky_eval.frame is not None:
        coordinate_frame = healpix_coordinate_frame(
            psky_eval.frame, source=f"pyradiosky HEALPix file {filename!r}"
        )

    # The file's own pixel ordering is kept: a NESTED file loads as a NEST
    # HealpixData, so a save_skyh5/load_skyh5 round trip preserves ordering.
    ordering = ordering_from_hpx_order(getattr(psky_eval, "hpx_order", None))

    # Check for sparse map (partial sky)
    hpx_inds = None
    if hasattr(psky_eval, "hpx_inds") and psky_eval.hpx_inds is not None:
        hpx_inds = np.asarray(psky_eval.hpx_inds)

    # --- Extract Stokes and build full-sky maps ---
    # pyradiosky always stores four Stokes rows; a Q/U pair, or V, that is
    # exactly zero everywhere is dropped so an I-only map stays I-only.
    n_stokes_avail = stokes_data.shape[0]
    has_pol, has_v = (
        nonzero_polarization(stokes_data) if n_stokes_avail == 4 else (False, False)
    )

    pix = None
    if hpx_inds is not None:
        pix = np.array(hpx_inds, copy=True)

    npix = hp.nside2npix(nside)
    builder_hpx_inds = (
        pix if pix is not None and (len(pix) < npix or region is not None) else None
    )

    def _ring_ordered_row(data_1d: np.ndarray) -> np.ndarray:
        return ordered_row(
            data_1d,
            builder_handles_scatter=builder_hpx_inds is not None,
            pix=pix,
            npix=npix,
            # Rows stay in the file's native ordering; never reorder to RING.
            is_nested=False,
        )

    def _iter_stokes_rows():
        for fi in range(n_freq):
            i_row = extract_stokes_component(stokes_data[:, fi, :], "I", n_stokes_avail)
            if i_row is None:
                raise ValueError("pyradiosky HEALPix data is missing Stokes I.")
            i_map = _ring_ordered_row(i_row)
            q_map = (
                _ring_ordered_row(
                    extract_stokes_component(stokes_data[:, fi, :], "Q", n_stokes_avail)
                )
                if has_pol
                else None
            )
            u_map = (
                _ring_ordered_row(
                    extract_stokes_component(stokes_data[:, fi, :], "U", n_stokes_avail)
                )
                if has_pol
                else None
            )
            v_row = (
                extract_stokes_component(stokes_data[:, fi, :], "V", n_stokes_avail)
                if has_v
                else None
            )
            v_map = _ring_ordered_row(v_row) if v_row is not None else None
            yield (i_map, q_map, u_map, v_map)

    healpix = build_healpix_from_stokes_cube(
        stokes_rows=_iter_stokes_rows(),
        nside=nside,
        frequencies=obs_freqs,
        coordinate_frame=coordinate_frame,
        hpx_inds=builder_hpx_inds,
        region=region,
        precision=precision,
        memmap_path=memmap_path,
        ordering=ordering,
    )

    model_name = f"pyradiosky:{os.path.basename(filename)}"
    stokes_label = "I" + ("QU" if has_pol else "") + ("V" if has_v else "")
    logger.info(
        f"pyradiosky HEALPix loaded: {healpix.n_pixels} pixels \u00d7 {n_freq} frequencies, "
        f"stokes={stokes_label}"
    )

    sky_model = SkyModel(
        healpix=healpix,
        model_name=model_name,
        brightness_conversion=brightness_conversion,
        precision=precision,
    )
    if native_owner is not None:
        sky_model = _carry_native_record(
            sky_model,
            native_owner,
            restore_order=frequencies is None,
            source=source,
        )
    sky_model = _with_provenance(sky_model, provenance)
    if frequency_resampling is not None or (
        requested is not None and psky.spectral_type == "full"
    ):
        return place_on_observation_grid(
            sky_model,
            requested,
            frequency_resampling=frequency_resampling,
            frequency_extrapolation=frequency_extrapolation,
            tolerance_hz=frequency_match_tolerance_hz,
            label=_subband_label(filename),
        )
    if requested is not None and psky.spectral_type == "subband":
        return _record_pyradiosky_subband(sky_model, filename, file_grid)
    return sky_model


def restore_native_healpix(filename: str) -> Any:
    """Verify a native skyh5 file's record and return its restored payload.

    The record and the file's Stokes words are checked against each other
    exactly as ``load_skyh5`` checks them; a file written with the retired
    ``-U`` profile is refused. The payload comes back with its identity, its
    canonical tangent polarization frame and its saved channel order.
    """
    from ..containers._native_interchange import (
        from_pyradiosky_with_materialization,
        load_native_pyradiosky_export,
    )

    return from_pyradiosky_with_materialization(load_native_pyradiosky_export(filename))


def _carry_native_record(
    sky_model: SkyModel, native_owner: Any, *, restore_order: bool, source: str
) -> SkyModel:
    """Give a loaded payload the native record's frame and channel order.

    ``restore_order`` puts the channels back in the order they were saved in
    (the native record's), as ``load_skyh5`` does. A payload that keeps
    linear polarization gets the record's canonical tangent frame and a fresh
    canonical identity of its own words.
    """
    healpix = sky_model.healpix
    assert healpix is not None
    if restore_order:
        healpix = reorder_healpix_channels(
            healpix, native_owner.frequencies, source=source
        )
        sky_model = sky_model.replace(healpix=healpix)
    frame = native_owner.tangent_polarization_frame
    if frame is None or healpix.q_maps is None:
        return sky_model
    from ..containers._polarization_materialization import (
        complete_model_native_identity,
    )

    return complete_model_native_identity(
        with_explicit_pixel_ids(sky_model),
        source_profile="radiosim_ne_iau_v1",
        tangent_frame=frame,
    )


def with_explicit_pixel_ids(sky_model: SkyModel) -> SkyModel:
    """Return ``sky_model`` with its HEALPix pixel IDs written out.

    The native skyh5 writer stores explicit pixel IDs, so a payload that will
    carry the native identity gets them before it is bound: a full-sky map
    whose IDs are implicit gets ``0 .. npix-1`` (the IDs ``load_skyh5``
    returns for the same file). Explicit IDs are kept as they are.
    """
    healpix = sky_model.healpix
    assert healpix is not None
    if healpix.hpx_inds is not None:
        return sky_model
    return sky_model.replace(
        healpix=healpix.replace(hpx_inds=np.arange(healpix.maps.shape[-1], dtype="<i8"))
    )


def reorder_healpix_channels(
    healpix: Any, frequencies: np.ndarray, *, source: str
) -> Any:
    """Return ``healpix`` with its channels in the order of ``frequencies``.

    ``frequencies`` must be a permutation of the payload's own channel
    frequencies (exactly equal values); the maps of every Stokes parameter
    move with their channel.
    """
    current = np.asarray(healpix.frequencies, dtype=np.float64)
    target = np.asarray(frequencies, dtype=np.float64)
    if np.array_equal(current, target):
        return healpix
    order = np.argsort(current, kind="stable")
    position = order[np.searchsorted(current[order], target)]
    if target.shape != current.shape or not np.array_equal(current[position], target):
        raise ValueError(
            f"{source}: the native record's channels {target.tolist()} Hz are "
            f"not the loaded channels {current.tolist()} Hz."
        )
    changes: dict[str, Any] = {
        "maps": healpix.maps[position],
        "frequencies": healpix.frequencies[position],
    }
    for name in ("q_maps", "u_maps", "v_maps"):
        maps = getattr(healpix, name)
        if maps is not None:
            changes[name] = maps[position]
    return healpix.replace(**changes)
