"""Serialization helpers for SkyModel (SkyH5 via pyradiosky).

Extracted from model.py to keep SkyModel focused on data access.
"""

from __future__ import annotations

import importlib
import logging
import warnings
from typing import TYPE_CHECKING, Any, cast

import numpy as np

if TYPE_CHECKING:
    from radiosim.core.precision import PrecisionConfig

    from ..containers import SkyProvenance
    from ..containers.constants import BrightnessConversion
    from ..containers.healpix import HealpixData
    from ..containers.model import SkyModel

logger = logging.getLogger(__name__)

# astropy ships no type stubs: its units and SkyCoord enter as ``Any`` here.
u: Any = importlib.import_module("astropy.units")
SkyCoord: Any = importlib.import_module("astropy.coordinates").SkyCoord

# Schema version of the ``radiosim_provenance`` HDF5 attribute payload. Bump
# this when the on-disk provenance encoding changes incompatibly; readers warn
# on a missing or unrecognised version so drift surfaces instead of silently
# producing a half-decoded SkyProvenance.
PROVENANCE_SCHEMA_VERSION = 1

#: HDF5 group that ``save_skyh5`` adds for a point payload whose spectrum
#: pyradiosky cannot hold (a piecewise power law, validity bounds, an
#: independent polarization table), and its schema literal.
NATIVE_POINT_SPECTRUM_GROUP = "radiosim_point_spectrum"
NATIVE_POINT_SPECTRUM_SCHEMA = "radiosim.point-spectrum.v1"


def _resolve_serialization_format(
    sky: SkyModel,
    representation: Any,
) -> Any:
    from ..containers.model import SkyFormat

    if representation is not None:
        target = (
            SkyFormat(representation)
            if isinstance(representation, str)
            else representation
        )
        if target not in sky.formats:
            raise ValueError(
                f"Cannot serialize as {target.value!r}; payload is not available. "
                f"Available: {[fmt.value for fmt in sky.formats]}"
            )
        return target
    if len(sky.formats) == 1:
        return next(iter(sky.formats))
    raise ValueError(
        "SkyModel contains both point and HEALPix payloads. "
        "Pass representation='point_sources' or representation='healpix_map' "
        "to to_pyradiosky() or save_skyh5()."
    )


def _sanitize_extra_column(values: np.ndarray, name: str | None = None) -> np.ndarray:
    """Convert metadata columns to pyradiosky-friendly array dtypes.

    Object columns that are uniformly string-like or uniformly numeric are
    converted losslessly.  A column that mixes string and numeric (or other)
    types cannot be represented as a single non-object pyradiosky array, so it
    is stringified — and a :class:`UserWarning` is emitted, because that path
    loses the original element types.
    """
    arr = np.asarray(values)
    if arr.dtype.kind != "O":
        return arr

    flat = arr.tolist()
    present = [value for value in flat if value is not None]
    if not present:
        return np.full(len(arr), "", dtype=str)
    if all(isinstance(value, (str, bytes, np.str_)) for value in present):
        return np.asarray(
            ["" if value is None else str(value) for value in flat],
            dtype=str,
        )
    if all(
        isinstance(
            value,
            (
                bool,
                int,
                float,
                np.bool_,
                np.integer,
                np.floating,
            ),
        )
        for value in present
    ):
        return np.asarray(
            [np.nan if value is None else float(value) for value in flat],
            dtype=np.float64,
        )
    label = f" {name!r}" if name is not None else ""
    warnings.warn(
        f"to_pyradiosky: extra metadata column{label} mixes string and numeric "
        "(or other) types; stringifying every element to fit pyradiosky's "
        "extra_column storage. Original element types are not recoverable on "
        "round-trip.",
        UserWarning,
        stacklevel=2,
    )
    return np.asarray(
        ["" if value is None else str(value) for value in flat],
        dtype=str,
    )


def _warn_dropped_point_fields(point: Any) -> list[str]:
    """Warn about point-source physics that the pyradiosky export cannot carry.

    pyradiosky's point model has no representation for Faraday rotation
    measure or Gaussian morphology, and (absent a per-channel spectrum, which
    is exported losslessly as ``spectral_type="full"``) it cannot carry the
    higher-order terms of a log-polynomial spectral model.  These fields are
    silently lost on export today; this surfaces them as an explicit warning
    naming exactly what was dropped.

    Returns the list of dropped field labels (also useful for tests).
    """
    dropped: list[str] = []

    polarization = getattr(point, "polarization", None)
    rotation_measure = (
        polarization.rotation_measure if polarization is not None else None
    )
    if rotation_measure is not None and np.any(rotation_measure != 0):
        dropped.append("rotation measure (RM)")

    morphology = getattr(point, "morphology", None)
    major_arcsec = morphology.major_arcsec if morphology is not None else None
    if major_arcsec is not None and np.any(major_arcsec > 0):
        dropped.append("Gaussian morphology")

    # Higher-order spectral terms only survive via the per-channel ("full")
    # export path; with no spectrum we collapse to a single power-law index.
    if point.spectrum is None:
        spectral_coeffs = getattr(point, "spectral_coeffs", None)
        if spectral_coeffs is not None and spectral_coeffs.shape[1] > 1:
            dropped.append("higher-order (log-polynomial) spectral coefficients")

    if dropped:
        warnings.warn(
            "to_pyradiosky: dropping point-source fields not representable in "
            f"pyradiosky: {', '.join(dropped)}. Use "
            "radiosim.core.sky.write_bbs() for lossless export.",
            UserWarning,
            stacklevel=2,
        )
    return dropped


def to_pyradiosky(sky: SkyModel, representation: Any = None) -> Any:
    """Convert a SkyModel to a pyradiosky.SkyModel for serialization.

    ``representation`` is required when both point and HEALPix payloads
    are populated. Selected native attachments are validated against the actual
    model context, then exported through the P1-to-E materialization chain as
    a theta/phi ``pyradiosky.SkyModel``. That object is the wrapped endpoint,
    not a convention-preserving file: ``save_skyh5`` writes the transfer
    attribute. Raw unbound exports and explicit hybrid point selection retain
    their existing behavior.

    Exclude mutation or rebinding through all payload, frequency-axis and
    pixel-ID aliases throughout this call. Read-only flags and shared backing
    storage do not establish a coherent concurrent snapshot.
    """
    # pyradiosky ships no type stubs.
    PyRadioSkyModel: Any = importlib.import_module("pyradiosky").SkyModel

    from ..containers.constants import BrightnessConversion
    from ..containers.model import SkyFormat
    from ..support.temperature_laws import planck_to_rayleigh_jeans_temperature

    target = _resolve_serialization_format(sky, representation)

    if target == SkyFormat.HEALPIX:
        if sky.healpix is None:
            raise ValueError("Cannot serialize missing HEALPix SkyModel payload.")
        healpix = sky.healpix
        healpix.validate_polarization_materialization(
            brightness_conversion=sky.brightness_conversion
        )
        if healpix.polarization_materialization is not None:
            from ..containers._native_interchange import (
                to_pyradiosky_with_materialization,
            )

            return to_pyradiosky_with_materialization(
                _native_owner_for_export(sky)
            ).model
        healpix_maps = healpix.maps
        nside = healpix.nside
        observation_frequencies = healpix.frequencies
        npix = healpix.n_pixels
        sorted_indices = np.argsort(observation_frequencies)
        sorted_freqs = observation_frequencies[sorted_indices]
        n_freq = len(sorted_freqs)

        # Honor the model's storage precision instead of forcing float32 — a
        # user on PrecisionConfig.extended() would otherwise silently
        # lose half their mantissa on every HEALPix round-trip.
        stokes_arr = np.zeros((4, n_freq, npix), dtype=healpix_maps.dtype)
        q_maps = healpix.q_maps
        u_maps = healpix.u_maps
        v_maps = healpix.v_maps
        # A skyh5 file's kelvin are Rayleigh-Jeans, as pyradiosky defines
        # them. A Planck Stokes I is written as the Rayleigh-Jeans temperature
        # of the same intensity (Q/U/V are Rayleigh-Jeans already); the label
        # goes into the conventions record save_skyh5 writes.
        i_rows: np.ndarray = healpix_maps
        if sky.brightness_conversion == BrightnessConversion.PLANCK:
            i_rows = planck_to_rayleigh_jeans_temperature(
                healpix_maps,
                observation_frequencies,
                context=(
                    f"to_pyradiosky, model {sky.model_name or 'unnamed'!r} "
                    "(brightness_conversion='planck'), Stokes I"
                ),
            )
        for out_i, src_i in enumerate(sorted_indices):
            stokes_arr[0, out_i, :] = i_rows[src_i]
            if q_maps is not None:
                stokes_arr[1, out_i, :] = q_maps[src_i]
            if u_maps is not None:
                stokes_arr[2, out_i, :] = u_maps[src_i]
            if v_maps is not None:
                stokes_arr[3, out_i, :] = v_maps[src_i]

        astropy_coordinates: Any = importlib.import_module("astropy.coordinates")
        ICRS: Any = astropy_coordinates.ICRS
        Galactic: Any = astropy_coordinates.Galactic

        from ..support.healpix_geometry import pyradiosky_hpx_order

        frame = Galactic() if healpix.coordinate_frame == "galactic" else ICRS()

        return PyRadioSkyModel(
            nside=nside,
            hpx_order=pyradiosky_hpx_order(healpix.ordering),
            hpx_inds=(
                healpix.hpx_inds if healpix.hpx_inds is not None else np.arange(npix)
            ),
            stokes=stokes_arr * u.K,
            spectral_type="full",
            freq_array=sorted_freqs * u.Hz,
            component_type="healpix",
            frame=frame,
            history=f"RadioSim SkyModel: {sky.model_name or 'unknown'}, "
            f"brightness_conversion={sky.brightness_conversion.value}; stored "
            "kelvin are Rayleigh-Jeans",
        )

    if sky.point is not None and not sky.point.is_empty:
        point = sky.point
        n = point.n_sources
        metadata = point.metadata
        source_name = metadata.source_name if metadata is not None else None
        if source_name is not None:
            names = np.asarray(
                ["" if value is None else str(value) for value in source_name],
                dtype=str,
            )
        else:
            names = np.full(n, "", dtype=str)

        skycoord = SkyCoord(
            ra=point.ra_rad, dec=point.dec_rad, unit="rad", frame="icrs"
        )

        extra_column_dict = {
            name: _sanitize_extra_column(values, name)
            for name, values in (
                metadata.extra_columns.items() if metadata is not None else ()
            )
        }
        source_id = metadata.source_id if metadata is not None else None
        if source_id is not None and "source_id" not in extra_column_dict:
            extra_column_dict["source_id"] = _sanitize_extra_column(
                source_id, "source_id"
            )

        point.reject_ordinary_polynomial("to_pyradiosky")
        point.reject_fixed_polarization("to_pyradiosky")
        point.reject_piecewise_spectrum("to_pyradiosky")
        point.reject_polarization_table("to_pyradiosky")
        # A table stated polarization_from_reference='fractional' is written
        # with its Q, U and V made explicit, so no polarization is dropped.
        point = point.with_explicit_polarization()
        _ = _warn_dropped_point_fields(point)

        common = {
            "name": names,
            "skycoord": skycoord,
            "component_type": "point",
            "extra_column_dict": extra_column_dict or None,
            "history": (
                f"RadioSim SkyModel: {sky.model_name or 'unknown'}, "
                f"brightness_conversion={sky.brightness_conversion}"
            ),
        }

        spectrum = point.spectrum
        if spectrum is not None:
            # Lossless multi-frequency export: pyradiosky supports a per-channel
            # ("full") spectral type for point components, so emit the whole
            # Stokes-flux table instead of collapsing it to a power-law index.
            sorted_indices = np.argsort(spectrum.frequencies)
            sorted_freqs = spectrum.frequencies[sorted_indices]
            n_freq = len(sorted_freqs)
            stokes_arr = np.zeros((4, n_freq, n), dtype=spectrum.flux.dtype)
            stokes_arr[0] = spectrum.flux[sorted_indices]
            if spectrum.stokes_q is not None:
                stokes_arr[1] = spectrum.stokes_q[sorted_indices]
            if spectrum.stokes_u is not None:
                stokes_arr[2] = spectrum.stokes_u[sorted_indices]
            if spectrum.stokes_v is not None:
                stokes_arr[3] = spectrum.stokes_v[sorted_indices]
            return PyRadioSkyModel(
                stokes=stokes_arr * u.Jy,
                spectral_type="full",
                freq_array=sorted_freqs * u.Hz,
                **common,
            )

        stokes_arr = np.zeros((4, 1, n), dtype=np.float64)
        stokes_arr[0, 0, :] = point.flux
        stokes_arr[1, 0, :] = point.stokes_q
        stokes_arr[2, 0, :] = point.stokes_u
        stokes_arr[3, 0, :] = point.stokes_v

        # Each row's own reference frequency, 0 Hz on a row that needs none
        # (PointSourceData requires one value per source).
        ref_freq_arr = point.ref_freq * u.Hz

        return PyRadioSkyModel(
            stokes=stokes_arr * u.Jy,
            spectral_type="spectral_index",
            spectral_index=point.spectral_index.copy(),
            reference_frequency=ref_freq_arr,
            **common,
        )

    raise ValueError("Cannot save an empty SkyModel (no sources or maps).")


def save_skyh5(
    sky: SkyModel,
    filename: str,
    *,
    representation: Any = None,
    clobber: bool = False,
    compression: str | None = "gzip",
) -> None:
    """Save a SkyModel to SkyH5 format (HDF5 via pyradiosky).

    Parameters
    ----------
    sky : SkyModel
        The model to save.
    filename : str
        Output file path (typically ``*.skyh5``).
    representation : SkyFormat or str, optional
        Required when both point-source and HEALPix payloads are present.
    clobber : bool, default False
        Overwrite an existing file.
    compression : str or None, default "gzip"
        HDF5 compression for data arrays.

    Notes
    -----
    Selected native attachments are validated against the actual model
    context, then written through the staged native skyh5 path. An existing
    destination is refused even when ``clobber=True``; compression is ignored
    because the native writer contract does not gzip the Stokes cube. The
    full-call alias exclusion documented by ``to_pyradiosky`` also applies
    here through completion of the write.

    Point-source fields that pyradiosky cannot represent (rotation measure,
    Gaussian morphology, higher-order log-polynomial spectral terms) are
    dropped; ``to_pyradiosky`` emits a ``UserWarning`` naming exactly what was
    lost. Use ``radiosim.core.sky.write_bbs()`` for lossless export.

    A point payload with a piecewise power-law spectrum, validity bounds or
    an independent polarization table is written in full: the pyradiosky
    tables hold each source's reference Stokes values and the index of the
    segment that holds its reference frequency, and the HDF5 group
    ``radiosim_point_spectrum`` (schema ``radiosim.point-spectrum.v1``,
    documented in the sky-model user guide) holds the breaks, segment
    indices, bounds, the polarization table with its Faraday declaration,
    and the rotation measure. ``load_skyh5`` restores all of it; a reader
    that ignores the group sees only the reference-segment power law.
    """
    from ..containers.model import SkyFormat

    target = _resolve_serialization_format(sky, representation)
    wrote_native = False
    native_point = None
    if (
        target == SkyFormat.POINT_SOURCES
        and sky.point is not None
        and sky.point.requires_frequency_evaluation()
    ):
        # pyradiosky holds the base power law (each piecewise row at its
        # reference segment's index); the full spectrum and the rotation
        # measure go into the native group written below, which load_skyh5
        # restores. The file is refused rather than written without it.
        native_point = sky.point
        base = native_point._rebuilt(  # pyright: ignore[reportPrivateUsage]
            piecewise=None, polarization_table=None, polarization=None
        )
        psky = to_pyradiosky(sky.replace(point=base), representation=representation)
        psky.write_skyh5(filename, clobber=clobber, data_compression=compression)
        _write_native_point_spectrum(filename, native_point)
        wrote_native = True
    if target == SkyFormat.HEALPIX:
        if sky.healpix is None:
            raise ValueError("Cannot serialize missing HEALPix SkyModel payload.")
        healpix = sky.healpix
        healpix.validate_polarization_materialization(
            brightness_conversion=sky.brightness_conversion
        )
        if healpix.polarization_materialization is not None:
            from ..containers._native_interchange import (
                save_native_pyradiosky_export,
                to_pyradiosky_with_materialization,
            )

            export = to_pyradiosky_with_materialization(_native_owner_for_export(sky))
            save_native_pyradiosky_export(export, filename)
            wrote_native = True
    if not wrote_native:
        psky = to_pyradiosky(sky, representation=representation)
        psky.write_skyh5(filename, clobber=clobber, data_compression=compression)

    # Stash SkyProvenance as a JSON-encoded HDF5 root attribute so that
    # round-tripping a source-subtracted Haslam template (or any sky with
    # tagged provenance) preserves the source_subtraction / monopole /
    # completeness metadata that pyradiosky does not model.  Non-radiosim
    # readers ignore the attribute; our load_skyh5 reads it back below.
    import json

    h5py: Any = importlib.import_module("h5py")

    payload = {
        "_schema": PROVENANCE_SCHEMA_VERSION,
        "provenance": sky.provenance.to_dict(),
    }
    with h5py.File(filename, "a") as fh:
        fh.attrs["radiosim_provenance"] = json.dumps(payload)

    # Every route records the Stokes U convention, the pyradiosky version it
    # was validated against, the law of the stored kelvin and the model's
    # Stokes-I label; every reader checks it.
    from ..loaders._skyh5_conventions import write_skyh5_conventions

    write_skyh5_conventions(filename, brightness_conversion=sky.brightness_conversion)

    logger.info(f"SkyModel saved to {filename}")


def _rebound_native_model(
    sky: SkyModel,
    *,
    maps: np.ndarray,
    brightness_conversion: BrightnessConversion,
    widen: bool = False,
) -> SkyModel:
    """``sky`` with new Stokes-I words and the native identity bound afresh.

    The native identity is a digest of the payload words, so a payload whose
    words change cannot keep it: the copy is built without the attachment or
    its frame (a native frame needs the evidence) and given a new canonical
    identity under the same tangent frame and source profile. ``widen`` holds
    every Stokes map as float64 under double precision (the native file's
    words); a float32 map widens exactly.
    """
    from radiosim.core.precision import PrecisionConfig

    from ..containers._polarization_materialization import (
        complete_model_native_identity,
    )
    from ..containers.healpix import HealpixData

    healpix = sky.healpix
    assert healpix is not None
    fields = {
        name: getattr(healpix, name)
        for name in HealpixData._REPLACE_FIELDS  # pyright: ignore[reportPrivateUsage]
        if name not in ("polarization_materialization", "tangent_polarization_frame")
    }
    fields["maps"] = maps
    fields["i_brightness_conversion"] = brightness_conversion.value
    # SkyModel.replace guards the attachment too, so the copy is built from
    # the model's own replace fields.
    model_fields: dict[str, Any] = {
        name: getattr(sky, name)
        for name in sky._REPLACE_FIELDS  # pyright: ignore[reportPrivateUsage]
    }
    if widen:
        for name in ("maps", "q_maps", "u_maps", "v_maps"):
            if fields[name] is not None:
                fields[name] = np.asarray(fields[name], dtype=np.float64)
        model_fields["precision"] = PrecisionConfig.double()
    model_fields["healpix"] = HealpixData(**fields)
    model_fields["brightness_conversion"] = brightness_conversion
    plain = type(sky)(**model_fields)
    return complete_model_native_identity(
        plain,
        source_profile="radiosim_ne_iau_v1",
        tangent_frame=healpix.tangent_polarization_frame,
    )


def _native_owner_for_export(sky: SkyModel) -> HealpixData:
    """The native HEALPix owner to write: float64 Rayleigh-Jeans kelvin.

    A skyh5 file holds Rayleigh-Jeans kelvin, and the native writer stores
    float64 words. A Planck-held native map is exported as the Rayleigh-Jeans
    temperature of the same intensity (Q, U and V are Rayleigh-Jeans already
    and pass unchanged); ``load_skyh5`` reads the ``planck`` label from the
    conventions record and converts back. A float32 map is widened to float64,
    which is exact. Either way the native identity is bound afresh to the
    written words. A map wider than float64 is refused: narrowing it would
    lose bits the native identity is meant to pin.
    """
    from ..containers.constants import BrightnessConversion
    from ..support.temperature_laws import planck_to_rayleigh_jeans_temperature

    healpix = sky.healpix
    assert healpix is not None
    planck = sky.brightness_conversion == BrightnessConversion.PLANCK
    dtypes = {
        np.dtype(array.dtype)
        for array in (healpix.maps, healpix.q_maps, healpix.u_maps, healpix.v_maps)
        if array is not None
    }
    if any(dtype.itemsize > 8 for dtype in dtypes):
        raise ValueError(
            f"save_skyh5: model {sky.model_name or 'unnamed'!r} carries the native "
            f"polarization identity on {sorted(str(d) for d in dtypes)} maps; the "
            "native skyh5 writer stores float64 and narrowing would lose bits. "
            "Load the source at double precision to save it."
        )
    widen = dtypes != {np.dtype(np.float64)}
    if not planck and not widen:
        return healpix
    maps = np.asarray(healpix.maps, dtype=np.float64)
    if planck:
        maps = planck_to_rayleigh_jeans_temperature(
            maps,
            healpix.frequencies,
            context=(
                f"native skyh5 export, model {sky.model_name or 'unnamed'!r} "
                "(brightness_conversion='planck'), Stokes I"
            ),
        )
    exported = _rebound_native_model(
        sky,
        maps=maps,
        brightness_conversion=BrightnessConversion.RAYLEIGH_JEANS,
        widen=widen,
    ).healpix
    assert exported is not None
    return exported


def _native_model_held_as_planck(sky: SkyModel, *, source: str) -> SkyModel:
    """A loaded native model whose file records ``planck``, held as Planck.

    The file's Stokes I is the Rayleigh-Jeans temperature of the saved
    Planck map; it is converted back at the same intensity and the native
    identity is bound afresh to the Planck words.
    """
    from ..containers.constants import BrightnessConversion
    from ..support.temperature_laws import rayleigh_jeans_to_planck_temperature

    healpix = sky.healpix
    assert healpix is not None
    maps = rayleigh_jeans_to_planck_temperature(
        healpix.maps,
        healpix.frequencies,
        context=f"{source} (recorded brightness_conversion='planck'), Stokes I",
    )
    return _rebound_native_model(
        sky, maps=maps, brightness_conversion=BrightnessConversion.PLANCK
    )


def _named(owner: object, name: str) -> object:
    return getattr(owner, name)


_NATIVE_SKYH5_ATTRIBUTE = "radiosim_polarization_materialization"


def _has_native_skyh5_attribute(filename: str) -> bool:
    import importlib

    file_cls: Any = _named(importlib.import_module("h5py"), "File")
    try:
        handle: Any = file_cls(filename, "r")
    except OSError:
        return False
    try:
        return _NATIVE_SKYH5_ATTRIBUTE in handle.attrs
    finally:
        handle.close()


def _read_skyh5_provenance(filename: str) -> SkyProvenance | None:
    """Return the SkyProvenance stashed in ``filename`` by ``save_skyh5``.

    Returns ``None`` if the file has no radiosim-written provenance attribute
    (e.g. it was written by a different pyradiosky-based tool).
    """
    import json

    h5py: Any = importlib.import_module("h5py")

    from ..containers import SkyProvenance

    try:
        with h5py.File(filename, "r") as fh:
            raw = fh.attrs.get("radiosim_provenance")
    except OSError:
        return None
    if raw is None:
        return None
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    try:
        payload = json.loads(raw)
    except (TypeError, ValueError):
        logger.warning(
            "Failed to decode radiosim_provenance attribute in %s; provenance "
            "will be reconstructed from defaults.",
            filename,
        )
        return None
    provenance_dict = _unwrap_provenance_payload(payload, filename)
    return SkyProvenance.from_dict(provenance_dict)


def _unwrap_provenance_payload(payload: object, filename: str) -> dict[str, Any]:
    """Validate the ``_schema`` version and return the inner provenance dict.

    The ``radiosim_provenance`` attribute is a JSON object of the form
    ``{"_schema": <int>, "provenance": {...}}`` (see ``save_skyh5``).  A
    missing ``_schema`` key (e.g. a legacy or foreign payload that is itself
    the bare provenance dict) or an unrecognised version is warned about and
    decoded best-effort so a schema bump surfaces loudly instead of silently
    corrupting the round-trip.
    """
    if not isinstance(payload, dict):
        logger.warning(
            "radiosim_provenance attribute in %s is not a JSON object "
            "(got %s); attempting best-effort decode.",
            filename,
            type(payload).__name__,
        )
        return cast("dict[str, Any]", payload) if isinstance(payload, dict) else {}
    payload = cast("dict[str, Any]", payload)

    if "_schema" not in payload:
        warnings.warn(
            f"radiosim_provenance attribute in {filename!r} has no '_schema' "
            f"version field (expected {PROVENANCE_SCHEMA_VERSION}); treating the "
            "payload as an unversioned provenance dict. The file may have been "
            "written by an older or non-radiosim tool.",
            UserWarning,
            stacklevel=3,
        )
        return payload

    schema = payload["_schema"]
    if schema != PROVENANCE_SCHEMA_VERSION:
        warnings.warn(
            f"radiosim_provenance attribute in {filename!r} has unknown "
            f"_schema={schema!r} (this build understands "
            f"{PROVENANCE_SCHEMA_VERSION}); decoding best-effort, some fields "
            "may be missing or misinterpreted.",
            UserWarning,
            stacklevel=3,
        )

    inner: object = payload.get("provenance")
    if not isinstance(inner, dict):
        logger.warning(
            "radiosim_provenance attribute in %s is missing its 'provenance' "
            "body; provenance will be reconstructed from defaults.",
            filename,
        )
        return {}
    return cast("dict[str, Any]", inner)


def load_skyh5(
    filename: str,
    *,
    precision: PrecisionConfig,
    **kwargs: Any,
) -> SkyModel:
    """Load a SkyModel from a SkyH5 file.

    Convenience wrapper around load_pyradiosky_file().  When the file was
    written by ``save_skyh5``, the SkyProvenance round-trips via the
    ``radiosim_provenance`` HDF5 root attribute; for files written by other
    tools the provenance falls back to whatever pyradiosky/loader defaults
    produce.

    Files carrying ``radiosim_polarization_materialization`` are restored
    through the identity-preserving native import. That path requires float64
    HEALPix storage and does not accept loader kwargs.

    A file written by ``save_skyh5`` carries the ``radiosim_skyh5_conventions``
    record (see :mod:`radiosim.core.sky.loaders._skyh5_conventions`), which is
    checked. Its ``brightness_conversion`` restores the saved Stokes-I label:
    a ``planck`` map, stored as the Rayleigh-Jeans temperature of the same
    intensity, comes back as the Planck temperature of that intensity. A
    ``brightness_conversion`` keyword that differs from the recorded label is
    refused.
    """
    from ..containers.constants import BrightnessConversion
    from ..containers.model import SkyModel
    from ..loaders._skyh5_conventions import read_skyh5_conventions_from_file
    from ..loaders.pyradiosky import load_pyradiosky_file

    conventions = read_skyh5_conventions_from_file(
        filename, source=f"load_skyh5 {filename!r}"
    )
    native = _has_native_skyh5_attribute(filename)
    if native and kwargs:
        raise ValueError("native skyh5 load does not accept loader kwargs")
    if conventions is not None:
        recorded = conventions.brightness_conversion
        requested = kwargs.get("brightness_conversion")
        if (
            requested is not None
            and str(getattr(requested, "value", requested)) != recorded
        ):
            raise ValueError(
                f"load_skyh5 {filename!r}: the file records the Stokes-I label "
                f"{recorded!r} of the model it was saved from, and "
                f"brightness_conversion={requested!r} was requested. load_skyh5 "
                "restores the recorded label; use load_pyradiosky_file to hold "
                "the map under another label."
            )
        if recorded != "rayleigh-jeans" and not native:
            kwargs = {**kwargs, "brightness_conversion": recorded}

    if native:
        healpix_dtype = np.dtype(precision.sky_model.get_dtype("healpix_maps"))
        if healpix_dtype != np.dtype(np.float64):
            raise ValueError("native skyh5 requires float64 HEALPix storage")
        from ..containers._native_interchange import (
            from_pyradiosky_with_materialization,
            load_native_pyradiosky_export,
        )

        export = load_native_pyradiosky_export(filename)
        healpix = from_pyradiosky_with_materialization(export)
        sky = SkyModel(
            healpix=healpix,
            precision=precision,
            brightness_conversion=BrightnessConversion.RAYLEIGH_JEANS,
        )
        if conventions is not None and conventions.brightness_conversion == "planck":
            sky = _native_model_held_as_planck(sky, source=f"load_skyh5 {filename!r}")
        stashed = _read_skyh5_provenance(filename)
        if stashed is not None:
            sky = sky.replace(provenance=stashed)
        return sky

    native_point = _read_native_point_spectrum(filename)
    if native_point is not None and kwargs:
        raise ValueError(
            f"{filename!r} carries a native point spectrum "
            f"({NATIVE_POINT_SPECTRUM_GROUP}); load it without loader kwargs, "
            "which could change its rows."
        )
    sky = load_pyradiosky_file(
        filename, filetype="skyh5", precision=precision, **kwargs
    )
    if native_point is not None:
        sky = sky.replace(
            point=_attach_native_point_spectrum(sky, native_point, filename)
        )
    stashed = _read_skyh5_provenance(filename)
    if stashed is not None:
        sky = sky.replace(provenance=stashed)
    return sky


_NATIVE_POINT_DATASETS = (
    "break_frequencies",
    "segment_indices",
    "lower_bound_hz",
    "upper_bound_hz",
    "table_frequencies",
    "table_stokes_q",
    "table_stokes_u",
    "table_stokes_v",
    "table_faraday_rotation",
    "rotation_measure",
)


def _write_native_point_spectrum(filename: str, point: Any) -> None:
    """Write the ``radiosim_point_spectrum`` group of a point payload.

    Every dataset is per source in file row order. Piecewise tables are
    NaN-padded float64; bounds are float64 with NaN for no bound; the
    polarization table is NaN-padded (frequencies float64, Stokes in the
    stored dtype) with its declaration as UTF-8 strings (``""`` on rows
    without a table); the rotation measure is float64 (zero when absent).
    """
    import importlib

    h5py: Any = importlib.import_module("h5py")

    n = point.n_sources
    piecewise = point.piecewise
    table = point.polarization_table
    rotation = (
        np.zeros(n)
        if point.polarization is None
        else np.asarray(point.polarization.rotation_measure, dtype=np.float64)
    )
    data: dict[str, np.ndarray] = {"rotation_measure": rotation}
    if piecewise is not None:
        data.update(
            break_frequencies=piecewise.break_frequencies,
            segment_indices=piecewise.segment_indices,
            lower_bound_hz=piecewise.lower_bound_hz,
            upper_bound_hz=piecewise.upper_bound_hz,
        )
    if table is not None:
        data.update(
            table_frequencies=table.frequencies,
            table_stokes_q=np.asarray(table.stokes_q),
            table_stokes_u=np.asarray(table.stokes_u),
            table_stokes_v=np.asarray(table.stokes_v),
        )
    with h5py.File(filename, "a") as fh:
        group = fh.create_group(NATIVE_POINT_SPECTRUM_GROUP)
        group.attrs["schema"] = NATIVE_POINT_SPECTRUM_SCHEMA
        group.attrs["n_sources"] = n
        for name, values in data.items():
            _ = group.create_dataset(name, data=values)
        if table is not None:
            _ = group.create_dataset(
                "table_faraday_rotation",
                data=np.asarray(table.faraday_rotation, dtype=object),
                dtype=h5py.string_dtype("utf-8"),
            )


def _read_native_point_spectrum(filename: str) -> dict[str, Any] | None:
    """Read the ``radiosim_point_spectrum`` group, or ``None`` if absent."""
    import importlib

    h5py: Any = importlib.import_module("h5py")

    try:
        handle = h5py.File(filename, "r")
    except OSError:
        return None
    with handle as fh:
        if NATIVE_POINT_SPECTRUM_GROUP not in fh:
            return None
        group: Any = fh[NATIVE_POINT_SPECTRUM_GROUP]
        schema = group.attrs.get("schema")
        if isinstance(schema, bytes):
            schema = schema.decode("utf-8")
        if schema != NATIVE_POINT_SPECTRUM_SCHEMA:
            raise ValueError(
                f"{filename!r}: {NATIVE_POINT_SPECTRUM_GROUP} has schema "
                f"{schema!r}; this build reads {NATIVE_POINT_SPECTRUM_SCHEMA!r}."
            )
        names: list[str] = [str(name) for name in group]
        unknown = set(names) - set(_NATIVE_POINT_DATASETS)
        if unknown:
            raise ValueError(
                f"{filename!r}: {NATIVE_POINT_SPECTRUM_GROUP} holds unknown "
                f"datasets {sorted(unknown)}."
            )
        payload: dict[str, Any] = {"n_sources": int(group.attrs["n_sources"])}
        for name in names:
            if name == "table_faraday_rotation":
                payload[name] = np.asarray(group[name].asstr()[()], dtype=str)
            else:
                payload[name] = np.asarray(group[name][()])
        return payload


def _attach_native_point_spectrum(
    sky: SkyModel, payload: dict[str, Any], filename: str
) -> Any:
    """Return the loaded point payload with its native spectrum restored."""
    from ..containers.point import (
        PointPiecewiseSpectrum,
        PointPolarization,
        PointPolarizationTable,
    )

    point = sky.point
    if point is None or point.n_sources != payload["n_sources"]:
        raise ValueError(
            f"{filename!r}: {NATIVE_POINT_SPECTRUM_GROUP} describes "
            f"{payload['n_sources']} sources, the pyradiosky tables "
            f"{0 if point is None else point.n_sources}."
        )
    piecewise = None
    if "break_frequencies" in payload:
        piecewise = PointPiecewiseSpectrum(
            break_frequencies=payload["break_frequencies"],
            segment_indices=payload["segment_indices"],
            lower_bound_hz=payload["lower_bound_hz"],
            upper_bound_hz=payload["upper_bound_hz"],
        )
    table = None
    if "table_frequencies" in payload:
        flux_dtype = point.flux.dtype
        table = PointPolarizationTable(
            frequencies=payload["table_frequencies"],
            stokes_q=np.asarray(payload["table_stokes_q"], dtype=flux_dtype),
            stokes_u=np.asarray(payload["table_stokes_u"], dtype=flux_dtype),
            stokes_v=np.asarray(payload["table_stokes_v"], dtype=flux_dtype),
            faraday_rotation=payload["table_faraday_rotation"],
        )
    rotation = np.asarray(payload["rotation_measure"], dtype=np.float64)
    return point._rebuilt(  # pyright: ignore[reportPrivateUsage]
        piecewise=piecewise,
        polarization_table=table,
        polarization=(
            PointPolarization(rotation_measure=rotation)
            if bool(np.any(rotation != 0))
            else None
        ),
    )
