"""Reading rules the two skyh5 loaders share.

``pyradiosky_file`` reads a file through pyradiosky; ``skyh5_multifile`` reads
the header (and a HEALPix payload) with h5py and a point payload through
pyradiosky. Both apply the rules here, so they read, interpret and refuse a
file's entries, frames, channels and units alike. The differences that remain
(channels per file, file names, and the ordering of a NESTED map) are listed in the sky-model user
guide under "What the skyh5 loaders accept". The shared rules:

* an entry the file must store is refused by name when it is missing, is a
  group instead of a dataset, or holds a value of the wrong kind;
* a text entry may be a fixed-length or a variable-length HDF5 string, and
  ``Header/history`` (which carries no sky data) may be absent;
* ``Header/hpx_order`` is optional and then ``'ring'``, as in pyradiosky;
* a HEALPix frame is looked up where pyradiosky looks for it, current and
  older file layouts alike; it must be ``icrs`` or ``galactic`` in lower case,
  and a file that states none is refused;
* a sampled point file's fallback ``spectral_index``, which only code that
  drops the sampled spectrum reads, is :func:`fallback_spectral_index`;
* ``Data/stokes`` units are read as astropy reads them, then in the spellings
  :func:`~radiosim.core.sky.support.brightness.parse_brightness_unit` adds.

Every error about the contents of a file is a ``ValueError`` that starts with
``source``, which names the loader and the file. A temporary copy that cannot
be made raises :class:`TemporaryCopyError` (an ``OSError``) instead.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from importlib import import_module
from typing import Any, cast

import numpy as np
import numpy.typing as npt

from ..support.brightness import (
    HEALPIX_STOKES_UNIT_KINDS,
    ParsedBrightnessUnit,
    parse_brightness_unit,
)
from ..support.healpix_geometry import ordering_from_hpx_order
from ..support.healpy import lazy_healpy as hp
from ..support.quantities import to_value

# astropy ships no type information; loaded by name it is typed ``Any``.
u: Any = import_module("astropy.units")

_HERTZ = u.Unit("Hz")
_JANSKY = u.Unit("Jy")

#: HEALPix frames RadioSim stores. ``str`` equality, never containment:
#: ``'galactic' in 'supergalactic'`` is true.
_HEALPIX_FRAMES: tuple[str, ...] = ("icrs", "galactic")


def h5py_module() -> Any:
    """Import ``h5py`` on demand with a friendly error (optional dependency)."""
    try:
        return import_module("h5py")
    except ImportError as exc:
        raise ImportError(
            "Reading skyh5 files requires the optional 'h5py' package. "
            "Install it with `pip install h5py`."
        ) from exc


@contextmanager
def open_skyh5(filename: str, *, source: str) -> Iterator[Any]:
    """Open ``filename`` for reading; refuse a file that is not HDF5."""
    h5 = h5py_module()
    # A missing or unreadable file keeps its own OSError, which names it.
    with open(filename, "rb"):
        pass
    if not h5.is_hdf5(filename):
        raise ValueError(f"{source} is not an HDF5 file, so it is not a skyh5 file.")
    with h5.File(filename, "r") as handle:
        yield handle


# --------------------------------------------------------------------------- #
# Single entries
# --------------------------------------------------------------------------- #


def has_entry(handle: Any, name: str) -> bool:
    """Whether ``handle`` stores the dataset or group ``name``."""
    node = handle
    for part in name.split("/"):
        if not hasattr(node, "keys") or part not in node:
            return False
        node = node[part]
    return True


def require_dataset(handle: Any, name: str, *, source: str, needed_by: str) -> Any:
    """Return the dataset ``name``; refuse a missing entry or a group by name.

    ``needed_by`` completes "which ... must store" in the error message.
    """
    if not has_entry(handle, name):
        raise ValueError(
            f"{source} has no {name}, which {needed_by} must store. The file is "
            "incomplete; rewrite it."
        )
    node = handle[name]
    if not hasattr(node, "shape"):
        raise ValueError(f"{source} stores {name} as a group, not as a dataset.")
    return node


def read_text(dataset: Any, *, name: str, source: str) -> str:
    """Read one text entry, stored as a fixed- or variable-length string."""
    value: Any = dataset[()]
    if isinstance(value, np.ndarray) and value.size == 1:
        value = value.reshape(-1)[0]
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, str):
        return value
    raise ValueError(f"{source} {name} is not a text entry; got {value!r}.")


def read_integer(dataset: Any, *, name: str, source: str) -> int:
    """Read one integer entry; a number that is not whole is refused."""
    stored: Any = dataset[()]
    value: Any = stored
    if isinstance(stored, np.ndarray):
        array = cast("npt.NDArray[Any]", stored)
        if array.size == 1 and array.dtype.kind in "biuf":
            value = array.reshape(-1)[0]  # int() of a 1-element array is deprecated
    try:
        number = int(value)
        whole = isinstance(value, bytes | str) or bool(np.all(value == number))
    except (TypeError, ValueError, OverflowError):
        whole, number = False, 0
    if not whole:
        raise ValueError(f"{source} {name} must be one integer; got {value!r}.")
    return number


def read_frequency_hz(
    dataset: Any, *, name: str, source: str
) -> npt.NDArray[np.float64]:
    """Read a skyh5 header frequency dataset and express it in hertz.

    pyradiosky writes ``freq_array`` as a ``Quantity`` in whatever unit the
    writer used and records that unit in the dataset's ``unit`` attribute.
    The stored number is meaningless without it, so this mirrors pyradiosky's
    own reader: a missing attribute, an unparseable unit, or a unit that is
    not convertible to hertz is rejected rather than assumed to be hertz, and
    so are a structured unit (``(Hz, Hz)``) and a logarithmic one
    (``dex(Hz)``). The conversion goes through ``Quantity.to_value(u.Hz)``
    exactly as pyradiosky's reader and ``load_pyradiosky_file`` do, so both
    loaders give identical bytes. A value stored without an axis is one
    channel, as pyradiosky reads it.
    """
    if "unit" not in dataset.attrs:
        raise ValueError(
            f"{source} {name} has no 'unit' "
            "attribute. skyh5 stores frequencies as a quantity in the unit "
            "they were written in, so the number cannot be read without it "
            "(pyradiosky rejects such a file too). Rewrite the file with a "
            "frequency unit."
        )
    raw_unit = _attribute_text(dataset.attrs["unit"])
    try:
        unit: Any = u.Unit(raw_unit)
    except (ValueError, TypeError) as exc:
        raise ValueError(
            f"{source} {name} unit {raw_unit!r} is not a recognised astropy unit."
        ) from exc
    not_hertz = f"{source} {name} unit {raw_unit!r} is not convertible to Hz."
    if isinstance(unit, u.FunctionUnitBase | u.StructuredUnit):
        raise ValueError(not_hertz)
    try:
        values = np.atleast_1d(np.asarray(dataset[()], dtype=np.float64))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{source} {name} does not hold numbers.") from exc
    try:
        return np.asarray(to_value(values * unit, _HERTZ), dtype=np.float64)
    except u.UnitConversionError as exc:
        raise ValueError(not_hertz) from exc


def read_nside(handle: Any, *, source: str) -> int:
    """Read ``Header/nside``; refuse a value that is not a HEALPix NSIDE."""
    name = "Header/nside"
    nside = read_integer(
        require_dataset(handle, name, source=source, needed_by="a HEALPix skyh5 file"),
        name=name,
        source=source,
    )
    # Powers of two only, as HealpixData requires in either ordering.
    if nside < 1 or not hp.isnsideok(nside, nest=True):
        raise ValueError(
            f"{source} {name} must be a HEALPix NSIDE (a power of 2); got {nside}."
        )
    return nside


def read_hpx_order(handle: Any, *, source: str) -> str:
    """Return ``'ring'`` or ``'nested'``; a file without the entry is RING.

    pyradiosky treats ``Header/hpx_order`` as optional, defaults it to
    ``'ring'``, ignores its case and refuses any other value.
    """
    name = "Header/hpx_order"
    if not has_entry(handle, name):
        return "ring"
    stored = read_text(
        require_dataset(handle, name, source=source, needed_by="a HEALPix skyh5 file"),
        name=name,
        source=source,
    )
    try:
        _ = ordering_from_hpx_order(stored)
    except ValueError as exc:
        raise ValueError(
            f"{source} {name} must be 'ring' or 'nested'; got {stored!r}."
        ) from exc
    return stored.lower()


# --------------------------------------------------------------------------- #
# Coordinate frames
# --------------------------------------------------------------------------- #


def healpix_coordinate_frame(name: Any, *, source: str) -> str:
    """Return the ``HealpixData`` frame a stored frame name stands for.

    Only ICRS and Galactic maps can be stored; any other frame, including
    those whose name contains ``galactic`` (``supergalactic``,
    ``galacticlsr``), is refused. The name must be written as pyradiosky
    writes it and as astropy knows it, in lower case: ``ICRS`` or
    ``Galactic`` is refused by name, in both skyh5 loaders.
    """
    stated = str(name)
    frame = stated.lower()
    if frame in _HEALPIX_FRAMES and stated != frame:
        raise ValueError(
            f"{source} names its HEALPix coordinate frame {stated!r}, which is not "
            f"in lower case. pyradiosky and astropy know only {frame!r}; rewrite "
            "the frame name in lower case."
        )
    if frame not in _HEALPIX_FRAMES:
        raise ValueError(
            f"{source} stores its HEALPix map in the coordinate frame {stated!r}. "
            "RadioSim reads HEALPix files in ICRS or Galactic only; rewrite the "
            "file in one of them."
        )
    return frame


def _group_frame(handle: Any, group: str, *, source: str) -> str:
    """Read ``<group>/frame``, which pyradiosky always writes."""
    name = f"{group}/frame"
    return read_text(
        require_dataset(handle, name, source=source, needed_by=f"a {group} group"),
        name=name,
        source=source,
    )


def require_stated_frame(handle: Any, *, source: str) -> None:
    """Refuse a ``hpx_frame`` or ``skycoord`` group that states no frame.

    pyradiosky reads such a group as ICRS without a warning.
    """
    for group in ("Header/hpx_frame", "Header/skycoord"):
        if has_entry(handle, group) and not hasattr(handle[group], "shape"):
            _ = _group_frame(handle, group, source=source)


def read_healpix_frame(handle: Any, *, source: str) -> str:
    """Return a HEALPix file's coordinate frame, ``'icrs'`` or ``'galactic'``.

    The frame is looked up in pyradiosky's order: the ``Header/hpx_frame``
    group of current files; the ``Header/hpx_frame`` text and then the
    ``Header/frame`` text of older ones. A file with none of them is refused
    by name; pyradiosky would read it as ICRS.
    """
    group = "Header/hpx_frame"
    if has_entry(handle, group):
        if hasattr(handle[group], "shape"):
            frame = read_text(handle[group], name=group, source=source)
        else:
            frame = _group_frame(handle, group, source=source)
    elif has_entry(handle, "Header/frame"):
        name = "Header/frame"
        frame = read_text(
            require_dataset(
                handle, name, source=source, needed_by="a HEALPix skyh5 file"
            ),
            name=name,
            source=source,
        )
    else:
        raise ValueError(
            f"{source} states no coordinate frame: it has no Header/hpx_frame "
            "(the group pyradiosky writes, with a 'frame' entry) and no "
            "Header/frame. RadioSim does not assume one; rewrite the file with "
            "its frame ('icrs' or 'galactic')."
        )
    return healpix_coordinate_frame(frame, source=source)


# --------------------------------------------------------------------------- #
# Brightness and flux-density units
# --------------------------------------------------------------------------- #


def _attribute_text(value: Any) -> str:
    """Return an HDF5 attribute as text."""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def skyh5_healpix_unit(raw_unit: Any, *, source: str) -> Any:
    """Return the unit a HEALPix ``Data/stokes`` ``unit`` attribute declares.

    pyradiosky writes ``str(unit)`` and reads it back with astropy, so astropy's
    reading of the attribute is the file's unit (``MK`` is megakelvin). A
    spelling astropy cannot read as a temperature or a surface brightness is
    returned as text, for :func:`parse_brightness_unit` to match against the
    spellings it adds (``JY/SR``, ``K_RJ``, ...) or to refuse. Structured and
    logarithmic units (``dex(K)``) are refused here.
    """
    text = _attribute_text(raw_unit)
    try:
        unit: Any = u.Unit(text)
    except (ValueError, TypeError):
        return text
    if isinstance(unit, u.FunctionUnitBase | u.StructuredUnit):
        raise ValueError(
            f"{source}: unit {text!r} is not a supported brightness unit; it is "
            "structured or logarithmic."
        )
    if unit.is_equivalent(u.Unit("K")) or unit.is_equivalent(u.Unit("Jy / sr")):
        return unit
    return text


def parse_skyh5_healpix_unit(raw_unit: Any, *, source: str) -> ParsedBrightnessUnit:
    """Parse a HEALPix ``Data/stokes`` ``unit`` attribute."""
    return parse_brightness_unit(
        None if raw_unit is None else skyh5_healpix_unit(raw_unit, source=source),
        allowed=HEALPIX_STOKES_UNIT_KINDS,
        source=source,
    )


def point_stokes_to_jansky(stokes: Any, *, source: str) -> npt.NDArray[np.float64]:
    """Return a point file's Stokes values in Jy, float64.

    pyradiosky also accepts ``K sr``; RadioSim stores flux density and refuses
    it by name.
    """
    try:
        return np.asarray(to_value(stokes, _JANSKY), dtype=np.float64)
    except u.UnitConversionError as exc:
        raise ValueError(
            f"{source} stores point-source Stokes values in {stokes.unit}, which is "
            "not a flux density. Convert them to Jy first (for example with "
            "pyradiosky's kelvin_to_jansky) and rewrite the file."
        ) from exc


# --------------------------------------------------------------------------- #
# Reading through pyradiosky
# --------------------------------------------------------------------------- #


def fallback_spectral_index(
    flux_jy: npt.ArrayLike, frequencies_hz: npt.ArrayLike
) -> npt.NDArray[np.float64]:
    """Each source's one-number index for a sampled Stokes I spectrum.

    ``flux_jy`` is ``(n_freq, n_sources)`` on ascending ``frequencies_hz``.
    The index is the log-log slope between the lowest and the highest channel
    where the two fluxes are nonzero, finite and of one sign, and 0 elsewhere
    and for a single channel. The sampled spectrum is what RadioSim evaluates;
    this number is read only where that spectrum is dropped.
    """
    flux = np.asarray(flux_jy)
    frequencies = np.asarray(frequencies_hz, dtype=np.float64)
    index = np.zeros(flux.shape[1], dtype=np.float64)
    if frequencies.size < 2:
        return index
    first = np.asarray(flux[0], dtype=np.float64)
    last = np.asarray(flux[-1], dtype=np.float64)
    usable = (
        np.isfinite(first)
        & np.isfinite(last)
        & (first != 0.0)
        & (np.sign(first) == np.sign(last))
    )
    index[usable] = np.log(first[usable] / last[usable]) / np.log(
        frequencies[0] / frequencies[-1]
    )
    return index


def _variable_length_strings(h5: Any, handle: Any) -> list[str]:
    """Names of the datasets stored as variable-length strings."""
    names: list[str] = []

    def visit(name: str, node: Any) -> None:
        if hasattr(node, "shape"):
            info = h5.check_string_dtype(node.dtype)
            if info is not None and info.length is None:
                names.append(name)

    handle.visititems(visit)
    return names


def _rewritten_stokes_units(handle: Any) -> dict[str, str]:
    """Per dataset, astropy's spelling of a HEALPix unit only RadioSim reads."""
    rewritten: dict[str, str] = {}
    if not has_entry(handle, "Header/nside"):
        return rewritten
    for name in ("Data/stokes", "Data/stokes_error", "Header/stokes_error"):
        if not has_entry(handle, name) or "unit" not in handle[name].attrs:
            continue
        raw = handle[name].attrs["unit"]
        try:
            if not isinstance(skyh5_healpix_unit(raw, source=name), str):
                continue
            parsed = parse_skyh5_healpix_unit(raw, source=name)
        except ValueError:
            continue  # not a brightness unit: reported by the loader
        canonical = "K" if parsed.kind == "K" else "Jy / sr"
        rewritten[name] = (
            canonical if parsed.scale == 1.0 else f"{parsed.scale!r} {canonical}"
        )
    return rewritten


class TemporaryCopyError(OSError):
    """The rewritten temporary copy of a skyh5 file could not be made."""


def _rewrite_copy(
    h5: Any, path: str, strings: list[str], add_history: bool, units: dict[str, str]
) -> None:
    """Rewrite, in the copy at ``path``, the entries pyradiosky cannot read."""
    with h5.File(path, "r+") as handle:
        for name in strings:
            attributes = dict(handle[name].attrs)
            text = np.asarray(handle[name][()], dtype=np.bytes_)
            del handle[name]
            # HDF5 has no zero-length string type.
            handle[name] = text if text.dtype.itemsize else text.astype("S1")
            handle[name].attrs.update(attributes)
        if add_history:
            handle["Header/history"] = np.array(b"", dtype="S1")
        for name, unit in units.items():
            handle[name].attrs["unit"] = unit


@contextmanager
def pyradiosky_readable(filename: str, *, source: str) -> Iterator[str]:
    """Yield a path pyradiosky's skyh5 reader can read ``filename`` from.

    pyradiosky's reader fails on a variable-length string, on a missing
    ``Header/history`` and on a brightness unit astropy does not spell
    (``JY/SR``, ``K_RJ``). None of these changes the sky. Such a file is
    copied whole into a new folder under :func:`tempfile.gettempdir` with
    those entries rewritten (the strings at fixed length, an empty history,
    the same unit as astropy spells it), the copy's path is yielded, and the
    folder is removed afterwards. The original file is only read. Any other
    file is yielded as it is.

    Raises
    ------
    TemporaryCopyError
        When the folder cannot be created, the file cannot be copied into it
        (read or written, for example when the temporary folder has no space
        for a copy of the file), or the copy cannot be rewritten. The message
        starts with ``source`` and names the folder.
    """
    h5 = h5py_module() if os.path.isfile(filename) else None
    if h5 is None or not h5.is_hdf5(filename):
        yield filename
        return
    with h5.File(filename, "r") as handle:
        strings = _variable_length_strings(h5, handle)
        add_history = hasattr(handle.get("Header"), "keys") and not has_entry(
            handle, "Header/history"
        )
        units = _rewritten_stokes_units(handle)
    if not strings and not add_history and not units:
        yield filename
        return
    folder = tempfile.gettempdir()
    try:
        temporary = tempfile.TemporaryDirectory()
    except OSError as exc:
        raise _copy_failed(exc, source=source, folder=folder) from exc
    with temporary as folder:
        path = os.path.join(folder, os.path.basename(filename))
        try:
            _ = shutil.copyfile(filename, path)
            _rewrite_copy(h5, path, strings, add_history, units)
        except OSError as exc:
            raise _copy_failed(exc, source=source, folder=folder) from exc
        yield path


def _copy_failed(exc: OSError, *, source: str, folder: str) -> TemporaryCopyError:
    """The error for a temporary copy that could not be made in ``folder``.

    The failure may be in reading the file or in writing the copy; the
    message covers both, and ``exc`` names the path involved.
    """
    return TemporaryCopyError(
        exc.errno,
        f"{source} must be read through a rewritten temporary copy (it has a "
        "variable-length string, no Header/history, or a unit spelling "
        f"pyradiosky does not read), and making that copy in {folder} (reading "
        f"the file or writing the copy) failed: {type(exc).__name__}: {exc}. The "
        "copy is as large as the file; if the folder lacks the space, free space "
        "there or point TMPDIR at a folder with room.",
    )


def read_with_pyradiosky(
    sky: Any, filename: str, *, source: str, filetype: str | None = None
) -> None:
    """Read ``filename`` into the pyradiosky model ``sky``, naming it in errors.

    pyradiosky reports a file it cannot read with several exception types and
    without its name. Each is raised again as a ``ValueError`` that starts with
    ``source``; errors that are not about the contents of the file (a missing
    optional package, a missing file, no permission, no memory, a temporary
    copy that could not be written) pass through.
    """
    try:
        with pyradiosky_readable(filename, source=source) as path:
            sky.read(path, filetype=filetype)
    except (
        ImportError,
        FileNotFoundError,
        PermissionError,
        MemoryError,
        TemporaryCopyError,
    ):
        raise
    except Exception as exc:  # pyradiosky and h5py raise many unrelated types
        raise ValueError(
            f"{source} could not be read by pyradiosky: {type(exc).__name__}: {exc}"
        ) from exc
