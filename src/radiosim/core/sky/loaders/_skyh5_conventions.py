"""The conventions record RadioSim writes into every skyh5 file.

``save_skyh5`` writes the root attribute ``radiosim_skyh5_conventions`` on
every route (point sources, a plain HEALPix map, and the native
polarization-materialization route). It is a JSON object with exactly these
keys::

    {
        "schema_version": "radiosim.skyh5-conventions.v1",
        "stokes_u": "iau_north_through_east",
        "tangent_basis": "file_frame_north_east",
        "validated_pyradiosky_version": "1.1.0",
        "writer_pyradiosky_version": "<pyradiosky.__version__ at write time>",
        "stored_kelvin": "rayleigh_jeans",
        "brightness_conversion": "rayleigh-jeans" | "planck",
    }

``stokes_u`` and ``tangent_basis`` state that U is the IAU position-angle
convention, North through East, in the (North, East) tangent basis of the
file's own coordinate frame. ``validated_pyradiosky_version`` is the
pyradiosky release against which that reading was measured (pyradiosky's
``coherency_calc`` treats stored U as IAU). ``stored_kelvin`` states that any
kelvin in the file are Rayleigh-Jeans, as pyradiosky defines them.
``brightness_conversion`` is the Stokes-I label the saved model carried in
memory: ``load_skyh5`` restores it (a ``planck`` map was converted to the
Rayleigh-Jeans temperature of the same intensity on save, and is converted
back on load).

Every reader (``load_skyh5``, ``pyradiosky_file``, ``skyh5_multifile``)
checks the record when it is present and refuses a file whose record this
build does not read exactly. A file without the record was written by another
tool, or by RadioSim before 2026-12-04; its U is read as IAU North through East
unless the source declares ``tangent_polarization_frame.position_angle:
north_through_west``.
"""

from __future__ import annotations

import importlib
import json
from dataclasses import dataclass
from typing import Any, Literal, cast

from ._skyh5 import h5py_module

#: Root attribute name.
SKYH5_CONVENTIONS_ATTRIBUTE = "radiosim_skyh5_conventions"
#: The one schema this build reads and writes.
SKYH5_CONVENTIONS_SCHEMA = "radiosim.skyh5-conventions.v1"
#: Stokes U convention of every skyh5 file RadioSim writes.
STOKES_U_CONVENTION = "iau_north_through_east"
#: The tangent basis that convention is stated in.
TANGENT_BASIS = "file_frame_north_east"
#: pyradiosky release the U reading was validated against.
VALIDATED_PYRADIOSKY_VERSION = "1.1.0"
#: The law of the kelvin stored in a skyh5 file.
STORED_KELVIN = "rayleigh_jeans"

_KEYS = frozenset(
    {
        "schema_version",
        "stokes_u",
        "tangent_basis",
        "validated_pyradiosky_version",
        "writer_pyradiosky_version",
        "stored_kelvin",
        "brightness_conversion",
    }
)
_LABELS = ("rayleigh-jeans", "planck")


@dataclass(frozen=True, slots=True)
class Skyh5Conventions:
    """A checked ``radiosim_skyh5_conventions`` record."""

    writer_pyradiosky_version: str
    brightness_conversion: Literal["rayleigh-jeans", "planck"]


def installed_pyradiosky_version() -> str:
    """The version string of the installed pyradiosky."""
    module: Any = importlib.import_module("pyradiosky")
    return str(module.__version__)


def conventions_attribute_text(*, brightness_conversion: str) -> str:
    """The canonical JSON text of the record for a model with this label."""
    label = str(getattr(brightness_conversion, "value", brightness_conversion))
    if label not in _LABELS:
        raise ValueError(
            f"brightness_conversion must be one of {_LABELS}, got {label!r}."
        )
    return json.dumps(
        {
            "schema_version": SKYH5_CONVENTIONS_SCHEMA,
            "stokes_u": STOKES_U_CONVENTION,
            "tangent_basis": TANGENT_BASIS,
            "validated_pyradiosky_version": VALIDATED_PYRADIOSKY_VERSION,
            "writer_pyradiosky_version": installed_pyradiosky_version(),
            "stored_kelvin": STORED_KELVIN,
            "brightness_conversion": label,
        },
        sort_keys=True,
        separators=(",", ":"),
    )


def write_skyh5_conventions(filename: str, *, brightness_conversion: str) -> None:
    """Write the record into an existing skyh5 file (replacing any record)."""
    text = conventions_attribute_text(brightness_conversion=brightness_conversion)
    with h5py_module().File(filename, "a") as handle:
        handle.attrs[SKYH5_CONVENTIONS_ATTRIBUTE] = text


def _expect(decoded: dict[str, Any], key: str, value: str, *, source: str) -> None:
    found = decoded[key]
    if found != value:
        raise ValueError(
            f"{source}: {SKYH5_CONVENTIONS_ATTRIBUTE} states {key}={found!r}; "
            f"this build reads only {key}={value!r}. The file was written under "
            "a convention RadioSim does not read; it is not reinterpreted."
        )


def parse_skyh5_conventions(raw: object, *, source: str) -> Skyh5Conventions:
    """Check one record's text and return it.

    Raises
    ------
    ValueError
        If the text is not a JSON object with exactly the documented keys, or
        if a convention, the schema or the validated pyradiosky version differs
        from what this build reads.
    """
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    if not isinstance(raw, str):
        raise ValueError(
            f"{source}: {SKYH5_CONVENTIONS_ATTRIBUTE} must be JSON text, got "
            f"{type(raw).__name__}."
        )
    try:
        decoded: object = json.loads(raw)
    except ValueError as exc:
        raise ValueError(
            f"{source}: {SKYH5_CONVENTIONS_ATTRIBUTE} is not valid JSON ({exc})."
        ) from exc
    if not isinstance(decoded, dict):
        raise ValueError(
            f"{source}: {SKYH5_CONVENTIONS_ATTRIBUTE} must be a JSON object, got "
            f"{type(decoded).__name__}."
        )
    record = cast(dict[str, Any], decoded)
    if frozenset(record) != _KEYS:
        raise ValueError(
            f"{source}: {SKYH5_CONVENTIONS_ATTRIBUTE} must hold exactly the keys "
            f"{sorted(_KEYS)}; found {sorted(record)}."
        )
    _expect(record, "schema_version", SKYH5_CONVENTIONS_SCHEMA, source=source)
    _expect(record, "stokes_u", STOKES_U_CONVENTION, source=source)
    _expect(record, "tangent_basis", TANGENT_BASIS, source=source)
    _expect(
        record,
        "validated_pyradiosky_version",
        VALIDATED_PYRADIOSKY_VERSION,
        source=source,
    )
    _expect(record, "stored_kelvin", STORED_KELVIN, source=source)
    writer = record["writer_pyradiosky_version"]
    if not isinstance(writer, str) or not writer:
        raise ValueError(
            f"{source}: {SKYH5_CONVENTIONS_ATTRIBUTE} writer_pyradiosky_version "
            f"must be a non-empty string, got {writer!r}."
        )
    label = record["brightness_conversion"]
    if label not in _LABELS:
        raise ValueError(
            f"{source}: {SKYH5_CONVENTIONS_ATTRIBUTE} brightness_conversion must "
            f"be one of {_LABELS}, got {label!r}."
        )
    return Skyh5Conventions(
        writer_pyradiosky_version=writer,
        brightness_conversion=label,
    )


def read_skyh5_conventions(handle: Any, *, source: str) -> Skyh5Conventions | None:
    """Return the checked record of an open file, or ``None`` when absent."""
    attrs = handle.attrs
    if SKYH5_CONVENTIONS_ATTRIBUTE not in attrs:
        return None
    return parse_skyh5_conventions(attrs[SKYH5_CONVENTIONS_ATTRIBUTE], source=source)


def read_skyh5_conventions_from_file(
    filename: str, *, source: str
) -> Skyh5Conventions | None:
    """Open ``filename`` and return its checked record, or ``None``."""
    h5py = h5py_module()
    if not h5py.is_hdf5(filename):
        return None
    with h5py.File(filename, "r") as handle:
        return read_skyh5_conventions(handle, source=source)


#: Root attribute of the native polarization-materialization route.
NATIVE_MATERIALIZATION_ATTRIBUTE = "radiosim_polarization_materialization"
