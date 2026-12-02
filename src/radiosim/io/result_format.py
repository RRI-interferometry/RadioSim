"""Typed canonical result formats and exact final-path normalization."""

from __future__ import annotations

import stat
from collections.abc import Sequence
from enum import Enum
from importlib.util import find_spec
from pathlib import Path
from typing import TYPE_CHECKING

from radiosim.io.atomic_paths import normalize_path, require_writable_location
from radiosim.io.result_errors import (
    OptionalResultDependencyError,
    OutputPathError,
    OverwriteRefusedError,
    UnsafeOutputDirectoryError,
)

if TYPE_CHECKING:
    from radiosim.core.instrument import ResolvedInstrument


class ResultFormat(str, Enum):
    """The four exact canonical result output formats."""

    HDF5 = "hdf5"
    SUMMARY_JSON = "summary_json"
    MS = "ms"
    UVFITS = "uvfits"

    @property
    def extension(self) -> str:
        """Return the one canonical extension for this format."""
        return {
            ResultFormat.HDF5: ".h5",
            ResultFormat.SUMMARY_JSON: ".summary.json",
            ResultFormat.MS: ".ms",
            ResultFormat.UVFITS: ".uvfits",
        }[self]


def require_result_format(value: object) -> ResultFormat:
    """Require an exact enum value at Python API boundaries."""
    if type(value) is not ResultFormat:
        raise TypeError("format must be a ResultFormat")
    return value


def default_result_name(format: ResultFormat) -> str:
    """Return the artifact name used when a caller names no output path."""
    return "visibilities" + require_result_format(format).extension


def _format_named_by(name: str) -> ResultFormat | None:
    """Return the format whose extension ends ``name``, if any."""
    for candidate in ResultFormat:
        if name.lower().endswith(candidate.extension):
            return candidate
    return None


def _extension_advice(path: Path, format: ResultFormat) -> str:
    """Name a path that ``format`` accepts, and the format this path names."""
    named = _format_named_by(path.name)
    stem = path.name
    for extension in (*(item.extension for item in ResultFormat), ".json", ".hdf5"):
        if stem.lower().endswith(extension):
            stem = stem[: -len(extension)]
            break
    stem = stem.replace(".", "_").strip("_") or "result"
    advice = f"use a name like {stem + format.extension!r}"
    if named is not None and named is not format:
        advice += f", or format {named.value!r}"
    return advice


def normalize_result_path(value: str | Path, format: ResultFormat) -> Path:
    """Normalize a final artifact path and append only a missing extension.

    A name the format's writer would refuse is refused here too: the HDF5, MS
    and UVFITS writers accept one dot only, the one of their extension.
    """
    typed_format = require_result_format(format)
    path = normalize_path(value, field_name="path")
    if path.name in {"", ".", ".."}:
        raise OutputPathError(f"output path has no artifact name: {path}")
    extension = typed_format.extension
    if path.name.endswith(extension):
        one_dot = typed_format is not ResultFormat.SUMMARY_JSON
        if one_dot and path.suffixes != [extension]:
            raise OutputPathError(
                f"output path must use one exact {extension} extension: {path} "
                f"({_extension_advice(path, typed_format)})"
            )
        return path
    if path.suffixes:
        raise OutputPathError(
            f"output path extension conflicts with format "
            f"{typed_format.value!r}; expected {extension}: {path} "
            f"({_extension_advice(path, typed_format)})"
        )
    return path.with_name(path.name + extension)


def require_result_dependencies(format: ResultFormat) -> None:
    """Fail before path mutation when one requested dependency is unavailable."""
    typed_format = require_result_format(format)
    dependencies = {
        ResultFormat.HDF5: (("h5py", "h5py"),),
        ResultFormat.MS: (("pyuvdata", "pyuvdata"), ("casacore", "python-casacore")),
        ResultFormat.UVFITS: (
            ("pyuvdata", "pyuvdata"),
            ("astropy.io.fits", "astropy"),
        ),
    }.get(typed_format, ())
    for module_name, package_name in dependencies:
        if find_spec(module_name) is None:
            raise OptionalResultDependencyError(
                f"{typed_format.value} output requires missing package "
                f"{package_name}; install the documented result-output dependencies"
            )


def require_result_representation(
    format: ResultFormat,
    *,
    frequencies_hz: Sequence[float],
    channel_widths_hz: Sequence[float],
    instrument: ResolvedInstrument | None = None,
) -> None:
    """Refuse a run whose result one format cannot hold, before it is computed.

    This applies the writer's own rules to what is known before a run: the
    frequency axis, and the instrument when ``instrument`` is given.  UVFITS is
    the format with such rules.  What depends on the computed cube (non-finite
    samples, autocorrelations that are not real) is still decided by the
    writer.

    Raises
    ------
    FormatRepresentationError
        Naming every rule that the axes and the instrument break.
    """
    if require_result_format(format) is not ResultFormat.UVFITS:
        return
    from radiosim.io.uvfits import (
        raise_uvfits_failures,
        uvfits_channel_failures,
        uvfits_instrument_failures,
        warn_uvfits_antenna_numbers,
    )

    failures: list[str] = []
    if instrument is not None:
        failures.extend(uvfits_instrument_failures(instrument))
        warn_uvfits_antenna_numbers(instrument)
    failures.extend(uvfits_channel_failures(frequencies_hz, channel_widths_hz))
    raise_uvfits_failures(failures)


def preflight_result_target(
    value: str | Path,
    format: ResultFormat,
    *,
    overwrite: object,
) -> Path:
    """Validate one exact final target without importing a writer or mutating."""
    if type(overwrite) is not bool:
        raise TypeError("overwrite must be a boolean")
    typed_format = require_result_format(format)
    path = normalize_result_path(value, typed_format)
    current = Path(path.anchor)
    for component in path.parent.parts[1:]:
        current = current / component
        try:
            status = current.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(status.st_mode) or not stat.S_ISDIR(status.st_mode):
            raise UnsafeOutputDirectoryError(
                f"result output ancestor is unsafe: {current}"
            )
    try:
        status = path.lstat()
    except FileNotFoundError:
        require_writable_location(path)
        return path
    if stat.S_ISLNK(status.st_mode):
        raise OutputPathError(f"output target is a symbolic link: {path}")
    expected_directory = typed_format is ResultFormat.MS
    if expected_directory and not stat.S_ISDIR(status.st_mode):
        raise OutputPathError(f"MS output target is not a directory: {path}")
    if not expected_directory and not stat.S_ISREG(status.st_mode):
        raise OutputPathError(f"file output target is not a regular file: {path}")
    if not overwrite:
        raise OverwriteRefusedError(f"output target already exists: {path}")
    require_writable_location(path)
    return path


__all__ = ["ResultFormat"]
