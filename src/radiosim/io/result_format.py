"""Typed canonical result formats and exact final-path normalization."""

from __future__ import annotations

import stat
from collections.abc import Sequence
from enum import Enum
from importlib.util import find_spec
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal, TypedDict

from radiosim.io.atomic_paths import (
    inspect_output_path,
    normalize_path,
    require_nameable_target,
    require_writable_location,
)
from radiosim.io.result_errors import (
    FormatRepresentationError,
    OptionalResultDependencyError,
    OutputPathError,
    OverwriteRefusedError,
    UnrepresentableResultDtypeError,
    UnsafeOutputDirectoryError,
)

if TYPE_CHECKING:
    from radiosim.core.instrument import ResolvedInstrument
    from radiosim.core.receptor import ResolvedReceptorSet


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


#: The formats that require ``export_pol_convention``: the two written through
#: pyuvdata, which declares the convention in the file.
EXPORT_POL_CONVENTION_FORMATS: Final = frozenset({ResultFormat.MS, ResultFormat.UVFITS})


#: The result formats that can store each visibility dtype, in enum order.
#: HDF5, Measurement Set and UVFITS store the cube as ``complex64`` or
#: ``complex128`` and refuse ``complex256`` at write; summary JSON stores no
#: visibilities (only the dtype name, the shape, the fingerprints and scalar
#: statistics), so it holds a ``complex256`` result.
RESULT_DTYPE_FORMATS: Final = {
    "complex64": tuple(ResultFormat),
    "complex128": tuple(ResultFormat),
    "complex256": (ResultFormat.SUMMARY_JSON,),
}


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


class ExportChoiceArguments(TypedDict, total=False):
    """The stated Measurement Set and UVFITS export choices, as keyword arguments."""

    export_pol_convention: Literal["sum", "avg"]
    export_feed_label_order: Literal["x_east", "x_north"]
    uvfits_antenna_numbers: Literal["keep", "add_one"]
    uvfits_precision: Literal["float32", "float64"]


def export_choice_arguments(
    export_pol_convention: Literal["sum", "avg"] | None,
    uvfits_antenna_numbers: Literal["keep", "add_one"] | None,
    uvfits_precision: Literal["float32", "float64"] | None,
    export_feed_label_order: Literal["x_east", "x_north"] | None = None,
) -> ExportChoiceArguments:
    """Return the stated export choices as keyword arguments.

    Only a stated choice is returned, so a call for another format passes no
    new argument.
    """
    choices: ExportChoiceArguments = {}
    if export_pol_convention is not None:
        choices["export_pol_convention"] = export_pol_convention
    if export_feed_label_order is not None:
        choices["export_feed_label_order"] = export_feed_label_order
    if uvfits_antenna_numbers is not None:
        choices["uvfits_antenna_numbers"] = uvfits_antenna_numbers
    if uvfits_precision is not None:
        choices["uvfits_precision"] = uvfits_precision
    return choices


def planned_result_dtype(precision: object) -> str | None:
    """Return the visibility dtype a run with ``precision`` will produce.

    The result is ``complex64`` for ``output`` precision ``float32``,
    ``complex128`` for ``float64`` and ``complex256`` for ``float128`` (the
    ``extended`` preset; a platform without ``complex256`` refuses that run at
    setup, so no run with this precision produces anything else).  Any other
    value returns ``None``, which leaves the rules that need the dtype to the
    writer.
    """
    output = getattr(precision, "output", None)
    return {
        "float32": "complex64",
        "float64": "complex128",
        "float128": "complex256",
    }.get(str(output))


def require_result_dtype(format: ResultFormat, result_dtype: str | None) -> None:
    """Refuse a format that cannot store ``result_dtype``, before the run.

    ``None`` (an unknown dtype) is left to the writer.

    Raises
    ------
    UnrepresentableResultDtypeError
        Naming the formats that can store ``result_dtype``.
    """
    typed_format = require_result_format(format)
    if result_dtype is None:
        return
    allowed = RESULT_DTYPE_FORMATS.get(result_dtype, ())
    if typed_format not in allowed:
        raise UnrepresentableResultDtypeError(
            typed_format.value,
            result_dtype,
            tuple(item.value for item in allowed),
        )


def require_result_representation(
    format: ResultFormat,
    *,
    frequencies_hz: Sequence[float],
    channel_widths_hz: Sequence[float],
    instrument: ResolvedInstrument | None = None,
    result_dtype: str | None = None,
    export_pol_convention: object = None,
    uvfits_antenna_numbers: object = None,
    uvfits_precision: object = None,
    export_feed_label_order: object = None,
    output_basis: str | None = None,
    receptors: ResolvedReceptorSet | None = None,
    beam_assignments: object = None,
) -> None:
    """Refuse a run whose result one format cannot hold, before it is computed.

    This applies the writer's own rules to what is known before a run: the
    frequency axis, the instrument when ``instrument`` is given, and the
    result dtype when ``result_dtype`` is given.  A ``complex256`` result (the
    ``extended`` output precision) is refused first for every format but
    summary JSON, by :func:`require_result_dtype`.  Measurement Set and UVFITS
    require ``export_pol_convention`` (``sum`` or ``avg``), refused for any
    other format.  UVFITS is the format with rules of its own and with two
    more stated choices: ``uvfits_antenna_numbers`` is required when the
    antenna numbers include 0 and ``uvfits_precision`` when the result is
    ``complex128``.  Both are refused for any other format.  Measurement Set
    and UVFITS also require ``export_feed_label_order`` (``x_east`` or
    ``x_north``) when ``output_basis`` is ``linear_xy`` and refuse it for
    ``circular_rl``; with ``output_basis`` ``None`` only a stated value is
    checked.  It is refused for any other format.  With ``instrument``,
    ``receptors`` and ``beam_assignments`` all given, the feed-metadata rules
    of :func:`radiosim.io.standard_visibility.export_feed_failures` apply to
    Measurement Set and UVFITS too: a ``ludwig3`` boresight moved by a
    pointing offset is refused.  A UVFITS run that passes every rule and
    writes an antenna ``fixed`` warns once, with
    :class:`radiosim.io.standard_visibility.UvfitsFixedMountWarning`, that
    CASA's importer misreads that mount.  What depends
    on the computed cube (non-finite samples, autocorrelations that are not
    real) is still decided by the writer.

    Raises
    ------
    UnrepresentableResultDtypeError
        The format cannot store ``result_dtype``.
    FormatRepresentationError
        Naming every rule that the axes and the instrument break, or every
        export choice left unsettled.
    """
    typed_format = require_result_format(format)
    require_result_dtype(typed_format, result_dtype)
    if typed_format not in EXPORT_POL_CONVENTION_FORMATS:
        if export_pol_convention is not None:
            raise FormatRepresentationError(
                "export_pol_convention applies to the ms and uvfits result "
                f"formats only, not {typed_format.value}"
            )
        if export_feed_label_order is not None:
            raise FormatRepresentationError(
                "export_feed_label_order applies to the ms and uvfits result "
                f"formats only, not {typed_format.value}"
            )
    if typed_format is not ResultFormat.UVFITS:
        if uvfits_antenna_numbers is not None or uvfits_precision is not None:
            raise FormatRepresentationError(
                "uvfits_antenna_numbers and uvfits_precision apply to the "
                f"uvfits result format only, not {typed_format.value}"
            )
        if typed_format is ResultFormat.MS:
            from radiosim.io.standard_visibility import (
                export_feed_label_order_failures,
                export_pol_convention_failures,
            )

            feed_failures = _feed_failures(instrument, receptors, beam_assignments)
            if feed_failures:
                raise FormatRepresentationError(
                    "Measurement Set feed metadata: " + "; ".join(feed_failures)
                )
            failures = export_pol_convention_failures(
                export_pol_convention
            ) + export_feed_label_order_failures(
                export_feed_label_order, polarization_basis=output_basis
            )
            if failures:
                raise FormatRepresentationError(
                    "Measurement Set export choices: " + "; ".join(failures)
                )
        return
    from radiosim.io.standard_visibility import (
        export_feed_label_order_failures,
        export_pol_convention_failures,
    )
    from radiosim.io.uvfits import (
        raise_uvfits_choice_failures,
        raise_uvfits_failures,
        uvfits_channel_failures,
        uvfits_choice_failures,
        uvfits_header_failures,
        uvfits_instrument_failures,
        warn_uvfits_antenna_numbers,
    )

    failures: list[str] = []
    if instrument is not None:
        failures.extend(uvfits_instrument_failures(instrument))
        if uvfits_precision in (None, "float32", "float64"):
            failures.extend(
                uvfits_header_failures(
                    instrument,
                    single_precision=uvfits_precision == "float32"
                    or (uvfits_precision is None and result_dtype == "complex64"),
                    uvfits_antenna_numbers=uvfits_antenna_numbers,
                )
            )
        warn_uvfits_antenna_numbers(
            instrument, uvfits_antenna_numbers=uvfits_antenna_numbers
        )
    failures.extend(uvfits_channel_failures(frequencies_hz, channel_widths_hz))
    failures.extend(_feed_failures(instrument, receptors, beam_assignments))
    raise_uvfits_failures(failures)
    raise_uvfits_choice_failures(
        export_pol_convention_failures(export_pol_convention)
        + export_feed_label_order_failures(
            export_feed_label_order, polarization_basis=output_basis
        )
        + uvfits_choice_failures(
            None
            if instrument is None
            else [antenna.id.number for antenna in instrument.antennas],
            result_dtype=result_dtype,
            uvfits_antenna_numbers=uvfits_antenna_numbers,
            uvfits_precision=uvfits_precision,
        )
    )
    if (
        instrument is not None
        and receptors is not None
        and beam_assignments is not None
    ):
        from radiosim.io.standard_visibility import (
            uvfits_fixed_mount_antennas,
            warn_uvfits_fixed_mounts,
        )

        warn_uvfits_fixed_mounts(
            uvfits_fixed_mount_antennas(
                instrument=instrument,
                receptors=receptors,
                beam_assignments=beam_assignments,
            )
        )


def _feed_failures(
    instrument: ResolvedInstrument | None,
    receptors: ResolvedReceptorSet | None,
    beam_assignments: object,
) -> list[str]:
    """Return the export feed-metadata failures, when their inputs are known."""
    if instrument is None or receptors is None or beam_assignments is None:
        return []
    from radiosim.io.standard_visibility import export_feed_failures

    return export_feed_failures(
        instrument=instrument,
        receptors=receptors,
        beam_assignments=beam_assignments,
    )


def preflight_result_target(
    value: str | Path,
    format: ResultFormat,
    *,
    overwrite: object,
) -> Path:
    """Validate one exact final target without importing a writer or mutating.

    A directory on the way that cannot be searched, and a name too long for
    the file system (counting the writer's temporary sibling), are refused
    here by name, not as a raw ``OSError``.
    """
    if type(overwrite) is not bool:
        raise TypeError("overwrite must be a boolean")
    typed_format = require_result_format(format)
    path = normalize_result_path(value, typed_format)
    current = Path(path.anchor)
    for component in path.parent.parts[1:]:
        current = current / component
        status = inspect_output_path(current)
        if status is None:
            continue
        if stat.S_ISLNK(status.st_mode) or not stat.S_ISDIR(status.st_mode):
            raise UnsafeOutputDirectoryError(
                f"result output ancestor is unsafe: {current}"
            )
    expected_directory = typed_format is ResultFormat.MS
    require_nameable_target(path, directory=expected_directory)
    status = inspect_output_path(path)
    if status is None:
        require_writable_location(path)
        return path
    if stat.S_ISLNK(status.st_mode):
        raise OutputPathError(f"output target is a symbolic link: {path}")
    if expected_directory and not stat.S_ISDIR(status.st_mode):
        raise OutputPathError(f"MS output target is not a directory: {path}")
    if not expected_directory and not stat.S_ISREG(status.st_mode):
        raise OutputPathError(f"file output target is not a regular file: {path}")
    if not overwrite:
        raise OverwriteRefusedError(f"output target already exists: {path}")
    require_writable_location(path)
    return path


__all__ = ["ResultFormat"]
