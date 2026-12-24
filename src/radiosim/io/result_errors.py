"""Typed failures shared by canonical result I/O implementations."""

from __future__ import annotations

import re
from pathlib import Path

from typing_extensions import override


class ResultIOError(RuntimeError):
    """Base class for canonical result I/O failures."""


class UnsupportedResultFormatError(ResultIOError):
    """The requested result format is not supported."""


class OptionalResultDependencyError(ResultIOError):
    """A requested result operation is missing an optional dependency."""


class OutputPathError(ResultIOError):
    """An output path violates the requested format contract."""


class OutputCollisionError(ResultIOError):
    """An existing or concurrently created output prevents publication."""


class UnsafeOutputDirectoryError(OutputCollisionError):
    """An output directory or ancestor is unsafe for publication."""


class OverwriteRefusedError(OutputCollisionError):
    """Publication would overwrite an existing target without permission."""


class AtomicWriteError(ResultIOError):
    """An atomic output transaction failed."""


class AtomicWriteUnsupportedError(AtomicWriteError):
    """The host cannot provide the required atomic primitive."""


class PartialCleanupError(AtomicWriteError):
    """A failed transaction left one exact temporary artifact behind."""

    def __init__(self, residual_path: str | Path) -> None:
        self.residual_path = Path(residual_path)
        super().__init__(
            "atomic result cleanup failed; residual temporary path: "
            f"{self.residual_path}"
        )


class SummaryContractError(ResultIOError):
    """A result-summary request violates its bounded schema contract."""


class FormatRepresentationError(ResultIOError):
    """A canonical result cannot be represented by the requested format."""


class UnsupportedPolarizationBasisError(FormatRepresentationError):
    """A correlation coordinate set is outside the two output bases."""


class UnrepresentableResultDtypeError(FormatRepresentationError):
    """A result format cannot store the visibility dtype the run will produce.

    Raised before the run, from the configured output precision, so a refused
    combination costs no solve.  ``formats`` names, in a fixed order, the
    result formats that can store ``result_dtype``.
    """

    def __init__(
        self,
        format_name: str,
        result_dtype: str,
        formats: tuple[str, ...],
    ) -> None:
        self.format_name = format_name
        self.result_dtype = result_dtype
        self.formats = formats
        can = ", ".join(formats) if formats else "none"
        super().__init__(
            f"result format {format_name} cannot store {result_dtype} "
            "visibilities, which execution.precision.output float128 (the "
            "'extended' preset) produces; the run is refused before it is "
            f"solved. Formats that can store {result_dtype}: {can} (summary_json "
            "records the result's metadata and fingerprints, not the "
            "visibilities). To save the visibilities in "
            f"{format_name}, set execution.precision.output to float64 "
            "(complex128) or float32 (complex64)."
        )


class UnsafeResultInputError(ResultIOError):
    """An input file violates the safe canonical result contract."""


class UnsupportedSchemaVersionError(UnsafeResultInputError):
    """A versioned result uses an unsupported schema version.

    The schema version names the on-disk *format*, which is the only
    compatibility key a reader checks.  It is independent of the RadioSim
    release that wrote the file: any release that reads format ``8.0.0`` reads
    every ``8.0.0`` file, whichever release produced it.
    """

    SUPPORTED_VERSION = "8.0.0"
    NEWER_GUIDANCE = (
        "This file uses a radiosim.visibility format newer than the 8.0.0 "
        "format this RadioSim reads; it was written by a newer RadioSim "
        "release. Upgrade RadioSim to a release that reads this format."
    )
    GUIDANCE = (
        "Schema 8.0.0 replaced radiosim.visibility 7.0.0 and adds the required "
        "run_id root attribute, the id of the run that made the result (in "
        "neither fingerprint); 7.0.0 added the required "
        "provenance/earth_orientation_json record, which says whether any "
        "read of the pinned IERS table used a predicted UT1-UTC or "
        "polar-motion value; 6.0.0 stored the per-sample time arrays (utc_jd1, "
        "utc_jd2, integration_time_seconds) once, as the coordinates/time "
        "datasets, and 5.0.0 added the required pol_convention root attribute, "
        "'sum' (I = XX + YY). Schema 1.0.0 (no polarization basis, no receptor "
        "set), schema 2.0.0 (no component provenance), schema 3.0.0 (no Jones "
        "record, so a corrupted visibility could not be told from a clean "
        "one), schema 4.0.0 (no declared Stokes convention), schema 5.0.0 "
        "(time arrays repeated in the resolved configuration) and schema 6.0.0 "
        "(no Earth-orientation record) and schema 7.0.0 (no run id) are all "
        "rejected, and none is upgraded in place: there is no upgrade path by "
        "design, so re-run the simulation to write an 8.0.0 file."
    )

    def __init__(self, version: object) -> None:
        if type(version) is str:
            safe = "".join(
                character if character.isprintable() and character != "\x00" else "?"
                for character in version
            )[:128]
        else:
            safe = f"<{type(version).__name__}>"
        self.version = safe
        guidance = self.NEWER_GUIDANCE if _is_newer_format(safe) else self.GUIDANCE
        super().__init__(
            f"unsupported radiosim.visibility schema version: {safe}. {guidance}"
        )


_FORMAT_VERSION = re.compile(r"([0-9]{1,9})\.([0-9]{1,9})\.([0-9]{1,9})\Z")


def _format_key(text: str) -> tuple[int, int, int] | None:
    match = _FORMAT_VERSION.fullmatch(text)
    if match is None:
        return None
    return (int(match[1]), int(match[2]), int(match[3]))


def _is_newer_format(text: str) -> bool:
    """Return whether ``text`` is a MAJOR.MINOR.PATCH format above the reader's."""
    key = _format_key(text)
    supported = _format_key(UnsupportedSchemaVersionError.SUPPORTED_VERSION)
    return key is not None and supported is not None and key > supported


class ResultProducerVersionWarning(UserWarning):
    """A result file was written by a RadioSim release other than the installed one.

    This is information, not a failure: the file has already been verified
    against the producer version it records.  The two versions are kept on
    the warning so a caller can filter or report them.
    """

    def __init__(self, producer_version: str, installed_version: str) -> None:
        self.producer_version = producer_version
        self.installed_version = installed_version
        super().__init__(
            f"result was written by RadioSim {producer_version} and is being "
            f"read by RadioSim {installed_version}; it verified against the "
            "producer version it records"
        )

    @override
    def __reduce__(self) -> tuple[type[ResultProducerVersionWarning], tuple[str, str]]:
        return (type(self), (self.producer_version, self.installed_version))


class LegacyHDF5Error(UnsafeResultInputError):
    """An unversioned legacy HDF5 file was supplied."""

    GUIDANCE = (
        "Legacy unversioned RadioSim HDF5 is not accepted because baseline names "
        "were parsed unsafely and scientific fields were incomplete. Re-run the "
        "simulation or convert a trusted file in an isolated legacy "
        "environment."
    )

    def __init__(self) -> None:
        super().__init__(self.GUIDANCE)


__all__ = [
    "AtomicWriteError",
    "AtomicWriteUnsupportedError",
    "FormatRepresentationError",
    "LegacyHDF5Error",
    "OptionalResultDependencyError",
    "OutputCollisionError",
    "OutputPathError",
    "OverwriteRefusedError",
    "PartialCleanupError",
    "ResultIOError",
    "ResultProducerVersionWarning",
    "SummaryContractError",
    "UnsafeOutputDirectoryError",
    "UnsafeResultInputError",
    "UnsupportedPolarizationBasisError",
    "UnsupportedResultFormatError",
    "UnsupportedSchemaVersionError",
]
