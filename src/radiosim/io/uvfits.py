"""Canonical UVFITS projection, validation, and atomic publication."""

from __future__ import annotations

import math
import os
import stat
import sys
import warnings
from collections.abc import Sequence
from ctypes import c_float
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from radiosim.core.iers import (
    pinned_earth_orientation,
    runs_under_pinned_earth_orientation,
)
from radiosim.core.result import SimulationResult
from radiosim.io.atomic_paths import (
    create_sibling_temporary,
    fsync_directory,
    fsync_file,
    open_parent_directory,
    publish_no_clobber,
    publish_replace,
    unlink_temporary,
    validate_input_regular_file,
    validate_output_target,
)
from radiosim.io.result_errors import (
    AtomicWriteError,
    FormatRepresentationError,
    OptionalResultDependencyError,
    PartialCleanupError,
    ResultIOError,
    UnsafeResultInputError,
    UnsupportedPolarizationBasisError,
)
from radiosim.io.standard_visibility import (
    UVFITS_MAX_ANTENNA_NUMBER,
    UVFITS_MAX_PRIMARY_HEADER_BYTES,
    UVFITS_MAX_PRIMARY_HEADER_CARDS,
    ExportFeedLabelOrder,
    ExportPolConvention,
    StandardReadLimits,
    StandardVisibilityData,
    UvfitsAntennaNumbers,
    UvfitsPrecision,
    apply_export_feed_label_order,
    apply_export_pol_convention,
    canonical_two_part_jd,
    enforce_standard_read_limits,
    export_feed_label_order_failures,
    export_pol_convention_failures,
    normalize_autocorrelations,
    project_simulation_result,
    projection_record_from_history,
    require_file_pol_convention,
    require_polarization_basis,
    standard_visibility_from_uvdata,
    two_part_difference_seconds,
    uvfits_choice_failures,
    uvfits_other_header_images,
    validate_projection_result,
    validate_standard_metadata,
    warn_uvw_disagreement,
    without_chord_uvw_warning,
)

if TYPE_CHECKING:
    from radiosim.core.instrument import ResolvedInstrument

_FITS_BLOCK_BYTES = 2880
_FITS_CARD_BYTES = 80
_MAX_PRIMARY_HEADER_BYTES = UVFITS_MAX_PRIMARY_HEADER_BYTES
_MAX_PROJECTION_HISTORY_BYTES = 16_000
# pyuvdata's UVFITS reader removes "!" and BEL from every ``ANNAME`` it reads
# (``pyuvdata/uvdata/uvfits.py``), so a name holding one cannot read back equal.
# It removes NUL too, but a NUL name is refused when the instrument is resolved,
# for every format.
_READER_DELETED_NAME_CHARACTERS = frozenset("!\x07")
# pyuvdata stores the antenna numbers of a UVFITS file in float32 random-group
# parameters.  Every integer up to 16777216 (2**24) is exact there; files
# holding 16777217 could not be read back by pyuvdata 3.2.1 (ValueError).  The
# limit is conservative: larger numbers that float32 holds exactly read back.
_MAX_UVFITS_ANTENNA_NUMBER = UVFITS_MAX_ANTENNA_NUMBER
# The largest number the AIPS one-byte baseline code holds; RadioSim refused
# larger numbers before, and some readers may still expect them.
_LARGEST_AIPS_BASELINE_NUMBER = 254
# pyuvdata writes the BASELINE random-group parameter only when every antenna
# number in the file is below this.
_PYUVDATA_BASELINE_LIMIT = 255


class UvfitsAntennaNumberWarning(UserWarning):
    """A UVFITS file will hold antenna numbers above 254."""


def _pyuvdata_version() -> str:
    try:
        return version("pyuvdata")
    except PackageNotFoundError:
        return "unavailable"


def _import_pyuvdata() -> type[Any]:
    """Import pyuvdata only after pure UVFITS preflight succeeds."""
    installed = _pyuvdata_version()
    try:
        module = import_module("pyuvdata")
    except (ImportError, ModuleNotFoundError) as exc:
        raise OptionalResultDependencyError(
            "format=uvfits missing_package=pyuvdata "
            f"pyuvdata_version={installed} install_route=pixi-install"
        ) from exc
    return module.UVData


def uvfits_instrument_failures(instrument: ResolvedInstrument) -> list[str]:
    """Return every UVFITS rule the resolved instrument alone breaks.

    These are the limits of the ``AIPS AN`` table and the FITS header that a
    written file would fail to reproduce: antenna numbers, 8-character ASCII
    antenna names without the characters pyuvdata's reader deletes,
    diameters within the single-precision range (the table rounds them to it),
    and an ASCII telescope name.  A character
    outside printable ASCII in a HISTORY line (an input file path in the
    projection record, for example) needs no rule: the writer escapes it.
    """
    failures: list[str] = []
    antenna_numbers = [antenna.id.number for antenna in instrument.antennas]
    if any(
        number < 0 or number > _MAX_UVFITS_ANTENNA_NUMBER for number in antenna_numbers
    ):
        failures.append(
            f"UVFITS antenna numbers must be in 0..{_MAX_UVFITS_ANTENNA_NUMBER}"
        )
    if len(set(antenna_numbers)) != len(antenna_numbers):
        failures.append("UVFITS antenna numbers must be unique")
    if any(
        len(antenna.id.name) > 8 or not antenna.id.name.isascii()
        for antenna in instrument.antennas
    ):
        failures.append("UVFITS antenna names must be at most 8 ASCII characters")
    if any(
        not _READER_DELETED_NAME_CHARACTERS.isdisjoint(antenna.id.name)
        for antenna in instrument.antennas
    ):
        failures.append(
            "UVFITS antenna names must not contain '!' or BEL, "
            "which the UVFITS reader deletes"
        )
    if any(
        not 0.0 < c_float(antenna.diameter_m).value < math.inf
        for antenna in instrument.antennas
    ):
        failures.append(
            "UVFITS antenna diameters must round to a positive finite "
            "single-precision value"
        )
    if not instrument.name.isascii():
        failures.append("UVFITS telescope name must be ASCII")
    return failures


def uvfits_header_failures(
    instrument: ResolvedInstrument,
    *,
    single_precision: bool,
    uvfits_antenna_numbers: object = None,
) -> list[str]:
    """Return the primary-header bound the instrument alone already breaks.

    The telescope name is the one run input pyuvdata writes into the primary
    header outside HISTORY (as TELESCOP and INSTRUME).  With the stored
    precision and the antenna numbering known before the run, every other
    non-HISTORY card is counted exactly; HISTORY is counted as one card, the
    fewest any export writes (BASELINE is counted only when every antenna
    number the file holds is below 255).  A name for which even that header
    is too long is refused here, before the run.  The HISTORY's own length
    depends on the run (its projection record holds snapshots of the run's
    solver, beam and phase centre), so the full header is counted exactly
    when the file is projected, before anything is written.
    """
    if not instrument.name.isascii():
        return []
    offset = 1 if uvfits_antenna_numbers == "add_one" else 0
    largest = max(antenna.id.number for antenna in instrument.antennas) + offset
    fewest = (
        uvfits_other_header_images(
            telescope_name=instrument.name,
            instrument=instrument.name,
            object_name="",
            vis_units="Jy",
            frame="icrs",
            pol_convention="sum",
            single_precision=single_precision,
            baseline_parameter=largest < _PYUVDATA_BASELINE_LIMIT,
        )
        + 1
    )
    if fewest <= UVFITS_MAX_PRIMARY_HEADER_CARDS:
        return []
    return [
        f"UVFITS telescope name of {len(instrument.name)} characters gives a "
        f"primary header of at least {fewest} card images, more than the "
        f"{UVFITS_MAX_PRIMARY_HEADER_CARDS} that fit in the "
        f"{UVFITS_MAX_PRIMARY_HEADER_BYTES} bytes the UVFITS reader scans"
    ]


def warn_uvfits_antenna_numbers(
    instrument: ResolvedInstrument,
    *,
    uvfits_antenna_numbers: object = None,
) -> None:
    """Caution that a UVFITS file will hold antenna numbers above 254.

    pyuvdata writes and reads back every number this writer accepts.  Numbers
    above 254 were refused before, and CASA's importer may not accept them,
    although CASA 6.7.6 imported every such file tried.  The numbers checked
    are the ones the file will hold (plus 1 under ``add_one``).  Antenna
    number 0 is not warned about: it needs ``uvfits_antenna_numbers`` stated.

    :meth:`radiosim.Simulator.save` silences the writer's call when
    :meth:`radiosim.Simulator.check_result_format` already warned for the run.
    """
    offset = 1 if uvfits_antenna_numbers == "add_one" else 0
    large = sorted(
        antenna.id.number + offset
        for antenna in instrument.antennas
        if antenna.id.number + offset > _LARGEST_AIPS_BASELINE_NUMBER
    )
    if large:
        warnings.warn(
            f"UVFITS antenna numbers above {_LARGEST_AIPS_BASELINE_NUMBER} "
            f"({len(large)} antennas, up to {large[-1]}): CASA's UVFITS "
            "importer may not accept them, although CASA 6.7.6 importuvfits "
            "imported every such file tried, numbered up to 16777216. To avoid "
            "the question, save a Measurement Set or, for an mwa_metafits "
            "source, use antenna_numbering 'tile_rank' (1 to N).",
            UvfitsAntennaNumberWarning,
            stacklevel=2,
        )


def raise_uvfits_choice_failures(failures: Sequence[str]) -> None:
    """Raise one error naming every UVFITS export choice left unsettled."""
    if failures:
        raise FormatRepresentationError(
            "UVFITS export choices: " + "; ".join(dict.fromkeys(failures))
        )


def uvfits_channel_failures(
    frequencies_hz: object,
    channel_widths_hz: object,
) -> list[str]:
    """Return every UVFITS rule the frequency axis alone breaks."""
    failures: list[str] = []
    frequencies = np.asarray(frequencies_hz, dtype=np.float64)
    widths = np.asarray(channel_widths_hz, dtype=np.float64)
    if not np.all(np.isfinite(frequencies)):
        failures.append("UVFITS frequency centers must be finite")
    if not np.all(np.isfinite(widths)):
        failures.append("UVFITS channel widths must be finite")
    if frequencies.size > 0 and widths.size > 0:
        scale = float(np.max(np.abs(frequencies)))
        tolerance = 32.0 * sys.float_info.epsilon * scale
        spacings = np.diff(frequencies)
        if not np.allclose(spacings, spacings[:1], rtol=0.0, atol=tolerance):
            failures.append("UVFITS frequency centers must be evenly spaced")
        if not np.allclose(widths, widths[0], rtol=0.0, atol=tolerance):
            failures.append("UVFITS requires equal channel widths")
        if not np.allclose(spacings, widths[0], rtol=0.0, atol=tolerance):
            failures.append("UVFITS frequency spacing must equal channel width")
    return failures


def raise_uvfits_failures(failures: Sequence[str]) -> None:
    """Raise one error naming every distinct broken UVFITS rule, if any."""
    if failures:
        raise FormatRepresentationError(
            "UVFITS representability constraints failed: "
            + "; ".join(dict.fromkeys(failures))
            + ". HDF5 holds results UVFITS cannot (unevenly spaced channels, for "
            "example), but a complex256 result (float128 output, the 'extended' "
            "preset) is refused by HDF5 and Measurement Set as well: only "
            "summary_json, which stores no visibilities, accepts it; set the "
            "output precision to float64 to keep them."
        )


def _validate_uvfits_representability(
    result: object,
    *,
    export_pol_convention: object = None,
    export_feed_label_order: object = None,
    uvfits_antenna_numbers: object = None,
    uvfits_precision: object = None,
) -> SimulationResult:
    """Aggregate every pure UVFITS representation constraint and choice."""
    failures: list[str] = []
    try:
        typed = validate_projection_result(result, format_name="uvfits")
    except (TypeError, FormatRepresentationError) as exc:
        if type(result) is not SimulationResult:
            raise
        typed = result
        failures.append(str(exc))

    failures.extend(uvfits_instrument_failures(typed.instrument))
    if uvfits_precision in (None, "float32", "float64"):
        failures.extend(
            uvfits_header_failures(
                typed.instrument,
                single_precision=uvfits_precision == "float32"
                or (
                    uvfits_precision is None
                    and typed.visibilities.dtype == np.complex64
                ),
                uvfits_antenna_numbers=uvfits_antenna_numbers,
            )
        )
    warn_uvfits_antenna_numbers(
        typed.instrument, uvfits_antenna_numbers=uvfits_antenna_numbers
    )
    failures.extend(
        uvfits_channel_failures(typed.frequencies_hz, typed.channel_widths_hz)
    )
    try:
        _ = require_polarization_basis(typed.correlations)
    except UnsupportedPolarizationBasisError as exc:
        failures.append(f"UVFITS requires an accepted correlation set: {exc}")
    else:
        try:
            _ = normalize_autocorrelations(typed)
        except FormatRepresentationError as exc:
            failures.append(str(exc))

    metadata_arrays = (
        typed.visibilities,
        typed.flags.astype(np.float32, copy=False),
        typed.weights,
        typed.frequencies_hz,
        typed.channel_widths_hz,
        typed.time_grid.utc_jd1,
        typed.time_grid.utc_jd2,
        typed.time_grid.integration_time_seconds,
        np.asarray(typed.instrument.location.itrs_xyz_m),
        np.asarray([antenna.position_enu_m for antenna in typed.instrument.antennas]),
        np.asarray([antenna.diameter_m for antenna in typed.instrument.antennas]),
        np.asarray([baseline.vector_enu_m for baseline in typed.selection.baselines]),
    )
    if any(not np.all(np.isfinite(array)) for array in metadata_arrays):
        failures.append(
            "UVFITS data, coordinates, weights, and metadata must be finite"
        )

    raise_uvfits_failures(failures)
    raise_uvfits_choice_failures(
        export_pol_convention_failures(export_pol_convention)
        + export_feed_label_order_failures(
            export_feed_label_order, polarization_basis=typed.polarization_basis
        )
        + uvfits_choice_failures(
            [antenna.id.number for antenna in typed.instrument.antennas],
            result_dtype=typed.visibilities.dtype.name,
            uvfits_antenna_numbers=uvfits_antenna_numbers,
            uvfits_precision=uvfits_precision,
        )
    )
    return typed


def _write_uvfits(uvdata: Any, path: Path, **kwargs: object) -> None:
    uvdata.write_uvfits(str(path), **kwargs)


def _date_parameters(path: Path, *, mode: str) -> tuple[Any, list[int], float]:
    """Map a UVFITS file's groups and locate its ``DATE`` parameters.

    Returns the ``(n_group, n_value)`` big-endian group array, the columns
    named ``DATE`` and the sum of their ``PZERO``.  pyuvdata writes one
    float64 column or two float32 ones, ``PSCAL`` 1 and ``PZERO`` midnight
    UTC; any other ``PSCAL`` is refused.
    """
    fits = import_module("astropy.io.fits")
    with fits.open(path, mode="readonly", memmap=True, lazy_load_hdus=True) as handle:
        header = handle[0].header
        offset = int(handle.fileinfo(0)["datLoc"])
    bits = int(header["BITPIX"])
    if bits not in (-32, -64):
        raise UnsafeResultInputError("UVFITS input must hold floating-point groups")
    parameters = int(header["PCOUNT"])
    values = 1
    for axis in range(2, int(header["NAXIS"]) + 1):
        values *= int(header[f"NAXIS{axis}"])
    columns = [
        index
        for index in range(parameters)
        if str(header.get(f"PTYPE{index + 1}", "")).strip().upper() == "DATE"
    ]
    if not columns or any(
        float(header.get(f"PSCAL{index + 1}", 1.0)) != 1.0 for index in columns
    ):
        raise UnsafeResultInputError("UVFITS input has unsupported DATE parameters")
    zero = sum(float(header.get(f"PZERO{index + 1}", 0.0)) for index in columns)
    groups = np.memmap(
        path,
        dtype=np.dtype(">f4" if bits == -32 else ">f8"),
        mode=cast(Any, mode),
        offset=offset,
        shape=(int(header["GCOUNT"]), parameters + values),
    )
    return groups, columns, zero


def _write_two_part_dates(
    path: Path, *, utc_jd1: np.ndarray, utc_jd2: np.ndarray, baseline_count: int
) -> None:
    """Store every row's ``DATE`` from the two-part UTC Julian dates.

    pyuvdata forms the offset from midnight from one float64 Julian date,
    which is already rounded by up to 2.0e-5 s.  The offset itself resolves
    about 1e-11 s in a float64 column and 2e-10 s in the two float32 ones
    during the first day, so it is recomputed here and written over the
    rounded one.  Nothing else in the file changes.
    """
    groups, columns, zero = _date_parameters(path, mode="r+")
    if groups.shape[0] != utc_jd1.size * baseline_count:
        raise FormatRepresentationError(
            "the UVFITS group count does not match the result's times and baselines"
        )
    rest = np.repeat((utc_jd1 - zero) + utc_jd2, baseline_count)
    for column in columns:
        groups[:, column] = rest
        rest = rest - np.asarray(groups[:, column], dtype=np.float64)
    groups.flush()


def _declare_time_system(path: Path) -> None:
    """Add ``TIMSYS = 'UTC'`` to the antenna table header.

    AIPS Memo 117 spells the keyword ``TIMSYS``; pyuvdata 3.2 writes only
    ``TIMESYS``, which CASA's ``importuvfits`` does not read, so it labelled
    the UTC times TAI.  Both keywords are kept.
    """
    fits = import_module("astropy.io.fits")
    fits.setval(
        path,
        "TIMSYS",
        value="UTC",
        comment="time system of DATE (AIPS Memo 117)",
        after="TIMESYS",
        ext=("AIPS AN", 1),
    )


def _read_two_part_dates(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return the distinct sample times, increasing, as two-part Julian dates."""
    groups, columns, zero = _date_parameters(path, mode="r")
    offsets = np.zeros(groups.shape[0], dtype=np.float64)
    for column in columns:
        offsets += np.asarray(groups[:, column], dtype=np.float64)
    offsets = np.unique(offsets)
    return canonical_two_part_jd(np.full(offsets.shape, zero), offsets)


def _read_uvfits(path: Path, *, read_data: bool) -> Any:
    uvdata_class = _import_pyuvdata()
    uvdata = uvdata_class()
    try:
        # pyuvdata derives and checks LSTs while reading, so the read runs
        # under the pinned offline IERS table and never downloads.  Only this
        # call is pinned: header screening before it must not pay for loading
        # the table.
        with pinned_earth_orientation(), without_chord_uvw_warning():
            uvdata.read_uvfits(
                str(path),
                read_data=read_data,
                run_check=read_data,
            )
        if read_data:
            warn_uvw_disagreement(uvdata)
    except ResultIOError:
        raise
    except Exception as exc:
        raise UnsafeResultInputError(
            f"could not read validated UVFITS path: {path}"
        ) from exc
    return uvdata


def _bounded_primary_projection_history(path: Path) -> dict[str, object]:
    """Scan the primary header incrementally before constructing an Astropy header."""
    descriptor: int | None = None
    history = bytearray()
    end_found = False
    try:
        descriptor = os.open(
            path,
            os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0),
        )
        status = os.fstat(descriptor)
        if not stat.S_ISREG(status.st_mode):
            raise UnsafeResultInputError(
                "UVFITS input changed to a non-regular file during preflight"
            )
        if status.st_size % _FITS_BLOCK_BYTES != 0:
            raise UnsafeResultInputError(
                "UVFITS input has partial trailing FITS block bytes"
            )
        consumed = 0
        while consumed + _FITS_BLOCK_BYTES <= _MAX_PRIMARY_HEADER_BYTES:
            block = os.read(descriptor, _FITS_BLOCK_BYTES)
            if len(block) != _FITS_BLOCK_BYTES:
                raise UnsafeResultInputError(
                    "UVFITS primary header is truncated before END"
                )
            consumed += len(block)
            for offset in range(0, _FITS_BLOCK_BYTES, _FITS_CARD_BYTES):
                card = block[offset : offset + _FITS_CARD_BYTES]
                keyword = card[:8]
                if keyword == b"HISTORY ":
                    value = card[8:].rstrip(b" ")
                    additional = len(value) + (1 if history else 0)
                    if len(history) + additional > _MAX_PROJECTION_HISTORY_BYTES:
                        raise UnsafeResultInputError(
                            "UVFITS projection HISTORY exceeds 16000 bytes"
                        )
                    if history:
                        history.extend(b"\n")
                    history.extend(value)
                if keyword == b"END     ":
                    end_found = True
                    break
            if end_found:
                break
        if not end_found:
            raise UnsafeResultInputError(
                "UVFITS primary header exceeds the bounded size or lacks END"
            )
    except ResultIOError:
        raise
    except OSError as exc:
        raise UnsafeResultInputError(
            f"UVFITS primary header could not be read safely: {path}"
        ) from exc
    finally:
        if descriptor is not None:
            try:
                os.close(descriptor)
            except OSError:
                pass
    try:
        history_text = bytes(history).decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise UnsafeResultInputError(
            "UVFITS projection HISTORY is not strict UTF-8"
        ) from exc
    record, _lines = projection_record_from_history(history_text)
    return record


def _inspect_uvfits_headers(
    path: Path,
    limits: StandardReadLimits,
) -> dict[str, object]:
    """Bound FITS random-group dimensions before pyuvdata science allocation."""
    if type(limits) is not StandardReadLimits:
        raise TypeError("limits must be an exact StandardReadLimits")
    projection_record = _bounded_primary_projection_history(path)
    try:
        fits = import_module("astropy.io.fits")
        with fits.open(
            path,
            mode="readonly",
            memmap=True,
            lazy_load_hdus=True,
        ) as handle:
            if len(handle) < 2:
                raise UnsafeResultInputError("UVFITS input lacks the antenna table")
            last_info = handle.fileinfo(len(handle) - 1)
            if not isinstance(last_info, dict):
                raise UnsafeResultInputError(
                    "UVFITS input lacks a bounded final HDU location"
                )
            last_info = cast(dict[str, object], last_info)
            try:
                dat_loc = last_info.get("datLoc")
                dat_span = last_info.get("datSpan")
                if type(dat_loc) is not int or type(dat_span) is not int:
                    raise ValueError("FITS HDU offsets must be integers")
                final_hdu_end = dat_loc + dat_span
                file_size = int(path.stat().st_size)
            except (KeyError, TypeError, ValueError, OSError) as exc:
                raise UnsafeResultInputError(
                    "UVFITS input has unsafe final HDU metadata"
                ) from exc
            if final_hdu_end != file_size:
                raise UnsafeResultInputError(
                    "UVFITS input has trailing bytes after its final HDU"
                )
            primary = handle[0].header
            if primary.get("SIMPLE") is not True or primary.get("GROUPS") is not True:
                raise UnsafeResultInputError(
                    "UVFITS input is not a FITS random-groups file"
                )
            group_count = int(primary.get("GCOUNT", 0))
            polarization_count = abs(int(primary.get("NAXIS3", 0)))
            frequency_count = int(primary.get("NAXIS4", 0))
            if min(group_count, polarization_count, frequency_count) <= 0:
                raise UnsafeResultInputError(
                    "UVFITS input has nonpositive random-group dimensions"
                )
            if polarization_count != 4:
                raise FormatRepresentationError(
                    "UVFITS input must contain exactly four polarizations"
                )
            _ = require_file_pol_convention(
                primary.get("POLCONV"), projection_record, keyword="POLCONV"
            )
            if frequency_count > limits.max_frequencies:
                raise UnsafeResultInputError("standard input exceeds max_frequencies")
            elements = group_count * frequency_count * polarization_count
            if elements > limits.max_visibility_elements:
                raise UnsafeResultInputError(
                    "standard input exceeds max_visibility_elements"
                )
            if elements * 21 > limits.max_data_bytes:
                raise UnsafeResultInputError("standard input exceeds max_data_bytes")
            antenna_hdus = [hdu for hdu in handle[1:] if hdu.name == "AIPS AN"]
            if len(antenna_hdus) != 1:
                raise UnsafeResultInputError(
                    "UVFITS input requires one AIPS AN antenna table"
                )
            antenna_count = int(antenna_hdus[0].header.get("NAXIS2", 0))
            if antenna_count <= 0:
                raise UnsafeResultInputError("UVFITS input has no antennas")
            if antenna_count > limits.max_antennas:
                raise UnsafeResultInputError("standard input exceeds max_antennas")
    except (ResultIOError, TypeError):
        raise
    except Exception as exc:
        raise UnsafeResultInputError(
            f"UVFITS header inspection failed: {path}"
        ) from exc
    return projection_record


def _assert_round_trip(
    expected: StandardVisibilityData,
    observed: StandardVisibilityData,
) -> None:
    if observed.format != "uvfits":
        raise AtomicWriteError("temporary UVFITS readback has the wrong format")
    for field_name in (
        "export_pol_convention",
        "export_feed_label_order",
        "correlations",
        "source_scientific_sha256",
        "source_provenance_sha256",
    ):
        if getattr(observed, field_name) != getattr(expected, field_name):
            raise AtomicWriteError(f"temporary UVFITS readback changed {field_name}")
    for field_name in (
        "flags",
        "antenna1_numbers",
        "antenna2_numbers",
    ):
        if not np.array_equal(
            getattr(observed, field_name),
            getattr(expected, field_name),
        ):
            raise AtomicWriteError(f"temporary UVFITS readback changed {field_name}")
    visibility_tolerance = (
        (2e-6, 2e-6)
        if expected.visibilities.dtype == np.dtype("complex64")
        else (5e-13, 5e-13)
    )
    comparisons = (
        ("visibilities", *visibility_tolerance),
        ("weights", 5e-6, 1e-7),
        ("frequencies_hz", 0.0, 1e-6),
        ("channel_widths_hz", 0.0, 1e-9),
        ("exposure_seconds", 0.0, 1e-9),
        ("uvw_m", 0.0, 1e-6),
    )
    for field_name, relative, absolute in comparisons:
        if not np.allclose(
            getattr(observed, field_name),
            getattr(expected, field_name),
            rtol=relative,
            atol=absolute,
        ):
            raise AtomicWriteError(f"temporary UVFITS readback changed {field_name}")
    # ``DATE`` counts days from the first sample's midnight; two float32 values
    # resolve it to about 3e-10 s per day of offset.
    days = 2.0 + float(np.ptp(expected.utc_jd1))
    if np.any(np.abs(two_part_difference_seconds(observed, expected)) > 1e-9 * days):
        raise AtomicWriteError("temporary UVFITS readback changed time coordinates")
    if observed.phase_center != expected.phase_center:
        raise AtomicWriteError("temporary UVFITS readback changed projected phase")
    if not _telescope_metadata_equal(
        expected.telescope_snapshot,
        observed.telescope_snapshot,
    ):
        raise AtomicWriteError("temporary UVFITS readback changed telescope metadata")


def _telescope_metadata_equal(expected: Any, observed: Any) -> bool:
    if (
        expected["name"] != observed["name"]
        or expected["instrument"] != observed["instrument"]
        or not np.allclose(
            expected["location_itrs_xyz_m"],
            observed["location_itrs_xyz_m"],
            rtol=0.0,
            atol=1e-6,
        )
    ):
        return False
    expected_antennas = expected["antennas"]
    observed_antennas = observed["antennas"]
    if len(expected_antennas) != len(observed_antennas):
        return False
    for expected_antenna, observed_antenna in zip(
        expected_antennas,
        observed_antennas,
        strict=True,
    ):
        if (
            expected_antenna["number"] != observed_antenna["number"]
            or expected_antenna["name"] != observed_antenna["name"]
            # The table's DIAMETER column is single precision.
            or c_float(expected_antenna["diameter_m"]).value
            != observed_antenna["diameter_m"]
            or not np.allclose(
                expected_antenna["position_enu_m"],
                observed_antenna["position_enu_m"],
                rtol=0.0,
                atol=1e-6,
            )
        ):
            return False
    return True


def _verify_temporary_uvfits(
    expected: StandardVisibilityData,
    temporary: Path,
) -> None:
    projection_record = _inspect_uvfits_headers(
        temporary,
        StandardReadLimits(),
    )
    metadata = _read_uvfits(temporary, read_data=False)
    enforce_standard_read_limits(metadata, StandardReadLimits())
    _ = validate_standard_metadata(metadata)
    loaded = _read_uvfits(temporary, read_data=True)
    observed = standard_visibility_from_uvdata(
        loaded,
        format="uvfits",
        expected_projection_record=projection_record,
        utc_two_part=_read_two_part_dates(temporary),
    )
    _assert_round_trip(expected, observed)


def _cleanup_temporary(
    temporary: Path,
    parent_fd: int,
    cause: BaseException,
) -> None:
    try:
        unlink_temporary(temporary, parent_fd)
    except Exception as cleanup_error:
        error = PartialCleanupError(temporary)
        error.add_note(f"cleanup failure: {cleanup_error!r}")
        raise error from cause


@runs_under_pinned_earth_orientation
def write_uvfits(
    result: SimulationResult,
    path: str | Path,
    *,
    overwrite: bool = False,
    export_pol_convention: ExportPolConvention | None = None,
    export_feed_label_order: ExportFeedLabelOrder | None = None,
    uvfits_antenna_numbers: UvfitsAntennaNumbers | None = None,
    uvfits_precision: UvfitsPrecision | None = None,
) -> Path:
    """Project and atomically publish one canonical result as UVFITS.

    Parameters
    ----------
    result
        The canonical result.
    path
        The final ``.uvfits`` path.
    overwrite
        Replace an existing file.
    export_pol_convention
        ``"sum"`` stores the visibilities as computed (Stokes I = XX + YY);
        ``"avg"`` stores every correlation multiplied by exactly 2 (Stokes
        I = (XX + YY) / 2).  Required, with no default.  The file declares the
        choice as ``POLCONV``, and :func:`read_uvfits` divides by 2 again for
        ``"avg"``.
    export_feed_label_order
        Linear feeds only, required with no default: ``"x_east"`` writes the
        feed RadioSim calls X as the file's x, ``"x_north"`` writes its Y as
        the file's x (``XX``/``YY`` and ``XY``/``YX`` swapped, the IAU order).
        The HISTORY records the choice and :func:`read_uvfits` undoes it.
        Each antenna's ``POLAA``/``POLAB`` and ``MNTSTA`` are the feed angles
        and mount convention of the simulated receptor frame
        (:func:`~radiosim.io.standard_visibility.exported_feeds`); a fixed
        mount, which UVFITS cannot record for CASA, is refused.
    uvfits_antenna_numbers
        ``"keep"`` writes the antenna numbers as they are and ``"add_one"``
        writes every number plus 1.  Required when the numbers include 0, on
        which CASA 6.7.6 ``importuvfits`` failed in every case measured.  The
        file's HISTORY records the choice and the offset, and
        :func:`read_uvfits` subtracts it again.
    uvfits_precision
        ``"float32"`` or ``"float64"``: the width the visibilities are stored
        in.  Required for a ``complex128`` result (CASA 6.7.6 ``importuvfits``
        refuses ``float64`` files; ``float32`` rounds each part once).  A
        ``complex64`` result is stored in ``float32`` unless ``"float64"`` is
        given.
    """
    typed = _validate_uvfits_representability(
        result,
        export_pol_convention=export_pol_convention,
        export_feed_label_order=export_feed_label_order,
        uvfits_antenna_numbers=uvfits_antenna_numbers,
        uvfits_precision=uvfits_precision,
    )
    file_convention = cast(ExportPolConvention, export_pol_convention)
    final = validate_output_target(
        path,
        extension=".uvfits",
        overwrite=overwrite,
    )
    _ = _import_pyuvdata()
    projected = project_simulation_result(
        typed,
        format="uvfits",
        export_pol_convention=file_convention,
        export_feed_label_order=export_feed_label_order,
        uvfits_antenna_numbers=uvfits_antenna_numbers,
        uvfits_precision=uvfits_precision,
    )

    parent_fd: int | None = None
    temporary_fd: int | None = None
    temporary: Path | None = None
    published = False
    try:
        parent_fd = open_parent_directory(final.parent, create=True)
        temporary_fd, temporary = create_sibling_temporary(final, parent_fd)
        os.close(temporary_fd)
        temporary_fd = None
        apply_export_pol_convention(
            projected.uvdata,
            file_convention,
            weights_meaning=projected.data.weights_meaning,
        )
        apply_export_feed_label_order(projected.uvdata, export_feed_label_order)
        _write_uvfits(projected.uvdata, temporary, force_phase=False)
        _declare_time_system(temporary)
        _write_two_part_dates(
            temporary,
            utc_jd1=projected.data.utc_jd1,
            utc_jd2=projected.data.utc_jd2,
            baseline_count=projected.data.visibilities.shape[1],
        )
        temporary_fd = os.open(
            temporary.name,
            os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0),
            dir_fd=parent_fd,
        )
        fsync_file(temporary_fd)
        os.close(temporary_fd)
        temporary_fd = None
        _verify_temporary_uvfits(projected.data, temporary)
        if overwrite:
            publish_replace(temporary, final, parent_fd)
            temporary = None
        else:
            publish_no_clobber(temporary, final, parent_fd)
            published = True
            unlink_temporary(temporary, parent_fd)
            temporary = None
        published = True
        try:
            fsync_directory(parent_fd)
        except OSError as exc:
            raise AtomicWriteError(
                f"published UVFITS but directory fsync failed: {final}"
            ) from exc
    except PartialCleanupError:
        raise
    except Exception as exc:
        if temporary is not None and parent_fd is not None:
            _cleanup_temporary(temporary, parent_fd, exc)
        if isinstance(exc, ResultIOError):
            raise
        if published:
            raise AtomicWriteError(
                f"atomic UVFITS publication completed with an error: {final}"
            ) from exc
        raise AtomicWriteError(
            f"atomic UVFITS transaction failed before publication: {final}"
        ) from exc
    finally:
        if temporary_fd is not None:
            try:
                os.close(temporary_fd)
            except OSError:
                pass
        if parent_fd is not None:
            try:
                os.close(parent_fd)
            except OSError:
                pass
    return final


def read_uvfits(
    path: str | Path,
    *,
    limits: StandardReadLimits = StandardReadLimits(),
) -> StandardVisibilityData:
    """Read and validate one bounded canonical UVFITS view.

    The file must declare ``POLCONV`` ``sum`` or ``avg``, matching its
    RadioSim projection record; the returned visibilities hold the ``sum``
    convention (an ``avg`` file's correlations are divided by 2).
    """
    if type(limits) is not StandardReadLimits:
        raise TypeError("limits must be an exact StandardReadLimits")
    try:
        source = validate_input_regular_file(path)
    except ResultIOError as exc:
        raise UnsafeResultInputError(str(exc)) from exc
    projection_record = _inspect_uvfits_headers(source, limits)
    _ = _import_pyuvdata()
    metadata = _read_uvfits(source, read_data=False)
    enforce_standard_read_limits(metadata, limits)
    _ = validate_standard_metadata(metadata)
    loaded = _read_uvfits(source, read_data=True)
    try:
        return standard_visibility_from_uvdata(
            loaded,
            format="uvfits",
            expected_projection_record=projection_record,
            utc_two_part=_read_two_part_dates(source),
        )
    except ResultIOError:
        raise
    except Exception as exc:
        raise UnsafeResultInputError(
            f"UVFITS failed canonical validation: {source}"
        ) from exc


__all__ = ["read_uvfits", "write_uvfits"]
