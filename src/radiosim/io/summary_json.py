"""Truthful, bounded metadata-only JSON summaries for canonical results."""

from __future__ import annotations

import json
import math
import os
import stat
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final, cast

import numpy as np
import numpy.typing as npt

from radiosim.core.result import SimulationResult, noise_summary_block
from radiosim.core.runtime_config import FrozenMapping
from radiosim.core.time_grid import MMODE_EXPOSURE_RULE as MMODE_GRID_EXPOSURE_RULE
from radiosim.io.atomic_paths import (
    create_sibling_temporary,
    fsync_directory,
    fsync_file,
    open_parent_directory,
    publish_no_clobber,
    publish_replace,
    unlink_temporary,
)
from radiosim.io.result_errors import (
    AtomicWriteError,
    OutputPathError,
    OverwriteRefusedError,
    PartialCleanupError,
    ResultIOError,
    SummaryContractError,
)
from radiosim.io.result_format import ResultFormat, normalize_result_path

SUMMARY_SCHEMA_NAME = "radiosim.result-summary"
SUMMARY_SCHEMA_VERSION = "1.5.0"
_MAX_SUMMARY_BYTES = 16 * 1024 * 1024
_MAX_SUMMARY_NESTING = 32
_MAX_SUMMARY_NODES = 100_000
_EXCLUDED_PAYLOADS = [
    "visibility_samples",
    "flags_array",
    "weights_array",
    "full_time_coordinate",
    "full_frequency_coordinate",
    "per_baseline_geometry",
    "per_antenna_geometry",
    "per_antenna_receptor_definitions",
]
# Feed rotations are configured in degrees and stored in radians, so the round
# trip through radians must not leak representation noise into the summary.  A
# 1e-12-degree quantum is four orders of magnitude finer than any physically
# meaningful feed orientation.
_FEED_ROTATION_DECIMALS = 12


def _receptor_summary(result: SimulationResult) -> dict[str, object]:
    """Return the bounded receptor block for one canonical result.

    Per-antenna receptor rows are deliberately absent: the summary is bounded
    metadata by contract, and the complete per-antenna set lives in the
    HDF5 ``receptors/`` group.  The distinct-rotation list is bounded by the
    configured ``receptors`` section, which the embedded ``resolved_config``
    already reproduces in full.
    """
    receptors = result.receptors
    rotations = sorted(
        {
            round(math.degrees(receptor.feed_rotation_rad), _FEED_ROTATION_DECIMALS)
            for receptor in receptors.receptor_by_antenna.values()
            if receptor.feed_table is None
        }
    )
    block: dict[str, object] = {
        "output_basis": receptors.output_basis,
        "receptor_sha256": receptors.provenance.receptor_sha256,
        "native_basis_counts": receptors.native_basis_counts,
        "distinct_feed_rotations_deg": rotations,
    }
    # Present only when some receptor varies with frequency: it has no one
    # rotation, so it is counted here instead of in the list above.
    tabulated = sum(
        receptor.feed_table is not None
        for receptor in receptors.receptor_by_antenna.values()
    )
    if tabulated:
        block["frequency_tabulated_antenna_count"] = tabulated
    # Present only when some antenna has one receptor, so every other summary
    # is unchanged: how many such antennas, and which correlation labels any
    # baseline forms (the rest are absent: flagged, zero weight, NaN).
    if receptors.has_single_feed:
        formed = ~np.all(np.asarray(result.flags), axis=(0, 1, 2))
        block["single_feed_antenna_count"] = sum(
            receptor.single_feed is not None
            for receptor in receptors.receptor_by_antenna.values()
        )
        block["formed_correlations"] = [
            label
            for label, kept in zip(result.correlations, formed.tolist(), strict=True)
            if kept
        ]
    return block


def _jones_summary(result: SimulationResult) -> dict[str, object]:
    """Return the bounded Jones block for one canonical result.

    Bounded for the same reason the receptor block is: a tabulated bandpass
    carries every node it was measured at, and the summary is metadata.  The
    enabled terms, the composed chain order, the digest, and each term's
    resolved parameters are here; a run that enabled no optional Jones or
    baseline term reports empty lists and a ``null`` digest rather than omitting
    the block, because a reader should be able to tell "no optional terms" from
    "an older summary".  Solver-owned ``H``, ``C``, and ``E`` remain active and
    are represented by their owning result records.

    ``value_convention`` is the ``jones.value_convention`` the run's complex
    ``G``, ``B``, ``X``, ``D`` or ``M`` values were written in, and ``null`` when
    no such value was configured.  The per-term parameters are the values as
    written, before any conversion to the internal convention.

    ``smearing`` is present when ``Q`` is enabled: the correlator-delay
    convention of
    :func:`~radiosim.io.standard_visibility.smearing_convention`, the record the
    UVFITS and Measurement Set exports carry.
    """
    snapshot = dict(result.jones)
    if not snapshot:
        return {
            "enabled_terms": [],
            "chain_order": [],
            "jones_sha256": None,
            "value_convention": None,
            "terms": {},
        }
    from radiosim.io.standard_visibility import smearing_convention

    terms = dict(snapshot["term_snapshots"])
    block: dict[str, object] = {
        "enabled_terms": list(snapshot["enabled_terms"]),
        "chain_order": list(snapshot["chain_order"]),
        "jones_sha256": snapshot["jones_sha256"],
        "value_convention": _recorded_value_convention(terms),
        "terms": terms,
    }
    smearing = smearing_convention(result)
    if smearing is not None:
        block["smearing"] = smearing
    return block


def _recorded_value_convention(terms: Mapping[str, object]) -> object:
    """Return the ``jones.value_convention`` the term snapshots record, or ``None``.

    Only a ``G``, ``B``, ``X``, ``D`` or ``M`` snapshot whose block carried a
    complex value records it (``VALUE_CONVENTION_SNAPSHOT_KEY``), and all of
    them record the same one, so the first found is the run's.
    """
    from radiosim.core.jones_terms import VALUE_CONVENTION_SNAPSHOT_KEY

    for term in terms.values():
        if isinstance(term, Mapping) and VALUE_CONVENTION_SNAPSHOT_KEY in term:
            return cast(Mapping[str, object], term)[VALUE_CONVENTION_SNAPSHOT_KEY]
    return None


def _execution_summary(result: SimulationResult) -> dict[str, object]:
    """Return the bounded execution block for one canonical result.

    The *requested* worker policy comes from the resolved
    configuration, while the *executed* loader policy comes from the encoded
    history line the simulator wrote.  Both are needed, because ``executor:
    auto`` resolves to a concrete pool class only at dispatch time and may
    degrade with a recorded reason.
    """
    from radiosim.core.sky.operations.parallel import LoaderExecutionRecord

    execution_block = result.resolved_config.get("execution", {})
    if not isinstance(execution_block, Mapping):
        raise SummaryContractError("resolved execution configuration is not a mapping")
    # The resolved configuration is a FrozenMapping[str, Any] snapshot, so the
    # block's values carry no static type beyond Any.
    execution = cast(Mapping[str, Any], execution_block)
    record = LoaderExecutionRecord.from_history(result.history)
    return {
        "offline": execution.get("offline"),
        "sky_loading": dict(execution.get("sky_loading", {})),
        "solver": dict(execution.get("solver", {})),
        "loader": None if record is None else record.to_snapshot(),
    }


def _summary_scalar(value: object) -> str | int | float | bool | None:
    value_type = type(value)
    if value is None or value_type is bool or value_type is int:
        return cast(str | int | float | bool | None, value)
    if value_type is str:
        text = cast(str, value)
        if "\x00" in text:
            raise SummaryContractError(
                "canonical result contains invalid summary metadata: "
                "summary strings must be NUL-free"
            )
        try:
            _ = text.encode("utf-8", errors="strict")
        except UnicodeError as exc:
            raise SummaryContractError(
                "canonical result contains invalid summary metadata: "
                "summary strings must contain valid UTF-8 text"
            ) from exc
        return text
    if value_type is float:
        number = cast(float, value)
        if not math.isfinite(number):
            raise SummaryContractError(
                "canonical result contains invalid summary metadata: "
                "summary floats must be finite"
            )
        return number
    if isinstance(value, np.bool_):
        return cast(bool, value.item())
    if isinstance(value, np.integer):
        return value.item()
    if isinstance(value, np.floating):
        number = value.item()
        if not math.isfinite(number):
            raise SummaryContractError(
                "canonical result contains invalid summary metadata: "
                "summary NumPy floats must be finite"
            )
        return number
    if isinstance(value, np.str_):
        text = value.item()
        if "\x00" in text:
            raise SummaryContractError(
                "canonical result contains invalid summary metadata: "
                "summary strings must be NUL-free"
            )
        try:
            _ = text.encode("utf-8", errors="strict")
        except UnicodeError as exc:
            raise SummaryContractError(
                "canonical result contains invalid summary metadata: "
                "summary strings must contain valid UTF-8 text"
            ) from exc
        return text
    raise SummaryContractError(
        "canonical result contains invalid summary metadata: "
        f"summary contains unsupported exact value type: {value_type.__name__}"
    )


def _set_tree_value(
    destination: dict[str, object] | list[object],
    slot: str | int,
    value: object,
) -> None:
    if isinstance(destination, list):
        if type(slot) is not int:
            raise RuntimeError("internal summary sequence slot must be an integer")
        destination[slot] = value
        return
    if type(slot) is not str:
        raise RuntimeError("internal summary mapping slot must be a string")
    destination[slot] = value


def _json_tree(value: object) -> object:
    holder: list[object] = [None]
    worklist: list[
        tuple[
            object,
            int,
            frozenset[int],
            dict[str, object] | list[object],
            str | int,
        ]
    ]
    worklist = [(value, 1, frozenset(), holder, 0)]
    scheduled_nodes = 1
    while worklist:
        source, nesting, ancestors, destination, slot = worklist.pop()
        source_type = type(source)
        if source_type is dict or source_type is FrozenMapping:
            if nesting > _MAX_SUMMARY_NESTING:
                raise SummaryContractError(
                    "canonical result contains invalid summary metadata: "
                    "summary nesting exceeds the explicit "
                    f"{_MAX_SUMMARY_NESTING}-level limit"
                )
            source_id = id(source)
            if source_id in ancestors:
                raise SummaryContractError(
                    "canonical result contains invalid summary metadata: "
                    "summary container cycle is not supported"
                )
            child_ancestors = ancestors | {source_id}
            mapping = cast(dict[object, object] | FrozenMapping, source)
            child_count = len(mapping)
            if scheduled_nodes + child_count > _MAX_SUMMARY_NODES:
                raise SummaryContractError(
                    "canonical result contains invalid summary metadata: "
                    "summary node count exceeds the explicit "
                    f"{_MAX_SUMMARY_NODES}-node limit"
                )
            scheduled_nodes += child_count
            normalized_mapping: dict[str, object] = {}
            _set_tree_value(destination, slot, normalized_mapping)
            items: list[tuple[str, object]] = []
            for key, item in mapping.items():
                if type(key) is not str or "\x00" in key:
                    raise SummaryContractError(
                        "canonical result contains invalid summary metadata: "
                        "summary mapping keys must be NUL-free exact strings"
                    )
                try:
                    _ = key.encode("utf-8", errors="strict")
                except UnicodeError as exc:
                    raise SummaryContractError(
                        "canonical result contains invalid summary metadata: "
                        "summary mapping keys must contain valid UTF-8 text"
                    ) from exc
                items.append((key, item))
            for key, item in reversed(items):
                worklist.append(
                    (
                        item,
                        nesting + 1,
                        child_ancestors,
                        normalized_mapping,
                        key,
                    )
                )
            continue
        if source_type is list or source_type is tuple:
            if nesting > _MAX_SUMMARY_NESTING:
                raise SummaryContractError(
                    "canonical result contains invalid summary metadata: "
                    "summary nesting exceeds the explicit "
                    f"{_MAX_SUMMARY_NESTING}-level limit"
                )
            source_id = id(source)
            if source_id in ancestors:
                raise SummaryContractError(
                    "canonical result contains invalid summary metadata: "
                    "summary container cycle is not supported"
                )
            child_ancestors = ancestors | {source_id}
            sequence = cast(list[object] | tuple[object, ...], source)
            child_count = len(sequence)
            if scheduled_nodes + child_count > _MAX_SUMMARY_NODES:
                raise SummaryContractError(
                    "canonical result contains invalid summary metadata: "
                    "summary node count exceeds the explicit "
                    f"{_MAX_SUMMARY_NODES}-node limit"
                )
            scheduled_nodes += child_count
            normalized_sequence: list[object] = [None] * child_count
            _set_tree_value(destination, slot, normalized_sequence)
            for index in range(child_count - 1, -1, -1):
                worklist.append(
                    (
                        sequence[index],
                        nesting + 1,
                        child_ancestors,
                        normalized_sequence,
                        index,
                    )
                )
            continue
        _set_tree_value(destination, slot, _summary_scalar(source))
    return holder[0]


#: The registry key of the m-mode arm of the tagged solver union.
MMODE_SOLVER_KEY = "mmode"

#: What each grid exposure rule means, published beside its name.
EXPOSURE_RULE_DESCRIPTIONS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "full_cadence": (
            "every sample is cadence_seconds wide; the last may run past the "
            "end of the observation interval"
        ),
        "clip_last": (
            "every sample is cadence_seconds wide except the last, which ends at "
            "the end of the observation interval"
        ),
        # The exact turn coordinate is authoritative and UTC is an *output and
        # provenance* coordinate: an m-mode grid's per-sample widths are mapped
        # from its retained exposure edges, so they are neither a cadence nor a
        # remaining-duration clamp.
        MMODE_GRID_EXPOSURE_RULE: (
            "exact ERA top-hat exposure edges mapped to UTC "
            "(radiosim.mmode-era-turn-grid.v1)"
        ),
    }
)


def _observation_summary(
    result: SimulationResult,
    center_iso: npt.NDArray[np.str_],
) -> dict[str, object]:
    """Return the observation block, truthful for either solver arm.

    The in-memory, summary JSON, HDF5, UVFITS, and Measurement Set paths all
    write the same synthesized UTC sample centres and integration widths.  A direct
    grid's widths are one repeated cadence and were fully described by the
    cadence already; an m-mode grid's are not, so the block publishes the
    extremes and the count of distinct widths alongside the rule that produced
    them.  Summary JSON stays metadata-only either way: this adds scalars, never
    the per-sample array.

    ``start_time_iso_utc`` is the grid's own start label: for a ``rime`` run
    every digit of the configured start, for an ``mmode`` run the millisecond
    label its ERA anchor publishes.  ``first_center_iso_utc`` and
    ``last_center_iso_utc`` are the sample centres rounded to the nanosecond;
    the exact centres are the two-part Julian dates in the HDF5 result.
    """
    widths = np.asarray(result.time_grid.integration_time_seconds, dtype=np.float64)
    block: dict[str, object] = {
        "start_time_iso_utc": result.time_grid.start_time_iso,
        "first_center_iso_utc": str(center_iso[0]),
        "last_center_iso_utc": str(center_iso[-1]),
        "count": len(result.time_grid),
        "cadence_seconds": result.time_grid.cadence_seconds,
        "duration_seconds": result.time_grid.duration_seconds,
        "interval_semantics": result.time_grid.interval_semantics,
        "exposure_rule": result.time_grid.exposure_rule,
        "exposure_rule_description": EXPOSURE_RULE_DESCRIPTIONS[
            result.time_grid.exposure_rule
        ],
    }
    if result.solver.solver == MMODE_SOLVER_KEY or len(np.unique(widths)) > 1:
        block["minimum_integration_time_seconds"] = float(np.min(widths))
        block["maximum_integration_time_seconds"] = float(np.max(widths))
        block["distinct_integration_time_count"] = int(np.unique(widths).size)
    return block


def _summary_payload(result: SimulationResult) -> dict[str, object]:
    if type(result) is not SimulationResult:
        raise TypeError("result must be an exact SimulationResult")
    try:
        centers = result.time_grid.as_astropy().utc
        # Nanosecond labels; astropy's default of three digits would hide a
        # sub-millisecond start.  ``start_time_iso_utc`` carries every digit.
        centers.precision = 9
        center_iso = np.atleast_1d(np.asarray(centers.isot, dtype=str))
        selection_snapshot = result.selection.to_snapshot()
        payload: dict[str, object] = {
            # This document carries an ``execution`` block and, in
            # the ``solver`` and ``performance`` blocks below, the solved
            # components, their element counts, and the two per-component
            # timings.  The bump is deliberately
            # *minor* where the HDF5 schema takes a major one in the same
            # slice.  The HDF5 reader rejects any version but its own and any
            # solver field set but its own, so old and new files are mutually
            # unreadable; this document has no reader, nothing was removed or
            # retyped, and every ``1.0.0`` key survives at the same path with
            # the same meaning.
            "schema": {
                "name": SUMMARY_SCHEMA_NAME,
                "version": SUMMARY_SCHEMA_VERSION,
            },
            "result": {
                "schema": result.schema_version,
                "shape": list(result.visibilities.shape),
                "dtype": result.visibilities.dtype.name,
                "units": {"visibility": "Jy", "weight": "dimensionless"},
                # The producer version ``provenance_sha256`` binds.  Recording
                # it makes the digest checkable from this document alone, and
                # it is the result's own value, not the version installed when
                # the summary happens to be written.
                "radiosim_version": result.radiosim_version,
                "scientific_sha256": result.scientific_sha256,
                "provenance_sha256": result.provenance_sha256,
                # Which run made the result (summary ``1.5.0``, additive).  In
                # neither fingerprint.
                "run_id": result.run_id,
                "flag_count": int(np.count_nonzero(result.flags)),
                "weight_minimum": float(np.min(result.weights)),
                "weight_maximum": float(np.max(result.weights)),
                "axis_counts": {
                    "time": int(result.visibilities.shape[0]),
                    "baseline": int(result.visibilities.shape[1]),
                    "frequency": int(result.visibilities.shape[2]),
                    "correlation": int(result.visibilities.shape[3]),
                },
            },
            "observation": _observation_summary(result, center_iso),
            "frequency": {
                "count": int(result.frequencies_hz.size),
                "minimum_center_hz": float(np.min(result.frequencies_hz)),
                "maximum_center_hz": float(np.max(result.frequencies_hz)),
                "minimum_width_hz": float(np.min(result.channel_widths_hz)),
                "maximum_width_hz": float(np.max(result.channel_widths_hz)),
            },
            "correlation": {
                "labels": list(result.correlations),
                "basis": result.polarization_basis,
            },
            "receptors": _receptor_summary(result),
            "jones": _jones_summary(result),
            "instrument": {
                "name": result.instrument.name,
                "instrument_sha256": result.instrument.provenance.instrument_sha256,
                "antenna_count": len(result.instrument.antennas),
                "selected_baseline_count": len(result.selection.baselines),
                "selection": selection_snapshot,
            },
            "phase_center": result.phase_center.to_snapshot(),
            "beam": result.beam_state.to_snapshot(),
            "backend": result.backend.to_snapshot(),
            # The summary carries whichever arm of the strict tagged solver union
            # the run produced, and stays metadata-only either way.  The
            # ``rime`` snapshot is byte-identical to what it was before the
            # union existed; an m-mode run publishes its own exact key set,
            # including the frame-certificate and bundled-IERS digests, so a
            # reader can never mistake one arm for the other.
            "solver": result.solver.to_snapshot(),
            # Whether any read of the pinned IERS table used a predicted UT1-UTC
            # or polar-motion value (summary ``1.4.0``, additive).
            "earth_orientation": dict(result.earth_orientation),
            "execution": _execution_summary(result),
            "resolved_config": result.resolved_config,
            "configuration_provenance": result.configuration_provenance,
            "performance": result.performance.to_snapshot(),
            "history": list(result.history),
            "excluded_payloads": list(_EXCLUDED_PAYLOADS),
        }
        # A noisy result adds a bounded ``noise`` block: the generator, seed,
        # choices, parent noiseless digest and the sigma range.  A result
        # without noise adds nothing, so its summary is unchanged.
        payload.update(noise_summary_block(result.noise, result.noise_sigma))
        tree = _json_tree(payload)
        if type(tree) is not dict:
            raise TypeError("summary root did not normalize to an object")
        normalized = cast(dict[str, object], tree)
        return dict(sorted(normalized.items()))
    except SummaryContractError:
        raise
    except (TypeError, ValueError, OverflowError) as exc:
        raise SummaryContractError(
            "canonical result could not be represented by the summary schema"
        ) from exc


def _encode_summary(result: SimulationResult) -> bytes:
    try:
        payload = _json_tree(_summary_payload(result))
        if type(payload) is not dict:
            raise TypeError("summary root must be an object")
        encoded = (
            json.dumps(
                payload,
                allow_nan=False,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )
            + "\n"
        ).encode("utf-8", errors="strict")
    except SummaryContractError:
        raise
    except (TypeError, ValueError, OverflowError, UnicodeError) as exc:
        raise SummaryContractError(
            "canonical result contains invalid summary metadata"
        ) from exc
    if len(encoded) > _MAX_SUMMARY_BYTES:
        raise SummaryContractError(
            "encoded result summary exceeds the 16 MiB contract limit"
        )
    return encoded


def _validate_summary_target(path: Path, *, overwrite: object) -> Path:
    if type(overwrite) is not bool:
        raise TypeError("overwrite must be a boolean")
    current = Path(path.anchor)
    for component in path.parent.parts[1:]:
        current = current / component
        try:
            status = current.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(status.st_mode) or not stat.S_ISDIR(status.st_mode):
            raise OutputPathError(f"summary output ancestor is unsafe: {current}")
    try:
        status = path.lstat()
    except FileNotFoundError:
        return path
    if stat.S_ISLNK(status.st_mode) or not stat.S_ISREG(status.st_mode):
        raise OutputPathError(
            f"summary output target is not a regular non-symlink file: {path}"
        )
    if not overwrite:
        raise OverwriteRefusedError(f"output target already exists: {path}")
    return path


def write_result_summary_json(
    result: SimulationResult,
    path: str | Path,
    *,
    overwrite: bool = False,
) -> Path:
    """Write one bounded metadata-only result summary atomically."""
    encoded = _encode_summary(result)
    normalized = normalize_result_path(path, ResultFormat.SUMMARY_JSON)
    final = _validate_summary_target(normalized, overwrite=overwrite)
    parent_fd = -1
    temporary_fd = -1
    temporary: Path | None = None
    published = False
    try:
        parent_fd = open_parent_directory(final.parent, create=True)
        temporary_fd, temporary = create_sibling_temporary(final, parent_fd)
        try:
            view = memoryview(encoded)
            while view:
                written = os.write(temporary_fd, view)
                if written <= 0:
                    raise AtomicWriteError(
                        "summary temporary file write made no progress"
                    )
                view = view[written:]
            fsync_file(temporary_fd)
            os.close(temporary_fd)
            temporary_fd = -1
            observed = temporary.read_bytes()
            if observed != encoded:
                raise SummaryContractError(
                    "temporary result summary failed exact read-back verification"
                )
            if overwrite:
                publish_replace(temporary, final, parent_fd)
                published = True
            else:
                publish_no_clobber(temporary, final, parent_fd)
                published = True
                try:
                    unlink_temporary(temporary, parent_fd)
                except OSError as exc:
                    raise PartialCleanupError(temporary) from exc
            fsync_directory(parent_fd)
            return final
        except Exception as exc:
            if not published:
                try:
                    unlink_temporary(temporary, parent_fd)
                except FileNotFoundError:
                    pass
                except OSError:
                    raise PartialCleanupError(temporary) from exc
            if isinstance(exc, ResultIOError):
                raise
            raise AtomicWriteError(
                f"atomic summary transaction failed before publication: {final}"
            ) from exc
    finally:
        if temporary_fd >= 0:
            os.close(temporary_fd)
        if parent_fd >= 0:
            os.close(parent_fd)


__all__ = [
    "SUMMARY_SCHEMA_NAME",
    "SUMMARY_SCHEMA_VERSION",
    "write_result_summary_json",
]
