"""The checkpoint identity: one digest per input that enters a run's result.

A resume recomputes every component after ``Simulator.setup()`` and compares
it with the digests the interrupted run stored; any difference is refused and
named (:class:`~radiosim.jobs.checkpoint.CheckpointMismatchError`).  The
components cover what ``scientific_sha256`` and ``provenance_sha256`` bind, the
solver's own input arrays (so a network catalogue that changed between the two
runs is caught), the backend and device, the worker count, the pinned
Earth-orientation table, and the bytes of the imported package's sources.
"""

from __future__ import annotations

import dataclasses
import enum
import hashlib
import math
import struct
from collections.abc import Mapping
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, TypeGuard, cast

import numpy as np

from radiosim.core.long_double import canonical_long_double
from radiosim.jobs.checkpoint import CHECKPOINT_FORMAT

if TYPE_CHECKING:
    from radiosim.api.simulator import Simulator

__all__ = ["checkpoint_identity", "deep_digest", "package_source_sha256"]


# ``isinstance`` against a generic class (NumPy's, ``memoryview``) narrows to unknown type
# arguments; these guards check exactly the same classes and name them with
# their declared defaults.
def _is_integer(value: object) -> TypeGuard[int | np.integer]:
    return isinstance(value, int | np.integer)


def _is_real(value: object) -> TypeGuard[float | np.floating]:
    return isinstance(value, float | np.floating)


def _is_complex(value: object) -> TypeGuard[complex | np.complexfloating]:
    return isinstance(value, complex | np.complexfloating)


def _is_long_double(value: object) -> TypeGuard[np.generic]:
    # The exact scalar types: where ``np.longdouble`` is binary64 its dtype
    # compares equal to ``float64``'s, but ``np.float64`` is another class.
    return type(value) in (np.longdouble, np.clongdouble)


def _is_buffer(value: object) -> TypeGuard[bytes | bytearray | memoryview]:
    return isinstance(value, bytes | bytearray | memoryview)


def _is_array(value: object) -> TypeGuard[np.ndarray]:
    return isinstance(value, np.ndarray)


class _ModelDump(Protocol):
    """A pydantic model, as far as the identity uses one."""

    def model_dump(self, *, mode: str) -> object: ...


def _has_model_dump(value: object) -> TypeGuard[_ModelDump]:
    return hasattr(value, "model_dump")


def _feed(digest: Any, value: Any) -> None:
    """Feed one value, tagged by kind, into ``digest`` (exact and unambiguous)."""

    def tag(kind: bytes, payload: bytes = b"") -> None:
        digest.update(kind + struct.pack(">Q", len(payload)) + payload)

    if value is None:
        tag(b"N")
    elif isinstance(value, bool | np.bool_):
        tag(b"B", b"1" if value else b"0")
    elif isinstance(value, enum.Enum):
        tag(b"E")
        _feed(digest, value.value)
    elif _is_long_double(value):
        # A long-double scalar keeps every bit it carries: ``float()`` and
        # ``complex()`` below would round it to binary64.
        _feed(digest, np.asarray(value))
    elif _is_integer(value):
        tag(b"I", str(int(value)).encode())
    elif _is_real(value):
        number = float(value)
        tag(b"F", ("nan" if math.isnan(number) else number.hex()).encode())
    elif _is_complex(value):
        tag(b"C")
        _feed(digest, complex(value).real)
        _feed(digest, complex(value).imag)
    elif isinstance(value, str):
        tag(b"S", value.encode("utf-8"))
    elif _is_buffer(value):
        tag(b"Y", bytes(value))
    elif isinstance(value, Path):
        tag(b"P", str(value).encode("utf-8"))
    elif _is_array(value):
        array = np.ascontiguousarray(value)
        if array.dtype.hasobject:
            tag(b"O", repr(array.shape).encode())
            for item in array.ravel().tolist():
                _feed(digest, item)
        else:
            tag(b"A", f"{array.dtype.str}{array.shape}".encode())
            # Long-double padding bytes carry no value and hold leftovers that
            # differ from process to process on x86-64; they are zeroed.
            tag(b"D", canonical_long_double(array).tobytes())
    elif isinstance(value, Mapping):
        mapping = cast(Mapping[Any, Any], value)
        keys = sorted(mapping, key=str)
        tag(b"M", str(len(keys)).encode())
        for key in keys:
            _feed(digest, str(key))
            _feed(digest, mapping[key])
    elif dataclasses.is_dataclass(value) and not isinstance(value, type):
        tag(b"K", type(value).__qualname__.encode())
        for item in dataclasses.fields(value):
            _feed(digest, item.name)
            _feed(digest, getattr(value, item.name))
    elif isinstance(value, set | frozenset):
        items = sorted(cast(set[Any], value), key=repr)
        tag(b"T", str(len(items)).encode())
        for item in items:
            _feed(digest, item)
    elif isinstance(value, list | tuple):
        sequence = cast(list[Any] | tuple[Any, ...], value)
        tag(b"L", str(len(sequence)).encode())
        for item in sequence:
            _feed(digest, item)
    elif _has_model_dump(value):
        tag(b"Z", type(value).__qualname__.encode())
        _feed(digest, value.model_dump(mode="json"))
    else:
        raise TypeError(
            f"a checkpoint identity cannot hash a {type(value).__qualname__}"
        )


def deep_digest(value: Any) -> str:
    """SHA-256 of ``value``'s kind-tagged contents (arrays by their bytes)."""
    digest = hashlib.sha256()
    _feed(digest, value)
    return digest.hexdigest()


@cache
def package_source_sha256() -> str:
    """SHA-256 over every ``.py`` file of the imported ``radiosim`` package.

    Sorted by path relative to the package, each path and file length-prefixed.
    The version string does not change when a development checkout is edited;
    these bytes do.
    """
    import radiosim

    root = Path(radiosim.__file__).resolve().parent
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        relative = path.relative_to(root).as_posix().encode("utf-8")
        data = path.read_bytes()
        digest.update(struct.pack(">Q", len(relative)) + relative)
        digest.update(struct.pack(">Q", len(data)) + data)
    return digest.hexdigest()


def checkpoint_identity(simulator: Simulator) -> dict[str, str]:
    """The identity components of a set-up simulator's run."""
    from radiosim.core.mmode.time import installed_iers
    from radiosim.core.result import installed_radiosim_version

    resolved = simulator._resolved  # pyright: ignore[reportPrivateUsage]
    backend = simulator._backend  # pyright: ignore[reportPrivateUsage]
    instrument_state = simulator._instrument_state  # pyright: ignore[reportPrivateUsage]
    sky_model = simulator._sky_model  # pyright: ignore[reportPrivateUsage]
    if backend is None or instrument_state is None or sky_model is None:
        raise RuntimeError("a checkpoint identity needs a set-up simulator")
    provenance = simulator.provenance
    grid = resolved.observation.time_grid
    iers = installed_iers()
    precision = backend.precision
    components: dict[str, Any] = {
        "checkpoint_format": CHECKPOINT_FORMAT,
        "resolved_config": resolved.to_json_safe(),
        "drawn_sky_seeds": dict(simulator._drawn_sky_seeds),  # pyright: ignore[reportPrivateUsage]
        "configuration_provenance": (
            None if provenance is None else provenance.to_json_safe()
        ),
        "history": simulator._result_history(),  # pyright: ignore[reportPrivateUsage]
        "instrument": simulator.instrument.to_snapshot(),
        "selection": instrument_state.selection.to_snapshot(),
        "beam": simulator.beam_state.to_snapshot(),
        "receptors": simulator.receptors.to_snapshot(),
        "jones": simulator.jones_terms.to_snapshot(),
        "phase_center": simulator.phase_center.to_snapshot(),
        "time_grid": (
            np.asarray(grid.utc_jd1, dtype=np.float64),
            np.asarray(grid.utc_jd2, dtype=np.float64),
            np.asarray(grid.integration_time_seconds, dtype=np.float64),
        ),
        "frequencies": (
            np.asarray(resolved.frequency.channel_frequencies_hz, dtype=np.float64),
            np.asarray(resolved.frequency.channel_widths_hz, dtype=np.float64),
        ),
        "sky_inputs": {
            "source_arrays": simulator.source_arrays,
            "point": sky_model.point,
            "healpix": sky_model.healpix,
        },
        "backend": {
            "requested": resolved.execution.backend_strategy,
            "name": backend.name,
            "device_kind": backend.device_kind,
            "requested_precision": resolved.execution.precision.model_dump(mode="json"),
            "actual_precision": (
                None if precision is None else precision.model_dump(mode="json")
            ),
            "output_dtype": np.dtype(backend.get_complex_dtype("output")).str,
        },
        "solver": {
            "simulator": resolved.execution.simulator,
            "sky_representation": resolved.visibility["sky_representation"],
            "workers": resolved.execution.solver.workers,
        },
        "radiosim_version": installed_radiosim_version(),
        "radiosim_source": package_source_sha256(),
        "earth_orientation_table": (iers.table_sha256, iers.package_version),
    }
    return {name: deep_digest(value) for name, value in sorted(components.items())}
