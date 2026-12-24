"""Per-time-block checkpoints of a direct-sum run, and their exact restore.

A checkpoint is the set of finished time steps of every worker share of every
solver pass, cut only after a block that ``core/contraction.py::time_blocks``
yielded has been fully contracted.  Restarting ``time_blocks`` at such a
boundary, with the share's own ``n_times``, rebuilds the same later blocks, so
a resumed run makes the same kernel calls with the same batching as the run it
resumes, and its cube holds the same bytes.

Layout (``<runs-dir>/<run-id>.partial/``, never inside a published run):

- ``lock``: held with ``flock`` by the one process running this run;
- ``identity.json``: the per-component digests of everything that enters the
  result (:mod:`radiosim.jobs.identity`), written when the first solve starts;
- ``p<pass>-s<share>-t<first>-<stop>.rsck``: the steps ``[first, stop)`` of one
  share of one pass, appended once per commit.  A block file is the magic line,
  the header length, the JSON header, the raw payload, and last the SHA-256 of
  every byte before it, so a change to any byte of the file, header or payload,
  is detected before anything in it is read.

Every file is written to a dot-prefixed temporary sibling, ``fsync``-ed and
moved into place with ``os.replace``.  A named ``.rsck`` file therefore never
holds a partial write; one that fails verification was damaged from outside
and is refused (:class:`CheckpointDamagedError`), never read as data.
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import secrets
import shutil
import struct
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeGuard

import numpy as np

__all__ = [
    "CHECKPOINT_FORMAT",
    "CheckpointDamagedError",
    "CheckpointError",
    "CheckpointLockedError",
    "CheckpointMismatchError",
    "CheckpointStore",
    "CheckpointUnsupportedError",
    "NoCheckpointError",
    "PassCheckpoint",
    "ShareCheckpoint",
]

#: The literal naming this checkpoint layout; it is one identity component.
CHECKPOINT_FORMAT = "radiosim.run-checkpoint.v2"
_BLOCK_SCHEMA = "radiosim.run-checkpoint-block.v2"
_IDENTITY_SCHEMA = "radiosim.run-checkpoint-identity.v1"
_MAGIC = b"RADIOSIM-CHECKPOINT-BLOCK\n"
_HEADER_LIMIT = 16 * 1024 * 1024
#: The trailing SHA-256 of every byte before it.
_DIGEST_SIZE = 32
#: Every key a block header holds, no more and no less.
_HEADER_KEYS = frozenset(
    {
        "schema",
        "identity_sha256",
        "pass",
        "label",
        "n_times",
        "workers",
        "share",
        "share_start",
        "share_stop",
        "first",
        "stop",
        "shape",
        "dtype",
        "payload_sha256",
        "earth_orientation_rows",
        "compiled_kernel_called",
    }
)
_BLOCK_NAME = re.compile(r"p(\d{2})-s(\d{3})-t(\d{8})-(\d{8})\.rsck\Z")
#: The Earth-orientation quantities a use record keeps rows of.
_EARTH_ORIENTATION_QUANTITIES = ("ut1_utc", "polar_motion")


class CheckpointError(RuntimeError):
    """A checkpoint cannot be used.  Subclasses say why."""


class NoCheckpointError(CheckpointError):
    """The run wrote no checkpoint that a resume could start from."""


class CheckpointMismatchError(CheckpointError):
    """The checkpoint belongs to a run whose inputs differ from this one's.

    ``components`` names every identity component that differs.
    """

    def __init__(self, message: str, *, components: Sequence[str] = ()) -> None:
        super().__init__(message)
        self.components = tuple(components)


class CheckpointDamagedError(CheckpointError):
    """A named checkpoint file does not verify (damaged outside RadioSim)."""


class CheckpointLockedError(CheckpointError):
    """Another live process holds the run's checkpoint lock."""


class CheckpointUnsupportedError(CheckpointError):
    """Checkpoints and resume are not available for this run's solver."""


def _fsync_directory(path: Path) -> None:
    try:
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    except OSError:
        return
    try:
        os.fsync(descriptor)
    except OSError:
        pass
    finally:
        os.close(descriptor)


def _write_temporary(target: Path, chunks: Sequence[bytes]) -> Path:
    """Write ``chunks`` to a synced, dot-prefixed temporary sibling of ``target``."""
    temporary = target.with_name(f".{target.name}.{secrets.token_hex(6)}.tmp")
    descriptor = os.open(
        temporary,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
        0o600,
    )
    try:
        for chunk in chunks:
            view = memoryview(chunk)
            while view:
                written = os.write(descriptor, view)
                view = view[written:]
        os.fsync(descriptor)
    except BaseException:
        os.close(descriptor)
        _discard(temporary)
        raise
    os.close(descriptor)
    return temporary


def _discard(temporary: Path) -> None:
    try:
        os.unlink(temporary)
    except OSError:
        pass


def _publish(temporary: Path, target: Path) -> None:
    """Move a written temporary into place; ``target`` is complete or absent."""
    try:
        os.replace(temporary, target)
    except BaseException:
        _discard(temporary)
        raise
    _fsync_directory(target.parent)


def _atomic_write(target: Path, chunks: Sequence[bytes]) -> None:
    """Write ``chunks`` to ``target`` through a synced temporary sibling."""
    _publish(_write_temporary(target, chunks), target)


def _encode_json(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


@dataclass(frozen=True, slots=True)
class _Block:
    """One verified checkpoint file (its payload is read on restore)."""

    path: Path
    pass_index: int
    share_index: int
    first: int
    stop: int
    header: Mapping[str, Any]
    payload_offset: int
    #: The trailing digest the file was verified with.
    file_sha256: bytes


def _is_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_json_object(value: object) -> TypeGuard[dict[str, Any]]:
    """Whether a parsed JSON value is an object (JSON object keys are strings)."""
    return isinstance(value, dict)


def _is_json_array(value: object) -> TypeGuard[list[object]]:
    """Whether a parsed JSON value is an array."""
    return isinstance(value, list)


def _header_problem(header: Mapping[str, Any]) -> str | None:
    """Why a parsed header is not a well-formed block header, or ``None``."""
    if frozenset(header) != _HEADER_KEYS:
        missing = sorted(_HEADER_KEYS - set(header))
        extra = sorted(set(header) - _HEADER_KEYS)
        return f"header keys differ (missing {missing}, unexpected {extra})"
    for key in (
        "pass",
        "n_times",
        "workers",
        "share",
        "share_start",
        "share_stop",
        "first",
        "stop",
    ):
        if not _is_int(header[key]):
            return f"header field {key!r} is not an integer"
    if not isinstance(header["label"], str):
        return "header field 'label' is not a string"
    if not isinstance(header["compiled_kernel_called"], bool):
        return "header field 'compiled_kernel_called' is not a boolean"
    shape = header["shape"]
    if not _is_json_array(shape) or not all(_is_int(n) and n >= 0 for n in shape):
        return "header field 'shape' is not a list of sizes"
    rows = header["earth_orientation_rows"]
    if (
        not _is_json_object(rows)
        or set(rows) != set(_EARTH_ORIENTATION_QUANTITIES)
        or not all(
            _is_json_array(values) and all(_is_int(row) for row in values)
            for values in rows.values()
        )
    ):
        return "header field 'earth_orientation_rows' is malformed"
    return None


def _read_block(path: Path, identity_sha256: str) -> _Block:
    """Verify every part of one block file; never return unverified data."""

    def damaged(reason: str) -> CheckpointDamagedError:
        return CheckpointDamagedError(
            f"checkpoint file {path} is damaged ({reason}); a file written by "
            "RadioSim is complete or absent, so this one was changed outside it. "
            "The resume is refused rather than recomputing silently: move the "
            "file away to resume from the steps before it, or delete the run's "
            "checkpoint directory to start again"
        )

    match = _BLOCK_NAME.fullmatch(path.name)
    if match is None:
        raise damaged("unexpected file name")
    data = path.read_bytes()
    if not data.startswith(_MAGIC):
        raise damaged("missing magic line")
    offset = len(_MAGIC)
    if len(data) < offset + 8 + _DIGEST_SIZE:
        raise damaged("truncated file")
    # The whole file, header included, is checked before any of it is parsed:
    # a header field that still parses (an Earth-orientation row index, the
    # compiled-kernel flag) is data that enters provenance_sha256.
    file_sha256 = data[-_DIGEST_SIZE:]
    data = data[:-_DIGEST_SIZE]
    if hashlib.sha256(data).digest() != file_sha256:
        raise damaged("file SHA-256 does not match")
    (header_length,) = struct.unpack(">Q", data[offset : offset + 8])
    offset += 8
    if header_length > _HEADER_LIMIT or len(data) < offset + header_length:
        raise damaged("truncated header")
    try:
        header = json.loads(data[offset : offset + header_length].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise damaged(f"header is not JSON: {exc}") from exc
    offset += header_length
    if not _is_json_object(header) or header.get("schema") != _BLOCK_SCHEMA:
        raise damaged("unknown block schema")
    problem = _header_problem(header)
    if problem is not None:
        raise damaged(problem)
    try:
        pass_index = int(match.group(1))
        share_index = int(match.group(2))
        first = int(match.group(3))
        stop = int(match.group(4))
        if (
            header["pass"] != pass_index
            or header["share"] != share_index
            or header["first"] != first
            or header["stop"] != stop
        ):
            raise damaged("header disagrees with the file name")
        shape = tuple(int(n) for n in header["shape"])
        dtype = np.dtype(str(header["dtype"]))
    except (KeyError, TypeError, ValueError) as exc:
        raise damaged(f"malformed header: {exc}") from exc
    if header.get("identity_sha256") != identity_sha256:
        raise CheckpointMismatchError(
            f"checkpoint file {path} belongs to another checkpoint identity",
            components=("identity",),
        )
    if not shape or shape[0] != stop - first or stop <= first:
        raise damaged("payload shape does not match the step range")
    expected = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
    payload = memoryview(data)[offset:]
    if len(payload) != expected:
        raise damaged(f"payload holds {len(payload)} bytes instead of {expected}")
    if hashlib.sha256(payload).hexdigest() != header.get("payload_sha256"):
        raise damaged("payload SHA-256 does not match")
    return _Block(
        path=path,
        pass_index=pass_index,
        share_index=share_index,
        first=first,
        stop=stop,
        header=header,
        payload_offset=offset,
        file_sha256=file_sha256,
    )


class CheckpointStore:
    """The checkpoints of one run: written by it, restored by its resume.

    Thread safe where it must be: worker threads write their own shares'
    files; passes are opened by the thread that calls the solver.
    """

    def __init__(
        self,
        directory: Path,
        *,
        every_seconds: float,
        resuming: bool,
        cancel_requested: Callable[[], bool],
    ) -> None:
        if not (every_seconds >= 0.0) or every_seconds == float("inf"):
            raise ValueError("checkpoint_every must be a finite number >= 0")
        self.directory = directory
        self.every_seconds = float(every_seconds)
        self.resuming = resuming
        self._cancel_requested = cancel_requested
        self._lock = threading.Lock()
        self._lock_descriptor: int | None = None
        self._identity_sha256: str | None = None
        self._pass_count = 0
        self._blocks: dict[tuple[int, int], list[_Block]] = {}
        self._earth_orientation_reads: Any = None
        self._compiled_calls: Callable[[], int] = lambda: 0
        self._compiled_calls_before = 0
        #: Whether any restored block was cut after the compiled kernel ran.
        self.restored_kernel_called = False
        #: Steps restored instead of computed, over every pass.
        self.restored_steps = 0
        #: Finished steps a stopping run could not write, one entry per share:
        #: ``{"pass", "share", "first", "stop", "error"}`` (a resume computes them).
        self.unsaved: list[dict[str, Any]] = []
        #: The typed refusal this store raised, for the CLI's exit status.
        self.refusal: CheckpointError | None = None
        #: Passes that ended, and the whole store once the run ended: a block
        #: of either is never published (checked under ``_lock``, as every
        #: publication is), whatever a worker still running tries to write.
        self._closed_passes: set[int] = set()
        self._closed = False

    def bind_cancel(self, cancel_requested: Callable[[], bool]) -> None:
        """Name the cancel token a commit checks (set once the job exists)."""
        self._cancel_requested = cancel_requested

    # ------------------------------------------------------------------ lock
    def acquire(self) -> None:
        """Take the run's lock for the life of this process."""
        try:
            import fcntl
        except ImportError as exc:  # pragma: no cover - Windows
            raise self.refuse(
                CheckpointUnsupportedError(
                    "checkpoints need POSIX file locks (flock), which this "
                    "platform does not have; run without --checkpoint-every"
                )
            ) from exc

        self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        descriptor = os.open(self.directory / "lock", os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            os.close(descriptor)
            if exc.errno in (errno.EAGAIN, errno.EACCES, errno.EWOULDBLOCK):
                raise CheckpointLockedError(
                    f"another process is running this run (it holds "
                    f"{self.directory / 'lock'})"
                ) from exc
            raise
        self._lock_descriptor = descriptor

    def release(self) -> None:
        if self._lock_descriptor is not None:
            os.close(self._lock_descriptor)
            self._lock_descriptor = None

    def remove(self) -> None:
        """Delete the whole checkpoint directory (the run finished)."""
        shutil.rmtree(self.directory, ignore_errors=True)
        self.release()

    # ------------------------------------------------------------------ run
    def refuse(self, error: CheckpointError) -> CheckpointError:
        self.refusal = error
        return error

    def begin_run(
        self,
        components: Mapping[str, str],
        *,
        earth_orientation_reads: Any,
        compiled_calls: Callable[[], int],
    ) -> None:
        """Bind the store to one solve: write, or check, the identity.

        On a resume this verifies every block file, merges the Earth-orientation
        rows the interrupted run read into ``earth_orientation_reads`` and
        records whether its compiled kernel had run.
        """
        identity_sha256 = hashlib.sha256(
            _encode_json({"schema": _IDENTITY_SCHEMA, "components": dict(components)})
        ).hexdigest()
        self._earth_orientation_reads = earth_orientation_reads
        self._compiled_calls = compiled_calls
        self._compiled_calls_before = compiled_calls()
        self._pass_count = 0
        identity_path = self.directory / "identity.json"
        if not self.resuming:
            self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
            _atomic_write(
                identity_path,
                [
                    _encode_json(
                        {
                            "schema": _IDENTITY_SCHEMA,
                            "identity_sha256": identity_sha256,
                            "components": dict(components),
                        }
                    )
                ],
            )
            self._identity_sha256 = identity_sha256
            return
        try:
            stored = json.loads(identity_path.read_bytes().decode("utf-8"))
        except FileNotFoundError as exc:
            raise self.refuse(
                NoCheckpointError(
                    f"no checkpoint identity in {self.directory}: the run stopped "
                    "before its first solve began"
                )
            ) from exc
        except (UnicodeDecodeError, json.JSONDecodeError, OSError) as exc:
            raise self.refuse(
                CheckpointDamagedError(f"{identity_path} cannot be read: {exc}")
            ) from exc
        stored_components = (
            stored.get("components") if _is_json_object(stored) else None
        )
        if (
            not _is_json_object(stored_components)
            or stored.get("schema") != _IDENTITY_SCHEMA
        ):
            raise self.refuse(
                CheckpointDamagedError(f"{identity_path} is not a checkpoint identity")
            )
        differing = sorted(
            name
            for name in set(stored_components) | set(components)
            if stored_components.get(name) != components.get(name)
        )
        if differing:
            hints: list[str] = []
            if "drawn_sky_seeds" in differing:
                hints.append(
                    " A seed drawn at setup (sky_model.unseeded_random_sources: "
                    "draw_and_record) is new on every run, so such a run cannot be "
                    "resumed; give the source the seed its result records."
                )
            raise self.refuse(
                CheckpointMismatchError(
                    "the checkpoint belongs to a run whose inputs differ from this "
                    f"one's: {', '.join(differing)} differ. Nothing was reused or "
                    "recomputed." + "".join(hints),
                    components=differing,
                )
            )
        self._identity_sha256 = identity_sha256
        for leftover in self.directory.glob(".*.tmp"):
            try:
                leftover.unlink()
            except OSError:
                pass
        blocks: dict[tuple[int, int], list[_Block]] = {}
        try:
            for path in sorted(self.directory.glob("*.rsck")):
                block = _read_block(path, identity_sha256)
                blocks.setdefault((block.pass_index, block.share_index), []).append(
                    block
                )
        except CheckpointError as exc:
            raise self.refuse(exc) from exc
        passes: dict[int, _Block] = {}
        for key, chain in blocks.items():
            chain.sort(key=lambda block: block.first)
            # Every file of a pass names the same pass, and every file of a
            # share the same share: compared on each file, not the first only.
            for block in chain:
                model = passes.setdefault(key[0], block)
                for other, fields in (
                    (model, ("label", "n_times", "workers")),
                    (chain[0], ("share_start", "share_stop")),
                ):
                    if any(block.header[f] != other.header[f] for f in fields):
                        raise self.refuse(
                            CheckpointDamagedError(
                                f"checkpoint file {block.path} disagrees with "
                                f"{other.path} about its "
                                f"{'pass' if other is model else 'share'}"
                            )
                        )
            for previous, following in zip(chain, chain[1:], strict=False):
                if following.first != previous.stop:
                    raise self.refuse(
                        CheckpointDamagedError(
                            f"checkpoint chain of pass {key[0]} share {key[1]} has a "
                            f"gap or overlap at {following.path}"
                        )
                    )
            if chain[0].first != int(chain[0].header["share_start"]):
                raise self.refuse(
                    CheckpointDamagedError(
                        f"checkpoint chain of pass {key[0]} share {key[1]} does not "
                        f"start at its share's first step ({chain[0].path})"
                    )
                )
        for chain in blocks.values():
            for block in chain:
                rows = block.header["earth_orientation_rows"]
                for quantity in _EARTH_ORIENTATION_QUANTITIES:
                    earth_orientation_reads.add(
                        quantity, [int(row) for row in rows[quantity]]
                    )
                if block.header["compiled_kernel_called"] is True:
                    self.restored_kernel_called = True
        self._blocks = blocks

    def open_pass(self, *, label: str, n_times: int, workers: int) -> PassCheckpoint:
        """The next solver pass, in run order."""
        with self._lock:
            index = self._pass_count
            self._pass_count += 1
        if self._identity_sha256 is None:
            raise RuntimeError("a checkpoint pass opened before the run began")
        for (pass_index, _), chain in self._blocks.items():
            if pass_index != index:
                continue
            for block in chain:
                self._check_pass(
                    block, index=index, label=label, n_times=n_times, workers=workers
                )
        return PassCheckpoint(
            self, index=index, label=label, n_times=n_times, workers=workers
        )

    def _check_pass(
        self, block: _Block, *, index: int, label: str, n_times: int, workers: int
    ) -> None:
        header = block.header
        if (
            header.get("label") != label
            or header.get("n_times") != n_times
            or header.get("workers") != workers
        ):
            raise self.refuse(
                CheckpointMismatchError(
                    f"solver pass {index} is {label!r} over {n_times} time steps "
                    f"with {workers} workers, but its checkpoint was "
                    f"{header.get('label')!r} over {header.get('n_times')} with "
                    f"{header.get('workers')}",
                    components=("solver_pass",),
                )
            )

    # ------------------------------------------------------------- internals
    def chain(self, pass_index: int, share_index: int) -> list[_Block]:
        return self._blocks.get((pass_index, share_index), [])

    def earth_orientation_rows(self) -> dict[str, list[int]]:
        reads = self._earth_orientation_reads
        if reads is None:
            return {quantity: [] for quantity in _EARTH_ORIENTATION_QUANTITIES}
        return {
            quantity: [int(row) for row in reads.rows(quantity)]
            for quantity in _EARTH_ORIENTATION_QUANTITIES
        }

    def kernel_called(self) -> bool:
        return self._compiled_calls() > self._compiled_calls_before

    def note_restored(self, count: int) -> None:
        with self._lock:
            self.restored_steps += count

    def note_unsaved(self, entry: Mapping[str, Any]) -> None:
        with self._lock:
            self.unsaved.append(dict(entry))

    def publish(self, pass_index: int, temporary: Path, target: Path) -> bool:
        """Move one written block file into place, unless its pass has ended.

        The check and the move hold the store's lock, which :meth:`close_pass`
        and :meth:`close` take too: once either returns, no block of that pass
        (or of the run) reaches the directory.  A refused block is discarded.
        """
        with self._lock:
            if self._closed or pass_index in self._closed_passes:
                _discard(temporary)
                return False
            _publish(temporary, target)
            return True

    def close_pass(self, pass_index: int) -> None:
        """The pass ended: none of its shares may write any more."""
        with self._lock:
            self._closed_passes.add(pass_index)

    def close(self) -> int:
        """End all writing for this run; return the steps the files then hold.

        Counted from the block files themselves after the lock is taken, so a
        write that a signal interrupted after its move is counted, and one
        refused or never made is not: the count is what a resume restores.
        """
        with self._lock:
            self._closed = True
        return self.file_steps()

    def file_steps(self) -> int:
        """The steps the directory's named block files hold, by their names."""
        total = 0
        for path in self.directory.glob("*.rsck"):
            match = _BLOCK_NAME.fullmatch(path.name)
            if match is not None:
                total += max(0, int(match.group(4)) - int(match.group(3)))
        return total

    def census(self) -> int:
        """The steps of the block files that verify, before a resume runs.

        A resume records this count first, so a record left by a killed run
        (whose count was progress, not what was written) is corrected before
        anything can stop the resume.  A file that does not verify is not
        counted: the resume refuses such a directory when its solve begins.
        """
        try:
            stored = json.loads(
                (self.directory / "identity.json").read_bytes().decode("utf-8")
            )
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            return 0
        identity = stored.get("identity_sha256") if _is_json_object(stored) else None
        if not isinstance(identity, str):
            return 0
        total = 0
        for path in sorted(self.directory.glob("*.rsck")):
            try:
                block = _read_block(path, identity)
            except (CheckpointError, OSError):
                continue
            total += block.stop - block.first
        return total

    @property
    def stored_steps(self) -> int:
        """The steps the verified block files hold, over every pass and share.

        A resume restores exactly these, however early it is stopped again: a
        share it does not reach keeps its files for the next resume.
        """
        return sum(
            block.stop - block.first
            for chain in self._blocks.values()
            for block in chain
        )

    @property
    def stored_pass_steps(self) -> int:
        """The planned steps of every pass that has block files."""
        passes: dict[int, int] = {}
        for (pass_index, _), chain in self._blocks.items():
            passes[pass_index] = int(chain[0].header["n_times"])
        return sum(passes.values())

    @property
    def cancel_requested(self) -> bool:
        return self._cancel_requested()

    @property
    def identity_sha256(self) -> str | None:
        return self._identity_sha256


def unsaved_message(pass_index: int, first: int, stop: int, reason: str) -> str:
    """The sentence naming finished steps a stopping run could not write."""
    return (
        f"checkpoint: time steps [{first}, {stop}) of pass {pass_index} finished "
        f"but could not be written ({reason}); a resume computes them again"
    )


class PassCheckpoint:
    """One solver pass: ``execute_time_blocks`` over one partition."""

    def __init__(
        self,
        store: CheckpointStore,
        *,
        index: int,
        label: str,
        n_times: int,
        workers: int,
    ) -> None:
        from radiosim.core.solver_partition import partition_time_axis

        self.store = store
        self.index = index
        self.label = label
        self.n_times = n_times
        self.workers = workers
        self._shares = {
            block: position
            for position, block in enumerate(partition_time_axis(n_times, workers))
        }
        self._opened: list[ShareCheckpoint] = []
        self._opened_lock = threading.Lock()

    def share(
        self,
        start: int,
        stop: int,
        *,
        backend: Any,
        step_shape: tuple[int, ...],
        dtype: Any,
    ) -> ShareCheckpoint:
        position = self._shares.get((start, stop))
        if position is None:
            raise RuntimeError(
                f"time share [{start}, {stop}) is not part of pass {self.index}'s "
                "partition"
            )
        share = ShareCheckpoint(
            self,
            share_index=position,
            start=start,
            stop=stop,
            backend=backend,
            step_shape=tuple(int(n) for n in step_shape),
            dtype=np.dtype(dtype),
        )
        with self._opened_lock:
            self._opened.append(share)
        return share

    def commit_finished(self, error: BaseException) -> None:
        """Commit every share's finished, unwritten blocks; the pass stopped.

        Called once the pass ends with ``error``.  Nothing is written for a
        refused checkpoint (``store.refusal``): the directory belongs to another
        run's inputs.  A write that fails is named in a note on ``error`` and in
        ``store.unsaved``, and does not replace ``error``; nor does an exception
        that is not an ``Exception`` (``KeyboardInterrupt``, ``SystemExit``)
        raised during the writes: it stops them, the shares not yet written are
        named the same way, and ``error`` goes on.
        """
        if self.store.refusal is not None:
            return
        with self._opened_lock:
            shares = list(self._opened)
        for position, share in enumerate(shares):
            try:
                share.commit_finished(error)
            except BaseException as interruption:
                reason = f"interrupted by {type(interruption).__name__}"
                for rest in shares[position:]:
                    rest.name_unsaved(error, reason)
                return

    def close(self) -> None:
        """The pass ended: a share still running writes nothing any more."""
        self.store.close_pass(self.index)


class ShareCheckpoint:
    """The finished prefix of one worker share, restored and extended."""

    def __init__(
        self,
        pass_: PassCheckpoint,
        *,
        share_index: int,
        start: int,
        stop: int,
        backend: Any,
        step_shape: tuple[int, ...],
        dtype: np.dtype[Any],
    ) -> None:
        self._pass = pass_
        self._store = pass_.store
        self.share_index = share_index
        self.start = start
        self.stop = stop
        self._backend = backend
        self._step_shape = step_shape
        self._dtype = dtype
        self._committed = 0
        #: The share's output list, and how many of its steps were handed over
        #: (whole blocks: the solver extends it by a block, then hands it).
        self._outputs: Sequence[Any] | None = None
        self._handed = 0
        #: One commit at a time per share: the worker's own and the one made
        #: when the pass stops.
        self._commit_lock = threading.Lock()
        self._last_write = time.monotonic()

    def restored(self) -> list[Any]:
        """The share's finished steps as backend arrays, in time order."""
        chain = self._store.chain(self._pass.index, self.share_index)
        outputs: list[Any] = []
        for block in chain:
            header = block.header
            shape = tuple(int(n) for n in header["shape"])
            if (
                int(header["share_start"]) != self.start
                or int(header["share_stop"]) != self.stop
                or shape[1:] != self._step_shape
                or np.dtype(str(header["dtype"])) != self._dtype
                or block.stop > self.stop
            ):
                raise self._store.refuse(
                    CheckpointMismatchError(
                        f"checkpoint file {block.path} holds steps of shape "
                        f"{shape[1:]} {header['dtype']} for share "
                        f"[{header['share_start']}, {header['share_stop']}), but this "
                        f"run computes {self._step_shape} {self._dtype.str} for "
                        f"[{self.start}, {self.stop})",
                        components=("solver_pass",),
                    )
                )
            raw = block.path.read_bytes()
            if (
                raw[-_DIGEST_SIZE:] != block.file_sha256
                or hashlib.sha256(raw[:-_DIGEST_SIZE]).digest() != block.file_sha256
            ):
                raise self._store.refuse(
                    CheckpointDamagedError(
                        f"checkpoint file {block.path} changed after it was verified"
                    )
                )
            data = np.frombuffer(
                raw[:-_DIGEST_SIZE], dtype=self._dtype, offset=block.payload_offset
            ).reshape(shape)
            if hashlib.sha256(data.tobytes()).hexdigest() != header["payload_sha256"]:
                raise self._store.refuse(
                    CheckpointDamagedError(
                        f"checkpoint file {block.path} changed after it was verified"
                    )
                )
            for step in data:
                outputs.append(
                    self._backend.asarray(np.array(step, copy=True), dtype=self._dtype)
                )
        self._committed = self._handed = len(outputs)
        # Not reported to the job: it counted every stored step when the solve
        # began (``RunJob.begin_progress``), reached or not.
        self._store.note_restored(len(outputs))
        return outputs

    def advanced(self, outputs: Sequence[Any]) -> None:
        """Called after each yielded block: commit when due or cancelling.

        A block not written here is written by :meth:`commit_finished` if the
        run stops before the interval comes round.
        """
        self._outputs = outputs
        self._handed = len(outputs)
        if self._handed == self._committed:
            return
        if time.monotonic() - self._last_write >= self._store.every_seconds:
            self._commit()
        elif self._store.cancel_requested:
            # The run is stopping: write now, before the cancel is observed,
            # in case the process is then killed.  A write that fails here does
            # not replace the cancel; :meth:`commit_finished` tries it again
            # once the pass has stopped and names the steps if it fails again.
            try:
                self._commit()
            except Exception:
                pass

    def finished(self, outputs: Sequence[Any]) -> None:
        """Called once the share is complete: commit what is left."""
        self._outputs = outputs
        self._handed = len(outputs)
        if self._handed != self._committed:
            self._commit()

    def commit_finished(self, error: BaseException) -> None:
        """Commit the blocks handed over but not yet written; the run stopped.

        Only steps handed over are written, so the cut is a block boundary even
        if a worker is still extending its list.
        """
        try:
            self._commit()
        except Exception as failure:
            self.name_unsaved(error, f"{type(failure).__name__}: {failure}")

    def name_unsaved(self, error: BaseException, reason: str) -> None:
        """Name the handed-over steps no file holds, on ``error`` and the store."""
        first = self.start + self._committed
        stop = self.start + self._handed
        if stop <= first or self._block_path(first, stop).exists():
            # Nothing unwritten, or written by a move an interruption followed.
            return
        self._store.note_unsaved(
            {
                "pass": self._pass.index,
                "share": self.share_index,
                "first": first,
                "stop": stop,
                "error": reason,
            }
        )
        error.add_note(unsaved_message(self._pass.index, first, stop, reason))

    def _block_path(self, first: int, stop: int) -> Path:
        return self._store.directory / (
            f"p{self._pass.index:02d}-s{self.share_index:03d}-"
            f"t{first:08d}-{stop:08d}.rsck"
        )

    def _commit(self) -> None:
        with self._commit_lock:
            outputs, handed = self._outputs, self._handed
            if outputs is None or handed <= self._committed:
                return
            new = list(outputs[self._committed : handed])
            host = [np.asarray(self._backend.to_numpy(step)) for step in new]
            for step in host:
                if step.shape != self._step_shape or step.dtype != self._dtype:
                    raise RuntimeError(
                        f"a time step of shape {step.shape} {step.dtype} cannot be "
                        f"checkpointed as {self._step_shape} {self._dtype}"
                    )
            payload = np.ascontiguousarray(np.stack(host)).tobytes()
            first = self.start + self._committed
            stop = first + len(new)
            header = {
                "schema": _BLOCK_SCHEMA,
                "identity_sha256": self._store.identity_sha256,
                "pass": self._pass.index,
                "label": self._pass.label,
                "n_times": self._pass.n_times,
                "workers": self._pass.workers,
                "share": self.share_index,
                "share_start": self.start,
                "share_stop": self.stop,
                "first": first,
                "stop": stop,
                "shape": [len(new), *self._step_shape],
                "dtype": self._dtype.str,
                "payload_sha256": hashlib.sha256(payload).hexdigest(),
                "earth_orientation_rows": self._store.earth_orientation_rows(),
                "compiled_kernel_called": self._store.kernel_called(),
            }
            encoded = _encode_json(header)
            chunks = [_MAGIC, struct.pack(">Q", len(encoded)), encoded, payload]
            digest = hashlib.sha256()
            for chunk in chunks:
                digest.update(chunk)
            target = self._block_path(first, stop)
            temporary = _write_temporary(target, [*chunks, digest.digest()])
            if not self._store.publish(self._pass.index, temporary, target):
                # The pass ended while this worker still ran: dropped, never
                # written after the run stopped and released its lock.
                return
            self._committed = handed
            self._last_write = time.monotonic()
