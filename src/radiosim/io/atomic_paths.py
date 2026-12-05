"""Race-safe atomic primitives for canonical result files and directories."""

from __future__ import annotations

import ctypes
import errno
import os
import secrets
import stat
import sys
from dataclasses import dataclass
from pathlib import Path

from radiosim.io.result_errors import (
    AtomicWriteError,
    AtomicWriteUnsupportedError,
    OutputCollisionError,
    OutputPathError,
    OverwriteRefusedError,
    PartialCleanupError,
    UnsafeOutputDirectoryError,
)

_DIRECTORY_FLAGS = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_TEMPORARY_ATTEMPTS = 128
_LINUX_RENAME_NOREPLACE = 1
_LINUX_RENAME_EXCHANGE = 2
_DARWIN_RENAME_SWAP = 0x00000002
_DARWIN_RENAME_EXCL = 0x00000004


@dataclass(frozen=True, slots=True)
class _DirectoryIdentity:
    """One directory identity captured through a no-follow parent lookup."""

    st_dev: int
    st_ino: int
    file_type: int


def _host_platform() -> str:
    return sys.platform


def normalize_path(value: str | Path, *, field_name: str) -> Path:
    """Return an absolute lexical path without resolving symbolic links."""
    try:
        raw = os.fspath(value)
    except TypeError as exc:
        raise TypeError(f"{field_name} must be a string or pathlib.Path") from exc
    if type(raw) is not str or not raw:
        raise TypeError(f"{field_name} must be a nonempty filesystem path")
    if "\x00" in raw:
        raise OutputPathError(f"{field_name} contains a NUL byte")
    return Path(os.path.abspath(os.path.normpath(raw)))


def _unsearchable_ancestor(path: Path) -> Path | None:
    """Return the outermost ancestor of ``path`` that cannot be searched."""
    for ancestor in reversed(path.parents):
        if not os.access(ancestor, os.X_OK):
            return ancestor
    return None


def _name_limits(path: Path) -> tuple[int, int]:
    """Return the file system's name and path limits, in bytes, at ``path``.

    ``path`` is the nearest existing ancestor of the output; the POSIX
    defaults of 255 and 1024 bytes stand in where ``pathconf`` gives none.
    """
    limits: list[int] = []
    for name, fallback in (("PC_NAME_MAX", 255), ("PC_PATH_MAX", 1024)):
        try:
            value = os.pathconf(path, name)
        except (OSError, ValueError):
            value = -1
        limits.append(value if value > 0 else fallback)
    return limits[0], limits[1]


def output_path_error(
    path: Path, exc: OSError, *, role: str = "output"
) -> OutputPathError:
    """Translate an ``OSError`` met while inspecting an output path.

    A missing search permission and a name the file system cannot hold are
    named in words, with the directory or component at fault, rather than as
    the raw ``[Errno 13]`` or ``[Errno 63]``.
    """
    if exc.errno in (errno.EACCES, errno.EPERM):
        blocked = _unsearchable_ancestor(path)
        if blocked is not None:
            return OutputPathError(
                f"directory cannot be searched (it has no execute permission), "
                f"so the {role} path inside it cannot be checked: {blocked}"
            )
        return OutputPathError(f"permission denied inspecting {role} path: {path}")
    if exc.errno == errno.ENAMETOOLONG:
        nearest = Path(path.anchor)
        for ancestor in reversed(path.parents):
            if os.path.isdir(ancestor):
                nearest = ancestor
        name_max, path_max = _name_limits(nearest)
        for component in path.parts[1:]:
            size = len(os.fsencode(component))
            if size > name_max:
                return OutputPathError(
                    f"{role} path holds a name of {size} bytes; this file "
                    f"system holds names of at most {name_max} bytes: "
                    f"{component!r}"
                )
        return OutputPathError(
            f"{role} path is {len(os.fsencode(str(path)))} bytes long; this "
            f"file system holds paths of fewer than {path_max} bytes: {path}"
        )
    return OutputPathError(
        f"could not inspect {role} path {path}: {exc.strerror or exc}"
    )


def inspect_output_path(path: Path, *, role: str = "output") -> os.stat_result | None:
    """Return the ``lstat`` of an output path, or ``None`` when it is missing.

    Any other ``OSError`` becomes an :class:`OutputPathError` that names its
    cause (see :func:`output_path_error`).
    """
    try:
        return path.lstat()
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise output_path_error(path, exc, role=role) from exc


def temporary_sibling_name(target_name: str, token: str, *, directory: bool) -> str:
    """Return the name of a writer's temporary sibling of ``target_name``."""
    return f".{target_name}.{token}.tmp" + (".ms" if directory else "")


_TOKEN_BYTES = 16


def require_nameable_target(path: Path, *, directory: bool) -> None:
    """Refuse an output the file system could not name, before any run.

    Every component of ``path`` and the writer's temporary sibling of its
    final name (the final name plus 38 bytes for a file, 41 for a
    Measurement Set directory) must fit the file system's name limit, and the
    sibling's full path its path limit.  Both limits are read with
    ``pathconf`` on the nearest existing ancestor.
    """
    nearest = Path(path.anchor)
    for ancestor in reversed(path.parents):
        if inspect_output_path(ancestor) is None:
            break
        nearest = ancestor
    name_max, path_max = _name_limits(nearest)
    for component in path.parts[1:]:
        size = len(os.fsencode(component))
        if size > name_max:
            raise OutputPathError(
                f"output path holds a name of {size} bytes; this file system "
                f"holds names of at most {name_max} bytes: {component!r}"
            )
    temporary = temporary_sibling_name(
        path.name, "0" * (2 * _TOKEN_BYTES), directory=directory
    )
    final_size = len(os.fsencode(path.name))
    added = len(os.fsencode(temporary)) - final_size
    if final_size + added > name_max:
        raise OutputPathError(
            f"output name is {final_size} bytes long; the writer first writes "
            f"a temporary sibling whose name is {added} bytes longer, and this "
            f"file system holds names of at most {name_max} bytes, so use a "
            f"name of at most {name_max - added} bytes: {path.name!r}"
        )
    full_size = len(os.fsencode(str(path.parent / temporary)))
    if full_size >= path_max:
        raise OutputPathError(
            f"output path is too long: the writer's temporary sibling of it "
            f"would be a path of {full_size} bytes, and this file system holds "
            f"paths of fewer than {path_max} bytes: {path}"
        )


def _validate_existing_ancestors(parent: Path) -> None:
    current = Path(parent.anchor)
    for component in parent.parts[1:]:
        current = current / component
        status = inspect_output_path(current)
        if status is None:
            continue
        if stat.S_ISLNK(status.st_mode):
            raise UnsafeOutputDirectoryError(
                f"output ancestor is a symbolic link: {current}"
            )
        if not stat.S_ISDIR(status.st_mode):
            raise UnsafeOutputDirectoryError(
                f"output ancestor is not a directory: {current}"
            )


def require_writable_location(path: Path) -> None:
    """Refuse a target whose nearest existing ancestor cannot be written to.

    A writer creates missing parents and a temporary sibling there, so a
    directory that refuses new entries would fail only after the run.
    """
    current = path.parent
    while inspect_output_path(current) is None:
        current = current.parent
    if not os.access(current, os.W_OK | os.X_OK):
        raise OutputPathError(f"output directory is not writable: {current}")


def validate_output_target(
    value: str | Path,
    *,
    extension: str,
    overwrite: object,
) -> Path:
    """Validate one final regular-file target without filesystem mutation."""
    if type(overwrite) is not bool:
        raise TypeError("overwrite must be a boolean")
    path = normalize_path(value, field_name="path")
    if path.name in {"", ".", ".."}:
        raise OutputPathError(f"output path has no filename: {path}")
    if path.suffixes != [extension]:
        raise OutputPathError(
            f"output path must use one exact {extension} extension: {path}"
        )
    _validate_existing_ancestors(path.parent)
    status = inspect_output_path(path)
    if status is None:
        return path
    if stat.S_ISLNK(status.st_mode):
        raise OutputPathError(f"output target is a symbolic link: {path}")
    if not stat.S_ISREG(status.st_mode):
        raise OutputPathError(f"output target is not a regular file: {path}")
    if not overwrite:
        raise OverwriteRefusedError(f"output target already exists: {path}")
    return path


def validate_input_regular_file(value: str | Path) -> Path:
    """Validate one existing non-symlink regular input path."""
    path = normalize_path(value, field_name="path")
    status = inspect_output_path(path, role="result input")
    if status is None:
        raise OutputPathError(f"result input does not exist: {path}")
    if stat.S_ISLNK(status.st_mode):
        raise OutputPathError(f"result input is a symbolic link: {path}")
    if not stat.S_ISREG(status.st_mode):
        raise OutputPathError(f"result input is not a regular file: {path}")
    return path


def validate_output_directory_target(
    value: str | Path,
    *,
    extension: str,
    overwrite: object,
) -> Path:
    """Validate one final directory target without filesystem mutation."""
    if type(overwrite) is not bool:
        raise TypeError("overwrite must be a boolean")
    path = normalize_path(value, field_name="path")
    if path.name in {"", ".", ".."}:
        raise OutputPathError(f"output path has no directory name: {path}")
    if path.suffixes != [extension]:
        raise OutputPathError(
            f"output path must use one exact {extension} extension: {path}"
        )
    _validate_existing_ancestors(path.parent)
    status = inspect_output_path(path)
    if status is None:
        return path
    if stat.S_ISLNK(status.st_mode):
        raise OutputPathError(f"output target is a symbolic link: {path}")
    if not stat.S_ISDIR(status.st_mode):
        raise OutputPathError(f"output target is not a directory: {path}")
    if not overwrite:
        raise OverwriteRefusedError(f"output target already exists: {path}")
    return path


def validate_input_directory(value: str | Path) -> Path:
    """Validate one existing non-symlink directory input path."""
    path = normalize_path(value, field_name="path")
    status = inspect_output_path(path, role="result input")
    if status is None:
        raise OutputPathError(f"result input does not exist: {path}")
    if stat.S_ISLNK(status.st_mode):
        raise OutputPathError(f"result input is a symbolic link: {path}")
    if not stat.S_ISDIR(status.st_mode):
        raise OutputPathError(f"result input is not a directory: {path}")
    return path


def open_parent_directory(parent: Path, *, create: bool) -> int:
    """Open a parent directory by walking from root without following links."""
    normalized = normalize_path(parent, field_name="parent")
    descriptor = os.open(normalized.anchor, _DIRECTORY_FLAGS)
    try:
        for component in normalized.parts[1:]:
            while True:
                try:
                    child = os.open(
                        component,
                        _DIRECTORY_FLAGS | _NOFOLLOW,
                        dir_fd=descriptor,
                    )
                    break
                except FileNotFoundError:
                    if not create:
                        raise
                    try:
                        os.mkdir(component, mode=0o755, dir_fd=descriptor)
                    except FileExistsError:
                        continue
                except OSError as exc:
                    if exc.errno in {errno.ELOOP, errno.ENOTDIR}:
                        raise UnsafeOutputDirectoryError(
                            f"output ancestor is unsafe: {normalized}"
                        ) from exc
                    raise
            os.close(descriptor)
            descriptor = child
        return descriptor
    except Exception:
        os.close(descriptor)
        raise


def create_sibling_temporary(target: Path, parent_fd: int) -> tuple[int, Path]:
    """Exclusively create a cryptographically named sibling regular file."""
    for _attempt in range(_TEMPORARY_ATTEMPTS):
        name = temporary_sibling_name(
            target.name, secrets.token_hex(_TOKEN_BYTES), directory=False
        )
        try:
            descriptor = os.open(
                name,
                os.O_RDWR | os.O_CREAT | os.O_EXCL | _NOFOLLOW,
                0o600,
                dir_fd=parent_fd,
            )
        except FileExistsError:
            continue
        except OSError as exc:
            raise AtomicWriteError(
                f"could not create exclusive temporary file beside {target}"
            ) from exc
        status = os.fstat(descriptor)
        if not stat.S_ISREG(status.st_mode):
            os.close(descriptor)
            raise AtomicWriteError(
                f"exclusive temporary path is not a regular file beside {target}"
            )
        return descriptor, target.parent / name
    raise AtomicWriteError(
        f"could not allocate a unique temporary file beside {target}"
    )


def create_sibling_temporary_directory(target: Path, parent_fd: int) -> Path:
    """Exclusively create a cryptographically named sibling MS directory."""
    for _attempt in range(_TEMPORARY_ATTEMPTS):
        name = temporary_sibling_name(
            target.name, secrets.token_hex(_TOKEN_BYTES), directory=True
        )
        try:
            os.mkdir(name, mode=0o700, dir_fd=parent_fd)
        except FileExistsError:
            continue
        except OSError as exc:
            raise AtomicWriteError(
                f"could not create exclusive temporary directory beside {target}"
            ) from exc
        temporary = target.parent / name
        try:
            status = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
        except OSError as exc:
            try:
                os.rmdir(name, dir_fd=parent_fd)
            except OSError as cleanup_error:
                error = PartialCleanupError(temporary)
                error.add_note(f"cleanup failure: {cleanup_error!r}")
                raise error from exc
            raise AtomicWriteError(
                f"could not inspect temporary directory beside {target}"
            ) from exc
        if not stat.S_ISDIR(status.st_mode) or stat.S_ISLNK(status.st_mode):
            try:
                os.rmdir(name, dir_fd=parent_fd)
            except OSError as cleanup_error:
                error = PartialCleanupError(temporary)
                error.add_note(f"cleanup failure: {cleanup_error!r}")
                raise error from cleanup_error
            raise AtomicWriteError(
                f"exclusive temporary path is not a directory beside {target}"
            )
        return temporary
    raise AtomicWriteError(
        f"could not allocate a unique temporary directory beside {target}"
    )


def unlink_temporary(path: Path, parent_fd: int | None = None) -> None:
    """Remove one exact temporary file without following a link."""
    if parent_fd is None:
        os.unlink(path)
    else:
        os.unlink(path.name, dir_fd=parent_fd)


def publish_no_clobber(temporary: Path, final: Path, parent_fd: int) -> None:
    """Atomically publish a sibling file without replacing a racing target."""
    try:
        os.link(
            temporary.name,
            final.name,
            src_dir_fd=parent_fd,
            dst_dir_fd=parent_fd,
            follow_symlinks=False,
        )
    except FileExistsError as exc:
        raise OutputCollisionError(
            f"output target was created concurrently: {final}"
        ) from exc
    except OSError as exc:
        raise AtomicWriteError(
            f"atomic no-clobber publication failed: {final}"
        ) from exc


def publish_replace(temporary: Path, final: Path, parent_fd: int) -> None:
    """Atomically replace one regular non-symlink sibling target."""
    try:
        status = os.stat(final.name, dir_fd=parent_fd, follow_symlinks=False)
    except FileNotFoundError:
        status = None
    if status is not None and not stat.S_ISREG(status.st_mode):
        raise OutputCollisionError(
            f"overwrite target is no longer a regular file: {final}"
        )
    try:
        os.replace(
            temporary.name,
            final.name,
            src_dir_fd=parent_fd,
            dst_dir_fd=parent_fd,
        )
    except OSError as exc:
        raise AtomicWriteError(f"atomic replacement failed: {final}") from exc


def _directory_rename(
    source: Path,
    destination: Path,
    parent_fd: int,
    *,
    no_replace: bool,
    source_parent_fd: int | None = None,
) -> None:
    """Invoke the host's fail-closed atomic directory rename primitive."""
    library = ctypes.CDLL(None, use_errno=True)
    source_name = os.fsencode(source.name)
    destination_name = os.fsencode(destination.name)
    platform_name = _host_platform()
    if platform_name == "darwin":
        try:
            operation = library.renameatx_np
        except AttributeError as exc:
            raise AtomicWriteUnsupportedError(
                "atomic directory publication requires renameatx_np"
            ) from exc
        operation.argtypes = [
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_uint,
        ]
        operation.restype = ctypes.c_int
        flag = _DARWIN_RENAME_EXCL if no_replace else _DARWIN_RENAME_SWAP
    elif platform_name.startswith("linux"):
        try:
            operation = library.renameat2
        except AttributeError as exc:
            raise AtomicWriteUnsupportedError(
                "atomic directory publication requires renameat2"
            ) from exc
        operation.argtypes = [
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_uint,
        ]
        operation.restype = ctypes.c_int
        flag = _LINUX_RENAME_NOREPLACE if no_replace else _LINUX_RENAME_EXCHANGE
    else:
        raise AtomicWriteUnsupportedError(
            f"atomic directory publication is unsupported on {platform_name}"
        )
    if (
        operation(
            parent_fd if source_parent_fd is None else source_parent_fd,
            source_name,
            parent_fd,
            destination_name,
            flag,
        )
        == 0
    ):
        return
    error_number = ctypes.get_errno()
    if no_replace and error_number in {errno.EEXIST, errno.ENOTEMPTY}:
        raise OutputCollisionError(
            f"output target was created concurrently: {destination}"
        )
    if error_number in {errno.ENOSYS, errno.ENOTSUP}:
        raise AtomicWriteUnsupportedError(
            "host filesystem lacks the required atomic directory rename"
        )
    raise AtomicWriteError(
        f"atomic directory {'publication' if no_replace else 'exchange'} "
        f"failed: {destination}"
    ) from OSError(error_number, os.strerror(error_number))


def require_atomic_directory_support() -> None:
    """Fail unless the host exposes the required directory rename primitive."""
    library = ctypes.CDLL(None, use_errno=True)
    platform_name = _host_platform()
    if platform_name == "darwin":
        name = "renameatx_np"
    elif platform_name.startswith("linux"):
        name = "renameat2"
    else:
        raise AtomicWriteUnsupportedError(
            f"atomic directory publication is unsupported on {platform_name}"
        )
    if not hasattr(library, name):
        raise AtomicWriteUnsupportedError(
            f"atomic directory publication requires {name}"
        )


def publish_directory_no_clobber(
    temporary: Path,
    final: Path,
    parent_fd: int,
    *,
    source_parent_fd: int | None = None,
) -> None:
    """Atomically rename a sibling directory only when the target is absent."""
    _directory_rename(
        temporary,
        final,
        parent_fd,
        no_replace=True,
        source_parent_fd=source_parent_fd,
    )


def exchange_directories(
    temporary: Path,
    final: Path,
    parent_fd: int,
    *,
    source_parent_fd: int | None = None,
) -> None:
    """Atomically exchange two existing sibling directories."""
    _directory_rename(
        temporary,
        final,
        parent_fd,
        no_replace=False,
        source_parent_fd=source_parent_fd,
    )


def _require_descriptor_cleanup_support() -> None:
    """Fail closed unless directory-descriptor cleanup is available."""
    required = {os.open, os.rmdir, os.stat, os.unlink}
    if _NOFOLLOW == 0 or not required.issubset(os.supports_dir_fd):
        raise AtomicWriteUnsupportedError(
            "identity-bound directory cleanup requires no-follow dir_fd support"
        )
    if os.listdir not in os.supports_fd:
        raise AtomicWriteUnsupportedError(
            "identity-bound directory cleanup requires descriptor enumeration"
        )


def _identity_from_status(status: os.stat_result) -> _DirectoryIdentity:
    """Convert one verified directory status into a comparison identity."""
    return _DirectoryIdentity(
        st_dev=status.st_dev,
        st_ino=status.st_ino,
        file_type=stat.S_IFMT(status.st_mode),
    )


def _require_safe_directory_identity(
    status: os.stat_result,
    *,
    path: Path,
) -> _DirectoryIdentity:
    """Reject every non-directory identity before recursive cleanup begins."""
    if stat.S_ISLNK(status.st_mode) or not stat.S_ISDIR(status.st_mode):
        raise AtomicWriteError(
            f"temporary cleanup target is not a safe directory: {path}"
        )
    return _identity_from_status(status)


def _require_matching_directory_entry(
    name: str,
    parent_fd: int,
    expected: _DirectoryIdentity,
    *,
    path: Path,
) -> None:
    """Require a parent-relative entry to retain one exact directory identity."""
    try:
        status = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    except FileNotFoundError as exc:
        raise AtomicWriteError(f"temporary cleanup target disappeared: {path}") from exc
    except OSError as exc:
        raise AtomicWriteError(
            f"could not inspect temporary cleanup target: {path}"
        ) from exc
    observed = _require_safe_directory_identity(status, path=path)
    if observed != expected:
        raise AtomicWriteError(f"temporary cleanup target changed identity: {path}")


def _open_matching_directory(
    name: str,
    parent_fd: int,
    expected: _DirectoryIdentity,
    *,
    path: Path,
) -> int:
    """Open one exact child directory without following a link."""
    try:
        descriptor = os.open(
            name,
            _DIRECTORY_FLAGS | _NOFOLLOW,
            dir_fd=parent_fd,
        )
    except FileNotFoundError as exc:
        raise AtomicWriteError(f"temporary cleanup target disappeared: {path}") from exc
    except OSError as exc:
        raise AtomicWriteError(
            f"could not open temporary cleanup target safely: {path}"
        ) from exc
    try:
        status = os.fstat(descriptor)
        observed = _require_safe_directory_identity(status, path=path)
        if observed != expected:
            raise AtomicWriteError(f"temporary cleanup target changed identity: {path}")
        return descriptor
    except Exception:
        os.close(descriptor)
        raise


def _remove_pinned_directory_contents(directory_fd: int, *, path: Path) -> None:
    """Remove one opened directory tree through verified relative entries only."""
    try:
        child_names = os.listdir(directory_fd)
    except OSError as exc:
        raise AtomicWriteError(
            f"could not enumerate temporary cleanup directory: {path}"
        ) from exc
    for name in child_names:
        child_path = path / name
        try:
            status = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
        except FileNotFoundError:
            continue
        except OSError as exc:
            raise AtomicWriteError(
                f"could not inspect temporary cleanup entry: {child_path}"
            ) from exc
        if stat.S_ISDIR(status.st_mode) and not stat.S_ISLNK(status.st_mode):
            expected = _identity_from_status(status)
            child_fd = _open_matching_directory(
                name,
                directory_fd,
                expected,
                path=child_path,
            )
            try:
                _remove_pinned_directory_contents(child_fd, path=child_path)
                _require_matching_directory_entry(
                    name,
                    directory_fd,
                    expected,
                    path=child_path,
                )
                os.rmdir(name, dir_fd=directory_fd)
            except OSError as exc:
                raise AtomicWriteError(
                    f"could not remove temporary cleanup directory: {child_path}"
                ) from exc
            finally:
                os.close(child_fd)
            continue
        if stat.S_ISREG(status.st_mode) or stat.S_ISLNK(status.st_mode):
            try:
                os.unlink(name, dir_fd=directory_fd)
            except FileNotFoundError:
                continue
            except OSError as exc:
                raise AtomicWriteError(
                    f"could not remove temporary cleanup entry: {child_path}"
                ) from exc
            continue
        raise AtomicWriteError(
            f"temporary cleanup directory contains an unsafe entry: {child_path}"
        )


def capture_directory_identity(path: Path, parent_fd: int) -> _DirectoryIdentity:
    """Capture a safe directory identity through an already-open parent."""
    _require_descriptor_cleanup_support()
    normalized = normalize_path(path, field_name="path")
    try:
        status = os.stat(
            normalized.name,
            dir_fd=parent_fd,
            follow_symlinks=False,
        )
    except OSError as exc:
        raise AtomicWriteError(
            f"could not inspect temporary cleanup target: {normalized}"
        ) from exc
    return _require_safe_directory_identity(status, path=normalized)


def _remove_directory_by_identity(
    path: Path,
    parent_fd: int,
    *,
    expected_st_dev: int,
    expected_st_ino: int,
    expected_file_type: int,
) -> None:
    """Remove one exact directory through a pinned descriptor traversal.

    The caller supplies an identity captured before this cleanup phase.  The
    entry is opened relative to the existing parent descriptor, verified with
    ``fstat``, traversed only through directory descriptors, then rechecked
    immediately before its top-level directory entry is removed.
    """
    _require_descriptor_cleanup_support()
    normalized = normalize_path(path, field_name="path")
    expected = _DirectoryIdentity(
        st_dev=expected_st_dev,
        st_ino=expected_st_ino,
        file_type=expected_file_type,
    )
    if expected.file_type != stat.S_IFDIR:
        raise AtomicWriteError(
            f"temporary cleanup target has an invalid expected type: {normalized}"
        )
    descriptor = _open_matching_directory(
        normalized.name,
        parent_fd,
        expected,
        path=normalized,
    )
    try:
        _remove_pinned_directory_contents(descriptor, path=normalized)
        _require_matching_directory_entry(
            normalized.name,
            parent_fd,
            expected,
            path=normalized,
        )
        try:
            os.rmdir(normalized.name, dir_fd=parent_fd)
        except OSError as exc:
            raise AtomicWriteError(
                f"could not remove temporary cleanup directory: {normalized}"
            ) from exc
    finally:
        os.close(descriptor)


def remove_directory_by_identity(
    path: Path,
    parent_fd: int,
    *,
    expected_st_dev: int,
    expected_st_ino: int,
    expected_file_type: int,
) -> None:
    """Invoke the private descriptor-bound I/O cleanup implementation."""
    _remove_directory_by_identity(
        path,
        parent_fd,
        expected_st_dev=expected_st_dev,
        expected_st_ino=expected_st_ino,
        expected_file_type=expected_file_type,
    )


def remove_temporary_directory(path: Path) -> None:
    """Remove one temporary directory with descriptor-bound cleanup."""
    normalized = normalize_path(path, field_name="path")
    parent_fd = open_parent_directory(normalized.parent, create=False)
    try:
        try:
            identity = capture_directory_identity(normalized, parent_fd)
        except AtomicWriteError as exc:
            if isinstance(exc.__cause__, FileNotFoundError):
                return
            raise
        remove_directory_by_identity(
            normalized,
            parent_fd,
            expected_st_dev=identity.st_dev,
            expected_st_ino=identity.st_ino,
            expected_file_type=identity.file_type,
        )
    finally:
        os.close(parent_fd)


def fsync_file(descriptor: int) -> None:
    """Durably flush one open temporary regular file."""
    os.fsync(descriptor)


def fsync_directory(descriptor: int) -> None:
    """Durably flush one open publication directory."""
    os.fsync(descriptor)


__all__: list[str] = []
