"""Process identity: a pid plus the operating system's start time for it.

A pid alone is not an identity: after a crash the number can be reused by an
unrelated process.  The start time the kernel records for the pid closes that
gap, so a record names its process as ``(pid, process_start)``.

- Linux: ``/proc/<pid>/stat`` field 22 (start time in clock ticks since boot)
  together with the boot id, ``linux:<boot_id>:<ticks>``.
- macOS and other POSIX systems: ``ps -o lstart= -p <pid>`` under the C locale
  (one-second resolution), ``ps:<text>``.

The values are compared as opaque strings, only on the host that wrote them.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

__all__ = ["process_alive", "process_start_identity"]


def _linux_identity(pid: int) -> str | None:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="ascii")
    except (FileNotFoundError, ProcessLookupError):
        return None
    except OSError:
        return None
    # The command name (field 2) is in parentheses and may contain spaces.
    fields = stat[stat.rindex(")") + 2 :].split()
    ticks = fields[19]  # field 22 counted from 1, after pid and comm
    try:
        boot = Path("/proc/sys/kernel/random/boot_id").read_text("ascii").strip()
    except OSError:
        boot = "unknown-boot"
    return f"linux:{boot}:{ticks}"


def _ps_identity(pid: int) -> str | None:
    try:
        completed = subprocess.run(
            ["ps", "-o", "lstart=", "-p", str(pid)],
            capture_output=True,
            text=True,
            env={**os.environ, "LC_ALL": "C"},
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    text = " ".join(completed.stdout.split())
    if completed.returncode != 0 or not text:
        return None
    return f"ps:{text}"


def process_start_identity(pid: int) -> str | None:
    """The start-time identity of ``pid``, or ``None`` when no such process."""
    if pid <= 0:
        return None
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return None
    except PermissionError:
        pass  # exists, owned by someone else
    if sys.platform.startswith("linux"):
        return _linux_identity(pid)
    return _ps_identity(pid)


def process_alive(pid: int, process_start: str) -> bool:
    """Whether the process a record names is still the one running."""
    current = process_start_identity(pid)
    return current is not None and current == process_start
