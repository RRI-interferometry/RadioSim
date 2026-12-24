"""Where run records live: one rule, stated, and refused when ambiguous.

1. An explicit directory (``--runs-dir`` or ``runs_dir=``), else
2. the ``RADIOSIM_RUNS_DIR`` environment variable, else
3. ``$XDG_STATE_HOME/radiosim/runs``, else ``~/.local/state/radiosim/runs``.

Rule 3 is the same on Linux and macOS.  It is refused with
:class:`RunsDirectoryAmbiguousError` when the home directory cannot name the
user unambiguously: ``HOME`` unset or relative, or owned by another user than
the effective one (``sudo`` keeping the caller's ``HOME`` would otherwise leave
root-owned records in that user's home).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

__all__ = [
    "RUNS_DIR_ENV",
    "RunsDirectory",
    "RunsDirectoryAmbiguousError",
    "resolve_runs_directory",
]

RUNS_DIR_ENV = "RADIOSIM_RUNS_DIR"

RunsDirectoryOrigin = Literal["option", "environment", "xdg_state_home", "home"]


class RunsDirectoryAmbiguousError(RuntimeError):
    """The default runs directory cannot be chosen without a guess."""


@dataclass(frozen=True, slots=True)
class RunsDirectory:
    """A resolved runs directory and the rule that chose it."""

    path: Path
    origin: RunsDirectoryOrigin

    def describe(self) -> str:
        reason = {
            "option": "from --runs-dir",
            "environment": f"from {RUNS_DIR_ENV}",
            "xdg_state_home": "default: $XDG_STATE_HOME/radiosim/runs",
            "home": "default: ~/.local/state/radiosim/runs",
        }[self.origin]
        return f"{self.path} ({reason})"

    def record_path(self, run_id: str) -> Path:
        return self.path / f"{run_id}.json"

    def partial_path(self, run_id: str) -> Path:
        """Where per-time-block partial results of a run would attach (J2)."""
        return self.path / f"{run_id}.partial"


def _absolute(value: str | os.PathLike[str], *, what: str) -> Path:
    text = os.fspath(value)
    if not text.strip():
        raise RunsDirectoryAmbiguousError(f"{what} is empty")
    path = Path(os.path.expanduser(text))
    if not path.is_absolute():
        path = Path.cwd() / path
    return Path(os.path.normpath(path))


def _guidance() -> str:
    return f"pass --runs-dir PATH (runs_dir= in Python) or set {RUNS_DIR_ENV}"


def resolve_runs_directory(
    explicit: str | os.PathLike[str] | None = None,
    *,
    environ: dict[str, str] | None = None,
) -> RunsDirectory:
    """Apply the runs-directory rule; nothing is created here."""
    env = os.environ if environ is None else environ
    if explicit is not None:
        return RunsDirectory(_absolute(explicit, what="--runs-dir"), "option")
    from_env = env.get(RUNS_DIR_ENV)
    if from_env:
        return RunsDirectory(_absolute(from_env, what=RUNS_DIR_ENV), "environment")
    home_text = env.get("HOME")
    if not home_text or not os.path.isabs(home_text):
        raise RunsDirectoryAmbiguousError(
            "no runs directory: HOME is unset or not absolute, so the default "
            f"location is ambiguous; {_guidance()}"
        )
    home = Path(home_text)
    geteuid = getattr(os, "geteuid", None)
    if geteuid is not None:
        try:
            owner = home.stat().st_uid
        except OSError as exc:
            raise RunsDirectoryAmbiguousError(
                f"no runs directory: HOME ({home}) cannot be read ({exc}); "
                f"{_guidance()}"
            ) from exc
        if owner != geteuid():
            raise RunsDirectoryAmbiguousError(
                f"no runs directory: HOME ({home}) belongs to uid {owner}, not "
                f"to the effective uid {geteuid()}, so the default location is "
                f"ambiguous; {_guidance()}"
            )
    xdg = env.get("XDG_STATE_HOME")
    if xdg and os.path.isabs(xdg):
        return RunsDirectory(Path(xdg) / "radiosim" / "runs", "xdg_state_home")
    return RunsDirectory(home / ".local" / "state" / "radiosim" / "runs", "home")
