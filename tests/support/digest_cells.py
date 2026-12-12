"""One recorded digest per ``(platform, python)`` cell.

A bit-for-bit digest of a run is a property of the environment as well as of the
source: the platforms' libm and BLAS round differently, and the two locked
Python environments carry different NumPy, SciPy, Astropy and
``astropy-iers-data`` versions.  A single stored value can therefore pass in one
cell only.  ``assert_digest_in_cell`` compares with the value recorded for the
running cell and fails, printing what it measured, where none is recorded.
"""

from __future__ import annotations

import platform
import sys
from collections.abc import Mapping

import pytest

_ARCHITECTURES = {
    "x86_64": "64",
    "AMD64": "64",
    "amd64": "64",
    "arm64": "arm64",
    "aarch64": "aarch64",
}


def environment_key() -> str:
    """The running cell, spelled as in the CI matrix: ``linux-64-py311``."""
    system = {"linux": "linux", "darwin": "osx", "win32": "win"}.get(
        sys.platform, sys.platform
    )
    machine = platform.machine()
    architecture = _ARCHITECTURES.get(machine, machine)
    return f"{system}-{architecture}-py{sys.version_info[0]}{sys.version_info[1]}"


def assert_digest_in_cell(cells: Mapping[str, str], what: str, measured: str) -> None:
    """Fail unless ``measured`` is the digest recorded for the running cell."""
    key = environment_key()
    recorded = cells.get(key)
    if recorded is None:
        pytest.fail(
            f"{what}: no digest is recorded for {key} (measured {measured}). "
            "Explain the value before recording it; never reuse another cell's."
        )
    if measured != recorded:
        pytest.fail(
            f"{what}: the digest recorded for {key} is {recorded}, measured {measured}"
        )
