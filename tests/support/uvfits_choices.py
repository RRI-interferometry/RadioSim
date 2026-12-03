"""The UVFITS export choices that reproduce the file written before they existed.

Tests that are not about the choices state them through this helper: ``keep``
when the antenna numbers include 0, and ``float64`` for a ``complex128``
result, which is what the writer stored before either choice was required.
"""

from __future__ import annotations

from typing import Any


def uvfits_choices_for(result: Any) -> dict[str, str]:
    """Return ``uvfits_antenna_numbers`` and ``uvfits_precision`` as needed."""
    choices: dict[str, str] = {}
    numbers = [antenna.id.number for antenna in result.instrument.antennas]
    if numbers and min(numbers) == 0:
        choices["uvfits_antenna_numbers"] = "keep"
    if result.visibilities.dtype.name == "complex128":
        choices["uvfits_precision"] = "float64"
    return choices


#: The CLI options that state the same choices for a ``simulate`` run whose
#: layout is numbered from 0 at the default (``float64``) output precision.
UVFITS_KEEP_FLOAT64_OPTIONS = (
    "--uvfits-antenna-numbers",
    "keep",
    "--uvfits-precision",
    "float64",
)


def uvfits_choices_if(result: Any, result_format: object) -> dict[str, str]:
    """Return :func:`uvfits_choices_for` for UVFITS and nothing for any other format."""
    name = getattr(result_format, "value", result_format)
    return uvfits_choices_for(result) if name == "uvfits" else {}
