"""The export choices that reproduce the file written before they existed.

Tests that are not about the choices state them through this helper: ``sum``
for the Measurement Set and UVFITS ``export_pol_convention`` (the data as
computed, which every file held before the choice was required), ``keep`` when
the antenna numbers include 0, and ``float64`` for a ``complex128`` result,
which is what the UVFITS writer stored before either choice was required.
"""

from __future__ import annotations

from typing import Any

#: The Measurement Set and UVFITS convention every file held before it was
#: required: the visibilities as computed (Stokes I = XX + YY).
SUM_CONVENTION: dict[str, Any] = {"export_pol_convention": "sum"}


def uvfits_choices_for(result: Any) -> dict[str, str]:
    """Return ``export_pol_convention`` and the UVFITS choices as needed."""
    choices: dict[str, str] = {"export_pol_convention": "sum"}
    numbers = [antenna.id.number for antenna in result.instrument.antennas]
    if numbers and min(numbers) == 0:
        choices["uvfits_antenna_numbers"] = "keep"
    if result.visibilities.dtype.name == "complex128":
        choices["uvfits_precision"] = "float64"
    return choices


#: The CLI options that state ``export_pol_convention`` ``sum`` for a
#: Measurement Set or UVFITS ``simulate`` run.
SUM_CONVENTION_OPTIONS = ("--export-pol-convention", "sum")

#: The CLI options that state the UVFITS choices for a ``simulate`` run whose
#: layout is numbered from 0 at the default (``float64``) output precision.
UVFITS_KEEP_FLOAT64_OPTIONS = (
    "--uvfits-antenna-numbers",
    "keep",
    "--uvfits-precision",
    "float64",
)


def uvfits_choices_if(result: Any, result_format: object) -> dict[str, str]:
    """Return the choices :meth:`Simulator.save` needs for ``result_format``.

    :func:`uvfits_choices_for` for UVFITS, ``export_pol_convention`` ``sum``
    for a Measurement Set, and nothing for any other format.
    """
    name = getattr(result_format, "value", result_format)
    if name == "uvfits":
        return uvfits_choices_for(result)
    if name == "ms":
        return {"export_pol_convention": "sum"}
    return {}
