"""The m-mode characterization record of a run with pointing offsets (row D2).

``mmode_characterization_record`` re-derives the solver's beam groups from the
retained assignments.  It keyed a pointing offset by a payload of its own, so
an ``hour_angle_declination`` offset raised ``AttributeError`` and an
``azimuth_tilt`` offset was refused as an invalid beam parameter identity: the
solver groups by ``BeamSystem.response_key``, which keys the antenna's body
frame.  The oracles here are the authored angles, converted in this module,
and the record's own validated rows, which come from the solver's evidence.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest

from radiosim.core.beam.models import (
    ResolvedHourAngleDeclinationOffset,
    ResolvedPointingOffset,
)

#: Two different offsets per form: (default, antenna 1), in degrees.
_OFFSETS: dict[
    str, tuple[tuple[str, str], tuple[float, float], tuple[float, float]]
] = {
    "hour_angle_declination": (
        ("hour_angle_offset_deg", "declination_offset_deg"),
        (1.0, 0.5),
        (-0.5, 0.25),
    ),
    "azimuth_tilt": (
        ("azimuth_offset_deg", "elevation_offset_deg"),
        (30.0, 0.5),
        (-60.0, 0.25),
    ),
}


def _mapping(root: Path, form: str) -> dict[str, Any]:
    """The scalar family with two antennas pointed apart.

    Source declination, sample count, ``lmax``, ``mmax`` and
    ``quadrature_nside`` are the settings the reporting verifier measured to
    pass the m-mode certificate with a pointing offset; an
    ``hour_angle_declination`` offset needs an equatorial mount.
    """
    from tests.characterization.test_sci004_mmode import family_mapping

    names, default, other = _OFFSETS[form]
    mapping = family_mapping(root, "mmode_single_scalar_mode")
    if form == "hour_angle_declination":
        mapping["instrument"]["mount_type"] = "equatorial"
    else:
        # Two antennas on a fixed mount pointed apart are not rotated alike,
        # so the receptor frame must be named; ``ludwig3`` as in the
        # polarized families of the characterization suite.
        mapping["receptors"] = {
            "frame": "ludwig3",
            "antenna_geometry": "array_reference",
            "array_reference_tolerance": {"frame_angle_rad": 1e-3},
        }
    mapping["beams"]["pointing"] = {
        "default": {"form": form, names[0]: default[0], names[1]: default[1]},
        "per_antenna": [
            {
                "antenna": {"kind": "number", "number": 1},
                "form": form,
                names[0]: other[0],
                names[1]: other[1],
            }
        ],
    }
    mapping["sky_model"]["sources"][0]["dec_deg"] = -80.0
    mapping["obs_time"]["sidereal_samples"] = 129
    mapping["execution"]["mmode"].update(lmax=32, mmax=31, quadrature_nside=16)
    return mapping


def _expected_pointing(form: str, angles_deg: tuple[float, float]) -> Any:
    first, second = (math.radians(angle) for angle in angles_deg)
    if form == "hour_angle_declination":
        return ResolvedHourAngleDeclinationOffset(
            hour_angle_offset_rad=first, declination_offset_rad=second
        )
    return ResolvedPointingOffset(azimuth_offset_rad=first, elevation_offset_rad=second)


@pytest.mark.slow
@pytest.mark.parametrize("form", list(_OFFSETS))
def test_the_record_accepts_a_run_with_pointing_offsets(
    tmp_path: Path, form: str
) -> None:
    from radiosim.api.simulator import Simulator
    from radiosim.core.mmode.solver import build_m1_evidence
    from radiosim.core.result import mmode_characterization_record

    simulator = Simulator.from_mapping(_mapping(tmp_path, form), base_dir=tmp_path)
    result = simulator.run(progress=False)
    _, default, other = _OFFSETS[form]
    pointings = {
        assignment.antenna_id.number: assignment.pointing
        for assignment in result.beam_state.resolved.assignments
    }
    assert pointings == {
        0: _expected_pointing(form, default),
        1: _expected_pointing(form, other),
    }
    manifest = dict(
        build_m1_evidence(simulator.build_solve_request())["input_identity_manifest"]
    )
    record = mmode_characterization_record(
        result,
        family_id="mmode_single_scalar_mode",
        phase_input_identity_manifest=manifest,
    )
    rows = record["characterization_input_manifest"]["loaded_beam_manifest"][
        "beam_rows"
    ]
    # Two differently pointed antennas are two response groups, each keyed
    # by its handler plus a digest of its body frame.
    assert [row["assigned_antenna_indices"] for row in rows] == [[0], [1]]
    keys = [
        next(
            scalar["value"]
            for scalar in row["parameter_identity_manifest"]["scalar_rows"]
            if scalar["name"] == "response_key"
        )
        for row in rows
    ]
    assert keys[0] != keys[1]
    assert all("+" in key for key in keys)
    assert record["scientific_sha256"] == result.scientific_sha256
