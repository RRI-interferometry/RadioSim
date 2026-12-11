"""The exact start time and the exposure rule reach every result consumer.

Queue row 70: a sub-microsecond ``start_time`` and a ``clip_last`` grid must
survive the result, the HDF5 round trip and the summary JSON, and the clipped
width must be the one the noise stage (``tau``) and the Q smearing term use.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from radiosim.api import Simulator
from radiosim.core.noise import NOISE_GENERATOR
from radiosim.io.config import RadioSimConfig
from radiosim.io.hdf5 import load_result_hdf5
from radiosim.io.result_format import ResultFormat
from tests.fixtures.configs import valid_config_mapping

START = "2025-01-01T00:00:00.0000004"


def _mapping(tmp_path: Path, rule: str, **extra: Any) -> dict[str, Any]:
    # A ring of sources one degree apart at the site's declination, so some
    # flux is inside the 14 m beam at any start.
    source: dict[str, Any] = {
        "kind": "test_sources",
        "num_sources": 360,
        "distribution": "uniform",
        "dec_deg": -30.72,
    }
    mapping = valid_config_mapping(
        tmp_path,
        obs_time={
            "start_time": START,
            "duration_seconds": 2.5,
            "time_step_seconds": 1.0,
            "exposure_rule": rule,
        },
        sky_model={"sources": [source]},
    )
    mapping.update(extra)
    return mapping


def test_a_document_without_an_exposure_rule_is_refused_with_both_readings(
    tmp_path,
):
    mapping = _mapping(tmp_path, "full_cadence")
    del mapping["obs_time"]["exposure_rule"]

    with pytest.raises(ValidationError) as caught:
        RadioSimConfig.model_validate(mapping)

    messages = [
        error["msg"]
        for error in caught.value.errors()
        if error["loc"] == ("obs_time", "utc_interval", "exposure_rule")
    ]
    assert len(messages) == 1
    assert "full_cadence" in messages[0] and "clip_last" in messages[0]


def test_clipped_grid_and_exact_start_survive_hdf5_and_summary(tmp_path):
    simulator = Simulator.from_mapping(
        _mapping(tmp_path, "clip_last"), base_dir=tmp_path
    )
    result = simulator.run(progress=False)
    grid = result.time_grid

    assert grid.start_time_iso == START
    assert grid.exposure_rule == "clip_last"
    assert tuple(grid.integration_time_seconds) == (1.0, 1.0, 0.5)

    loaded = load_result_hdf5(simulator.save(tmp_path / "result.h5"))
    assert loaded.time_grid == grid
    assert loaded.scientific_sha256 == result.scientific_sha256

    summary_path = simulator.save(
        tmp_path / "result.summary.json", format=ResultFormat.SUMMARY_JSON
    )
    observation = json.loads(Path(summary_path).read_text(encoding="utf-8"))
    block = _find_observation(observation)
    assert block["exposure_rule"] == "clip_last"
    assert block["minimum_integration_time_seconds"] == 0.5
    assert block["maximum_integration_time_seconds"] == 1.0
    assert block["start_time_iso_utc"] == START
    # START is .0000004 s; the centre labels are nanosecond, not millisecond.
    assert block["first_center_iso_utc"] == "2025-01-01T00:00:00.000000400"
    assert block["last_center_iso_utc"] == "2025-01-01T00:00:01.750000400"


def _find_observation(node: Any) -> dict[str, Any]:
    if isinstance(node, dict):
        if "exposure_rule" in node and "interval_semantics" in node:
            return node
        for value in node.values():
            found = _find_observation(value)
            if found:
                return found
    if isinstance(node, list):
        for value in node:
            found = _find_observation(value)
            if found:
                return found
    return {}


def test_noise_uses_the_clipped_width_as_tau(tmp_path):
    noise = {
        "seed": 1,
        "generator": NOISE_GENERATOR,
        "model": "independent",
        "receiver": {"sefd_per_receptor_jy": 400.0},
        "sky_temperature": "excluded",
        "autocorrelations": "noise_and_receiver_bias",
        "store_noiseless": False,
        "weights_export": "sample_count",
    }
    sigma = {}
    for rule in ("full_cadence", "clip_last"):
        simulator = Simulator.from_mapping(
            _mapping(tmp_path, rule, noise=noise), base_dir=tmp_path
        )
        sigma[rule] = np.asarray(simulator.run(progress=False).noise_sigma)

    np.testing.assert_array_equal(sigma["clip_last"][:2], sigma["full_cadence"][:2])
    # sigma^2 = SEFD_p SEFD_q / (dnu tau): halving tau multiplies sigma by sqrt 2.
    np.testing.assert_allclose(
        sigma["clip_last"][2], math.sqrt(2.0) * sigma["full_cadence"][2], rtol=1e-15
    )


def test_q_time_smearing_uses_the_clipped_width(tmp_path):
    cubes = {}
    for rule in ("full_cadence", "clip_last"):
        for jones in (
            None,
            {"Q": {"bandwidth_smearing": False, "time_smearing": True}},
        ):
            extra = {} if jones is None else {"jones": jones}
            simulator = Simulator.from_mapping(
                _mapping(tmp_path, rule, **extra), base_dir=tmp_path
            )
            cubes[rule, jones is not None] = np.asarray(
                simulator.run(progress=False).visibilities
            )

    factor = {
        rule: np.abs(cubes[rule, True]) / np.abs(cubes[rule, False])
        for rule in ("full_cadence", "clip_last")
    }
    cross = np.isfinite(factor["full_cadence"]) & (factor["full_cadence"] < 1.0)
    assert np.any(cross[2])
    # Same centres and widths for the first two samples, so the same factor.
    np.testing.assert_array_equal(factor["clip_last"][:2], factor["full_cadence"][:2])
    # A half-length exposure smears less than a full one.
    assert np.all(
        factor["clip_last"][2][cross[2]] > factor["full_cadence"][2][cross[2]]
    )


def _single_source_run(
    tmp_path: Path,
    *,
    start_time: str,
    duration: float,
    cadence: float,
    rule: str,
    smear: bool,
) -> np.ndarray:
    mapping = valid_config_mapping(
        tmp_path,
        obs_time={
            "start_time": start_time,
            "duration_seconds": duration,
            "time_step_seconds": cadence,
            "exposure_rule": rule,
        },
        sky_model={
            "sources": [
                {
                    "kind": "test_sources",
                    "num_sources": 1,
                    "distribution": "uniform",
                    "dec_deg": -30.72,
                }
            ]
        },
    )
    if smear:
        mapping["jones"] = {"Q": {"bandwidth_smearing": False, "time_smearing": True}}
    simulator = Simulator.from_mapping(mapping, base_dir=tmp_path)
    return np.asarray(simulator.run(progress=False).visibilities)


def test_q_time_smearing_matches_the_phase_average_over_the_clipped_exposure(
    tmp_path,
):
    """Q at a clipped sample equals the fringe average over that exposure alone.

    1500 s at a 600 s cadence under ``clip_last`` gives widths 600, 600 and
    300 s; the last exposure runs from 900 to 1200 s after the first lower
    edge.  The reference is independent of Q's sinc formula: the unsmeared
    phase, sampled at the midpoints of 60 five-second steps across exactly
    that exposure, averaged as ``mean(exp(i (phi(t) - phi(t_c))))``.  The beam
    is a real amplitude, so taking the phase alone removes it; Q does not model
    the beam.  The smearing deficit ``1 - factor`` grows as the width squared,
    so a Q fed the 600 s cadence instead of the 300 s exposure is off by about
    4x, not by the 3e-4 that the linearised fringe rate leaves.
    """
    # The single ring source (RA 0) transits near 15:48:05 UTC; the clipped
    # sample is centred there.
    start = "2025-01-01T15:30:35"
    smeared = _single_source_run(
        tmp_path,
        start_time=start,
        duration=1500.0,
        cadence=600.0,
        rule="clip_last",
        smear=True,
    )
    plain = _single_source_run(
        tmp_path,
        start_time=start,
        duration=1500.0,
        cadence=600.0,
        rule="clip_last",
        smear=False,
    )
    fine = _single_source_run(
        tmp_path,
        start_time="2025-01-01T15:45:37.5",
        duration=300.0,
        cadence=5.0,
        rule="full_cadence",
        smear=False,
    )
    assert fine.shape[0] == 60

    last = plain[2]
    used = np.abs(last) > 1e-6 * np.abs(last).max()
    factor = smeared[2][used] / last[used]
    np.testing.assert_allclose(factor.imag, 0.0, atol=1e-12)
    reference = np.mean(
        np.exp(1j * (np.angle(fine[:, used]) - np.angle(last[used])[None])), axis=0
    )
    deficit = 1.0 - factor.real
    reference_deficit = 1.0 - reference.real
    measurable = reference_deficit > 1e-4
    assert np.any(measurable)
    np.testing.assert_allclose(
        deficit[measurable], reference_deficit[measurable], rtol=5e-3
    )
