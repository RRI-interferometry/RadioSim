"""Row 57: the drawn seed of an unseeded stochastic sky, and nested flux options.

Audit medium 66: an unseeded stochastic sky drew its seed from OS entropy and
kept it only in the sky model's provenance, so no published result could be
reproduced. ``sky_model.unseeded_random_sources`` now states the reading:
``refuse`` (or absent) refuses such a document, ``draw_and_record`` draws a
seed at setup and writes it into the result's resolved configuration.

T1:config-F11: ``flux_unit`` scaled only a source's top-level ``flux_limit`` /
``flux_min`` / ``flux_max``; the same names inside a nested loader's options
(``bright_catalog_kwargs``) reached the loader unscaled.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from radiosim.api import Simulator
from radiosim.io.config import parse_sky_source_config
from radiosim.io.config_resolution import ConfigSchemaError
from tests.fixtures.configs import valid_config_mapping
from tests.support.catalogue_conventions import stated

RANDOM_SOURCES: dict[str, Any] = {
    "kind": "test_sources",
    "representation": "point_sources",
    "num_sources": 3,
    "distribution": "random",
}
POISSON: dict[str, Any] = {
    "kind": "poisson_confusion",
    "options": {
        "flux_range_jy": [5.0, 10.0],
        "reference_frequency": 1.54e8,
    },
}
EXTRAGALACTIC: dict[str, Any] = {"kind": "extragalactic_point_sources"}
#: pygdsm's own Haslam index and CMB form, which a document must state.
HASLAM_STATED: dict[str, Any] = {
    "output_frame": "icrs",
    "haslam_spectral_index": -2.6,
    "cmb_brightness": "thermodynamic",
}
FOREGROUND: dict[str, Any] = {
    "kind": "realistic_foreground",
    "diffuse_kwargs": HASLAM_STATED,
    "bright_catalog_kwargs": {
        "vizier_host": "vizier.idia.ac.za",
        **stated("gleam_egc"),
    },
    "bright_catalog_flux_min_jy": 3.3,
    "bright_catalog_spectral_index_range": [-2.5, -0.71],
    "confusion_flux_range_jy": [0.1, 3.3],
}


def _mapping(
    tmp_path: Path, sources: list[dict[str, Any]], policy: str | None
) -> dict[str, Any]:
    mapping = valid_config_mapping(tmp_path, sky_sources=sources)
    # Two synthetic skies over the same area; the seeds are under test, not the
    # rule that refuses to add them.
    mapping["sky_model"]["assume_disjoint"] = len(sources) > 1
    if policy is not None:
        mapping["sky_model"]["unseeded_random_sources"] = policy
    return mapping


def _run(mapping: dict[str, Any], tmp_path: Path) -> Any:
    simulator = Simulator.from_mapping(mapping, base_dir=tmp_path)
    simulator.setup()
    return simulator.run(progress=False)


@pytest.mark.parametrize("policy", [None, "refuse"])
@pytest.mark.parametrize(
    "source",
    [RANDOM_SOURCES, POISSON, EXTRAGALACTIC, FOREGROUND],
    ids=["test", "poisson", "extragalactic", "foreground-confusion"],
)
def test_an_unseeded_stochastic_source_is_refused_unless_a_draw_is_asked_for(
    tmp_path: Path, policy: str | None, source: dict[str, Any]
) -> None:
    with pytest.raises(ConfigSchemaError, match="draw random numbers without a seed"):
        Simulator.from_mapping(_mapping(tmp_path, [source], policy), base_dir=tmp_path)


def test_seeded_and_deterministic_sources_need_no_policy(tmp_path: Path) -> None:
    uniform = {**RANDOM_SOURCES, "distribution": "uniform"}
    seeded = {**RANDOM_SOURCES, "seed": 7}
    seeded_poisson = {**POISSON, "options": {**POISSON["options"], "seed": 3}}
    simulator = Simulator.from_mapping(
        _mapping(tmp_path, [uniform, seeded, seeded_poisson], None),
        base_dir=tmp_path,
    )
    dumped = simulator._resolved.to_json_safe()["sky_model"]
    assert "unseeded_random_sources" not in dumped
    # A document may state 'refuse' as a lock; with every draw seeded it runs.
    locked = Simulator.from_mapping(
        _mapping(tmp_path, [uniform, seeded, seeded_poisson], "refuse"),
        base_dir=tmp_path,
    )
    assert locked._resolved.to_json_safe()["sky_model"]["unseeded_random_sources"] == (
        "refuse"
    )


def test_the_drawn_seed_is_recorded_and_reproduces_the_cube_bit_for_bit(
    tmp_path: Path,
) -> None:
    drawn_dir = tmp_path / "drawn"
    drawn_dir.mkdir()
    first = _run(
        _mapping(drawn_dir, [RANDOM_SOURCES, POISSON], "draw_and_record"), drawn_dir
    )
    sources = first.resolved_config["sky_model"]["sources"]
    seeds = [sources[0]["options"]["seed"], sources[1]["options"]["seed"]]
    assert all(type(seed) is int for seed in seeds)
    assert first.resolved_config["sky_model"]["unseeded_random_sources"] == (
        "draw_and_record"
    )

    rerun_dir = tmp_path / "rerun"
    rerun_dir.mkdir()
    rerun_sources = [
        {**RANDOM_SOURCES, "seed": seeds[0]},
        {**POISSON, "options": {**POISSON["options"], "seed": seeds[1]}},
    ]
    second = _run(_mapping(rerun_dir, rerun_sources, None), rerun_dir)
    np.testing.assert_array_equal(
        np.asarray(second.visibilities), np.asarray(first.visibilities)
    )
    assert second.scientific_sha256 == first.scientific_sha256

    # A second draw is a different sky: the seed really is drawn.
    other_dir = tmp_path / "other"
    other_dir.mkdir()
    other = _run(
        _mapping(other_dir, [RANDOM_SOURCES, POISSON], "draw_and_record"), other_dir
    )
    assert other.scientific_sha256 != first.scientific_sha256


def test_flux_unit_scales_nested_catalogue_flux_options(tmp_path: Path) -> None:
    document = {
        "kind": "realistic_foreground",
        "diffuse_kwargs": HASLAM_STATED,
        "bright_catalog_kwargs": {
            "vizier_host": "vizier.idia.ac.za",
            **stated("gleam_egc"),
            "flux_limit": 500.0,
        },
        "bright_catalog_flux_min_jy": 3.3,
        "bright_catalog_spectral_index_range": [-2.5, -0.71],
    }
    _, kwargs = parse_sky_source_config(document).to_loader_request(
        flux_multiplier=1e-3
    )
    assert kwargs["bright_catalog_kwargs"]["flux_limit"] == pytest.approx(0.5)
    # The recipe's own floor names its unit and is not scaled.
    assert kwargs["bright_catalog_flux_min_jy"] == 3.3

    from radiosim.core.sky.operations import parallel as parallel_module

    captured: list[list[tuple[str, dict[str, Any]]]] = []

    class _Stop(Exception):
        pass

    def capture(requests: list[tuple[str, dict[str, Any]]], **_: Any) -> Any:
        captured.append(requests)
        raise _Stop

    mapping = valid_config_mapping(tmp_path, sky_sources=[document])
    mapping["sky_model"]["flux_unit"] = "mJy"
    original = parallel_module.load_models_parallel
    parallel_module.load_models_parallel = capture  # type: ignore[assignment]
    try:
        with pytest.raises(_Stop):
            Simulator.from_mapping(mapping, base_dir=tmp_path).setup()
    finally:
        parallel_module.load_models_parallel = original
    _, sent = captured[0][0]
    assert sent["bright_catalog_kwargs"]["flux_limit"] == pytest.approx(0.5)
