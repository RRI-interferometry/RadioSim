"""``test_sources`` takes both flux bounds or neither, never one alone."""

from __future__ import annotations

import numpy as np
import pytest

from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky import load_test_sources
from radiosim.io.config import RadioSimConfig, collect_semantic_issues
from tests.fixtures.configs import valid_config_mapping

PRECISION = PrecisionConfig.standard()


class TestFluxBounds:
    @pytest.mark.parametrize(
        ("bounds", "missing"),
        [
            ({"flux_min": 20.0}, "flux_max"),
            ({"flux_max": 0.5}, "flux_min"),
            ({"flux_min": 0.0}, "flux_max"),
        ],
    )
    def test_one_bound_alone_is_refused(self, bounds, missing):
        (given, value), *_ = bounds.items()
        with pytest.raises(ValueError, match=f"{given}={value!r} without {missing}"):
            load_test_sources(num_sources=3, **bounds, precision=PRECISION)

        # Both bounds, in order, or neither, are kept.
        low, high = sorted([4.0, value])
        both = load_test_sources(
            num_sources=3, flux_min=low, flux_max=high, precision=PRECISION
        )
        assert sorted(both.point.flux[[0, 2]]) == sorted([4.0, value])
        neither = load_test_sources(num_sources=3, precision=PRECISION)
        assert np.array_equal(neither.point.flux, [1.0, 5.5, 10.0])


@pytest.mark.parametrize(
    ("bounds", "missing"),
    [({"flux_min": 2.0}, "flux_max"), ({"flux_max": 2.0}, "flux_min")],
)
def test_config_validation_names_the_missing_bound(tmp_path, bounds, missing):
    config = RadioSimConfig.model_validate(
        valid_config_mapping(tmp_path, sky_sources=[{"kind": "test_sources", **bounds}])
    )
    assert {
        issue.path: issue.code
        for issue in collect_semantic_issues(config)
        if issue.path.startswith("sky_model")
    } == {f"sky_model.sources[0].{missing}": "incomplete_test_source_flux_range"}
