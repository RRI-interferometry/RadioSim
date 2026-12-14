"""``jones.T.mapping_function`` is required, with no default (queue row 135).

A ``T`` block that does not name its mapping function is refused at schema
validation, by its path.  That ``niell`` written out reproduces the earlier
default bit for bit was measured against the parent commit, not asserted
here: a test of an unchanged result cannot fail on the parent.
"""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from radiosim.io.config import RadioSimConfig, collect_schema_issues
from tests.fixtures.configs import valid_config_mapping


def _troposphere(**extra: Any) -> dict[str, Any]:
    return {
        "zenith_delay": {"kind": "explicit", "zenith_hydrostatic_delay_m": 2.3},
        "antenna_geometry": "array_reference",
        "array_reference_tolerance": {"slant_delay_m": 1e-3},
        "minimum_elevation_deg": 1.0,
        **extra,
    }


def test_a_troposphere_without_a_mapping_function_is_refused_by_name(tmp_path) -> None:
    data = valid_config_mapping(tmp_path)
    data["jones"] = {"T": _troposphere()}

    with pytest.raises(ValidationError) as caught:
        RadioSimConfig.model_validate(data)

    assert [(error["loc"], error["type"]) for error in caught.value.errors()] == [
        (("jones", "T", "mapping_function"), "missing")
    ]
    issues = collect_schema_issues(data)
    assert [issue.path for issue in issues] == ["jones.T.mapping_function"]
    assert all(issue.stage == "schema" for issue in issues)


def test_the_schema_has_no_default_mapping_function() -> None:
    from radiosim.io.jones_config import TroposphereTermConfig

    field = TroposphereTermConfig.model_fields["mapping_function"]
    assert field.is_required()
