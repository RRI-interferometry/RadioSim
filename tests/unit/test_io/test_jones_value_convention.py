"""``jones.value_convention`` at the schema: when it is required, and what it converts.

Owner decision D03: the convention of typed complex ``G``, ``B``, ``D``, ``X``
and ``M`` values is selectable (``casa_disk`` or ``pyuvdata``), has no default,
is required whenever a block carries such a value and is needed nowhere else.
This file pins the rule term by term on both sides, its edge cases, the
rejection messages, and the conversion ``pyuvdata`` applies -- against
conjugates written out literally here, not computed by the code under test.
"""

from __future__ import annotations

from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from radiosim.io.config import RadioSimConfig, collect_schema_issues, load_config
from radiosim.io.config_resolution import ConfigSchemaError
from radiosim.io.jones_config import JonesConfig
from tests.fixtures.configs import valid_config_mapping

_POLY = {"kind": "polynomial"}
_D_OVERRIDE = {"antenna": 0, "feed": 1}

#: One block per row that carries exactly one complex value, and the term it is in.
_COMPLEX_BLOCKS: list[tuple[str, dict[str, Any]]] = [
    ("G", {"G": {"phase_error_rad": 0.3}}),
    ("G", {"G": {"phase_error_rad": -1.0e-12}}),
    (
        "G",
        {"G": {"per_antenna": [{"antenna": 0, "feed": 0, "phase_error_rad": 0.2}]}},
    ),
    ("B", {"B": {"model": {**_POLY, "coefficients": [1.0, [0.0, 0.1]]}}}),
    (
        "B",
        {
            "B": {
                "model": {
                    "kind": "tabulated",
                    "node_frequencies_hz": [9.0e7, 1.0e8, 1.1e8, 1.2e8],
                    "gains": [1.0, 1.0, [1.0, -0.02], 1.0],
                }
            }
        },
    ),
    (
        "B",
        {
            "B": {
                "model": {**_POLY, "coefficients": [1.0, 0.1]},
                "per_antenna": [
                    {
                        "antenna": 0,
                        "feed": 0,
                        "model": {**_POLY, "coefficients": [[1.0, 0.05]]},
                    }
                ],
            }
        },
    ),
    ("X", {"X": {"reference_frequency_hz": 0.0, "phase_rad": 0.4}}),
    (
        "X",
        {
            "X": {
                "reference_frequency_hz": 0.0,
                "per_antenna": [{"antenna": 0, "phase_rad": -0.4}],
            }
        },
    ),
    ("D", {"D": {"d_terms": {"kind": "explicit", "d0": [0.02, 0.01]}}}),
    ("D", {"D": {"d_terms": {"kind": "explicit", "d1": [0.0, -0.03]}}}),
    ("D", {"D": {"d_terms": {"kind": "ixr", "ixr_db": 20.0, "phase_rad": 0.3}}}),
    (
        "D",
        {
            "D": {
                "d_terms": {
                    "kind": "frequency_polynomial",
                    "coefficients0": [0.01],
                    "coefficients1": [0.01, [0.0, 0.002]],
                }
            }
        },
    ),
    (
        "D",
        {
            "D": {
                "d_terms": {"kind": "explicit", "d0": 0.02},
                "per_antenna": [
                    {**_D_OVERRIDE, "d_term": {"kind": "explicit", "d": [0.0, 0.01]}}
                ],
            }
        },
    ),
    (
        "D",
        {
            "D": {
                "d_terms": {"kind": "ixr", "ixr_db": 25.0},
                "per_antenna": [
                    {
                        **_D_OVERRIDE,
                        "d_term": {"kind": "ixr", "ixr_db": 25.0, "phase_rad": 0.1},
                    }
                ],
            }
        },
    ),
    (
        "D",
        {
            "D": {
                "d_terms": {"kind": "explicit", "d0": 0.02},
                "per_antenna": [
                    {
                        **_D_OVERRIDE,
                        "d_term": {
                            "kind": "frequency_polynomial",
                            "coefficients": [[0.01, 0.01]],
                        },
                    }
                ],
            }
        },
    ),
    ("M", {"M": {"matrix": [[1.02, [0.98, 0.01]], [0.99, 1.01]]}}),
    (
        "M",
        {
            "M": {
                "per_baseline": [
                    {"antennas": [0, 1], "matrix": [[1.0, 1.0], [[1.0, -0.02], 1.0]]}
                ]
            }
        },
    ),
]

#: Blocks that carry no value the convention could change, including the edge
#: cases of a phase written as zero and an imaginary part written as zero.
_REAL_BLOCKS: list[dict[str, Any]] = [
    {"G": {"amplitude_error": 0.05}},
    {"G": {"amplitude_error": 0.05, "phase_error_rad": 0.0}},
    {"G": {"amplitude_error": 0.05, "phase_error_rad": -0.0}},
    {"G": {"per_antenna": [{"antenna": 0, "feed": 1, "phase_error_rad": 0.0}]}},
    {"G": {"elevation_curve": [1.0, -1.0e-4]}},
    # The sinusoidal phase is the phase of a real modulation s(t).
    {
        "G": {
            "amplitude_error": 0.01,
            "time_model": {
                "kind": "sinusoidal",
                "depth": 0.1,
                "period_hours": 2.0,
                "phase_rad": 1.0,
            },
        }
    },
    {"B": {"model": {**_POLY, "coefficients": [1.0, 0.0, -0.05]}}},
    {"B": {"model": {**_POLY, "coefficients": [[1.0, 0.0], [0.1, -0.0]]}}},
    {"X": {"reference_frequency_hz": 0.0, "delay_s": 2.0e-9}},
    {"X": {"reference_frequency_hz": 0.0, "phase_rad": 0.0, "delay_s": 2.0e-9}},
    {"D": {"d_terms": {"kind": "explicit", "d0": [0.02, 0.0], "d1": 0.01}}},
    {"D": {"d_terms": {"kind": "ixr", "ixr_db": 20.0}}},
    {"D": {"d_terms": {"kind": "ixr", "ixr_db": 20.0, "phase_rad": 0.0}}},
    {
        "D": {
            "d_terms": {
                "kind": "frequency_polynomial",
                "coefficients0": [0.01, [0.002, 0.0]],
                "coefficients1": [0.01],
            }
        }
    },
    {"M": {"matrix": [[1.02, [0.98, 0.0]], [0.99, 1.01]]}},
    # Outside the convention altogether, even where a phase is written.
    {"Kd": {"reference_frequency_hz": 0.0, "delay_s": 2.0e-9}},
    {"Rc": {"amplitude": 0.05, "cable_delay_s": 1.5e-7, "phase_rad": 0.7}},
    {"P": {"enabled": True}},
    {"Q": {"bandwidth_smearing": True, "time_smearing": False}},
]


def _validate(data: dict[str, Any]) -> RadioSimConfig:
    return RadioSimConfig.model_validate(data)


def _document(tmp_path, jones: dict[str, Any]) -> dict[str, Any]:
    data = valid_config_mapping(tmp_path)
    data["jones"] = jones
    return data


@pytest.mark.parametrize(("letter", "jones"), _COMPLEX_BLOCKS)
def test_a_complex_value_without_a_convention_is_rejected_naming_the_term(
    tmp_path, letter: str, jones: dict[str, Any]
) -> None:
    """Rejected at schema validation, by name, with the two accepted values."""
    with pytest.raises(ValidationError) as caught:
        _validate(_document(tmp_path, jones))

    message = str(caught.value)
    assert "jones.value_convention is required" in message
    assert f"jones.{letter} has" in message
    assert "'casa_disk'" in message
    assert "'pyuvdata'" in message
    assert "There is no default" in message


@pytest.mark.parametrize("convention", ["casa_disk", "pyuvdata"])
@pytest.mark.parametrize(("letter", "jones"), _COMPLEX_BLOCKS)
def test_a_complex_value_with_either_convention_is_accepted(
    tmp_path, letter: str, jones: dict[str, Any], convention: str
) -> None:
    config = _validate(_document(tmp_path, {"value_convention": convention, **jones}))

    assert config.jones is not None
    assert config.jones.value_convention == convention
    assert config.jones.complex_valued_terms == (letter,)


@pytest.mark.parametrize("jones", _REAL_BLOCKS)
def test_a_real_block_needs_no_convention(tmp_path, jones: dict[str, Any]) -> None:
    config = _validate(_document(tmp_path, jones))

    assert config.jones is not None
    assert config.jones.value_convention is None
    assert config.jones.complex_valued_terms == ()
    assert config.jones.in_internal_convention() is config.jones


@pytest.mark.parametrize("convention", ["casa_disk", "pyuvdata"])
@pytest.mark.parametrize("jones", _REAL_BLOCKS)
def test_a_convention_that_cannot_change_the_run_is_rejected(
    tmp_path, jones: dict[str, Any], convention: str
) -> None:
    """Asked only when it matters: a field with nothing to govern is refused."""
    with pytest.raises(ValidationError) as caught:
        _validate(_document(tmp_path, {"value_convention": convention, **jones}))

    message = str(caught.value)
    assert f"jones.value_convention is set to {convention!r}" in message
    assert "cannot change this run; remove the field" in message


def test_the_rejection_names_every_complex_term_in_chain_order(tmp_path) -> None:
    jones = {
        "M": {"matrix": [[1.0, [1.0, 0.1]], [1.0, 1.0]]},
        "D": {"d_terms": {"kind": "explicit", "d0": [0.0, 0.01]}},
        "G": {"phase_error_rad": 0.2},
        "Kd": {"reference_frequency_hz": 0.0, "delay_s": 1.0e-9},
    }
    with pytest.raises(ValidationError) as caught:
        _validate(_document(tmp_path, jones))

    message = str(caught.value)
    named = [message.index(f"jones.{letter} has") for letter in ("G", "D", "M")]
    assert named == sorted(named)
    assert "jones.Kd has" not in message


def test_a_yaml_document_without_the_field_fails_schema_validation(tmp_path) -> None:
    """The same rejection through the YAML loader and the pre-flight validator."""
    data = _document(tmp_path, {"X": {"reference_frequency_hz": 0.0, "phase_rad": 0.4}})
    issues = collect_schema_issues(data)
    assert [issue.path for issue in issues] == ["jones"]
    assert issues[0].stage == "schema"
    assert "jones.X has a non-zero phase_rad" in issues[0].message

    path = tmp_path / "missing.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ConfigSchemaError, match="jones.value_convention is required"):
        load_config(path)


def test_an_unknown_convention_is_rejected_listing_the_two_values(tmp_path) -> None:
    with pytest.raises(ValidationError) as caught:
        _validate(
            _document(
                tmp_path,
                {"value_convention": "casa", "G": {"phase_error_rad": 0.2}},
            )
        )

    assert "'casa_disk' or 'pyuvdata'" in str(caught.value)


# ---------------------------------------------------------------------------
# The conversion
# ---------------------------------------------------------------------------

#: Every governed value kind, typed in the pyuvdata domain ...
_TYPED_PYUVDATA: dict[str, Any] = {
    "value_convention": "pyuvdata",
    "G": {
        "amplitude_error": 0.02,
        "phase_error_rad": 0.3,
        "per_antenna": [
            {"antenna": 0, "feed": 1, "phase_error_rad": -0.5},
            {"antenna": 1, "feed": 0, "amplitude_error": 0.1},
        ],
        "time_model": {
            "kind": "sinusoidal",
            "depth": 0.1,
            "period_hours": 2.0,
            "phase_rad": 1.0,
        },
    },
    "B": {
        "model": {**_POLY, "coefficients": [[1.0, 0.2], 0.3, [0.0, -0.1]]},
        "per_antenna": [
            {
                "antenna": 0,
                "feed": 0,
                "model": {
                    "kind": "tabulated",
                    "node_frequencies_hz": [9.0e7, 1.0e8, 1.1e8, 1.2e8],
                    "gains": [[0.9, 0.1], 1.0, [1.0, -0.05], [0.95, 0.0]],
                },
            }
        ],
    },
    "X": {
        "reference_frequency_hz": 0.0,
        "phase_rad": 0.4,
        "delay_s": 3.0e-9,
        "per_antenna": [{"antenna": 1, "phase_rad": -1.2, "delay_s": 1.0e-9}],
    },
    "D": {
        "d_terms": {"kind": "explicit", "d0": [0.02, 0.01], "d1": 0.03},
        "per_antenna": [
            {
                "antenna": 1,
                "feed": feed,
                "d_term": {"kind": "ixr", "ixr_db": 22.0, "phase_rad": 0.7},
            }
            for feed in (0, 1)
        ]
        + [
            {
                "antenna": 0,
                "feed": 0,
                "d_term": {
                    "kind": "frequency_polynomial",
                    "coefficients": [[0.01, 0.02], 0.005],
                },
            }
        ],
    },
    "M": {
        "matrix": [[[1.02, 0.03], 1.0], [1.0, [0.98, -0.04]]],
        "per_baseline": [
            {"antennas": [0, 1], "matrix": [[1.0, [0.97, 0.05]], [[1.01, -0.02], 1.0]]}
        ],
    },
    "Kd": {"reference_frequency_hz": 0.0, "delay_s": 2.0e-9},
    "Rc": {"amplitude": 0.05, "cable_delay_s": 1.5e-7, "phase_rad": 0.7},
}

#: ... and the same document written by hand in the internal convention: every
#: G/B/D/M imaginary part and X/ixr phase negated, nothing else touched.
_WRITTEN_INTERNAL: dict[str, Any] = {
    "value_convention": "casa_disk",
    "G": {
        "amplitude_error": 0.02,
        "phase_error_rad": -0.3,
        "per_antenna": [
            {"antenna": 0, "feed": 1, "phase_error_rad": 0.5},
            {"antenna": 1, "feed": 0, "amplitude_error": 0.1},
        ],
        "time_model": {
            "kind": "sinusoidal",
            "depth": 0.1,
            "period_hours": 2.0,
            "phase_rad": 1.0,
        },
    },
    "B": {
        "model": {**_POLY, "coefficients": [[1.0, -0.2], 0.3, [0.0, 0.1]]},
        "per_antenna": [
            {
                "antenna": 0,
                "feed": 0,
                "model": {
                    "kind": "tabulated",
                    "node_frequencies_hz": [9.0e7, 1.0e8, 1.1e8, 1.2e8],
                    "gains": [[0.9, -0.1], 1.0, [1.0, 0.05], [0.95, 0.0]],
                },
            }
        ],
    },
    "X": {
        "reference_frequency_hz": 0.0,
        "phase_rad": -0.4,
        "delay_s": 3.0e-9,
        "per_antenna": [{"antenna": 1, "phase_rad": 1.2, "delay_s": 1.0e-9}],
    },
    "D": {
        "d_terms": {"kind": "explicit", "d0": [0.02, -0.01], "d1": 0.03},
        "per_antenna": [
            {
                "antenna": 1,
                "feed": feed,
                "d_term": {"kind": "ixr", "ixr_db": 22.0, "phase_rad": -0.7},
            }
            for feed in (0, 1)
        ]
        + [
            {
                "antenna": 0,
                "feed": 0,
                "d_term": {
                    "kind": "frequency_polynomial",
                    "coefficients": [[0.01, -0.02], 0.005],
                },
            }
        ],
    },
    "M": {
        "matrix": [[[1.02, -0.03], 1.0], [1.0, [0.98, 0.04]]],
        "per_baseline": [
            {"antennas": [0, 1], "matrix": [[1.0, [0.97, -0.05]], [[1.01, 0.02], 1.0]]}
        ],
    },
    "Kd": {"reference_frequency_hz": 0.0, "delay_s": 2.0e-9},
    "Rc": {"amplitude": 0.05, "cable_delay_s": 1.5e-7, "phase_rad": 0.7},
}


def test_pyuvdata_values_convert_to_the_hand_written_internal_document() -> None:
    converted = JonesConfig.model_validate(_TYPED_PYUVDATA).in_internal_convention()
    expected = JonesConfig.model_validate(_WRITTEN_INTERNAL)

    assert converted.model_dump(mode="json") == expected.model_dump(mode="json")


def test_a_zero_imaginary_part_stays_positive_zero_after_conversion() -> None:
    """``[re, 0.0]`` converts to ``[re, 0.0]``, exactly what a user would type."""
    config = JonesConfig.model_validate(
        {
            "value_convention": "pyuvdata",
            "B": {"model": {**_POLY, "coefficients": [[1.0, 0.0], [0.1, 0.2]]}},
        }
    )
    (first, second) = config.in_internal_convention().B.model.coefficients  # type: ignore[union-attr]
    assert first == (1.0, 0.0)
    assert str(first[1]) == "0.0"
    assert second == (0.1, -0.2)


def test_casa_disk_is_used_exactly_as_parsed() -> None:
    config = JonesConfig.model_validate(_WRITTEN_INTERNAL)

    assert config.in_internal_convention() is config


def test_a_converted_section_converts_to_itself() -> None:
    once = JonesConfig.model_validate(_TYPED_PYUVDATA).in_internal_convention()

    assert once.value_convention == "casa_disk"
    assert once.in_internal_convention() is once
