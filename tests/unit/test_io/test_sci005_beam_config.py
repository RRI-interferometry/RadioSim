"""Strict parse and typed rejection for the aperture-physics beam surface.

The surface is one array-wide ``beams.aperture_physics`` block (normalization
literal, central blockage, support struts, real unit-RMS Zernike ``(n, m)``
modes) and one nested ``beams.surface_error.*.error_beam_diagnostic``
declaration.

**Error taxonomy.** Authored-kind failures surface as ``ConfigSchemaError``
carrying Pydantic's own issue codes, while value-domain, identity, duplicate,
and document-level cross-field failures surface as ``ConfigSemanticError``
carrying the ``beam.aperture_physics.*`` and ``beam.ruze_power_diagnostic.*``
codes; the instrument-stage support-leg geometry rejection uses its own typed
error and carries no ``ConfigIssue`` code. Concretely:

* whether a value can be *read* as the declared kind of thing -- unknown field,
  missing key, wrong literal, wrong container shape, a boolean where an exact
  integer is required, a ``bool`` or ``int`` where an exact finite float is
  required, a non-finite float -- is a schema failure carrying Pydantic's own
  stable code;
* whether an authored value is *inside its physical domain*, whether two
  authored records collide, and whether an explicitly present block resolves to
  a real effect are semantic failures (every explicitly present block must
  resolve to a real effect; exact identity blocks are rejected, not accepted
  and discarded);
* an excluded pupil profile, an excluded beam family, and an extended-precision
  diagnostic are unsupported-feature failures; and
* exactly one rejection is *not* a configuration issue at all -- the
  leg-wider-than-resolved-diameter geometry check, which belongs to
  beam-assignment resolution because per-antenna diameters exist only after
  instrument resolution. Its section is at the end of this module.

Five issue codes and three exact messages are frozen; those literals are
reproduced verbatim below. The suffixes in :data:`SEMANTIC_CODES` are the
stable identifiers bound for the remaining rejection families.

Every rejection asserts the concrete exception type together with the issue
path and code, never a message substring alone.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from radiosim.io.config_resolution import (
    ConfigResolutionError,
    ConfigSchemaError,
    ConfigSemanticError,
    ConfigurationSource,
    UnsupportedConfigError,
    resolve_config,
)
from tests.fixtures.configs import valid_config_mapping

# --- frozen literals ------------------------------------------------

APERTURE_NORMALIZATION = "unmodified_ideal_aperture_v1"
ZERNIKE_CONVENTION = "radiosim.real_unit_rms_disk_surface_height.v1"
DIAGNOSTIC_KIND = "gaussian_covariance_power"

APERTURE_PATH = "beams.aperture_physics"
DEFAULT_DIAGNOSTIC_PATH = "beams.surface_error.default.error_beam_diagnostic"

#: The five frozen issue codes.
UNSUPPORTED_PUPIL_APERTURE = "beam.aperture_physics.unsupported_pupil_profile"
UNSUPPORTED_FAMILY_APERTURE = "beam.aperture_physics.unsupported_beam_family"
UNSUPPORTED_PUPIL_DIAGNOSTIC = "beam.ruze_power_diagnostic.unsupported_pupil_profile"
UNSUPPORTED_FAMILY_DIAGNOSTIC = "beam.ruze_power_diagnostic.unsupported_beam_family"
UNSUPPORTED_PRECISION_DIAGNOSTIC = "beam.ruze_power_diagnostic.unsupported_precision"

#: The exact unsupported-precision message.
UNSUPPORTED_PRECISION_MESSAGE = (
    "Ruze power diagnostics support only float32/complex64 and "
    "float64/complex128 beam precision."
)

#: The stable semantic codes bound for the remaining rejection families.
SEMANTIC_CODES: dict[str, str] = {
    "identity_block": "beam.aperture_physics.identity_block",
    "zernike_identity": "beam.aperture_physics.zernike_identity",
    "zernike_mode_domain": "beam.aperture_physics.zernike_mode_domain",
    "zernike_mode_reserved": "beam.aperture_physics.zernike_mode_reserved",
    "zernike_mode_duplicate": "beam.aperture_physics.zernike_mode_duplicate",
    "blockage_ratio_domain": "beam.aperture_physics.blockage_ratio_domain",
    "support_leg_width_domain": "beam.aperture_physics.support_leg_width_domain",
    "support_leg_angle_domain": "beam.aperture_physics.support_leg_angle_domain",
    "support_leg_duplicate": "beam.aperture_physics.support_leg_duplicate",
    "correlation_length_domain": (
        "beam.ruze_power_diagnostic.correlation_length_domain"
    ),
    "missing_surface_error": "beam.ruze_power_diagnostic.missing_surface_error",
}


def _unsupported_profile_message(
    feature: str,
    model_kind: str,
    taper_kind: str | None,
) -> str:
    """The exact unsupported-profile message template."""
    return (
        f"The {feature} requires a canonical circular pupil; resolved model "
        f"{model_kind!r} with taper {taper_kind!r} has no supported v1 profile."
    )


def _unsupported_family_message(feature: str, model_kind: str) -> str:
    """The exact unsupported-family message template."""
    return f"The {feature} does not support resolved beam family {model_kind!r}."


APERTURE_FEATURE = "aperture physics"
DIAGNOSTIC_FEATURE = "Ruze power diagnostic"


# --- configuration builders ---------------------------------------------------

UNIFORM_CIRCULAR: dict[str, Any] = {
    "kind": "circular_aperture",
    "taper": {"kind": "uniform"},
}
PARABOLIC_CIRCULAR: dict[str, Any] = {
    "kind": "circular_aperture",
    "taper": {"kind": "parabolic", "edge_taper_db": 12.0},
}


def _blockage(
    ratio: float = 0.15,
    legs: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "central_diameter_ratio": ratio,
        "support_legs": [] if legs is None else legs,
    }


def _zernike(modes: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    return {
        "convention": ZERNIKE_CONVENTION,
        "modes": (
            [{"n": 2, "m": 0, "surface_height_coefficient_m": 0.0005}]
            if modes is None
            else modes
        ),
    }


def _aperture_physics(**children: Any) -> dict[str, Any]:
    block: dict[str, Any] = {"normalization": APERTURE_NORMALIZATION}
    block.update(children)
    return block


def _diagnostic(correlation_length_m: float = 0.25) -> dict[str, Any]:
    return {"kind": DIAGNOSTIC_KIND, "correlation_length_m": correlation_length_m}


def _analytic_beams(
    model: dict[str, Any] | None = None,
    *,
    aperture_physics: dict[str, Any] | None = None,
    surface_error: dict[str, Any] | None = None,
) -> dict[str, Any]:
    beams: dict[str, Any] = {
        "mode": "analytic",
        "model": deepcopy(UNIFORM_CIRCULAR if model is None else model),
    }
    if aperture_physics is not None:
        beams["aperture_physics"] = deepcopy(aperture_physics)
    if surface_error is not None:
        beams["surface_error"] = deepcopy(surface_error)
    return beams


def _resolve(
    tmp_path: Path,
    beams: dict[str, Any],
    *,
    beam_precision: str | None = None,
) -> Any:
    data = valid_config_mapping(tmp_path, beams=beams)
    if beam_precision is not None:
        # Replace rather than merge: an authored preset beside explicit leaves is
        # itself a semantic contradiction and would mask the case under test.
        data["execution"]["precision"] = {"default": beam_precision}
    return resolve_config(
        data,
        source=ConfigurationSource.for_mapping(
            base_dir=tmp_path,
            invocation_dir=tmp_path,
        ),
    )


def _rows(error: Any) -> list[tuple[str, str]]:
    return [(issue.path, issue.code) for issue in error.issues]


# --- accepted strict parse ----------------------------------------------------


def test_aperture_physics_resolves_blockage_support_legs_and_zernike_modes(
    tmp_path: Path,
) -> None:
    """One parent, both children, and a stable ``(n, m)`` sort."""
    bundle = _resolve(
        tmp_path,
        _analytic_beams(
            aperture_physics=_aperture_physics(
                blockage=_blockage(
                    0.15,
                    [
                        {"position_angle_deg": 90.0, "width_m": 0.25},
                        {"position_angle_deg": 0.0, "width_m": 0.3},
                    ],
                ),
                zernike_surface=_zernike(
                    [
                        {"n": 4, "m": 0, "surface_height_coefficient_m": -0.0002},
                        {"n": 2, "m": -2, "surface_height_coefficient_m": 0.0},
                        {"n": 2, "m": 0, "surface_height_coefficient_m": 0.0005},
                    ]
                ),
            ),
        ),
    )

    aperture = bundle.runtime.beams.aperture_physics
    assert aperture.normalization == APERTURE_NORMALIZATION
    assert aperture.blockage.central_diameter_ratio == 0.15
    assert type(aperture.blockage.support_legs) is tuple
    assert [
        (leg.position_angle_deg, leg.width_m) for leg in aperture.blockage.support_legs
    ] == [(90.0, 0.25), (0.0, 0.3)]
    assert aperture.zernike_surface.convention == ZERNIKE_CONVENTION
    assert type(aperture.zernike_surface.modes) is tuple
    # Resolution sorts modes by ``(n, m)`` for a stable fingerprint without
    # changing the exact mathematical sum.  A zero coefficient beside a
    # non-zero sibling is explicitly permitted.
    assert [
        (mode.n, mode.m, mode.surface_height_coefficient_m)
        for mode in aperture.zernike_surface.modes
    ] == [(2, -2, 0.0), (2, 0, 0.0005), (4, 0, -0.0002)]


@pytest.mark.parametrize(
    "children",
    [
        {"blockage": _blockage(0.2)},
        {"blockage": _blockage(0.2, [{"position_angle_deg": 180.0, "width_m": 0.4}])},
        {"zernike_surface": _zernike()},
    ],
    ids=["blockage_only", "blockage_with_leg", "zernike_only"],
)
def test_one_effective_child_is_enough_for_the_parent_block(
    tmp_path: Path,
    children: dict[str, Any],
) -> None:
    """At least one effective ``blockage`` or ``zernike_surface`` suffices."""
    bundle = _resolve(
        tmp_path,
        _analytic_beams(aperture_physics=_aperture_physics(**children)),
    )

    aperture = bundle.runtime.beams.aperture_physics
    assert aperture.normalization == APERTURE_NORMALIZATION
    assert (aperture.blockage is None) == ("blockage" not in children)
    assert (aperture.zernike_surface is None) == ("zernike_surface" not in children)


def test_ruze_power_diagnostic_declaration_resolves_on_a_supported_pupil(
    tmp_path: Path,
) -> None:
    """The nested diagnostic keeps the coherent term's meaning."""
    bundle = _resolve(
        tmp_path,
        _analytic_beams(
            surface_error={
                "default": {
                    "rms_surface_error_m": 0.001,
                    "error_beam_diagnostic": _diagnostic(),
                },
                "per_antenna": [
                    {
                        "antenna": {"kind": "number", "number": 1},
                        "rms_surface_error_m": 0.002,
                        "error_beam_diagnostic": _diagnostic(0.5),
                    }
                ],
            },
        ),
    )

    surface_error = bundle.runtime.beams.surface_error
    assert surface_error.default.rms_surface_error_m == 0.001
    assert surface_error.default.error_beam_diagnostic.kind == DIAGNOSTIC_KIND
    assert surface_error.default.error_beam_diagnostic.correlation_length_m == 0.25
    assert (
        surface_error.per_antenna[0].error_beam_diagnostic.correlation_length_m == 0.5
    )


def test_absent_stage1_blocks_leave_the_resolved_beam_untouched(
    tmp_path: Path,
) -> None:
    """No absent block changes the resolved configuration."""
    bundle = _resolve(tmp_path, {"mode": "analytic"})

    beams = bundle.runtime.beams
    assert beams.aperture_physics is None
    assert beams.surface_error is None


@pytest.mark.parametrize(
    "model",
    [
        {"kind": "circular_aperture", "taper": {"kind": "gaussian"}},
        {"kind": "circular_aperture", "taper": {"kind": "cosine"}},
        {"kind": "rectangular_aperture", "north_length_m": 12.0, "east_length_m": 10.0},
        {
            "kind": "elliptical_aperture",
            "north_diameter_m": 14.0,
            "east_diameter_m": 12.0,
        },
        {
            "kind": "analytical_illumination",
            "illumination": {"kind": "corrugated_horn", "pattern": "feed"},
            "taper_profile": {"kind": "gaussian"},
        },
        {
            "kind": "numerical_illumination",
            "illumination": {
                "kind": "open_waveguide",
                "form": "geometric_mean_te10_v1",
                "pattern": "aperture",
            },
        },
    ],
    ids=[
        "circular_gaussian",
        "circular_cosine",
        "rectangular",
        "elliptical",
        "analytical_gaussian",
        "numerical",
    ],
)
def test_excluded_pupils_are_untouched_when_both_stage1_features_are_absent(
    tmp_path: Path,
    model: dict[str, Any],
) -> None:
    """No existing beam with both absent is re-resolved or changed."""
    bundle = _resolve(tmp_path, _analytic_beams(model))

    assert bundle.runtime.beams.model.model.kind == model["kind"]
    assert bundle.runtime.beams.aperture_physics is None


# --- schema rejections --------------------------------------------------------

_LEGS = "beams.aperture_physics.blockage.support_legs"
_MODES = "beams.aperture_physics.zernike_surface.modes"


@pytest.mark.parametrize(
    ("beams", "path", "code"),
    [
        pytest.param(
            _analytic_beams(aperture_physics=_aperture_physics(enabled=True)),
            "beams.aperture_physics.enabled",
            "extra_forbidden",
            id="unknown_parent_field",
        ),
        pytest.param(
            _analytic_beams(aperture_physics={"blockage": _blockage()}),
            "beams.aperture_physics.normalization",
            "missing",
            id="missing_normalization",
        ),
        pytest.param(
            _analytic_beams(
                aperture_physics={
                    "normalization": "peak_normalized_v1",
                    "blockage": _blockage(),
                }
            ),
            "beams.aperture_physics.normalization",
            "literal_error",
            id="wrong_normalization_literal",
        ),
        pytest.param(
            _analytic_beams(
                aperture_physics=_aperture_physics(
                    blockage={
                        "central_diameter_ratio": 0.15,
                        "support_legs": [],
                        "n_support_legs": 4,
                    }
                )
            ),
            "beams.aperture_physics.blockage.n_support_legs",
            "extra_forbidden",
            id="unknown_blockage_field",
        ),
        pytest.param(
            _analytic_beams(
                aperture_physics=_aperture_physics(blockage=_blockage("0.15"))
            ),
            "beams.aperture_physics.blockage.central_diameter_ratio",
            "float_type",
            id="blockage_ratio_text",
        ),
        pytest.param(
            _analytic_beams(
                aperture_physics=_aperture_physics(blockage=_blockage(float("nan")))
            ),
            "beams.aperture_physics.blockage.central_diameter_ratio",
            "finite_number",
            id="blockage_ratio_not_finite",
        ),
        pytest.param(
            _analytic_beams(
                aperture_physics=_aperture_physics(
                    blockage=_blockage(
                        0.15, [{"position_angle_deg": 0.0, "width_m": "0.3"}]
                    )
                )
            ),
            f"{_LEGS}[0].width_m",
            "float_type",
            id="leg_width_text",
        ),
        pytest.param(
            _analytic_beams(
                aperture_physics=_aperture_physics(
                    blockage=_blockage(0.15, [{"position_angle_deg": 0.0}])
                )
            ),
            f"{_LEGS}[0].width_m",
            "missing",
            id="leg_width_missing",
        ),
        pytest.param(
            _analytic_beams(
                aperture_physics=_aperture_physics(
                    blockage=_blockage(
                        0.15,
                        [
                            {
                                "position_angle_deg": 0.0,
                                "width_m": 0.3,
                                "n_legs": 4,
                            }
                        ],
                    )
                )
            ),
            f"{_LEGS}[0].n_legs",
            "extra_forbidden",
            id="unknown_leg_field",
        ),
        pytest.param(
            _analytic_beams(
                aperture_physics=_aperture_physics(
                    zernike_surface={"convention": ZERNIKE_CONVENTION}
                )
            ),
            _MODES,
            "missing",
            id="modes_absent",
        ),
        pytest.param(
            _analytic_beams(
                aperture_physics=_aperture_physics(zernike_surface=_zernike([]))
            ),
            _MODES,
            "too_short",
            id="modes_empty",
        ),
        pytest.param(
            _analytic_beams(
                aperture_physics=_aperture_physics(
                    zernike_surface={
                        "convention": ZERNIKE_CONVENTION,
                        "modes": {"2,0": 0.0005},
                    }
                )
            ),
            _MODES,
            "tuple_type",
            id="modes_mapping_shorthand",
        ),
        pytest.param(
            _analytic_beams(
                aperture_physics=_aperture_physics(
                    zernike_surface=_zernike(
                        [{"mode": [2, 0], "surface_height_coefficient_m": 0.0005}]
                    )
                )
            ),
            f"{_MODES}[0].mode",
            "extra_forbidden",
            id="pair_valued_mode_shorthand",
        ),
        pytest.param(
            _analytic_beams(
                aperture_physics=_aperture_physics(
                    zernike_surface=_zernike(
                        [
                            {
                                "n": 2,
                                "m": 0,
                                "surface_height_coefficient_m": 0.0005,
                                "noll": 4,
                            }
                        ]
                    )
                )
            ),
            f"{_MODES}[0].noll",
            "extra_forbidden",
            id="noll_index_is_not_accepted",
        ),
        pytest.param(
            _analytic_beams(
                aperture_physics=_aperture_physics(
                    zernike_surface=_zernike(
                        [{"n": 2, "surface_height_coefficient_m": 0.0005}]
                    )
                )
            ),
            f"{_MODES}[0].m",
            "missing",
            id="mode_missing_m",
        ),
        pytest.param(
            _analytic_beams(
                aperture_physics=_aperture_physics(
                    zernike_surface=_zernike(
                        [{"n": True, "m": 0, "surface_height_coefficient_m": 0.0005}]
                    )
                )
            ),
            f"{_MODES}[0].n",
            "int_type",
            id="mode_index_boolean",
        ),
        pytest.param(
            _analytic_beams(
                aperture_physics=_aperture_physics(
                    zernike_surface=_zernike(
                        [
                            {
                                "n": 2,
                                "m": 0,
                                "surface_height_coefficient_m": float("inf"),
                            }
                        ]
                    )
                )
            ),
            f"{_MODES}[0].surface_height_coefficient_m",
            "finite_number",
            id="mode_coefficient_not_finite",
        ),
        pytest.param(
            _analytic_beams(
                aperture_physics=_aperture_physics(
                    zernike_surface={
                        "convention": "radiosim.real_unit_rms_disk_surface_height.v2",
                        "modes": [
                            {"n": 2, "m": 0, "surface_height_coefficient_m": 0.0005}
                        ],
                    }
                )
            ),
            "beams.aperture_physics.zernike_surface.convention",
            "literal_error",
            id="wrong_zernike_convention",
        ),
        pytest.param(
            _analytic_beams(
                surface_error={
                    "default": {
                        "rms_surface_error_m": 0.001,
                        "error_beam_diagnostic": {
                            "kind": DIAGNOSTIC_KIND,
                            "correlation_length_m": 0.25,
                            "panel_size_m": 1.0,
                        },
                    }
                }
            ),
            f"{DEFAULT_DIAGNOSTIC_PATH}.panel_size_m",
            "extra_forbidden",
            id="unknown_diagnostic_field",
        ),
        pytest.param(
            _analytic_beams(
                surface_error={
                    "default": {
                        "rms_surface_error_m": 0.001,
                        "error_beam_diagnostic": {
                            "kind": "gaussian_error_beam",
                            "correlation_length_m": 0.25,
                        },
                    }
                }
            ),
            f"{DEFAULT_DIAGNOSTIC_PATH}.kind",
            "literal_error",
            id="wrong_diagnostic_kind",
        ),
        pytest.param(
            _analytic_beams(
                surface_error={
                    "default": {
                        "rms_surface_error_m": 0.001,
                        "error_beam_diagnostic": {"kind": DIAGNOSTIC_KIND},
                    }
                }
            ),
            f"{DEFAULT_DIAGNOSTIC_PATH}.correlation_length_m",
            "missing",
            id="missing_correlation_length",
        ),
    ],
)
def test_stage1_input_shape_type_and_unknown_field_failures_are_schema_errors(
    tmp_path: Path,
    beams: dict[str, Any],
    path: str,
    code: str,
) -> None:
    """Strict fields, no booleans as integers, no integers as floats."""
    with pytest.raises(ConfigSchemaError) as error:
        _resolve(tmp_path, beams)

    assert (path, code) in _rows(error.value)


def _float_field_document(field: str, value: Any) -> dict[str, Any]:
    """Build the smallest document that puts ``value`` in one aperture-physics float."""
    if field == "central_diameter_ratio":
        return _analytic_beams(
            aperture_physics=_aperture_physics(blockage=_blockage(value))
        )
    if field == "position_angle_deg":
        return _analytic_beams(
            aperture_physics=_aperture_physics(
                blockage=_blockage(
                    0.15, [{"position_angle_deg": value, "width_m": 0.3}]
                )
            )
        )
    if field == "width_m":
        return _analytic_beams(
            aperture_physics=_aperture_physics(
                blockage=_blockage(
                    0.15, [{"position_angle_deg": 0.0, "width_m": value}]
                )
            )
        )
    if field == "surface_height_coefficient_m":
        return _analytic_beams(
            aperture_physics=_aperture_physics(
                zernike_surface=_zernike(
                    [{"n": 2, "m": 0, "surface_height_coefficient_m": value}]
                )
            )
        )
    if field == "correlation_length_m":
        return _analytic_beams(
            surface_error={
                "default": {
                    "rms_surface_error_m": 0.001,
                    "error_beam_diagnostic": {
                        "kind": DIAGNOSTIC_KIND,
                        "correlation_length_m": value,
                    },
                }
            }
        )
    raise AssertionError(f"unknown aperture-physics float field {field!r}")


#: Every authored aperture-physics float, with the path its issue must carry.
STAGE1_FLOAT_FIELDS: tuple[tuple[str, str], ...] = (
    (
        "central_diameter_ratio",
        "beams.aperture_physics.blockage.central_diameter_ratio",
    ),
    ("position_angle_deg", f"{_LEGS}[0].position_angle_deg"),
    ("width_m", f"{_LEGS}[0].width_m"),
    ("surface_height_coefficient_m", f"{_MODES}[0].surface_height_coefficient_m"),
    ("correlation_length_m", f"{DEFAULT_DIAGNOSTIC_PATH}.correlation_length_m"),
)


@pytest.mark.parametrize(("field", "path"), STAGE1_FLOAT_FIELDS)
@pytest.mark.parametrize(
    "value", [True, False, 1, 0], ids=["true", "false", "one", "zero"]
)
def test_every_stage1_float_field_rejects_bool_and_int_uniformly(
    tmp_path: Path,
    field: str,
    path: str,
    value: bool | int,
) -> None:
    """Integers are not silently accepted as strict floats.

    Strict Pydantic floats silently coerce Python ints (bools, by contrast, are
    already rejected by strict float validation); every aperture-physics float
    field therefore rejects ``bool`` and ``int`` inputs explicitly and
    uniformly, reporting Pydantic's own ``float_type`` issue code through
    ``ConfigSchemaError``.

    Uniformity is the point: a field that happened to reject ``True`` only
    because strict validation already does, while quietly coercing ``0``, would
    satisfy neither the rule nor this test.
    """
    with pytest.raises(ConfigSchemaError) as error:
        _resolve(tmp_path, _float_field_document(field, value))

    assert (path, "float_type") in _rows(error.value)


# --- semantic rejections ------------------------------------------------------


@pytest.mark.parametrize(
    ("beams", "path", "code"),
    [
        pytest.param(
            _analytic_beams(aperture_physics=_aperture_physics()),
            APERTURE_PATH,
            SEMANTIC_CODES["identity_block"],
            id="parent_without_an_effective_child",
        ),
        pytest.param(
            _analytic_beams(
                aperture_physics=_aperture_physics(
                    blockage=_blockage(0.2),
                    zernike_surface=_zernike(
                        [
                            {"n": 2, "m": 0, "surface_height_coefficient_m": 0.0},
                            {"n": 4, "m": 0, "surface_height_coefficient_m": -0.0},
                        ]
                    ),
                )
            ),
            "beams.aperture_physics.zernike_surface",
            SEMANTIC_CODES["zernike_identity"],
            id="all_zero_zernike_coefficients",
        ),
        pytest.param(
            _analytic_beams(
                aperture_physics=_aperture_physics(blockage=_blockage(0.0))
            ),
            "beams.aperture_physics.blockage.central_diameter_ratio",
            SEMANTIC_CODES["blockage_ratio_domain"],
            id="blockage_ratio_zero",
        ),
        pytest.param(
            _analytic_beams(
                aperture_physics=_aperture_physics(blockage=_blockage(1.0))
            ),
            "beams.aperture_physics.blockage.central_diameter_ratio",
            SEMANTIC_CODES["blockage_ratio_domain"],
            id="blockage_ratio_one",
        ),
        pytest.param(
            _analytic_beams(
                aperture_physics=_aperture_physics(blockage=_blockage(1.5))
            ),
            "beams.aperture_physics.blockage.central_diameter_ratio",
            SEMANTIC_CODES["blockage_ratio_domain"],
            id="blockage_ratio_above_one",
        ),
        pytest.param(
            _analytic_beams(
                aperture_physics=_aperture_physics(
                    blockage=_blockage(
                        0.15, [{"position_angle_deg": 0.0, "width_m": 0.0}]
                    )
                )
            ),
            f"{_LEGS}[0].width_m",
            SEMANTIC_CODES["support_leg_width_domain"],
            id="support_leg_width_zero",
        ),
        pytest.param(
            _analytic_beams(
                aperture_physics=_aperture_physics(
                    blockage=_blockage(
                        0.15, [{"position_angle_deg": 0.0, "width_m": -0.3}]
                    )
                )
            ),
            f"{_LEGS}[0].width_m",
            SEMANTIC_CODES["support_leg_width_domain"],
            id="support_leg_width_negative",
        ),
        pytest.param(
            _analytic_beams(
                aperture_physics=_aperture_physics(
                    blockage=_blockage(
                        0.15, [{"position_angle_deg": -180.0, "width_m": 0.3}]
                    )
                )
            ),
            f"{_LEGS}[0].position_angle_deg",
            SEMANTIC_CODES["support_leg_angle_domain"],
            id="support_leg_angle_at_the_open_end",
        ),
        pytest.param(
            _analytic_beams(
                aperture_physics=_aperture_physics(
                    blockage=_blockage(
                        0.15, [{"position_angle_deg": 180.5, "width_m": 0.3}]
                    )
                )
            ),
            f"{_LEGS}[0].position_angle_deg",
            SEMANTIC_CODES["support_leg_angle_domain"],
            id="support_leg_angle_above_the_interval",
        ),
        pytest.param(
            _analytic_beams(
                aperture_physics=_aperture_physics(
                    blockage=_blockage(
                        0.15,
                        [
                            {"position_angle_deg": 45.0, "width_m": 0.3},
                            {"position_angle_deg": 45.0, "width_m": 0.4},
                        ],
                    )
                )
            ),
            f"{_LEGS}[1].position_angle_deg",
            SEMANTIC_CODES["support_leg_duplicate"],
            id="duplicate_resolved_leg_angle",
        ),
        pytest.param(
            _analytic_beams(
                aperture_physics=_aperture_physics(
                    zernike_surface=_zernike(
                        [{"n": 33, "m": 1, "surface_height_coefficient_m": 0.0005}]
                    )
                )
            ),
            f"{_MODES}[0]",
            SEMANTIC_CODES["zernike_mode_domain"],
            id="radial_order_above_thirty_two",
        ),
        pytest.param(
            _analytic_beams(
                aperture_physics=_aperture_physics(
                    zernike_surface=_zernike(
                        [{"n": -2, "m": 0, "surface_height_coefficient_m": 0.0005}]
                    )
                )
            ),
            f"{_MODES}[0]",
            SEMANTIC_CODES["zernike_mode_domain"],
            id="negative_radial_order",
        ),
        pytest.param(
            _analytic_beams(
                aperture_physics=_aperture_physics(
                    zernike_surface=_zernike(
                        [{"n": 2, "m": 3, "surface_height_coefficient_m": 0.0005}]
                    )
                )
            ),
            f"{_MODES}[0]",
            SEMANTIC_CODES["zernike_mode_domain"],
            id="azimuthal_order_exceeds_radial_order",
        ),
        pytest.param(
            _analytic_beams(
                aperture_physics=_aperture_physics(
                    zernike_surface=_zernike(
                        [{"n": 2, "m": 1, "surface_height_coefficient_m": 0.0005}]
                    )
                )
            ),
            f"{_MODES}[0]",
            SEMANTIC_CODES["zernike_mode_domain"],
            id="odd_index_parity",
        ),
        pytest.param(
            _analytic_beams(
                aperture_physics=_aperture_physics(
                    zernike_surface=_zernike(
                        [{"n": 0, "m": 0, "surface_height_coefficient_m": 0.0005}]
                    )
                )
            ),
            f"{_MODES}[0]",
            SEMANTIC_CODES["zernike_mode_reserved"],
            id="piston_is_owned_by_delay",
        ),
        pytest.param(
            _analytic_beams(
                aperture_physics=_aperture_physics(
                    zernike_surface=_zernike(
                        [{"n": 1, "m": -1, "surface_height_coefficient_m": 0.0005}]
                    )
                )
            ),
            f"{_MODES}[0]",
            SEMANTIC_CODES["zernike_mode_reserved"],
            id="tip_is_owned_by_pointing",
        ),
        pytest.param(
            _analytic_beams(
                aperture_physics=_aperture_physics(
                    zernike_surface=_zernike(
                        [{"n": 1, "m": 1, "surface_height_coefficient_m": 0.0005}]
                    )
                )
            ),
            f"{_MODES}[0]",
            SEMANTIC_CODES["zernike_mode_reserved"],
            id="tilt_is_owned_by_pointing",
        ),
        pytest.param(
            _analytic_beams(
                aperture_physics=_aperture_physics(
                    zernike_surface=_zernike(
                        [
                            {"n": 2, "m": 0, "surface_height_coefficient_m": 0.0005},
                            {"n": 2, "m": 0, "surface_height_coefficient_m": -0.0005},
                        ]
                    )
                )
            ),
            f"{_MODES}[1]",
            SEMANTIC_CODES["zernike_mode_duplicate"],
            id="duplicate_index_pair",
        ),
        pytest.param(
            _analytic_beams(
                surface_error={
                    "default": {
                        "rms_surface_error_m": 0.001,
                        "error_beam_diagnostic": _diagnostic(0.0),
                    }
                }
            ),
            f"{DEFAULT_DIAGNOSTIC_PATH}.correlation_length_m",
            SEMANTIC_CODES["correlation_length_domain"],
            id="correlation_length_zero",
        ),
        pytest.param(
            _analytic_beams(
                surface_error={
                    "default": {
                        "rms_surface_error_m": 0.001,
                        "error_beam_diagnostic": _diagnostic(-0.25),
                    }
                }
            ),
            f"{DEFAULT_DIAGNOSTIC_PATH}.correlation_length_m",
            SEMANTIC_CODES["correlation_length_domain"],
            id="correlation_length_negative",
        ),
        pytest.param(
            _analytic_beams(
                surface_error={
                    "default": {
                        "rms_surface_error_m": 0.0,
                        "error_beam_diagnostic": _diagnostic(),
                    },
                    "per_antenna": [
                        {
                            "antenna": {"kind": "number", "number": 1},
                            "rms_surface_error_m": 0.002,
                        }
                    ],
                }
            ),
            DEFAULT_DIAGNOSTIC_PATH,
            SEMANTIC_CODES["missing_surface_error"],
            id="diagnostic_without_a_positive_surface_rms",
        ),
    ],
)
def test_stage1_identity_domain_and_cross_field_failures_are_semantic_errors(
    tmp_path: Path,
    beams: dict[str, Any],
    path: str,
    code: str,
) -> None:
    """The rejection families, one row per case."""
    with pytest.raises(ConfigSemanticError) as error:
        _resolve(tmp_path, beams)

    assert _rows(error.value) == [(path, code)]


# --- unsupported feature rejections -------------------------------------------


@pytest.mark.parametrize(
    ("model", "code", "message"),
    [
        pytest.param(
            {"kind": "circular_aperture", "taper": {"kind": "gaussian"}},
            UNSUPPORTED_PUPIL_APERTURE,
            _unsupported_profile_message(
                APERTURE_FEATURE, "circular_aperture", "gaussian"
            ),
            id="direct_gaussian_has_no_compact_disk_pupil",
        ),
        pytest.param(
            {"kind": "circular_aperture", "taper": {"kind": "cosine"}},
            UNSUPPORTED_PUPIL_APERTURE,
            _unsupported_profile_message(
                APERTURE_FEATURE, "circular_aperture", "cosine"
            ),
            id="direct_cosine_has_no_declared_radial_inverse",
        ),
        pytest.param(
            {
                "kind": "analytical_illumination",
                "illumination": {"kind": "corrugated_horn", "pattern": "feed"},
                "taper_profile": {"kind": "gaussian"},
            },
            UNSUPPORTED_PUPIL_APERTURE,
            _unsupported_profile_message(
                APERTURE_FEATURE, "analytical_illumination", "gaussian"
            ),
            id="derived_gaussian_has_no_compact_disk_pupil",
        ),
        pytest.param(
            {
                "kind": "numerical_illumination",
                "illumination": {
                    "kind": "open_waveguide",
                    "form": "geometric_mean_te10_v1",
                    "pattern": "aperture",
                },
            },
            UNSUPPORTED_PUPIL_APERTURE,
            _unsupported_profile_message(
                APERTURE_FEATURE, "numerical_illumination", None
            ),
            id="numerical_rule_is_not_a_retained_compact_pupil",
        ),
        pytest.param(
            {
                "kind": "rectangular_aperture",
                "north_length_m": 12.0,
                "east_length_m": 10.0,
            },
            UNSUPPORTED_FAMILY_APERTURE,
            _unsupported_family_message(APERTURE_FEATURE, "rectangular_aperture"),
            id="rectangular_family",
        ),
        pytest.param(
            {
                "kind": "elliptical_aperture",
                "north_diameter_m": 14.0,
                "east_diameter_m": 12.0,
            },
            UNSUPPORTED_FAMILY_APERTURE,
            _unsupported_family_message(APERTURE_FEATURE, "elliptical_aperture"),
            id="elliptical_family",
        ),
    ],
)
def test_aperture_physics_rejects_every_excluded_pupil_and_family(
    tmp_path: Path,
    model: dict[str, Any],
    code: str,
    message: str,
) -> None:
    """The exact codes, path, and messages; family precedes profile."""
    with pytest.raises(UnsupportedConfigError) as error:
        _resolve(
            tmp_path,
            _analytic_beams(
                model,
                aperture_physics=_aperture_physics(blockage=_blockage(0.15)),
            ),
        )

    assert _rows(error.value) == [(APERTURE_PATH, code)]
    assert error.value.issues[0].message == message


def test_aperture_physics_on_a_fits_beam_is_rejected_as_a_family(
    tmp_path: Path,
) -> None:
    """A FITS file already contains its aperture physics, so it is rejected."""
    with pytest.raises(UnsupportedConfigError) as error:
        _resolve(
            tmp_path,
            {
                "mode": "shared_fits",
                "beam": {
                    "kind": "fits",
                    "angular_interpolation": "bilinear",
                    "path": str(tmp_path / "beam.fits"),
                },
                "aperture_physics": _aperture_physics(blockage=_blockage(0.15)),
            },
        )

    assert _rows(error.value) == [(APERTURE_PATH, UNSUPPORTED_FAMILY_APERTURE)]
    assert error.value.issues[0].message == _unsupported_family_message(
        APERTURE_FEATURE, "fits"
    )


@pytest.mark.parametrize(
    ("model", "code", "message"),
    [
        pytest.param(
            {"kind": "circular_aperture", "taper": {"kind": "gaussian"}},
            UNSUPPORTED_PUPIL_DIAGNOSTIC,
            _unsupported_profile_message(
                DIAGNOSTIC_FEATURE, "circular_aperture", "gaussian"
            ),
            id="default_gaussian_beam_is_not_an_implicit_taper_change",
        ),
        pytest.param(
            {
                "kind": "rectangular_aperture",
                "north_length_m": 12.0,
                "east_length_m": 10.0,
            },
            UNSUPPORTED_FAMILY_DIAGNOSTIC,
            _unsupported_family_message(DIAGNOSTIC_FEATURE, "rectangular_aperture"),
            id="rectangular_family",
        ),
    ],
)
def test_diagnostic_only_rejections_use_the_authored_diagnostic_path(
    tmp_path: Path,
    model: dict[str, Any],
    code: str,
    message: str,
) -> None:
    """A diagnostic-owned issue uses its exact authored path."""
    with pytest.raises(UnsupportedConfigError) as error:
        _resolve(
            tmp_path,
            _analytic_beams(
                model,
                surface_error={
                    "default": {
                        "rms_surface_error_m": 0.001,
                        "error_beam_diagnostic": _diagnostic(),
                    }
                },
            ),
        )

    assert _rows(error.value) == [(DEFAULT_DIAGNOSTIC_PATH, code)]
    assert error.value.issues[0].message == message


def test_diagnostic_paths_are_visited_default_then_ascending_per_antenna(
    tmp_path: Path,
) -> None:
    """The first rejection recorded is the default, then ascending antennas."""
    with pytest.raises(UnsupportedConfigError) as error:
        _resolve(
            tmp_path,
            _analytic_beams(
                {"kind": "circular_aperture", "taper": {"kind": "gaussian"}},
                surface_error={
                    "default": {
                        "rms_surface_error_m": 0.001,
                        "error_beam_diagnostic": _diagnostic(),
                    },
                    "per_antenna": [
                        {
                            "antenna": {"kind": "number", "number": 1},
                            "rms_surface_error_m": 0.002,
                            "error_beam_diagnostic": _diagnostic(0.4),
                        },
                        {
                            "antenna": {"kind": "number", "number": 0},
                            "rms_surface_error_m": 0.003,
                            "error_beam_diagnostic": _diagnostic(0.5),
                        },
                    ],
                },
            ),
        )

    assert _rows(error.value) == [
        (DEFAULT_DIAGNOSTIC_PATH, UNSUPPORTED_PUPIL_DIAGNOSTIC),
        (
            "beams.surface_error.per_antenna[0].error_beam_diagnostic",
            UNSUPPORTED_PUPIL_DIAGNOSTIC,
        ),
        (
            "beams.surface_error.per_antenna[1].error_beam_diagnostic",
            UNSUPPORTED_PUPIL_DIAGNOSTIC,
        ),
    ]


def test_aperture_validation_runs_first_and_suppresses_the_duplicate_diagnostic(
    tmp_path: Path,
) -> None:
    """If both are present, aperture validation runs first."""
    with pytest.raises(UnsupportedConfigError) as error:
        _resolve(
            tmp_path,
            _analytic_beams(
                {"kind": "circular_aperture", "taper": {"kind": "gaussian"}},
                aperture_physics=_aperture_physics(blockage=_blockage(0.15)),
                surface_error={
                    "default": {
                        "rms_surface_error_m": 0.001,
                        "error_beam_diagnostic": _diagnostic(),
                    }
                },
            ),
        )

    assert _rows(error.value) == [(APERTURE_PATH, UNSUPPORTED_PUPIL_APERTURE)]


def test_extended_precision_diagnostic_is_rejected_with_the_exact_message(
    tmp_path: Path,
) -> None:
    """The diagnostic is narrower than the deterministic transform."""
    with pytest.raises(UnsupportedConfigError) as error:
        _resolve(
            tmp_path,
            _analytic_beams(
                PARABOLIC_CIRCULAR,
                surface_error={
                    "default": {
                        "rms_surface_error_m": 0.001,
                        "error_beam_diagnostic": _diagnostic(),
                    }
                },
            ),
            beam_precision="float128",
        )

    assert _rows(error.value) == [
        (DEFAULT_DIAGNOSTIC_PATH, UNSUPPORTED_PRECISION_DIAGNOSTIC)
    ]
    assert error.value.issues[0].message == UNSUPPORTED_PRECISION_MESSAGE


def test_the_same_beam_without_the_nested_diagnostic_keeps_extended_precision(
    tmp_path: Path,
) -> None:
    """The same beam without the nested diagnostic retains its existing
    extended-precision behavior."""
    bundle = _resolve(
        tmp_path,
        _analytic_beams(
            PARABOLIC_CIRCULAR,
            surface_error={"default": {"rms_surface_error_m": 0.001}},
        ),
        beam_precision="float128",
    )

    assert bundle.runtime.execution.precision.default == "float128"
    assert bundle.runtime.beams.surface_error.default.error_beam_diagnostic is None


# --- the one instrument-stage rejection --------------------------------------
#
# Every other aperture-physics rejection is a document-stage ``ConfigIssue``.
# The leg-wider-than-resolved-diameter rejection is not: document-stage
# validation cannot own this check because per-antenna diameters exist only
# after instrument resolution.  Ownership belongs to ``core/beam/resolution.py``, raising the typed
# ``InvalidBeamGeometryError``.  The two tests below pin both halves of that
# boundary -- the document stage accepting the authored value, and beam-assignment
# resolution rejecting it -- because a check that silently migrated back to the
# document stage would pass a test that only looked at the second half.
#
# ``InvalidBeamGeometryError`` is imported inside each test rather than at module
# scope: today it does not exist, so the intended ``ImportError`` is visible per
# test instead of taking the whole module's collection down with it.

#: The over-wide leg: authored 14 m across, on a resolved 10 m dish.
OVER_WIDE_LEG_ANGLE_DEG = 45.0
OVER_WIDE_LEG_WIDTH_M = 14.0
SMALL_ANTENNA_DIAMETER_M = 10.0
LARGE_ANTENNA_DIAMETER_M = 20.0


def _heterogeneous_layout(data: dict[str, Any]) -> None:
    """Rewrite the fixture layout so the two antennas have unequal diameters.

    A leg wider than one antenna's dish but not the other's is the only way to
    show that the comparison is per assigned antenna rather than array-wide.
    """
    Path(data["instrument"]["source"]["path"]).write_text(
        "Name Number BeamID E N U Diameter\n"
        f"ANT0 0 0 0.0 0.0 0.0 {SMALL_ANTENNA_DIAMETER_M}\n"
        f"ANT1 1 0 14.0 0.0 0.0 {LARGE_ANTENNA_DIAMETER_M}\n",
        encoding="utf-8",
    )


def _resolve_document(tmp_path: Path, data: dict[str, Any]) -> Any:
    return resolve_config(
        data,
        source=ConfigurationSource.for_mapping(
            base_dir=tmp_path,
            invocation_dir=tmp_path,
        ),
    )


def test_invalid_beam_geometry_error_is_an_append_only_beam_assignment_error() -> None:
    """``InvalidBeamGeometryError`` is a new ``BeamAssignmentError``.

    This rejection carries no ``ConfigIssue`` code, which is why it must not be
    a configuration error.
    """
    from radiosim.core.beam import errors as errors_module
    from radiosim.core.beam.errors import InvalidBeamGeometryError

    assert issubclass(InvalidBeamGeometryError, errors_module.BeamAssignmentError)
    assert issubclass(InvalidBeamGeometryError, errors_module.BeamError)
    assert not issubclass(InvalidBeamGeometryError, ConfigResolutionError)
    assert "InvalidBeamGeometryError" in errors_module.__all__
    # Append-only: every pre-existing assignment error is still its own class.
    for existing in (
        "UnknownBeamAntennaError",
        "DuplicateBeamAssignmentError",
        "IncompleteBeamAssignmentError",
        "InconsistentBeamAssignmentError",
    ):
        assert existing in errors_module.__all__
        assert getattr(errors_module, existing) is not InvalidBeamGeometryError


def test_an_over_wide_support_leg_is_rejected_at_beam_assignment_resolution(
    tmp_path: Path,
) -> None:
    """Beam-assignment resolution owns the support-leg width check.

    ``core/beam/resolution.py`` compares each authored ``width_m`` against each
    assigned antenna's resolved aperture diameter and raises the typed
    ``InvalidBeamGeometryError`` whose message names the leg's position angle,
    the antenna, the authored width, and the resolved diameter.
    """
    from radiosim.core.beam.errors import InvalidBeamGeometryError
    from radiosim.core.beam.resolution import resolve_beam_assignments
    from radiosim.core.instrument_resolution import resolve_instrument

    data = valid_config_mapping(
        tmp_path,
        beams=_analytic_beams(
            aperture_physics=_aperture_physics(
                blockage=_blockage(
                    0.15,
                    [
                        {
                            "position_angle_deg": OVER_WIDE_LEG_ANGLE_DEG,
                            "width_m": OVER_WIDE_LEG_WIDTH_M,
                        }
                    ],
                )
            )
        ),
    )
    _heterogeneous_layout(data)

    # First half: the document stage resolves the authored value untouched and
    # raises no ``ConfigIssue`` at all.
    bundle = _resolve_document(tmp_path, data)
    leg = bundle.runtime.beams.aperture_physics.blockage.support_legs[0]
    assert (leg.position_angle_deg, leg.width_m) == (
        OVER_WIDE_LEG_ANGLE_DEG,
        OVER_WIDE_LEG_WIDTH_M,
    )

    # Second half: beam-assignment resolution owns the rejection.
    instrument = resolve_instrument(bundle.runtime.instrument)
    with pytest.raises(InvalidBeamGeometryError) as error:
        resolve_beam_assignments(bundle.runtime.beams, instrument)

    message = str(error.value)
    assert str(OVER_WIDE_LEG_ANGLE_DEG) in message
    assert str(OVER_WIDE_LEG_WIDTH_M) in message
    assert str(SMALL_ANTENNA_DIAMETER_M) in message
    assert "ANT0" in message
    # The comparison is per assigned antenna: the 20 m dish is not offended by a
    # 14 m leg, so it is not the antenna this message names.
    assert str(LARGE_ANTENNA_DIAMETER_M) not in message
    # This rejection carries no ``ConfigIssue`` code.
    assert not hasattr(error.value, "issues")


def test_a_leg_exactly_as_wide_as_the_aperture_is_not_wider_and_resolves(
    tmp_path: Path,
) -> None:
    """A leg *wider than* the resolved diameter is rejected.

    The closed-set boundary matters here as much as it does in the mask: a leg
    exactly as wide as the dish is degenerate but representable, and rejecting it
    would be a stricter rule than the one that was accepted.
    """
    from radiosim.core.beam.errors import InvalidBeamGeometryError
    from radiosim.core.beam.resolution import resolve_beam_assignments
    from radiosim.core.instrument_resolution import resolve_instrument

    data = valid_config_mapping(
        tmp_path,
        beams=_analytic_beams(
            aperture_physics=_aperture_physics(
                blockage=_blockage(
                    0.15,
                    [
                        {
                            "position_angle_deg": OVER_WIDE_LEG_ANGLE_DEG,
                            "width_m": OVER_WIDE_LEG_WIDTH_M,
                        }
                    ],
                )
            )
        ),
    )
    # The shipped layout gives both antennas a 14 m dish, exactly the leg width.
    bundle = _resolve_document(tmp_path, data)
    instrument = resolve_instrument(bundle.runtime.instrument)

    try:
        state = resolve_beam_assignments(bundle.runtime.beams, instrument)
    except InvalidBeamGeometryError as exc:  # pragma: no cover - red assertion
        raise AssertionError(
            "a leg exactly as wide as the resolved aperture is not wider than "
            f"it, so it must resolve: {exc}"
        ) from exc

    assert len(state.assignments) == 2


# ==============================================================================
# The strict ``beams.squint`` document contract
# ==============================================================================
#
# A second optional beam block: a strict default-plus-per-antenna ``squint``
# record set. The taxonomy is the aperture-physics one: authored
# kinds fail as ``ConfigSchemaError`` with Pydantic's own codes, resolved
# identity and value-domain failures as ``ConfigSemanticError`` with the four
# frozen ``beam.squint.*`` codes, and the one unsupported beams-mode
# combination as ``UnsupportedConfigError``.
#
# Three squint rejections are deliberately *not* here: the unknown and
# duplicate per-antenna references, the arcsine frequency preflight, and the
# receptor-basis mismatch. All three belong to beam-assignment resolution or
# beam-system load, because they need resolved instrument, receptor, or
# frequency state, and they are asserted in
# ``tests/unit/test_core/test_sci005_beam_squint.py``.
#
# Every code, path, and message literal below is a frozen contract value.

SQUINT_PATH = "beams.squint"
SQUINT_DEFAULT_PATH = "beams.squint.default"

SQUINT_CONVENTION = "differential_pointing_exact_v1"

#: The four frozen ``ConfigSemanticError`` codes.
SQUINT_IDENTITY = "beam.squint.identity_block"
SQUINT_REFERENCE_FREQUENCY_DOMAIN = "beam.squint.reference_frequency_domain"
SQUINT_OFFSET_DOMAIN = "beam.squint.offset_domain"
SQUINT_MECHANICAL_ANGLE_DOMAIN = "beam.squint.mechanical_angle_domain"

#: The one frozen ``UnsupportedConfigError`` code.
SQUINT_UNSUPPORTED_FAMILY = "beam.squint.unsupported_beam_family"

#: The exact identity message.
SQUINT_IDENTITY_MESSAGE = (
    "A beams.squint block must carry a default record or at least one "
    "per-antenna record."
)


def _squint_reference_frequency_message(value: object) -> str:
    """The exact ``reference_frequency_domain`` message."""
    return (
        "squint reference_frequency_hz must be a positive finite frequency in "
        f"Hz; resolved {value!r}."
    )


def _squint_offset_message(value: object) -> str:
    """The exact ``offset_domain`` message."""
    return (
        "squint per_feed_offset_deg_at_reference must lie in the open interval "
        f"(0, 90); resolved {value!r}."
    )


def _squint_mechanical_angle_message(value: object) -> str:
    """The exact ``mechanical_angle_domain`` message."""
    return (
        "squint mechanical_feed_position_angle_deg must lie in (-180, 180]; "
        f"resolved {value!r}."
    )


def _squint_unsupported_family_message(mode: str) -> str:
    """The exact unsupported-beams-mode message."""
    return (
        "Beam squint supports only the analytic beams mode; resolved "
        f"beams mode is {mode!r}."
    )


#: The reference record: five fields, all authored, every value in domain.
SQUINT_REFERENCE_FREQUENCY_HZ = 1.5e8
SQUINT_OFFSET_DEG = 2.0
SQUINT_MECHANICAL_ANGLE_DEG = 35.0


def _squint_record(**changes: Any) -> dict[str, Any]:
    """One complete squint record, all five fields authored."""
    record: dict[str, Any] = {
        "convention": SQUINT_CONVENTION,
        "reference_frequency_hz": SQUINT_REFERENCE_FREQUENCY_HZ,
        "per_feed_offset_deg_at_reference": SQUINT_OFFSET_DEG,
        "mechanical_feed_position_angle_deg": SQUINT_MECHANICAL_ANGLE_DEG,
        "positive_native_feed": "x",
    }
    record.update(changes)
    return record


def _squint_per_antenna(number: int, **changes: Any) -> dict[str, Any]:
    """One per-antenna record: ``antenna`` plus one complete squint record."""
    return {
        "antenna": {"kind": "number", "number": number},
        **_squint_record(**changes),
    }


def _squint_beams(
    *,
    default: dict[str, Any] | None = None,
    per_antenna: list[dict[str, Any]] | None = None,
    model: dict[str, Any] | None = None,
) -> dict[str, Any]:
    block: dict[str, Any] = {}
    if default is not None:
        block["default"] = default
    if per_antenna is not None:
        block["per_antenna"] = per_antenna
    beams = _analytic_beams(model)
    beams["squint"] = block
    return beams


def _default_squint_beams(**changes: Any) -> dict[str, Any]:
    return _squint_beams(default=_squint_record(**changes))


def _squint_block_document(block: dict[str, Any]) -> dict[str, Any]:
    """An analytic document carrying this exact ``beams.squint`` mapping."""
    beams = _analytic_beams()
    beams["squint"] = deepcopy(block)
    return beams


def _fits_beams(mode: str, tmp_path: Path) -> dict[str, Any]:
    """One document per non-analytic beams mode, for the family rejection."""
    if mode == "shared_fits":
        return {
            "mode": "shared_fits",
            "beam": {
                "kind": "fits",
                "angular_interpolation": "bilinear",
                "path": str(tmp_path / "beam.fits"),
            },
        }
    if mode == "per_antenna_fits":
        return {
            "mode": "per_antenna_fits",
            "assignments": [
                {
                    "antenna": {"kind": "number", "number": number},
                    "beam": {
                        "kind": "fits",
                        "angular_interpolation": "bilinear",
                        "path": str(tmp_path / "beam.fits"),
                    },
                }
                for number in (0, 1)
            ],
        }
    if mode == "mixed":
        return {
            "mode": "mixed",
            "analytic_model": deepcopy(UNIFORM_CIRCULAR),
            "assignments": [
                {
                    "antenna": {"kind": "number", "number": number},
                    "beam": {"kind": "analytic"},
                }
                for number in (0, 1)
            ],
        }
    raise AssertionError(f"unknown beams mode {mode!r}")  # pragma: no cover


# --- squint accepted strict parse --------------------------------------------


def test_squint_resolves_a_default_and_ascending_per_antenna_records(
    tmp_path: Path,
) -> None:
    """Exactly two fields, ``default`` and ``per_antenna``.

    "A per-antenna record carries exactly ``antenna`` -- an exact antenna
    number or name reference, following the accepted ``beams.pointing``
    reference forms -- plus one complete squint record's five fields."
    """
    bundle = _resolve(
        tmp_path,
        _squint_beams(
            default=_squint_record(),
            per_antenna=[
                _squint_per_antenna(
                    1,
                    reference_frequency_hz=2.0e8,
                    per_feed_offset_deg_at_reference=3.5,
                    mechanical_feed_position_angle_deg=180.0,
                    positive_native_feed="y",
                )
            ],
        ),
    )

    squint = bundle.runtime.beams.squint
    assert squint.default.convention == SQUINT_CONVENTION
    assert squint.default.reference_frequency_hz == SQUINT_REFERENCE_FREQUENCY_HZ
    assert squint.default.per_feed_offset_deg_at_reference == SQUINT_OFFSET_DEG
    assert (
        squint.default.mechanical_feed_position_angle_deg == SQUINT_MECHANICAL_ANGLE_DEG
    )
    assert squint.default.positive_native_feed == "x"
    for value in (
        squint.default.reference_frequency_hz,
        squint.default.per_feed_offset_deg_at_reference,
        squint.default.mechanical_feed_position_angle_deg,
    ):
        assert type(value) is float

    assert type(squint.per_antenna) is tuple
    assert len(squint.per_antenna) == 1
    entry = squint.per_antenna[0]
    assert entry.reference_frequency_hz == 2.0e8
    assert entry.per_feed_offset_deg_at_reference == 3.5
    # ``180.0`` is inside the canonical half-open interval and is kept as
    # authored: the value is never wrapped.
    assert entry.mechanical_feed_position_angle_deg == 180.0
    assert entry.positive_native_feed == "y"


@pytest.mark.parametrize(
    "block",
    [
        pytest.param({"default": _squint_record()}, id="default_only"),
        pytest.param(
            {"per_antenna": [_squint_per_antenna(0)]},
            id="per_antenna_only",
        ),
    ],
)
def test_either_half_of_the_squint_block_alone_is_a_real_effect(
    tmp_path: Path,
    block: dict[str, Any],
) -> None:
    """An array in which some antennas must not squint while others do is
    authored with no ``default`` and one record per squinting antenna."""
    beams = _analytic_beams()
    beams["squint"] = deepcopy(block)
    bundle = _resolve(tmp_path, beams)

    squint = bundle.runtime.beams.squint
    assert (squint.default is None) == ("default" not in block)
    assert len(squint.per_antenna) == len(block.get("per_antenna", ()))


def test_an_absent_squint_block_leaves_the_resolved_document_untouched(
    tmp_path: Path,
) -> None:
    """No absent or disabled beam block changes the resolved configuration.

    Pinned as an equality form rather than a literal: two resolutions of the
    same squint-free document must produce byte-identical resolved runtime
    JSON, and the document must carry no squint state.
    """
    first = _resolve(tmp_path, _analytic_beams())
    second = _resolve(tmp_path, _analytic_beams())

    assert getattr(first.runtime.beams, "squint", None) is None
    assert getattr(second.runtime.beams, "squint", None) is None
    assert first.runtime.to_json_safe() == second.runtime.to_json_safe()


# --- squint schema rejections -------------------------------------------------

_SQUINT_PER_ANTENNA_0 = "beams.squint.per_antenna[0]"


@pytest.mark.parametrize(
    ("beams", "path", "code"),
    [
        pytest.param(
            _squint_block_document({"default": _squint_record(), "enabled": True}),
            "beams.squint.enabled",
            "extra_forbidden",
            id="unknown_block_field",
        ),
        pytest.param(
            _default_squint_beams(convention_version="v1"),
            "beams.squint.default.convention_version",
            "extra_forbidden",
            id="unknown_record_field",
        ),
        pytest.param(
            _squint_beams(per_antenna=[_squint_per_antenna(0, suppressed=True)]),
            f"{_SQUINT_PER_ANTENNA_0}.suppressed",
            "extra_forbidden",
            id="no_per_antenna_suppression_form",
        ),
        pytest.param(
            _squint_beams(per_antenna=[{"antenna": {"kind": "number", "number": 0}}]),
            f"{_SQUINT_PER_ANTENNA_0}.convention",
            "missing",
            id="per_antenna_record_is_not_optional",
        ),
        pytest.param(
            _squint_beams(
                default={
                    key: value
                    for key, value in _squint_record().items()
                    if key != "positive_native_feed"
                }
            ),
            "beams.squint.default.positive_native_feed",
            "missing",
            id="missing_positive_native_feed",
        ),
        pytest.param(
            _default_squint_beams(convention="cotton_uson_small_angle_v1"),
            "beams.squint.default.convention",
            "literal_error",
            id="wrong_convention_literal",
        ),
        pytest.param(
            _default_squint_beams(positive_native_feed="X"),
            "beams.squint.default.positive_native_feed",
            "literal_error",
            id="wrong_feed_literal_case",
        ),
        pytest.param(
            _default_squint_beams(positive_native_feed="q"),
            "beams.squint.default.positive_native_feed",
            "literal_error",
            id="unknown_feed_literal",
        ),
        pytest.param(
            _default_squint_beams(reference_frequency_hz="1.5e8"),
            "beams.squint.default.reference_frequency_hz",
            "float_type",
            id="string_reference_frequency",
        ),
        pytest.param(
            _default_squint_beams(per_feed_offset_deg_at_reference=float("inf")),
            "beams.squint.default.per_feed_offset_deg_at_reference",
            "finite_number",
            id="non_finite_offset",
        ),
        pytest.param(
            _default_squint_beams(mechanical_feed_position_angle_deg=float("nan")),
            "beams.squint.default.mechanical_feed_position_angle_deg",
            "finite_number",
            id="nan_mechanical_angle",
        ),
        pytest.param(
            _squint_beams(
                default=_squint_record(), per_antenna={"0": _squint_record()}
            ),
            "beams.squint.per_antenna",
            "tuple_type",
            id="per_antenna_is_a_sequence",
        ),
        pytest.param(
            _squint_beams(per_antenna=[{**_squint_per_antenna(0), "antenna": 0}]),
            f"{_SQUINT_PER_ANTENNA_0}.antenna",
            "model_attributes_type",
            id="antenna_reference_must_be_tagged",
        ),
    ],
)
def test_squint_shape_type_and_unknown_field_failures_are_schema_errors(
    tmp_path: Path,
    beams: dict[str, Any],
    path: str,
    code: str,
) -> None:
    """Unknown fields, wrong kinds, and missing required fields fail as
    ``ConfigSchemaError`` with Pydantic's own issue codes."""
    with pytest.raises(ConfigSchemaError) as error:
        _resolve(tmp_path, beams)

    assert (path, code) in _rows(error.value)


SQUINT_FLOAT_FIELDS = (
    "reference_frequency_hz",
    "per_feed_offset_deg_at_reference",
    "mechanical_feed_position_angle_deg",
)


@pytest.mark.parametrize("field", SQUINT_FLOAT_FIELDS)
@pytest.mark.parametrize(
    "value", [True, False, 1, 0], ids=["true", "false", "one", "zero"]
)
@pytest.mark.parametrize("scope", ["default", "per_antenna"])
def test_every_squint_float_field_rejects_bool_and_int_uniformly(
    tmp_path: Path,
    field: str,
    value: bool | int,
    scope: str,
) -> None:
    """The three floats are exact finite Python floats that reject ``bool``
    and ``int`` through Pydantic's own ``float_type`` issue code.

    Uniformity across both authoring scopes is the point: a ``default`` that
    rejected ``0`` while the per-antenna record coerced it would satisfy
    satisfy neither the strict-float rule nor this test.
    """
    if scope == "default":
        beams = _default_squint_beams(**{field: value})
        path = f"beams.squint.default.{field}"
    else:
        beams = _squint_beams(per_antenna=[_squint_per_antenna(0, **{field: value})])
        path = f"{_SQUINT_PER_ANTENNA_0}.{field}"

    with pytest.raises(ConfigSchemaError) as error:
        _resolve(tmp_path, beams)

    assert (path, "float_type") in _rows(error.value)


# --- squint semantic rejections ----------------------------------------------


@pytest.mark.parametrize(
    "block",
    [
        pytest.param({}, id="empty_block"),
        pytest.param({"per_antenna": []}, id="empty_per_antenna"),
        pytest.param({"default": None, "per_antenna": []}, id="explicit_nulls"),
    ],
)
def test_a_squint_block_with_no_record_is_an_exact_identity_and_is_rejected(
    tmp_path: Path,
    block: dict[str, Any],
) -> None:
    """An explicitly present block with no ``default`` and an empty
    ``per_antenna`` is an exact identity and is rejected, because every
    explicitly present block must resolve to a real effect.
    """
    beams = _analytic_beams()
    beams["squint"] = deepcopy(block)

    with pytest.raises(ConfigSemanticError) as error:
        _resolve(tmp_path, beams)

    assert _rows(error.value) == [(SQUINT_PATH, SQUINT_IDENTITY)]
    assert error.value.issues[0].message == SQUINT_IDENTITY_MESSAGE


@pytest.mark.parametrize(
    ("field", "value", "code", "message_for"),
    [
        pytest.param(
            "reference_frequency_hz",
            0.0,
            SQUINT_REFERENCE_FREQUENCY_DOMAIN,
            _squint_reference_frequency_message,
            id="zero_reference_frequency",
        ),
        pytest.param(
            "reference_frequency_hz",
            -1.5e8,
            SQUINT_REFERENCE_FREQUENCY_DOMAIN,
            _squint_reference_frequency_message,
            id="negative_reference_frequency",
        ),
        pytest.param(
            "per_feed_offset_deg_at_reference",
            0.0,
            SQUINT_OFFSET_DOMAIN,
            _squint_offset_message,
            id="zero_offset_is_the_identity_endpoint",
        ),
        pytest.param(
            "per_feed_offset_deg_at_reference",
            90.0,
            SQUINT_OFFSET_DOMAIN,
            _squint_offset_message,
            id="ninety_degree_offset_is_excluded",
        ),
        pytest.param(
            "per_feed_offset_deg_at_reference",
            -3.0,
            SQUINT_OFFSET_DOMAIN,
            _squint_offset_message,
            id="negative_offset",
        ),
        pytest.param(
            "mechanical_feed_position_angle_deg",
            -180.0,
            SQUINT_MECHANICAL_ANGLE_DOMAIN,
            _squint_mechanical_angle_message,
            id="minus_180_is_outside_the_half_open_interval",
        ),
        pytest.param(
            "mechanical_feed_position_angle_deg",
            180.5,
            SQUINT_MECHANICAL_ANGLE_DOMAIN,
            _squint_mechanical_angle_message,
            id="just_past_180",
        ),
        pytest.param(
            "mechanical_feed_position_angle_deg",
            360.0,
            SQUINT_MECHANICAL_ANGLE_DOMAIN,
            _squint_mechanical_angle_message,
            id="an_unwrapped_full_turn_is_not_wrapped_for_the_author",
        ),
    ],
)
@pytest.mark.parametrize("scope", ["default", "per_antenna"])
def test_squint_value_domain_failures_carry_the_frozen_code_path_and_message(
    tmp_path: Path,
    field: str,
    value: float,
    code: str,
    message_for: Any,
    scope: str,
) -> None:
    """The three frozen value-domain rows, in both authoring scopes.

    The per-antenna path form is frozen as
    ``beams.squint.per_antenna[i].<field>`` with the zero-based authored index
    ``i``, so index 1 is used below to show the index is the authored position
    and not a constant.
    """
    if scope == "default":
        beams = _default_squint_beams(**{field: value})
        path = f"beams.squint.default.{field}"
    else:
        beams = _squint_beams(
            per_antenna=[
                _squint_per_antenna(0),
                _squint_per_antenna(1, **{field: value}),
            ]
        )
        path = f"beams.squint.per_antenna[1].{field}"

    with pytest.raises(ConfigSemanticError) as error:
        _resolve(tmp_path, beams)

    assert _rows(error.value) == [(path, code)]
    assert error.value.issues[0].message == message_for(value)


@pytest.mark.parametrize(
    ("convention", "feed", "expected"),
    [
        pytest.param(
            "cotton_uson_exact_v1",
            "x",
            "differential_pointing_exact_v1",
            id="uson_cotton_on_linear_x",
        ),
        pytest.param(
            "cotton_uson_exact_v1",
            "y",
            "differential_pointing_exact_v1",
            id="uson_cotton_on_linear_y",
        ),
        pytest.param(
            "differential_pointing_exact_v1",
            "r",
            "cotton_uson_exact_v1",
            id="differential_pointing_on_circular_r",
        ),
        pytest.param(
            "differential_pointing_exact_v1",
            "l",
            "cotton_uson_exact_v1",
            id="differential_pointing_on_circular_l",
        ),
    ],
)
def test_the_squint_convention_must_name_the_feed_pairs_effect(
    tmp_path: Path, convention: str, feed: str, expected: str
) -> None:
    """D18: ``cotton_uson_exact_v1`` is accepted only with circular feeds.

    Linear X/Y feeds squint under ``differential_pointing_exact_v1`` (the X
    and Y beams pointed apart: Stokes I into Q, no V), so a record's label
    states which effect it models.
    """
    beams = _default_squint_beams(convention=convention, positive_native_feed=feed)
    with pytest.raises(ConfigSemanticError) as error:
        _resolve(tmp_path, beams)
    assert _rows(error.value) == [
        ("beams.squint.default.convention", "beam.squint.convention_feed")
    ]
    assert expected in error.value.issues[0].message


@pytest.mark.parametrize(
    ("convention", "feed"),
    [
        ("cotton_uson_exact_v1", "r"),
        ("cotton_uson_exact_v1", "l"),
        ("differential_pointing_exact_v1", "x"),
        ("differential_pointing_exact_v1", "y"),
    ],
)
def test_each_feed_pair_resolves_under_its_own_convention(
    tmp_path: Path, convention: str, feed: str
) -> None:
    bundle = _resolve(
        tmp_path,
        _default_squint_beams(convention=convention, positive_native_feed=feed),
    )
    assert bundle.runtime.beams.squint.default.convention == convention


@pytest.mark.parametrize(
    "mechanical_feed_position_angle_deg",
    [-179.999, 0.0, 179.999, 180.0],
    ids=["just_inside_lower", "zero", "just_inside_upper", "exactly_180"],
)
def test_the_canonical_mechanical_angle_interval_is_half_open_and_accepted(
    tmp_path: Path,
    mechanical_feed_position_angle_deg: float,
) -> None:
    """The angle is "resolved into ``(-180, 180]``".

    The closed upper endpoint matters as much as the open lower one: rejecting
    exactly ``180`` would be a stricter rule than the one that was accepted,
    and accepting exactly ``-180`` would make two authored values name the same
    physical ray.
    """
    bundle = _resolve(
        tmp_path,
        _default_squint_beams(
            mechanical_feed_position_angle_deg=mechanical_feed_position_angle_deg
        ),
    )

    assert (
        bundle.runtime.beams.squint.default.mechanical_feed_position_angle_deg
        == mechanical_feed_position_angle_deg
    )


# --- squint unsupported beams-mode rejection ----------------------------------


@pytest.mark.parametrize("mode", ["shared_fits", "per_antenna_fits", "mixed"])
def test_squint_on_a_non_analytic_beams_mode_is_an_unsupported_family(
    tmp_path: Path,
    mode: str,
) -> None:
    """``beams.squint`` is accepted only when the resolved beams mode is
    ``analytic``.

    A measured file's pattern may already contain the physical feed
    displacement, and the scalar accepted subset provides no metadata by which
    RadioSim could prove it does not. ``mixed`` is rejected even when every
    authored assignment happens to be analytic, because the rejection is on the
    resolved *mode*.
    """
    beams = _fits_beams(mode, tmp_path)
    beams["squint"] = {"default": _squint_record()}

    with pytest.raises(UnsupportedConfigError) as error:
        _resolve(tmp_path, beams)

    squint_rows = [row for row in _rows(error.value) if row[0] == SQUINT_PATH]
    assert squint_rows == [(SQUINT_PATH, SQUINT_UNSUPPORTED_FAMILY)]
    issue = next(item for item in error.value.issues if item.path == SQUINT_PATH)
    assert issue.message == _squint_unsupported_family_message(mode)


def test_the_family_rejection_precedes_no_antenna_reference_matching(
    tmp_path: Path,
) -> None:
    """A non-analytic document is rejected at the document
    stage with no antenna-reference matching".

    The per-antenna record below names an antenna the shipped fixture does not
    have. If the family rejection ran after reference matching, this document
    would fail with ``UnknownBeamAntennaError`` from beam-assignment resolution
    instead.
    """
    beams = _fits_beams("shared_fits", tmp_path)
    beams["squint"] = {"per_antenna": [_squint_per_antenna(7)]}

    with pytest.raises(UnsupportedConfigError) as error:
        _resolve(tmp_path, beams)

    assert (SQUINT_PATH, SQUINT_UNSUPPORTED_FAMILY) in _rows(error.value)


# --- squint check ordering ----------------------------------------------------


def test_stage1_aperture_checks_precede_every_stage2_squint_check(
    tmp_path: Path,
) -> None:
    """Squint document checks run after every aperture and diagnostic check."""
    beams = _analytic_beams(
        aperture_physics=_aperture_physics(blockage=_blockage(1.5)),
    )
    beams["squint"] = {"default": _squint_record(per_feed_offset_deg_at_reference=0.0)}

    with pytest.raises(ConfigSemanticError) as error:
        _resolve(tmp_path, beams)

    assert _rows(error.value) == [
        (
            "beams.aperture_physics.blockage.central_diameter_ratio",
            SEMANTIC_CODES["blockage_ratio_domain"],
        ),
        (
            "beams.squint.default.per_feed_offset_deg_at_reference",
            SQUINT_OFFSET_DOMAIN,
        ),
    ]


def test_the_public_collector_presents_the_aperture_squint_pair_in_order(
    tmp_path: Path,
) -> None:
    """The traversal rule, on its one public witness.

    The public collector and the raised error both present issues in the
    accepted sorted order, so the aperture-before-squint traversal is publicly
    observable only through a path pair that sorting preserves -- the
    aperture-physics/squint pair, whose paths sort in traversal order; the
    squint/surface-error pair sorts against its traversal order and is not a
    witness.

    The sibling above reads the same pair off the raised
    ``ConfigSemanticError``; this one reads it off ``collect_semantic_issues``,
    the other of the two surfaces the rule names. The lexicographic facts that
    make one pair a witness and the other not are asserted directly, so a
    future reader does not have to rediscover why the witness is this pair.
    """
    from radiosim.io.config import RadioSimConfig, collect_semantic_issues

    aperture_path = "beams.aperture_physics.blockage.central_diameter_ratio"
    squint_path = "beams.squint.default.reference_frequency_hz"
    # Why this pair and not the other: the sort key is ``(stage, path, code)``.
    assert aperture_path < squint_path
    assert "beams.squint" < "beams.surface_error"

    beams = _analytic_beams(
        aperture_physics=_aperture_physics(blockage=_blockage(1.5)),
    )
    beams["squint"] = {"default": _squint_record(reference_frequency_hz=0.0)}
    data = valid_config_mapping(tmp_path, beams=beams)

    issues = collect_semantic_issues(RadioSimConfig.model_validate(data))

    assert [(issue.path, issue.code) for issue in issues] == [
        (aperture_path, SEMANTIC_CODES["blockage_ratio_domain"]),
        (squint_path, SQUINT_REFERENCE_FREQUENCY_DOMAIN),
    ]


def test_squint_value_domain_checks_visit_the_default_then_ascending_indices(
    tmp_path: Path,
) -> None:
    """Value-domain checks visit the ``default`` record and then ascending
    ``per_antenna`` indices."""
    beams = _squint_beams(
        default=_squint_record(reference_frequency_hz=0.0),
        per_antenna=[
            _squint_per_antenna(0, per_feed_offset_deg_at_reference=0.0),
            _squint_per_antenna(1, mechanical_feed_position_angle_deg=-180.0),
        ],
    )

    with pytest.raises(ConfigSemanticError) as error:
        _resolve(tmp_path, beams)

    assert _rows(error.value) == [
        (
            "beams.squint.default.reference_frequency_hz",
            SQUINT_REFERENCE_FREQUENCY_DOMAIN,
        ),
        (
            "beams.squint.per_antenna[0].per_feed_offset_deg_at_reference",
            SQUINT_OFFSET_DOMAIN,
        ),
        (
            "beams.squint.per_antenna[1].mechanical_feed_position_angle_deg",
            SQUINT_MECHANICAL_ANGLE_DOMAIN,
        ),
    ]


def test_the_unsupported_family_check_runs_after_the_value_domain_checks(
    tmp_path: Path,
) -> None:
    """The unsupported-family check runs last.

    Both fire on the same document, so a family rejection that short-circuited
    the value-domain pass would drop the semantic row entirely -- and the
    document would raise ``UnsupportedConfigError`` rather than
    ``ConfigSemanticError``.
    """
    beams = _fits_beams("shared_fits", tmp_path)
    beams["squint"] = {"default": _squint_record(per_feed_offset_deg_at_reference=95.0)}

    with pytest.raises(ConfigSemanticError) as error:
        _resolve(tmp_path, beams)

    rows = _rows(error.value)
    assert (
        "beams.squint.default.per_feed_offset_deg_at_reference",
        SQUINT_OFFSET_DOMAIN,
    ) in rows
    assert (SQUINT_PATH, SQUINT_UNSUPPORTED_FAMILY) in rows
    # ``semantic`` sorts before ``unsupported``, so "last" is observable here.
    assert rows.index(
        ("beams.squint.default.per_feed_offset_deg_at_reference", SQUINT_OFFSET_DOMAIN)
    ) < rows.index((SQUINT_PATH, SQUINT_UNSUPPORTED_FAMILY))


# --- squint field allowlist ---------------------------------------------------


def test_squint_is_registered_in_the_beam_field_allowlist() -> None:
    """The override field allowlist has entries ``beams.squint`` and
    ``beams.squint.default``.

    The only allowlist in the codebase carrying entries of that exact shape is
    ``radiosim.io.config._KNOWN_FIELDS_BY_PARENT``, which already holds
    ``beams.pointing`` and ``beams.pointing.default`` -- the block
    ``beams.squint`` follows. (``SimulationOverrides`` itself
    carries no ``beams`` field at all, for ``pointing`` or anything else; see
    the module-level note in ``test_sci005_beam_squint.py``.)

    The parent ``"beams"`` tuple entry is asserted with them because that is
    where the unknown-field guidance finds a mistyped child, and because both
    ``pointing`` and ``surface_error`` are registered there.

    The two entries are asserted against the field lists directly rather than
    against a model's ``model_fields``: the field names are the contract, not
    the Pydantic class names, and a test that named the classes would pin a
    spelling that is not part of it.
    """
    from radiosim.io.config import _KNOWN_FIELDS_BY_PARENT

    assert "squint" in _KNOWN_FIELDS_BY_PARENT["beams"]
    assert set(_KNOWN_FIELDS_BY_PARENT["beams.squint"]) == {"default", "per_antenna"}
    assert set(_KNOWN_FIELDS_BY_PARENT["beams.squint.default"]) == {
        "convention",
        "reference_frequency_hz",
        "per_feed_offset_deg_at_reference",
        "mechanical_feed_position_angle_deg",
        "positive_native_feed",
    }


# ==============================================================================
# The strict full-efield activation literal
# ==============================================================================
#
# The whole mode is selected with exactly one authored literal on the FITS
# source block: ``FITSBeamSourceConfig.normalization`` widens from
# ``Literal["peak"]`` to ``Literal["peak", "uvbeam_peak_common_v1"]``, keeping
# its ``"peak"`` default, and no other field is added anywhere in ``beams:``.
# The literal is therefore authorable in exactly the three places a FITS source
# already is -- ``beams.beam`` in ``shared_fits``,
# ``beams.assignments[i].beam`` in ``per_antenna_fits``, and
# ``beams.assignments[i].beam`` whose ``kind`` is ``fits`` in ``mixed`` -- and
# nowhere else.
#
# Four document-stage rejections apply, none of which introduces a
# ``beam.efield.*`` issue code, because strict parsing already owns every one of
# them:
#
#   * an unknown literal is a ``ConfigSchemaError`` carrying Pydantic's own
#     ``literal_error`` at that source's ``normalization`` path;
#   * the field attached to any block that has none is a ``ConfigSchemaError``
#     carrying Pydantic's own ``extra_forbidden``;
#   * the pair with ``beams.squint`` is owned entirely by the squint check and
#     is re-witnessed, not re-coded; and
#   * ``beams.aperture_physics`` against a FITS source stays the unsupported
#     family rejection under the unchanged aperture-first ordering.
#
# The first two are pinned by code and path rather than by rendered bytes,
# because widening the literal necessarily changes Pydantic's own rendered
# ``literal_error`` message.

EFIELD_NORMALIZATION = "uvbeam_peak_common_v1"
SCALAR_NORMALIZATION = "peak"

#: Pydantic's own two issue codes, kept rather than inventing a ``beam.efield.*`` namespace for a condition strict parsing
#: already rejects.
LITERAL_ERROR = "literal_error"
EXTRA_FORBIDDEN = "extra_forbidden"


def _efield_transport(tmp_path: Path) -> Path:
    """Write one real BeamFITS transport for the document-stage cases.

    Document resolution never opens the file -- it only requires the resolved
    path to exist and be a regular file -- so the accepted scalar fixture is
    enough here, and the full-efield *load* contract is exercised in
    ``tests/unit/test_core/test_sci005_full_efield.py``.
    """
    from tests.fixtures.beamfits import write_scalar_efield_beamfits

    tmp_path.mkdir(parents=True, exist_ok=True)
    return write_scalar_efield_beamfits(tmp_path).path


def _fits_source(path: Path, normalization: str | None) -> dict[str, Any]:
    source: dict[str, Any] = {
        "kind": "fits",
        "angular_interpolation": "bilinear",
        "path": str(path),
    }
    if normalization is not None:
        source["normalization"] = normalization
    return source


def _fits_beams_at(
    mode: str,
    path: Path,
    normalization: str | None = EFIELD_NORMALIZATION,
) -> dict[str, Any]:
    """One document per authorable FITS-source position."""
    if mode == "shared_fits":
        return {"mode": "shared_fits", "beam": _fits_source(path, normalization)}
    if mode == "per_antenna_fits":
        return {
            "mode": "per_antenna_fits",
            "assignments": [
                {
                    "antenna": {"kind": "number", "number": number},
                    "beam": _fits_source(path, normalization),
                }
                for number in (0, 1)
            ],
        }
    if mode == "mixed":
        return {
            "mode": "mixed",
            "analytic_model": deepcopy(UNIFORM_CIRCULAR),
            "assignments": [
                {
                    "antenna": {"kind": "number", "number": 0},
                    "beam": _fits_source(path, normalization),
                },
                {
                    "antenna": {"kind": "number", "number": 1},
                    "beam": {"kind": "analytic"},
                },
            ],
        }
    raise AssertionError(f"unknown beams mode {mode!r}")  # pragma: no cover


def _resolved_fits_definitions(bundle: Any) -> list[Any]:
    """Return every resolved FITS leaf of one resolved beams input.

    ``shared_fits`` carries a single ``beam`` leaf while the two assignment
    modes carry a tuple, so both shapes are read here rather than assuming one.
    """
    beams = bundle.runtime.beams
    if beams.mode == "shared_fits":
        return [beams.beam]
    return [
        assignment.beam
        for assignment in beams.assignments
        if getattr(assignment.beam, "kind", None) == "fits"
    ]


@pytest.mark.parametrize(
    "mode",
    ["shared_fits", "per_antenna_fits", "mixed"],
)
def test_the_full_efield_literal_is_accepted_in_each_authorable_place(
    tmp_path: Path,
    mode: str,
) -> None:
    """The exact three authorable positions, and nowhere else."""
    transport = _efield_transport(tmp_path)

    bundle = _resolve(tmp_path, _fits_beams_at(mode, transport))

    definitions = _resolved_fits_definitions(bundle)
    assert definitions
    for definition in definitions:
        assert definition.normalization == EFIELD_NORMALIZATION


def test_the_full_efield_literal_changes_the_resolved_definition_fingerprint(
    tmp_path: Path,
) -> None:
    """The resolved leaf's ``definition_fingerprint`` payload binds
    ``normalization``, so the two literals never share a loaded handler and a
    ``peak`` document's every fingerprint stays byte-identical."""
    transport = _efield_transport(tmp_path)

    scalar = _resolve(
        tmp_path,
        _fits_beams_at("shared_fits", transport, SCALAR_NORMALIZATION),
    )
    efield = _resolve(
        tmp_path,
        _fits_beams_at("shared_fits", transport, EFIELD_NORMALIZATION),
    )

    scalar_definition = _resolved_fits_definitions(scalar)[0]
    efield_definition = _resolved_fits_definitions(efield)[0]
    assert scalar_definition.normalization == SCALAR_NORMALIZATION
    assert efield_definition.normalization == EFIELD_NORMALIZATION
    assert (
        scalar_definition.definition_fingerprint
        != efield_definition.definition_fingerprint
    )


def test_the_normalization_default_is_still_the_scalar_literal(
    tmp_path: Path,
) -> None:
    """The widened field keeps its ``"peak"`` default."""
    transport = _efield_transport(tmp_path)

    bundle = _resolve(tmp_path, _fits_beams_at("shared_fits", transport, None))

    assert _resolved_fits_definitions(bundle)[0].normalization == SCALAR_NORMALIZATION


@pytest.mark.parametrize(
    "authored",
    ["unit_peak", "uvbeam_peak_common", "UVBEAM_PEAK_COMMON_V1", "solid_angle"],
)
def test_an_unknown_normalization_literal_is_a_schema_literal_error(
    tmp_path: Path,
    authored: str,
) -> None:
    """An unknown normalization literal is a ``ConfigSchemaError`` carrying
    Pydantic's own ``literal_error`` issue code at the authored path of that
    FITS source's ``normalization`` field.

    Pinned by code and path only: widening the accepted literal necessarily
    rewrites Pydantic's own rendered message, so those rejections are pinned by
    code and path rather than by rendered bytes.
    """
    transport = _efield_transport(tmp_path)

    with pytest.raises(ConfigSchemaError) as error:
        _resolve(tmp_path, _fits_beams_at("shared_fits", transport, authored))

    assert _rows(error.value) == [("beams.beam.normalization", LITERAL_ERROR)]


@pytest.mark.parametrize(
    ("label", "beams", "path"),
    [
        pytest.param(
            "analytic_block",
            {
                "mode": "analytic",
                "model": deepcopy(UNIFORM_CIRCULAR),
                "normalization": EFIELD_NORMALIZATION,
            },
            "beams.normalization",
            id="analytic_beams_block",
        ),
        pytest.param(
            "analytic_model",
            {
                "mode": "analytic",
                "model": {
                    "kind": "circular_aperture",
                    "taper": {"kind": "uniform"},
                    "normalization": EFIELD_NORMALIZATION,
                },
            },
            "beams.model.normalization",
            id="analytic_model",
        ),
    ],
)
def test_the_literal_on_a_block_without_the_field_is_extra_forbidden(
    tmp_path: Path,
    label: str,
    beams: dict[str, Any],
    path: str,
) -> None:
    """Attaching ``normalization`` to an analytic beams block, an
    ``AnalyticBeamChoiceConfig``, or any other block is a ``ConfigSchemaError``
    carrying Pydantic's own ``extra_forbidden`` issue code, because no analytic
    model carries the field at all; no analytic field or analytic hint entry is
    added.
    """
    with pytest.raises(ConfigSchemaError) as error:
        _resolve(tmp_path, deepcopy(beams))

    assert (path, EXTRA_FORBIDDEN) in _rows(error.value)


def test_the_literal_on_a_mixed_analytic_choice_is_extra_forbidden(
    tmp_path: Path,
) -> None:
    """The ``AnalyticBeamChoiceConfig`` half of the same frozen rejection."""
    transport = _efield_transport(tmp_path)
    beams = _fits_beams_at("mixed", transport, EFIELD_NORMALIZATION)
    beams["assignments"][1]["beam"]["normalization"] = EFIELD_NORMALIZATION

    with pytest.raises(ConfigSchemaError) as error:
        _resolve(tmp_path, beams)

    assert (
        "beams.assignments[1].beam.normalization",
        EXTRA_FORBIDDEN,
    ) in _rows(error.value)


def test_stage_3_adds_no_beams_known_field_entry(tmp_path: Path) -> None:
    """No other field is added anywhere in ``beams:``, and no analytic field
    or analytic hint entry exists."""
    from radiosim.io.config import _KNOWN_FIELDS_BY_PARENT

    assert "normalization" not in _KNOWN_FIELDS_BY_PARENT.get("beams", ())
    assert "efield" not in _KNOWN_FIELDS_BY_PARENT.get("beams", ())


@pytest.mark.parametrize("mode", ["shared_fits", "per_antenna_fits", "mixed"])
def test_a_full_efield_document_with_squint_is_the_stage2_family_rejection(
    tmp_path: Path,
    mode: str,
) -> None:
    """The mutual exclusion with ``beams.squint`` is owned entirely by the
    squint check: no second code exists for it, and this test only
    re-witnesses it.

    The code, path, and message asserted here are the squint check's own frozen
    ones.
    """
    transport = _efield_transport(tmp_path)
    beams = _fits_beams_at(mode, transport, EFIELD_NORMALIZATION)
    beams["squint"] = {"default": _squint_record()}

    with pytest.raises(UnsupportedConfigError) as error:
        _resolve(tmp_path, beams)

    squint_rows = [row for row in _rows(error.value) if row[0] == SQUINT_PATH]
    assert squint_rows == [(SQUINT_PATH, SQUINT_UNSUPPORTED_FAMILY)]
    issue = next(item for item in error.value.issues if item.path == SQUINT_PATH)
    assert issue.message == _squint_unsupported_family_message(mode)


def test_a_full_efield_document_with_aperture_physics_is_the_stage1_rejection(
    tmp_path: Path,
) -> None:
    """``beams.aperture_physics`` and a nested Ruze diagnostic are rejected
    against any FITS source by the frozen
    ``beam.aperture_physics.unsupported_beam_family`` and
    ``beam.ruze_power_diagnostic.unsupported_beam_family`` codes under the
    aperture-first ordering, so a full-efield file cannot acquire a
    second aperture physics.
    """
    transport = _efield_transport(tmp_path)
    beams = _fits_beams_at("shared_fits", transport, EFIELD_NORMALIZATION)
    beams["aperture_physics"] = _aperture_physics(blockage=_blockage(0.15))

    with pytest.raises(UnsupportedConfigError) as error:
        _resolve(tmp_path, beams)

    assert _rows(error.value) == [(APERTURE_PATH, UNSUPPORTED_FAMILY_APERTURE)]
    assert error.value.issues[0].message == _unsupported_family_message(
        APERTURE_FEATURE, "fits"
    )
