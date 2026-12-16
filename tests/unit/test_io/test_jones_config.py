"""The strict ``jones:`` configuration schema.

This file owns what a *schema* can decide on its own -- shape, types, unknown
keys, unknown ``kind`` -- and nothing that needs a resolved instrument or a
resolved band.  Those rejections live in
``tests/unit/test_core/test_jones_resolution.py``, because the stage a failure
is raised at is part of the contract, and splitting the tests the same way is
what keeps that honest.
"""

from __future__ import annotations

import inspect
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from radiosim.io.config import RadioSimConfig, collect_schema_issues
from radiosim.io.jones_config import (
    BandpassPolynomialModel,
    BandpassScatterConfig,
    BandpassTabulatedModel,
    BandpassTermConfig,
    BaselineErrorOverrideConfig,
    BaselineErrorTermConfig,
    CableReflectionTermConfig,
    ConstantTecModel,
    CrosshandTermConfig,
    DelayScatterConfig,
    DelayTermConfig,
    ExplicitLeakageModel,
    ExplicitZenithDelay,
    FrequencyPolynomialLeakageModel,
    GainFluctuationConfig,
    GainOverrideConfig,
    GainScatterConfig,
    GainTableConfig,
    GainTermConfig,
    GradientTecModel,
    IonosphereTermConfig,
    ItuRP676OpacityConfig,
    IXRLeakageModel,
    JonesConfig,
    LeakageTermConfig,
    LinearDriftTimeModel,
    PerChannelOpacityConfig,
    SaastamoinenZenithDelay,
    SinusoidalTimeModel,
    SmearingTermConfig,
    StaticTimeModel,
    SurfaceMeteorologyConfig,
    TroposphereTermConfig,
    as_complex,
)
from tests.fixtures.configs import valid_config_mapping

_GAIN_WITH_EVERYTHING = """
jones:
  value_convention: casa_disk
  G:
    amplitude_error: 0.02
    phase_error_rad: 0.0
    per_antenna:
      - antenna: 1
        feed: 0
        amplitude_error: 0.05
        phase_error_rad: 0.13
    elevation_curve: [1.0, -1.0e-4]
    time_model:
      kind: linear_drift
      rate_per_hour: 0.01
"""

_BANDPASS_POLYNOMIAL = """
jones:
  B:
    model:
      kind: polynomial
      coefficients: [1.0, 0.0, -0.05]
      reference_frequency_hz: null
      scale_frequency_hz: null
    per_antenna: []
"""

_BANDPASS_TABULATED = """
jones:
  value_convention: casa_disk
  B:
    model:
      kind: tabulated
      node_frequencies_hz: [9.0e+7, 1.0e+8, 1.1e+8, 1.2e+8]
      gains: [[0.9, 0.0], [1.0, 0.05], [0.98, 0.0], [0.9, -0.05]]
"""

_BOTH_TERMS = """
jones:
  G:
    amplitude_error: 0.02
  B:
    model:
      kind: polynomial
      coefficients: [1.0, 0.0, -0.05]
"""

_CLOSURE_ERROR = """
jones:
  M:
    per_baseline:
      - antennas: [0, 1]
        matrix: [[[1.02, 0.0], [0.0, 0.0]],
                 [[0.0, 0.0], [0.98, 0.0]]]
"""

_CLOSURE_ERROR_ARRAY_WIDE = """
jones:
  M:
    matrix: [[[1.01, 0.0], [0.0, 0.0]],
             [[0.0, 0.0], [0.99, 0.0]]]
    per_baseline:
      - antennas: [0, 1]
        matrix: [[[1.02, 0.0], [0.0, 0.0]],
                 [[0.0, 0.0], [0.98, 0.0]]]
"""

_SMEARING = """
jones:
  Q:
    bandwidth_smearing: true
    time_smearing: true
"""

_ACCEPTED_YAML = (
    _GAIN_WITH_EVERYTHING,
    _BANDPASS_POLYNOMIAL,
    _BANDPASS_TABULATED,
    _BOTH_TERMS,
    _CLOSURE_ERROR,
    _CLOSURE_ERROR_ARRAY_WIDE,
    _SMEARING,
)


def _document(tmp_path, block: str) -> dict[str, Any]:
    data = valid_config_mapping(tmp_path)
    parsed = yaml.safe_load(block) if block.strip() else None
    if parsed is not None:
        data.update(parsed)
    return data


# ---------------------------------------------------------------------------
# Acceptance
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("block", _ACCEPTED_YAML)
def test_every_documented_jones_block_validates(tmp_path, block: str) -> None:
    """The documented YAML, as written, must parse."""
    data = _document(tmp_path, block)

    assert collect_schema_issues(data) == ()

    config = RadioSimConfig.model_validate(data)

    assert type(config.jones) is JonesConfig


def test_an_omitted_section_is_none_and_not_an_empty_model(tmp_path) -> None:
    """An omitted section is distinct from an empty one.

    A ``default_factory`` would make an absent section and ``jones: {}``
    indistinguishable, and then either both would be rejected -- breaking every
    configuration ever written -- or neither would, which is the silent no-op
    the schema avoids.
    """
    config = RadioSimConfig.model_validate(valid_config_mapping(tmp_path))

    assert config.jones is None


def test_an_empty_section_parses_and_is_left_for_resolution(tmp_path) -> None:
    """``jones: {}`` is well formed; resolution is what rejects it."""
    data = _document(tmp_path, "jones: {}")

    config = RadioSimConfig.model_validate(data)

    assert type(config.jones) is JonesConfig
    assert config.jones.configured_terms == ()


# ---------------------------------------------------------------------------
# Strictness
# ---------------------------------------------------------------------------


def test_jones_models_are_strict_and_frozen() -> None:
    """Extra keys forbidden, instances frozen."""
    for model in (
        JonesConfig,
        GainTermConfig,
        GainOverrideConfig,
        GainScatterConfig,
        GainFluctuationConfig,
        GainTableConfig,
        BandpassTermConfig,
        BandpassScatterConfig,
        DelayScatterConfig,
        BandpassPolynomialModel,
        BandpassTabulatedModel,
        StaticTimeModel,
        LinearDriftTimeModel,
        SinusoidalTimeModel,
    ):
        assert model.model_config["extra"] == "forbid"
        assert model.model_config["frozen"] is True

    config = GainTermConfig(amplitude_error=0.02)
    with pytest.raises(ValidationError):
        config.amplitude_error = 0.5  # type: ignore[misc]


def test_no_term_letter_is_accepted_ahead_of_its_physics(tmp_path) -> None:
    """The schema surface never runs ahead of the physics.

    Every term is implemented, so there is no unimplemented letter left to write
    into a document and watch fail.  The property is asserted directly: every
    letter the schema accepts resolves to a term whose ``term_status`` is
    ``"implemented"``, and an *unknown* letter is still rejected.  That is
    strictly stronger than writing one unimplemented letter at a time.
    """
    import radiosim.core.jones as jones_package
    from radiosim.io.jones_config import JONES_TERM_LETTERS

    # ``value_convention`` is the one field of the section that is not a term.
    assert set(JonesConfig.model_fields) == set(JONES_TERM_LETTERS) | {
        "value_convention"
    }

    status_by_letter = {
        "G": jones_package.GainJones,
        "B": jones_package.BandpassJones,
        "Rc": jones_package.CableReflectionJones,
        "Kd": jones_package.DelayJones,
        "X": jones_package.CrosshandJones,
        "D": jones_package.PolarizationLeakageJones,
        "T": jones_package.TroposphereJones,
        "Z": jones_package.IonosphereJones,
        "M": jones_package.BaselineMultiplicativeJones,
        "Q": jones_package.SmearingFactorJones,
    }
    assert set(status_by_letter) == set(JONES_TERM_LETTERS)
    for letter, term_class in status_by_letter.items():
        descriptor = inspect.getattr_static(term_class, "term_status")
        assert descriptor.fget(None) == "implemented", letter

    data = _document(tmp_path, "jones:\n  W:\n    enabled: true\n")
    with pytest.raises(ValidationError) as caught:
        RadioSimConfig.model_validate(data)
    assert "jones" in str(caught.value)


def test_an_unknown_key_inside_a_term_is_rejected(tmp_path) -> None:
    """The same strictness one level down."""
    data = _document(tmp_path, "jones:\n  G:\n    amplitude_erorr: 0.02\n")

    with pytest.raises(ValidationError):
        RadioSimConfig.model_validate(data)


def test_the_known_field_table_covers_the_new_section(tmp_path) -> None:
    """The unknown-field reporter must know the section it is reporting on."""
    from radiosim.io.config import _KNOWN_FIELDS_BY_PARENT

    assert set(_KNOWN_FIELDS_BY_PARENT["jones"]) == {
        "G",
        "B",
        "Rc",
        "Kd",
        "X",
        "D",
        "T",
        "Z",
        "M",
        "Q",
        "value_convention",
    }
    assert "jones.P" not in _KNOWN_FIELDS_BY_PARENT
    assert set(_KNOWN_FIELDS_BY_PARENT["jones.Q"]) == {
        "bandwidth_smearing",
        "time_smearing",
        "bandwidth_delay_terms",
    }
    for letter, model in (
        ("G", GainTermConfig),
        ("B", BandpassTermConfig),
        ("Rc", CableReflectionTermConfig),
        ("Kd", DelayTermConfig),
        ("X", CrosshandTermConfig),
        ("D", LeakageTermConfig),
        ("T", TroposphereTermConfig),
        ("Z", IonosphereTermConfig),
        ("M", BaselineErrorTermConfig),
        ("Q", SmearingTermConfig),
    ):
        assert set(_KNOWN_FIELDS_BY_PARENT[f"jones.{letter}"]) == set(
            model.model_fields
        )


# ---------------------------------------------------------------------------
# Discriminated unions on ``kind``
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("block", "expected"),
    [
        ({"kind": "constant"}, StaticTimeModel),
        ({"kind": "linear_drift", "rate_per_hour": 0.01}, LinearDriftTimeModel),
        (
            {"kind": "sinusoidal", "depth": 0.1, "period_hours": 2.0},
            SinusoidalTimeModel,
        ),
    ],
)
def test_each_time_model_kind_selects_its_own_model(
    block: dict[str, Any],
    expected: type,
) -> None:
    """The union is discriminated by Pydantic, not by a hand-written branch."""
    config = GainTermConfig.model_validate(
        {"amplitude_error": 0.02, "time_model": block}
    )

    assert type(config.time_model) is expected


def test_the_default_time_model_is_the_constant_one() -> None:
    """A ``G`` with no time model does not vary, and says so by its type."""
    config = GainTermConfig(amplitude_error=0.02)

    assert type(config.time_model) is StaticTimeModel


@pytest.mark.parametrize("kind", ["exponential", "random_walk", ""])
def test_an_unknown_time_model_kind_is_rejected(kind: str) -> None:
    """An unmodelled kind fails at parse time and is never silently constant."""
    with pytest.raises(ValidationError):
        GainTermConfig.model_validate(
            {"amplitude_error": 0.02, "time_model": {"kind": kind}}
        )


@pytest.mark.parametrize("kind", ["spline", "rfi_flagged", "chebyshev"])
def test_an_unknown_bandpass_kind_is_rejected(kind: str) -> None:
    """Including ``spline``, which is what the removed subclass was called."""
    with pytest.raises(ValidationError):
        BandpassTermConfig.model_validate({"model": {"kind": kind}})


def test_a_time_model_missing_its_own_parameter_is_rejected() -> None:
    """The discriminator does not excuse the variant from its own fields."""
    with pytest.raises(ValidationError):
        GainTermConfig.model_validate(
            {"amplitude_error": 0.02, "time_model": {"kind": "linear_drift"}}
        )


@pytest.mark.parametrize("period", [0.0, -1.0])
def test_a_non_positive_sinusoid_period_is_rejected(period: float) -> None:
    """A zero period is a division by zero, which the schema can see by itself."""
    with pytest.raises(ValidationError):
        GainTermConfig.model_validate(
            {
                "amplitude_error": 0.02,
                "time_model": {
                    "kind": "sinusoidal",
                    "depth": 0.1,
                    "period_hours": period,
                },
            }
        )


# ---------------------------------------------------------------------------
# Complex values and units
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (1.0, 1.0 + 0.0j),
        (-0.05, -0.05 + 0.0j),
        ((0.5, 0.25), 0.5 + 0.25j),
        ([0.0, -1.0], -1.0j),
    ],
)
def test_a_complex_configuration_value_converts_once(
    value: Any,
    expected: complex,
) -> None:
    """``[re, im]`` and a bare real both convert, through exactly one function."""
    assert as_complex(value) == expected


def test_complex_coefficients_survive_the_schema() -> None:
    """A polynomial with complex coefficients is accepted and kept complex."""
    config = BandpassTermConfig.model_validate(
        {
            "model": {
                "kind": "polynomial",
                "coefficients": [[1.0, 0.0], [0.0, 0.2]],
            }
        }
    )

    assert [as_complex(value) for value in config.model.coefficients] == [
        1.0 + 0.0j,
        0.2j,
    ]


@pytest.mark.parametrize("literal", ["1+2j", "0.5", None])
def test_a_complex_value_written_as_a_string_is_rejected(literal: Any) -> None:
    """Never a Python complex literal, never a string."""
    with pytest.raises(ValidationError):
        BandpassTermConfig.model_validate(
            {"model": {"kind": "polynomial", "coefficients": [literal]}}
        )


def test_every_unit_bearing_field_carries_its_unit_in_its_name() -> None:
    """No unit is implicit.

    Checked mechanically over the declared field names rather than by reading
    them, so a field added later without a suffix fails here instead of being
    noticed in review or not at all.
    """
    dimensionless = {
        "evaluated_at",
        "faraday_from_tec",
        "drift",
        "amplitude_error",
        "depth",
        "elevation_curve",
        "coefficients",
        "coefficients0",
        "coefficients1",
        "gains",
        "kind",
        "antenna",
        "feed",
        "model",
        "per_antenna",
        "time_model",
        "rate_per_hour",
        "period_hours",
        # ``amplitude`` is a dimensionless reflection coefficient;
        # ``d``, ``d0``, ``d1`` and ``d_terms`` are dimensionless leakages;
        # ``ixr_db`` carries its unit in the ``_db`` the field name ends in, and
        # decibels are the one unit the suffix table does not list because no
        # other field uses them.  The term letters are section keys, not values.
        "amplitude",
        "d",
        "d0",
        "d1",
        "d_term",
        "d_terms",
        "ixr_db",
        "G",
        "B",
        "Rc",
        "Kd",
        "X",
        "D",
        # ``mapping_function`` names a model rather than carrying a
        # value; ``tec``, ``faraday``, ``opacity`` and ``zenith_delay`` are
        # sub-blocks; ``zenith_opacity`` is dimensionless by definition (it is
        # an optical depth in nepers).
        "mapping_function",
        "antenna_geometry",
        # ``array_reference_tolerance`` is a sub-block, and ``slant_opacity`` in
        # it is an optical depth in nepers, like ``zenith_opacity``.
        "array_reference_tolerance",
        "slant_opacity",
        "tec",
        "faraday",
        "opacity",
        "zenith_delay",
        "zenith_opacity",
        # ``surface_meteorology`` is a sub-block; ``saturation_vapour_pressure``,
        # ``wet_model``, ``water_vapour``, ``model`` and ``mapping_component``
        # name a formula or a method rather than carrying a value.
        "surface_meteorology",
        "saturation_vapour_pressure",
        "wet_model",
        "water_vapour",
        "mapping_component",
        "T",
        "Z",
        # ``matrix``, ``antennas`` and ``per_baseline`` carry no
        # physical unit: a closure error is a dimensionless multiplicative
        # factor keyed by an antenna-number pair.  ``bandwidth_smearing`` and
        # ``time_smearing`` are switches, and the two quantities they *would*
        # carry a unit for -- the channel width and the integration time -- are
        # deliberately not fields at all, because they come from the resolved
        # observation configuration.
        "matrix",
        "antennas",
        "per_baseline",
        "bandwidth_smearing",
        "time_smearing",
        # A list of term letters.
        "bandwidth_delay_terms",
        "M",
        "Q",
        # ``value_convention`` names a sign convention, not a quantity.
        "value_convention",
        # The stochastic and table blocks: sub-block keys, a seed, switches and
        # rule names, dimensionless standard deviations, a file path, jones
        # codes, and a correlation time in hours like ``period_hours``.
        "scatter",
        "fluctuation",
        "table",
        "seed",
        "draw",
        "amplitude_sigma",
        "coefficient_sigmas",
        "correlation_time_hours",
        "format",
        "path",
        "feed_jones",
        "unused_antennas",
        "time_interpolation",
        "frequency_interpolation",
        "complex_interpolation",
    }
    # ``_tecu`` (electron column), ``_m2`` (rotation measure, rad m^-2) and
    # ``_hpa`` (surface pressure) join the table with the ``T`` and ``Z`` terms.  The
    # rule is that the unit is in the name, not that the
    # list of units is closed.
    suffixes = (
        "_rad",
        "_deg",
        "_hz",
        "_s",
        "_m",
        "_km",
        "_tecu",
        "_m2",
        "_hpa",
        "_k",
        "_percent",
    )
    for model in (
        JonesConfig,
        GainTermConfig,
        BandpassTermConfig,
        BandpassPolynomialModel,
        BandpassTabulatedModel,
        StaticTimeModel,
        LinearDriftTimeModel,
        SinusoidalTimeModel,
        CableReflectionTermConfig,
        DelayTermConfig,
        CrosshandTermConfig,
        LeakageTermConfig,
        ExplicitLeakageModel,
        IXRLeakageModel,
        FrequencyPolynomialLeakageModel,
        TroposphereTermConfig,
        ExplicitZenithDelay,
        SaastamoinenZenithDelay,
        SurfaceMeteorologyConfig,
        ItuRP676OpacityConfig,
        PerChannelOpacityConfig,
        IonosphereTermConfig,
        ConstantTecModel,
        GradientTecModel,
        BaselineErrorTermConfig,
        BaselineErrorOverrideConfig,
        SmearingTermConfig,
    ):
        for name in model.model_fields:
            assert name in dimensionless or name.endswith(suffixes), (
                model.__name__,
                name,
            )


# ---------------------------------------------------------------------------
# Structural well-formedness the schema can decide alone
# ---------------------------------------------------------------------------


def test_an_empty_coefficient_list_is_rejected() -> None:
    """A polynomial with no coefficients is not a polynomial."""
    with pytest.raises(ValidationError):
        BandpassTermConfig.model_validate(
            {"model": {"kind": "polynomial", "coefficients": []}}
        )


def test_fewer_than_four_nodes_is_rejected() -> None:
    """A cubic spline is not determined by three points."""
    with pytest.raises(ValidationError) as caught:
        BandpassTermConfig.model_validate(
            {
                "model": {
                    "kind": "tabulated",
                    "node_frequencies_hz": [1.0e8, 1.1e8, 1.2e8],
                    "gains": [1.0, 1.0, 1.0],
                }
            }
        )

    assert "at least 4 node frequencies" in str(caught.value)


def test_unordered_nodes_are_rejected() -> None:
    """Strictly increasing, so the spline and the R11 span are both well defined."""
    with pytest.raises(ValidationError) as caught:
        BandpassTermConfig.model_validate(
            {
                "model": {
                    "kind": "tabulated",
                    "node_frequencies_hz": [1.0e8, 1.2e8, 1.1e8, 1.3e8],
                    "gains": [1.0, 1.0, 1.0, 1.0],
                }
            }
        )

    assert "strictly increasing" in str(caught.value)


def test_a_gain_per_node_is_required() -> None:
    """One gain per node, checked where the two lists are both visible."""
    with pytest.raises(ValidationError) as caught:
        BandpassTermConfig.model_validate(
            {
                "model": {
                    "kind": "tabulated",
                    "node_frequencies_hz": [1.0e8, 1.1e8, 1.2e8, 1.3e8],
                    "gains": [1.0, 1.0],
                }
            }
        )

    assert "exactly one gain per node" in str(caught.value)


def test_a_gain_override_that_sets_nothing_is_rejected() -> None:
    """An override that overrides nothing is a typo, not a configuration."""
    with pytest.raises(ValidationError) as caught:
        GainTermConfig.model_validate(
            {"amplitude_error": 0.02, "per_antenna": [{"antenna": 0, "feed": 0}]}
        )

    assert "at least one of" in str(caught.value)


def test_an_empty_elevation_curve_is_rejected() -> None:
    """``elevation_curve: []`` is neither on nor off; omit the field instead."""
    with pytest.raises(ValidationError) as caught:
        GainTermConfig.model_validate({"amplitude_error": 0.02, "elevation_curve": []})

    assert "at least one coefficient" in str(caught.value)


def test_per_antenna_is_an_immutable_tuple() -> None:
    """Deep immutability, as for every other resolved input section."""
    config = GainTermConfig.model_validate(
        {
            "amplitude_error": 0.02,
            "per_antenna": [{"antenna": 0, "feed": 0, "amplitude_error": 0.1}],
        }
    )

    assert type(config.per_antenna) is tuple
    with pytest.raises(ValidationError):
        config.per_antenna = ()  # type: ignore[misc]


# ---------------------------------------------------------------------------
# The P block
# ---------------------------------------------------------------------------

_PARALLACTIC = """
jones:
  P:
    enabled: true
"""


def test_the_removed_parallactic_block_is_refused_with_guidance(tmp_path) -> None:
    """``jones.P`` is gone: ``receptors.frame`` sets the receptor rotation."""
    with pytest.raises(ValidationError):
        RadioSimConfig.model_validate(_document(tmp_path, _PARALLACTIC))
    assert "P" not in JonesConfig.model_fields


# ---------------------------------------------------------------------------
# The T and Z blocks
# ---------------------------------------------------------------------------

_TROPOSPHERE = """
jones:
  T:
    zenith_delay:
      kind: saastamoinen
      wet_model: explicit
      zenith_wet_delay_m: 0.05
    surface_meteorology:
      pressure_hpa: 1013.25
      temperature_k: 288.15
      relative_humidity_percent: 50.0
      saturation_vapour_pressure: itu_r_p453_water
      temperature_lapse_rate_k_per_km: 6.5
    geoid_undulation_m: 0.0
    mapping_function: niell
    opacity:
      model: itu_r_p676_12_annex2
      water_vapour: integrated_water_vapour
      integrated_water_vapour_kg_per_m2: 20.0
    antenna_geometry: array_reference
    array_reference_tolerance: {slant_delay_m: 0.001, slant_opacity: 0.001}
    minimum_elevation_deg: 5.0
"""

_SURFACE_METEOROLOGY: dict[str, Any] = {
    "pressure_hpa": 1013.25,
    "temperature_k": 288.15,
    "relative_humidity_percent": 50.0,
    "saturation_vapour_pressure": "itu_r_p453_water",
    "temperature_lapse_rate_k_per_km": 6.5,
}

_P676 = {"model": "itu_r_p676_12_annex2", "water_vapour": "surface_density"}


def _troposphere(**fields: Any) -> dict[str, Any]:
    """A minimal valid ``T`` block: explicit delay, flat mapping, no opacity."""
    block: dict[str, Any] = {
        "zenith_delay": {"kind": "explicit", "zenith_hydrostatic_delay_m": 2.3},
        "mapping_function": "simple",
        "antenna_geometry": "array_reference",
        "array_reference_tolerance": {"slant_delay_m": 1e-3},
        "minimum_elevation_deg": 5.0,
    }
    if "opacity" in fields:
        block["array_reference_tolerance"] = {
            "slant_delay_m": 1e-3,
            "slant_opacity": 1e-3,
        }
    block.update(fields)
    return block


def _without(key: str) -> dict[str, Any]:
    return {name: value for name, value in _SURFACE_METEOROLOGY.items() if name != key}


_SAASTAMOINEN = {"kind": "saastamoinen", "wet_model": "saastamoinen"}
_WITH_WEATHER = {"surface_meteorology": _SURFACE_METEOROLOGY, "geoid_undulation_m": 0.0}


@pytest.mark.parametrize(
    ("fields", "match"),
    [
        # Inputs a model reads are required ...
        ({"zenith_delay": _SAASTAMOINEN}, "surface_meteorology is required"),
        (
            {"opacity": _P676, "geoid_undulation_m": 0.0},
            "surface_meteorology is required",
        ),
        ({"mapping_function": "niell"}, "geoid_undulation_m is required"),
        # ... and refused where nothing reads them.
        ({"surface_meteorology": _SURFACE_METEOROLOGY}, "delete it"),
        ({"geoid_undulation_m": 30.0}, "delete it"),
        # The wet model and the column say exactly what they read.
        (
            {
                "zenith_delay": {"kind": "saastamoinen", "wet_model": "explicit"},
                **_WITH_WEATHER,
            },
            "needs zenith_wet_delay_m",
        ),
        (
            {
                "zenith_delay": {**_SAASTAMOINEN, "zenith_wet_delay_m": 0.1},
                **_WITH_WEATHER,
            },
            "read only with wet_model",
        ),
        (
            {
                "opacity": {**_P676, "water_vapour": "integrated_water_vapour"},
                **_WITH_WEATHER,
            },
            "needs integrated_water_vapour_kg_per_m2",
        ),
        (
            {
                "opacity": {**_P676, "integrated_water_vapour_kg_per_m2": 20.0},
                **_WITH_WEATHER,
            },
            "read only with water_vapour",
        ),
        # ITU-R P.676-12 Annex 2 is stated for 5 degrees and above.
        (
            {"opacity": _P676, **_WITH_WEATHER, "minimum_elevation_deg": 4.9},
            "5 degrees and above",
        ),
        # No default for the saturation formula, the lapse rate or the
        # opacity's mapping component.
        (
            {
                "zenith_delay": _SAASTAMOINEN,
                "surface_meteorology": _without("saturation_vapour_pressure"),
                "geoid_undulation_m": 0.0,
            },
            "saturation_vapour_pressure",
        ),
        (
            {
                "zenith_delay": _SAASTAMOINEN,
                "surface_meteorology": _without("temperature_lapse_rate_k_per_km"),
                "geoid_undulation_m": 0.0,
            },
            "temperature_lapse_rate_k_per_km",
        ),
        (
            {"opacity": {"model": "per_channel", "zenith_opacity": [0.1]}},
            "mapping_component",
        ),
        (
            {
                "zenith_delay": _SAASTAMOINEN,
                "surface_meteorology": {
                    **_SURFACE_METEOROLOGY,
                    "relative_humidity_percent": 100.5,
                },
                "geoid_undulation_m": 0.0,
            },
            "relative_humidity_percent",
        ),
        # The removed fields are refused, not ignored.
        (
            {
                "zenith_delay": {**_SAASTAMOINEN, "surface_pressure_hpa": 1013.25},
                **_WITH_WEATHER,
            },
            "surface_pressure_hpa",
        ),
        ({"opacity": {"zenith_opacity": 0.1}}, "model"),
    ],
)
def test_the_troposphere_block_reads_exactly_what_it_states(
    fields: dict[str, Any], match: str
) -> None:
    """Every input a ``T`` model reads is required; every one it does not is refused."""
    with pytest.raises(ValidationError, match=match):
        TroposphereTermConfig.model_validate(_troposphere(**fields))


_IONOSPHERE = """
jones:
  Z:
    tec:
      kind: constant
      vertical_tec_tecu: 10.0
    shell_height_km: 350.0
    antenna_geometry: array_reference
    array_reference_tolerance: {slant_tec_tecu: 0.01}
    minimum_elevation_deg: 5.0
    faraday:
      rotation_measure_rad_m2: 0.5
      per_antenna:
        - antenna: 1
          rotation_measure_rad_m2: 0.9
"""


def test_the_accepted_troposphere_block_parses(tmp_path) -> None:
    """The documented ``T`` block, as written, with every field resolved."""
    config = RadioSimConfig.model_validate(_document(tmp_path, _TROPOSPHERE))

    assert config.jones is not None
    block = config.jones.T
    assert block is not None
    assert block.zenith_delay.kind == "saastamoinen"
    assert block.zenith_delay.wet_model == "explicit"
    assert block.zenith_delay.zenith_wet_delay_m == 0.05
    assert block.surface_meteorology is not None
    assert block.surface_meteorology.pressure_hpa == 1013.25
    assert block.surface_meteorology.saturation_vapour_pressure == "itu_r_p453_water"
    assert block.geoid_undulation_m == 0.0
    assert block.mapping_function == "niell"
    assert isinstance(block.opacity, ItuRP676OpacityConfig)
    assert block.opacity.integrated_water_vapour_kg_per_m2 == 20.0
    assert block.minimum_elevation_deg == 5.0
    assert config.jones.configured_terms == ("T",)


def test_the_accepted_ionosphere_block_parses(tmp_path) -> None:
    """The documented ``Z`` block, including the optional Faraday sub-block."""
    config = RadioSimConfig.model_validate(_document(tmp_path, _IONOSPHERE))

    assert config.jones is not None
    block = config.jones.Z
    assert block is not None
    assert block.tec.kind == "constant"
    assert block.tec.vertical_tec_tecu == 10.0
    assert block.shell_height_km == 350.0
    assert block.minimum_elevation_deg == 5.0
    assert block.faraday is not None
    assert block.faraday.rotation_measure_rad_m2 == 0.5
    assert block.faraday.per_antenna[0].antenna == 1
    assert block.faraday.per_antenna[0].rotation_measure_rad_m2 == 0.9
    assert config.jones.configured_terms == ("Z",)


def test_the_configured_letters_are_reported_in_canonical_chain_order(
    tmp_path,
) -> None:
    """``T`` and ``Z`` are the last two letters, sky-side of everything else."""
    document = (
        "jones:\n"
        + _IONOSPHERE.split("jones:\n", 1)[1]
        + _TROPOSPHERE.split("jones:\n", 1)[1]
    )
    config = RadioSimConfig.model_validate(_document(tmp_path, document))

    assert config.jones is not None
    assert config.jones.configured_terms == ("T", "Z")


@pytest.mark.parametrize(
    ("block", "expected"),
    [
        (
            {"kind": "explicit", "zenith_hydrostatic_delay_m": 2.3},
            ExplicitZenithDelay,
        ),
        (
            {"kind": "saastamoinen", "wet_model": "saastamoinen"},
            SaastamoinenZenithDelay,
        ),
    ],
)
def test_each_zenith_delay_kind_selects_its_own_model(
    block: dict[str, Any], expected: type
) -> None:
    """The union is discriminated by Pydantic, not by a hand-written branch."""
    weather = (
        {"surface_meteorology": _SURFACE_METEOROLOGY}
        if block["kind"] == "saastamoinen"
        else {}
    )
    config = TroposphereTermConfig.model_validate(
        {
            "mapping_function": "niell",
            "geoid_undulation_m": 0.0,
            "zenith_delay": block,
            "antenna_geometry": "array_reference",
            "array_reference_tolerance": {"slant_delay_m": 1e-3},
            "minimum_elevation_deg": 5.0,
            **weather,
        }
    )
    assert type(config.zenith_delay) is expected


@pytest.mark.parametrize(
    ("block", "expected"),
    [
        ({"kind": "constant", "vertical_tec_tecu": 5.0}, ConstantTecModel),
        (
            {
                "kind": "gradient",
                "vertical_tec_tecu": 5.0,
                "gradient_north_tecu_per_km": 0.1,
                "evaluated_at": "pierce_point_shell",
            },
            GradientTecModel,
        ),
    ],
)
def test_each_tec_kind_selects_its_own_model(
    block: dict[str, Any], expected: type
) -> None:
    config = IonosphereTermConfig.model_validate(
        {
            "tec": block,
            "antenna_geometry": "array_reference",
            "array_reference_tolerance": {"slant_tec_tecu": 1e-2},
            "minimum_elevation_deg": 5.0,
        }
    )
    assert type(config.tec) is expected


def test_a_gradient_model_with_no_gradient_is_rejected() -> None:
    """A ``gradient`` that is uniform is the constant model written the long way."""
    with pytest.raises(ValidationError) as caught:
        IonosphereTermConfig.model_validate(
            {
                "tec": {
                    "kind": "gradient",
                    "vertical_tec_tecu": 5.0,
                    "evaluated_at": "antenna",
                },
                "antenna_geometry": "array_reference",
                "array_reference_tolerance": {"slant_tec_tecu": 1e-2},
                "minimum_elevation_deg": 5.0,
            }
        )

    assert "kind: constant" in str(caught.value)


def test_an_unknown_tec_or_delay_kind_is_rejected_by_the_discriminator() -> None:
    with pytest.raises(ValidationError):
        IonosphereTermConfig.model_validate(
            {
                "tec": {"kind": "ionex", "vertical_tec_tecu": 5.0},
                "antenna_geometry": "array_reference",
                "array_reference_tolerance": {"slant_tec_tecu": 1e-2},
                "minimum_elevation_deg": 5.0,
            }
        )
    with pytest.raises(ValidationError):
        TroposphereTermConfig.model_validate(
            {
                "mapping_function": "niell",
                "zenith_delay": {"kind": "vmf3", "zenith_wet_delay_m": 0.1},
                "antenna_geometry": "array_reference",
                "array_reference_tolerance": {"slant_delay_m": 1e-3},
                "minimum_elevation_deg": 5.0,
            }
        )


def test_an_unknown_mapping_function_is_rejected() -> None:
    """Two mapping functions exist, so a third name is a mistake, not a plugin."""
    with pytest.raises(ValidationError):
        TroposphereTermConfig.model_validate(
            {
                "zenith_delay": {"kind": "explicit", "zenith_hydrostatic_delay_m": 2.3},
                "mapping_function": "vienna",
                "antenna_geometry": "array_reference",
                "array_reference_tolerance": {"slant_delay_m": 1e-3},
                "minimum_elevation_deg": 5.0,
            }
        )


@pytest.mark.parametrize("model", [TroposphereTermConfig, IonosphereTermConfig])
def test_the_minimum_elevation_is_required_and_bounded(model: type) -> None:
    """Where a model stops being trusted is the user's decision, so it has no default.

    A default would make RadioSim's elevation floor silently everybody's, and
    the floor is exactly the parameter that decides whether a low-elevation
    pixel is refused (R13) or evaluated.  The bounds are the ones the mapping
    functions are defined on: ``[0, 90)``.
    """
    base: dict[str, Any] = (
        {
            "mapping_function": "niell",
            "geoid_undulation_m": 0.0,
            "zenith_delay": {"kind": "explicit", "zenith_hydrostatic_delay_m": 2.3},
            "array_reference_tolerance": {"slant_delay_m": 1e-3},
        }
        if model is TroposphereTermConfig
        else {
            "tec": {"kind": "constant", "vertical_tec_tecu": 5.0},
            "array_reference_tolerance": {"slant_tec_tecu": 1e-2},
        }
    ) | {"antenna_geometry": "array_reference"}

    with pytest.raises(ValidationError):
        model.model_validate(base)
    with pytest.raises(ValidationError):
        model.model_validate({**base, "minimum_elevation_deg": -1.0})
    with pytest.raises(ValidationError):
        model.model_validate({**base, "minimum_elevation_deg": 90.0})

    accepted = model.model_validate({**base, "minimum_elevation_deg": 0.0})
    assert accepted.minimum_elevation_deg == 0.0


def test_a_negative_range_value_parses_and_is_rejected_at_resolution(
    tmp_path,
) -> None:
    """Negative ranges are physics, not types, so they belong to the resolver.

    The schema accepts the number and the resolver refuses the meaning with a
    message that names the physics -- the same division of labour ``Rc``'s
    amplitude already has.
    """
    config = RadioSimConfig.model_validate(
        _document(
            tmp_path,
            "jones:\n  Z:\n    tec:\n      kind: constant\n"
            "      vertical_tec_tecu: -1.0\n    antenna_geometry: array_reference\n    array_reference_tolerance: {slant_tec_tecu: 0.01}\n    minimum_elevation_deg: 5.0\n",
        )
    )
    assert config.jones is not None
    assert config.jones.Z is not None
    assert config.jones.Z.tec.vertical_tec_tecu == -1.0


@pytest.mark.parametrize(
    "model",
    [
        TroposphereTermConfig,
        IonosphereTermConfig,
        ExplicitZenithDelay,
        SaastamoinenZenithDelay,
        SurfaceMeteorologyConfig,
        ItuRP676OpacityConfig,
        PerChannelOpacityConfig,
        ConstantTecModel,
        GradientTecModel,
    ],
)
def test_the_new_blocks_are_frozen_and_strict(model: type) -> None:
    """The same ``StrictFrozenModel`` contract every other term block has."""
    assert model.model_config["extra"] == "forbid"
    assert model.model_config["frozen"] is True


def test_an_unknown_key_inside_the_new_blocks_is_rejected(tmp_path) -> None:
    """Strictness one and two levels down, on both new sections."""
    with pytest.raises(ValidationError):
        RadioSimConfig.model_validate(
            _document(
                tmp_path,
                "jones:\n  T:\n    zenith_delay:\n      kind: explicit\n"
                "      zenith_hydrostatic_delay_m: 2.3\n"
                "    antenna_geometry: array_reference\n    array_reference_tolerance: {slant_delay_m: 0.001}\n    minimum_elevation_deg: 5.0\n    wet_model: askap\n",
            )
        )
    with pytest.raises(ValidationError):
        RadioSimConfig.model_validate(
            _document(
                tmp_path,
                "jones:\n  Z:\n    tec:\n      kind: constant\n"
                "      vertical_tec_tecu: 5.0\n      ionex_path: /tmp/x.ionex\n"
                "    antenna_geometry: array_reference\n    array_reference_tolerance: {slant_tec_tecu: 0.01}\n    minimum_elevation_deg: 5.0\n",
            )
        )


# ---------------------------------------------------------------------------
# The two baseline-dependent blocks
# ---------------------------------------------------------------------------


def test_the_closure_matrix_is_a_two_by_two_of_complex_values(tmp_path) -> None:
    """``M``'s one value is a 2x2 of ``[re, im]`` pairs"""
    config = RadioSimConfig.model_validate(
        _document(tmp_path, _CLOSURE_ERROR_ARRAY_WIDE)
    )

    assert config.jones is not None
    block = config.jones.M
    assert block is not None
    assert as_complex(block.matrix[0][0]) == complex(1.01, 0.0)
    assert as_complex(block.matrix[1][1]) == complex(0.99, 0.0)
    entry = block.per_baseline[0]
    assert entry.antennas == (0, 1)
    assert as_complex(entry.matrix[0][0]) == complex(1.02, 0.0)


@pytest.mark.parametrize(
    "block",
    [
        # Not square, and not 2x2.
        "jones:\n  M:\n    matrix: [[[1.0, 0.0], [0.0, 0.0]]]\n",
        "jones:\n  M:\n    matrix: [[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]]\n",
        # A baseline key that is not a pair.
        "jones:\n  M:\n    per_baseline:\n      - antennas: [0]\n"
        "        matrix: [[[1.0, 0.0], [0.0, 0.0]], [[0.0, 0.0], [1.0, 0.0]]]\n",
        "jones:\n  M:\n    per_baseline:\n      - antennas: [0, 1, 2]\n"
        "        matrix: [[[1.0, 0.0], [0.0, 0.0]], [[0.0, 0.0], [1.0, 0.0]]]\n",
        # A negative antenna number is not an antenna number.
        "jones:\n  M:\n    per_baseline:\n      - antennas: [-1, 1]\n"
        "        matrix: [[[1.0, 0.0], [0.0, 0.0]], [[0.0, 0.0], [1.0, 0.0]]]\n",
        # An override with no matrix says nothing.
        "jones:\n  M:\n    per_baseline:\n      - antennas: [0, 1]\n",
    ],
)
def test_a_malformed_closure_block_is_rejected(tmp_path, block: str) -> None:
    """Everything the schema can decide about ``M`` without an instrument."""
    with pytest.raises(ValidationError):
        RadioSimConfig.model_validate(_document(tmp_path, block))


def test_both_smearing_switches_are_required(tmp_path) -> None:
    """Neither boolean has a default.

    Which of the two mechanisms a run models is a scientific decision, and a
    default would silently make it RadioSim's.
    """
    for block in (
        "jones:\n  Q: {}\n",
        "jones:\n  Q:\n    bandwidth_smearing: true\n",
        "jones:\n  Q:\n    time_smearing: true\n",
    ):
        with pytest.raises(ValidationError):
            RadioSimConfig.model_validate(_document(tmp_path, block))


def test_the_smearing_block_takes_no_width_or_integration_time(tmp_path) -> None:
    """``dnu`` and ``dt`` are not free parameters of the term.

    A ``channel_width_hz`` here would be a second, contradictable statement of
    something the observation configuration already resolves, and the run would
    then have two answers to "how wide is a channel".
    """
    for field in ("channel_width_hz", "integration_time_s"):
        assert field not in SmearingTermConfig.model_fields
        with pytest.raises(ValidationError):
            RadioSimConfig.model_validate(
                _document(
                    tmp_path,
                    "jones:\n  Q:\n    bandwidth_smearing: true\n"
                    f"    time_smearing: false\n    {field}: 1.0e+6\n",
                )
            )


def _smearing(**extra: object) -> SmearingTermConfig:
    return SmearingTermConfig.model_validate(
        {"bandwidth_smearing": True, "time_smearing": False, **extra}
    )


@pytest.mark.parametrize(
    ("terms", "message"),
    [
        (["Kd", "Kd"], "more than once"),
        (["G"], "Input should be"),
    ],
)
def test_the_bandwidth_delay_terms_refuse_a_repeat_and_a_term_without_delay(
    terms, message
) -> None:
    with pytest.raises(ValidationError, match=message):
        _smearing(bandwidth_delay_terms=terms)


def test_the_bandwidth_delay_terms_dump_only_when_written() -> None:
    """A document without the field keeps the dump its fingerprint hashes."""
    assert _smearing().model_dump(mode="json") == {
        "bandwidth_smearing": True,
        "time_smearing": False,
    }
    ordered = _smearing(bandwidth_delay_terms=["Z", "T", "X", "Kd", "Rc"])
    assert ordered.model_dump(mode="json")["bandwidth_delay_terms"] == [
        "Rc",
        "Kd",
        "X",
        "T",
        "Z",
    ]


@pytest.mark.parametrize(
    "model",
    [BaselineErrorTermConfig, BaselineErrorOverrideConfig, SmearingTermConfig],
)
def test_the_baseline_blocks_are_frozen_and_strict(model: type) -> None:
    assert model.model_config["extra"] == "forbid"
    assert model.model_config["frozen"] is True
