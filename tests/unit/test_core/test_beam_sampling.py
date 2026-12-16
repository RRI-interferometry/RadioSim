"""Canonical selected-baseline beam sampling tests."""

from __future__ import annotations

import hashlib
import importlib
import json
import math
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from typing import Any

import healpy as hp
import numpy as np
import pytest
from scipy.special import j1

from radiosim.core.beam import BeamSamplingDerivationError
from radiosim.core.beam import models as beam_models
from radiosim.core.instrument import AntennaId, ResolvedBaseline

FREQUENCIES = (100_000_000.0, 200_000_000.0)


def _healpix_module():
    return importlib.import_module("radiosim.utils.healpix")


def _analytic_definition():
    model = beam_models.ResolvedCircularApertureBeamModel(
        "circular_aperture",
        beam_models.ResolvedUniformTaper("uniform"),
    )
    return beam_models.ResolvedAnalyticBeamDefinition(
        "analytic",
        model,
        beam_models._definition_fingerprint("analytic", model),
    )


def _fits_definition(key: str):
    path = Path(f"/tmp/radiosim-tier3h1-{key}.beamfits").resolve(strict=False)
    payload = {
        "normalization": "peak",
        "angular_interpolation": "bilinear",
        "frequency_interpolation": "linear",
    }
    return beam_models.ResolvedFITSBeamDefinition(
        "fits",
        path,
        "peak",
        "bilinear",
        "linear",
        f"beams.assignments[{key}].beam.path",
        beam_models._definition_fingerprint("fits", payload),
    )


def _file_provenance(key: str) -> beam_models.BeamFileProvenance:
    return beam_models.BeamFileProvenance(
        resolved_path=Path(f"/tmp/radiosim-tier3h1-{key}.beamfits").resolve(
            strict=False
        ),
        size_bytes=1,
        sha256=hashlib.sha256(f"file:{key}".encode()).hexdigest(),
        pyuvdata_version="3.2.1",
        beam_type="efield",
        antenna_type="simple",
        pixel_coordinate_system="az_za",
        mount_type="fixed",
        data_normalization="peak",
        feed_array=("x", "y"),
        x_orientation="east",
        data_shape=(2, 2, 2, 5, 8),
        native_dtype="complex128",
        frequency_min_hz=FREQUENCIES[0],
        frequency_max_hz=FREQUENCIES[-1],
        frequency_count=2,
        azimuth_step_rad=math.pi / 4.0,
        zenith_angle_step_rad=math.pi / 8.0,
        zenith_angle_max_rad=math.pi / 2.0,
        basis_tolerance=1e-12,
        scalar_absolute_tolerance=1e-12,
        scalar_relative_tolerance=1e-10,
        normalization_absolute_tolerance=1e-8,
    )


def _beam_state(
    scales_by_antenna: tuple[tuple[float, float], ...],
    *,
    kinds: tuple[str, ...] | None = None,
    handler_keys: tuple[str, ...] | None = None,
):
    count = len(scales_by_antenna)
    kinds = kinds or tuple("analytic" for _ in range(count))
    handler_keys = handler_keys or tuple(str(index) for index in range(count))
    assert len(kinds) == count
    assert len(handler_keys) == count

    if all(kind == "analytic" for kind in kinds):
        mode = "analytic"
        provenance_source = "analytic_mode"
    elif all(kind == "fits" for kind in kinds):
        mode = "shared_fits" if len(set(handler_keys)) == 1 else "per_antenna_fits"
        provenance_source = (
            "shared_mode" if mode == "shared_fits" else "explicit_assignment"
        )
    else:
        mode = "mixed"
        provenance_source = "explicit_assignment"

    analytic_definition = _analytic_definition()
    definition_by_key: dict[str, Any] = {}
    for key, kind in zip(handler_keys, kinds, strict=True):
        definition_by_key.setdefault(
            key,
            analytic_definition if kind == "analytic" else _fits_definition(key),
        )

    assignments = []
    antenna_ids = tuple(AntennaId(index, f"ANT{index}") for index in range(count))
    for index, (antenna_id, key) in enumerate(
        zip(antenna_ids, handler_keys, strict=True)
    ):
        explicit = provenance_source == "explicit_assignment"
        provenance = beam_models.BeamAssignmentProvenance(
            source=provenance_source,
            input_index=index if explicit else None,
            authored_reference_kind="number" if explicit else None,
            authored_reference_value=index if explicit else None,
            canonical_antenna=antenna_id,
        )
        assignments.append(
            beam_models._create_resolved_beam_assignment(
                antenna_id=antenna_id,
                antenna_diameter_m=14.0,
                definition=definition_by_key[key],
                provenance=provenance,
            )
        )
    unique_definitions = beam_models._deduplicated_definitions(tuple(assignments))
    resolved = beam_models._create_resolved_beam_state(
        mode=mode,
        instrument_fingerprint="a" * 64,
        assignments=tuple(assignments),
        unique_definitions=tuple(unique_definitions),
    )

    first_index_by_key: dict[str, int] = {}
    handlers = []
    for key, kind in zip(handler_keys, kinds, strict=True):
        if key in first_index_by_key:
            continue
        ordinal = len(handlers)
        first_index_by_key[key] = ordinal
        scientific = hashlib.sha256(f"science:{key}".encode()).hexdigest()
        source_index = handler_keys.index(key)
        handlers.append(
            beam_models.LoadedBeamHandlerState(
                handler_id=f"beam-{ordinal:04d}-{scientific[:12]}",
                kind=kind,
                definition_fingerprint=definition_by_key[key].definition_fingerprint,
                scientific_fingerprint=scientific,
                file=_file_provenance(key) if kind == "fits" else None,
                voltage_feature_scale_by_frequency=tuple(
                    (frequency, float(scale))
                    for frequency, scale in zip(
                        FREQUENCIES,
                        scales_by_antenna[source_index],
                        strict=True,
                    )
                ),
            )
        )
    assignment_handler_ids = tuple(
        (
            antenna_id,
            handlers[first_index_by_key[key]].handler_id,
        )
        for antenna_id, key in zip(antenna_ids, handler_keys, strict=True)
    )
    return beam_models._create_loaded_beam_state(
        resolved=resolved,
        handlers=tuple(handlers),
        assignment_handler_ids=assignment_handler_ids,
    )


def _baseline(
    p: int,
    q: int,
    *,
    names: tuple[str, str] | None = None,
) -> ResolvedBaseline:
    p_name, q_name = names or (f"ANT{p}", f"ANT{q}")
    ant1 = AntennaId(p, p_name)
    ant2 = AntennaId(q, q_name)
    if p == q:
        return ResolvedBaseline(
            ant1,
            ant2,
            (0.0, 0.0, 0.0),
            0.0,
            True,
            None,
        )
    distance = float(q - p)
    return ResolvedBaseline(
        ant1,
        ant2,
        (distance, 0.0, 0.0),
        distance,
        False,
        90.0,
    )


def _derive(
    state,
    baselines: tuple[ResolvedBaseline, ...],
    *,
    frequencies: tuple[float, ...] = FREQUENCIES,
    actual_nside: int = 64,
    accuracy: float = 1e-2,
):
    return _healpix_module().derive_beam_sampling_requirement(
        selected_baselines=baselines,
        beam_state=state,
        observation_frequencies_hz=frequencies,
        actual_nside=actual_nside,
        accuracy=accuracy,
    )


def test_loaded_state_rejects_handler_file_path_mismatch() -> None:
    state = _beam_state(
        ((2.0, 1.0), (2.0, 1.0)),
        kinds=("fits", "fits"),
        handler_keys=("a", "b"),
    )
    assert state.handlers[0].file is not None
    forged_file = replace(
        state.handlers[0].file,
        resolved_path=Path("/tmp/radiosim-tier3h1-elsewhere.beamfits").resolve(
            strict=False
        ),
    )
    forged_handlers = (
        replace(state.handlers[0], file=forged_file),
        state.handlers[1],
    )

    with pytest.raises(ValueError, match="file path does not match"):
        replace(state, handlers=forged_handlers)


def test_homogeneous_cross_uses_baseline_product_harmonic_scale() -> None:
    state = _beam_state(((2.0, 1.0), (2.0, 1.0)), handler_keys=("a", "a"))

    requirement = _derive(state, (_baseline(0, 1),))

    assert requirement.product_feature_scale_rad == 1.0
    assert requirement.frequency_hz == FREQUENCIES[1]
    assert requirement.baseline_ant1 == AntennaId(0, "ANT0")
    assert requirement.baseline_ant2 == AntennaId(1, "ANT1")
    assert requirement.handler_id_p == requirement.handler_id_q
    assert requirement.handler_kind_p == "analytic"
    assert requirement.handler_kind_q == "analytic"
    assert requirement.metric_kind == "analytic_aperture_support"


def test_heterogeneous_analytic_uses_both_endpoint_scales() -> None:
    state = _beam_state(((1.0, 1.0), (2.0, 2.0)))

    requirement = _derive(state, (_baseline(0, 1),))

    assert requirement.product_feature_scale_rad == pytest.approx(4.0 / 3.0)


def test_highest_frequency_tightens_analytic_sampling() -> None:
    state = _beam_state(((4.0, 1.0), (2.0, 0.5)))

    requirement = _derive(state, (_baseline(0, 1),))

    assert requirement.frequency_hz == FREQUENCIES[1]
    assert requirement.product_feature_scale_rad == pytest.approx(2.0 / 3.0)


def test_only_selected_baselines_can_limit_sampling() -> None:
    state = _beam_state(((2.0, 2.0), (2.0, 2.0), (0.01, 0.01)))

    requirement = _derive(state, (_baseline(0, 1),))

    assert requirement.product_feature_scale_rad == 2.0
    assert requirement.baseline_ant2 == AntennaId(1, "ANT1")


def test_auto_only_selection_evaluates_every_selected_auto() -> None:
    state = _beam_state(((2.0, 2.0), (0.5, 0.5)))

    requirement = _derive(state, (_baseline(0, 0), _baseline(1, 1)))

    assert requirement.product_feature_scale_rad == 0.5
    assert requirement.baseline_ant1 == requirement.baseline_ant2
    assert requirement.baseline_ant1 == AntennaId(1, "ANT1")


def test_mixed_auto_and_cross_selection_uses_same_formula() -> None:
    state = _beam_state(((1.0, 1.0), (4.0, 4.0)))

    requirement = _derive(state, (_baseline(0, 0), _baseline(0, 1)))

    assert requirement.product_feature_scale_rad == 1.0
    assert requirement.baseline_ant1 == requirement.baseline_ant2


def test_shared_fits_uses_native_grid_representation_metric() -> None:
    state = _beam_state(
        ((0.6, 0.6), (0.6, 0.6)),
        kinds=("fits", "fits"),
        handler_keys=("shared", "shared"),
    )

    requirement = _derive(state, (_baseline(0, 1),))

    assert requirement.product_feature_scale_rad == pytest.approx(0.3)
    assert requirement.metric_kind == "native_grid_representation_bound"
    assert requirement.handler_id_p == requirement.handler_id_q
    assert requirement.handler_kind_p == "fits"
    assert requirement.handler_kind_q == "fits"


def test_distinct_fits_handlers_use_both_native_scales() -> None:
    state = _beam_state(
        ((0.6, 0.6), (0.3, 0.3)),
        kinds=("fits", "fits"),
    )

    requirement = _derive(state, (_baseline(0, 1),))

    assert requirement.product_feature_scale_rad == pytest.approx(0.2)
    assert requirement.handler_id_p != requirement.handler_id_q
    assert requirement.metric_kind == "native_grid_representation_bound"


def test_mixed_analytic_fits_product_retains_fits_metric() -> None:
    state = _beam_state(
        ((1.0, 0.5), (0.6, 0.6)),
        kinds=("analytic", "fits"),
    )

    requirement = _derive(state, (_baseline(0, 1),))

    assert requirement.frequency_hz == FREQUENCIES[1]
    assert requirement.product_feature_scale_rad == pytest.approx(3.0 / 8.0)
    assert requirement.handler_kind_p == "analytic"
    assert requirement.handler_kind_q == "fits"
    assert requirement.metric_kind == "native_grid_representation_bound"


def test_equal_scale_tie_uses_selected_baseline_then_frequency_order() -> None:
    state = _beam_state(((1.0, 1.0), (1.0, 1.0), (1.0, 1.0)))
    # Autocorrelations: a fringe would make the higher frequency limiting.
    baselines = (_baseline(0, 0), _baseline(1, 1))

    requirement = _derive(state, baselines)

    assert requirement.baseline_ant1 == baselines[0].ant1
    assert requirement.baseline_ant2 == baselines[0].ant2
    assert requirement.frequency_hz == FREQUENCIES[0]


@pytest.mark.parametrize(
    ("mutator", "match"),
    (
        (lambda state: (), "selected baseline"),
        (lambda state: (_baseline(0, 2),), "assignment"),
    ),
)
def test_empty_or_unmatched_selected_domain_raises(
    mutator,
    match: str,
) -> None:
    state = _beam_state(((1.0, 1.0), (1.0, 1.0)))

    with pytest.raises(BeamSamplingDerivationError, match=match):
        _derive(state, mutator(state))


def test_exact_frequency_lookup_has_no_nearest_fallback() -> None:
    state = _beam_state(((1.0, 1.0), (1.0, 1.0)))

    with pytest.raises(BeamSamplingDerivationError, match="frequency"):
        _derive(
            state,
            (_baseline(0, 1),),
            frequencies=(150_000_000.0,),
        )


def test_duplicate_selected_baseline_raises_typed_error() -> None:
    state = _beam_state(((1.0, 1.0), (1.0, 1.0)))
    baseline = _baseline(0, 1)

    with pytest.raises(BeamSamplingDerivationError, match="duplicate"):
        _derive(state, (baseline, baseline))


def test_noncanonical_selected_baseline_raises_typed_error() -> None:
    state = _beam_state(((1.0, 1.0), (1.0, 1.0)))
    canonical = _baseline(0, 1)
    forged = object.__new__(ResolvedBaseline)
    object.__setattr__(forged, "ant1", canonical.ant2)
    object.__setattr__(forged, "ant2", canonical.ant1)
    object.__setattr__(forged, "vector_enu_m", canonical.vector_enu_m)
    object.__setattr__(forged, "length_m", canonical.length_m)
    object.__setattr__(forged, "is_autocorrelation", canonical.is_autocorrelation)
    object.__setattr__(forged, "azimuth_deg", canonical.azimuth_deg)

    with pytest.raises(BeamSamplingDerivationError, match="baseline"):
        _derive(state, (forged,))


def test_nonincreasing_handler_scale_axis_raises_typed_error() -> None:
    state = _beam_state(((1.0, 1.0), (1.0, 1.0)))
    handler = state.handlers[0]
    object.__setattr__(
        handler,
        "voltage_feature_scale_by_frequency",
        tuple(reversed(handler.voltage_feature_scale_by_frequency)),
    )

    with pytest.raises(BeamSamplingDerivationError, match="beam_state"):
        _derive(state, (_baseline(0, 1),))


def test_loaded_assignment_order_disagreement_raises_typed_error() -> None:
    state = _beam_state(((1.0, 1.0), (1.0, 1.0)))
    object.__setattr__(
        state,
        "assignment_handler_ids",
        tuple(reversed(state.assignment_handler_ids)),
    )

    with pytest.raises(BeamSamplingDerivationError, match="beam_state"):
        _derive(state, (_baseline(0, 1),))


@pytest.mark.parametrize("invalid_scale", (0.0, -1.0, float("nan"), float("inf")))
def test_invalid_loaded_feature_scale_raises_typed_error(
    invalid_scale: float,
) -> None:
    state = _beam_state(((1.0, 1.0), (1.0, 1.0)))
    handler = state.handlers[0]
    object.__setattr__(
        handler,
        "voltage_feature_scale_by_frequency",
        ((FREQUENCIES[0], invalid_scale), (FREQUENCIES[1], 1.0)),
    )

    with pytest.raises(BeamSamplingDerivationError, match="feature scale"):
        _derive(state, (_baseline(0, 1),))


def test_forged_handler_identity_raises_typed_error() -> None:
    state = _beam_state(((1.0, 1.0), (1.0, 1.0)))
    forged = tuple(
        (antenna_id, "beam-9999-forgedvalue0")
        for antenna_id, _handler_id in state.assignment_handler_ids
    )
    object.__setattr__(state, "assignment_handler_ids", forged)

    with pytest.raises(BeamSamplingDerivationError, match="handler"):
        _derive(state, (_baseline(0, 1),))


@pytest.mark.parametrize(
    ("baselines", "frequencies", "actual_nside"),
    (
        ([_baseline(0, 1)], FREQUENCIES, 64),
        ((_baseline(0, 1),), list(FREQUENCIES), 64),
        ((_baseline(0, 1),), FREQUENCIES, True),
        ((_baseline(0, 1),), FREQUENCIES, 3),
    ),
)
def test_malformed_derivation_inputs_raise_typed_error(
    baselines: object,
    frequencies: object,
    actual_nside: object,
) -> None:
    state = _beam_state(((1.0, 1.0), (1.0, 1.0)))

    with pytest.raises(BeamSamplingDerivationError):
        _healpix_module().derive_beam_sampling_requirement(
            selected_baselines=baselines,
            beam_state=state,
            observation_frequencies_hz=frequencies,
            actual_nside=actual_nside,
            accuracy=1e-2,
        )


def test_requirement_is_frozen_owned_hashable_and_json_safe() -> None:
    state = _beam_state(((1.0, 1.0), (1.0, 1.0)))
    baseline = _baseline(0, 1)

    requirement = _derive(state, (baseline,))

    assert type(requirement.baseline_ant1) is AntennaId
    assert type(requirement.baseline_ant2) is AntennaId
    assert requirement.baseline_ant1 is not baseline.ant1
    assert requirement.baseline_ant2 is not baseline.ant2
    assert requirement.actual_pixel_scale_rad == float(hp.nside2resol(64))
    assert requirement.accuracy == 1e-2
    assert requirement.limiting_condition == "horizon"
    assert requirement.pixel_limit_rad == pytest.approx(0.03, rel=1e-15)
    assert hp.nside2resol(requirement.recommended_nside) <= (
        requirement.pixel_limit_rad
    )
    hash(requirement)
    json.dumps(requirement.to_snapshot(), allow_nan=False)
    with pytest.raises(FrozenInstanceError):
        requirement.actual_nside = 128


def test_requirement_rejects_inconsistent_public_state() -> None:
    state = _beam_state(((1.0, 1.0), (1.0, 1.0)))
    requirement = _derive(state, (_baseline(0, 1),))

    for changes in (
        {"actual_nside": 3},
        {"recommended_nside": 3},
        {"actual_pixel_scale_rad": requirement.actual_pixel_scale_rad * 2.0},
        {"pixel_limit_rad": requirement.pixel_limit_rad * 2.0},
        {"product_feature_scale_rad": float("nan")},
        {"fringe_scale_rad": None},
        {"fringe_scale_rad": 0.0},
        {"integrand_feature_scale_rad": requirement.product_feature_scale_rad},
        {"handler_id_p": ""},
        {"handler_id_p": "forged-handler"},
        {"handler_kind_p": "unknown"},
        {"metric_kind": "physical_bandwidth"},
        {"accuracy": 2e-2},
        {"accuracy": 1.0},
        {"limiting_condition": "aliasing"},
        {
            "handler_kind_p": "fits",
            "metric_kind": "analytic_aperture_support",
        },
        {
            "handler_kind_p": "analytic",
            "handler_kind_q": "analytic",
            "metric_kind": "native_grid_representation_bound",
        },
        {
            "baseline_ant1": AntennaId(2, "ANT2"),
            "baseline_ant2": AntennaId(1, "ANT1"),
        },
    ):
        with pytest.raises((TypeError, ValueError)):
            replace(requirement, **changes)


def _long_baseline(length_m: float) -> ResolvedBaseline:
    return ResolvedBaseline(
        AntennaId(0, "ANT0"),
        AntennaId(1, "ANT1"),
        (length_m, 0.0, 0.0),
        length_m,
        False,
        90.0,
    )


def test_a_long_baseline_s_fringe_limits_the_pixel() -> None:
    """The fringe's and the beam product's angular frequencies add."""
    state = _beam_state(((2.0, 2.0), (2.0, 2.0)), handler_keys=("a", "a"))
    length_m = 100.0

    requirement = _derive(state, (_baseline(0, 0), _long_baseline(length_m)))

    frequency = FREQUENCIES[1]
    waves = length_m * frequency / 299_792_458.0  # baseline in wavelengths
    assert requirement.frequency_hz == frequency
    assert requirement.baseline_ant2 == AntennaId(1, "ANT1")
    assert requirement.product_feature_scale_rad == 2.0
    assert requirement.fringe_scale_rad == pytest.approx(1.0 / waves, rel=1e-15)
    assert requirement.pixel_limit_rad == pytest.approx(
        1.0 / (0.5 + waves) / 2.0, rel=1e-15
    )
    assert requirement.limiting_condition == "aliasing"
    snapshot = requirement.to_snapshot()
    assert snapshot["fringe_scale_rad"] == requirement.fringe_scale_rad


def test_the_recommended_grid_resolves_the_fringe() -> None:
    """Pixel sum of a fringe over the sphere against ``4 pi sinc(2 b)``.

    At the NSIDE the beams alone ask for, the same sum is off by more than 1 % of
    the autocorrelation; at the recommended NSIDE by less than 1e-4.
    """
    state = _beam_state(((0.2, 0.2), (0.2, 0.2)), handler_keys=("a", "a"))
    waves = 62.5
    length_m = waves * 299_792_458.0 / FREQUENCIES[1]
    requirement = _derive(state, (_long_baseline(length_m),))
    beam_only = _derive(state, (_baseline(0, 0),)).recommended_nside
    assert beam_only == 64

    directions = np.random.default_rng(3).normal(size=(20, 3))
    directions /= np.linalg.norm(directions, axis=1)[:, None]

    def worst(nside: int) -> float:
        pixels = np.array(hp.pix2vec(nside, np.arange(hp.nside2npix(nside))))
        return max(
            abs(
                np.exp(-2j * np.pi * waves * (direction @ pixels)).mean()
                - np.sinc(2.0 * waves)
            )
            for direction in directions
        )

    assert worst(beam_only) > 1e-2
    assert worst(requirement.recommended_nside) < 1e-4


def test_autocorrelations_have_no_fringe() -> None:
    state = _beam_state(((1.0, 1.0), (1.0, 1.0)))

    requirement = _derive(state, (_baseline(0, 0),))

    assert requirement.fringe_scale_rad is None
    assert requirement.integrand_feature_scale_rad == 1.0
    json.dumps(requirement.to_snapshot(), allow_nan=False)


def test_limit_finer_than_retained_maximum_clamps_instead_of_failing() -> None:
    # A FITS-FITS product feature of 2e-5 rad asks for a 2.6e-6 rad pixel, finer
    # than NSIDE 65536 can provide. The advice is logging-only, so it clamps.
    state = _beam_state(
        ((4e-5, 4e-5), (4e-5, 4e-5)),
        kinds=("fits", "fits"),
        handler_keys=("a", "a"),
    )

    requirement = _derive(state, (_baseline(0, 1),))

    assert requirement.product_feature_scale_rad == pytest.approx(2e-5)
    assert hp.nside2resol(65536) > requirement.pixel_limit_rad
    assert requirement.recommended_nside == 65536
    assert requirement.recommended_nside_clamped is True
    assert requirement.to_snapshot()["recommended_nside_clamped"] is True


def test_representable_limit_is_not_marked_clamped() -> None:
    state = _beam_state(((1.0, 1.0), (1.0, 1.0)))

    requirement = _derive(state, (_baseline(0, 1),))

    assert requirement.recommended_nside_clamped is False
    assert requirement.to_snapshot()["recommended_nside_clamped"] is False


def test_requirement_rejects_inconsistent_clamp_flag() -> None:
    representable = _derive(_beam_state(((1.0, 1.0), (1.0, 1.0))), (_baseline(0, 1),))
    clamped = _derive(
        _beam_state(((4e-5, 4e-5), (4e-5, 4e-5))),
        (_baseline(0, 1),),
    )

    for requirement, changes in (
        (representable, {"recommended_nside_clamped": True}),
        (clamped, {"recommended_nside_clamped": False}),
        (clamped, {"recommended_nside": 32768}),
        (representable, {"recommended_nside_clamped": 1}),
    ):
        with pytest.raises((TypeError, ValueError)):
            replace(requirement, **changes)


def _pixel_sum_error(
    nside: int, diameter: float, baseline: np.ndarray, pole_at_zenith: bool
) -> float:
    """Pixel sum of Airy power times fringe over the hemisphere, minus the integral.

    Lengths in wavelengths, error over the autocorrelation. The integral is a
    Gauss-Legendre by uniform-azimuth product rule, so the horizon is an endpoint.
    """

    def integrate(xyz: np.ndarray, weight: Any) -> tuple[complex, float]:
        x = np.pi * diameter * np.hypot(xyz[0], xyz[1])
        power = np.ones_like(x)
        power[x > 0.0] = (2.0 * j1(x[x > 0.0]) / x[x > 0.0]) ** 2
        fringe = np.exp(-2j * np.pi * (baseline @ xyz))
        return complex(np.sum(power * fringe * weight)), float(np.sum(power * weight))

    node, weight = np.polynomial.legendre.leggauss(400)
    zenith_angle = (node + 1.0) * np.pi / 4.0
    azimuth = (np.arange(900) + 0.5) * 2.0 * np.pi / 900
    za, az = np.meshgrid(zenith_angle, azimuth, indexing="ij")
    grid = np.array([np.sin(za) * np.sin(az), np.sin(za) * np.cos(az), np.cos(za)])
    weights = weight[:, None] * np.sin(za) * np.pi / 4.0 * 2.0 * np.pi / 900
    exact, auto = integrate(grid.reshape(3, -1), weights.ravel())

    pixels = np.array(hp.pix2vec(nside, np.arange(hp.nside2npix(nside))))
    if not pole_at_zenith:  # the map as a site at latitude -30.7 deg sees it
        tilt = np.radians(90.0 + 30.7)
        turn = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, np.cos(tilt), np.sin(tilt)],
                [0.0, -np.sin(tilt), np.cos(tilt)],
            ]
        )
        pixels = turn @ pixels
    visible = pixels[:, pixels[2] > 0.0]
    total, _ = integrate(visible, hp.nside2pixarea(nside))
    return abs(total - exact) / auto


@pytest.mark.parametrize(
    ("condition", "diameter", "waves", "pole_at_zenith", "accuracy", "nside"),
    (
        ("aliasing", 5.0, 55.0, False, 1e-2, 128),
        ("grid_pole", 14.0, 0.0, True, 1e-2, 128),
        ("grid_pole", 20.0, 3.0, True, 1e-3, 512),
        ("horizon", 0.05, 0.0, True, 1e-2, 64),
    ),
)
def test_the_recommended_grid_meets_the_accuracy_and_the_next_coarser_does_not(
    condition: str,
    diameter: float,
    waves: float,
    pole_at_zenith: bool,
    accuracy: float,
    nside: int,
) -> None:
    """Each condition, in a case where it is needed."""
    scale = 1.0 / diameter
    state = _beam_state(((scale, scale), (scale, scale)), handler_keys=("a", "a"))
    length_m = waves * 299_792_458.0 / FREQUENCIES[0]
    baseline = _long_baseline(length_m) if waves else _baseline(0, 0)

    requirement = _derive(
        state, (baseline,), frequencies=FREQUENCIES[:1], accuracy=accuracy
    )

    assert requirement.limiting_condition == condition
    assert requirement.recommended_nside == nside
    vector = np.array([waves, 0.0, 0.0])
    assert _pixel_sum_error(nside, diameter, vector, pole_at_zenith) <= accuracy
    assert _pixel_sum_error(nside // 2, diameter, vector, pole_at_zenith) > accuracy


@pytest.mark.parametrize("accuracy", (1, 0.0, 9e-4, 0.11, float("nan"), None, "0.01"))
def test_accuracy_outside_the_measured_range_is_refused(accuracy: object) -> None:
    state = _beam_state(((1.0, 1.0), (1.0, 1.0)))

    with pytest.raises(BeamSamplingDerivationError, match="accuracy must be"):
        _derive(state, (_baseline(0, 1),), accuracy=accuracy)  # type: ignore[arg-type]
