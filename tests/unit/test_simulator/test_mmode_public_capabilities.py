"""Public m-mode requests reject inputs its numerical path cannot consume.

The expensive pipeline is replaced by a sentinel, not by a simulated result.
Every rejection must therefore happen before numerical work and leave the
public result unpublished. Configuration, setup, sky materialization, and beam
resolution remain production paths.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from radiosim import Simulator
from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky import SkyModel
from radiosim.core.sky.containers import (
    PointPolarization,
    PointSourceData,
    PointSpectrum,
)
from radiosim.core.sky.containers.point import (
    PointPiecewiseSpectrum,
    PointPolarizationTable,
)
from radiosim.io.config_resolution import UnsupportedConfigError
from tests.fixtures.configs import valid_config_mapping


class PipelineReached(Exception):
    """Witness that a supported public request reached numerical work."""


@pytest.fixture
def pipeline_sentinel(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    from radiosim.core.mmode import solver

    calls: list[Any] = []

    def sentinel(request: Any) -> None:
        calls.append(request)
        raise PipelineReached

    monkeypatch.setattr(solver, "_mmode_pipeline", sentinel)
    return calls


def _mapping(tmp_path: Path) -> dict[str, Any]:
    mapping = valid_config_mapping(
        tmp_path,
        execution={
            "simulator": "mmode",
            "sky_loading": {"executor": "thread", "max_workers": 1},
            "mmode": {
                "convention": "radiosim.mmode-forward.v1",
                "frame_model": "radiosim.frozen-cirs-rigid-era.v1",
                "harmonic_convention": "radiosim.shaw-polarized-harmonics.v2",
                "lmax": 4,
                "mmax": 4,
                "quadrature_nside": 8,
                "working_memory_bytes": 1073741824,
            },
        },
    )
    mapping["obs_time"] = {
        "mode": "full_sidereal",
        "start_time": "2025-01-01T00:00:00",
        "sidereal_samples": 97,
        "integration_fraction": 1.0,
    }
    # Polarized m-mode runs, like rime ones, must name the receptor frame.
    mapping["receptors"] = {**(mapping.get("receptors") or {}), "frame": "celestial"}
    return mapping


def _sky(spectrum_kind: str) -> SkyModel:
    kwargs: dict[str, Any] = {}
    q = np.array([0.0])
    u = np.array([0.0])
    v = np.array([0.0])
    if spectrum_kind.startswith("sampled"):
        sampled: dict[str, Any] = {
            "flux": np.array([[1.0], [2.0], [3.0]]),
            "frequencies": np.array([100e6, 101e6, 102e6]),
        }
        if spectrum_kind in {"sampled_q", "sampled_u"}:
            sampled["stokes_q"] = np.full(
                (3, 1), 0.1 if spectrum_kind == "sampled_q" else 0.0
            )
            sampled["stokes_u"] = np.full(
                (3, 1), 0.2 if spectrum_kind == "sampled_u" else 0.0
            )
        if spectrum_kind == "sampled_v":
            sampled["stokes_v"] = np.full((3, 1), 0.3)
        if spectrum_kind == "sampled_zero":
            sampled["flux"] = np.zeros((3, 1))
        kwargs["spectrum"] = PointSpectrum(**sampled)
    elif spectrum_kind == "polynomial":
        kwargs["spectral_coeffs"] = np.array([[-0.7, 0.2]])
    elif spectrum_kind == "zero_polynomial":
        kwargs["spectral_coeffs"] = np.zeros((1, 2))
    elif spectrum_kind == "ordinary_polynomial":
        kwargs["spectral_coeffs"] = np.array([[1.0, -0.2]])
        kwargs["ordinary_polynomial_mask"] = np.array([True])
    elif spectrum_kind == "one_coefficient_power_law":
        kwargs["spectral_coeffs"] = np.array([[-0.7]])
    elif spectrum_kind in {"rotation_measure", "zero_rotation_measure"}:
        kwargs["polarization"] = PointPolarization(
            rotation_measure=np.array(
                [1.0 if spectrum_kind == "rotation_measure" else 0.0]
            )
        )
        q = np.array([0.1])
    elif spectrum_kind == "constant_stokes":
        q, u, v = np.array([0.1]), np.array([0.2]), np.array([0.3])
    elif spectrum_kind == "piecewise":
        # The reference 100 MHz lies in the middle segment, index -0.7.
        kwargs["piecewise"] = PointPiecewiseSpectrum.from_rows(
            [[80e6, 120e6]], [[-0.3, -0.7, -1.1]]
        )
        q = np.array([0.1])
    elif spectrum_kind == "validity_bounds":
        kwargs["piecewise"] = PointPiecewiseSpectrum.from_rows(
            [[]], [[]], lower_bound_hz=[50e6], upper_bound_hz=[300e6]
        )
    elif spectrum_kind == "polarization_table":
        kwargs["polarization_table"] = PointPolarizationTable.from_rows(
            [[50e6, 300e6]], [[0.1, 0.2]], [[0.0, 0.1]], [[0.0, 0.0]], ["intrinsic"]
        )
        kwargs["polarization"] = PointPolarization(rotation_measure=np.array([2.0]))
    else:
        assert spectrum_kind == "power_law"
    return SkyModel(
        point=PointSourceData(
            ra_rad=np.deg2rad(np.array([20.0])),
            dec_rad=np.deg2rad(np.array([-75.0])),
            flux=np.array([5.0]),
            spectral_index=np.array([-0.7]),
            stokes_q=q,
            stokes_u=u,
            stokes_v=v,
            ref_freq=np.array([100e6]),
            **kwargs,
        ),
        reference_frequency=100e6,
        precision=PrecisionConfig.double(),
    )


def _load_sky(monkeypatch: pytest.MonkeyPatch, sky: SkyModel) -> None:
    """Supply a real payload at the loader boundary, retaining preparation."""
    from radiosim.core.sky.operations import parallel

    def load(method_name: str, kwargs: dict[str, Any], offline: bool) -> SkyModel:
        assert method_name == "test_sources"
        assert offline is True
        return sky

    monkeypatch.setattr(parallel, "_run_one_loader", load)


def _assert_rejected(
    simulator: Simulator,
    pipeline_calls: list[Any],
    *,
    code: str,
    path: str,
) -> None:
    with pytest.raises(UnsupportedConfigError) as raised:
        simulator.run(progress=False)
    matching = [issue for issue in raised.value.issues if issue.code == code]
    assert matching
    assert all(issue.stage == "unsupported" for issue in matching)
    assert any(issue.path.startswith(path) for issue in matching)
    if code != "mmode_public_beam":
        assert all("rime" in issue.message for issue in matching)
    assert pipeline_calls == []
    assert simulator.result is None


_JONES_CASES = {
    "G": {"amplitude_error": 0.02},
    "B": {"model": {"kind": "polynomial", "coefficients": [1.0, 0.0, -0.05]}},
    "Rc": {"amplitude": 0.02, "cable_delay_s": 1.5e-7},
    "Kd": {"reference_frequency_hz": 0.0, "delay_s": 2.0e-9},
    "X": {"reference_frequency_hz": 0.0, "phase_rad": 0.35},
    "D": {"d_terms": {"kind": "explicit", "d0": [0.02, 0.0], "d1": [0.0, 0.02]}},
    "T": {
        "zenith_delay": {
            "kind": "saastamoinen",
            "wet_model": "explicit",
            "zenith_wet_delay_m": 0.1,
        },
        "surface_meteorology": {
            "pressure_hpa": 1013.25,
            "temperature_k": 288.15,
            "relative_humidity_percent": 0.0,
            "saturation_vapour_pressure": "itu_r_p453_water",
            "temperature_lapse_rate_k_per_km": 6.5,
        },
        "geoid_undulation_m": 0.0,
        "mapping_function": "niell",
        "antenna_geometry": "array_reference",
        "array_reference_tolerance": {"slant_delay_m": 1e-3},
        "minimum_elevation_deg": 1.0,
    },
    "Z": {
        "tec": {"kind": "constant", "vertical_tec_tecu": 12.0},
        "antenna_geometry": "array_reference",
        "array_reference_tolerance": {"slant_tec_tecu": 1e-2},
        "minimum_elevation_deg": 1.0,
    },
    "M": {"matrix": [[[1.04, 0.0], [0.98, 0.02]], [[0.98, -0.02], [0.96, 0.0]]]},
    "Q": {"bandwidth_smearing": True, "time_smearing": False},
}

#: The cases above whose values are complex, and so need jones.value_convention.
_COMPLEX_JONES_CASES = frozenset({"X", "D", "M"})


@pytest.mark.parametrize("term", _JONES_CASES)
def test_mmode_rejects_each_resolved_optional_jones_term_before_computation(
    tmp_path: Path,
    pipeline_sentinel: list[Any],
    term: str,
) -> None:
    mapping = _mapping(tmp_path)
    mapping["jones"] = {term: _JONES_CASES[term]}
    if term in _COMPLEX_JONES_CASES:
        mapping["jones"]["value_convention"] = "casa_disk"
    simulator = Simulator.from_mapping(mapping, base_dir=tmp_path)
    _assert_rejected(
        simulator, pipeline_sentinel, code="mmode_public_jones", path="jones"
    )
    inventory = simulator.jones_terms
    terms = inventory.chain_terms + inventory.baseline_terms
    assert any(resolved.name == term for resolved in terms)


@pytest.mark.parametrize(
    "spectrum_kind",
    [
        "sampled_i",
        "sampled_q",
        "sampled_u",
        "sampled_v",
        "sampled_zero",
        "polynomial",
        "zero_polynomial",
        "ordinary_polynomial",
    ],
)
def test_mmode_rejects_unsupported_resolved_spectra_before_computation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pipeline_sentinel: list[Any],
    spectrum_kind: str,
) -> None:
    _load_sky(monkeypatch, _sky(spectrum_kind))
    simulator = Simulator.from_mapping(_mapping(tmp_path), base_dir=tmp_path)
    _assert_rejected(
        simulator, pipeline_sentinel, code="mmode_public_spectrum", path="sky_model"
    )


def test_the_spectrum_refusal_names_every_refused_form() -> None:
    """The message names the three refused forms, ordinary polynomials included."""
    from radiosim.core.mmode.solver import MMODE_PUBLIC_SPECTRUM_MESSAGE

    for form in ("sampled", "log-polynomial", "ordinary-polynomial"):
        assert form in MMODE_PUBLIC_SPECTRUM_MESSAGE
    assert "rime" in MMODE_PUBLIC_SPECTRUM_MESSAGE


@pytest.mark.parametrize(
    "spectrum_kind",
    [
        "power_law",
        "one_coefficient_power_law",
        "zero_rotation_measure",
        "rotation_measure",
        "constant_stokes",
        "piecewise",
        "validity_bounds",
        "polarization_table",
    ],
)
def test_mmode_keeps_supported_point_spectra_and_stokes_on_the_public_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pipeline_sentinel: list[Any],
    spectrum_kind: str,
) -> None:
    _load_sky(monkeypatch, _sky(spectrum_kind))
    simulator = Simulator.from_mapping(_mapping(tmp_path), base_dir=tmp_path)
    with pytest.raises(PipelineReached):
        simulator.run(progress=False)
    assert len(pipeline_sentinel) == 1
    assert simulator.result is None


def test_mmode_rejects_a_squinted_beam_before_computation(
    tmp_path: Path,
    pipeline_sentinel: list[Any],
) -> None:
    mapping = _mapping(tmp_path)
    mapping["beams"]["squint"] = {
        "default": {
            "convention": "differential_pointing_exact_v1",
            "reference_frequency_hz": 100e6,
            "per_feed_offset_deg_at_reference": 0.5,
            "mechanical_feed_position_angle_deg": 90.0,
            "positive_native_feed": "x",
        }
    }
    simulator = Simulator.from_mapping(mapping, base_dir=tmp_path)
    _assert_rejected(
        simulator, pipeline_sentinel, code="mmode_public_beam", path="beams"
    )


@pytest.mark.parametrize("variant", ["shared_fits", "per_antenna_fits", "mixed"])
def test_mmode_takes_full_efield_fits_beams_on_the_public_path(
    tmp_path: Path,
    pipeline_sentinel: list[Any],
    variant: str,
) -> None:
    from tests.fixtures.beamfits import (
        FULL_EFIELD_NORMALIZATION,
        fits_beams_block,
        write_efield_beamfits,
    )

    mapping = _mapping(tmp_path)
    written = write_efield_beamfits(tmp_path / "beam")
    mapping["beams"] = _fits_assignments(
        variant,
        fits_beams_block(written.path, normalization=FULL_EFIELD_NORMALIZATION),
    )
    if variant == "mixed":
        # A scalar antenna beside full-efield ones is rotated unlike them, so
        # the receptor frame must be named even for an unpolarized sky.
        mapping["receptors"] = {**mapping.get("receptors", {}), "frame": "celestial"}
    simulator = Simulator.from_mapping(mapping, base_dir=tmp_path)
    with pytest.raises(PipelineReached):
        simulator.run(progress=False)
    assert len(pipeline_sentinel) == 1


def _fits_assignments(mode: str, shared: dict[str, Any]) -> dict[str, Any]:
    if mode == "shared_fits":
        return shared
    return {
        "mode": mode,
        "assignments": [
            {
                "antenna": {"kind": "number", "number": number},
                "beam": (
                    {"kind": "analytic"}
                    if mode == "mixed" and number == 0
                    else shared["beam"]
                ),
            }
            for number in (0, 1)
        ],
    }


@pytest.mark.parametrize("mode", ["shared_fits", "per_antenna_fits", "mixed"])
def test_mmode_keeps_scalar_fits_beams_on_the_public_path(
    tmp_path: Path, pipeline_sentinel: list[Any], mode: str
) -> None:
    from tests.fixtures.beamfits import fits_beams_block, write_scalar_efield_beamfits

    written = write_scalar_efield_beamfits(tmp_path / "beam")
    mapping = _mapping(tmp_path)
    mapping["beams"] = _fits_assignments(
        mode,
        fits_beams_block(
            written.path,
            normalization="peak",
            time_convention="exp_plus_i_omega_t",
        ),
    )
    simulator = Simulator.from_mapping(mapping, base_dir=tmp_path)
    with pytest.raises(PipelineReached):
        simulator.run(progress=False)
    assert len(pipeline_sentinel) == 1
    assert simulator.result is None


def test_mmode_aggregates_unsupported_inputs_before_computation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pipeline_sentinel: list[Any],
) -> None:
    _load_sky(monkeypatch, _sky("polynomial"))
    mapping = _mapping(tmp_path)
    mapping["jones"] = {"G": _JONES_CASES["G"]}
    mapping["beams"]["squint"] = {
        "default": {
            "convention": "differential_pointing_exact_v1",
            "reference_frequency_hz": 100e6,
            "per_feed_offset_deg_at_reference": 0.5,
            "mechanical_feed_position_angle_deg": 90.0,
            "positive_native_feed": "x",
        }
    }
    simulator = Simulator.from_mapping(mapping, base_dir=tmp_path)
    with pytest.raises(UnsupportedConfigError) as raised:
        simulator.run(progress=False)
    assert [issue.code for issue in raised.value.issues] == [
        "mmode_public_beam",
        "mmode_public_jones",
        "mmode_public_spectrum",
    ]
    assert [issue.path for issue in raised.value.issues] == [
        "beams",
        "jones",
        "sky_model",
    ]
    assert all(issue.stage == "unsupported" for issue in raised.value.issues)
    assert pipeline_sentinel == []
    assert simulator.result is None


@pytest.mark.parametrize("spectrum_kind", ["sampled_i", "rotation_measure"])
def test_rime_still_consumes_richer_spectra(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pipeline_sentinel: list[Any],
    spectrum_kind: str,
) -> None:
    _load_sky(monkeypatch, _sky(spectrum_kind))
    mapping = valid_config_mapping(
        tmp_path,
        execution={"sky_loading": {"executor": "thread", "max_workers": 1}},
    )
    mapping.setdefault("receptors", {})["frame"] = "celestial"
    simulator = Simulator.from_mapping(mapping, base_dir=tmp_path)
    result = simulator.run(progress=False)
    assert result is simulator.result
    assert np.any(np.abs(result.visibilities) > 0.0)
    assert pipeline_sentinel == []
