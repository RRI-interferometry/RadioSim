"""m-mode with aperture-physics beams: legs, surfaces and blockages run.

``beams.aperture_physics`` support legs make the beam non-axisymmetric, and a
Zernike surface makes it non-axisymmetric (``m != 0``) or complex (``m = 0``).
The m-mode kernel takes any scalar response ``e I2`` from the beam system, so
such beams reach the solver; here the horizon-free harmonic path is held to an
independent direct sum at machine precision for legs and a surface together
(the far field of a planar aperture depends on the direction cosines alone, so
the ablation's ``abs(alt)`` continuation of it is exact).  A blockage with a
central shadow is also checked against the closed-form annular-pupil beam.

The expensive pipeline is replaced by a sentinel wherever only the gate is
under test.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from click.testing import CliRunner

from radiosim import Simulator
from radiosim.cli.main import cli
from tests.fixtures.configs import valid_config_mapping, write_config_yaml
from tests.support import mmode_oracle as oracle
from tests.unit.test_core.test_mmode_receptor_frames import (
    MACHINE_LIMIT,
    mmode_mapping,
    oracle_sources,
)
from tests.unit.test_simulator.test_mmode_public_capabilities import (
    PipelineReached,
    _mapping,  # pyright: ignore[reportPrivateUsage]
)

_LEGS = [
    {"position_angle_deg": 0.0, "width_m": 0.3},
    {"position_angle_deg": 180.0, "width_m": 0.3},
]
_COMA = {"n": 3, "m": 1, "surface_height_coefficient_m": 0.0005}
_DEFOCUS = {"n": 2, "m": 0, "surface_height_coefficient_m": 0.0005}


@pytest.fixture
def pipeline_sentinel(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    from radiosim.core.mmode import solver

    calls: list[Any] = []

    def sentinel(request: Any) -> None:
        calls.append(request)
        raise PipelineReached

    monkeypatch.setattr(solver, "_mmode_pipeline", sentinel)
    return calls


def _beams(
    *,
    central: float | None = 0.15,
    legs: list[dict[str, float]] | None = None,
    modes: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    aperture: dict[str, Any] = {"normalization": "unmodified_ideal_aperture_v1"}
    if central is not None:
        aperture["blockage"] = {
            "central_diameter_ratio": central,
            "support_legs": legs or [],
        }
    if modes is not None:
        aperture["zernike_surface"] = {
            "convention": "radiosim.real_unit_rms_disk_surface_height.v1",
            "modes": modes,
        }
    return {
        "mode": "analytic",
        "model": {"kind": "circular_aperture", "taper": {"kind": "uniform"}},
        "aperture_physics": aperture,
    }


def _mmode_mapping(tmp_path: Path, beams: dict[str, Any]) -> dict[str, Any]:
    mapping = _mapping(tmp_path)
    mapping["beams"] = beams
    return mapping


@pytest.mark.parametrize(
    "beams",
    [
        _beams(legs=_LEGS),
        _beams(legs=_LEGS[:1]),
        _beams(central=None, modes=[_COMA]),
        _beams(central=None, modes=[_DEFOCUS]),
        _beams(legs=_LEGS, modes=[_COMA, _DEFOCUS]),
    ],
    ids=["two_legs", "one_leg", "coma", "defocus", "legs_and_surface"],
)
def test_aperture_legs_and_surfaces_reach_the_solver(
    tmp_path: Path, pipeline_sentinel: list[Any], beams: dict[str, Any]
) -> None:
    simulator = Simulator.from_mapping(
        _mmode_mapping(tmp_path, beams), base_dir=tmp_path
    )
    with pytest.raises(PipelineReached):
        simulator.run(progress=False)
    assert len(pipeline_sentinel) == 1


def test_validate_accepts_aperture_legs_under_mmode(tmp_path: Path) -> None:
    config_path = write_config_yaml(
        tmp_path, _mmode_mapping(tmp_path, _beams(legs=_LEGS)), name="legs.yaml"
    )
    result = CliRunner().invoke(cli, ["validate", str(config_path)])
    assert result.exit_code == 0, result.output
    assert "mmode_aperture_physics" not in result.output


def test_legs_and_a_surface_on_mmode_match_the_independent_direct_sum(
    tmp_path: Path,
) -> None:
    mapping = mmode_mapping(tmp_path, polarized=False)
    mapping["beams"] = _beams(legs=_LEGS, modes=[_COMA, _DEFOCUS])
    simulator = Simulator.from_mapping(mapping, base_dir=tmp_path)
    simulator.setup()
    request = simulator.build_solve_request()
    cube, info = oracle.mmode_horizon_free_cube(request, lmax=24, nside=16)
    expected = oracle.direct_oracle_cube(
        request,
        info["grid"],
        info["frame"],
        sources=oracle_sources(polarized=False),
        receptor_frame="celestial",
    )
    assert oracle.relative(cube, expected) < MACHINE_LIMIT
    # The legs and surface matter: without them the cube moves by over 1e-3.
    plain = mmode_mapping(tmp_path / "plain", polarized=False)
    plain["beams"] = {
        "mode": "analytic",
        "model": {"kind": "circular_aperture", "taper": {"kind": "uniform"}},
    }
    simulator = Simulator.from_mapping(plain, base_dir=tmp_path / "plain")
    simulator.setup()
    unblocked, _ = oracle.mmode_horizon_free_cube(
        simulator.build_solve_request(), lmax=24, nside=16
    )
    assert oracle.relative(unblocked, cube) > 1e-3
    assert math.isfinite(float(np.max(np.abs(cube))))


# --- the real solver: a central blockage ---------------------------

_C = 299792458.0
_D = 2.5
_EPS = 0.2


def _closed_form_annulus(altitude: np.ndarray, frequency_hz: float) -> np.ndarray:
    """``2 J1(x)/x - eps^2 2 J1(eps x)/(eps x)``, the uniform annular pupil.

    Normalised to the unmodified ideal disk, the ``unmodified_ideal_aperture_v1``
    literal; ``x = pi D cos(alt) / lambda``.
    """
    from scipy.special import j1

    x = np.pi * _D * np.cos(altitude) / (_C / frequency_hz)

    def airy(arg: np.ndarray) -> np.ndarray:
        out = np.ones_like(arg)
        nonzero = arg != 0.0
        out[nonzero] = 2.0 * j1(arg[nonzero]) / arg[nonzero]
        return out

    return airy(x) - _EPS**2 * airy(_EPS * x)


def _compact_mapping(tmp_path: Path) -> dict[str, Any]:
    """The qualified compact m-mode geometry with a centrally blocked pupil."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    mapping = valid_config_mapping(tmp_path)
    Path(mapping["instrument"]["source"]["path"]).write_text(
        "Name Number BeamID E N U Diameter\n"
        f"ANT0 0 0 0.0 0.0 0.0 {_D}\n"
        f"ANT1 1 0 4.0 0.0 0.0 {_D}\n"
    )
    mapping["instrument"]["default_diameter_m"] = _D
    mapping["beams"] = _beams(central=_EPS)
    mapping["obs_frequency"] = {
        "mode": "grid",
        "starting_frequency": 50.0,
        "frequency_interval": 1.0,
        "frequency_bandwidth": 2.0,
        "channel_width": 1.0,
        "frequency_unit": "MHz",
    }
    mapping["obs_time"] = {
        "mode": "full_sidereal",
        "start_time": "2025-01-01T00:00:00",
        "sidereal_samples": 49,
        "integration_fraction": 1.0,
    }
    mapping["sky_model"] = {
        "flux_unit": "Jy",
        "sources": [
            {
                "kind": "test_sources",
                "representation": "point_sources",
                "num_sources": 1,
                "distribution": "uniform",
                "seed": 1,
                "dec_deg": -75.0,
                "dec_range_deg": 0.0,
                "spectral_index": 0.0,
                "polarization_fraction": 0.0,
                "stokes_v_fraction": 0.0,
            }
        ],
    }
    mapping["execution"] = {
        **mapping["execution"],
        "simulator": "mmode",
        "sky_loading": {"executor": "thread", "max_workers": 1},
        "mmode": {
            "convention": "radiosim.mmode-forward.v1",
            "frame_model": "radiosim.frozen-cirs-rigid-era.v2",
            "harmonic_convention": "radiosim.shaw-polarized-harmonics.v2",
            "lmax": 16,
            "mmax": 15,
            "quadrature_nside": 8,
            "working_memory_bytes": 1073741824,
            "deficit_tolerance": "recorded_only",
        },
    }
    return mapping


@pytest.mark.integration
def test_a_central_blockage_mmode_run_matches_the_closed_form_annular_beam(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from radiosim.core.beam import runtime

    produced = np.asarray(
        Simulator.from_mapping(_compact_mapping(tmp_path / "a"), base_dir=tmp_path)
        .run(progress=False)
        .visibilities
    )

    def closed_form(self: Any, antenna_id: Any, **kwargs: Any) -> np.ndarray:
        altitude = np.asarray(kwargs["altitude_rad"], dtype=np.float64)
        e = _closed_form_annulus(altitude, float(kwargs["frequency_hz"]))
        jones = np.zeros((altitude.size, 2, 2), dtype=np.complex128)
        jones[:, 0, 0] = e
        jones[:, 1, 1] = e
        return jones

    # The closed form has no horizon cut of its own: the solver multiplies every
    # kernel by its own strict horizon factor, so the two runs differ only in
    # the beam values above the horizon.
    monkeypatch.setattr(runtime.BeamSystem, "evaluate_jones", closed_form)
    reference = np.asarray(
        Simulator.from_mapping(_compact_mapping(tmp_path / "b"), base_dir=tmp_path)
        .run(progress=False)
        .visibilities
    )
    scale = float(np.max(np.abs(reference)))
    assert scale > 0.0
    assert float(np.max(np.abs(produced - reference))) <= TOLERANCE_RELATIVE * scale


#: Measured on the parent commit ``2e1baec`` with this fixture (5.5 Jy source):
#: ``4.0e-15`` Jy, ``2.0e-15`` of the ``1.98`` Jy peak; the unblocked disk
#: against its closed form gives ``6.1e-16`` of its ``2.17`` Jy peak.  Ignoring
#: the blockage changes the cube by up to ``0.193`` Jy, ``9.7e-2`` of the peak.
TOLERANCE_RELATIVE = 1e-14
