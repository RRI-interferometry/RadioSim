"""m-mode refuses aperture-physics legs and surfaces until a test covers them.

``beams.aperture_physics`` support legs make the beam non-axisymmetric, and a
Zernike surface makes it non-axisymmetric (``m != 0``) or complex (``m = 0``);
no test checks the m-mode solver against such a beam.  Under
``execution.simulator: mmode`` the public ``Simulator.run()`` path refuses
them with ``mmode_aperture_physics`` before any solver computation, and
``radiosim validate`` reports it from the document.  A blockage with a central
shadow and no legs is real and axisymmetric; it still runs, and its m-mode
cube is checked here against the same run fed the closed-form annular-pupil
beam.

The expensive pipeline is replaced by a sentinel wherever only the gate is
under test.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from click.testing import CliRunner

from radiosim import Simulator
from radiosim.cli.main import cli
from radiosim.io.config_resolution import UnsupportedConfigError
from tests.fixtures.configs import valid_config_mapping, write_config_yaml
from tests.unit.test_simulator.test_mmode_public_capabilities import (
    PipelineReached,
    _mapping,  # pyright: ignore[reportPrivateUsage]
)

#: Written out here, not imported, so a reworded production message fails.
APERTURE_CODE = "mmode_aperture_physics"
APERTURE_MESSAGE = (
    "execution.simulator='mmode' does not yet support beams.aperture_physics "
    "support legs or a Zernike surface; use rime or remove them. A central "
    "blockage alone is supported."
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


def _refused(
    tmp_path: Path, calls: list[Any], mapping: dict[str, Any]
) -> UnsupportedConfigError:
    simulator = Simulator.from_mapping(mapping, base_dir=tmp_path)
    with pytest.raises(UnsupportedConfigError) as raised:
        simulator.run(progress=False)
    assert calls == []
    assert simulator.result is None
    return raised.value


def _only(error: UnsupportedConfigError) -> Any:
    matching = [issue for issue in error.issues if issue.code == APERTURE_CODE]
    assert len(matching) == 1, [issue.code for issue in error.issues]
    issue = matching[0]
    assert issue.path == "beams.aperture_physics"
    assert issue.stage == "unsupported"
    assert issue.message == APERTURE_MESSAGE
    return issue


@pytest.mark.parametrize(
    ("beams", "refused"),
    [
        (_beams(legs=_LEGS), "support legs at 0, 180 deg"),
        (_beams(legs=_LEGS[:1]), "support legs at 0 deg"),
        (_beams(central=None, modes=[_COMA]), "Zernike modes (n, m) (3, 1)"),
        (_beams(central=None, modes=[_DEFOCUS]), "Zernike modes (n, m) (2, 0)"),
        (
            _beams(legs=_LEGS, modes=[_COMA, _DEFOCUS]),
            "support legs at 0, 180 deg and Zernike modes (n, m) (2, 0), (3, 1)",
        ),
    ],
    ids=["two_legs", "one_leg", "coma", "defocus", "legs_and_surface"],
)
def test_aperture_legs_and_surfaces_are_refused_by_antenna_before_computation(
    tmp_path: Path,
    pipeline_sentinel: list[Any],
    beams: dict[str, Any],
    refused: str,
) -> None:
    error = _refused(tmp_path, pipeline_sentinel, _mmode_mapping(tmp_path, beams))
    issue = _only(error)
    assert issue.hint == (
        "2 antennas carry it: number 0 ('ANT0'), number 1 ('ANT1'); "
        f"refused: {refused}."
    )
    assert [i.code for i in error.issues] == [APERTURE_CODE]


def test_a_large_array_names_five_antennas_and_counts_the_rest(
    tmp_path: Path, pipeline_sentinel: list[Any]
) -> None:
    mapping = _mmode_mapping(tmp_path, _beams(modes=[_COMA]))
    rows = "".join(f"ANT{i} {i} 0 {14.0 * i} 0.0 0.0 14.0\n" for i in range(7))
    Path(mapping["instrument"]["source"]["path"]).write_text(
        "Name Number BeamID E N U Diameter\n" + rows
    )
    issue = _only(_refused(tmp_path, pipeline_sentinel, mapping))
    assert issue.hint == (
        "7 antennas carry it: number 0 ('ANT0'), number 1 ('ANT1'), "
        "number 2 ('ANT2'), number 3 ('ANT3'), number 4 ('ANT4'), and 2 more; "
        "refused: Zernike modes (n, m) (3, 1)."
    )


def test_the_aperture_refusal_joins_the_other_public_refusals(
    tmp_path: Path, pipeline_sentinel: list[Any]
) -> None:
    mapping = _mmode_mapping(tmp_path, _beams(legs=_LEGS))
    mapping["jones"] = {"G": {"amplitude_error": 0.02}}
    error = _refused(tmp_path, pipeline_sentinel, mapping)
    assert [i.code for i in error.issues] == [APERTURE_CODE, "mmode_public_jones"]


def test_a_central_blockage_alone_still_reaches_the_solver(
    tmp_path: Path, pipeline_sentinel: list[Any]
) -> None:
    simulator = Simulator.from_mapping(
        _mmode_mapping(tmp_path, _beams()), base_dir=tmp_path
    )
    with pytest.raises(PipelineReached):
        simulator.run(progress=False)
    assert len(pipeline_sentinel) == 1


def test_validate_refuses_aperture_legs_from_the_document(tmp_path: Path) -> None:
    config_path = write_config_yaml(
        tmp_path, _mmode_mapping(tmp_path, _beams(legs=_LEGS)), name="legs.yaml"
    )
    result = CliRunner().invoke(cli, ["validate", str(config_path)])
    assert result.exit_code == 1, result.output
    flattened = " ".join(result.output.split())
    assert APERTURE_MESSAGE in flattened
    assert "number 0 ('ANT0'), number 1 ('ANT1')" in flattened


def test_the_frozen_message_table_holds_the_stopgap_codes() -> None:
    from radiosim.io.config import MMODE_ISSUE_MESSAGES
    from radiosim.simulator import mmode

    assert MMODE_ISSUE_MESSAGES[APERTURE_CODE] == APERTURE_MESSAGE
    assert (
        MMODE_ISSUE_MESSAGES["mmode_point_morphology_malformed"]
        == mmode.MMODE_POINT_MORPHOLOGY_MALFORMED_MESSAGE
    )
    assert (
        MMODE_ISSUE_MESSAGES["mmode_point_morphology"]
        == mmode.MMODE_POINT_MORPHOLOGY_MESSAGE
    )


# --- the real solver: the exempted central blockage ---------------------------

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
            "frame_model": "radiosim.frozen-cirs-rigid-era.v1",
            "harmonic_convention": "radiosim.shaw-polarized-harmonics.v1",
            "lmax": 16,
            "mmax": 16,
            "quadrature_nside": 8,
            "working_memory_bytes": 1073741824,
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
