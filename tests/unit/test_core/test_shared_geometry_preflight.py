"""The ``array_reference`` tolerances of a ``rime`` run are applied before it solves.

``refuse_shared_geometry_before_solve`` runs the checks that ``P``, ``T`` and ``Z``
make inside ``compute_jones_batch`` over every time sample first.  Each test that
refuses compares the refusal made before the solve with the one the solve itself
makes when that pass is switched off: the same text means the same refusal, at
the same directions, time sample, antenna and bound.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import astropy.units as u
import numpy as np
import pytest
from astropy.coordinates import AltAz, EarthLocation, SkyCoord
from astropy.time import Time

from radiosim import Simulator
from radiosim.core import shared_geometry_preflight
from radiosim.core.jones_errors import InvalidJonesConfigError
from radiosim.core.receptor import InvalidReceptorConfigError
from tests.fixtures.configs import (
    hybrid_config_mapping,
    valid_config_mapping,
    visibility_section,
)

SITE = EarthLocation.from_geodetic(21.4283 * u.deg, -30.72152 * u.deg, 1051.69 * u.m)
START = Time("2025-01-01T00:00:00", scale="utc")
LAYOUT = (
    "Name Number BeamID E N U Diameter\n"
    "ANT0 0 0 0.0 0.0 0.0 14.0\n"
    "ANT1 1 0 5000.0 0.0 0.0 14.0\n"
)
TANGENT_FRAME = {
    "schema_version": "radiosim.sky-tangent-polarization.v1",
    "coordinate_frame": "icrs",
    "axes": "north_east",
    "position_angle": "north_through_east",
    "linear_complex": "q_plus_i_u",
    "stokes_v": "iau_incoming_r_minus_l",
}
T_BLOCK = {
    "zenith_delay": {"kind": "explicit", "zenith_hydrostatic_delay_m": 2.3},
    "mapping_function": "simple",
    "minimum_elevation_deg": 0.0,
}
Z_BLOCK = {
    "tec": {"kind": "constant", "vertical_tec_tecu": 10.0},
    "minimum_elevation_deg": 0.0,
}


def _shared(block: dict[str, Any], **tolerance: float) -> dict[str, Any]:
    return {
        **block,
        "antenna_geometry": "array_reference",
        "array_reference_tolerance": tolerance,
    }


def _frame(tolerance: float) -> dict[str, Any]:
    return {
        "frame": "ludwig3",
        "antenna_geometry": "array_reference",
        "array_reference_tolerance": {"frame_angle_rad": tolerance},
    }


def _icrs(alt_deg: float, az_deg: float) -> tuple[float, float]:
    source = SkyCoord(
        alt=alt_deg * u.deg,
        az=az_deg * u.deg,
        frame=AltAz(obstime=START, location=SITE, pressure=0 * u.hPa),
    ).transform_to("icrs")
    return float(source.ra.deg), float(source.dec.deg)


def _point_document(
    work: Path,
    *,
    samples: int = 1,
    gaussian: bool = False,
    source_deg: tuple[float, float] = (40.0, 100.0),
    **sections: Any,
) -> dict[str, Any]:
    """A 5 km East pair, one polarized source (a 1 deg Gaussian if asked)."""
    work.mkdir(parents=True, exist_ok=True)
    ra, dec = _icrs(*source_deg)
    header = (
        "# (Name, Type, Ra, Dec, I, Q, U, V, ReferenceFrequency='100000000.0', "
        "SpectralIndex='[]'"
    )
    if gaussian:
        line = (
            f"S, GAUSSIAN, {ra!r}deg, {dec!r}deg, 1.0, 0.6, 0.3, 0.1, , [0.0], "
            "3600.0, 1800.0, 30.0"
        )
        header += ", MajorAxis, MinorAxis, Orientation) = format"
    else:
        line = f"S, POINT, {ra!r}deg, {dec!r}deg, 1.0, 0.6, 0.3, 0.1, , [0.0]"
        header += ") = format"
    sky = work / "one.skymodel"
    sky.write_text(f"{header}\n\n{line}\n")
    layout = work / "pair.txt"
    layout.write_text(LAYOUT)
    visibility = visibility_section("point_sources")
    if gaussian:
        visibility["gaussian_source_model"] = "sphere_exact"
    mapping = valid_config_mapping(
        work,
        frequency={
            "mode": "explicit",
            "channel_frequencies_hz": [1.0e8],
            "channel_widths_hz": [1.0e5],
        },
        obs_time={
            "start_time": "2025-01-01T00:00:00",
            "duration_seconds": 600.0 * samples,
            "time_step_seconds": 600.0,
            "exposure_rule": "full_cadence",
        },
        baseline_selection={"correlations": "cross"},
        visibility=visibility,
        **sections,
    )
    mapping["instrument"]["source"]["path"] = str(layout)
    source: dict[str, Any] = {
        "kind": "bbs",
        "filename": str(sky),
        "tangent_polarization_frame": TANGENT_FRAME,
    }
    if gaussian:
        source["gaussian_shape_frame"] = "source"
    mapping["sky_model"]["sources"] = [source]
    mapping["receptors"] = mapping.get("receptors") or {"frame": "celestial"}
    return mapping


def _sky_document(work: Path, component: str, **sections: Any) -> dict[str, Any]:
    """The shared hybrid fixture's sky, on the 5 km pair."""
    work.mkdir(parents=True, exist_ok=True)
    mapping = hybrid_config_mapping(work, component=component, **sections)
    layout = work / "pair.txt"
    layout.write_text(LAYOUT)
    mapping["instrument"]["source"]["path"] = str(layout)
    mapping["receptors"] = mapping.get("receptors") or {"frame": "celestial"}
    return mapping


def _never_solved(**_: Any) -> Any:
    raise AssertionError("the run reached solve_sky")


def _skip_preflight(**_: Any) -> None:
    return None


def _refusal_before_and_during(
    monkeypatch: pytest.MonkeyPatch,
    mapping: dict[str, Any],
    work: Path,
    error: type[Exception],
) -> tuple[str, str]:
    """Return the refusal made before the solve, and the one made inside it."""
    with monkeypatch.context() as patched:
        patched.setattr("radiosim.core.hybrid.solve_sky", _never_solved)
        with pytest.raises(error) as before:
            Simulator.from_mapping(mapping, base_dir=work).run(progress=False)
    with monkeypatch.context() as patched:
        patched.setattr(
            shared_geometry_preflight,
            "refuse_shared_geometry_before_solve",
            _skip_preflight,
        )
        with pytest.raises(error) as during:
            Simulator.from_mapping(mapping, base_dir=work).run(progress=False)
    return str(before.value), str(during.value)


_SHARED = "antenna_geometry: 'array_reference'"
_FLOOR = "minimum_elevation_deg=10.0"
_LOW = (3.0, 100.0)


def _floored(block: dict[str, Any]) -> dict[str, Any]:
    return {**block, "minimum_elevation_deg": 10.0}


_CASES: dict[str, tuple[Callable[[Path], dict[str, Any]], type[Exception], str]] = {
    # The elevation floor comes before the tolerance, as in compute_jones_batch.
    "T floor": (
        lambda work: _point_document(
            work,
            source_deg=_LOW,
            jones={"T": _shared(_floored(T_BLOCK), slant_delay_m=1e-9)},
        ),
        InvalidJonesConfigError,
        _FLOOR,
    ),
    "Z floor": (
        lambda work: _point_document(
            work,
            source_deg=_LOW,
            jones={"Z": _shared(_floored(Z_BLOCK), slant_tec_tecu=1e-9)},
        ),
        InvalidJonesConfigError,
        _FLOOR,
    ),
    # A per_antenna T's floor, at the reference antenna, before Z's tolerance
    # at the other one.
    "per_antenna T floor, shared Z": (
        lambda work: _point_document(
            work,
            source_deg=_LOW,
            jones={
                "T": {**_floored(T_BLOCK), "antenna_geometry": "per_antenna"},
                "Z": _shared(Z_BLOCK, slant_tec_tecu=1e-12),
            },
        ),
        InvalidJonesConfigError,
        _FLOOR,
    ),
    # The chain from the sky inward: Z before T before P.
    "point Z, T and frame": (
        lambda work: _point_document(
            work,
            receptors=_frame(1e-12),
            jones={
                "T": _shared(T_BLOCK, slant_delay_m=1e-12),
                "Z": _shared(Z_BLOCK, slant_tec_tecu=1e-12),
            },
        ),
        InvalidJonesConfigError,
        "jones.Z.antenna_geometry",
    ),
    "point T": (
        lambda work: _point_document(
            work, jones={"T": _shared(T_BLOCK, slant_delay_m=1e-12)}
        ),
        InvalidJonesConfigError,
        _SHARED,
    ),
    "point Z": (
        lambda work: _point_document(
            work, jones={"Z": _shared(Z_BLOCK, slant_tec_tecu=1e-12)}
        ),
        InvalidJonesConfigError,
        _SHARED,
    ),
    "point frame": (
        lambda work: _point_document(work, receptors=_frame(1e-12)),
        InvalidReceptorConfigError,
        _SHARED,
    ),
    "sphere_exact Gaussian T": (
        lambda work: _point_document(
            work,
            gaussian=True,
            source_deg=(10.0, 100.0),
            jones={"T": _shared(T_BLOCK, slant_delay_m=1e-12)},
        ),
        InvalidJonesConfigError,
        _SHARED,
    ),
    "healpix T": (
        lambda work: _sky_document(
            work, "healpix", jones={"T": _shared(T_BLOCK, slant_delay_m=1e-12)}
        ),
        InvalidJonesConfigError,
        _SHARED,
    ),
    "hybrid Z": (
        lambda work: _sky_document(
            work, "hybrid", jones={"Z": _shared(Z_BLOCK, slant_tec_tecu=1e-12)}
        ),
        InvalidJonesConfigError,
        _SHARED,
    ),
    "hybrid frame": (
        lambda work: _sky_document(work, "hybrid", receptors=_frame(1e-12)),
        InvalidReceptorConfigError,
        _SHARED,
    ),
}


@pytest.mark.parametrize("case", sorted(_CASES))
def test_the_refusal_comes_before_the_solve_and_reads_as_the_solve_s(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    build, error, expected = _CASES[case]
    before, during = _refusal_before_and_during(
        monkeypatch, build(tmp_path), tmp_path, error
    )
    assert expected in before
    assert before == during


def test_the_check_reads_the_sphere_exact_nodes_not_the_centres(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A 1 degree Gaussian 10 degrees up has nodes below its centre."""
    block = {"T": _shared(T_BLOCK, slant_delay_m=1e-12)}
    gaussian, _ = _refusal_before_and_during(
        monkeypatch,
        _point_document(
            tmp_path / "g", gaussian=True, source_deg=(10.0, 100.0), jones=block
        ),
        tmp_path / "g",
        InvalidJonesConfigError,
    )
    point, _ = _refusal_before_and_during(
        monkeypatch,
        _point_document(tmp_path / "p", source_deg=(10.0, 100.0), jones=block),
        tmp_path / "p",
        InvalidJonesConfigError,
    )

    def bound(text: str) -> float:
        found = re.search(r"can be off by ([0-9.e+-]+) m", text)
        assert found is not None, text
        return float(found.group(1))

    assert bound(gaussian) > 1.05 * bound(point)


def test_a_late_time_sample_is_refused_before_the_first_one_is_solved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A setting source: the tolerance covers sample 0 and not a later one."""

    def document(tolerance: float, name: str) -> dict[str, Any]:
        return _point_document(
            tmp_path / name,
            samples=4,
            source_deg=(15.0, 250.0),
            jones={"T": _shared(T_BLOCK, slant_delay_m=tolerance)},
        )

    first, _ = _refusal_before_and_during(
        monkeypatch,
        document(1e-12, "strict"),
        tmp_path / "strict",
        InvalidJonesConfigError,
    )
    assert "at time sample 0" in first
    found = re.search(r"can be off by ([0-9.e+-]+) m", first)
    assert found is not None
    # The printed bound is rounded up, so it covers sample 0.
    before, during = _refusal_before_and_during(
        monkeypatch,
        document(float(found.group(1)), "late"),
        tmp_path / "late",
        InvalidJonesConfigError,
    )
    sample = re.search(r"at time sample (\d+)", before)
    assert sample is not None and int(sample.group(1)) > 0
    assert before == during


def test_an_accepted_run_is_the_same_with_and_without_the_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """All three shared geometries, loose tolerances, both sky components."""
    calls: list[str] = []
    real = shared_geometry_preflight.refuse_shared_geometry_before_solve

    def spy(**arguments: Any) -> None:
        calls.append(arguments["sky_representation"])
        real(**arguments)

    def run(name: str, check: Callable[..., None]) -> Any:
        mapping = _sky_document(
            tmp_path / name,
            "hybrid",
            receptors=_frame(1.0),
            jones={
                "T": _shared(T_BLOCK, slant_delay_m=1e3),
                "Z": _shared(Z_BLOCK, slant_tec_tecu=1e3),
            },
        )
        with monkeypatch.context() as patched:
            patched.setattr(
                shared_geometry_preflight, "refuse_shared_geometry_before_solve", check
            )
            return Simulator.from_mapping(mapping, base_dir=tmp_path / name).run(
                progress=False
            )

    checked = run("checked", spy)
    unchecked = run("unchecked", _skip_preflight)
    assert calls == ["hybrid"]
    assert checked.visibilities.tobytes() == unchecked.visibilities.tobytes()
    assert checked.scientific_sha256 == unchecked.scientific_sha256
    assert np.isfinite(checked.visibilities).all()


def test_a_run_without_shared_geometry_reads_no_direction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_component(*_: Any, **__: Any) -> None:
        raise AssertionError("the check read a sky component")

    monkeypatch.setattr(shared_geometry_preflight, "_check_component", no_component)
    mapping = _point_document(
        tmp_path, jones={"T": {**T_BLOCK, "antenna_geometry": "per_antenna"}}
    )
    Simulator.from_mapping(mapping, base_dir=tmp_path).run(progress=False)
