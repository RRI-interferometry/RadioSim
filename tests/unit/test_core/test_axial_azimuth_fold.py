"""A baseline's axial azimuth is folded into ``[0, 180)`` and never equals 180.

The azimuth of a baseline *axis* is defined modulo 180 degrees.  A plain
``degrees(atan2(e, n)) % 180`` rounds to exactly ``180.0`` for a direction a few
``1e-15`` degrees west of north, which the resolver's own ``[0, 180)`` check
then rejected, so valid layouts (a full-precision HERA-style hexagon among them)
failed setup.  The oracle used throughout is the doubled-angle form of an axis,
``(cos 2t, sin 2t) = ((n^2 - e^2), 2 e n) / (e^2 + n^2)``, which is invariant
under ``(e, n) -> (-e, -n)`` and shares no code with the fold under test.
"""

from __future__ import annotations

import math
import random
from pathlib import Path

import pytest

from radiosim.api import Simulator
from radiosim.core.baseline_resolution import generate_resolved_baselines
from radiosim.core.instrument import ResolvedBaseline, axial_azimuth_deg
from radiosim.core.instrument_resolution import resolve_instrument
from radiosim.io.instrument_config import (
    InstrumentConfig,
    InstrumentLocationConfig,
    LayoutFileSourceConfig,
)
from tests.fixtures.configs import valid_config_mapping


def _plain_mod_fold(east: float, north: float) -> float:
    """The pre-fix fold, reproduced only to show a layout hits 180.0 with it."""
    return math.degrees(math.atan2(east, north)) % 180.0


def _assert_axis_matches_doubled_angle(azimuth: float, east: float, north: float):
    r2 = east * east + north * north
    expected_cos = (north * north - east * east) / r2
    expected_sin = 2.0 * east * north / r2
    doubled = math.radians(2.0 * azimuth)
    assert abs(math.cos(doubled) - expected_cos) <= 1e-12
    assert abs(math.sin(doubled) - expected_sin) <= 1e-12


def _hex_layout(n_side: int, separation_m: float) -> list[tuple[float, float]]:
    # HERA-style hexagon, x = i s + j s / 2, y = j s sqrt(3) / 2, written at full
    # precision (the layout from the audit, scaled down).
    points = []
    for j in range(-n_side + 1, n_side):
        for i in range(-n_side + 1, n_side):
            if abs(i + j) >= n_side:
                continue
            points.append(
                (
                    i * separation_m + j * separation_m / 2,
                    j * separation_m * math.sqrt(3) / 2,
                )
            )
    return points


def _write_layout(path: Path, points: list[tuple[float, float]]) -> Path:
    rows = ["Name Number BeamID E N U Diameter"]
    for number, (east, north) in enumerate(points):
        rows.append(f"H{number} {number} 0 {east!r} {north!r} 0.0 14.0")
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


def _old_fold_hits(points: list[tuple[float, float]]) -> set[tuple[int, int]]:
    return {
        (a, b)
        for a in range(len(points))
        for b in range(a + 1, len(points))
        if _plain_mod_fold(points[b][0] - points[a][0], points[b][1] - points[a][1])
        == 180.0
    }


def _hex_mapping(tmp_path: Path, **overrides: object) -> tuple[dict, set]:
    points = _hex_layout(4, 14.6)
    hits = _old_fold_hits(points)
    layout = _write_layout(tmp_path / "hex37.txt", points)
    data = valid_config_mapping(tmp_path, **overrides)
    data["instrument"]["source"]["path"] = str(layout)
    return data, hits


# ---------------------------------------------------------------- (e) resolves


def test_north_baseline_with_tiny_negative_east_folds_to_zero(tmp_path: Path):
    east, north = -1e-15, 14.0
    assert _plain_mod_fold(east, north) == 180.0  # the old fold's crash value
    layout = tmp_path / "pair.txt"
    layout.write_text(
        "Name Number BeamID E N U Diameter\n"
        "A0 0 0 0.0 0.0 0.0 14.0\n"
        f"A1 1 0 {east!r} {north!r} 0.0 14.0\n",
        encoding="utf-8",
    )
    instrument = resolve_instrument(
        InstrumentConfig(
            source=LayoutFileSourceConfig(
                path=layout, format="radiosim", telescope_name="Pair"
            ),
            location=InstrumentLocationConfig(
                longitude_deg=21.4283, latitude_deg=-30.72152, height_m=1051.69
            ),
        )
    )

    (cross,) = [
        b for b in generate_resolved_baselines(instrument) if b.azimuth_deg is not None
    ]

    assert cross.vector_enu_m[:2] == (east, north)
    assert cross.azimuth_deg == 0.0
    _assert_axis_matches_doubled_angle(cross.azimuth_deg, east, north)


def test_hera_style_hexagon_sets_up_and_its_axis_baselines_fold_to_zero(
    tmp_path: Path,
):
    data, hits = _hex_mapping(tmp_path)
    assert len(hits) == 10  # the old fold returned exactly 180.0 for these
    simulator = Simulator.from_mapping(data, base_dir=tmp_path)

    simulator.setup()

    by_pair = {
        (b.ant1.number, b.ant2.number): b
        for b in simulator.baselines
        if not b.is_autocorrelation
    }
    assert len(by_pair) == 37 * 36 // 2
    for pair in hits:
        assert by_pair[pair].azimuth_deg == 0.0
    for baseline in by_pair.values():
        assert 0.0 <= baseline.azimuth_deg < 180.0
        east, north, _ = baseline.vector_enu_m
        _assert_axis_matches_doubled_angle(baseline.azimuth_deg, east, north)


def test_full_hera_331_hexagon_resolves_every_baseline(tmp_path: Path) -> None:
    points = _hex_layout(11, 14.6)
    hits = _old_fold_hits(points)
    assert len(points) == 331 and len(hits) == 198
    layout = _write_layout(tmp_path / "hex331.txt", points)
    instrument = resolve_instrument(
        InstrumentConfig(
            source=LayoutFileSourceConfig(
                path=layout, format="radiosim", telescope_name="Hex331"
            ),
            location=InstrumentLocationConfig(
                longitude_deg=21.4283, latitude_deg=-30.72152, height_m=1051.69
            ),
        )
    )

    baselines = generate_resolved_baselines(instrument)

    cross = {
        (b.ant1.number, b.ant2.number): b.azimuth_deg
        for b in baselines
        if not b.is_autocorrelation
    }
    assert len(cross) == 331 * 330 // 2
    assert all(0.0 <= value < 180.0 for value in cross.values())
    assert all(cross[pair] == 0.0 for pair in hits)


# ------------------------------------------------------------ (f) properties


def _property_vectors() -> list[tuple[float, float]]:
    rng = random.Random(20261105)
    vectors: list[tuple[float, float]] = []
    for _ in range(4000):
        vectors.append((rng.uniform(-3e3, 3e3), rng.uniform(-3e3, 3e3)))
    for _ in range(2000):
        scale = 10.0 ** rng.uniform(-14, 4)
        tiny = rng.choice([-1.0, 1.0]) * 10.0 ** rng.uniform(-18, -12)
        if rng.random() < 0.5:
            vectors.append((tiny, rng.choice([-1.0, 1.0]) * scale))
        else:
            vectors.append((rng.choice([-1.0, 1.0]) * scale, tiny))
    for i in range(-6, 7):
        for j in range(-6, 7):
            if (i, j) != (0, 0):
                vectors.append((14.6 * i + 7.3 * j, 14.6 * j * math.sqrt(3) / 2))
                vectors.append((14.0 * i, 14.0 * j))
    vectors += [(0.0, 1.0), (-0.0, 1.0), (0.0, -1.0), (-0.0, -1.0)]
    vectors += [(1.0, 0.0), (-1.0, 0.0), (1.0, -0.0), (-1.0, -0.0)]
    return vectors


def test_fold_is_in_half_open_range_and_reversal_invariant() -> None:
    old_hits = 0
    for east, north in _property_vectors():
        azimuth = axial_azimuth_deg(east, north)
        reversed_azimuth = axial_azimuth_deg(-east, -north)
        assert 0.0 <= azimuth < 180.0
        assert math.copysign(1.0, azimuth) == 1.0  # never -0.0
        assert azimuth == reversed_azimuth
        _assert_axis_matches_doubled_angle(azimuth, east, north)
        old_hits += _plain_mod_fold(east, north) == 180.0
        old_hits += _plain_mod_fold(-east, -north) == 180.0
    assert old_hits > 0  # the sample really exercises the old 180.0 boundary


def test_resolved_baseline_validator_accepts_both_orientations() -> None:
    from radiosim.core.instrument import AntennaId

    first = AntennaId(number=0, name="A0")
    second = AntennaId(number=1, name="A1")
    for east, north in [
        (-1e-15, 14.0),
        (1e-15, -14.0),
        (-7.105427357601002e-15, 202.3),
    ]:
        for vector in ((east, north, 0.0), (-east, -north, 0.0)):
            baseline = ResolvedBaseline(
                ant1=first,
                ant2=second,
                vector_enu_m=vector,
                length_m=math.hypot(*vector),
                is_autocorrelation=False,
                azimuth_deg=0.0,
            )
            assert baseline.azimuth_deg == 0.0
        with pytest.raises(ValueError, match=r"\[0, 180\)"):
            ResolvedBaseline(
                ant1=first,
                ant2=second,
                vector_enu_m=(east, north, 0.0),
                length_m=math.hypot(east, north),
                is_autocorrelation=False,
                azimuth_deg=180.0,
            )


def test_vertical_baseline_is_classified_at_zero() -> None:
    assert axial_azimuth_deg(0.0, 0.0) == 0.0
    assert axial_azimuth_deg(-0.0, -0.0) == 0.0


# --------------------------------------------------------- (g) azimuth windows


def _doubled_angle_azimuth(east: float, north: float) -> float:
    value = math.degrees(math.atan2(2.0 * east * north, north * north - east * east))
    return (value / 2.0) % 180.0


def _axial_distance(first: float, second: float) -> float:
    difference = abs(first - second) % 180.0
    return min(difference, 180.0 - difference)


def _in_window(angle: float, start: float, end: float) -> bool:
    if start < end:
        return start <= angle <= end
    return angle >= start or angle <= end


@pytest.mark.parametrize(
    ("window", "includes_zero"),
    [
        ((170.0, 10.0), True),
        ((0.0, 5.0), True),
        ((179.0, 0.5), True),
        ((5.0, 175.0), False),
        ((60.0, 120.0), False),
    ],
)
def test_azimuth_windows_include_or_exclude_the_folded_axis(
    tmp_path: Path, window: tuple[float, float], includes_zero: bool
):
    data, hits = _hex_mapping(
        tmp_path,
        baseline_selection={
            "correlations": "cross",
            "azimuth_ranges_deg": [{"start_deg": window[0], "end_deg": window[1]}],
        },
    )
    simulator = Simulator.from_mapping(data, base_dir=tmp_path)

    simulator.setup()

    selected = {(b.ant1.number, b.ant2.number) for b in simulator.baselines}
    assert all((pair in selected) is includes_zero for pair in hits)

    # Every other baseline is selected exactly when the independent
    # doubled-angle azimuth lies in the window (away from its edges).
    points = _hex_layout(4, 14.6)
    for a in range(len(points)):
        for b in range(a + 1, len(points)):
            east = points[b][0] - points[a][0]
            north = points[b][1] - points[a][1]
            angle = _doubled_angle_azimuth(east, north)
            if any(_axial_distance(angle, edge) < 1e-6 for edge in window):
                continue
            assert ((a, b) in selected) is _in_window(angle, *window), (a, b, angle)
