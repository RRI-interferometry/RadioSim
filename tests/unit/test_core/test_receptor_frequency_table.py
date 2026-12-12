"""Receptors tabulated against frequency (row 28, part A).

Oracles are written here, independently of production: a feed's response row is
the canonical ellipse carried to its orientation by a rotation-matrix product
(``oracle_row``), the angles between nodes come from ``numpy.interp`` and the
``linear_response`` blend from ``(1 - w) a + w b``, where production evaluates
``a + w (b - a)``.  The visibility oracle is ``V = C_p(nu) B C_q(nu)^H``.
"""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from radiosim.api import Simulator
from radiosim.core.instrument import AntennaId
from radiosim.core.jones.receptor import (
    BasisTransformJones,
    ReceptorConfigJones,
    resolved_basis_transform_matrix,
    resolved_receptor_matrix,
)
from radiosim.core.receptor import (
    DegenerateFeedPairError,
    ReceptorFrequencyTableError,
    UnsupportedBasisTransformError,
    UnsupportedFeedGeometryError,
    check_receptor_frequencies,
)
from radiosim.io.receptor_config import ReceptorsConfig
from tests.fixtures.configs import valid_config_mapping
from tests.unit.test_core.test_receptor_feed_pairs import (
    _zenith_beam_is_unit,
    _zenith_solve,
    oracle_row,
)
from tests.unit.test_core.test_receptor_single_feed import (
    _SQUINT,
    _override,
    _quiet,
    _resolved,
    _run,
    single,
)
from tests.unit.test_core.test_receptor_solver import (
    _solver_components,
    plan_coherency,
)

STOKES = (2.0, 0.3, -0.25, 0.15)
NODES = [1.0e8, 1.015e8, 1.03e8]
CHANNELS = np.array([1.0e8, 1.006e8, 1.015e8, 1.021e8, 1.03e8])


def table(interpolation: str = "linear_angles", **extra: Any) -> dict[str, Any]:
    return {"frequencies_hz": NODES, "interpolation": interpolation, **extra}


def tabulated_pair(
    first: tuple[Any, Any],
    second: tuple[Any, Any],
    frequency_table: dict[str, Any] | None,
    handedness: str = "iau",
    labels: str = "linear",
) -> dict[str, Any]:
    document: dict[str, Any] = {
        "labels": labels,
        "handedness": handedness,
        "first": {"orientation_deg": first[0], "ellipticity_deg": first[1]},
        "second": {"orientation_deg": second[0], "ellipticity_deg": second[1]},
    }
    if frequency_table is not None:
        document["frequency_table"] = frequency_table
    return document


P_FIRST = ([80.0, 84.0, 95.0], [3.0, -4.0, 10.0])
P_SECOND = ([-5.0, -1.0, 4.0], [-2.0, 1.0, 6.0])
Q_FIRST = (97.0, [-11.0, 0.0, 5.0])
Q_SECOND = ([12.0, 12.0, 30.0], 8.0)


def _column(value: Any) -> list[float]:
    return value if isinstance(value, list) else [value] * len(NODES)


def oracle_feed(
    feed: tuple[Any, Any], frequency: float, interpolation: str, sign: int
) -> np.ndarray:
    orientation, ellipticity = _column(feed[0]), _column(feed[1])
    if interpolation == "linear_angles":
        return oracle_row(
            float(np.interp(frequency, NODES, orientation)),
            float(np.interp(frequency, NODES, ellipticity)),
            sign,
        )
    rows = np.array(
        [oracle_row(t, e, sign) for t, e in zip(orientation, ellipticity, strict=True)]
    )
    upper = min(int(np.searchsorted(NODES, frequency, side="right")), len(NODES) - 1)
    weight = (frequency - NODES[upper - 1]) / (NODES[upper] - NODES[upper - 1])
    blended = (1.0 - weight) * rows[upper - 1] + weight * rows[upper]
    return blended / np.linalg.norm(blended)


def oracle_c(
    feeds: tuple[Any, Any], frequency: float, interpolation: str, sign: int
) -> np.ndarray:
    return np.array([oracle_feed(f, frequency, interpolation, sign) for f in feeds])


def _two_pairs(interpolation: str) -> dict[str, Any]:
    rule = table(interpolation)
    return {
        "default": {"feeds": tabulated_pair(P_FIRST, P_SECOND, rule)},
        "overrides": [
            _override(1, feeds=tabulated_pair(Q_FIRST, Q_SECOND, rule, "optics"))
        ],
    }


# --- configuration ----------------------------------------------------------------


def _validate(feeds: dict[str, Any]) -> ReceptorsConfig:
    return ReceptorsConfig.model_validate({"default": {"feeds": feeds}})


def test_the_interpolation_rule_is_required() -> None:
    with pytest.raises(ValidationError, match="interpolation"):
        _validate(tabulated_pair(P_FIRST, P_SECOND, {"frequencies_hz": NODES}))


@pytest.mark.parametrize(
    ("feeds", "message"),
    [
        (tabulated_pair(P_FIRST, P_SECOND, None), "needs a frequency_table"),
        (tabulated_pair((90.0, 0.0), (0.0, 0.0), table()), "never be read"),
        (tabulated_pair(([90.0, 91.0], 0.0), P_SECOND, table()), "has 2 values but"),
        (
            tabulated_pair(
                P_FIRST, P_SECOND, {**table(), "frequencies_hz": [1e8, 1e8, 2e8]}
            ),
            "strictly increasing",
        ),
        (
            tabulated_pair(
                P_FIRST, P_SECOND, table("exact", outside_table="hold_edge_value")
            ),
            "no meaning under",
        ),
        (tabulated_pair((90.0, [0.0, 46.0, 0.0]), P_SECOND, table()), "45"),
    ],
)
def test_a_table_and_its_lists_must_agree(feeds: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        _validate(feeds)


def test_single_feed_tables_follow_the_same_rules() -> None:
    with pytest.raises(ValidationError, match="needs a frequency_table"):
        ReceptorsConfig.model_validate(
            {
                "default": {
                    "single_feed": {**single("x", 0, 0), "ellipticity_deg": [1.0]}
                }
            }
        )


def test_an_absent_table_is_left_out_of_the_dump() -> None:
    """An untabulated pair must keep the dump, and so the provenance, it had."""
    document = tabulated_pair((80.0, 3.0), (-5.0, -2.0), None)
    dumped = _validate(document).model_dump(mode="json")["default"]["feeds"]
    assert dumped == document
    one = {"default": {"single_feed": single("x", 90.0, 0.0)}}
    dumped = ReceptorsConfig.model_validate(one).model_dump(mode="json")
    assert dumped["default"]["single_feed"] == single("x", 90.0, 0.0)


# --- the table --------------------------------------------------------------------


@pytest.mark.parametrize("interpolation", ["linear_angles", "linear_response"])
def test_c_follows_the_named_rule_between_nodes(
    tmp_path: Path, interpolation: str
) -> None:
    receptors = _resolved(tmp_path, _two_pairs(interpolation))
    antennas = list(receptors.receptor_by_antenna.values())
    for frequency in [*CHANNELS, 1.0001e8, 1.0299e8]:
        for receptor, feeds, sign in (
            (antennas[0], (P_FIRST, P_SECOND), 1),
            (antennas[1], (Q_FIRST, Q_SECOND), -1),
        ):
            c = resolved_receptor_matrix(receptor, frequency_hz=frequency)
            np.testing.assert_allclose(
                c, oracle_c(feeds, frequency, interpolation, sign), rtol=0, atol=1e-15
            )
            np.testing.assert_allclose(np.linalg.norm(c, axis=1), 1.0, atol=4e-16)


def test_the_two_linear_rules_differ_between_nodes_and_agree_on_them(
    tmp_path: Path,
) -> None:
    by_rule = [
        next(iter(_resolved(tmp_path, _two_pairs(rule)).receptor_by_antenna.values()))
        for rule in ("linear_angles", "linear_response")
    ]
    for node in NODES:
        left, right = (resolved_receptor_matrix(r, frequency_hz=node) for r in by_rule)
        np.testing.assert_array_equal(left, right)
    left, right = (resolved_receptor_matrix(r, frequency_hz=1.025e8) for r in by_rule)
    assert np.max(np.abs(left - right)) > 1e-5


def test_a_table_may_cross_180_degrees_only_as_written(tmp_path: Path) -> None:
    def document(last: float) -> dict[str, Any]:
        first = ([170.0, 179.0, last], 0.0)
        return {"default": {"feeds": tabulated_pair(first, (90.0, 0.0), table())}}

    receptor = next(
        iter(_resolved(tmp_path, document(181.0)).receptor_by_antenna.values())
    )
    np.testing.assert_allclose(
        resolved_receptor_matrix(receptor, frequency_hz=1.0225e8)[0],
        oracle_row(180.0, 0.0),
        rtol=0,
        atol=1e-15,
    )
    with pytest.raises(ReceptorFrequencyTableError, match="without wrapping"):
        _resolved(tmp_path, document(-179.0))


def test_linear_response_refuses_a_sign_flip_between_nodes(tmp_path: Path) -> None:
    feeds = tabulated_pair(
        ([0.0, 180.0, 180.0], 0.0), (90.0, 0.0), table("linear_response")
    )
    with pytest.raises(ReceptorFrequencyTableError, match="more than 90 degrees"):
        _resolved(tmp_path, {"default": {"feeds": feeds}})


def test_channels_off_the_table_are_refused_or_hold_the_edge(tmp_path: Path) -> None:
    def resolved(**extra: Any):
        rule = table(**extra)
        feeds = tabulated_pair(P_FIRST, P_SECOND, rule)
        return _resolved(tmp_path, {"default": {"feeds": feeds}})

    for outside in (0.99e8, 1.04e8):
        with pytest.raises(ReceptorFrequencyTableError, match="outside the table"):
            check_receptor_frequencies(resolved(), [1.0e8, outside])
    held = resolved(outside_table="hold_edge_value")
    check_receptor_frequencies(held, [0.99e8, 1.04e8])
    receptor = next(iter(held.receptor_by_antenna.values()))
    for outside, node in ((0.99e8, NODES[0]), (1.04e8, NODES[-1])):
        np.testing.assert_array_equal(
            resolved_receptor_matrix(receptor, frequency_hz=outside),
            resolved_receptor_matrix(receptor, frequency_hz=node),
        )
    with pytest.raises(ReceptorFrequencyTableError, match="no table frequency equals"):
        check_receptor_frequencies(resolved(interpolation="exact"), [1.006e8])
    check_receptor_frequencies(resolved(interpolation="exact"), NODES)


def test_setup_refuses_a_band_wider_than_the_table(tmp_path: Path) -> None:
    feeds = tabulated_pair(
        ([90.0, 91.0], 0.0),
        (0.0, 0.0),
        {"frequencies_hz": [1.0e8, 1.005e8], "interpolation": "linear_angles"},
    )
    with pytest.raises(ReceptorFrequencyTableError, match="ANT0"):
        _run(tmp_path, {"default": {"feeds": feeds}})


def test_feeds_that_meet_between_sound_nodes_are_refused(tmp_path: Path) -> None:
    """Orthogonal at both nodes, parallel half way: only a channel check sees it."""
    feeds = tabulated_pair(
        ([0.0, 90.0], 0.0),
        ([90.0, 0.0], 0.0),
        {"frequencies_hz": [1.0e8, 1.02e8], "interpolation": "linear_angles"},
    )
    receptors = _resolved(tmp_path, {"default": {"feeds": feeds}})
    check_receptor_frequencies(receptors, [1.0e8, 1.005e8, 1.02e8])
    with pytest.raises(DegenerateFeedPairError, match="101000000"):
        check_receptor_frequencies(receptors, [1.0e8, 1.01e8])


def test_the_table_is_in_the_receptor_fingerprint(tmp_path: Path) -> None:
    def sha(document: dict[str, Any]) -> str:
        return _resolved(tmp_path, document).provenance.receptor_sha256

    base = sha(_two_pairs("linear_angles"))
    assert base == sha(_two_pairs("linear_angles"))
    moved = _two_pairs("linear_angles")
    moved["default"]["feeds"]["frequency_table"] = {
        **table(),
        "frequencies_hz": [1.0e8, 1.0150001e8, 1.03e8],
    }
    angle = _two_pairs("linear_angles")
    angle["default"]["feeds"]["first"]["ellipticity_deg"] = [3.0, -4.0, 10.000001]
    held = _two_pairs("linear_angles")
    held["default"]["feeds"]["frequency_table"] = table(outside_table="hold_edge_value")
    others = {sha(_two_pairs("linear_response")), sha(moved), sha(angle), sha(held)}
    assert len(others | {base}) == 5


def test_the_terms_say_what_varies(tmp_path: Path) -> None:
    """``C`` is frequency dependent and claims no structure; ``H`` stays ``I2``."""
    view, _beams, receptors = _solver_components(tmp_path, _two_pairs("linear_angles"))
    c = ReceptorConfigJones(receptors=receptors, instrument=view)
    h = BasisTransformJones(receptors=receptors, instrument=view)
    assert c.is_frequency_dependent and not h.is_frequency_dependent
    assert not (c.is_unitary() or c.is_diagonal() or c.is_scalar())
    for receptor in receptors.receptor_by_antenna.values():
        np.testing.assert_array_equal(
            resolved_basis_transform_matrix(receptor, "linear_xy"), np.eye(2)
        )
        assert math.isnan(receptor.feed_rotation_rad)
    with pytest.raises(UnsupportedBasisTransformError, match="natively"):
        _resolved(tmp_path, {**_two_pairs("linear_angles"), "output_basis": "circular"})


# --- the forward model ------------------------------------------------------------


@pytest.mark.parametrize("path", ["point", "healpix"])
@pytest.mark.parametrize("interpolation", ["linear_angles", "linear_response"])
def test_both_solvers_match_the_hand_written_response_at_every_channel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, interpolation: str, path: str
) -> None:
    """A polarized zenith source under a unit beam, five channels in one call."""
    view, beam_system, receptors = _solver_components(
        tmp_path, _two_pairs(interpolation)
    )
    _zenith_beam_is_unit(beam_system, view)
    monkeypatch.setattr(
        "tests.unit.test_core.test_receptor_solver.FREQUENCIES", CHANNELS
    )
    computed = _zenith_solve(path, view, beam_system, receptors, STOKES, monkeypatch)
    feeds = {0: ((P_FIRST, P_SECOND), 1), 1: ((Q_FIRST, Q_SECOND), -1)}
    ant1, ant2 = view.selected_pairs[0]
    assert computed.shape[2] == CHANNELS.size
    for index, frequency in enumerate(CHANNELS):
        c_p, c_q = (
            oracle_c(feeds[a][0], frequency, interpolation, feeds[a][1])
            for a in (ant1, ant2)
        )
        np.testing.assert_allclose(
            computed[0, 0, index],
            c_p @ plan_coherency(*STOKES) @ c_q.conj().T,
            rtol=0,
            atol=2e-15,
        )


def test_the_xx_auto_of_a_turning_feed_is_malus_law(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Invariant: a linear feed at ``t(nu)`` sees ``(I + Q cos 2t + U sin 2t)/2``."""
    start, stop = 90.0, 150.0
    turning = tabulated_pair(
        ([start, (start + stop) / 2, stop], 0.0), (0.0, 0.0), table()
    )
    view, beam_system, receptors = _solver_components(
        tmp_path, {"default": {"feeds": turning}}
    )
    monkeypatch.setattr(
        "tests.unit.test_core.test_receptor_solver.FREQUENCIES", CHANNELS
    )
    xx = _zenith_solve("point", view, beam_system, receptors, STOKES, monkeypatch)[
        0, 0, :, 0, 0
    ]
    angle = 2.0 * np.radians(start + (stop - start) * (CHANNELS - 1.0e8) / 3.0e6)
    i, q, u, _v = STOKES
    expected = 0.5 * (i + q * np.cos(angle) + u * np.sin(angle))
    np.testing.assert_allclose(xx, expected, rtol=0, atol=2e-15)
    assert np.ptp(xx.real) > 0.1


@pytest.mark.parametrize("path", ["point", "healpix"])
@pytest.mark.parametrize("backend_name", ["dask", "jax"])
def test_backend_parity_for_tabulated_receptors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend_name: str, path: str
) -> None:
    if backend_name == "jax":
        pytest.importorskip("jax")
    view, beam_system, receptors = _solver_components(
        tmp_path, _two_pairs("linear_response")
    )
    monkeypatch.setattr(
        "tests.unit.test_core.test_receptor_solver.FREQUENCIES", CHANNELS
    )
    reference = _zenith_solve(path, view, beam_system, receptors, STOKES, monkeypatch)
    other = _zenith_solve(
        path, view, beam_system, receptors, STOKES, monkeypatch, backend_name
    )
    if backend_name == "dask":
        np.testing.assert_array_equal(other, reference)
    else:
        np.testing.assert_allclose(other, reference, rtol=1e-12, atol=0)


# --- the public run ---------------------------------------------------------------


@pytest.mark.parametrize("interpolation", ["linear_angles", "linear_response"])
@pytest.mark.parametrize("form", ["feeds", "single_feed"])
def test_a_constant_table_reproduces_the_untabulated_run_bit_for_bit(
    tmp_path: Path, interpolation: str, form: str
) -> None:
    """Channels 100, 101, 102 MHz: a node, and two channels between nodes."""
    if form == "feeds":
        plain = tabulated_pair((80.3, 3.1), (-5.7, -2.9), None, "optics")
        constant = tabulated_pair(
            ([80.3] * 3, [3.1] * 3), ([-5.7] * 3, -2.9), table(interpolation), "optics"
        )
    else:
        plain = single("r", 20.7, 40.1)
        constant = {
            **single("r", 20.7, 40.1),
            "orientation_deg": [20.7] * 3,
            "frequency_table": table(interpolation),
        }
    _, expected = _run(tmp_path / "a", {"default": {form: plain}})
    _, computed = _run(tmp_path / "b", {"default": {form: constant}})
    assert computed.visibilities.tobytes() == expected.visibilities.tobytes()
    np.testing.assert_array_equal(computed.flags, expected.flags)
    np.testing.assert_array_equal(computed.weights, expected.weights)
    # The receptor record is the table, so the digests do say which was run.
    assert computed.receptors.provenance.receptor_sha256 != (
        expected.receptors.provenance.receptor_sha256
    )


def test_a_varying_table_changes_the_visibilities_off_its_first_node(
    tmp_path: Path,
) -> None:
    plain = tabulated_pair((80.0, 3.0), (-5.0, -2.0), None)
    _, constant = _run(tmp_path / "a", {"default": {"feeds": plain}})
    varying = tabulated_pair(P_FIRST, P_SECOND, table())
    _, changed = _run(tmp_path / "b", {"default": {"feeds": varying}})
    difference = np.abs(changed.visibilities - constant.visibilities)
    scale = np.max(np.abs(constant.visibilities))
    assert np.max(difference[:, :, 0]) == 0.0
    assert np.min(np.max(difference[:, :, 1:], axis=(0, 1, 3))) > 1e-3 * scale


@pytest.mark.parametrize("form", ["feeds", "single_feed"])
def test_a_tabulated_run_round_trips_through_hdf5(tmp_path: Path, form: str) -> None:
    from radiosim.io.hdf5 import load_result_hdf5

    if form == "feeds":
        geometry = tabulated_pair(P_FIRST, Q_SECOND, table("linear_response"), "optics")
    else:
        geometry = {
            **single("x", 0.0, 5.0),
            "orientation_deg": P_FIRST[0],
            "frequency_table": table(outside_table="hold_edge_value"),
        }
    simulator, result = _run(
        tmp_path, {"overrides": [_override(0, **{form: geometry})]}
    )
    loaded = load_result_hdf5(_quiet(lambda: simulator.save(tmp_path / "t.h5")))
    assert loaded.scientific_sha256 == result.scientific_sha256
    assert loaded.provenance_sha256 == result.provenance_sha256
    assert loaded.receptors["receptor_sha256"] == (
        result.receptors.provenance.receptor_sha256
    )
    assert loaded.visibilities.tobytes() == result.visibilities.tobytes()
    assert result.scientifically_equal(loaded)
    tabulated, ideal = loaded.receptors["receptors"]
    stored = tabulated["feed_pair" if form == "feeds" else "single_feed"]
    assert dict(stored["frequency_table"]) == {
        "outside_table": "refuse",
        **geometry["frequency_table"],
        "frequencies_hz": tuple(NODES),
    }
    first = stored["first"] if form == "feeds" else stored
    assert list(first["orientation_deg"]) == P_FIRST[0]
    # No one node's angle stands in for the band.
    assert tabulated["feed_rotation_rad"] is None
    assert set(tabulated["feed_angle_rad"]) == {None}
    assert ideal["feed_rotation_rad"] == 0.0


def test_the_summary_counts_tabulated_antennas(tmp_path: Path) -> None:
    from radiosim.io.summary_json import _receptor_summary

    feeds = tabulated_pair(P_FIRST, P_SECOND, table())
    _, result = _run(tmp_path, {"overrides": [_override(0, feeds=feeds)]})
    block = _receptor_summary(result)
    assert block["frequency_tabulated_antenna_count"] == 1
    assert block["distinct_feed_rotations_deg"] == [0.0]


def test_pyuvdata_exports_refuse_a_tabulated_pair(tmp_path: Path) -> None:
    """``feed_angle`` is one number per feed: it has no frequency axis."""
    from radiosim.io.result_format import ResultFormat

    feeds = tabulated_pair(P_FIRST, P_SECOND, table())
    simulator, _ = _run(tmp_path, {"default": {"feeds": feeds}})
    with pytest.raises(UnsupportedFeedGeometryError, match="general feed pair"):
        _quiet(
            lambda: simulator.save(
                tmp_path / "out.uvfits",
                format=ResultFormat.UVFITS,
                export_pol_convention="sum",
                export_feed_label_order="x_east",
                uvfits_antenna_numbers="add_one",
                uvfits_precision="float64",
            )
        )


# --- beams ------------------------------------------------------------------------


def _squinted(tmp_path: Path, receptors: dict[str, Any], channels: list[float]):
    tmp_path.mkdir(parents=True, exist_ok=True)
    mapping = valid_config_mapping(
        tmp_path,
        beams=_SQUINT,
        frequency={
            "mode": "explicit",
            "channel_frequencies_hz": channels,
            "channel_widths_hz": [1e6] * len(channels),
        },
    )
    mapping["receptors"] = receptors
    simulator = Simulator.from_mapping(mapping, base_dir=tmp_path)
    simulator._ensure_instrument_state()
    simulator._ensure_receptor_set()
    simulator._ensure_beam_system()
    return simulator


def test_a_squinted_beam_uses_the_receptor_of_its_own_channel(tmp_path: Path) -> None:
    """``C(nu) E(nu) C(nu)^-1`` is diagonal, with the ideal pair's two samples."""
    channels = [1.0e8, 1.021e8]
    simulator = _squinted(
        tmp_path,
        {
            "default": {"feeds": tabulated_pair(P_FIRST, P_SECOND, table())},
            "overrides": [_override(1, basis="linear", feed_rotation_deg=0.0)],
        },
        channels,
    )
    altitude = np.pi / 2.0 - np.array([0.0, 0.02, 0.035, 0.05])
    azimuth = np.array([0.0, 0.4, 2.1, 3.6])

    def jones(number: int, frequency: float) -> np.ndarray:
        return np.asarray(
            simulator.beam_system.evaluate_jones(
                AntennaId(number, f"ANT{number}"),
                altitude_rad=altitude,
                azimuth_rad=azimuth,
                frequency_hz=frequency,
                time_mjd=60000.0,
            )
        )

    swap = np.array([[0.0, 1.0], [1.0, 0.0]])
    for frequency in channels:
        c = oracle_c((P_FIRST, P_SECOND), frequency, "linear_angles", 1)
        native = c @ jones(0, frequency) @ np.linalg.inv(c)
        ideal = swap @ jones(1, frequency) @ swap
        np.testing.assert_allclose(native, ideal, rtol=0, atol=2e-15)
    keys = {simulator.beam_system.response_key(AntennaId(n, f"ANT{n}")) for n in (0, 1)}
    assert len(keys) == 2


def test_a_full_efield_beam_refuses_a_tabulated_pair(tmp_path: Path) -> None:
    mapping = valid_config_mapping(
        tmp_path, beams={"mode": "analytic", "model": {"kind": "short_dipole"}}
    )
    mapping["receptors"] = {
        "default": {"feeds": tabulated_pair(P_FIRST, P_SECOND, table())}
    }
    simulator = Simulator.from_mapping(mapping, base_dir=tmp_path)
    simulator._ensure_instrument_state()
    simulator._ensure_receptor_set()
    with pytest.raises(UnsupportedFeedGeometryError, match="general feed pair"):
        simulator._ensure_beam_system()


# --- refusals elsewhere -----------------------------------------------------------


@pytest.mark.parametrize("form", ["feeds", "single_feed"])
def test_the_mmode_strategy_refuses_a_tabulated_receptor(
    tmp_path: Path, form: str
) -> None:
    from radiosim.io.config_resolution import UnsupportedConfigError
    from radiosim.simulator.mmode import MMODE_RECEPTOR_TABLE_CODE, MModeSimulator

    geometry = (
        tabulated_pair(P_FIRST, P_SECOND, table())
        if form == "feeds"
        else {
            **single("x", 90.0, 0.0),
            "ellipticity_deg": [0.0, 1.0, 2.0],
            "frequency_table": table(),
        }
    )
    request = SimpleNamespace(
        receptors=_resolved(tmp_path, {"default": {form: geometry}})
    )
    with pytest.raises(UnsupportedConfigError) as error:
        MModeSimulator().solve(request)  # type: ignore[arg-type]
    assert error.value.issues[0].code == MMODE_RECEPTOR_TABLE_CODE
