"""Row P1: host-side work the direct solvers reuse instead of repeating.

Each reuse must leave every bit of the cube unchanged, so each test runs the
same document with the reuse switched off (monkeypatched back to evaluating
every time) and with it on, and compares the bytes.
"""

from __future__ import annotations

import pathlib

import numpy as np
import pytest

from radiosim import Simulator
from radiosim.core import host_horizontal
from radiosim.core import visibility as point_solver
from radiosim.core.jones import evaluate as jones_evaluate
from radiosim.core.jones.directions import DirectionBatch
from tests.fixtures.configs import valid_config_mapping, visibility_section

JONES = {
    "value_convention": "casa_disk",
    "G": {"amplitude_error": 0.02},
    "B": {"model": {"kind": "polynomial", "coefficients": [1.0, 0.0, -0.05]}},
    "D": {"d_terms": {"kind": "explicit", "d0": [0.02, 0.0], "d1": [0.0, 0.02]}},
    "X": {"reference_frequency_hz": 0.0, "phase_rad": 0.35},
    "Kd": {"reference_frequency_hz": 0.0, "delay_s": 2.0e-9},
    "Z": {
        "tec": {
            "kind": "gradient",
            "vertical_tec_tecu": 40.0,
            "gradient_east_tecu_per_km": 0.6,
            "evaluated_at": "pierce_point_shell",
        },
        "minimum_elevation_deg": 0.0,
        "antenna_geometry": "per_antenna",
    },
    "T": {
        "zenith_delay": {"kind": "explicit"},
        "mapping_function": "simple",
        "minimum_elevation_deg": 0.0,
        "antenna_geometry": "per_antenna",
        "opacity": {
            "model": "per_channel",
            "zenith_opacity": [0.1, 0.11, 0.12],
            "mapping_component": "hydrostatic",
        },
    },
}


def _mapping(
    root: pathlib.Path,
    *,
    sky: str,
    polarized: bool,
    jones: bool | dict,
    frame: str | None,
    beams: dict | None = None,
) -> dict:
    root.mkdir(parents=True, exist_ok=True)
    point = {
        "kind": "test_sources",
        "representation": "point_sources",
        "num_sources": 60,
        "seed": 3,
        "distribution": "random",
        "dec_deg": -30.0,
        "dec_range_deg": 60.0,
        "spectral_index": -0.7,
        "reference_frequency_hz": 1.5e8,
    }
    healpix = {
        "kind": "test_sources",
        "representation": "healpix_map",
        "nside": 4,
        "num_sources": 20,
        "seed": 5,
    }
    source = point if sky == "point_sources" else healpix
    if polarized:
        source = {
            **source,
            "polarization_fraction": 0.3,
            "polarization_angle_deg": 20.0,
            "stokes_v_fraction": 0.05,
        }
    mapping = valid_config_mapping(
        root,
        sky_sources=[source],
        frequency={
            "mode": "explicit",
            "channel_frequencies_hz": [1.0e8 + 3.1e6 * i for i in range(3)],
            "channel_widths_hz": [1e5] * 3,
        },
        obs_time={
            "start_time": "2025-01-01T00:00:00",
            "duration_seconds": 10.0,
            "time_step_seconds": 2.0,
            "exposure_rule": "full_cadence",
        },
    )
    positions = np.random.default_rng(5).uniform(-1500, 1500, (5, 3)) * [1, 1, 0.05]
    pathlib.Path(mapping["instrument"]["source"]["path"]).write_text(
        "Name Number BeamID E N U Diameter\n"
        + "".join(
            f"ANT{i} {i} 0 {e!r} {n!r} {u!r} 14\n"
            for i, (e, n, u) in enumerate(positions.tolist())
        )
    )
    mapping["visibility"] = visibility_section(sky)
    if frame is not None:
        mapping["receptors"] = {"frame": frame}
        if frame != "celestial":
            mapping["receptors"]["antenna_geometry"] = "per_antenna"
    if isinstance(jones, dict):
        mapping["jones"] = jones
    elif jones:
        mapping["jones"] = JONES
    if beams is not None:
        mapping["beams"].update(beams)
    return mapping


def _cube(root: pathlib.Path, **kwargs: object) -> np.ndarray:
    mapping = _mapping(root, **kwargs)  # type: ignore[arg-type]
    result = Simulator.from_mapping(mapping, base_dir=root).run(progress=False)
    return np.asarray(result.visibilities)


def _no_reuse(monkeypatch: pytest.MonkeyPatch) -> None:
    """Evaluate every chain factor, product and per-step value again."""

    def term_value(self, term, *, evaluate, **_):
        return evaluate()

    def product(products, left, right, multiply):
        return multiply(left, right)

    def memoized(self, key, compute):
        return compute()

    monkeypatch.setattr(jones_evaluate.JonesTermMemo, "term_value", term_value)
    monkeypatch.setattr(jones_evaluate.JonesTermMemo, "product", staticmethod(product))
    monkeypatch.setattr(DirectionBatch, "memoized", memoized)


class _NeverHit(dict):
    def get(self, key, default=None):
        return default


def _no_beam_device_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    """Place every antenna's beam response on the backend again."""
    beam = point_solver._ResolvedBeamJones
    original = beam.__init__

    def init(self, *args, **kwargs):
        original(self, *args, **kwargs)
        self._device_cache = _NeverHit()

    monkeypatch.setattr(beam, "__init__", init)


CASES = [
    {"sky": "point_sources", "polarized": False, "jones": False, "frame": None},
    {"sky": "point_sources", "polarized": True, "jones": True, "frame": "az_za"},
    {"sky": "healpix_map", "polarized": True, "jones": True, "frame": "ludwig3"},
]


@pytest.mark.parametrize("case", CASES, ids=lambda c: f"{c['sky']}-{c['frame']}")
def test_reused_jones_factors_leave_every_bit(tmp_path, monkeypatch, case) -> None:
    reused = _cube(tmp_path / "reused", **case)
    with monkeypatch.context() as patch:
        _no_reuse(patch)
        fresh = _cube(tmp_path / "fresh", **case)
    assert reused.dtype == fresh.dtype and reused.shape == fresh.shape
    assert reused.tobytes() == fresh.tobytes()


# Each document makes one keyed value differ between antennas or steps, so a key
# that dropped the antenna, the step or the beam response would hand one
# antenna's (or step's) value to another and change the cube.
_POINTING = {
    "form": "azimuth_tilt",
    "azimuth_offset_deg": 2.0,
    "elevation_offset_deg": 0.5,
}
TARGETED = {
    # A gain whose every feed drifts with time: the memo must key on the step.
    "G_time_varying": {
        "jones": {
            "G": {
                "amplitude_error": 0.1,
                "time_model": {"kind": "linear_drift", "rate_per_hour": 400.0},
            },
        }
    },
    # Saastamoinen's delay follows each antenna's height (the layout's heights
    # differ by up to about 150 m): the slant delay must key on the antenna.
    "T_saastamoinen_per_antenna": {
        "jones": {
            "T": {
                "antenna_geometry": "per_antenna",
                "geoid_undulation_m": 25.0,
                "mapping_function": "niell",
                "minimum_elevation_deg": 0.0,
                "surface_meteorology": {
                    "pressure_hpa": 1013.25,
                    "relative_humidity_percent": 85.0,
                    "saturation_vapour_pressure": "itu_r_p453_water",
                    "temperature_k": 300.0,
                    "temperature_lapse_rate_k_per_km": 6.5,
                },
                "zenith_delay": {"kind": "saastamoinen", "wet_model": "saastamoinen"},
            }
        }
    },
    # A rotation measure derived along each antenna's own line of sight: the
    # Faraday part must key on the antenna.
    "Z_faraday_per_antenna": {
        "jones": {
            "Z": {
                "antenna_geometry": "per_antenna",
                "faraday_from_tec": {
                    "field_epoch": {"kind": "observation_time"},
                    "field_height": {"kind": "screen_height"},
                    "field_model": "igrf14",
                    "pierce_point_coordinates": "geodetic",
                },
                "minimum_elevation_deg": 0.0,
                "tec": {"kind": "constant", "vertical_tec_tecu": 60.0},
            }
        }
    },
    # One antenna points elsewhere: the beam's device copy must key on the
    # response, not only on the dtype.
    "pointing_per_antenna": {
        "beams": {
            "pointing": {
                "default": _POINTING,
                "per_antenna": [
                    {
                        "antenna": {"kind": "number", "number": 2},
                        "form": "azimuth_tilt",
                        "azimuth_offset_deg": -3.0,
                        "elevation_offset_deg": 1.0,
                    }
                ],
            }
        }
    },
    # One antenna's surface is rougher: its Ruze factor differs, so the beam's
    # device copy must key on the response here too, with no pointing offset.
    "surface_error_per_antenna": {
        "beams": {
            "surface_error": {
                "default": {"rms_surface_error_m": 0.0005},
                "per_antenna": [
                    {
                        "antenna": {"kind": "number", "number": 2},
                        "rms_surface_error_m": 0.004,
                    }
                ],
            }
        }
    },
    # Squint: each antenna's full E carries its own receptor matrix.
    "squint": {
        "beams": {
            "squint": {
                "default": {
                    "convention": "differential_pointing_exact_v1",
                    "reference_frequency_hz": 100e6,
                    "per_feed_offset_deg_at_reference": 0.5,
                    "mechanical_feed_position_angle_deg": 90.0,
                    "positive_native_feed": "x",
                }
            }
        }
    },
}


@pytest.mark.parametrize("name", sorted(TARGETED))
def test_keys_that_separate_antennas_and_steps_leave_every_bit(
    tmp_path, monkeypatch, name
) -> None:
    case = {
        "sky": "point_sources",
        "polarized": True,
        "frame": "az_za",
        "jones": TARGETED[name].get("jones", False),
        "beams": TARGETED[name].get("beams"),
    }
    reused = _cube(tmp_path / "reused", **case)
    with monkeypatch.context() as patch:
        _no_reuse(patch)
        _no_beam_device_cache(patch)
        fresh = _cube(tmp_path / "fresh", **case)
    assert reused.tobytes() == fresh.tobytes()


@pytest.mark.parametrize("pairs", [1, 60 * 3, 1 << 19])
def test_horizontal_transform_in_chunks_leaves_every_bit(
    tmp_path, monkeypatch, pairs
) -> None:
    """One step per transform, three steps (a chunk boundary inside the run), all."""
    case = {
        "sky": "point_sources",
        "polarized": True,
        "jones": False,
        "frame": "celestial",
    }
    monkeypatch.setattr(host_horizontal, "HORIZONTAL_CHUNK_PAIRS", 1)
    one_step = _cube(tmp_path / "one", **case)
    monkeypatch.setattr(host_horizontal, "HORIZONTAL_CHUNK_PAIRS", pairs)
    chunked = _cube(tmp_path / "chunked", **case)
    assert chunked.tobytes() == one_step.tobytes()


def test_the_memo_evaluates_a_constant_term_once_per_antenna() -> None:
    calls: list[int] = []

    class Constant:
        is_direction_dependent = False
        is_frequency_dependent = False
        is_time_dependent = False

    memo = jones_evaluate.JonesTermMemo()
    term = Constant()

    def evaluate(row: int):
        calls.append(row)
        return np.full((1, 2, 2), 1.0 + row * 0.0, dtype=np.complex128)

    values = [
        memo.term_value(
            term,  # type: ignore[arg-type]
            antenna_idx=row,
            directions=None,  # type: ignore[arg-type]
            frequency_hz=1e8,
            freq_idx=freq,
            time_idx=time,
            dtype=np.complex128,
            evaluate=lambda row=row: evaluate(row),
        )
        for row in (0, 1)
        for freq in range(3)
        for time in range(4)
    ]
    assert calls == [0, 1]
    # Equal to the bit, so both antennas share one read-only array.
    assert all(value is values[0] for value in values)
    assert not values[0].flags.writeable


@pytest.mark.parametrize("host_content", [True, False])
def test_the_memo_never_reads_a_device_value_back(host_content: bool) -> None:
    """A value that is not a host array is shared only through the term's host bytes."""

    class DeviceValue:
        """Stands for a device array: any attempt to read it fails."""

        def __array__(self, *args, **kwargs):
            raise AssertionError("a device value was read back to the host")

    class Receptor:
        is_direction_dependent = False
        is_frequency_dependent = False
        is_time_dependent = False

        @staticmethod
        def host_value_content(*, antenna_idx: int, frequency_hz: float):
            return b"same matrix" if host_content else None

    memo = jones_evaluate.JonesTermMemo()
    term = Receptor()
    values = [
        memo.term_value(
            term,  # type: ignore[arg-type]
            antenna_idx=row,
            directions=None,  # type: ignore[arg-type]
            frequency_hz=1e8,
            freq_idx=0,
            time_idx=0,
            dtype=np.complex128,
            evaluate=DeviceValue,
        )
        for row in (0, 1, 0)
    ]
    assert values[2] is values[0]
    assert (values[1] is values[0]) is host_content


def test_a_product_is_formed_once_per_pair_of_arrays() -> None:
    left = np.eye(2)[None]
    right = np.ones((3, 2, 2))
    products: dict = {}
    calls: list[int] = []

    def multiply(a, b):
        calls.append(1)
        return a @ b

    first = jones_evaluate.JonesTermMemo.product(products, left, right, multiply)
    again = jones_evaluate.JonesTermMemo.product(products, left, right, multiply)
    other = jones_evaluate.JonesTermMemo.product(products, left, right.copy(), multiply)
    assert first is again and len(calls) == 2
    assert other is not first and np.array_equal(other, first)


def test_a_rougher_antenna_scales_only_its_own_baselines_by_ruze(tmp_path) -> None:
    """The host beam cache must key on the surface error, not only the handler.

    The comparisons above share that cache in both legs, so they cannot see a
    key that ignores the surface error.  Here the physics is the reference:
    the Ruze factor is a real scalar on the voltage beam, so making antenna 2
    rougher multiplies each of its baselines by ``r_rough / r_default`` (its
    autocorrelation by the square) and leaves every other baseline's bits.
    """
    from radiosim.core.beam.runtime import ruze_voltage_factor

    default_m, rough_m = 0.0005, 0.05
    case = {"sky": "point_sources", "polarized": True, "frame": "az_za"}
    uniform_beams = {"surface_error": {"default": {"rms_surface_error_m": default_m}}}
    rough_beams = {
        "surface_error": {
            "default": {"rms_surface_error_m": default_m},
            "per_antenna": [
                {
                    "antenna": {"kind": "number", "number": 2},
                    "rms_surface_error_m": rough_m,
                }
            ],
        }
    }
    cubes = {}
    baselines = {}
    for name, beams in (("uniform", uniform_beams), ("rough", rough_beams)):
        root = tmp_path / name
        mapping = _mapping(root, jones=False, beams=beams, **case)
        simulator = Simulator.from_mapping(mapping, base_dir=root)
        cubes[name] = np.asarray(simulator.run(progress=False).visibilities)
        baselines[name] = [(b.ant1.number, b.ant2.number) for b in simulator.baselines]
    assert baselines["uniform"] == baselines["rough"]

    frequencies_hz = [1.0e8 + 3.1e6 * i for i in range(3)]
    ratio = np.array(
        [
            ruze_voltage_factor(
                rms_surface_error_m=rough_m, wavelength_m=299792458.0 / f
            )
            / ruze_voltage_factor(
                rms_surface_error_m=default_m, wavelength_m=299792458.0 / f
            )
            for f in frequencies_hz
        ]
    )
    assert np.all(ratio < 0.99)
    touched = 0
    for index, pair in enumerate(baselines["rough"]):
        uniform = cubes["uniform"][:, index]
        rough = cubes["rough"][:, index]
        power = pair.count(2)
        if power == 0:
            assert rough.tobytes() == uniform.tobytes(), pair
            continue
        touched += 1
        expected = uniform * (ratio**power)[None, :, None]
        np.testing.assert_allclose(rough, expected, rtol=1e-12, atol=0.0)
    assert touched > 0
