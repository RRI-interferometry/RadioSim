"""Synthetic-source items left by decision D09 (queue row 123).

Oracles are the stated inputs (channel lists, stored reference frequencies,
flux bounds) and a 60-digit inverse of the declination band's CDF.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import mpmath as mp
import numpy as np
import pytest

from radiosim.api import Simulator
from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky import create_from_arrays, create_test_sources, prepare_sky_model
from radiosim.core.sky.containers import MonopoleConvention
from radiosim.core.sky.containers.model import SkyModel
from radiosim.core.sky.io.serialization import to_pyradiosky
from radiosim.core.sky.loaders import load_test_sources
from radiosim.core.sky.loaders.bbs import load_bbs, write_bbs
from radiosim.core.sky.operations.factories import _uniform_on_sphere_dec_deg
from radiosim.core.sky.operations.operations import (
    materialize_healpix_model,
    materialize_point_sources_model,
)
from tests.fixtures.configs import valid_config_mapping

PRECISION = PrecisionConfig.standard()
CHANNELS = np.array([100e6, 150e6, 200e6])


def _healpix_sky(channels: np.ndarray, reference: float | None = None) -> SkyModel:
    flat = create_test_sources(num_sources=4, dec_deg=-30.0, precision=PRECISION)
    sky = materialize_healpix_model(flat, nside=8, frequencies=channels)
    return sky.replace(reference_frequency=reference)


def _to_points(sky: SkyModel, **kwargs: Any) -> SkyModel:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return materialize_point_sources_model(sky, lossy=True, **kwargs)


class TestLossyConversionChannel:
    """No channel is chosen for the caller (D10 item 6, owner's rule)."""

    def test_several_channels_and_no_stated_frequency_is_refused(self):
        with pytest.raises(
            ValueError,
            match=r"the map has 3 channels \(1e\+08, 1\.5e\+08, 2e\+08 Hz\) and the "
            "model states no reference_frequency. Pass frequency=",
        ):
            _to_points(_healpix_sky(CHANNELS))

    def test_prepare_sky_model_without_a_frequency_is_refused(self):
        with (
            warnings.catch_warnings(),
            pytest.raises(ValueError, match="the map has 3 channels"),
        ):
            warnings.simplefilter("ignore")
            prepare_sky_model(
                [_healpix_sky(CHANNELS)],
                representation="point_sources",
                allow_lossy=True,
            )

    @pytest.mark.parametrize("bad", [0.0, -150e6, np.nan, np.inf])
    def test_a_frequency_that_is_not_positive_and_finite_is_refused(self, bad):
        with pytest.raises(ValueError, match="positive, finite frequency"):
            _to_points(_healpix_sky(CHANNELS), frequency=bad)

    @pytest.mark.parametrize(
        ("kwargs", "reference", "expected"),
        [
            ({"frequency": 200e6}, None, 200e6),
            ({}, 150e6, 150e6),
            ({"frequency": 100e6}, 150e6, 100e6),
        ],
    )
    def test_the_stated_frequency_is_the_reference(self, kwargs, reference, expected):
        points = _to_points(_healpix_sky(CHANNELS, reference), **kwargs)
        assert points.point is not None
        assert np.array_equal(points.point.ref_freq, np.full(4, expected))

    def test_a_single_channel_needs_nothing_stated(self):
        points = _to_points(_healpix_sky(np.array([150e6])))
        assert points.point is not None
        assert np.array_equal(points.point.ref_freq, np.full(4, 150e6))

    def test_the_simulator_converts_at_its_first_channel(self, tmp_path: Path):
        """Pin: under allow_lossy_point_materialization the Simulator states
        its first observation channel (channels are strictly ascending)."""
        data = valid_config_mapping(
            tmp_path,
            sky_sources=[
                {
                    "kind": "test_sources",
                    "num_sources": 3,
                    "dec_deg": -30.0,
                    "representation": "healpix_map",
                    "nside": 8,
                }
            ],
            frequency={
                "mode": "explicit",
                "channel_frequencies_hz": CHANNELS.tolist(),
                "channel_widths_hz": [1e6] * 3,
            },
            visibility={
                "sky_representation": "point_sources",
                "allow_lossy_point_materialization": True,
            },
        )
        simulator = Simulator.from_mapping(data, base_dir=tmp_path)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            simulator.setup()
        sky = simulator._sky_model  # pyright: ignore[reportPrivateUsage]
        assert sky is not None and sky.point is not None
        assert np.array_equal(np.unique(sky.point.ref_freq), [CHANNELS[0]])


def _flat_model(ref_rows: list[float], model_reference: float | None) -> SkyModel:
    n = len(ref_rows)
    sky = create_from_arrays(
        ra_rad=np.linspace(0.1, 0.5, n),
        dec_rad=np.full(n, -0.3),
        flux=np.arange(1.0, n + 1.0),
        spectral_index=np.array([-0.7 if f > 0 else 0.0 for f in ref_rows]),
        ref_freq=np.asarray(ref_rows, dtype=float),
        precision=PRECISION,
    ).replace(reference_frequency=model_reference)
    return sky.replace(
        provenance=sky.provenance.replace(
            monopole_convention=MonopoleConvention.ABSOLUTE_NO_CMB
        )
    )


class TestNoModelLevelReferenceStandsIn:
    """Each row keeps its own reference frequency, whatever the other rows hold."""

    def test_combined_flat_rows_keep_their_own_frequency(self):
        combined = prepare_sky_model(
            [_flat_model([0.0, 0.0], 150e6), _flat_model([120e6, 0.0], 150e6)],
            representation="point_sources",
            mixed_model_policy="allow",
        )
        assert combined.point is not None
        assert np.array_equal(combined.point.ref_freq, [0.0, 0.0, 120e6, 0.0])

    @pytest.mark.parametrize("model_reference", [None, 150e6])
    def test_a_flat_sky_is_re_anchored_unchanged(self, model_reference):
        sky = _flat_model([0.0, 0.0], model_reference)
        moved = sky.with_reference_frequency(200e6)
        assert moved.point is not None and sky.point is not None
        assert np.array_equal(moved.point.flux, sky.point.flux)
        assert np.array_equal(moved.point.ref_freq, [200e6, 200e6])

    @pytest.mark.parametrize(
        ("rows", "kwargs", "written"),
        [
            ([120e6, 0.0], {}, [120e6, 150e6]),
            ([0.0, 0.0], {"reference_frequency_hz": 200e6}, [200e6, 200e6]),
        ],
    )
    def test_write_bbs_gives_the_format_line_value_to_rows_without_one(
        self, tmp_path, rows, kwargs, written
    ):
        path = tmp_path / "written.skymodel"
        write_bbs(_flat_model(rows, 150e6), str(path), **kwargs)
        back = load_bbs(str(path), precision=PRECISION)
        assert back.point is not None
        assert np.array_equal(back.point.ref_freq, written)

    def test_to_pyradiosky_exports_each_rows_own_frequency(self):
        """Pin: 0 Hz on a flat row, no invented frequency and no warning."""
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            exported = to_pyradiosky(_flat_model([120e6, 0.0], None))
        assert np.array_equal(exported.reference_frequency.to_value("Hz"), [120e6, 0])


class TestPythonArgumentsOfTestSources:
    """What config validation refuses is refused through Python too."""

    @pytest.mark.parametrize("distribution", ["uniform", "random"])
    def test_reversed_flux_bounds_are_refused(self, distribution):
        with pytest.raises(
            ValueError, match=r"low <= high \(Jy\), got \(10\.0, 1\.0\)"
        ):
            create_test_sources(
                flux_range=(10.0, 1.0),
                distribution=distribution,
                seed=1,
                precision=PRECISION,
            )
        with pytest.raises(ValueError, match="flux_min=10.0 above flux_max=1.0"):
            load_test_sources(
                flux_min=10.0,
                flux_max=1.0,
                distribution=distribution,
                seed=1,
                precision=PRECISION,
            )

    @pytest.mark.parametrize(
        "flux_range",
        [(np.nan, 1.0), (1.0, np.inf), (-5.0, 1.0), (1.0, 2.0, 3.0), (1.0,), "ab"],
    )
    @pytest.mark.parametrize("distribution", ["uniform", "random"])
    def test_flux_bounds_config_refuses_are_refused(self, flux_range, distribution):
        with pytest.raises(ValueError, match="flux_range must be two"):
            create_test_sources(
                flux_range=flux_range,
                distribution=distribution,
                seed=1,
                precision=PRECISION,
            )

    @pytest.mark.parametrize("num_sources", [0, -3, 2.5, True, "4", None])
    def test_a_source_count_below_one_or_not_an_integer_is_refused(self, num_sources):
        with pytest.raises(ValueError, match="num_sources must be an integer"):
            create_test_sources(num_sources=num_sources, precision=PRECISION)

    @pytest.mark.parametrize("distribution", ["uniform", "random"])
    def test_equal_bounds_and_a_numpy_count_are_accepted(self, distribution):
        sky = create_test_sources(
            num_sources=np.int64(3),
            flux_range=(4.0, 4.0),
            distribution=distribution,
            seed=1,
            precision=PRECISION,
        )
        assert sky.point is not None
        assert np.array_equal(sky.point.flux, [4.0, 4.0, 4.0])


class _Replay:
    def __init__(self, u: np.ndarray) -> None:
        self._u = u

    def random(self, size: int) -> np.ndarray:
        return self._u[:size].copy()


def _exact_dec_deg(lo: float, hi: float, u: np.ndarray) -> np.ndarray:
    mp.mp.dps = 60
    s_lo = mp.sin(mp.radians(mp.mpf(lo)))
    s_hi = mp.sin(mp.radians(mp.mpf(hi)))
    return np.array(
        [float(mp.degrees(mp.asin(s_lo + mp.mpf(float(x)) * (s_hi - s_lo)))) for x in u]
    )


class TestEquatorCrossingBands:
    """Each draw is measured from the edge in its own hemisphere."""

    # The bands where the parent's error was largest in a 336-band sample
    # (13 to 29 double spacings at the band edge of larger modulus).
    @pytest.mark.parametrize(
        ("lo", "hi"),
        [
            (-89.84464070905207, 88.54313740016667),
            (-89.9, 90.0),
            (-90.0, 89.9),
            (-82.0, 86.6),
            (-90.0, 90.0),
            (-1.0, 1.0),
            # Far from symmetric about the equator.
            (-57.2237363806923, 18.46797197378124),
            (-1.4951957749299294, 56.78453168053206),
            (-10.0, 80.0),
        ],
    )
    def test_draws_match_the_exact_inverse_to_a_few_spacings(self, lo, hi):
        u = np.random.default_rng(7).random(400)
        u[:4] = [0.0, 0.5, 1.0 - 2.0**-53, 2.0**-53]
        drawn = _uniform_on_sphere_dec_deg(_Replay(u), lo, hi, u.size)
        error = np.abs(drawn - _exact_dec_deg(lo, hi, u))
        assert np.max(error) <= 4.0 * np.spacing(max(abs(lo), abs(hi)))
        assert np.all((drawn >= lo) & (drawn <= hi))
