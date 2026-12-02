"""Declinations of ``create_test_sources``: accepted arguments and resolution."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pytest

from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky import create_test_sources
from radiosim.core.sky.operations.factories import _uniform_on_sphere_dec_deg

PRECISION = PrecisionConfig.standard()


class TestDeclinationArguments:
    @pytest.mark.parametrize("num_sources", [0, 1, 4])
    @pytest.mark.parametrize("dec_deg", [100.0, -90.0000001, 90.0000001, -1e300])
    def test_a_ring_off_the_sphere_is_refused(self, num_sources, dec_deg):
        with pytest.raises(ValueError, match=r"must lie in \[-90, 90\] degrees"):
            create_test_sources(num_sources, dec_deg=dec_deg, precision=PRECISION)
        pole = float(np.copysign(90.0, dec_deg))
        ring = create_test_sources(num_sources, dec_deg=pole, precision=PRECISION)
        assert np.array_equal(
            ring.point.dec_rad, np.full(num_sources, np.deg2rad(pole))
        )

    @pytest.mark.parametrize("distribution", ["uniform", "random"])
    @pytest.mark.parametrize("dec_deg", [np.nan, np.inf, -np.inf])
    def test_a_non_finite_declination_is_refused(self, distribution, dec_deg):
        with pytest.raises(ValueError, match="dec_deg must be a finite declination"):
            create_test_sources(
                4,
                distribution=distribution,
                dec_deg=dec_deg,
                dec_range_deg=5.0,
                seed=1,
                precision=PRECISION,
            )

    # The ring has no band: dec_range_deg is documented as ignored.
    @pytest.mark.parametrize("dec_range_deg", [-5.0, np.nan, np.inf, 0.0, 400.0])
    def test_the_ring_ignores_the_band_width(self, dec_range_deg):
        ring = create_test_sources(
            3, dec_deg=-30.0, dec_range_deg=dec_range_deg, precision=PRECISION
        )
        assert np.array_equal(ring.point.dec_rad, np.full(3, np.deg2rad(-30.0)))

    def test_a_negative_zero_band_is_a_ring_at_the_equator(self):
        sky = create_test_sources(
            4,
            distribution="random",
            dec_deg=-0.0,
            dec_range_deg=-0.0,
            seed=1,
            precision=PRECISION,
        )
        assert np.array_equal(sky.point.dec_rad, np.zeros(4))

    @pytest.mark.parametrize("dec_range_deg", [-5e-324, -1e-20, -1.0])
    def test_every_negative_half_width_is_refused(self, dec_range_deg):
        with pytest.raises(ValueError, match="needs a finite dec_range_deg >= 0"):
            create_test_sources(
                4,
                distribution="random",
                dec_deg=30.0,
                dec_range_deg=dec_range_deg,
                seed=1,
                precision=PRECISION,
            )

    @pytest.mark.parametrize("dec_range_deg", [np.nan, np.inf])
    def test_a_non_finite_half_width_is_refused_before_any_draw(
        self, dec_range_deg, monkeypatch
    ):
        def no_generator(*_args: object, **_kwargs: object) -> None:
            raise AssertionError("a generator was created for a refused band")

        monkeypatch.setattr(np.random, "default_rng", no_generator)
        monkeypatch.setattr(np.random, "SeedSequence", no_generator)
        with pytest.raises(ValueError, match="needs a finite dec_range_deg >= 0"):
            create_test_sources(
                4,
                distribution="random",
                dec_range_deg=dec_range_deg,
                precision=PRECISION,
            )

    def test_the_debug_log_names_the_seed_used(self, caplog):
        with caplog.at_level(
            logging.DEBUG, logger="radiosim.core.sky.operations.factories"
        ):
            sky = create_test_sources(2, distribution="random", precision=PRECISION)
        assert sky.provenance.rng_seed is not None
        assert f"seed={sky.provenance.rng_seed}," in caplog.text


class TestRandomDeclinationResolution:
    """The drawn declinations against a 60-digit inverse of the band's CDF.

    The uniform deviates are taken from a second ``numpy`` generator with the
    same seed: right ascension first, declination second, as documented. The
    inverse CDF is evaluated in ``mpmath`` from the sines, where no digit is
    lost.
    """

    _N = 200
    _SEED = 20261201

    @classmethod
    def _expected_deg(cls, lo: float, hi: float) -> list[Any]:
        import mpmath

        rng = np.random.default_rng(cls._SEED)
        _ = rng.random(cls._N)
        with mpmath.workdps(60):
            sin_lo = mpmath.sin(mpmath.radians(mpmath.mpf(lo)))
            sin_hi = mpmath.sin(mpmath.radians(mpmath.mpf(hi)))
            return [
                mpmath.degrees(
                    mpmath.asin(sin_lo + mpmath.mpf(float(u)) * (sin_hi - sin_lo))
                )
                for u in rng.random(cls._N)
            ]

    # The wide bands also hold with the arcsin form; they are here so that a
    # mirrored or reversed draw cannot pass.
    # (centre, half-width), spanning wide bands, each pole, each hemisphere and
    # widths down to 1e-9 deg. The last column bounds the error in units of the
    # double spacing at 90 deg (1.4e-14 deg), with the radian rounding included.
    @pytest.mark.parametrize(
        ("dec_deg", "width", "ulps"),
        [
            (0.0, 90.0, 4.0),
            (-30.0, 10.0, 4.0),
            (80.0, 20.0, 4.0),
            (-75.0, 30.0, 4.0),
            (2.0, 5.0, 4.0),
            (-2.0, 5.0, 4.0),
            (90.0, 1e-3, 2.0),
            (-90.0, 1e-3, 2.0),
            (90.0, 1e-6, 2.0),
            (-90.0, 1e-6, 2.0),
            (89.9999, 1e-6, 2.0),
            (-89.9999, 1e-6, 2.0),
            (90.0, 1e-9, 2.0),
            (45.0, 1e-9, 2.0),
            (0.0, 1e-9, 1e-6),
        ],
    )
    def test_declinations_match_the_exact_inverse(self, dec_deg, width, ulps):
        import mpmath

        sky = create_test_sources(
            self._N,
            distribution="random",
            seed=self._SEED,
            dec_deg=dec_deg,
            dec_range_deg=width,
            precision=PRECISION,
        )
        lo, hi = max(-90.0, dec_deg - width), min(90.0, dec_deg + width)
        with mpmath.workdps(60):
            errors = [
                float(abs(mpmath.degrees(mpmath.mpf(float(got))) - want))
                for got, want in zip(
                    sky.point.dec_rad, self._expected_deg(lo, hi), strict=True
                )
            ]
        assert max(errors) <= ulps * float(np.spacing(90.0)), max(errors)

    # At the lowest deviate the edge opposite the one measured from is reached
    # to rounding, which leaves these bands unless the result is clipped.
    @pytest.mark.parametrize(
        ("lo", "hi"),
        [(-41.438391522503345, 24.653103717861775), (19.194439638092376, 41.3)],
    )
    @pytest.mark.parametrize("mirror", [False, True])
    def test_the_lowest_deviate_stays_in_the_closed_band(self, lo, hi, mirror):
        class Extremes:
            def random(self, size: int) -> np.ndarray:
                return np.array([0.0, np.nextafter(1.0, 0.0)])[:size]

        if mirror:
            lo, hi = -hi, -lo
        dec = _uniform_on_sphere_dec_deg(Extremes(), lo, hi, 2)
        assert lo <= dec.min() <= dec.max() <= hi

    @pytest.mark.parametrize("pole", [90.0, -90.0])
    @pytest.mark.parametrize("offset", [0.0, 1e-4])
    def test_a_narrow_band_at_a_pole_keeps_its_resolution(self, pole, offset):
        centre = float(np.sign(pole) * (90.0 - offset))
        n = 100_000
        sky = create_test_sources(
            n,
            distribution="random",
            seed=1,
            dec_deg=centre,
            dec_range_deg=1e-6,
            precision=PRECISION,
        )
        distinct, counts = np.unique(sky.point.dec_rad, return_counts=True)
        assert distinct.size > 0.99 * n
        # The band spans more than 1e7 doubles; no value may hold a mass point.
        assert counts.max() <= 8

    @pytest.mark.parametrize("pole", [90.0, -90.0])
    def test_a_narrow_polar_cap_has_the_flat_disc_density(self, pole):
        """Polar distance squared is uniform in a cap of 3.6 mas radius."""
        from scipy import stats

        radius = 1e-6
        sky = create_test_sources(
            100_000,
            distribution="random",
            seed=2,
            dec_deg=pole,
            dec_range_deg=radius,
            precision=PRECISION,
        )
        distance = (np.pi / 2 - np.abs(sky.point.dec_rad)) / np.deg2rad(radius)
        assert stats.kstest(distance**2, "uniform").pvalue > 1e-6
