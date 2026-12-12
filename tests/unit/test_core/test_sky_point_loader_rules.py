"""Rules of the point loaders that decide which rows load and as what.

* A RACS query that returns ``max_rows`` rows warns, is noted in provenance and
  declares no completeness band.
* ``pyradiosky_file`` cuts on flux only when ``flux_limit`` is stated, so a
  model with negative sources survives ``save_skyh5``.
* A one-channel ``full`` file keeps its one exact sample.
* Both skyh5 loaders store the same fallback index.
* A BBS Gaussian that does not state ``OrientationIsAbsolute`` true needs the
  frame its shape is measured in.
"""

from __future__ import annotations

import dataclasses
import logging
import math
import warnings
from pathlib import Path
from typing import Any

import astropy.units as u
import numpy as np
import pytest
from astropy.coordinates import SkyCoord
from astropy.table import Table

from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky.containers import PointSpectrum
from radiosim.core.sky.io.serialization import load_skyh5, save_skyh5
from radiosim.core.sky.loaders import (
    load_bbs,
    load_pyradiosky_file,
    load_skyh5_multifile,
)
from radiosim.core.sky.loaders.bbs import write_bbs
from radiosim.core.sky.loaders.pyradiosky import LossyConversionWarning
from radiosim.core.sky.loaders.vizier import racs
from radiosim.core.sky.operations.factories import create_from_arrays
from radiosim.core.sky.support.frequencies import OffGridFrequencyError
from radiosim.io.config import BbsSourceConfig
from tests.support.catalogue_conventions import stated

PRECISION = PrecisionConfig.double()


# ---------------------------------------------------------------------------
# RACS: max_rows
# ---------------------------------------------------------------------------


@pytest.fixture
def casda(monkeypatch):
    """Serve one synthetic table per RACS-Low query, cut at its ``TOP N``."""

    def serve(rows_per_table: list[int]) -> None:
        answers = iter(rows_per_table)

        def run(adql: str, **_: Any) -> Table:
            top = int(adql.split("TOP ")[1].split()[0])
            n = min(next(answers), top)
            columns = adql.split("SELECT ")[1].split(" FROM")[0].split(maxsplit=2)[2]
            ra, dec, flux = (name.strip() for name in columns.split(","))
            return Table(
                {
                    ra: 10.0 + 0.1 * np.arange(n),
                    dec: np.full(n, -40.0),
                    flux: np.full(n, 500.0),
                }
            )

        monkeypatch.setattr(racs, "_run_racs_tap_job", run)
        monkeypatch.setattr(racs, "require_service", lambda *_a, **_k: None)

    return serve


def _load_racs(max_rows: int):
    return racs.load_racs(
        "low",
        flux_limit=0.1,
        max_rows=max_rows,
        precision=PRECISION,
        **stated("racs_low"),
    )


def test_racs_warns_when_max_rows_cuts_the_result(casda, caplog):
    casda([7, 3])
    with caplog.at_level(logging.WARNING):
        sky = _load_racs(5)
    assert sky.n_point_sources == 5 + 3
    stopped = [r.getMessage() for r in caplog.records if "max_rows=5" in r.getMessage()]
    assert len(stopped) == 1
    # Only the first of the two tables reached the limit.
    assert stopped[0].count("AS110.") == 1
    assert "CASDA stopped the query of AS110." in sky.provenance.notes
    assert sky.provenance.flux_completeness_jy is None
    assert sky.provenance.flux_completeness_freq_hz is None


def test_a_racs_load_below_max_rows_is_not_warned_about(casda, caplog):
    casda([4, 3])
    with caplog.at_level(logging.WARNING):
        sky = _load_racs(5)
    assert sky.n_point_sources == 7
    assert not [r for r in caplog.records if "max_rows" in r.getMessage()]
    assert "max_rows" not in sky.provenance.notes
    assert sky.provenance.flux_completeness_jy == (0.1, math.inf)


# ---------------------------------------------------------------------------
# skyh5: rows, samples and the fallback index
# ---------------------------------------------------------------------------


def _write(path: Path, spectral_type: str, freqs_hz: list[float], flux_jy: Any) -> str:
    """A point file written by pyradiosky itself."""
    pyradiosky = pytest.importorskip("pyradiosky")
    flux = np.asarray(flux_jy, dtype=float)
    n = flux.shape[1]
    stokes = np.zeros((4, len(freqs_hz), n))
    stokes[0] = flux
    kwargs: dict[str, Any] = {}
    if spectral_type == "subband":
        freqs = np.asarray(freqs_hz)
        kwargs["freq_edge_array"] = np.stack([freqs - 5e5, freqs + 5e5]) * u.Hz
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pyradiosky.SkyModel(
            name=[f"s{i}" for i in range(n)],
            skycoord=SkyCoord(
                ra=np.linspace(0, 300, n) * u.deg, dec=np.linspace(-60, 60, n) * u.deg
            ),
            stokes=stokes * u.Jy,
            spectral_type=spectral_type,
            freq_array=np.asarray(freqs_hz) * u.Hz,
            **kwargs,
        ).write_skyh5(str(path), clobber=True)
    return str(path)


def test_flux_limit_cuts_only_when_it_is_stated(tmp_path):
    flux = [[-2.0, -0.5, 0.0, 0.5, 2.0], [1.0, 1.0, 1.0, 1.0, 1.0]]
    path = _write(tmp_path / "a.skyh5", "full", [100e6, 200e6], flux)
    kept = load_pyradiosky_file(path, precision=PRECISION).point
    np.testing.assert_array_equal(kept.flux, flux[0])
    np.testing.assert_array_equal(kept.spectrum.flux, flux)
    for limit, expected in ((0.0, [0.0, 0.5, 2.0]), (1.0, [2.0])):
        point = load_pyradiosky_file(path, precision=PRECISION, flux_limit=limit).point
        np.testing.assert_array_equal(point.flux, expected)


def test_a_source_without_a_finite_reference_flux_is_dropped_with_a_warning(
    tmp_path, caplog
):
    path = _write(
        tmp_path / "a.skyh5", "full", [100e6, 200e6], [[1.0, np.nan], [1.0, 1.0]]
    )
    with caplog.at_level(logging.WARNING):
        sky = load_pyradiosky_file(path, precision=PRECISION)
    np.testing.assert_array_equal(sky.point.flux, [1.0])
    assert "dropped 1 source(s) whose Stokes I" in caplog.text


@pytest.mark.parametrize("channels", [None, 1, 3], ids=["power-law", "one", "three"])
def test_the_pixels_of_a_zero_mean_map_survive_skyh5(tmp_path, channels):
    """48 NSIDE-2 pixels of a zero-mean map, as sources: about half are negative."""
    rng = np.random.default_rng(20261212)
    flux = rng.normal(size=48)
    flux -= flux.mean()
    assert 15 < np.count_nonzero(flux < 0) < 33
    index, spectrum = -0.7, None
    if channels is not None:
        freqs = 100e6 + 10e6 * np.arange(channels)
        table = flux * ((freqs / 100e6)[:, None] ** -2.0)
        spectrum = PointSpectrum(flux=table, frequencies=freqs)
    sky = create_from_arrays(
        ra_rad=rng.uniform(0, 2 * np.pi, 48),
        dec_rad=np.arcsin(rng.uniform(-1, 1, 48)),
        flux=flux,
        spectral_index=np.full(48, index),
        ref_freq=np.full(48, 100e6),
        reference_frequency=100e6,
        model_name="zero-mean",
        precision=PRECISION,
    )
    if spectrum is not None:
        sky = sky.replace(point=dataclasses.replace(sky.point, spectrum=spectrum))
    path = str(tmp_path / "map.skyh5")
    save_skyh5(sky, path)
    for back in (
        load_skyh5(path, precision=PRECISION),
        load_pyradiosky_file(path, precision=PRECISION),
    ):
        assert back.n_point_sources == 48
        np.testing.assert_array_equal(back.point.flux, flux)
        # pyradiosky stores the positions as degrees.
        np.testing.assert_allclose(back.point.ra_rad, sky.point.ra_rad, rtol=1e-15)
        np.testing.assert_allclose(back.point.dec_rad, sky.point.dec_rad, atol=1e-15)
        if channels is None:
            np.testing.assert_array_equal(back.point.spectral_index, np.full(48, -0.7))
        else:
            np.testing.assert_array_equal(back.point.spectrum.flux, table)
            np.testing.assert_array_equal(back.point.spectrum.frequencies, freqs)


@pytest.mark.parametrize("policy", ["warn", "error"])
def test_a_one_channel_full_file_keeps_its_sample(tmp_path, policy):
    path = _write(tmp_path / "one.skyh5", "full", [150e6], [[2.0, 3.0]])
    with warnings.catch_warnings():
        warnings.simplefilter("error", LossyConversionWarning)
        sky = load_pyradiosky_file(
            path, precision=PRECISION, spectral_loss_policy=policy, frequencies=[150e6]
        )
        np.testing.assert_array_equal(sky.point.spectrum.flux, [[2.0, 3.0]])
        np.testing.assert_array_equal(sky.point.spectrum.frequencies, [150e6])
        # The sample holds at its own frequency and at no other, as for any
        # other 'full' file.
        with pytest.raises(OffGridFrequencyError):
            load_pyradiosky_file(
                path,
                precision=PRECISION,
                spectral_loss_policy=policy,
                frequencies=[150e6, 200e6],
            )


def test_a_one_channel_subband_file_is_still_a_loss(tmp_path):
    path = _write(tmp_path / "band.skyh5", "subband", [150e6], [[2.0, 3.0]])
    with pytest.warns(LossyConversionWarning, match="spectrum cannot be preserved"):
        sky = load_pyradiosky_file(path, precision=PRECISION)
    assert sky.point.spectrum is None
    with pytest.raises(ValueError, match="spectrum cannot be preserved"):
        load_pyradiosky_file(path, precision=PRECISION, spectral_loss_policy="error")


def test_both_skyh5_loaders_store_the_same_fallback_index(tmp_path):
    """Hand slopes between 100 and 400 MHz: 8 -> 2 is -1, -1 -> -2 is 1/2; a
    sign change and a zero have no log slope and give 0."""
    flux = np.array(
        [[8.0, -1.0, 1.0, 0.0], [7.0, 5.0, 5.0, 5.0], [2.0, -2.0, -1.0, 3.0]]
    )
    freqs = [100e6, 200e6, 400e6]
    one_file = _write(tmp_path / "all.skyh5", "full", freqs, flux)
    each = [
        _write(tmp_path / f"c{i}.skyh5", "full", [freq], flux[i : i + 1])
        for i, freq in enumerate(freqs)
    ]
    single = load_pyradiosky_file(one_file, precision=PRECISION).point
    multi = load_skyh5_multifile(filenames=each, precision=PRECISION).point
    np.testing.assert_allclose(single.spectral_index, [-1.0, 0.5, 0.0, 0.0], atol=1e-15)
    np.testing.assert_array_equal(multi.spectral_index, single.spectral_index)
    np.testing.assert_array_equal(multi.spectrum.flux, single.spectrum.flux)
    # One channel has no slope, in either loader.
    for sky in (
        load_pyradiosky_file(each[0], precision=PRECISION),
        load_skyh5_multifile(filenames=each[:1], precision=PRECISION),
    ):
        np.testing.assert_array_equal(sky.point.spectral_index, np.zeros(4))


# ---------------------------------------------------------------------------
# BBS: the frame of a Gaussian's shape
# ---------------------------------------------------------------------------

_HEADER = "Format = Name, Type, Ra, Dec, I, MajorAxis, MinorAxis, Orientation"


def _bbs(tmp_path: Path, text: str, **options: Any):
    path = tmp_path / "sky.skymodel"
    path.write_text(text, encoding="utf-8")
    return load_bbs(str(path), precision=PRECISION, **options)


def _shape(sky: Any) -> list[float]:
    shape = sky.point.morphology
    return [
        float(shape.major_arcsec[0]),
        float(shape.minor_arcsec[0]),
        float(shape.pa_deg[0]),
    ]


def test_orientation_is_absolute_decides_whether_the_frame_is_asked(tmp_path):
    row = "g, GAUSSIAN, 15deg, 60deg, 1, 100, 50, 30"
    absolute = f"{_HEADER}, OrientationIsAbsolute\n{row}, "
    for value in ("true", "True", "1", "y"):
        assert _shape(_bbs(tmp_path, absolute + value + "\n")) == [100, 50, 30]
    default_true = f"{_HEADER}, OrientationIsAbsolute='true'\n{row}, \n"
    assert _shape(_bbs(tmp_path, default_true)) == [100, 50, 30]
    for text in (absolute + "false\n", absolute + "\n", f"{_HEADER}\n{row}\n"):
        with pytest.raises(
            ValueError, match=r"line 2: BBS source 'g'.*gaussian_shape_frame"
        ):
            _bbs(tmp_path, text)
        sky = _bbs(tmp_path, text, gaussian_shape_frame="source")
        assert _shape(sky) == [100, 50, 30]
        assert sky.provenance.reader_conventions == (
            ("bbs:sky.skymodel", "gaussian_shape_frame", "source"),
        )
    with pytest.raises(ValueError, match="OrientationIsAbsolute='maybe'"):
        _bbs(tmp_path, absolute + "maybe\n")


def test_the_frame_is_refused_where_nothing_needs_it(tmp_path):
    for text in (
        f"{_HEADER}, OrientationIsAbsolute\ng, GAUSSIAN, 15deg, 60deg, 1, 9, 5, 3, true\n",
        f"{_HEADER}\np, POINT, 15deg, 60deg, 1, , , \n",
        f"{_HEADER}\ng, GAUSSIAN, 15deg, 60deg, 1, 0, 0, 0\n",
    ):
        with pytest.raises(ValueError, match="gaussian_shape_frame='source' was given"):
            _bbs(tmp_path, text, gaussian_shape_frame="source")


def _dp3_basis(ra: float, dec: float) -> np.ndarray:
    """East, north and up at (ra, dec), as DP3's fillEulerMatrix columns."""
    return np.array(
        [
            [-math.sin(ra), math.cos(ra), 0.0],
            [
                -math.sin(dec) * math.cos(ra),
                -math.sin(dec) * math.sin(ra),
                math.cos(dec),
            ],
            [math.cos(dec) * math.cos(ra), math.cos(dec) * math.sin(ra), math.sin(dec)],
        ]
    )


def _dp3_factor(
    uv: np.ndarray, major: float, minor: float, pa_deg: float
) -> np.ndarray:
    """DP3 ``Simulator::visit(GaussianSource)``: the Gaussian factor at (u, v)
    in wavelengths, with axes in arcsec and its ``phi = pi/2 + PA + pi``."""
    phi = math.pi / 2 + math.radians(pa_deg) + math.pi
    to_sigma = math.radians(1 / 3600) / (2 * math.sqrt(2 * math.log(2)))
    a = major * to_sigma * (uv[0] * math.cos(phi) - uv[1] * math.sin(phi))
    b = minor * to_sigma * (uv[0] * math.sin(phi) + uv[1] * math.cos(phi))
    return np.exp(-2 * math.pi**2 * (a**2 + b**2))


@pytest.mark.parametrize(
    ("ra", "dec", "shape"),
    [
        (40.0, 55.0, (100.0, 40.0, 30.0)),
        (350.0, -10.0, (60.0, 60.0, 0.0)),
        (12.0, 88.0, (80.0, 0.0, 110.0)),
        (100.0, 5.0, (90.0, 20.0, 170.0)),
    ],
)
def test_the_phase_center_frame_gives_dp3s_gaussian_factor(tmp_path, ra, dec, shape):
    """On baselines with w = 0 at the phase centre, where DP3 leaves nothing out,
    its factor with OrientationIsAbsolute false (phase-centre u, v) equals its
    factor with true (u, v at the source) for the loaded ellipse."""
    center = (25.0, 33.0)
    text = f"{_HEADER}\ng, GAUSSIAN, {ra}deg, {dec}deg, 1, {shape[0]}, {shape[1]}, {shape[2]}\n"
    sky = _bbs(
        tmp_path,
        text,
        gaussian_shape_frame="phase_center",
        gaussian_phase_center_deg=center,
    )
    at_source = _dp3_basis(math.radians(ra), math.radians(dec))
    at_center = _dp3_basis(*(math.radians(v) for v in center))
    uv = np.random.default_rng(3).uniform(-2500.0, 2500.0, size=(2, 200))
    baselines = at_center[:2].T @ uv
    at_source_uv = (at_source @ baselines)[:2]
    expected = _dp3_factor(uv, *shape)
    got = _dp3_factor(at_source_uv, *_shape(sky))
    assert expected.min() < 0.5 < expected.max()
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-14)
    # The stated frame is not a formality here: the file's own numbers differ.
    assert np.abs(_dp3_factor(at_source_uv, *shape) - expected).max() > 1e-2
    assert sky.provenance.reader_conventions == (
        ("bbs:sky.skymodel", "gaussian_shape_frame", "phase_center"),
        ("bbs:sky.skymodel", "gaussian_phase_center_deg", "25.0, 33.0"),
    )


def test_a_circle_in_the_image_plane_is_stretched_towards_the_phase_center(tmp_path):
    """60 deg south of the phase centre on its meridian, 1 arcsec of m is
    1 / cos(60 deg) = 2 arcsec of declination."""
    text = f"{_HEADER}\ng, GAUSSIAN, 10deg, -20deg, 1, 30, 30, 0\n"
    options: dict[str, Any] = {"gaussian_shape_frame": "phase_center"}
    shape = _shape(_bbs(tmp_path, text, gaussian_phase_center_deg=(10, 40), **options))
    np.testing.assert_allclose(shape[:2], [60.0, 30.0], rtol=1e-14)
    assert min(shape[2], 180.0 - shape[2]) < 1e-12
    # At the phase centre itself the numbers are the file's.
    assert _shape(
        _bbs(tmp_path, text, gaussian_phase_center_deg=(10, -20), **options)
    ) == [
        30,
        30,
        0,
    ]
    with pytest.raises(ValueError, match=r"BBS source 'g': the source is 100 deg"):
        _bbs(tmp_path, text, gaussian_phase_center_deg=(10, 80), **options)


def test_the_converted_shape_survives_write_bbs(tmp_path):
    text = (
        f"{_HEADER}, ReferenceFrequency='150e6'\n"
        "g, GAUSSIAN, 40deg, 55deg, 1, 100, 40, 30, \n"
    )
    sky = _bbs(
        tmp_path,
        text,
        gaussian_shape_frame="phase_center",
        gaussian_phase_center_deg=(25.0, 33.0),
    )
    out = tmp_path / "out.skymodel"
    write_bbs(sky, str(out))
    assert _shape(load_bbs(str(out), precision=PRECISION)) == _shape(sky)


def test_the_phase_center_is_stated_exactly_when_it_is_used(tmp_path):
    text = f"{_HEADER}\ng, GAUSSIAN, 15deg, 60deg, 1, 100, 50, 30\n"
    with pytest.raises(ValueError, match="needs gaussian_phase_center_deg"):
        _bbs(tmp_path, text, gaussian_shape_frame="phase_center")
    with pytest.raises(ValueError, match="applies only to"):
        _bbs(
            tmp_path,
            text,
            gaussian_shape_frame="source",
            gaussian_phase_center_deg=(1.0, 2.0),
        )
    with pytest.raises(ValueError, match="Dec in"):
        _bbs(
            tmp_path,
            text,
            gaussian_shape_frame="phase_center",
            gaussian_phase_center_deg=(1.0, 92.0),
        )
    config = BbsSourceConfig(
        filename="a",
        gaussian_shape_frame="phase_center",
        gaussian_phase_center_deg=[1, 2],
    )
    assert config.gaussian_phase_center_deg == (1.0, 2.0)
    for options in (
        {"gaussian_shape_frame": "phase_center"},
        {"gaussian_phase_center_deg": [1, 2]},
        {"gaussian_shape_frame": "source", "gaussian_phase_center_deg": [1, 2]},
        {"gaussian_shape_frame": "phase_center", "gaussian_phase_center_deg": [1, 92]},
    ):
        with pytest.raises(ValueError):
            BbsSourceConfig(filename="a", **options)
