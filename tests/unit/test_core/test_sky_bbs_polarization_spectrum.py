"""BBS ``polarization_spectrum``: Q, U and V fixed in Jy or following Stokes I.

Review item 6 of the owner's open points (D23 / D24). On a row without a
``RotationMeasure`` field:

* DP3 (``base/PointSource.cc``, ``PointSource::stokes``) scales only Stokes I
  by the spectrum; Q, U and V keep their reference values in Jy.
* OSKAR (``define_sky_scale_flux_with_frequency.h``) scales Q, U and V by
  ``I(nu) / I(nu0)``.

Expected values are those two rules written out below in plain Python, never
RadioSim's evaluator.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from radiosim import Simulator
from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky.containers.spectral import evaluate_point_flux_at_freq
from radiosim.core.sky.loaders.bbs import load_bbs, write_bbs
from radiosim.core.sky.operations.factories import create_from_arrays
from radiosim.io.config import BbsSourceConfig
from tests.fixtures.configs import (
    backend_execution,
    valid_config_mapping,
    with_receptor_frame,
)

NU0_HZ = 150e6
RATIOS = (0.5, 0.8, 1.0, 1.3, 2.0)
HEADER = (
    "Format = Name, Type, Ra, Dec, I, Q, U, V, SpectralIndex, LogarithmicSI, "
    "ReferenceFrequency='150e6'\n"
)


def log_polynomial(stokes_i, coeffs, ratio):
    exponent = sum(c * math.log10(ratio) ** (k + 1) for k, c in enumerate(coeffs))
    return stokes_i * 10.0**exponent


def ordinary_polynomial(stokes_i, coeffs, ratio):
    return stokes_i + sum(c * (ratio - 1.0) ** (k + 1) for k, c in enumerate(coeffs))


def _load(tmp_path: Path, text: str, **kwargs):
    path = tmp_path / "sky.skymodel"
    path.write_text(text, encoding="utf-8")
    return load_bbs(str(path), precision=PrecisionConfig.double(), **kwargs)


def _stokes(point, nu):
    rm = None if point.polarization is None else point.polarization.rotation_measure
    i, q, u, v = evaluate_point_flux_at_freq(
        point.flux,
        point.stokes_q,
        point.stokes_u,
        point.stokes_v,
        point.spectral_index,
        point.spectral_coeffs,
        point.ref_freq,
        rm,
        None,
        None,
        None,
        None,
        None,
        nu,
        ordinary_polynomial_mask=point.ordinary_polynomial_mask,
        fixed_polarization_mask=point.fixed_polarization_mask,
    )
    return [np.asarray(x, dtype=np.float64) for x in (i, q, u, v)]


ROWS = (
    # name, I, Q, U, V, coeffs, logarithmic
    ("log", 2.0, 0.3, -0.4, 0.1, (-0.7, 0.1), True),
    ("ordinary", 2.0, 0.3, -0.4, 0.1, (3.0, -1.5), False),
)


def _text(rows):
    lines = [HEADER]
    for name, i, q, u, v, coeffs, log in rows:
        terms = "[" + ",".join(repr(c) for c in coeffs) + "]"
        lines.append(
            f"{name}, POINT, 10deg, 20deg, {i!r}, {q!r}, {u!r}, {v!r}, {terms}, "
            f"{'true' if log else 'false'}\n"
        )
    return "".join(lines)


@pytest.mark.parametrize("row", ROWS, ids=[r[0] for r in ROWS])
def test_polarization_spectrum_is_required_for_a_polarized_slope(tmp_path, row):
    with pytest.raises(
        ValueError,
        match=rf"sky\.skymodel, line 2: BBS source '{row[0]}': a spectral slope with "
        r"Q, U or V and no RotationMeasure\. .*state polarization_spectrum: "
        r"'fixed' or 'follows_stokes_i'\. There is no default\.",
    ):
        _load(tmp_path, _text([row]))


@pytest.mark.parametrize("convention", ["fixed", "follows_stokes_i"])
def test_each_reading_follows_its_reader(tmp_path, convention):
    sky = _load(tmp_path, _text(ROWS), polarization_spectrum=convention)
    assert sky.provenance.reader_conventions == (
        ("bbs:sky.skymodel", "polarization_spectrum", convention),
    )
    for ratio in RATIOS:
        i, q, u, v = _stokes(sky.point, ratio * NU0_HZ)
        for index, (_name, i0, q0, u0, v0, coeffs, log) in enumerate(ROWS):
            flux = (log_polynomial if log else ordinary_polynomial)(i0, coeffs, ratio)
            scale = 1.0 if convention == "fixed" else flux / i0
            np.testing.assert_allclose(i[index], flux, rtol=1e-13)
            np.testing.assert_allclose(
                [q[index], u[index], v[index]],
                [q0 * scale, u0 * scale, v0 * scale],
                rtol=1e-13,
                atol=0,
            )


def test_a_fixed_ordinary_row_may_have_zero_stokes_i(tmp_path):
    """DP3 keeps the polarization of a 0 Jy component; it is not a fraction."""
    row = ("zero", 0.0, 0.3, -0.4, 0.1, (3.0, -1.5), False)
    with pytest.raises(ValueError, match="with Stokes I = 0 cannot carry Q, U or V"):
        _load(tmp_path, _text([row]), polarization_spectrum="follows_stokes_i")
    sky = _load(tmp_path, _text([row]), polarization_spectrum="fixed")
    for ratio in RATIOS:
        _i, q, u, v = _stokes(sky.point, ratio * NU0_HZ)
        np.testing.assert_array_equal([q[0], u[0], v[0]], [0.3, -0.4, 0.1])


@pytest.mark.parametrize(
    "text",
    [
        HEADER + "flat, POINT, 10deg, 20deg, 2, 0.3, 0, 0, [], true\n",
        HEADER + "zeros, POINT, 10deg, 20deg, 2, 0, 0, 0, [-0.7], true\n",
        "Format = Name, Type, Ra, Dec, I, Q, U, V, SpectralIndex, "
        "ReferenceFrequency='150e6', RotationMeasure\n"
        "rm, POINT, 10deg, 20deg, 2, 0.3, 0.2, 0, [-0.7], , 3\n",
        "Format = Name, Type, Ra, Dec, I, Q, U, V, SpectralIndex, "
        "ReferenceFrequency='150e6', RotationMeasure\n"
        "rm-zero, POINT, 10deg, 20deg, 2, 0.3, 0.2, 0, [-0.7], , 0\n",
        "10.0 20.0 2.0 0.3 0.2 0.1 150e6 -0.7\n",
    ],
    ids=["flat", "unpolarized", "rotation-measure", "rotation-measure-0", "numeric"],
)
def test_polarization_spectrum_is_refused_where_no_row_needs_it(tmp_path, text):
    """With a RotationMeasure field Q and U follow I in both readers."""
    with pytest.raises(
        ValueError,
        match=r"polarization_spectrum='fixed' was given, but the file has no row "
        r"with a spectral slope",
    ):
        _load(tmp_path, text, polarization_spectrum="fixed")


def test_numeric_layout_follows_stokes_i_as_oskar_does(tmp_path):
    sky = _load(tmp_path, "10.0 20.0 2.0 0.3 0.2 0.1 150e6 -0.7\n")
    i, q, _u, v = _stokes(sky.point, 2 * NU0_HZ)
    scale = 2.0**-0.7
    np.testing.assert_allclose(
        [i[0], q[0], v[0]], [2 * scale, 0.3 * scale, 0.1 * scale]
    )


def test_config_carries_polarization_spectrum():
    config = BbsSourceConfig(filename="sky.skymodel", polarization_spectrum="fixed")
    assert config.polarization_spectrum == "fixed"
    with pytest.raises(ValueError):
        BbsSourceConfig(filename="sky.skymodel", polarization_spectrum="dp3")


# ---------------------------------------------------------------------------
# Container rules and the paths that cannot keep polarization fixed
# ---------------------------------------------------------------------------


def _fixed_sky(**fields):
    values = {
        "ra_rad": np.deg2rad([10.0, 11.0]),
        "dec_rad": np.deg2rad([20.0, 21.0]),
        "flux": np.array([2.0, 3.0]),
        "spectral_index": np.array([-0.7, -0.5]),
        "stokes_q": np.array([0.3, 0.0]),
        "stokes_v": np.array([0.1, 0.2]),
        "ref_freq": np.array([NU0_HZ, NU0_HZ]),
        "fixed_polarization_mask": np.array([True, False]),
        "precision": PrecisionConfig.double(),
    }
    values.update(fields)
    return create_from_arrays(**values)


def test_a_source_with_a_rotation_measure_cannot_be_fixed():
    with pytest.raises(ValueError, match="nonzero rotation measure cannot have fixed"):
        _fixed_sky(rotation_measure=np.array([2.0, 0.0]))


def test_re_anchoring_keeps_fixed_polarization_in_jy():
    moved = _fixed_sky().with_reference_frequency(2 * NU0_HZ)
    np.testing.assert_allclose(moved.point.stokes_q, [0.3, 0.0])
    np.testing.assert_allclose(moved.point.stokes_v, [0.1, 0.2 * 2.0**-0.5], rtol=1e-14)


@pytest.mark.parametrize(
    "operation",
    ["materialize_healpix_model", "to_pyradiosky"],
)
def test_power_law_only_paths_refuse_fixed_polarization(operation):
    sky = _fixed_sky()
    if operation == "materialize_healpix_model":
        from radiosim.core.sky import materialize_healpix_model

        call = lambda: materialize_healpix_model(  # noqa: E731
            sky, nside=8, frequencies=np.array([NU0_HZ])
        )
    else:
        from radiosim.core.sky.io.serialization import to_pyradiosky

        pytest.importorskip("pyradiosky")
        call = lambda: to_pyradiosky(sky)  # noqa: E731
    with pytest.raises(ValueError, match="does not support polarization fixed in Jy"):
        call()


# ---------------------------------------------------------------------------
# write_bbs keeps the reading where one file can state it
# ---------------------------------------------------------------------------


def test_write_bbs_round_trip_of_fixed_polarization(tmp_path):
    sky = _fixed_sky(stokes_q=np.array([0.3, 0.0]), stokes_v=np.array([0.1, 0.0]))
    path = tmp_path / "written.skymodel"
    write_bbs(sky, str(path))
    again = load_bbs(
        str(path), precision=PrecisionConfig.double(), polarization_spectrum="fixed"
    )
    np.testing.assert_array_equal(again.point.fixed_polarization_mask, [True, False])
    np.testing.assert_array_equal(again.point.stokes_q, sky.point.stokes_q)
    np.testing.assert_array_equal(again.point.stokes_v, sky.point.stokes_v)


def test_write_bbs_keeps_both_readings_beside_a_rotation_measure(tmp_path):
    """The fixed row gets an empty RotationMeasure, the other a 0."""
    sky = _fixed_sky(
        stokes_q=np.array([0.3, 0.2]),
        stokes_u=np.array([0.0, 0.1]),
        stokes_v=np.array([0.1, 0.2]),
        rotation_measure=np.array([0.0, 0.0]),
        fixed_polarization_mask=np.array([True, False]),
        spectral_index=np.array([-0.7, -0.5]),
    )
    third = create_from_arrays(
        ra_rad=np.deg2rad([12.0]),
        dec_rad=np.deg2rad([22.0]),
        flux=np.array([1.0]),
        spectral_index=np.array([0.0]),
        stokes_q=np.array([0.05]),
        stokes_u=np.array([0.0]),
        stokes_v=np.array([0.0]),
        rotation_measure=np.array([4.0]),
        ref_freq=np.array([NU0_HZ]),
        precision=PrecisionConfig.double(),
    )
    from radiosim.core.sky.combine import concat_point_sources
    from radiosim.core.sky.support.point_builder import point_source_data_from_mapping

    data = concat_point_sources(
        [sky, third],
        conversion_frequency=None,
        brightness_conversion=sky.brightness_conversion,
        precision=sky.precision,
        allow_lossy_point_materialization=False,
    )
    both = sky.replace(point=point_source_data_from_mapping(data, sky.precision))
    path = tmp_path / "written.skymodel"
    write_bbs(both, str(path))
    again = load_bbs(
        str(path), precision=PrecisionConfig.double(), polarization_spectrum="fixed"
    )
    np.testing.assert_array_equal(
        again.point.fixed_polarization_mask, [True, False, False]
    )
    for nu in (0.5 * NU0_HZ, 2 * NU0_HZ):
        for got, want in zip(
            _stokes(again.point, nu), _stokes(both.point, nu), strict=True
        ):
            np.testing.assert_allclose(got, want, rtol=1e-14, atol=0)


def test_write_bbs_refuses_both_readings_without_a_rotation_measure(tmp_path):
    sky = _fixed_sky(stokes_q=np.array([0.3, 0.2]))
    with pytest.raises(ValueError, match="cannot hold both"):
        write_bbs(sky, str(tmp_path / "written.skymodel"))


# ---------------------------------------------------------------------------
# Solvers
# ---------------------------------------------------------------------------

LONGITUDE_DEG = 21.4283
LATITUDE_DEG = -30.72152
HEIGHT_M = 1051.69
START_ISO = "2025-01-01T00:00:00"


@pytest.fixture
def _offline_iers():
    from astropy.utils import iers

    previous = iers.conf.auto_download
    iers.conf.auto_download = False
    yield
    iers.conf.auto_download = previous


@pytest.mark.usefixtures("_offline_iers")
@pytest.mark.parametrize("backend", ["numpy", "jax", "dask"])
def test_rime_keeps_fixed_polarization_fixed(tmp_path, backend):
    """At the zenith each visibility is the source coherency, so the cross
    hands and XX - YY are the same at every channel and XX + YY follows I."""
    if backend in ("jax", "dask"):
        pytest.importorskip(backend)
    from astropy import units as u
    from astropy.coordinates import ICRS, AltAz, EarthLocation, SkyCoord
    from astropy.time import Time

    location = EarthLocation.from_geodetic(
        LONGITUDE_DEG * u.deg, LATITUDE_DEG * u.deg, HEIGHT_M * u.m
    )
    source = SkyCoord(
        alt=90.0 * u.deg,
        az=0.0 * u.deg,
        frame=AltAz(obstime=Time(START_ISO, scale="utc"), location=location),
    ).transform_to(ICRS())
    sky_file = tmp_path / "zenith.skymodel"
    sky_file.write_text(
        HEADER.replace("150e6", "120e6")
        + f"zenith, POINT, {float(source.ra.deg)!r}deg, {float(source.dec.deg)!r}deg, "
        "2.0, 0.4, 0.2, -0.1, [-0.7, 0.2], true\n",
        encoding="utf-8",
    )
    ratios = (0.8, 1.0, 1.5)
    frequencies = [r * 120e6 for r in ratios]
    mapping = valid_config_mapping(
        tmp_path,
        frequency={
            "mode": "explicit",
            "channel_frequencies_hz": frequencies,
            "channel_widths_hz": [0.1e6] * len(frequencies),
        },
        sky_sources=[
            {"kind": "bbs", "filename": str(sky_file), "polarization_spectrum": "fixed"}
        ],
        execution=backend_execution(backend),
    )
    mapping["obs_time"] = {
        "start_time": START_ISO,
        "duration_seconds": 1.0,
        "time_step_seconds": 1.0,
        "exposure_rule": "full_cadence",
    }
    result = Simulator.from_mapping(
        with_receptor_frame(mapping), base_dir=tmp_path
    ).run(progress=False)
    cube = np.asarray(result.visibilities)[0]
    cube = cube.reshape(cube.shape[:2] + (2, 2))
    reference = cube[:, ratios.index(1.0)]
    flux = np.array([log_polynomial(2.0, (-0.7, 0.2), r) for r in ratios])
    total = (cube[..., 0, 0] + cube[..., 1, 1]).real
    np.testing.assert_allclose(total, np.broadcast_to(flux, total.shape), rtol=1e-6)
    assert np.max(np.abs(reference[..., 0, 1])) > 0.05
    for index in range(len(ratios)):
        np.testing.assert_allclose(cube[:, index, 0, 1], reference[:, 0, 1], atol=1e-9)
        np.testing.assert_allclose(cube[:, index, 1, 0], reference[:, 1, 0], atol=1e-9)
        np.testing.assert_allclose(
            cube[:, index, 0, 0] - cube[:, index, 1, 1],
            reference[:, 0, 0] - reference[:, 1, 1],
            atol=1e-9,
        )


def test_mmode_takes_fixed_polarization(tmp_path, monkeypatch):
    """The m-mode solver evaluates a fixed row (its accuracy is held in
    ``tests/unit/test_core/test_mmode_qu_transport.py``)."""
    from radiosim.core.mmode import solver
    from radiosim.core.sky.operations import parallel
    from tests.unit.test_simulator.test_mmode_public_capabilities import (
        PipelineReached,
        _mapping,
    )

    sky = _load(
        tmp_path,
        HEADER + "src, POINT, 20.0deg, -75.0deg, 5.0, 0.3, 0, 0, [-0.7], true\n",
        polarization_spectrum="fixed",
    )
    reached: list[object] = []

    def sentinel(request: object) -> None:
        reached.append(request)
        raise PipelineReached

    monkeypatch.setattr(solver, "_mmode_pipeline", sentinel)
    monkeypatch.setattr(parallel, "_run_one_loader", lambda *_args: sky)
    simulator = Simulator.from_mapping(
        with_receptor_frame(_mapping(tmp_path)), base_dir=tmp_path
    )
    with pytest.raises(PipelineReached):
        simulator.run(progress=False)
    assert len(reached) == 1
