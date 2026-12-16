"""Gating tests for the BBS/makesourcedb ``LogarithmicSI`` spectral convention.

``SpectralIndex`` in a BBS / DP3 / WSClean sky model is a log10 polynomial when
``LogarithmicSI`` is true and an ordinary polynomial in Jy when it is false
(the WSClean component-list default)::

    LogarithmicSI=true :  log10 S = log10 I + sum_k c_k (log10(nu/nu0))**(k+1)
    LogarithmicSI=false:  S       = I       + sum_k c_k (nu/nu0 - 1)**(k+1)

(WSClean ``doc/source/component_list.rst``; DP3 ``base/PointSource.cc``.) A
missing value is ``true`` (DP3 ``SkymodelToSourceDB.cc``:
``string2bool(values, fieldNrs[LogSINr], true)``).

Every expected value below comes from the two formulas transcribed in this
module term by term in plain Python (``math.pow``), never from RadioSim's own
evaluator.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import ICRS, AltAz, EarthLocation, SkyCoord
from astropy.time import Time
from astropy.utils import iers

from radiosim import Simulator
from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky.containers.spectral import evaluate_point_flux_at_freq
from radiosim.core.sky.loaders.bbs import _tokenize_data_line, load_bbs, write_bbs
from tests.fixtures.configs import valid_config_mapping

# The WSClean documentation example component list, verbatim apart from the
# elided "[..]" lines (doc/source/component_list.rst, "File format").
WSCLEAN_DOC_NU0_HZ = 125584411.621094
WSCLEAN_DOC_LIST = """\
Format = Name, Type, Ra, Dec, I, SpectralIndex, LogarithmicSI, ReferenceFrequency='125584411.621094', MajorAxis, MinorAxis, Orientation
s0c0,POINT,08:28:05.152,39.35.08.511,0.000748810650400475,[-0.00695379313004673,-0.0849693907803257],false,125584411.621094,,,
s0c1,POINT,08:22:27.658,39.37.38.353,-0.000154968071120503,[-0.000898135869319762,0.0183710297781511],false,125584411.621094,,,
s0c2,POINT,08:18:44.309,39.38.37.773,0.000233552686127518,[-0.000869089801859608,0.0828587947079702],false,125584411.621094,,,
s0c3,POINT,08:03:07.538,39.37.02.717,0.000919058240247659,[0.001264109956439,0.0201438425344451],false,125584411.621094,,,
s1c0,GAUSSIAN,08:31:10.37,41.47.17.131,0.000723326710524984,[0.00344317919656096,-0.115990377833407],false,125584411.621094,83.6144111272856,83.6144111272856,0
s1c1,GAUSSIAN,07:51:09.24,42.32.46.177,0.000660490865128381,[0.00404869217508666,-0.011844732049232],false,125584411.621094,83.6144111272856,83.6144111272856,0
"""

# (name, I, [c0, c1]) transcribed from the list above.
WSCLEAN_DOC_COMPONENTS = (
    ("s0c0", 0.000748810650400475, (-0.00695379313004673, -0.0849693907803257)),
    ("s0c1", -0.000154968071120503, (-0.000898135869319762, 0.0183710297781511)),
    ("s0c2", 0.000233552686127518, (-0.000869089801859608, 0.0828587947079702)),
    ("s0c3", 0.000919058240247659, (0.001264109956439, 0.0201438425344451)),
    ("s1c0", 0.000723326710524984, (0.00344317919656096, -0.115990377833407)),
    ("s1c1", 0.000660490865128381, (0.00404869217508666, -0.011844732049232)),
)

FREQUENCY_RATIOS = (0.5, 0.8, 1.0, 1.3, 2.0)


def ordinary_polynomial(stokes_i: float, coeffs, ratio: float) -> float:
    """WSClean/DP3 LogarithmicSI=false: S = I + sum_k c_k (r - 1)**(k+1)."""
    return stokes_i + sum(
        c * math.pow(ratio - 1.0, k + 1) for k, c in enumerate(coeffs)
    )


def log_polynomial(stokes_i: float, coeffs, ratio: float) -> float:
    """WSClean/DP3 LogarithmicSI=true: S = I * 10**sum_k c_k (log10 r)**(k+1)."""
    exponent = sum(c * math.pow(math.log10(ratio), k + 1) for k, c in enumerate(coeffs))
    return stokes_i * math.pow(10.0, exponent)


def _load(tmp_path: Path, text: str, name: str = "sky.skymodel", **conventions: str):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return load_bbs(str(path), precision=PrecisionConfig.double(), **conventions)


def _stokes_at(point, freq_hz: float):
    """Evaluate a loaded payload through RadioSim's shared point evaluator."""
    rotation_measure = (
        point.polarization.rotation_measure if point.polarization is not None else None
    )
    return evaluate_point_flux_at_freq(
        point.flux,
        point.stokes_q,
        point.stokes_u,
        point.stokes_v,
        point.spectral_index,
        point.spectral_coeffs,
        point.ref_freq,
        rotation_measure,
        None,
        None,
        None,
        None,
        None,
        freq_hz,
        ordinary_polynomial_mask=point.ordinary_polynomial_mask,
    )


def _names(point) -> list[str]:
    assert point.metadata is not None and point.metadata.source_name is not None
    return [str(name) for name in point.metadata.source_name]


# ---------------------------------------------------------------------------
# 1. The WSClean documentation component list (LogarithmicSI=false)
# ---------------------------------------------------------------------------


def test_wsclean_doc_list_is_evaluated_as_ordinary_polynomials(tmp_path):
    # The transcribed formula itself: s1c0 at nu/nu0 = 1.3 is about -8.68 mJy,
    # 7.2333e-4 + 3.4432e-3 * 0.3 - 0.115990 * 0.09.
    _, s1c0_flux, s1c0_coeffs = WSCLEAN_DOC_COMPONENTS[4]
    assert ordinary_polynomial(s1c0_flux, s1c0_coeffs, 1.3) == pytest.approx(
        -8.6828e-3, abs=1e-7
    )

    sky = _load(tmp_path, WSCLEAN_DOC_LIST, gaussian_shape_frame="source")
    point = sky.point
    assert point is not None
    # The negative CLEAN component s0c1 is a valid ordinary-polynomial model
    # and is kept, not dropped.
    assert _names(point) == [name for name, _, _ in WSCLEAN_DOC_COMPONENTS]
    assert point.ordinary_polynomial_mask is not None
    assert bool(np.all(point.ordinary_polynomial_mask))
    np.testing.assert_array_equal(point.ref_freq, WSCLEAN_DOC_NU0_HZ)

    for ratio in FREQUENCY_RATIOS:
        stokes_i, stokes_q, stokes_u, stokes_v = _stokes_at(
            point, ratio * WSCLEAN_DOC_NU0_HZ
        )
        expected = [
            ordinary_polynomial(flux, coeffs, ratio)
            for _, flux, coeffs in WSCLEAN_DOC_COMPONENTS
        ]
        np.testing.assert_allclose(stokes_i, expected, rtol=1e-12, atol=1e-18)
        for polarized in (stokes_q, stokes_u, stokes_v):
            np.testing.assert_array_equal(polarized, 0.0)

    stokes_i_1p3 = _stokes_at(point, 1.3 * WSCLEAN_DOC_NU0_HZ)[0]
    assert stokes_i_1p3[4] == pytest.approx(-8.6828e-3, abs=1e-7)
    # A log10 reading would give +7.2e-4 Jy; the ordinary polynomial is negative.
    assert stokes_i_1p3[4] < 0.0


# ---------------------------------------------------------------------------
# 2. The same coefficients with LogarithmicSI=true (regression guard)
# ---------------------------------------------------------------------------


def _with_logarithmic_si(text: str, value: str) -> str:
    return text.replace(",false,", f",{value},")


@pytest.mark.parametrize("spelling", ["true", "TRUE", "True"])
def test_same_coefficients_with_logarithmic_si_true_are_log10_polynomials(
    tmp_path, spelling
):
    sky = _load(
        tmp_path,
        _with_logarithmic_si(WSCLEAN_DOC_LIST, spelling),
        gaussian_shape_frame="source",
    )
    point = sky.point
    assert point is not None
    assert point.ordinary_polynomial_mask is None
    # A log10 polynomial is undefined for S <= 0: the negative s0c1 is dropped.
    kept = [c for c in WSCLEAN_DOC_COMPONENTS if c[1] > 0]
    assert _names(point) == [name for name, _, _ in kept]
    for ratio in FREQUENCY_RATIOS:
        stokes_i = _stokes_at(point, ratio * WSCLEAN_DOC_NU0_HZ)[0]
        expected = [log_polynomial(flux, coeffs, ratio) for _, flux, coeffs in kept]
        np.testing.assert_allclose(stokes_i, expected, rtol=1e-12)


def test_missing_logarithmic_si_column_defaults_to_log10(tmp_path):
    text = (
        "Format = Name, Type, Ra, Dec, I, SpectralIndex, "
        "ReferenceFrequency='150e6'\n"
        "a, POINT, 10.0deg, -20.0deg, 2.0, [-0.8, 0.3]\n"
    )
    point = _load(tmp_path, text).point
    assert point is not None
    assert point.ordinary_polynomial_mask is None
    for ratio in FREQUENCY_RATIOS:
        stokes_i = _stokes_at(point, ratio * 150e6)[0]
        assert stokes_i[0] == pytest.approx(
            log_polynomial(2.0, (-0.8, 0.3), ratio), rel=1e-12
        )


# ---------------------------------------------------------------------------
# 3. Per-row LogarithmicSI overrides the format default, both ways
# ---------------------------------------------------------------------------

_COEFFS = (-0.8, 0.3)


def _override_text(default: str, rows: list[tuple[str, str]]) -> str:
    header = (
        "Format = Name, Type, Ra, Dec, I, SpectralIndex, "
        f"LogarithmicSI='{default}', ReferenceFrequency='150e6'\n"
    )
    body = "".join(
        f"{name}, POINT, {10.0 + index}deg, -20.0deg, 2.0, [-0.8,0.3], {value}\n"
        for index, (name, value) in enumerate(rows)
    )
    return header + body


@pytest.mark.parametrize(
    ("default", "rows", "expected_ordinary"),
    [
        # Format default false: an explicit true row is logarithmic, a blank
        # row takes the default.
        ("false", [("explicit", "true"), ("blank", "")], [False, True]),
        ("FALSE", [("explicit", "True"), ("blank", "")], [False, True]),
        # Format default true: an explicit false row is ordinary.
        ("true", [("explicit", "false"), ("blank", "")], [True, False]),
        ("True", [("explicit", "False"), ("blank", "")], [True, False]),
    ],
)
def test_per_row_logarithmic_si_overrides_the_format_default(
    tmp_path, default, rows, expected_ordinary
):
    point = _load(tmp_path, _override_text(default, rows)).point
    assert point is not None
    assert _names(point) == [name for name, _ in rows]
    assert point.ordinary_polynomial_mask is not None
    np.testing.assert_array_equal(point.ordinary_polynomial_mask, expected_ordinary)
    for ratio in FREQUENCY_RATIOS:
        stokes_i = _stokes_at(point, ratio * 150e6)[0]
        expected = [
            ordinary_polynomial(2.0, _COEFFS, ratio)
            if ordinary
            else log_polynomial(2.0, _COEFFS, ratio)
            for ordinary in expected_ordinary
        ]
        np.testing.assert_allclose(stokes_i, expected, rtol=1e-12)


@pytest.mark.parametrize("value", ["maybe", "2", "on", "-1", "x"])
def test_invalid_logarithmic_si_value_is_rejected(tmp_path, value):
    """A first character neither true nor false: DP3 refuses, OSKAR reads true."""
    with pytest.raises(
        ValueError,
        match=r"sky\.skymodel, line 2: LogarithmicSI='.*' starts with neither a "
        r"true letter \(t, y, 1\) nor a false one \(f, n, 0\)",
    ):
        _load(tmp_path, _override_text("false", [("bad", value)]))


@pytest.mark.parametrize("default", ["true", "false"])
@pytest.mark.parametrize(
    ("value", "ordinary"),
    [(value, False) for value in ("tru", "Tr", "yep", "Yes please", "10")]
    + [(value, True) for value in ("fals", "nope", "0.5", "N/A", "none")],
)
def test_logarithmic_si_is_read_by_its_first_character(
    tmp_path, default, value, ordinary
):
    """DP3 strToBool and OSKAR both read only the first character."""
    in_row = _load(tmp_path, _override_text(default, [("row", value)])).point
    as_default = _load(tmp_path, _override_text(value, [("blank", "")])).point
    for point in (in_row, as_default):
        assert (point.ordinary_polynomial_mask is not None) == ordinary


@pytest.mark.parametrize("default", ["true", "false"])
@pytest.mark.parametrize(
    ("value", "ordinary"),
    [(value, False) for value in ("T", "t", "True", "yes", "YES", "Y", "y", "1")]
    + [(value, True) for value in ("F", "f", "False", "no", "NO", "N", "n", "0")],
)
def test_logarithmic_si_spellings(tmp_path, default, value, ordinary):
    """The letters of DP3's strToBool, in a row and as a format-line default."""
    in_row = _load(tmp_path, _override_text(default, [("row", value)])).point
    as_default = _load(tmp_path, _override_text(value, [("blank", "")])).point
    for point in (in_row, as_default):
        assert (point.ordinary_polynomial_mask is not None) == ordinary
        expected = ordinary_polynomial if ordinary else log_polynomial
        stokes_i = _stokes_at(point, 1.3 * 150e6)[0]
        np.testing.assert_allclose(stokes_i, [expected(2.0, _COEFFS, 1.3)], rtol=1e-12)


def test_one_term_and_empty_ordinary_polynomials(tmp_path):
    """One coefficient is a straight line in Jy; an empty list is flat."""
    text = (
        "Format = Name, Type, Ra, Dec, I, SpectralIndex, LogarithmicSI, "
        "ReferenceFrequency='150e6'\n"
        "line, POINT, 10.0deg, -20.0deg, 2.0, [0.5], false\n"
        "flat, POINT, 11.0deg, -20.0deg, 3.0, [], false\n"
    )
    point = _load(tmp_path, text).point
    assert point is not None
    # Stored with >= 2 columns so no consumer can read it as a power law.
    assert point.spectral_coeffs is not None and point.spectral_coeffs.shape[1] >= 2
    for ratio in FREQUENCY_RATIOS:
        stokes_i = _stokes_at(point, ratio * 150e6)[0]
        np.testing.assert_allclose(
            stokes_i,
            [ordinary_polynomial(2.0, (0.5,), ratio), 3.0],
            rtol=1e-12,
        )


@pytest.mark.parametrize(
    "text",
    [
        "Format = Name, Type, Ra, Dec, I, ReferenceFrequency, SpectralIndex, "
        "LogarithmicSI\nflat, POINT, 10deg, -20deg, 3.0, 150e6, [], true\n",
        "Format = Name, Type, Ra, Dec, I, ReferenceFrequency, SpectralIndex\n"
        "flat, POINT, 10deg, -20deg, 3.0, 150e6, \n",
        "Format = Name, Type, Ra, Dec, I, ReferenceFrequency\n"
        "flat, POINT, 10deg, -20deg, 3.0, 150e6\n",
        "10.0 -20.0 3.0 0 0 0 150e6\n",
    ],
    ids=["log-empty-list", "log-empty-field", "no-column", "numeric-layout"],
)
def test_an_empty_spectral_index_is_flat_on_a_logarithmic_row(tmp_path, text):
    """No spectral terms means a flat spectrum (DP3 hasSpectralTerms), never -0.7."""
    point = _load(tmp_path, text).point
    assert point is not None
    for ratio in FREQUENCY_RATIOS:
        stokes_i = _stokes_at(point, ratio * 150e6)[0]
        assert float(stokes_i[0]) == 3.0


# ---------------------------------------------------------------------------
# 4. End to end: YAML (kind: bbs) -> Simulator -> rime visibilities
# ---------------------------------------------------------------------------

E2E_NU0_HZ = 120e6
E2E_RATIOS = (0.8, 1.0, 1.3, 1.5)
E2E_STOKES = (2.0, 0.4, 0.2, -0.1)  # I, Q, U, V at nu0 (Jy)
E2E_COEFFS = (3.0, -15.0)  # S = 2 + 3x - 15x**2, x = nu/nu0 - 1; < 0 at 1.5
LONGITUDE_DEG = 21.4283
LATITUDE_DEG = -30.72152
HEIGHT_M = 1051.69
START_ISO = "2025-01-01T00:00:00"


@pytest.fixture
def _offline_iers():
    previous = iers.conf.auto_download
    iers.conf.auto_download = False
    yield
    iers.conf.auto_download = previous


def _zenith_icrs() -> SkyCoord:
    location = EarthLocation.from_geodetic(
        LONGITUDE_DEG * u.deg, LATITUDE_DEG * u.deg, HEIGHT_M * u.m
    )
    return SkyCoord(
        alt=90.0 * u.deg,
        az=0.0 * u.deg,
        frame=AltAz(obstime=Time(START_ISO, scale="utc"), location=location),
    ).transform_to(ICRS())


@pytest.mark.usefixtures("_offline_iers")
@pytest.mark.parametrize("backend", ["numpy", "jax"])
def test_simulator_visibilities_follow_the_ordinary_polynomial(tmp_path, backend):
    if backend == "jax":
        pytest.importorskip("jax")
    source = _zenith_icrs()
    stokes_i, stokes_q, stokes_u, stokes_v = E2E_STOKES
    sky_file = tmp_path / "zenith.skymodel"
    sky_file.write_text(
        "Format = Name, Type, Ra, Dec, I, Q, U, V, SpectralIndex, "
        "LogarithmicSI='false', ReferenceFrequency='120e6'\n"
        f"zenith, POINT, {float(source.ra.deg)!r}deg, {float(source.dec.deg)!r}deg, "
        f"{stokes_i}, {stokes_q}, {stokes_u}, {stokes_v}, "
        f"[{E2E_COEFFS[0]},{E2E_COEFFS[1]}],\n",
        encoding="utf-8",
    )
    frequencies = [ratio * E2E_NU0_HZ for ratio in E2E_RATIOS]
    mapping = valid_config_mapping(
        tmp_path,
        frequency={
            "mode": "explicit",
            "channel_frequencies_hz": frequencies,
            "channel_widths_hz": [0.1e6] * len(frequencies),
        },
        sky_sources=[
            {
                "kind": "bbs",
                "filename": str(sky_file),
                "polarization_spectrum": "follows_stokes_i",
            }
        ],
        execution={"backend": backend},
    )
    mapping["obs_time"] = {
        "start_time": START_ISO,
        "duration_seconds": 1.0,
        "time_step_seconds": 1.0,
        "exposure_rule": "full_cadence",
    }
    # A rime run whose result the receptor frame can change names it; ``celestial``
    # is the frame these values were pinned under.
    mapping.setdefault("receptors", {})["frame"] = "celestial"
    simulator = Simulator.from_mapping(mapping, base_dir=tmp_path)
    result = simulator.run(progress=False)

    # The first time sample puts the source on the zenith, where the analytic
    # beam is exactly 1 and every baseline phase is 1, so each 2x2 visibility
    # is the source coherency at that frequency and nothing else depends on nu.
    assert tuple(label.lower() for label in result.correlations) == (
        "xx",
        "xy",
        "yx",
        "yy",
    )
    visibilities = np.asarray(result.visibilities)[0]  # (baseline, frequency, 4)
    cube = visibilities.reshape(visibilities.shape[:2] + (2, 2))
    expected_flux = np.array(
        [ordinary_polynomial(stokes_i, E2E_COEFFS, r) for r in E2E_RATIOS]
    )
    assert expected_flux[-1] < 0.0  # the polynomial crosses zero inside the band
    reference_index = E2E_RATIOS.index(1.0)

    total_intensity = cube[..., 0, 0] + cube[..., 1, 1]
    np.testing.assert_allclose(
        total_intensity.real,
        np.broadcast_to(expected_flux, total_intensity.shape),
        rtol=1e-6,
        atol=1e-9,
    )
    np.testing.assert_allclose(total_intensity.imag, 0.0, atol=1e-8)

    # Q/U/V follow the same fractional shape S(nu)/S(nu0): every correlation at
    # nu is the nu0 correlation times that ratio.
    shape = expected_flux / stokes_i
    reference = cube[:, reference_index]
    assert np.max(np.abs(reference[..., 0, 1])) > 0.05  # polarized cross hands
    expected_cube = reference[:, None] * shape[None, :, None, None]
    np.testing.assert_allclose(cube, expected_cube, rtol=1e-6, atol=1e-9)


def test_mmode_rejects_an_ordinary_polynomial_bbs_sky(tmp_path, monkeypatch):
    """A one-term ordinary polynomial must not pass mmode's power-law gate."""
    from radiosim.core.mmode import solver
    from radiosim.core.sky.operations import parallel
    from radiosim.io.config_resolution import UnsupportedConfigError
    from tests.unit.test_simulator.test_mmode_public_capabilities import (
        PipelineReached,
        _mapping,
    )

    sky = _load(
        tmp_path,
        "Format = Name, Type, Ra, Dec, I, SpectralIndex, LogarithmicSI, "
        "ReferenceFrequency='100e6'\n"
        "line, POINT, 20.0deg, -75.0deg, 5.0, [0.5], false\n",
    )
    reached: list[object] = []

    def sentinel(request: object) -> None:
        reached.append(request)
        raise PipelineReached

    monkeypatch.setattr(solver, "_mmode_pipeline", sentinel)
    monkeypatch.setattr(parallel, "_run_one_loader", lambda *_args: sky)
    simulator = Simulator.from_mapping(_mapping(tmp_path), base_dir=tmp_path)
    with pytest.raises(UnsupportedConfigError) as raised:
        simulator.run(progress=False)
    assert any(issue.code == "mmode_public_spectrum" for issue in raised.value.issues)
    assert reached == []


# ---------------------------------------------------------------------------
# 5. write_bbs / load_bbs round trip
# ---------------------------------------------------------------------------


def test_write_bbs_round_trip_preserves_ordinary_and_log_spectra(tmp_path):
    text = (
        "Format = Name, Type, Ra, Dec, I, Q, U, V, SpectralIndex, LogarithmicSI, "
        "ReferenceFrequency='150e6', MajorAxis, MinorAxis, Orientation\n"
        "ordinary, POINT, 10.0deg, -20.0deg, 2.0, 0.4, 0.2, -0.1, "
        "[3.0,-15.0,0.25], false, , , ,\n"
        "negative, GAUSSIAN, 11.0deg, -21.0deg, -0.5, 0, 0, 0, "
        "[0.125], false, 140e6, 30.0, 20.0, 45.0\n"
        "logarithmic, POINT, 12.0deg, -22.0deg, 1.5, 0.1, 0.0, 0.0, "
        "[-0.8,0.3], true, , , ,\n"
    )
    original = _load(
        tmp_path,
        text,
        "original.skymodel",
        polarization_spectrum="follows_stokes_i",
        gaussian_shape_frame="source",
    )
    written = tmp_path / "written.skymodel"
    write_bbs(original, str(written))
    rows = [
        _tokenize_data_line(row)
        for row in written.read_text(encoding="utf-8").splitlines()[1:]
    ]
    assert [row[0] for row in rows] == ["ordinary", "negative", "logarithmic"]
    # Name, Type, Ra, Dec, I, Q, U, V, ReferenceFrequency, SpectralIndex,
    # LogarithmicSI, ...
    assert [row[10] for row in rows] == ["false", "false", "true"]

    reloaded = load_bbs(
        str(written),
        precision=PrecisionConfig.double(),
        polarization_spectrum="follows_stokes_i",
    )
    assert reloaded.point is not None and original.point is not None
    np.testing.assert_array_equal(
        reloaded.point.ordinary_polynomial_mask, [True, True, False]
    )
    np.testing.assert_array_equal(
        reloaded.point.spectral_coeffs, original.point.spectral_coeffs
    )
    np.testing.assert_array_equal(reloaded.point.ref_freq, [150e6, 140e6, 150e6])
    assert reloaded.point == original.point

    for ratio in (0.5, 0.9, 1.0, 1.25, 1.5):
        freq = ratio * 150e6
        np.testing.assert_array_equal(
            np.stack(_stokes_at(reloaded.point, freq)),
            np.stack(_stokes_at(original.point, freq)),
        )
        stokes_i = _stokes_at(reloaded.point, freq)[0]
        expected = [
            ordinary_polynomial(2.0, (3.0, -15.0, 0.25), ratio),
            ordinary_polynomial(-0.5, (0.125,), freq / 140e6),
            log_polynomial(1.5, (-0.8, 0.3), ratio),
        ]
        np.testing.assert_allclose(stokes_i, expected, rtol=1e-12)


# ---------------------------------------------------------------------------
# Paths that cannot evaluate an ordinary polynomial refuse it loudly
# ---------------------------------------------------------------------------


def test_power_law_only_paths_refuse_ordinary_polynomials(tmp_path):
    from radiosim.core.sky.combine import prepare_sky_model
    from radiosim.core.sky.io.serialization import to_pyradiosky
    from radiosim.core.sky.operations.operations import materialize_healpix_model

    sky = _load(tmp_path, WSCLEAN_DOC_LIST, gaussian_shape_frame="source")
    # Isolate spectral rejection from the independent Gaussian morphology guard.
    point = sky.point
    assert point is not None and point.morphology is not None
    delta = (point.morphology.major_arcsec == 0) & (point.morphology.minor_arcsec == 0)
    sky = sky.replace(point=point.masked(delta))
    with pytest.raises(ValueError, match="ordinary-polynomial"):
        materialize_healpix_model(sky, nside=8, frequencies=np.array([1.2e8]))
    with pytest.raises(ValueError, match="ordinary-polynomial"):
        to_pyradiosky(sky)
    # Both routes into HEALPix maps refuse the rows before the per-channel flux
    # scale of operations/convert.py, which has no ordinary-polynomial mask.
    with pytest.raises(ValueError, match="ordinary-polynomial"):
        prepare_sky_model(
            [sky],
            representation="healpix_map",
            nside=8,
            frequencies=np.array([1.2e8]),
        )
    maps = materialize_healpix_model(
        _load(tmp_path, _override_text("true", [("log", "")])),
        nside=8,
        frequencies=np.array([1.2e8]),
    )
    with pytest.raises(ValueError, match="ordinary-polynomial"):
        prepare_sky_model(
            [sky, maps],
            representation="healpix_map",
            nside=8,
            frequencies=np.array([1.2e8]),
            assume_disjoint=True,
            mixed_model_policy="allow",
        )
    with pytest.raises(NotImplementedError, match="polynomial spectral_coeffs"):
        sky.with_reference_frequency(150e6)
    # A negative ordinary reference flux is an acceptable value.
    sky.check()


def test_container_invariants_for_ordinary_polynomial_rows():
    from radiosim.core.sky.containers import PointSourceData
    from radiosim.core.sky.containers.constants import SpectralType

    def build(**overrides):
        fields = {
            "ra_rad": np.array([0.1, 0.2]),
            "dec_rad": np.array([-0.3, -0.4]),
            "flux": np.array([1.0, 2.0]),
            "spectral_index": np.array([-0.7, 0.0]),
            "stokes_q": np.zeros(2),
            "stokes_u": np.zeros(2),
            "stokes_v": np.zeros(2),
            "ref_freq": np.full(2, 1e8),
            "spectral_coeffs": np.array([[-0.7, 0.0], [0.5, 0.0]]),
            "ordinary_polynomial_mask": np.array([False, True]),
        }
        fields.update(overrides)
        return PointSourceData(**fields)

    point = build()
    assert point.spectral_type is SpectralType.ORDINARY_POLYNOMIAL
    assert SpectralType.ORDINARY_POLYNOMIAL in point.populated_spectral_fields
    assert build(ordinary_polynomial_mask=np.array([False, False])).spectral_type is (
        SpectralType.LOG_POLYNOMIAL
    )
    assert build(ordinary_polynomial_mask=np.array([False, False])) == build(
        ordinary_polynomial_mask=None
    )
    with pytest.raises(ValueError, match="boolean"):
        build(ordinary_polynomial_mask=np.array([0, 1]))
    with pytest.raises(ValueError, match="at least two columns"):
        build(spectral_coeffs=np.array([[-0.7], [0.5]]))
    with pytest.raises(ValueError, match="zero reference Stokes I"):
        build(flux=np.array([1.0, 0.0]), stokes_q=np.array([0.0, 0.1]))


@pytest.mark.parametrize("inside", [" t", " f", "  ", " 1"])
def test_a_blank_inside_the_quotes_is_the_first_character(tmp_path, inside):
    """DP3 unquotes without trimming inside, so the blank is refused (OSKAR: true)."""
    message = r"LogarithmicSI='.*' starts with neither a true letter"
    with pytest.raises(ValueError, match=rf"line 2: {message}"):
        _load(tmp_path, _override_text("false", [("row", f"'{inside}'")]))
    with pytest.raises(ValueError, match=rf"line 2: {message}"):
        _load(tmp_path, _override_text(inside, [("blank", "")]))
