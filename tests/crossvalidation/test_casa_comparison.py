"""Cross-simulator comparison of G, B, Kd, D, X and circular P against CASA.

Runs only in the optional ``crossval-casa`` pixi environment (conda-forge
``casatools`` 6.8.0.3 with casacore 3.8.1 and the ``casadata`` measures
wheel; ``casatasks`` is not needed);
elsewhere the module skips at import.  Marked ``crossval`` and ``slow``::

    pixi run -e crossval-casa crossval-casa

What is compared (audit case W2-07, "corrupt" route)
====================================================

RadioSim writes a Measurement Set of an uncorrupted run (``U``) and one MS per
corrupted run (``C``), each with exactly one Jones term.  CASA then corrupts
``U`` with a caltable holding the same term -- ``calibrater.setapply`` +
``corrupt``, which writes ``J_i V J_j^H`` with CASA's own Jones matrices into
``MODEL_DATA`` -- and the result must equal ``C``'s ``DATA``.  CASA runs in a
separate process (``casa_worker.py``), because RadioSim's MS writer loads
``python-casacore`` and ``casatools`` its own casacore.  CASA reads its measures
from the ``casadata`` package through a site configuration in the test's
temporary directory, and never ``~/.casa``.

The convention mapping, stated before any number is looked at
=============================================================

The MS is written with ``export_pol_convention='sum'`` (values as computed)
and ``export_feed_label_order='x_east'`` (RadioSim's feed 0 is the file's
receptor 0).  RadioSim's MS ``DATA`` then carries RadioSim's internal
convention, which is CASA's (``docs/user_guide/jones_terms.rst``, measured in
audit W2-07), so with ``jones.value_convention: casa_disk``:

* ``G``: ``CPARAM = (1 + a) exp(i phi)`` per feed, unchanged.
* ``B``: ``CPARAM = sum_k c_k x^k`` per channel, unchanged.
* ``Kd``: CASA's ``K`` is ``exp(+2 pi i tau_K (nu - nu_K))`` with ``nu_K`` the
  table's single-channel frequency (read from the table, not assumed);
  RadioSim's is ``exp(-2 pi i tau (nu - nu_ref))``.  So RadioSim runs with
  ``reference_frequency_hz = nu_K`` and CASA's ``FPARAM = -tau`` (in ns).
* ``D``: CASA ``Dfgen`` is the full matrix ``[[1, c0], [c1, 1]]``, so
  ``c0 = d0``, ``c1 = d1``, unchanged.  (CASA's ``D``/``Df`` types are a
  linearised leakage and are not compared.)
* ``X``: RadioSim's ``diag(1, exp(i phi))`` equals
  ``exp(i phi) diag(exp(-i phi), 1)``; CASA's ``Xf`` puts its phase on feed 0,
  so ``Xf = exp(-i phi)`` plus a scalar ``G`` table of ``exp(i phi)`` on both
  feeds.

Circular receptors with ``parang=True`` (audit item w3-nc-6)
============================================================

RadioSim's ``U`` (circular, ``celestial``) and ``C`` (circular, ``az_za``) of
one polarized source; CASA corrupts ``U`` with ``setapply(type='P')`` (what
``applycal(parang=True)`` adds) after setting its copy's ``MOUNT`` to
``ALT-AZ`` (RadioSim writes ``other`` for a layout file with no mount) and its
``FIELD`` to the source, because CASA rotates by the parallactic angle of the
field direction, RadioSim by each source's.  Mapping, stated first:

* Both write the circular rotation as ``P = diag(exp(-i a), exp(+i a))`` on
  ``(R, L)`` applied as ``P V P^H``, ``a`` the angle plus the receptor angle
  (0 here).  RadioSim's ``a`` is the site's apparent parallactic angle ``psi``
  for every antenna; CASA's is each antenna's own ``chi_a``, at its own ITRF
  position.  ``chi_a`` comes from CASA's ``measures`` tool (worker op
  ``parangle``: position angle of the ``HADEC`` pole in ``AZEL``; it equals
  what ``corrupt`` applies to 3e-8 rad), ``psi`` from astropy, and
  ``D_p C D_q^H`` with ``D = diag(exp(-i d), exp(+i d))``,
  ``d = chi_a - psi``, is compared with CASA: the reference's angle
  transferred, never fitted.
* casacore's ``AZEL`` zenith is geocentric; RadioSim's vertical (and an
  alt-az mount's axis) is geodetic.  At the shared site (-30.72 deg) that puts
  CASA's angle 2.5e-3 rad from astropy's apparent one, and astropy's angle
  recomputed with the geocentric latitude leaves 1.2e-5 rad (a prototype run,
  2026-12-11).  The case therefore runs at latitude 0, where the two
  latitudes coincide.
* What is left of ``chi_a - q_a`` (astropy at antenna ``a``, geocentric
  latitude) is casacore-versus-astropy astrometry, 2.1e-6 rad for this source
  (6.3e-6 for another direction in the prototype; casadata's dUT1 is within
  1.7e-4 s of the pinned table, so not that).  It is checked against
  ``1e-5`` rad, a stated tolerance, not a derived floor.

Controls: the cube without the per-antenna transfer (2.3e-5, 19 times the
bound), the opposite rotation sense, and CASA against the unrotated ``U``.

Tolerance
=========

Both ``DATA`` columns are complex64, and CASA's ``corrupt`` works in single
precision.  Each stored component is rounded once (``u32 = 2**-24`` relative)
and CASA's ``J V J^H`` adds a handful of single-precision products, so the
expected relative residual is a few ``u32``; the audit measured 1.2e-7 to
3.7e-7 per term.  The bound is ``20 * u32`` (1.2e-6).  Each term has a
control with the wrong mapping (conjugated gain, swapped leakage, opposite
delay sign, the ``Xf`` phase with the wrong sign) that must fail.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytestmark = [pytest.mark.crossval, pytest.mark.slow]

if (
    importlib.util.find_spec("casatools") is None
    or importlib.util.find_spec("casadata") is None
):
    pytest.skip(
        "CASA (casatools, casadata) is only present in the optional "
        "`crossval-casa` pixi environment; run `pixi run -e crossval-casa crossval-casa`",
        allow_module_level=True,
    )

import crossval_shared as shared  # noqa: E402

WORKER = Path(__file__).with_name("casa_worker.py")
REFERENCE_CASATOOLS_VERSION = "6.8.0-3"
U32 = 2.0**-24
BOUND = 20.0 * U32

DIAMETER_M = 10.0
ANTENNA_ENU_M = (
    (0.0, 0.0, 0.0),
    (24.0, 9.0, 0.5),
    (-13.0, 31.0, -0.8),
    (40.0, -22.0, 1.2),
)
FREQUENCIES_HZ = (1.10e8, 1.20e8, 1.30e8, 1.40e8)
CHANNEL_WIDTH_HZ = 1.0e7
START_TIME_ISO = "2025-01-01T00:00:00"
TIME_SAMPLES = 2
CADENCE_S = 300.0
SOURCE_COUNT = 6
SKY_SEED = 20261116

GAIN_AMPLITUDE_ERROR = ((0.05, -0.03), (-0.02, 0.07), (0.11, 0.0), (-0.06, 0.04))
GAIN_PHASE_RAD = ((0.3, -0.2), (-0.45, 0.1), (0.05, 0.6), (-0.15, -0.35))
BANDPASS_REFERENCE_HZ = 1.25e8
BANDPASS_SCALE_HZ = 1.5e7
BANDPASS_COEFFICIENTS = (
    (
        ((1.0, 0.0), (0.02, 0.01), (-0.01, 0.0)),
        ((1.0, 0.0), (-0.03, 0.02), (0.005, -0.004)),
    ),
    (
        ((1.0, 0.0), (0.01, -0.02), (0.0, 0.01)),
        ((1.0, 0.0), (0.04, 0.0), (-0.02, 0.003)),
    ),
    (((1.0, 0.0), (-0.02, 0.0), (0.01, 0.01)), ((1.0, 0.0), (0.0, 0.03), (0.0, -0.01))),
    (
        ((1.0, 0.0), (0.03, 0.01), (-0.004, 0.0)),
        ((1.0, 0.0), (-0.01, -0.01), (0.006, 0.002)),
    ),
)
DELAY_S = ((2.0e-9, -3.5e-9), (5.0e-9, 1.2e-9), (-4.1e-9, 0.7e-9), (2.6e-9, -1.1e-9))
LEAKAGE = (
    (0.031 + 0.012j, -0.019 + 0.027j),
    (-0.024 + 0.041j, 0.038 - 0.015j),
    (0.017 - 0.036j, -0.029 - 0.022j),
    (-0.045 - 0.008j, 0.011 + 0.049j),
)
CROSSHAND_PHASE_RAD = (0.4, -0.7, 1.1, 0.25)


@pytest.fixture(autouse=True)
def _pinned_earth_orientation():
    """Every reference-side astropy transform uses RadioSim's pinned IERS table."""
    with shared.pinned_earth_orientation():
        yield


@pytest.fixture(scope="module")
def casa_environment(tmp_path_factory):
    """Subprocess environment: CASA site config in a temporary directory, no ``~/.casa``."""
    root = tmp_path_factory.mktemp("casa-config")
    spec = importlib.util.find_spec("casadata")
    measures = Path(spec.origin).parent / "__data__"
    site = root / "casasiteconfig.py"
    site.write_text(
        "\n".join(
            [
                f"measurespath = {str(measures)!r}",
                "datapath = [measurespath]",
                "measures_auto_update = False",
                "data_auto_update = False",
                f"cachedir = {str(root / 'cache')!r}",
                f"logfile = {str(root / 'casa.log')!r}",
                "nologger = True",
                "nogui = True",
                "agg = True",
                "skipnetworkcheck = True",
                "",
            ]
        )
    )
    env = dict(os.environ)
    env.update(
        {
            "CASASITECONFIG": str(site),
            "MPLCONFIGDIR": str(root / "mpl"),
            "XDG_CACHE_HOME": str(root / "xdg-cache"),
            "XDG_CONFIG_HOME": str(root / "xdg-config"),
        }
    )
    return env


def _casa(env: dict, request: dict, work: Path) -> dict[str, np.ndarray]:
    work.mkdir(parents=True, exist_ok=True)
    request = {**request, "work": str(work), "out": str(work / "result.npz")}
    request_file = work / "request.json"
    request_file.write_text(json.dumps(request))
    process = subprocess.run(
        [sys.executable, "-I", str(WORKER), str(request_file)],
        cwd=work,
        env=env,
        capture_output=True,
        text=True,
    )
    assert process.returncode == 0, process.stdout[-4000:] + process.stderr[-4000:]
    with np.load(work / "result.npz") as data:
        return {key: data[key] for key in data.files}


def _jones(term: str, nu_k: float) -> dict:
    antennas = range(len(ANTENNA_ENU_M))
    if term == "G":
        block = {
            "per_antenna": [
                {
                    "antenna": a,
                    "feed": f,
                    "amplitude_error": GAIN_AMPLITUDE_ERROR[a][f],
                    "phase_error_rad": GAIN_PHASE_RAD[a][f],
                }
                for a in antennas
                for f in (0, 1)
            ]
        }
    elif term == "B":
        block = {
            "model": {"kind": "polynomial", "coefficients": [1.0]},
            "per_antenna": [
                {
                    "antenna": a,
                    "feed": f,
                    "model": {
                        "kind": "polynomial",
                        "coefficients": [list(c) for c in BANDPASS_COEFFICIENTS[a][f]],
                        "reference_frequency_hz": BANDPASS_REFERENCE_HZ,
                        "scale_frequency_hz": BANDPASS_SCALE_HZ,
                    },
                }
                for a in antennas
                for f in (0, 1)
            ],
        }
    elif term == "Kd":
        block = {
            "reference_frequency_hz": nu_k,
            "per_antenna": [
                {"antenna": a, "feed": f, "delay_s": DELAY_S[a][f]}
                for a in antennas
                for f in (0, 1)
            ],
        }
    elif term == "D":
        block = {
            "d_terms": {"kind": "explicit", "d0": [0.0, 0.0], "d1": [0.0, 0.0]},
            "per_antenna": [
                {
                    "antenna": a,
                    "feed": f,
                    "d_term": {
                        "kind": "explicit",
                        "d": [LEAKAGE[a][f].real, LEAKAGE[a][f].imag],
                    },
                }
                for a in antennas
                for f in (0, 1)
            ],
        }
    elif term == "X":
        block = {
            "reference_frequency_hz": 0.0,
            "per_antenna": [
                {"antenna": a, "phase_rad": CROSSHAND_PHASE_RAD[a]} for a in antennas
            ],
        }
    else:
        raise KeyError(term)
    jones = {term: block}
    if term in {"G", "B", "D", "X"}:
        jones["value_convention"] = "casa_disk"
    return jones


def _caltables(term: str, mapping: str, work: Path, frequencies: np.ndarray):
    """``[[viscal, values.npy, singlechan], ...]`` for one term under one mapping."""
    count = len(ANTENNA_ENU_M)
    tables = []

    def save(name, values):
        path = work / f"{name}.npy"
        work.mkdir(parents=True, exist_ok=True)
        np.save(path, values)
        return str(path)

    if term == "G":
        g = (1.0 + np.array(GAIN_AMPLITUDE_ERROR)) * np.exp(
            1j * np.array(GAIN_PHASE_RAD)
        )
        g = g if mapping == "same" else np.conj(g)
        tables.append(["G Jones", save("G", g[:, :, None]), True])
    elif term == "B":
        x = (frequencies - BANDPASS_REFERENCE_HZ) / BANDPASS_SCALE_HZ
        b = np.zeros((count, 2, frequencies.size), complex)
        for a in range(count):
            for f in (0, 1):
                for k, c in enumerate(BANDPASS_COEFFICIENTS[a][f]):
                    b[a, f] += complex(*c) * x**k
        b = b if mapping == "same" else np.conj(b)
        tables.append(["B Jones", save("B", b), False])
    elif term == "Kd":
        sign = -1.0 if mapping == "same" else 1.0
        tau_ns = sign * np.array(DELAY_S) * 1e9
        tables.append(["K Jones", save("K", tau_ns[:, :, None]), True])
    elif term == "D":
        d = np.array(LEAKAGE)
        d = d if mapping == "same" else d[:, ::-1]
        values = np.broadcast_to(d[:, :, None], (count, 2, frequencies.size)).copy()
        tables.append(["Dfgen Jones", save("D", values), False])
    elif term == "X":
        phi = np.array(CROSSHAND_PHASE_RAD)
        sign = -1.0 if mapping == "same" else 1.0
        xf = np.broadcast_to(
            np.exp(sign * 1j * phi)[:, None, None], (count, 1, frequencies.size)
        ).copy()
        tables.append(["Xf Jones", save("Xf", xf), False])
        scalar = np.repeat(np.exp(-sign * 1j * phi)[:, None], 2, axis=1)
        tables.append(["G Jones", save("Xscalar", scalar[:, :, None]), True])
    return tables


def _write_ms(
    tmp_path: Path,
    name: str,
    jones: dict | None,
    ra,
    dec,
    stokes,
    *,
    basis: str = "linear",
    frame: str = "celestial",
) -> Path:
    from radiosim.io.measurement_set import write_measurement_set

    frequencies = np.array(FREQUENCIES_HZ)
    work = tmp_path / name
    work.mkdir(parents=True, exist_ok=True)
    shared.write_point_skyh5(work / "sky.skyh5", ra, dec, stokes, frequencies)
    layout = shared.write_layout(work / "layout.txt", ANTENNA_ENU_M, DIAMETER_M)
    beamfits = shared.write_unit_beamfits(work / "unit.beamfits")
    mapping = shared.base_mapping(
        layout=layout,
        diameter_m=DIAMETER_M,
        skyh5=work / "sky.skyh5",
        start_time_iso=START_TIME_ISO,
        time_samples=TIME_SAMPLES,
        cadence_s=CADENCE_S,
        frequencies_hz=frequencies,
        channel_width_hz=CHANNEL_WIDTH_HZ,
        output=work / "out",
        beams={
            "mode": "shared_fits",
            "beam": {
                "kind": "fits",
                "angular_interpolation": "bilinear",
                "path": str(beamfits),
            },
        },
    )
    mapping["receptors"] = {
        "default": {"basis": basis, "feed_rotation_deg": 0.0},
        "output_basis": "auto",
        "frame": frame,
        **(
            {
                "antenna_geometry": "array_reference",
                "array_reference_tolerance": {"frame_angle_rad": 1e-3},
            }
            if frame == "az_za"
            else {}
        ),
    }
    if jones is not None:
        mapping["jones"] = jones
    result = shared.run_radiosim(mapping)
    feed_order = {"export_feed_label_order": "x_east"} if basis == "linear" else {}
    return write_measurement_set(
        result,
        work / f"{name}.ms",
        overwrite=True,
        export_pol_convention="sum",
        **feed_order,
    )


@pytest.fixture(scope="module")
def sky():
    ra, dec = shared.sources_above_horizon(START_TIME_ISO, SOURCE_COUNT, SKY_SEED, 35.0)
    rng = np.random.default_rng(SKY_SEED + 5)
    intensity = rng.uniform(0.5, 3.0, SOURCE_COUNT)
    stokes = np.zeros((4, len(FREQUENCIES_HZ), SOURCE_COUNT))
    stokes[0] = intensity
    stokes[1] = intensity * rng.uniform(-0.3, 0.3, SOURCE_COUNT)
    stokes[2] = intensity * rng.uniform(-0.3, 0.3, SOURCE_COUNT)
    stokes[3] = intensity * rng.uniform(-0.1, 0.1, SOURCE_COUNT)
    return ra, dec, stokes


@pytest.fixture(scope="module")
def uncorrupted(tmp_path_factory, sky, casa_environment):
    root = tmp_path_factory.mktemp("casa")
    ms = _write_ms(root, "none", None, *sky)
    nu_k = float(
        _casa(
            casa_environment,
            {"op": "kref", "ms": str(ms), "antennas": 4},
            root / "kref",
        )["nu_k_hz"]
    )
    return root, ms, nu_k


def test_casatools_version_is_the_pinned_reference(casa_environment, tmp_path):
    script = tmp_path / "version.py"
    script.write_text(
        "import sys; sys.argv.append('--noconfig')\n"
        "import casatools; print(casatools.version_string())\n"
    )
    process = subprocess.run(
        [sys.executable, "-I", str(script)],
        env=casa_environment,
        capture_output=True,
        text=True,
        cwd=tmp_path,
    )
    assert process.returncode == 0, process.stderr[-2000:]
    assert (
        process.stdout.strip().splitlines()[-1].startswith(REFERENCE_CASATOOLS_VERSION)
    )


@pytest.mark.parametrize("term", ["G", "B", "Kd", "D", "X"])
def test_term_agrees_with_casa_corrupt(term, sky, uncorrupted, casa_environment):
    root, plain_ms, nu_k = uncorrupted
    frequencies = np.array(FREQUENCIES_HZ)
    corrupted_ms = _write_ms(root, f"term-{term}", _jones(term, nu_k), *sky)
    ours = _casa(
        casa_environment, {"op": "read", "ms": str(corrupted_ms)}, root / f"read-{term}"
    )
    results = {}
    for mapping in ("same", "wrong"):
        work = root / f"casa-{term}-{mapping}"
        tables = _caltables(term, mapping, work, frequencies)
        results[mapping] = _casa(
            casa_environment,
            {"op": "corrupt", "ms": str(plain_ms), "tables": tables},
            work,
        )
    for key in ("time", "ant1", "ant2"):
        assert np.array_equal(ours[key], results["same"][key])
    residual = shared.headline_relative(ours["data"], results["same"]["data"])
    control = shared.headline_relative(ours["data"], results["wrong"]["data"])
    shared.emit_metrics(
        f"casa_corrupt_{term}",
        {
            "headline_relative": residual,
            "bound": BOUND,
            "control_wrong_mapping": control,
        },
    )
    assert residual <= BOUND
    assert control > 1e-3


#: The parallactic-angle case is run at the equator: casacore's ``AZEL`` frame
#: has a geocentric zenith, RadioSim's vertical is geodetic, and only at latitude
#: 0 (and the poles) do the two coincide (module docstring).
PARANG_LATITUDE_DEG = 0.0
PARANG_SOURCE_IQUV = (2.0, 0.4, -0.3, 0.1)
#: Astrometry, not a convention: casacore's measures and astropy put the
#: direction's parallactic angle 2.1e-6 rad apart here (module docstring).
#: A stated tolerance, checked loosely, never at machine precision.
PARANG_ASTROMETRY_TOLERANCE_RAD = 1e-5


def _site_parallactic_angle(ra, dec, times_s: np.ndarray) -> np.ndarray:
    """Astropy's apparent parallactic angle at the array's site, one per time.

    From the pressure-zero ``AltAz`` direction, the hour angle and declination
    about the celestial pole of date, then
    ``atan2(sin H, tan(a) cos(dec) - sin(dec) cos H)`` with ``a`` that pole's
    altitude.  No RadioSim code.
    """
    from astropy import units
    from astropy.coordinates import AltAz, SkyCoord
    from astropy.time import Time

    location = shared.earth_location()
    source = SkyCoord(ra=ra * units.rad, dec=dec * units.rad, frame="icrs")
    angles = np.zeros(times_s.size)
    for index, time in enumerate(times_s):
        frame = AltAz(
            obstime=Time(time / 86400.0, format="mjd", scale="utc"),
            location=location,
            pressure=0.0 * units.hPa,
        )
        horizontal = source.transform_to(frame)
        alt, az = float(horizontal.alt.rad[0]), float(horizontal.az.rad[0])
        hour, dec_app, latitude = shared.hour_angle_and_dec_of_date(
            alt, az, frame.obstime, location
        )
        angles[index] = np.arctan2(
            np.sin(hour),
            np.tan(latitude) * np.cos(dec_app) - np.sin(dec_app) * np.cos(hour),
        )
    return angles


def _circular_rotation(data, ant1, ant2, time_index, delta) -> np.ndarray:
    """``D_p V D_q^H`` with ``D(d) = diag(exp(-i d), exp(+i d))`` on ``[RR, RL, LR, LL]``.

    ``delta`` is ``(time, antenna)``; ``data`` is ``(row, chan, corr)``.
    """
    dp = delta[time_index, ant1][:, None]
    dq = delta[time_index, ant2][:, None]
    factors = np.stack(
        [
            np.exp(-1j * (dp - dq)),
            np.exp(-1j * (dp + dq)),
            np.exp(1j * (dp + dq)),
            np.exp(1j * (dp - dq)),
        ],
        axis=-1,
    )
    return data * factors


def test_circular_parallactic_rotation_agrees_with_casa_parang(
    tmp_path, casa_environment, monkeypatch
):
    """Circular receptors on an alt-az mount against CASA's ``parang=True``.

    RadioSim's ``U`` (``celestial``) and ``C`` (``az_za``) cubes of one
    polarized source; CASA corrupts ``U`` with ``setapply(type='P')`` (what
    ``applycal(parang=True)`` adds) after its copy's ``MOUNT`` is set to
    ``ALT-AZ`` and its ``FIELD`` to the source.  CASA rotates each antenna by
    its own angle ``chi_a``; RadioSim rotates every antenna by the site's
    ``psi``.  ``chi_a`` comes from CASA's own ``measures`` tool, ``psi`` from
    astropy; their difference is transferred onto ``C`` by
    :func:`_circular_rotation`, never fitted.
    """
    monkeypatch.setattr(shared, "LATITUDE_DEG", PARANG_LATITUDE_DEG)
    ra, dec = shared.sources_above_horizon(START_TIME_ISO, 1, SKY_SEED + 11, 50.0)
    stokes = np.zeros((4, len(FREQUENCIES_HZ), 1))
    stokes[:, :, 0] = np.array(PARANG_SOURCE_IQUV)[:, None]
    plain_ms = _write_ms(
        tmp_path, "parang-u", None, ra, dec, stokes, basis="circular", frame="celestial"
    )
    rotated_ms = _write_ms(
        tmp_path, "parang-c", None, ra, dec, stokes, basis="circular", frame="az_za"
    )
    ours = _casa(
        casa_environment, {"op": "read", "ms": str(rotated_ms)}, tmp_path / "r"
    )
    theirs = _casa(
        casa_environment,
        {
            "op": "corrupt",
            "ms": str(plain_ms),
            "tables": [],
            "parang": True,
            "mount": "ALT-AZ",
            "field_dir": [float(ra[0]), float(dec[0])],
        },
        tmp_path / "p",
    )
    for key in ("time", "ant1", "ant2"):
        assert np.array_equal(ours[key], theirs[key])
    times = np.unique(ours["time"])
    chi = _casa(
        casa_environment,
        {
            "op": "parangle",
            "ms": str(plain_ms),
            "times": [float(t) for t in times],
            "ra": float(ra[0]),
            "dec": float(dec[0]),
        },
        tmp_path / "a",
    )["parallactic_angle_rad"]
    psi = _site_parallactic_angle(ra, dec, times)
    time_index = np.searchsorted(times, ours["time"])
    mapped = _circular_rotation(
        ours["data"], ours["ant1"], ours["ant2"], time_index, chi - psi[:, None]
    )
    residual = shared.headline_relative(mapped, theirs["data"])
    control_unmapped = shared.headline_relative(ours["data"], theirs["data"])
    control_opposite = shared.headline_relative(
        _circular_rotation(
            ours["data"], ours["ant1"], ours["ant2"], time_index, -chi - psi[:, None]
        ),
        theirs["data"],
    )
    control_unrotated = shared.headline_relative(
        _casa(casa_environment, {"op": "read", "ms": str(plain_ms)}, tmp_path / "u")[
            "data"
        ],
        theirs["data"],
    )
    astrometry = _per_antenna_astrometry_gap(
        plain_ms, casa_environment, ra, dec, chi, times, tmp_path
    )
    shared.emit_metrics(
        "casa_parang_circular",
        {
            "headline_relative": residual,
            "bound": BOUND,
            "max_abs_chi_minus_psi_rad": float(np.max(np.abs(chi - psi[:, None]))),
            "casa_minus_astropy_per_antenna_rad": astrometry,
            "control_without_per_antenna_transfer": control_unmapped,
            "control_opposite_rotation_sense": control_opposite,
            "control_casa_vs_unrotated": control_unrotated,
        },
    )
    assert residual <= BOUND
    assert control_unmapped > BOUND
    assert control_opposite > 1e-2
    assert control_unrotated > 1e-2
    assert astrometry < PARANG_ASTROMETRY_TOLERANCE_RAD


def _per_antenna_astrometry_gap(ms, environment, ra, dec, chi, times, tmp_path):
    """``max |chi_a(CASA) - q_a(astropy)|``, each at antenna ``a``'s own position.

    astropy's angle uses the geocentric latitude of the antenna, as casacore's
    ``AZEL`` does; at latitude 0 that equals the geodetic one to 1e-8 rad over
    the array.
    """
    from astropy import units
    from astropy.coordinates import AltAz, EarthLocation, SkyCoord
    from astropy.time import Time

    positions = _casa(
        environment, {"op": "read_antennas", "ms": str(ms)}, tmp_path / "ant"
    )["position_m"]
    source = SkyCoord(ra=ra * units.rad, dec=dec * units.rad, frame="icrs")
    gap = 0.0
    for index, time in enumerate(times):
        for antenna, position in enumerate(positions):
            location = EarthLocation.from_geocentric(*position, unit=units.m)
            frame = AltAz(
                obstime=Time(time / 86400.0, format="mjd", scale="utc"),
                location=location,
                pressure=0.0 * units.hPa,
            )
            horizontal = source.transform_to(frame)
            alt, az = float(horizontal.alt.rad[0]), float(horizontal.az.rad[0])
            geodetic = location.lat.rad
            x, y, z = (float(v.to_value(units.m)) for v in location.geocentric)
            geocentric = np.arctan2(z, np.hypot(x, y))
            dec_app = np.arcsin(
                np.sin(geodetic) * np.sin(alt)
                + np.cos(geodetic) * np.cos(alt) * np.cos(az)
            )
            hour = np.arctan2(
                -np.cos(alt) * np.sin(az),
                np.cos(geodetic) * np.sin(alt)
                - np.sin(geodetic) * np.cos(alt) * np.cos(az),
            )
            q = np.arctan2(
                np.sin(hour),
                np.tan(geocentric) * np.cos(dec_app) - np.sin(dec_app) * np.cos(hour),
            )
            gap = max(gap, abs(float(chi[index, antenna] - q)))
    return gap
