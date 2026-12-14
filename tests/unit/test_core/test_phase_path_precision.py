"""The phase path is float64 under every precision preset (owner decision D08).

Baseline vectors, source-position storage and conversion, direction cosines,
the phase argument and the phasor are float64 / complex128 whatever the preset.
Before this, the ``fast`` preset (now ``mixed``) stored source positions and
formed the phase in float32: on a 10 km baseline at 150 MHz its phase was off
by 3.1e-3 rad and on 100 km by 3.3e-2 rad.

The oracle is independent of the solver's phase code: astropy ICRS -> AltAz in
RadioSim's pinned Earth-orientation context (the same IERS table the solver
uses, so the geometry is the same), float64 RA/Dec, and the phase
``-2 pi (u l + v m + w (n - 1))`` evaluated in mpmath at 60 digits from those
float64 inputs.  The beam is real, so ``arg(V_XX)`` equals the phase modulo
``pi``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import mpmath
import numpy as np
import pytest

from radiosim import Simulator
from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky import SkyModel
from radiosim.core.sky.containers import PointSourceData
from tests.fixtures.configs import (
    backend_execution,
    valid_config_mapping,
    with_receptor_frame,
)

_EAST_M = (0.0, 10_000.0, 100_000.0)
_FREQ_HZ = 150e6
_C = 299792458.0
_LON, _LAT, _HEIGHT = 21.4283, -30.72152, 1073.0
_DEC_DEG = -5.0

#: Measured after the change: at most 2.7e-8 rad on these baselines under
#: ``mixed`` (complex64 output rounding).  Before it, 3.1e-3 and 3.3e-2 rad.
_PHASE_TOLERANCE_RAD = 1e-6


def _source_ra_deg() -> float:
    import astropy.units as u
    from astropy.time import Time

    from radiosim.core.iers import pinned_earth_orientation

    with pinned_earth_orientation():
        lst = Time("2025-01-01T00:00:00", scale="utc").sidereal_time(
            "apparent", longitude=_LON * u.deg
        )
    return float((lst.deg - 20.0) % 360.0)


def _sky(
    precision: PrecisionConfig, ra_deg: float, *, stokes_q: float = 0.0
) -> SkyModel:
    return SkyModel(
        point=PointSourceData(
            ra_rad=np.deg2rad(np.array([ra_deg])),
            dec_rad=np.deg2rad(np.array([_DEC_DEG])),
            flux=np.array([1.0]),
            spectral_index=np.array([0.0]),
            stokes_q=np.array([stokes_q]),
            stokes_u=np.zeros(1),
            stokes_v=np.zeros(1),
            ref_freq=np.array([_FREQ_HZ]),
        ),
        reference_frequency=_FREQ_HZ,
        precision=precision,
    )


#: The contents of ``single`` and ``mixed``, written as custom precisions so the
#: same document is valid before and after the presets were renamed: the test
#: then fails on the old tree for the phase error, not for a missing name.
_CONTENTS: dict[str, dict[str, Any]] = {
    "single": {
        "default": "float32",
        "accumulation": "float32",
        "output": "float32",
        "sky_model": {
            "flux": "float32",
            "spectral_index": "float32",
            "healpix_maps": "float32",
        },
    },
    "mixed": {
        "default": "float32",
        "accumulation": "float64",
        "output": "float32",
        "sky_model": {
            "flux": "float32",
            "spectral_index": "float32",
            "healpix_maps": "float32",
        },
    },
}


def _mapping(
    tmp_path: Path,
    precision: dict[str, Any],
    *,
    positions_m: tuple[tuple[float, float], ...] | None = None,
) -> dict[str, Any]:
    mapping = valid_config_mapping(tmp_path)
    positions = positions_m or tuple((e, 0.0) for e in _EAST_M)
    rows = "".join(
        f"ANT{i} {i} 0 {e!r} {n!r} 0.0 2.0\n" for i, (e, n) in enumerate(positions)
    )
    Path(mapping["instrument"]["source"]["path"]).write_text(
        "Name Number BeamID E N U Diameter\n" + rows
    )
    mapping["instrument"]["default_diameter_m"] = 2.0
    mapping["baseline_selection"] = {"correlations": "cross"}
    mapping["obs_time"] = {
        "start_time": "2025-01-01T00:00:00",
        "duration_seconds": 1.0,
        "time_step_seconds": 1.0,
        "exposure_rule": "full_cadence",
    }
    mapping["obs_frequency"] = {
        "mode": "grid",
        "starting_frequency": _FREQ_HZ / 1e6,
        "frequency_interval": 1.0,
        "frequency_bandwidth": 1.0,
        "channel_width": 1.0,
        "frequency_unit": "MHz",
    }
    mapping["execution"] = {
        **mapping["execution"],
        "precision": precision,
        "sky_loading": {"executor": "thread", "max_workers": 1},
    }
    return mapping


def _oracle_phasor(sample_time: Any, ra_deg: float, east_m: float) -> complex:
    import astropy.units as u
    from astropy.coordinates import AltAz, EarthLocation, SkyCoord

    from radiosim.core.iers import pinned_earth_orientation

    location = EarthLocation.from_geodetic(_LON * u.deg, _LAT * u.deg, _HEIGHT * u.m)
    with pinned_earth_orientation():
        altaz = SkyCoord(
            ra=ra_deg * u.deg, dec=_DEC_DEG * u.deg, frame="icrs"
        ).transform_to(AltAz(obstime=sample_time, location=location))
    alt, az = float(altaz.alt.rad), float(altaz.az.rad)
    with mpmath.workdps(60):
        l_dir = mpmath.mpf(np.cos(alt) * np.sin(az))
        u_wavelengths = mpmath.mpf(east_m) * mpmath.mpf(_FREQ_HZ) / mpmath.mpf(_C)
        phase = -2 * mpmath.pi * u_wavelengths * l_dir
        return complex(mpmath.cos(phase), mpmath.sin(phase))


@pytest.mark.parametrize("content", sorted(_CONTENTS))
def test_the_phase_of_a_float32_compute_precision_matches_the_exact_oracle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, content: str
) -> None:
    from radiosim.core.sky.operations import parallel

    ra_deg = _source_ra_deg()
    precision = PrecisionConfig.model_validate(_CONTENTS[content])
    monkeypatch.setattr(
        parallel, "_run_one_loader", lambda *_args: _sky(precision, ra_deg)
    )
    result = Simulator.from_mapping(
        with_receptor_frame(_mapping(tmp_path, _CONTENTS[content])), base_dir=tmp_path
    ).run(progress=False)
    visibilities = np.asarray(result.visibilities)
    sample_time = result.time_grid.as_astropy()[0]
    checked = 0
    for index, baseline in enumerate(result.selection.baselines):
        if baseline.ant1.number != 0:
            continue
        east_m = _EAST_M[baseline.ant2.number]
        error = abs(
            float(
                np.angle(
                    visibilities[0, index, 0, 0]
                    * np.conj(_oracle_phasor(sample_time, ra_deg, east_m))
                )
            )
        )
        error = min(error, abs(np.pi - error))
        assert error < _PHASE_TOLERANCE_RAD, (east_m, error)
        checked += 1
    assert checked == 2


def test_geometric_phase_is_complex128_for_float32_inputs() -> None:
    from radiosim.backends import get_backend
    from radiosim.core.jones.geometric import geometric_phase

    backend = get_backend("numpy")
    uvw = np.array([[50000.0, 0.0, 0.0]], dtype=np.float32)
    directions = np.array([0.3], dtype=np.float32)
    phasor = geometric_phase(
        uvw_wavelengths=uvw,
        dir_l=directions,
        dir_m=np.zeros(1, dtype=np.float32),
        dir_n=np.ones(1, dtype=np.float32),
        backend=backend,
    )
    assert phasor.dtype == np.complex128
    exact = complex(
        mpmath.exp(
            -2j
            * mpmath.pi
            * mpmath.mpf(float(np.float32(50000.0)))
            * mpmath.mpf(float(np.float32(0.3)))
        )
    )
    assert abs(complex(phasor[0, 0]) - exact) < 1e-10


@pytest.mark.parametrize("content", sorted(_CONTENTS))
def test_source_positions_are_stored_in_float64_under_float32_storage(
    content: str,
) -> None:
    sky = _sky(PrecisionConfig.model_validate(_CONTENTS[content]), 33.3)
    assert sky.point is not None
    assert sky.point.ra_rad.dtype == np.float64
    assert sky.point.dec_rad.dtype == np.float64
    arrays = sky.as_point_source_arrays()
    assert arrays["ra_rad"].dtype == np.float64


#: The contents of ``double``, written out for the same reason as ``_CONTENTS``.
_DOUBLE: dict[str, Any] = {
    "default": "float64",
    "accumulation": "float64",
    "output": "float64",
    "sky_model": {
        "flux": "float64",
        "spectral_index": "float64",
        "healpix_maps": "float64",
    },
}

#: Measured: at most 4.9e-7 of each baseline's peak under ``single`` and
#: ``mixed`` contents on these baselines.  A float32 baseline vector moved it
#: to 1.6e-3 .. 1.5e-2 and float32 direction cosines to 5.9e-4 .. 5.2e-3.
_HEALPIX_RELATIVE_TOLERANCE = 1e-5

#: Non-round east/north offsets: a whole number of metres such as 100 000 is
#: exact in float32, so float32 baseline vectors would go unnoticed on it.
_LONG_POSITIONS_M = ((0.0, 0.0), (10_000.371, 37.713), (100_000.437, -51.29))


def _healpix_mapping(
    tmp_path: Path, precision: dict[str, Any], *, positions_m: Any = None
) -> dict[str, Any]:
    mapping = _mapping(tmp_path, precision, positions_m=positions_m)
    mapping["sky_model"] = {
        "flux_unit": "Jy",
        "sources": [
            {
                "kind": "test_sources",
                "representation": "healpix_map",
                "nside": 16,
                "num_sources": 40,
                "distribution": "uniform",
                "seed": 5,
            }
        ],
    }
    mapping["visibility"] = {
        "sky_representation": "healpix_map",
        "pixel_sum_accuracy": 0.01,
    }
    return mapping


def _healpix_visibilities(
    tmp_path: Path, precision: dict[str, Any], **kwargs: Any
) -> np.ndarray:
    tmp_path.mkdir(parents=True, exist_ok=True)
    result = Simulator.from_mapping(
        with_receptor_frame(_healpix_mapping(tmp_path, precision, **kwargs)),
        base_dir=tmp_path,
    ).run(progress=False)
    return np.asarray(result.visibilities).astype(np.complex128)


def test_the_healpix_phase_path_is_float64_under_float32_compute(
    tmp_path: Path,
) -> None:
    """Under float32 compute the HEALPix phase matches the float64 run.

    On 10 and 100 km baselines a float32 baseline vector or float32 direction
    cosine moves the phase by 1e-3 rad or more; the float64 phase path leaves
    only float32 map and output rounding.
    """
    single = _healpix_visibilities(
        tmp_path / "single", _CONTENTS["single"], positions_m=_LONG_POSITIONS_M
    )
    double = _healpix_visibilities(
        tmp_path / "double", _DOUBLE, positions_m=_LONG_POSITIONS_M
    )
    cross = np.array(
        [i for i in range(single.shape[1]) if np.abs(double[:, i]).max() > 0]
    )
    assert cross.size
    for index in cross:
        scale = np.abs(double[:, index]).max()
        error = np.abs(single[:, index] - double[:, index]).max() / scale
        assert error < _HEALPIX_RELATIVE_TOLERANCE, (index, error)


_SKIES = ("point_unpolarized", "point_polarized", "healpix")


def _spy_on_the_source_sum(monkeypatch: pytest.MonkeyPatch) -> list[np.dtype[Any]]:
    """Record the dtype of every per-(time, frequency) sum over sources."""
    import radiosim.core.contraction as contraction

    dtypes: list[np.dtype[Any]] = []
    original = contraction.baseline_contraction

    def spy(*args: Any, **kwargs: Any) -> Any:
        block = original(*args, **kwargs)
        dtypes.append(np.dtype(block.dtype))
        return block

    monkeypatch.setattr(contraction, "baseline_contraction", spy)
    return dtypes


def _run_sky(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    sky: str,
    precision: dict[str, Any],
    backend: str,
) -> np.ndarray:
    tmp_path.mkdir(parents=True, exist_ok=True)
    if sky == "healpix":
        mapping = _healpix_mapping(tmp_path, precision)
    else:
        from radiosim.core.sky.operations import parallel

        ra_deg = _source_ra_deg()
        model = _sky(
            PrecisionConfig.model_validate(precision),
            ra_deg,
            stokes_q=0.3 if sky == "point_polarized" else 0.0,
        )
        monkeypatch.setattr(parallel, "_run_one_loader", lambda *_args: model)
        mapping = _mapping(tmp_path, precision)
    mapping["execution"] = {**mapping["execution"], **backend_execution(backend)}
    result = Simulator.from_mapping(
        with_receptor_frame(mapping), base_dir=tmp_path
    ).run(progress=False)
    return np.asarray(result.visibilities).astype(np.complex128)


#: Measured relative to the float64 run's peak on these skies with the sum in
#: complex64: at most 3.0e-7 (one point source, either polarization) and
#: 2.5e-7 (HEALPix), on NumPy, Dask and JAX.
_SINGLE_RELATIVE_TOLERANCE = 1e-5


@pytest.mark.parametrize("backend", ["numpy", "dask", "jax"])
@pytest.mark.parametrize("sky", _SKIES)
def test_the_sum_over_sources_runs_at_the_accumulation_precision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sky: str, backend: str
) -> None:
    """Owner ruling R3: the phasor is cast to the accumulation dtype after the
    float64 exponential, so ``single`` sums in complex64 and a float64
    ``accumulation`` sums in complex128, on every backend and both solvers.
    """
    if backend == "jax":
        pytest.importorskip("jax")
    dtypes = _spy_on_the_source_sum(monkeypatch)
    single = _run_sky(
        tmp_path / "single", monkeypatch, sky, _CONTENTS["single"], backend
    )
    assert dtypes and set(dtypes) == {np.dtype(np.complex64)}

    dtypes.clear()
    _run_sky(tmp_path / "mixed", monkeypatch, sky, _CONTENTS["mixed"], backend)
    assert dtypes and set(dtypes) == {np.dtype(np.complex128)}

    double = _run_sky(tmp_path / "double", monkeypatch, sky, _DOUBLE, backend)
    peak = np.abs(double).max()
    assert peak > 0
    assert np.abs(single - double).max() / peak < _SINGLE_RELATIVE_TOLERANCE
