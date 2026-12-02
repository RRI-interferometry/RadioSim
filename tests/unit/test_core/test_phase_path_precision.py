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
from tests.fixtures.configs import valid_config_mapping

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


def _sky(precision: PrecisionConfig, ra_deg: float) -> SkyModel:
    return SkyModel(
        point=PointSourceData(
            ra_rad=np.deg2rad(np.array([ra_deg])),
            dec_rad=np.deg2rad(np.array([_DEC_DEG])),
            flux=np.array([1.0]),
            spectral_index=np.array([0.0]),
            stokes_q=np.zeros(1),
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


def _mapping(tmp_path: Path, precision: dict[str, Any]) -> dict[str, Any]:
    mapping = valid_config_mapping(tmp_path)
    rows = "".join(f"ANT{i} {i} 0 {e} 0.0 0.0 2.0\n" for i, e in enumerate(_EAST_M))
    Path(mapping["instrument"]["source"]["path"]).write_text(
        "Name Number BeamID E N U Diameter\n" + rows
    )
    mapping["instrument"]["default_diameter_m"] = 2.0
    mapping["baseline_selection"] = {"correlations": "cross"}
    mapping["obs_time"] = {
        "start_time": "2025-01-01T00:00:00",
        "duration_seconds": 1.0,
        "time_step_seconds": 1.0,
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
        _mapping(tmp_path, _CONTENTS[content]), base_dir=tmp_path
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
