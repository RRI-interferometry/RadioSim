"""Cross-simulator comparison of the Stokes-I point-source RIME against ``fftvis``.

Runs only in the optional ``crossval-fftvis`` pixi environment (``fftvis 1.1.2``
with ``finufft`` from PyPI); elsewhere the module skips at import.  Marked
``crossval`` and ``slow``::

    pixi run -e crossval-fftvis crossval-fftvis

The case is the ``matvis`` module's Airy case (imported from it, so the two
references see byte-identical inputs).  ``fftvis`` evaluates the same sum as
``matvis`` through a type-3 non-uniform FFT, so its convention mapping is the
``matvis`` one (``fftvis/cpu/cpu_simulate.py``: baseline
``ants[bl[1]] - ants[bl[0]]``, fringe ``exp(+2 pi i b.s nu/c)`` with ``w n``, the
1/2 coherency)::

    V_fftvis = conj(V_RS) * exp(+2 pi i w nu / c),  (bl0, bl1) = (ant1, ant2)

``flat_array_tol`` is passed at its default ``1e-6`` m and stated: below it
``fftvis`` rotates a nearly coplanar array into its best-fit plane and drops the
``w n`` term (audit W1-09, 2.4e-11).  This array is non-coplanar by metres, so
the rotation does not trigger.

Tolerance
=========

``fftvis`` is exact only to the NUFFT accuracy ``eps``; finufft's type-3 error
is ``eps`` relative to ``sum |c_s|``, which here is the beam-weighted
``S1 = sum I A^2 / 2``.  The
bound is therefore ``10 * (rho64 + eps * S1 / max|V|)`` with ``eps = 1e-13``.
The audit measured ``0.94 * eps * S1`` plus the type-3 grid rounding
(4.0e-14 on a 19-antenna core).  The same mapped RadioSim cube is also compared
against ``matvis`` in this environment, which separates an ``fftvis``-only
residual from a RadioSim one.
"""

from __future__ import annotations

import numpy as np
import pytest

pytestmark = [pytest.mark.crossval, pytest.mark.slow]

fftvis = pytest.importorskip(
    "fftvis",
    reason=(
        "fftvis is only present in the optional `crossval-fftvis` pixi "
        "environment; run `pixi run -e crossval-fftvis crossval-fftvis`"
    ),
)

import crossval_shared as shared  # noqa: E402
from test_matvis_comparison import (  # noqa: E402
    DIAMETER_M,
    FLOOR_MULTIPLE,
    build_airy_case,
    map_radiosim_to_pyuvdata_convention,
)

REFERENCE_FFTVIS_VERSION = "1.1.2"
NUFFT_EPS = 1e-13
FLAT_ARRAY_TOL_M = 1e-6


@pytest.fixture(autouse=True)
def _pinned_earth_orientation():
    """Every reference-side astropy transform uses RadioSim's pinned IERS table."""
    with shared.pinned_earth_orientation():
        yield


def _fftvis_cube(geometry, sky, flux) -> np.ndarray:
    from astropy import units
    from astropy.time import Time
    from fftvis.wrapper import simulate_vis
    from pyuvdata.analytic_beam import AiryBeam

    times = Time(geometry.jd1, geometry.jd2, format="jd", scale="utc")
    antennas = {
        int(number): np.asarray(position, dtype=np.float64)
        for number, position in zip(geometry.numbers, geometry.enu_m, strict=True)
    }
    visibilities = simulate_vis(
        ants=antennas,
        fluxes=np.ascontiguousarray(flux.T),  # (source, freq)
        ra=sky.ra.to_value(units.rad),
        dec=sky.dec.to_value(units.rad),
        freqs=geometry.frequencies_hz,
        times=times,
        beam=AiryBeam(diameter=DIAMETER_M),
        telescope_loc=shared.earth_location(),
        baselines=[(int(a), int(b)) for a, b in geometry.pairs],
        precision=2,
        polarized=False,
        eps=NUFFT_EPS,
        nprocesses=1,
        nthreads=2,
        coord_method="CoordinateRotationAstropy",
        force_use_type3=True,
        flat_array_tol=FLAT_ARRAY_TOL_M,
    )
    visibilities = np.asarray(visibilities)
    assert visibilities.shape == (
        geometry.frequencies_hz.size,
        geometry.jd1.size,
        len(geometry.pairs),
    )
    return np.transpose(visibilities, (1, 2, 0))  # -> (time, baseline, freq)


def test_fftvis_version_is_the_pinned_reference():
    import importlib.metadata

    assert importlib.metadata.version("fftvis") == REFERENCE_FFTVIS_VERSION


def test_stokes_i_airy_point_sources_agree_with_fftvis(tmp_path):
    result, geometry, sky, flux, floor, s1 = build_airy_case(tmp_path)
    ours = np.asarray(result.visibilities)
    theirs = _fftvis_cube(geometry, sky, flux)
    mapped = map_radiosim_to_pyuvdata_convention(ours[..., 0], geometry)
    nufft_floor = NUFFT_EPS * s1 / float(np.max(np.abs(theirs)))
    residual = shared.headline_relative(mapped, theirs)
    control_raw = shared.headline_relative(ours[..., 0], theirs)
    shared.emit_metrics(
        "fftvis_stokes_i_airy",
        {
            "headline_relative": residual,
            "rho64": floor,
            "nufft_eps_floor": nufft_floor,
            "ratio_to_bound_unit": residual / (floor + nufft_floor),
            "control_unmapped": control_raw,
        },
    )
    assert residual <= FLOOR_MULTIPLE * (floor + nufft_floor)
    assert control_raw > 1e-2
