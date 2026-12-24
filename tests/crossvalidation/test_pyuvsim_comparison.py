"""Cross-implementation validation of the RIME against ``pyuvsim``.

Comparisons against a closed-form expression written out in the test body, or
against a library already in the gating environment, live in the ordinary unit
suite.  This module is a comparison against an independent *simulator*: the only
such simulator resolvable against this repository's ``pyuvdata ==3.2.1`` pin is
``pyuvsim 1.4.0``, from PyPI, in an optional pixi feature.

**It never gates.**  Every test here is marked ``crossval`` *and* ``slow``, so
``pixi run test -- -m "not slow"`` -- the standard gate, and the two CI suites
-- deselect the module entirely.  The full-suite run in the ``default``
environment skips it at import, because ``pyuvsim`` is not installed there.  It
runs only under::

    pixi run --environment crossval -- python -m pytest tests/crossvalidation/ -m crossval

Set ``RADIOSIM_CROSSVAL_METRICS=1`` to print the measured metrics of each case
as one JSON line.

What is compared, and what is not
=================================

Both simulators evaluate the same RIME on the same inputs -- the same antenna
ENU positions, the same UTC instants (as exact two-part Julian dates), the same
frequencies, the same point-source catalogue read from one ``skyh5`` file, and
the same primary beam.  Except where a test says otherwise, that beam is read
from one ``beamfits`` file whose response is identically ``1`` over the whole
visible hemisphere so that beam interpolation cannot contribute a difference.
What is left is the part worth cross-checking:
the geometry (ENU baseline vectors, direction cosines, the ``ICRS -> AltAz``
transform, sidereal time), the fringe, the flux and coherency normalisation,
and -- in the polarized case -- the field rotation.

``pyuvsim``'s MPI driver (``run_uvdata_uvsim``) needs ``mpi4py``, which is not
in the ``crossval`` feature.  The comparison therefore drives ``pyuvsim``'s own
:class:`pyuvsim.UVEngine` over :class:`pyuvsim.uvsim.UVTask` directly.  That is
the class where every visibility in ``pyuvsim`` is actually computed -- the
driver only distributes tasks to it -- and it is a documented export of the
package.  No ``pyuvsim`` code is reimplemented here.

Two explicit convention mappings, each derived rather than fitted
===============================================================

1. **Fringe sign and the phase reference.**  RadioSim evaluates
   ``exp(-2j*pi*(u*l + v*m + w*(n-1)))`` (``core/jones/geometric.py``);
   ``pyuvsim`` evaluates ``exp(+2j*pi*(u*l + v*m + w*n))``
   (``pyuvsim/uvsim.py``, ``UVEngine.make_visibility``).  Both build the
   baseline vector as ``antenna2 - antenna1`` in ENU.  For an array whose
   antennas are coplanar in ``Up`` the ``w`` component is zero, so the two
   differ by conjugation of the exponent alone, and because
   ``A_s = J_1 C_s J_2^H`` is Hermitian when both antennas carry the same
   Jones matrix, summing ``A_s`` against conjugated fringes gives exactly the
   Hermitian conjugate of the other sum -- ``V_radiosim(1, 2)`` equals
   ``V_pyuvsim(1, 2)`` conjugate-transposed --
   which in correlation order is ``[XX, XY, YX, YY] -> conj([XX, YX, XY, YY])``.
   The layout-file arrays are coplanar for that reason.  An array read from
   UVFITS is not exactly coplanar (the ECEF round trip leaves about 1e-10 m
   of Up), and for it the mapping keeps the ``w`` term:
   ``V_radiosim = exp(+2j pi w) * Herm(V_pyuvsim)``.

   With two different Jones matrices ``A_s`` is not Hermitian and this mapping
   does not hold.  None is needed beyond the plain conjugation the file writers
   apply, ``conj(V_radiosim) * exp(+2j pi w) = V_pyuvsim``, with no correlation
   swap and for any pair of beams, when RadioSim reads the beam file with
   ``time_convention: exp_minus_i_omega_t``.  That reading conjugates the stored
   samples ``A``, so ``conj(J_1 B J_2^H) = A_1 conj(B) A_2^H``, which is what
   ``pyuvsim`` sums (``conj(B)`` is pyradiosky's coherency, see 2).
   ``exp_plus_i_omega_t`` uses the samples as stored and gives
   ``conj(A_1) conj(B) A_2^T`` instead: the other beam phase.
   ``test_two_complex_beams_match_pyuvsim_under_the_minus_reading`` runs both.

2. **The coherency's Stokes-V sign.**  RadioSim uses
   ``B = (1/2) [[I+Q, U+iV], [U-iV, I-Q]]`` (``core/polarization.py``); ``pyradiosky 1.1.0`` uses the mirror image,
   ``0.5 * [[I+Q, U-iV], [U+iV, I-Q]]``
   (``pyradiosky/utils.py::stokes_to_coherency``).  This flips the sign of
   Stokes ``V`` between the two forward models.

Both mappings describe RadioSim's *in-memory* cube.  Written UVFITS and MS
files are already converted to pyuvdata's convention by the writer
(``conj(V) * exp(+2j*pi*w)``, ``io/standard_visibility.py``), so the file-level
comparison at the end of this module applies no mapping at all.  Under that
plain-conjugation description the two coherency definitions agree on the
physical sign of Stokes V; mapping 2 is the bookkeeping that the per-baseline
Hermitian-transpose description of mapping 1 requires.

Both simulators report the same ``(X=east, Y=north)`` frame, so raw ``Q`` and
``U`` are compared directly.  Only the independently documented Stokes-V sign
mapping remains explicit.  The polarized comparison additionally decomposes the
fixture by source and time and reconciles the remaining reference-frame residual
with the exact pinned ``pyradiosky`` tangent-basis rotation.  Nothing in this
module licenses the sentence "validated against pyuvsim" without naming exactly
which quantity, at which tolerance.
"""

from __future__ import annotations

import json
import os
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

pytestmark = [pytest.mark.crossval, pytest.mark.slow]

pyuvsim = pytest.importorskip(
    "pyuvsim",
    reason=(
        "pyuvsim is only present in the optional `crossval` pixi environment; "
        "run `pixi run --environment crossval -- python -m pytest "
        "tests/crossvalidation/ -m crossval`"
    ),
)

REFERENCE_PYUVSIM_VERSION = "1.4.0"
REFERENCE_PYRADIOSKY_VERSION = "1.1.0"
REFERENCE_ASTROPY_VERSION = "7.1.0"

LATITUDE_DEG = -30.72152
LONGITUDE_DEG = 21.42830
HEIGHT_M = 1051.69
TELESCOPE_NAME = "CROSSVAL"

# Coplanar in Up, so the `w` component of every baseline is exactly zero and
# mapping 1 above reduces to a Hermitian conjugate with no residual w phase.
ANTENNA_ENU_M = ((0.0, 0.0, 0.0), (50.0, 0.0, 0.0), (0.0, 70.0, 0.0))
ANTENNA_DIAMETER_M = 10.0

FREQUENCIES_HZ = (1.20e8, 1.30e8, 1.40e8)
CHANNEL_WIDTH_HZ = 1.0e6
START_TIME_ISO = "2025-01-01T00:00:00"
CADENCE_SECONDS = 120.0
TIME_SAMPLES = 3

POLARIZED_IQUV_BY_SOURCE = (
    (3.0, 0.6, -0.4, 0.2),
    (1.5, -0.3, 0.5, -0.1),
    (2.25, 0.0, 0.0, 0.9),
)
POLARIZED_RA_DEG = (20.0, 25.0, 15.0)
POLARIZED_DEC_DEG = (-30.72, -26.0, -35.0)

#: pyuvsim rotates every source's coherency into its local az/za basis
#: whatever the mount; RadioSim's receptor frame that does the same.
AZ_ZA_RECEPTORS = {
    "frame": "az_za",
    "antenna_geometry": "array_reference",
    "array_reference_tolerance": {"frame_angle_rad": 1e-3},
}


@dataclass(frozen=True)
class Sci007Comparison:
    """Structured optional evidence from the polarized comparison."""

    result: object
    sky: object
    iers_table: object
    ours: np.ndarray
    ours_by_source: np.ndarray
    theirs: np.ndarray
    theirs_by_source: np.ndarray
    exact_rotations: np.ndarray
    public_angles: np.ndarray
    exact_angles: np.ndarray
    ours_linear: np.ndarray
    theirs_linear: np.ndarray
    theirs_source_linear: np.ndarray
    exact_corrected_linear: np.ndarray
    valid_linear: np.ndarray
    metrics: dict[str, float]


@dataclass(frozen=True)
class UnpolarizedComparison:
    """Structured four-source fixed-mount control, separate from the polarized run."""

    result: object
    sky: object
    iers_table: object
    ours: np.ndarray
    theirs: np.ndarray
    metrics: dict[str, float]


def _emit_metrics(case: str, metrics: dict[str, float]) -> None:
    """Print machine-readable evidence only when explicitly requested."""
    if os.environ.get("RADIOSIM_CROSSVAL_METRICS") == "1":
        print(json.dumps({"case": case, **metrics}, sort_keys=True))


def _frequencies() -> np.ndarray:
    return np.array(FREQUENCIES_HZ, dtype=np.float64)


def _earth_location():
    from astropy import units
    from astropy.coordinates import EarthLocation

    return EarthLocation.from_geodetic(
        lon=LONGITUDE_DEG * units.deg,
        lat=LATITUDE_DEG * units.deg,
        height=HEIGHT_M * units.m,
    )


def _write_unit_beamfits(path: Path) -> Path:
    """Write a BeamFITS whose E-field response is exactly 1 everywhere.

    A constant is the only beam that survives both codes' angular and spectral
    interpolation without contributing a difference of its own: bilinear and
    bicubic interpolation of a constant grid return the constant.  Four
    intrinsic frequencies are the minimum RadioSim's default cubic frequency
    interpolation accepts.
    """
    from pyuvdata import UVBeam

    azimuth = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False, dtype=np.float64)
    zenith_angle = np.linspace(0.0, np.pi / 2.0, 5, dtype=np.float64)
    frequencies = np.array([1.0e8, 1.2e8, 1.4e8, 1.6e8], dtype=np.float64)
    data = np.zeros(
        (2, 2, frequencies.size, zenith_angle.size, azimuth.size),
        dtype=np.complex128,
    )
    data[0, 0] = 1.0
    data[1, 1] = 1.0
    beam = UVBeam.new(
        telescope_name="RadioSim crossvalidation unit beam",
        data_normalization="peak",
        freq_array=frequencies,
        feed_name="crossval",
        feed_version="tier7j",
        model_name="unit response",
        model_version="tier7j",
        feed_array=np.array(["x", "y"]),
        x_orientation="east",
        mount_type="fixed",
        axis1_array=azimuth,
        axis2_array=zenith_angle,
        bandpass_array=np.ones(frequencies.size, dtype=np.float64),
        data_array=data,
        history="RadioSim Tier 7J cross-validation unit beam. ",
    )
    beam.write_beamfits(str(path), clobber=True)
    return path


def _write_sky(path: Path, iquv_by_source, ra_deg, dec_deg) -> object:
    from astropy import units
    from astropy.coordinates import SkyCoord
    from pyradiosky import SkyModel

    frequencies = _frequencies()
    stokes = np.zeros((4, frequencies.size, len(ra_deg))) * units.Jy
    for index, iquv in enumerate(iquv_by_source):
        for pol, value in enumerate(iquv):
            stokes[pol, :, index] = value * units.Jy
    sky = SkyModel(
        name=np.array([f"S{index}" for index in range(len(ra_deg))]),
        skycoord=SkyCoord(
            ra=np.asarray(ra_deg) * units.deg,
            dec=np.asarray(dec_deg) * units.deg,
            frame="icrs",
        ),
        stokes=stokes,
        spectral_type="full",
        freq_array=frequencies * units.Hz,
    )
    sky.write_skyh5(str(path), clobber=True)
    return sky


def _write_layout(
    path: Path,
    antenna_enu_m: tuple[tuple[float, float, float], ...] = ANTENNA_ENU_M,
) -> Path:
    """Write the array as a RadioSim ENU layout file.

    The layout format stores ENU metres verbatim, so the antennas are exactly
    coplanar in ``Up`` and every baseline's ``w`` is exactly zero -- which is
    what makes convention mapping 1 exact rather than approximate.  The UVFITS
    path below cannot offer that: it stores ECEF, and the round trip leaves
    about 1e-10 m of residual ``Up``, worth a 3e-10 rad phase at 140 MHz.
    """
    lines = ["Name    Number  BeamID  E       N       U       Diameter"]
    for index, (east, north, up) in enumerate(antenna_enu_m):
        lines.append(
            f"A{index:03d}   {index}   0   {east}   {north}   {up}   "
            f"{ANTENNA_DIAMETER_M}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _write_uvfits_array(
    path: Path,
    mount_type: str,
    antenna_enu_m: tuple[tuple[float, float, float], ...] = ANTENNA_ENU_M,
) -> Path:
    """Write a metadata-only UVFITS carrying the array and its mount type.

    ``mount_type`` reaches a RadioSim ``instrument:`` section only through a
    pyuvdata dataset source -- a layout file has no column for it -- so the
    ``alt-az`` case is expressed as a UVFITS file.
    """
    from pyuvdata import UVData
    from pyuvdata.telescopes import Telescope
    from pyuvdata.utils import ECEF_from_ENU

    location = _earth_location()
    geocentric = np.array([value.to_value("m") for value in location.geocentric])
    positions = (
        ECEF_from_ENU(np.array(antenna_enu_m, dtype=np.float64), center_loc=location)
        - geocentric
    )
    count = len(antenna_enu_m)
    telescope = Telescope.new(
        name=TELESCOPE_NAME,
        location=location,
        antenna_names=[f"A{index:03d}" for index in range(count)],
        antenna_numbers=np.arange(count),
        antenna_positions=positions,
        instrument=TELESCOPE_NAME,
        mount_type=mount_type,
        feed_array=["x", "y"],
        feed_angle=[np.pi / 2, 0.0],
        antenna_diameters=np.full(count, ANTENNA_DIAMETER_M),
    )
    frequencies = _frequencies()
    uvdata = UVData.new(
        freq_array=frequencies,
        # UVFITS rejects channels spaced more widely than their declared width;
        # only the telescope table of this file is ever read back.
        channel_width=np.full(frequencies.size, 1.0e7),
        polarization_array=np.array([-5, -6, -7, -8]),
        telescope=telescope,
        times=np.array([2460676.5, 2460676.50138889]),
        antpairs=[(0, 1), (0, 2), (1, 2)],
        do_blt_outer=True,
        integration_time=CADENCE_SECONDS,
        empty=True,
        phase_center_catalog={
            0: {"cat_name": "unprojected", "cat_type": "unprojected"}
        },
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        uvdata.write_uvfits(str(path), force_phase=True)
    return path


def _run_radiosim(
    *,
    array: Path,
    beamfits: Path,
    skyh5: Path,
    jones,
    output: Path,
    channel_width_hz: float = CHANNEL_WIDTH_HZ,
    receptors=None,
    beams=None,
    angular_interpolation: str = "bilinear",
):
    from radiosim import Simulator

    if array.suffix == ".uvfits":
        source = {"kind": "layout_file", "path": str(array), "format": "uvfits"}
        instrument: dict = {"source": source}
    else:
        source = {
            "kind": "layout_file",
            "path": str(array),
            "format": "radiosim",
            "telescope_name": TELESCOPE_NAME,
        }
        instrument = {
            "source": source,
            "location": {
                "longitude_deg": LONGITUDE_DEG,
                "latitude_deg": LATITUDE_DEG,
                "height_m": HEIGHT_M,
            },
        }
    mapping = {
        "instrument": {
            **instrument,
            "default_diameter_m": ANTENNA_DIAMETER_M,
        },
        "beams": (
            {
                "mode": "shared_fits",
                "beam": {
                    "kind": "fits",
                    "angular_interpolation": angular_interpolation,
                    "path": str(beamfits),
                },
            }
            if beams is None
            else beams
        ),
        "baseline_selection": {"correlations": "cross"},
        "sky_model": {
            "flux_unit": "Jy",
            "sources": [{"kind": "pyradiosky_file", "filename": str(skyh5)}],
        },
        "obs_time": {
            "start_time": START_TIME_ISO,
            "duration_seconds": TIME_SAMPLES * CADENCE_SECONDS,
            "time_step_seconds": CADENCE_SECONDS,
            "exposure_rule": "full_cadence",
        },
        "obs_frequency": {
            "mode": "explicit",
            "channel_frequencies_hz": list(FREQUENCIES_HZ),
            "channel_widths_hz": [channel_width_hz] * len(FREQUENCIES_HZ),
        },
        "visibility": {"sky_representation": "point_sources"},
        "execution": {"backend": "numpy", "offline": True},
        "workflow": {"save_results": False, "output_dir": str(output)},
    }
    if jones is not None:
        mapping["jones"] = jones
    if receptors is not None:
        mapping["receptors"] = receptors
    simulator = Simulator.from_mapping(mapping)
    simulator.setup()
    return simulator.run(progress=False)


def _pyuvsim_beam(beamfits: Path | None, beam=None):
    """The beam ``pyuvsim`` evaluates: a file, or an analytic pyuvdata beam."""
    from pyuvdata import UVBeam

    if beam is not None:
        return beam
    assert beamfits is not None
    return UVBeam.from_file(str(beamfits))


def _pyuvsim_cube(
    result,
    beamfits: Path | None,
    sky,
    beam=None,
    antenna_beamfits: dict[int, Path] | None = None,
    spline_interp_opts: dict[str, int] | None = None,
) -> np.ndarray:
    """Evaluate the same cube with ``pyuvsim``'s own engine.

    ``antenna_beamfits`` gives each antenna number its own beam file; without it
    every antenna carries the one beam ``beamfits`` or ``beam`` names.
    ``spline_interp_opts`` is pyuvsim's own ``BeamList`` setting for the angular
    spline; ``None`` keeps its default, a bicubic spline.

    The antenna positions, the two-part UTC instants, the frequencies and the
    baseline ordering are taken from RadioSim's *resolved* result rather than
    from the inputs, so neither code can be compared against a differently
    rounded version of the other's geometry or time.
    """
    from astropy.time import Time
    from pyuvsim import Antenna, Baseline, BeamList, SkyModelData, Telescope, UVEngine
    from pyuvsim.uvsim import UVTask

    if antenna_beamfits is None:
        beam_list = BeamList(
            [_pyuvsim_beam(beamfits, beam)], spline_interp_opts=spline_interp_opts
        )
        beam_index = {antenna.id.number: 0 for antenna in result.instrument.antennas}
    else:
        beam_list = BeamList(
            [_pyuvsim_beam(path) for path in antenna_beamfits.values()],
            spline_interp_opts=spline_interp_opts,
        )
        beam_index = {number: i for i, number in enumerate(antenna_beamfits)}
    telescope = Telescope(TELESCOPE_NAME, _earth_location(), beam_list)
    antennas = {
        antenna.id.number: Antenna(
            f"A{antenna.id.number:03d}",
            int(antenna.id.number),
            np.asarray(antenna.position_enu_m, dtype=np.float64),
            beam_index[antenna.id.number],
        )
        for antenna in result.instrument.antennas
    }
    grid = result.time_grid
    jd1 = np.asarray(grid.utc_jd1)
    jd2 = np.asarray(grid.utc_jd2)
    frequencies = np.asarray(result.frequencies_hz, dtype=np.float64)
    pairs = [
        (baseline.ant1.number, baseline.ant2.number)
        for baseline in result.selection.baselines
    ]
    cube = np.zeros((jd1.size, len(pairs), frequencies.size, 4), dtype=np.complex128)
    source_indices = np.arange(sky.Ncomponents)
    for time_index in range(jd1.size):
        time = Time(jd1[time_index], jd2[time_index], format="jd", scale="utc")
        for baseline_index, (first, second) in enumerate(pairs):
            baseline = Baseline(antennas[first], antennas[second])
            for freq_index, frequency in enumerate(frequencies):
                sources = SkyModelData(sky).get_skymodel(source_indices)
                task = UVTask(
                    sources,
                    time,
                    frequency,
                    baseline,
                    telescope,
                    freq_i=freq_index,
                )
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    visibility = UVEngine(task).make_visibility()
                # pyuvsim returns [xx, yy, xy, yx]; RadioSim reports
                # [XX, XY, YX, YY].
                cube[time_index, baseline_index, freq_index] = np.asarray(
                    [
                        visibility[0],
                        visibility[2],
                        visibility[3],
                        visibility[1],
                    ]
                )
    return cube


def _pyuvsim_source_cubes_and_rotations(
    result, beamfits: Path | None, sky, beam=None
) -> tuple[np.ndarray, np.ndarray]:
    """Return source-resolved cubes and pyradiosky's exact frame rotations.

    The private call is deliberately confined to this pinned optional
    environment.  It follows the path used by ``pyuvsim`` itself: after
    ``update_positions``, ``UVEngine.apply_beam`` calls ``coherency_calc``,
    whose private rotation chain is ``_calc_coherency_rotation`` ->
    ``_calc_rotation_matrix`` -> ``_calc_average_rotation_matrix`` before
    ``UVEngine.make_visibility`` sums the source contributions.  The returned
    rotations have axes ``[time, source, receptor, tangent_basis]`` and the
    visibility cubes have axes ``[time, source, baseline, frequency, pol]``.
    """
    import pyradiosky
    from astropy.time import Time
    from pyuvsim import Antenna, Baseline, BeamList, SkyModelData, Telescope, UVEngine
    from pyuvsim.uvsim import UVTask

    assert pyradiosky.__version__ == REFERENCE_PYRADIOSKY_VERSION
    assert callable(getattr(type(sky), "_calc_average_rotation_matrix", None))
    assert callable(getattr(type(sky), "_calc_rotation_matrix", None))
    assert callable(getattr(type(sky), "_calc_coherency_rotation", None))

    beam_list = BeamList([_pyuvsim_beam(beamfits, beam)])
    telescope = Telescope(TELESCOPE_NAME, _earth_location(), beam_list)
    antennas = {
        antenna.id.number: Antenna(
            f"A{antenna.id.number:03d}",
            int(antenna.id.number),
            np.asarray(antenna.position_enu_m, dtype=np.float64),
            0,
        )
        for antenna in result.instrument.antennas
    }
    grid = result.time_grid
    jd1 = np.asarray(grid.utc_jd1)
    jd2 = np.asarray(grid.utc_jd2)
    frequencies = np.asarray(result.frequencies_hz, dtype=np.float64)
    pairs = [
        (baseline.ant1.number, baseline.ant2.number)
        for baseline in result.selection.baselines
    ]
    source_count = int(sky.Ncomponents)
    cubes = np.zeros(
        (jd1.size, source_count, len(pairs), frequencies.size, 4),
        dtype=np.complex128,
    )
    rotations = np.zeros((jd1.size, source_count, 2, 2), dtype=np.float64)
    sky_data = SkyModelData(sky)

    for time_index in range(jd1.size):
        time = Time(jd1[time_index], jd2[time_index], format="jd", scale="utc")
        all_sources = sky_data.get_skymodel(np.arange(source_count))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # pyradiosky 1.1.0 exposes no pressure argument here.  Its AltAz
            # construction therefore uses Astropy's effective 0 hPa default;
            # the separate public oracle below spells pressure=0 out.
            all_sources.update_positions(time, telescope.location)
        assert np.all(all_sources.above_horizon)
        exact_rotation = all_sources._calc_coherency_rotation()
        assert exact_rotation.shape == (2, 2, source_count)
        rotations[time_index] = np.moveaxis(exact_rotation, -1, 0)

        source_models = [
            sky_data.get_skymodel(np.array([source_index]))
            for source_index in range(source_count)
        ]
        for source_index, sources in enumerate(source_models):
            for baseline_index, (first, second) in enumerate(pairs):
                baseline = Baseline(antennas[first], antennas[second])
                for freq_index, frequency in enumerate(frequencies):
                    task = UVTask(
                        sources,
                        time,
                        frequency,
                        baseline,
                        telescope,
                        freq_i=freq_index,
                    )
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        visibility = UVEngine(task).make_visibility()
                    cubes[time_index, source_index, baseline_index, freq_index] = (
                        np.asarray(
                            [
                                visibility[0],
                                visibility[2],
                                visibility[3],
                                visibility[1],
                            ]
                        )
                    )
    return cubes, rotations


def _radiosim_source_cubes(
    *, tmp_path: Path, uvfits: Path, beamfits: Path
) -> np.ndarray:
    """Run the retained fixture one source at a time without changing its RIME."""
    cubes = []
    for source_index, iquv in enumerate(POLARIZED_IQUV_BY_SOURCE):
        skyh5 = tmp_path / f"polarized-source-{source_index}.skyh5"
        _write_sky(
            skyh5,
            iquv_by_source=(iquv,),
            ra_deg=(POLARIZED_RA_DEG[source_index],),
            dec_deg=(POLARIZED_DEC_DEG[source_index],),
        )
        source_result = _run_radiosim(
            array=uvfits,
            beamfits=beamfits,
            skyh5=skyh5,
            jones=None,
            receptors=AZ_ZA_RECEPTORS,
            output=tmp_path / f"source-{source_index}-out",
        )
        cubes.append(np.asarray(source_result.visibilities))
    return np.stack(cubes, axis=1)


def _wrap_pi(angle: np.ndarray) -> np.ndarray:
    return np.mod(angle + np.pi, 2.0 * np.pi) - np.pi


def _sci007_frame_angles(
    result, sky, exact_rotations: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Derive public and exact RadioSim-minus-pyradiosky frame angles."""
    from astropy import units
    from astropy.coordinates import AltAz, SkyCoord
    from astropy.time import Time

    from radiosim.core.jones.antenna_geometry import apparent_celestial_pole
    from radiosim.core.jones.directions import DirectionBatch
    from radiosim.core.jones.parallactic import parallactic_angle

    location = _earth_location()
    grid = result.time_grid
    jd1 = np.asarray(grid.utc_jd1)
    jd2 = np.asarray(grid.utc_jd2)
    public = np.zeros((jd1.size, sky.Ncomponents), dtype=np.float64)
    exact = np.zeros_like(public)

    for time_index in range(jd1.size):
        time = Time(jd1[time_index], jd2[time_index], format="jd", scale="utc")
        altaz_frame = AltAz(
            obstime=time,
            location=location,
            pressure=0.0 * units.hPa,
        )
        horizontal = sky.skycoord.transform_to(altaz_frame)
        altitude = np.asarray(horizontal.alt.rad, dtype=np.float64)
        azimuth = np.asarray(horizontal.az.rad, dtype=np.float64)
        pole = apparent_celestial_pole(time, location)
        directions = DirectionBatch.from_horizontal(
            alt_rad=altitude,
            az_rad=azimuth,
            dir_l=np.cos(altitude) * np.sin(azimuth),
            dir_m=np.cos(altitude) * np.cos(azimuth),
            dir_n=np.sin(altitude),
            latitude_rad=pole.altitude_rad,
            pole_azimuth_rad=pole.azimuth_rad,
            local_sidereal_time_rad=pole.local_sidereal_time_rad,
        )
        psi_rs = parallactic_angle(
            hour_angle_rad=directions.hour_angle_rad,
            dec_rad=directions.dec_rad,
            latitude_rad=pole.altitude_rad,
        )

        zenith_icrs = SkyCoord(
            az=0.0 * units.deg,
            alt=90.0 * units.deg,
            frame=altaz_frame,
        ).transform_to("icrs")
        public_basis_angle = sky.skycoord.position_angle(zenith_icrs).rad
        public[time_index] = _wrap_pi(psi_rs - public_basis_angle)

        # K.T = R(alpha_PY), so atan2(K[0, 1], K[0, 0]) = -alpha_PY.
        rotation = exact_rotations[time_index]
        exact[time_index] = _wrap_pi(
            psi_rs + np.arctan2(rotation[:, 0, 1], rotation[:, 0, 0])
        )

    return public, exact


def _closed_form_transport(sky, time) -> np.ndarray:
    """The closed-form transport angle, from ``crossval_shared``."""
    import crossval_shared

    return crossval_shared.closed_form_transport(
        np.asarray(sky.skycoord.ra.rad, dtype=np.float64),
        np.asarray(sky.skycoord.dec.rad, dtype=np.float64),
        time,
        _earth_location(),
    )


def _remaining_frame_angles(result, sky, exact_angles: np.ndarray) -> np.ndarray:
    """Return the per-(time, source) frame angle left after local transport.

    Production transports the local tangent by the rotation part of the
    catalogue-to-operational map; :func:`_closed_form_transport` computes that
    rotation independently.  The pinned reference instead orthogonalizes a
    whole-sky rotation; this is the remaining difference between the two frame
    models.
    """
    from astropy.time import Time

    times = Time(
        result.time_grid.utc_jd1, result.time_grid.utc_jd2, format="jd", scale="utc"
    )
    transport = np.stack([_closed_form_transport(sky, time) for time in times])
    return exact_angles - transport


def _numerical_north_image_transport(sky, time) -> np.ndarray:
    """The retired transport: the image of catalogue North alone, by a 1e-5 rad
    central difference.  Kept only as a negative control: it misses the half
    of light deflection's shear that the rotation part removes."""
    from astropy import units as u
    from astropy.coordinates import AltAz

    from tests.unit.test_jones.test_polarization_transport import _operational

    frame = AltAz(obstime=time, location=_earth_location(), pressure=0 * u.hPa)
    center = _operational(sky.skycoord, frame)
    plus = _operational(
        sky.skycoord.directional_offset_by(0 * u.rad, 1e-5 * u.rad), frame
    )
    minus = _operational(
        sky.skycoord.directional_offset_by(0 * u.rad, -1e-5 * u.rad), frame
    )
    return np.angle(
        np.exp(1j * center.position_angle(plus).rad)
        - np.exp(1j * center.position_angle(minus).rad)
    )


SPEED_OF_LIGHT_M_PER_S = 299_792_458.0


def _w_phase(result) -> np.ndarray:
    """``exp(+2j pi w)``, ``w = (Up(ant2) - Up(ant1)) nu / c``, as ``[bl, freq, 1]``."""
    up_m = {
        antenna.id.number: float(np.asarray(antenna.position_enu_m)[2])
        for antenna in result.instrument.antennas
    }
    w_m = np.array(
        [
            up_m[baseline.ant2.number] - up_m[baseline.ant1.number]
            for baseline in result.selection.baselines
        ]
    )
    frequencies = np.asarray(result.frequencies_hz, dtype=np.float64)
    phase = np.exp(
        2j * np.pi * w_m[:, None] * frequencies[None, :] / SPEED_OF_LIGHT_M_PER_S
    )
    return phase[..., None]


def _exact_fringe_mapping(cube: np.ndarray, result) -> np.ndarray:
    """Convention mapping 1 with the ``w`` term kept, for any array.

    ``conj(exp(+2j pi (u l + v m + w n))) = exp(-2j pi (u l + v m + w (n - 1)))
    * exp(-2j pi w)``, so ``V_radiosim = exp(+2j pi w) * Herm(V_pyuvsim)`` with
    ``w = (Up(ant2) - Up(ant1)) nu / c`` from the resolved positions both codes
    were given.  For a layout file ``w`` is exactly zero and this is mapping 1.
    Axes: ``[..., baseline, frequency, pol]``.
    """
    return _apply_fringe_hermitian_mapping(cube) * _w_phase(result)


def _apply_fringe_hermitian_mapping(cube: np.ndarray) -> np.ndarray:
    """Apply convention mapping 1: the per-baseline Hermitian conjugate."""
    return np.conj(cube[..., [0, 2, 1, 3]])


def _local_stokes(cube: np.ndarray) -> np.ndarray:
    xx, xy, yx, yy = (cube[..., index] for index in range(4))
    return np.stack([xx + yy, xx - yy, xy + yx, -1j * (xy - yx)], axis=-1)


#: float64 unit roundoff.
_U64 = float(np.finfo(np.float64).eps) / 2.0


def _sci007_floors(result, reference_stokes: np.ndarray) -> dict[str, float]:
    """The float64 floors of the polarized comparison, derived from its inputs.

    Each code rounds a fringe argument of size up to ``2 pi |b| nu / c`` (about
    250 rad here) once per source, so a visibility carries an absolute error of
    about ``u * (2 pi |b| nu / c + log2 N) * S1`` with ``S1 = sum(I)``, the
    audit's ``rho64``.  The linear-polarization comparison adds the frame
    angles: pyradiosky's matrix, RadioSim's parallactic angle and the closed
    form transport each round once, measured spread 1.3e-15 rad between the
    closed form and production's exact derivative (12 u), so one angle error
    of ``delta = 16 u`` rotates ``Q + iU`` by ``2 delta``, which moves a source
    by ``2 delta |P|``.  Both are divided by the reference scale of the metric.
    """
    up_m = np.array(
        [float(np.asarray(a.position_enu_m)[2]) for a in result.instrument.antennas]
    )
    positions = np.array(
        [
            np.asarray(a.position_enu_m, dtype=np.float64)
            for a in result.instrument.antennas
        ]
    )
    longest = max(
        float(np.linalg.norm(first - second))
        for first in positions
        for second in positions
    )
    frequency = float(np.max(np.asarray(result.frequencies_hz)))
    stokes = np.asarray(POLARIZED_IQUV_BY_SOURCE, dtype=np.float64)
    s1 = float(np.sum(stokes[:, 0]))
    p1 = float(np.sum(np.hypot(stokes[:, 1], stokes[:, 2])))
    fringe = _U64 * (
        2.0 * np.pi * longest * frequency / SPEED_OF_LIGHT_M_PER_S
        + np.log2(len(stokes))
    )
    delta = 16.0 * _U64
    intensity_scale = float(np.max(np.abs(reference_stokes[..., 0])))
    linear_scale = float(
        np.max(np.abs(reference_stokes[..., 1] + 1j * reference_stokes[..., 2]))
    )
    return {
        "max_abs_w_m": float(np.max(up_m) - np.min(up_m)),
        "intensity": fringe * s1 / intensity_scale,
        "linear": (fringe * s1 + 2.0 * delta * p1) / linear_scale,
    }


def _run_sci007_comparison(tmp_path: Path, unit_beamfits: Path) -> Sci007Comparison:
    """Run the hermetic polarized fixture once and return all comparison axes."""
    import astropy
    import pyradiosky
    from astropy.time import Time
    from astropy.utils import iers

    assert astropy.__version__ == REFERENCE_ASTROPY_VERSION
    assert pyradiosky.__version__ == REFERENCE_PYRADIOSKY_VERSION
    assert pyuvsim.__version__ == REFERENCE_PYUVSIM_VERSION

    iers_table = iers.IERS_A.open(iers.IERS_A_FILE)
    assert type(iers_table).__name__ == "IERS_A"
    with (
        iers.conf.set_temp("auto_download", False),
        iers.earth_orientation_table.set(iers_table),
    ):
        skyh5 = tmp_path / "polarized.skyh5"
        sky = _write_sky(
            skyh5,
            iquv_by_source=POLARIZED_IQUV_BY_SOURCE,
            ra_deg=POLARIZED_RA_DEG,
            dec_deg=POLARIZED_DEC_DEG,
        )
        uvfits = _write_uvfits_array(tmp_path / "altaz.uvfits", "alt-az")
        result = _run_radiosim(
            array=uvfits,
            beamfits=unit_beamfits,
            skyh5=skyh5,
            jones=None,
            receptors=AZ_ZA_RECEPTORS,
            output=tmp_path / "out",
        )
        ours = np.asarray(result.visibilities)
        ours_by_source = _radiosim_source_cubes(
            tmp_path=tmp_path,
            uvfits=uvfits,
            beamfits=unit_beamfits,
        )
        theirs_by_source, exact_rotations = _pyuvsim_source_cubes_and_rotations(
            result, unit_beamfits, sky
        )
        theirs_by_source = _exact_fringe_mapping(theirs_by_source, result)
        theirs_raw = _pyuvsim_cube(result, unit_beamfits, sky)
        theirs = _exact_fringe_mapping(theirs_raw, result)
        theirs_without_w = _apply_fringe_hermitian_mapping(theirs_raw)
        public_angles, exact_angles = _sci007_frame_angles(result, sky, exact_rotations)
        remaining_angles = _remaining_frame_angles(result, sky, exact_angles)
        times = Time(
            result.time_grid.utc_jd1,
            result.time_grid.utc_jd2,
            format="jd",
            scale="utc",
        )
        retired_remaining = exact_angles - np.stack(
            [_numerical_north_image_transport(sky, time) for time in times]
        )

    ours_stokes = _local_stokes(ours)
    theirs_stokes = _local_stokes(theirs)
    intensity_scale = float(np.max(np.abs(theirs_stokes[..., 0])))
    intensity = float(np.max(np.abs(ours_stokes[..., 0] - theirs_stokes[..., 0])))
    circular = float(np.max(np.abs(ours_stokes[..., 3] + theirs_stokes[..., 3])))

    ours_linear = ours_stokes[..., 1] + 1j * ours_stokes[..., 2]
    theirs_linear = theirs_stokes[..., 1] + 1j * theirs_stokes[..., 2]
    linear_scale = float(np.max(np.abs(theirs_linear)))
    valid = np.abs(theirs_linear) > linear_scale * 1e-12
    raw_residual = (
        float(np.max(np.abs(ours_linear[valid] - theirs_linear[valid]))) / linear_scale
    )

    reference = theirs_linear[valid]
    measured = ours_linear[valid]
    fitted_ratio = np.vdot(reference, measured) / np.vdot(reference, reference)
    global_corrected = ours_linear * np.exp(-1j * np.angle(fitted_ratio))
    global_residual = (
        float(np.max(np.abs(global_corrected[valid] - theirs_linear[valid])))
        / linear_scale
    )

    ours_source_stokes = _local_stokes(ours_by_source)
    theirs_source_stokes = _local_stokes(theirs_by_source)
    ours_source_linear = ours_source_stokes[..., 1] + 1j * ours_source_stokes[..., 2]
    theirs_source_linear = (
        theirs_source_stokes[..., 1] + 1j * theirs_source_stokes[..., 2]
    )
    exact_corrected = np.sum(
        ours_source_linear * np.exp(-2j * remaining_angles[:, :, None, None]),
        axis=1,
    )
    exact_residual = (
        float(np.max(np.abs(exact_corrected[valid] - theirs_linear[valid])))
        / linear_scale
    )
    retired_transport = np.sum(
        ours_source_linear * np.exp(-2j * retired_remaining[:, :, None, None]),
        axis=1,
    )
    retired_transport_residual = (
        float(np.max(np.abs(retired_transport[valid] - theirs_linear[valid])))
        / linear_scale
    )
    without_w_stokes = _local_stokes(theirs_without_w)
    without_w_intensity = float(
        np.max(np.abs(ours_stokes[..., 0] - without_w_stokes[..., 0]))
    )
    floors = _sci007_floors(result, theirs_stokes)
    wrong_sign = np.sum(
        ours_source_linear * np.exp(2j * remaining_angles[:, :, None, None]),
        axis=1,
    )
    wrong_sign_residual = (
        float(np.max(np.abs(wrong_sign[valid] - theirs_linear[valid]))) / linear_scale
    )
    old_q_compensation = -theirs_stokes[..., 1] + 1j * theirs_stokes[..., 2]
    old_q_control = (
        float(np.max(np.abs(ours_linear - old_q_compensation))) / linear_scale
    )
    public_exact_relative = float(
        np.max(np.abs(public_angles - exact_angles) / np.abs(exact_angles))
    )
    metrics = {
        "intensity_scale_jy": intensity_scale,
        "linear_scale_jy": linear_scale,
        "measured_intensity_absolute_jy": intensity,
        "measured_intensity_relative": intensity / intensity_scale,
        "measured_circular_absolute_jy": circular,
        "measured_circular_relative_after_explicit_v_mapping": circular
        / intensity_scale,
        "measured_linear_relative_direct_q_u": raw_residual,
        "measured_linear_relative_single_global_angle": global_residual,
        "measured_linear_relative_exact_source_time": exact_residual,
        "control_relative_with_wrong_exact_sign": wrong_sign_residual,
        "control_relative_with_retired_q_compensation": old_q_control,
        "fitted_residual_frame_rotation_deg": 0.5
        * float(np.degrees(np.angle(fitted_ratio))),
        "fitted_linear_ratio_modulus": float(abs(fitted_ratio)),
        "linear_scale_over_intensity_scale": linear_scale / intensity_scale,
        "public_exact_angle_max_relative": public_exact_relative,
        "control_relative_with_retired_north_image_transport": (
            retired_transport_residual
        ),
        "control_intensity_relative_without_w_term": without_w_intensity
        / intensity_scale,
        "max_abs_w_m": floors["max_abs_w_m"],
        "floor_intensity_relative": floors["intensity"],
        "floor_linear_relative": floors["linear"],
    }
    return Sci007Comparison(
        result=result,
        sky=sky,
        iers_table=iers_table,
        ours=ours,
        ours_by_source=ours_by_source,
        theirs=theirs,
        theirs_by_source=theirs_by_source,
        exact_rotations=exact_rotations,
        public_angles=public_angles,
        exact_angles=exact_angles,
        ours_linear=ours_linear,
        theirs_linear=theirs_linear,
        theirs_source_linear=theirs_source_linear,
        exact_corrected_linear=exact_corrected,
        valid_linear=valid,
        metrics=metrics,
    )


def _run_unpolarized_comparison(
    tmp_path: Path, unit_beamfits: Path
) -> UnpolarizedComparison:
    """Run the separate four-source fixed-mount control hermetically."""
    import astropy
    import pyradiosky
    from astropy.utils import iers

    assert astropy.__version__ == REFERENCE_ASTROPY_VERSION
    assert pyradiosky.__version__ == REFERENCE_PYRADIOSKY_VERSION
    assert pyuvsim.__version__ == REFERENCE_PYUVSIM_VERSION

    iers_table = iers.IERS_A.open(iers.IERS_A_FILE)
    assert type(iers_table).__name__ == "IERS_A"
    with (
        iers.conf.set_temp("auto_download", False),
        iers.earth_orientation_table.set(iers_table),
    ):
        skyh5 = tmp_path / "unpolarized.skyh5"
        sky = _write_sky(
            skyh5,
            iquv_by_source=(
                (3.0, 0.0, 0.0, 0.0),
                (1.5, 0.0, 0.0, 0.0),
                (2.25, 0.0, 0.0, 0.0),
                (0.75, 0.0, 0.0, 0.0),
            ),
            ra_deg=(20.0, 25.0, 15.0, 22.0),
            dec_deg=(-30.72, -26.0, -35.0, -31.5),
        )
        layout = _write_layout(tmp_path / "array.txt")
        result = _run_radiosim(
            array=layout,
            beamfits=unit_beamfits,
            skyh5=skyh5,
            jones=None,
            output=tmp_path / "out",
        )
        ours = np.asarray(result.visibilities)
        theirs = _apply_fringe_hermitian_mapping(
            _pyuvsim_cube(result, unit_beamfits, sky)
        )

    scale = float(np.max(np.abs(theirs)))
    absolute = float(np.max(np.abs(ours - theirs)))
    without_mapping = _apply_fringe_hermitian_mapping(theirs)
    stokes = _local_stokes(ours)
    metrics = {
        "cube_scale_jy": scale,
        "measured_absolute_jy": absolute,
        "measured_relative": absolute / scale,
        "control_relative_without_fringe_mapping": float(
            np.max(np.abs(ours - without_mapping))
        )
        / scale,
        "stokes_q_relative_max": float(np.max(np.abs(stokes[..., 1]))) / scale,
        "stokes_u_relative_max": float(np.max(np.abs(stokes[..., 2]))) / scale,
        "stokes_v_relative_max": float(np.max(np.abs(stokes[..., 3]))) / scale,
    }
    return UnpolarizedComparison(
        result=result,
        sky=sky,
        iers_table=iers_table,
        ours=ours,
        theirs=theirs,
        metrics=metrics,
    )


@pytest.fixture(scope="module")
def unit_beamfits(tmp_path_factory) -> Path:
    return _write_unit_beamfits(tmp_path_factory.mktemp("beam") / "unit.beamfits")


def test_installed_pyuvsim_is_the_recorded_reference_version():
    """The reference is ``pyuvsim 1.4.0``, never "latest"."""
    assert pyuvsim.__version__ == REFERENCE_PYUVSIM_VERSION


def test_pyuvsim_east_x_unit_beam_matches_the_sci006_closed_form(unit_beamfits):
    """Independently pin pyuvsim's feed-by-sky binding for east-oriented X.

    This is an analytic example, evaluated through pyuvsim's own
    ``Antenna.get_beam_jones`` and pyradiosky's own coherency constructor.  It
    does not compare against RadioSim and therefore cannot inherit RadioSim's
    axis-order assumption.
    """
    from astropy import units
    from pyradiosky.utils import stokes_to_coherency
    from pyuvdata import UVBeam
    from pyuvsim import Antenna, BeamList, Telescope

    telescope = Telescope(
        "SCI-006 analytic probe",
        _earth_location(),
        BeamList([UVBeam.from_file(str(unit_beamfits))]),
    )
    antenna = Antenna("A000", 0, np.zeros(3), 0)
    jones = antenna.get_beam_jones(
        telescope,
        # Both angles land on the unit beam's regular grid, minimizing the
        # interpolation round-off that is tolerated explicitly below.
        np.array([[np.pi / 4.0], [0.0]]),
        1.2e8,
        reuse_spline=False,
    )[..., 0]

    stokes = np.array([1.0, 0.6, 0.0, 0.0]) * units.Jy
    brightness = np.asarray(stokes_to_coherency(stokes).value)
    visibility = jones @ brightness @ jones.conj().T

    np.testing.assert_allclose(
        jones,
        np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128),
        rtol=0.0,
        # UVBeam's response path leaves one double-precision interpolation ulp
        # even when frequency and direction land on the regular grid.
        atol=5e-16,
    )
    np.testing.assert_allclose(
        visibility,
        np.array([[0.2, 0.0], [0.0, 0.8]], dtype=np.complex128),
        rtol=0.0,
        atol=1e-15,
    )
    np.testing.assert_allclose(
        visibility[0, 0] - visibility[1, 1],
        -0.6 + 0.0j,
        rtol=0.0,
        atol=1e-15,
    )


def test_unpolarized_point_sources_match_pyuvsim(tmp_path, unit_beamfits):
    """The geometric half of the RIME agrees to double-precision round-off.

    Four unpolarized sources, three coplanar antennas, three times and three
    frequencies, a unit beam, no optional ``jones:`` terms and a ``fixed``
    mount.  The current chain still applies unit ``E``, east-X ``C=P``, and
    matching-output ``H=I2`` alongside ``K`` (fringe), the coordinate chain,
    and flux-to-coherency normalization.  For this unpolarized comparison the
    unitary receptor factor cancels between the two sides of the coherency.
    Under convention mapping 1 the cubes must agree to round-off.
    """
    comparison = _run_unpolarized_comparison(tmp_path, unit_beamfits)
    metrics = comparison.metrics

    assert comparison.ours.shape == comparison.theirs.shape == (3, 3, 3, 4)
    assert metrics["cube_scale_jy"] > 1.0
    assert metrics["measured_relative"] < 1e-11, metrics["measured_relative"]

    # The comparison is not vacuous: undo convention mapping 1 and the two
    # cubes disagree at order unity, so the assertion above is testing the
    # fringe and not an accidental agreement of two near-zero arrays.
    assert metrics["control_relative_without_fringe_mapping"] > 0.1

    # The unpolarized invariant both codes must satisfy independently.
    assert metrics["stokes_q_relative_max"] < 1e-11
    assert metrics["stokes_u_relative_max"] < 1e-11
    assert metrics["stokes_v_relative_max"] < 1e-11
    _emit_metrics("unpolarized", metrics)


def test_polarized_sources_with_jones_p_match_pyuvsim_in_common_east_x_frame(
    tmp_path, unit_beamfits
):
    """Bound and explain ``P``'s residual in the common east-X frame.

    A full-Stokes sky on an ``alt-az`` array with ``receptors.frame: az_za``,
    the per-direction rotation ``jones.P`` applied before the frame setting.  Total
    intensity and raw ``Q + iU`` are compared after mapping 1 with its ``w``
    term kept (:func:`_exact_fringe_mapping`): the alt-az array reaches both
    codes through UVFITS, whose ECEF round trip leaves about 1e-10 m of Up.
    Stokes V uses the one explicit sign conversion derived from the two
    coherency definitions.  The exact correction moves each RadioSim
    source-time contribution through ``exp(-2j * Delta)`` before summation,
    with ``Delta`` the pyradiosky-minus-RadioSim frame angle less the closed
    form transport of :func:`_closed_form_transport`.  Every bound is 10 x a
    float64 floor derived in :func:`_sci007_floors`; each has a control that
    leaves one convention step out and fails it.
    """
    comparison = _run_sci007_comparison(tmp_path, unit_beamfits)
    metrics = comparison.metrics

    assert (
        comparison.ours_by_source.shape
        == comparison.theirs_by_source.shape
        == (
            3,
            3,
            3,
            3,
            4,
        )
    )
    np.testing.assert_allclose(
        np.sum(comparison.ours_by_source, axis=1),
        comparison.ours,
        rtol=0.0,
        atol=2e-15,
    )
    # pyuvsim against itself: its whole-sky run and its one-source runs round the
    # same fringe argument separately.  On x86-64 numpy's `dot` gives a 3-column
    # and a 1-column `lmn` matrix products one ulp apart (3.6e-15 cycles, from
    # bit-identical inputs), which moves the sum by 3.2e-14; on arm64 the two
    # agree.  Each run is within the fringe floor of `_sci007_floors`, so two
    # runs are within twice it (3.8e-13 here).
    reference_intensity = np.abs(_local_stokes(comparison.theirs)[..., 0])
    two_runs = 2.0 * float(
        metrics["floor_intensity_relative"] * np.max(reference_intensity)
    )
    assert two_runs < 1e-12, two_runs
    np.testing.assert_allclose(
        np.sum(comparison.theirs_by_source, axis=1),
        comparison.theirs,
        rtol=0.0,
        atol=two_runs,
    )

    # Measured with RadioSim's pole at the Celestial Intermediate Pole.  About the
    # Earth-fixed axis, as before, the same angles were up to 4.3e-5 deg larger
    # and drifted 4 to 11 times faster over the three samples.  Re-measured at
    # checkpoint 2 (two fresh processes, osx-arm64) when the HERA site took its
    # registry height, 1051.69 m (row A3): every angle fell by 1.8e-11 to
    # 4.5e-11 deg, the same amounts as on the A3 branch without the pole change.
    expected_exact_degrees = np.array(
        [
            [0.05431539921056293, 0.06448037249022984, 0.04292970558979865],
            [0.054315262226795356, 0.06448017894752348, 0.04292962603873185],
            [0.05431512456684185, 0.06447998497098945, 0.042929545453857555],
        ]
    )
    np.testing.assert_allclose(
        np.degrees(comparison.exact_angles),
        expected_exact_degrees,
        rtol=0.0,
        atol=5e-13,
    )
    assert metrics["public_exact_angle_max_relative"] < 0.10

    # The array comes through UVFITS, whose ECEF round trip leaves up to
    # 1e-10 m of Up; the mapping keeps that w term exactly instead of
    # assuming a coplanar array.
    assert 0.0 < metrics["max_abs_w_m"] < 1e-9

    # Total intensity is direct.  Circular polarization uses mapping 2
    # explicitly: RadioSim and pyradiosky define the sign of V oppositely.
    # Bounds are 10 x the float64 floors derived in `_sci007_floors`.
    intensity_bound = 10.0 * metrics["floor_intensity_relative"]
    assert intensity_bound < 1e-12, intensity_bound
    assert metrics["measured_intensity_relative"] < intensity_bound, metrics
    assert (
        metrics["measured_circular_relative_after_explicit_v_mapping"] < intensity_bound
    ), metrics
    # Control: the w = 0 Hermitian mapping on this array fails the same bound.
    assert metrics["control_intensity_relative_without_w_term"] > intensity_bound

    # Direct Q/U after local tangent transport. The pinned reference uses
    # whole-sky orthogonalization, so its residual is bounded separately from
    # the independent local Astropy tangent oracle (which is much tighter).
    assert metrics["linear_scale_over_intensity_scale"] > 0.1
    assert np.any(comparison.valid_linear)
    raw_residual = metrics["measured_linear_relative_direct_q_u"]
    assert raw_residual < 1e-4, raw_residual
    global_residual = metrics["measured_linear_relative_single_global_angle"]
    assert 0 <= global_residual < raw_residual, global_residual
    exact_residual = metrics["measured_linear_relative_exact_source_time"]
    linear_bound = 10.0 * metrics["floor_linear_relative"]
    assert linear_bound < 1e-11, linear_bound
    assert exact_residual < linear_bound, metrics
    # Control: the retired transport (image of North alone, by a difference
    # quotient) misses half of light deflection's shear, about 1e-8 rad.
    retired = metrics["control_relative_with_retired_north_image_transport"]
    assert retired > 100.0 * linear_bound, retired

    # Source decomposition adds an evidence axis, not a different reference.
    np.testing.assert_allclose(
        np.sum(comparison.theirs_source_linear, axis=1),
        comparison.theirs_linear,
        rtol=0.0,
        atol=two_runs,
    )
    wrong_sign_residual = metrics["control_relative_with_wrong_exact_sign"]
    assert wrong_sign_residual > raw_residual, wrong_sign_residual

    # The retired Q compensation is now a loud control failure.
    old_q_control = metrics["control_relative_with_retired_q_compensation"]
    assert old_q_control > 0.5
    _emit_metrics("polarized", metrics)


#: The analytic short dipole, as RadioSim's ``beams`` section names it.
SHORT_DIPOLE_BEAMS = {"mode": "analytic", "model": {"kind": "short_dipole"}}

#: The Stokes basis the polarized short-dipole run is decomposed into.  Every
#: row keeps ``I >= |polarization|``; the pure responses are differences.
_STOKES_BASIS = (
    (1.0, 0.0, 0.0, 0.0),
    (1.0, 1.0, 0.0, 0.0),
    (1.0, 0.0, 1.0, 0.0),
    (1.0, 0.0, 0.0, 1.0),
)


def _short_dipole_stokes_responses(tmp_path: Path, layout: Path) -> np.ndarray:
    """RadioSim's per-source responses to unit I, Q, U and V.

    Axes ``[stokes, time, source, baseline, frequency, pol]``.  The visibility
    is linear in the source's Stokes vector, so these four responses rebuild
    any source exactly, including one whose ``(Q, U)`` the frame correction
    below has rotated.
    """
    basis_cubes = np.zeros(
        (4, TIME_SAMPLES, len(POLARIZED_RA_DEG), 3, len(FREQUENCIES_HZ), 4),
        dtype=np.complex128,
    )
    for source_index in range(len(POLARIZED_RA_DEG)):
        for basis_index, iquv in enumerate(_STOKES_BASIS):
            skyh5 = tmp_path / f"dipole-{source_index}-{basis_index}.skyh5"
            _write_sky(
                skyh5,
                iquv_by_source=(iquv,),
                ra_deg=(POLARIZED_RA_DEG[source_index],),
                dec_deg=(POLARIZED_DEC_DEG[source_index],),
            )
            run = _run_radiosim(
                array=layout,
                beamfits=None,
                skyh5=skyh5,
                jones=None,
                beams=SHORT_DIPOLE_BEAMS,
                output=tmp_path / f"dipole-{source_index}-{basis_index}-out",
            )
            basis_cubes[basis_index, :, source_index] = np.asarray(run.visibilities)
    responses = basis_cubes.copy()
    responses[1:] -= basis_cubes[0]
    return responses


def test_short_dipole_matches_pyuvsim_short_dipole_beam(tmp_path):
    """The analytic ``short_dipole`` against pyuvsim with pyuvdata's own dipole.

    RadioSim runs ``beams.model.kind: short_dipole`` on a fixed-mount layout;
    pyuvsim runs :class:`pyuvdata.analytic_beam.ShortDipoleBeam` (``x`` east,
    ``y`` north).  The dipole is non-scalar, so even an unpolarized sky has
    nonzero cross hands off the principal planes, and the receptor frame does
    not enter (a full-efield beam carries its own feed frame).

    * Stokes I and V: a sky with no ``Q`` or ``U`` is compared directly after
      the fringe Hermitian mapping, with no frame correction.  A common real
      rotation of the coherency basis leaves ``I`` and ``V`` unchanged.
    * Stokes Q and U: pyuvsim 1.4.0 with pyradiosky 1.1.0 is not a reference
      for a polarized full-efield sky.  Its frame coherency's U sign and its
      passive rotation combine into a direction-dependent mirror of the
      polarization angle (recorded when the full-efield FITS subset was
      accepted).  What is checked instead is that pyuvsim's linear-polarization
      response is RadioSim's applied to an orthogonal *reflection* of each
      source's ``(Q, U)``: RadioSim's per-source Q and U responses reproduce
      pyuvsim's exactly for some reflected input of the same ``|Q + iU|``.  The
      angle itself is checked against first principles in
      ``tests/unit/test_core/test_short_dipole_beam.py``.
    """
    import astropy
    import pyradiosky
    from astropy.utils import iers
    from pyuvdata.analytic_beam import ShortDipoleBeam

    assert astropy.__version__ == REFERENCE_ASTROPY_VERSION
    assert pyradiosky.__version__ == REFERENCE_PYRADIOSKY_VERSION
    assert pyuvsim.__version__ == REFERENCE_PYUVSIM_VERSION

    dipole = ShortDipoleBeam()
    assert list(dipole.feed_array) == ["x", "y"]
    np.testing.assert_allclose(dipole.feed_angle, [np.pi / 2.0, 0.0], atol=0.0)

    circular_iquv = tuple(
        (value[0], 0.0, 0.0, value[3]) for value in POLARIZED_IQUV_BY_SOURCE
    )
    iers_table = iers.IERS_A.open(iers.IERS_A_FILE)
    with (
        iers.conf.set_temp("auto_download", False),
        iers.earth_orientation_table.set(iers_table),
    ):
        layout = _write_layout(tmp_path / "array.txt")
        circular_sky = _write_sky(
            tmp_path / "dipole-iv.skyh5",
            iquv_by_source=circular_iquv,
            ra_deg=POLARIZED_RA_DEG,
            dec_deg=POLARIZED_DEC_DEG,
        )
        circular = _run_radiosim(
            array=layout,
            beamfits=None,
            skyh5=tmp_path / "dipole-iv.skyh5",
            jones=None,
            beams=SHORT_DIPOLE_BEAMS,
            output=tmp_path / "dipole-iv-out",
        )
        theirs_circular = _apply_fringe_hermitian_mapping(
            _pyuvsim_cube(circular, None, circular_sky, beam=dipole)
        )

        polarized_sky = _write_sky(
            tmp_path / "dipole-polarized.skyh5",
            iquv_by_source=POLARIZED_IQUV_BY_SOURCE,
            ra_deg=POLARIZED_RA_DEG,
            dec_deg=POLARIZED_DEC_DEG,
        )
        polarized = _run_radiosim(
            array=layout,
            beamfits=None,
            skyh5=tmp_path / "dipole-polarized.skyh5",
            jones=None,
            beams=SHORT_DIPOLE_BEAMS,
            output=tmp_path / "dipole-polarized-out",
        )
        theirs_by_source, _ = _pyuvsim_source_cubes_and_rotations(
            polarized, None, polarized_sky, beam=dipole
        )
        theirs_by_source = _apply_fringe_hermitian_mapping(theirs_by_source)
        responses = _short_dipole_stokes_responses(tmp_path, layout)

    ours_circular = np.asarray(circular.visibilities)
    scale = float(np.max(np.abs(theirs_circular)))
    circular_relative = float(np.max(np.abs(ours_circular - theirs_circular))) / scale
    # The dipole's own cross-hand response to an unpolarized sky is real
    # physics the comparison must cover, not a zero both codes agree on.
    cross_hand_fraction = float(np.max(np.abs(theirs_circular[..., 1]))) / scale

    stokes = np.asarray(POLARIZED_IQUV_BY_SOURCE, dtype=np.float64)
    rebuilt = np.sum(
        sum(
            response * stokes[None, :, index, None, None, None]
            for index, response in enumerate(responses)
        ),
        axis=1,
    )
    recombination = float(np.max(np.abs(rebuilt - np.asarray(polarized.visibilities))))

    def effective_linear(
        time_index: int, source_index: int
    ) -> tuple[np.ndarray, float]:
        """pyuvsim's linear part, refit on RadioSim's Q and U responses."""
        i_jy, _, _, v_jy = stokes[source_index]
        linear_part = (
            theirs_by_source[time_index, source_index]
            - i_jy * responses[0, time_index, source_index]
            - v_jy * responses[3, time_index, source_index]
        ).ravel()
        design = np.stack(
            [
                responses[1, time_index, source_index].ravel(),
                responses[2, time_index, source_index].ravel(),
            ],
            axis=1,
        )
        solution = np.linalg.lstsq(design, linear_part, rcond=None)[0]
        residual = float(np.max(np.abs(design @ solution - linear_part))) / float(
            np.max(np.abs(linear_part))
        )
        return solution.real, residual

    linear_sources = [
        index for index, row in enumerate(stokes) if row[1] != 0.0 or row[2] != 0.0
    ]
    assert linear_sources == [0, 1]
    fit_residual = 0.0
    norm_error = 0.0
    for source_index in linear_sources:
        q_jy, u_jy = stokes[source_index, 1:3]
        for time_index in range(TIME_SAMPLES):
            effective, residual = effective_linear(time_index, source_index)
            fit_residual = max(fit_residual, residual)
            norm_error = max(
                norm_error,
                abs(float(np.hypot(*effective)) / float(np.hypot(q_jy, u_jy)) - 1.0),
            )

    def wrapped_deg(angle: float) -> float:
        return float(abs(np.remainder(angle + 180.0, 360.0) - 180.0))

    # Read as a rotation the two nearby sources' angles differ by tens of
    # degrees; read as a mirror they share one line to within their sky
    # separation.
    sums = []
    differences = []
    for source_index in linear_sources:
        q_jy, u_jy = stokes[source_index, 1:3]
        (q_out, u_out), _ = effective_linear(0, source_index)
        out_angle = float(np.degrees(np.arctan2(u_out, q_out)))
        in_angle = float(np.degrees(np.arctan2(u_jy, q_jy)))
        differences.append(out_angle - in_angle)
        sums.append(out_angle + in_angle)
    rotation_spread = wrapped_deg(differences[0] - differences[1])
    reflection_spread = wrapped_deg(sums[0] - sums[1])
    metrics = {
        "iv_sky_relative": circular_relative,
        "iv_sky_cross_hand_fraction": cross_hand_fraction,
        "recombination_identity_absolute": recombination,
        "linear_response_fit_relative": fit_residual,
        "linear_response_norm_error": norm_error,
        "pyuvsim_mirror_as_rotation_spread_deg": float(rotation_spread),
        "pyuvsim_mirror_as_reflection_spread_deg": float(reflection_spread),
    }
    _emit_metrics("short_dipole", metrics)
    assert cross_hand_fraction > 1e-3, metrics
    assert circular_relative < 1e-12, metrics
    assert recombination < 1e-14, metrics
    assert fit_residual < 1e-12, metrics
    assert norm_error < 1e-12, metrics
    # The two nearby sources' mirror lines agree to within their separation
    # on the sky; read as a rotation, their angles are far apart.
    assert reflection_spread < 10.0 < rotation_spread, metrics


# Antennas at different heights: unlike the in-memory comparisons above, the
# file-level comparison needs no coplanarity, because a standard file must
# already be in pyuvdata's convention, full ``w*n`` term included.
NON_COPLANAR_ANTENNA_ENU_M = ((0.0, 0.0, 0.0), (50.0, 0.0, 3.0), (0.0, 70.0, 7.0))


def _write_non_coplanar_layout(path: Path) -> Path:
    lines = ["Name    Number  BeamID  E       N       U       Diameter"]
    for index, (east, north, up) in enumerate(NON_COPLANAR_ANTENNA_ENU_M):
        lines.append(
            f"A{index:03d}   {index}   0   {east}   {north}   {up}   "
            f"{ANTENNA_DIAMETER_M}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _unprojected_file_cube(path: Path, result) -> np.ndarray:
    """Read one written standard file and undo pyuvdata's own phasing."""
    from pyuvdata import UVData

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        uvdata = UVData.from_file(str(path))
        uvdata.unproject_phase()
    pairs = [
        (baseline.ant1.number, baseline.ant2.number)
        for baseline in result.selection.baselines
    ]
    return np.stack(
        [
            np.stack(
                [
                    uvdata.get_data(first, second, pol)
                    for pol in ("xx", "xy", "yx", "yy")
                ],
                axis=-1,
            )
            for first, second in pairs
        ],
        axis=1,
    )


@pytest.mark.parametrize("polarized", [False, True], ids=["unpolarized", "polarized"])
def test_written_standard_files_match_pyuvsim_without_any_mapping(
    tmp_path, unit_beamfits, polarized
):
    """UVFITS and MS hold pyuvsim's own convention, with no mapping applied.

    A non-coplanar array and a unit beam; the unpolarized case uses a ``fixed``
    mount and no optional ``jones:`` terms, the polarized case the alt-az mount
    and the ``az_za`` receptor frame of the in-memory polarized comparison.  RadioSim's result is written through the public writers,
    read back with pyuvdata, and unprojected with pyuvdata's own
    ``unproject_phase``; it must then equal ``pyuvsim``'s unprojected cube
    directly -- no conjugation, no correlation swap, no Stokes-V sign flip.
    The in-memory cube, by contrast, differs from it at order unity.
    """
    import astropy
    import pyradiosky
    from astropy.utils import iers

    from radiosim.io.measurement_set import write_measurement_set
    from radiosim.io.uvfits import write_uvfits
    from tests.support.uvfits_choices import uvfits_choices_for

    assert astropy.__version__ == REFERENCE_ASTROPY_VERSION
    assert pyradiosky.__version__ == REFERENCE_PYRADIOSKY_VERSION
    assert pyuvsim.__version__ == REFERENCE_PYUVSIM_VERSION

    iers_table = iers.IERS_A.open(iers.IERS_A_FILE)
    with (
        iers.conf.set_temp("auto_download", False),
        iers.earth_orientation_table.set(iers_table),
    ):
        iquv = (
            POLARIZED_IQUV_BY_SOURCE
            if polarized
            else tuple((value[0], 0.0, 0.0, 0.0) for value in POLARIZED_IQUV_BY_SOURCE)
        )
        sky = _write_sky(
            tmp_path / "file-level.skyh5",
            iquv_by_source=iquv,
            ra_deg=POLARIZED_RA_DEG,
            dec_deg=POLARIZED_DEC_DEG,
        )
        # The polarized case reuses the in-memory polarized comparison's
        # common east-X frame (an alt-az mount, ``receptors.frame: az_za``), on the
        # non-coplanar array.
        array = (
            _write_uvfits_array(
                tmp_path / "altaz.uvfits",
                "alt-az",
                antenna_enu_m=NON_COPLANAR_ANTENNA_ENU_M,
            )
            if polarized
            else _write_non_coplanar_layout(tmp_path / "array.txt")
        )
        result = _run_radiosim(
            array=array,
            beamfits=unit_beamfits,
            skyh5=tmp_path / "file-level.skyh5",
            jones=None,
            receptors=AZ_ZA_RECEPTORS if polarized else None,
            output=tmp_path / "out",
            # UVFITS needs channel widths equal to the channel spacing; the
            # width enters neither simulator's point-source RIME.
            channel_width_hz=FREQUENCIES_HZ[1] - FREQUENCIES_HZ[0],
        )
        theirs = _pyuvsim_cube(result, unit_beamfits, sky)
        files = {
            "uvfits": write_uvfits(
                result, tmp_path / "file-level.uvfits", **uvfits_choices_for(result)
            ),
            "ms": write_measurement_set(
                result,
                tmp_path / "file-level.ms",
                export_pol_convention="sum",
                export_feed_label_order="x_east",
            ),
        }
        cubes = {
            name: _unprojected_file_cube(path, result) for name, path in files.items()
        }

    scale = float(np.max(np.abs(theirs)))
    in_memory = float(np.max(np.abs(np.asarray(result.visibilities) - theirs))) / scale
    metrics: dict[str, float] = {
        "cube_scale_jy": scale,
        "control_relative_in_memory_unmapped": in_memory,
    }
    theirs_stokes = _local_stokes(theirs)
    for name, cube in cubes.items():
        ours_stokes = _local_stokes(cube)
        metrics[f"{name}_relative"] = float(np.max(np.abs(cube - theirs))) / scale
        metrics[f"{name}_intensity_relative"] = (
            float(np.max(np.abs(ours_stokes[..., 0] - theirs_stokes[..., 0]))) / scale
        )
        metrics[f"{name}_circular_relative_direct"] = (
            float(np.max(np.abs(ours_stokes[..., 3] - theirs_stokes[..., 3]))) / scale
        )
    _emit_metrics(
        "file_level_polarized" if polarized else "file_level_unpolarized", metrics
    )

    assert in_memory > 0.1
    # A complex128 result is stored losslessly in UVFITS; the MS stores
    # complex64, which bounds its agreement, not the RIME.
    tolerance = {"uvfits": 1e-11, "ms": 1e-6}
    for name in cubes:
        assert metrics[f"{name}_intensity_relative"] < tolerance[name], metrics
        assert metrics[f"{name}_circular_relative_direct"] < tolerance[name], metrics
        if polarized:
            # Raw Q/U carry the documented tangent-basis residual of the
            # in-memory polarized comparison (pyradiosky's whole-sky frame).
            assert metrics[f"{name}_relative"] < 1e-4, metrics
        else:
            assert metrics[f"{name}_relative"] < tolerance[name], metrics


# One physical array in two descriptions.  Antennas 0 and 1 carry crossed short
# dipoles mounted this far (ENU metres) from the position the layout lists;
# antenna 2's dipoles sit on its position.
DIPOLE_DISPLACEMENT_ENU_M = (
    (-0.25, 0.30, 0.20),
    (0.35, -0.20, 0.50),
    (0.0, 0.0, 0.0),
)
# 32 to 69 degrees of altitude over the three samples.
DISPLACED_DIPOLE_RA_DEG = (95.0, 130.0, 150.0, 60.0)
DISPLACED_DIPOLE_DEC_DEG = (-40.0, -10.0, -55.0, -20.0)
DISPLACED_DIPOLE_FLUX_JY = (3.0, 1.5, 2.25, 0.75)
# About ten times the largest measured residual, 1.8e-9.  It is the spline error of
# the one-degree grid: a two-degree grid gives 2.9e-8, 16 times as much.
TWO_BEAM_TOLERANCE = 2e-8


def _write_displaced_dipole_beamfits(
    path: Path, displacement_enu_m: tuple[float, float, float], sign: int
) -> Path:
    """Crossed short dipoles times ``exp(sign * i k d.s)``, on a 1 degree grid.

    A wave from ``s`` reaches a receiver displaced by ``d`` earlier than the
    origin by ``d.s / c``, so ``sign = +1`` is that receiver's far field in
    ``exp(+i omega t)`` phasors and ``sign = -1`` in ``exp(-i omega t)`` ones.
    Every observed channel is a stored one.
    """
    from pyuvdata import UVBeam

    azimuth = np.deg2rad(np.arange(0.0, 360.0, 1.0))
    zenith_angle = np.deg2rad(np.arange(0.0, 90.5, 1.0))
    frequencies = np.array([1.1e8, *FREQUENCIES_HZ], dtype=np.float64)
    za, az = np.meshgrid(zenith_angle, azimuth, indexing="ij")
    # UVBeam azimuth runs from East to North.
    direction = np.array([np.sin(za) * np.cos(az), np.sin(za) * np.sin(az), np.cos(za)])
    path_m = np.einsum("i,izq->zq", np.asarray(displacement_enu_m), direction)
    phase = np.exp(
        sign * 2j * np.pi * frequencies[:, None, None] * path_m / SPEED_OF_LIGHT_M_PER_S
    )
    # (azimuth, zenith-angle) components by (east, north) dipole.
    dipoles = np.array(
        [
            [-np.sin(az), np.cos(az)],
            [np.cos(za) * np.cos(az), np.cos(za) * np.sin(az)],
        ]
    )
    data = np.asarray(dipoles[:, :, None] * phase[None, None], dtype=np.complex128)
    if not any(displacement_enu_m):
        assert not np.any(data.imag)
    beam = UVBeam.new(
        telescope_name="RadioSim crossvalidation displaced dipoles",
        data_normalization="peak",
        freq_array=frequencies,
        feed_name="crossval",
        feed_version="1",
        model_name="displaced short dipoles",
        model_version="1",
        feed_array=np.array(["x", "y"]),
        x_orientation="east",
        mount_type="fixed",
        axis1_array=azimuth,
        axis2_array=zenith_angle,
        bandpass_array=np.ones(frequencies.size, dtype=np.float64),
        data_array=data,
        history="RadioSim displaced-receiver cross-validation beam. ",
    )
    beam.write_beamfits(str(path), clobber=True)
    return path


def _per_antenna_beams(
    files: dict[int, Path], time_convention: str, complex_antennas: set[int]
) -> dict:
    """``beams:`` for one full-efield file per antenna.

    A file of real samples must not state a time convention.
    """
    return {
        "mode": "per_antenna_fits",
        "assignments": [
            {
                "antenna": {"kind": "number", "number": number},
                "beam": {
                    "kind": "fits",
                    "path": str(path),
                    "normalization": "uvbeam_peak_common_v1",
                    "angular_interpolation": "bicubic",
                    **(
                        {"time_convention": time_convention}
                        if number in complex_antennas
                        else {}
                    ),
                },
            }
            for number, path in files.items()
        ],
    }


def _unprojected(result) -> np.ndarray:
    """``conj(V) exp(+2j pi w)``: the writers' mapping, written out here."""
    return np.conj(np.asarray(result.visibilities)) * _w_phase(result)


def test_two_complex_beams_match_pyuvsim_under_the_minus_reading(tmp_path):
    """Two different complex beams: the sign of a beam phase in both codes.

    The same array is described twice.  "Moved": the layout lists where the
    dipoles are and the beam file is real.  "Phase": the layout lists the
    undisplaced positions and the beam files of antennas 0 and 1 carry the phase
    of their two different displacements.  Both descriptions must give one
    visibility, so each code says by itself, with no mapping between codes,
    which sign of the stored phase it reads as that displacement:

    * RadioSim under ``exp_plus_i_omega_t``: ``exp(+i k d.s)``;
    * RadioSim under ``exp_minus_i_omega_t``, and pyuvsim: ``exp(-i k d.s)``.

    Between the codes, ``conj(V) exp(+2j pi w)`` of the minus reading must equal
    pyuvsim's cube in all four correlations for either file, with no correlation
    swap, and the plus reading must not.

    The sky is unpolarized.  pyuvsim's Stokes V response to a full-efield beam
    has the opposite sign for real beams too, which no reading changes.  Both
    codes interpolate the one-degree grid with a cubic spline, RadioSim in a
    basis that does not turn with azimuth and pyuvsim in the stored one, so the
    bound is an interpolation bound and not round-off.
    """
    from astropy.utils import iers

    assert pyuvsim.__version__ == REFERENCE_PYUVSIM_VERSION

    displacement = DIPOLE_DISPLACEMENT_ENU_M
    complex_antennas = {n for n, d in enumerate(displacement) if any(d)}
    assert complex_antennas == {0, 1}
    centred = _write_displaced_dipole_beamfits(
        tmp_path / "centred.beamfits", (0.0, 0.0, 0.0), +1
    )
    real_files = dict.fromkeys(range(len(displacement)), centred)
    phase_files = {
        name: {
            number: (
                _write_displaced_dipole_beamfits(
                    tmp_path / f"{name}-{number}.beamfits", shift, sign
                )
                if number in complex_antennas
                else centred
            )
            for number, shift in enumerate(displacement)
        }
        for name, sign in (("plus", +1), ("minus", -1))
    }
    listed = _write_layout(tmp_path / "listed.txt")
    moved = _write_layout(
        tmp_path / "moved.txt",
        tuple(
            tuple(float(x + d) for x, d in zip(position, shift, strict=True))
            for position, shift in zip(ANTENNA_ENU_M, displacement, strict=True)
        ),
    )

    iers_table = iers.IERS_A.open(iers.IERS_A_FILE)
    with (
        iers.conf.set_temp("auto_download", False),
        iers.earth_orientation_table.set(iers_table),
    ):
        skyh5 = tmp_path / "sky.skyh5"
        sky = _write_sky(
            skyh5,
            iquv_by_source=tuple((f, 0.0, 0.0, 0.0) for f in DISPLACED_DIPOLE_FLUX_JY),
            ra_deg=DISPLACED_DIPOLE_RA_DEG,
            dec_deg=DISPLACED_DIPOLE_DEC_DEG,
        )

        def ours(layout: Path, beams: dict, name: str):
            return _run_radiosim(
                array=layout,
                beamfits=None,
                skyh5=skyh5,
                jones=None,
                beams=beams,
                output=tmp_path / name,
            )

        moved_result = ours(
            moved, _per_antenna_beams(real_files, "", set()), "moved-out"
        )
        our_moved = _unprojected(moved_result)
        their_moved = _pyuvsim_cube(
            moved_result, None, sky, antenna_beamfits=real_files
        )
        our_phase = {}
        their_phase = {}
        for name, files in phase_files.items():
            for reading in ("exp_plus_i_omega_t", "exp_minus_i_omega_t"):
                result = ours(
                    listed,
                    _per_antenna_beams(files, reading, complex_antennas),
                    f"{name}-{reading}",
                )
                our_phase[name, reading] = _unprojected(result)
            # Positions, times and pairs do not depend on the reading.
            their_phase[name] = _pyuvsim_cube(result, None, sky, antenna_beamfits=files)

    def relative(cube: np.ndarray, reference: np.ndarray) -> float:
        return float(np.max(np.abs(cube - reference)) / np.max(np.abs(reference)))

    metrics = {"moved_between_codes": relative(our_moved, their_moved)}
    for name in phase_files:
        metrics[f"pyuvsim_file_{name}_own"] = relative(their_phase[name], their_moved)
        for reading in ("plus", "minus"):
            cube = our_phase[name, f"exp_{reading}_i_omega_t"]
            metrics[f"radiosim_{reading}_file_{name}_own"] = relative(cube, our_moved)
            metrics[f"radiosim_{reading}_file_{name}_between_codes"] = relative(
                cube, their_phase[name]
            )
    _emit_metrics("two_complex_beams", metrics)

    # Not vacuous: no correlation is zero, so a swapped XY and YX would show.
    peaks = np.max(np.abs(their_moved), axis=(0, 1, 2))
    assert np.all(peaks > 0.05 * np.max(peaks)), peaks

    agree = {
        "moved_between_codes",
        "pyuvsim_file_minus_own",
        "radiosim_plus_file_plus_own",
        "radiosim_minus_file_minus_own",
        "radiosim_minus_file_plus_between_codes",
        "radiosim_minus_file_minus_between_codes",
    }
    for name, value in metrics.items():
        if name in agree:
            assert value < TWO_BEAM_TOLERANCE, (name, metrics)
        else:
            assert value > 0.1, (name, metrics)


# --- the angular interpolation of a gridded beam ---------------------------------

#: pyuvsim's ``BeamList.spline_interp_opts`` for each of RadioSim's readings.
#: Both codes then build the same ``RectBivariateSpline`` through pyuvdata.
PYUVSIM_SPLINE = {"bilinear": {"kx": 1, "ky": 1}, "bicubic": {"kx": 3, "ky": 3}}

# Unpolarized; over the three samples two sources are 0.8 to 1.5 and 8.6 to 9.3
# degrees from the zenith, four 22 to 57 and four 82 to 86.
GRIDDED_BEAM_RA_DEG = (121.5, 114.0, 20.0, 25.0, 15.0, 22.0, *DISPLACED_DIPOLE_RA_DEG)
GRIDDED_BEAM_DEC_DEG = (
    -30.0,
    -36.0,
    -30.72,
    -26.0,
    -35.0,
    -31.5,
    *DISPLACED_DIPOLE_DEC_DEG,
)
GRIDDED_BEAM_FLUX_JY = (2.0, 1.25, 3.0, 1.5, 2.25, 0.75, *DISPLACED_DIPOLE_FLUX_JY)


def _write_gridded_beamfits(path: Path, kind: str, step_deg: float) -> Path:
    """A real beam on a coarse grid, so the interpolation between nodes shows.

    ``airy`` is the scalar voltage ``2 J1(x) / x`` of a 10 m aperture,
    ``x = pi D sin(za) / lambda``, on both co-polar diagonals: RadioSim's
    scalar ``peak`` subset.  ``dipoles`` is the crossed short dipoles of
    :func:`_write_displaced_dipole_beamfits` with no displacement, a
    full-efield file.  Every observed channel is a stored one, so nothing is
    interpolated in frequency.
    """
    from pyuvdata import UVBeam
    from scipy.special import j1

    azimuth = np.deg2rad(np.arange(0.0, 360.0, step_deg))
    zenith_angle = np.deg2rad(np.arange(0.0, 90.0 + step_deg / 2.0, step_deg))
    frequencies = np.array([1.1e8, *FREQUENCIES_HZ], dtype=np.float64)
    za, az = np.meshgrid(zenith_angle, azimuth, indexing="ij")
    data = np.zeros(
        (2, 2, frequencies.size, zenith_angle.size, azimuth.size), dtype=np.complex128
    )
    if kind == "airy":
        x = (
            np.pi
            * ANTENNA_DIAMETER_M
            * np.sin(za)[None]
            * frequencies[:, None, None]
            / SPEED_OF_LIGHT_M_PER_S
        )
        safe = np.where(x == 0.0, 1.0, x)
        voltage = np.where(x == 0.0, 1.0, 2.0 * j1(safe) / safe)
        data[0, 0] = voltage
        data[1, 1] = voltage
    else:
        assert kind == "dipoles"
        dipoles = np.array(
            [
                [-np.sin(az), np.cos(az)],
                [np.cos(za) * np.cos(az), np.cos(za) * np.sin(az)],
            ]
        )
        data[...] = dipoles[:, :, None]
    beam = UVBeam.new(
        telescope_name="RadioSim crossvalidation gridded beam",
        data_normalization="peak",
        freq_array=frequencies,
        feed_name="crossval",
        feed_version="1",
        model_name=f"gridded {kind}",
        model_version="1",
        feed_array=np.array(["x", "y"]),
        x_orientation="east",
        mount_type="fixed",
        axis1_array=azimuth,
        axis2_array=zenith_angle,
        bandpass_array=np.ones(frequencies.size, dtype=np.float64),
        data_array=data,
        history="RadioSim angular-interpolation cross-validation beam. ",
    )
    beam.write_beamfits(str(path), clobber=True)
    return path


def _gridded_beam_differences(
    tmp_path: Path, kind: str, step_deg: float
) -> dict[str, float]:
    """Largest relative difference of every RadioSim reading from every pyuvsim one.

    Keys are ``<radiosim>_vs_<pyuvsim>``; values are divided by the largest
    pyuvsim visibility of the same pyuvsim reading.  RadioSim's cube is mapped
    as ``conj(V) exp(+2j pi w)``, the writers' mapping, which also takes
    pyuvsim's anti-diagonal reading of a scalar file to RadioSim's diagonal one
    for an unpolarized sky.

    For ``dipoles`` the field the file samples is pyuvdata's own
    ``ShortDipoleBeam``, so pyuvsim also evaluates it without a grid:
    ``radiosim_<reading>_vs_analytic`` and ``pyuvsim_<reading>_vs_analytic``
    are each code's interpolation error.
    """
    from astropy.utils import iers
    from pyuvdata.analytic_beam import ShortDipoleBeam

    assert pyuvsim.__version__ == REFERENCE_PYUVSIM_VERSION
    beamfits = _write_gridded_beamfits(tmp_path / f"{kind}.beamfits", kind, step_deg)
    beams_block = {
        "airy": {},
        "dipoles": {"normalization": "uvbeam_peak_common_v1"},
    }[kind]
    iers_table = iers.IERS_A.open(iers.IERS_A_FILE)
    with (
        iers.conf.set_temp("auto_download", False),
        iers.earth_orientation_table.set(iers_table),
    ):
        skyh5 = tmp_path / "sky.skyh5"
        sky = _write_sky(
            skyh5,
            iquv_by_source=tuple((f, 0.0, 0.0, 0.0) for f in GRIDDED_BEAM_FLUX_JY),
            ra_deg=GRIDDED_BEAM_RA_DEG,
            dec_deg=GRIDDED_BEAM_DEC_DEG,
        )
        layout = _write_layout(tmp_path / "array.txt")
        ours = {}
        theirs = {}
        for method, spline in PYUVSIM_SPLINE.items():
            result = _run_radiosim(
                array=layout,
                beamfits=beamfits,
                skyh5=skyh5,
                jones=None,
                beams={
                    "mode": "shared_fits",
                    "beam": {
                        "kind": "fits",
                        "path": str(beamfits),
                        "angular_interpolation": method,
                        **beams_block,
                    },
                },
                output=tmp_path / f"out-{method}",
            )
            ours[method] = _unprojected(result)
            theirs[method] = _pyuvsim_cube(
                result, beamfits, sky, spline_interp_opts=spline
            )
        analytic = (
            _pyuvsim_cube(result, None, sky, beam=ShortDipoleBeam())
            if kind == "dipoles"
            else None
        )

    def relative(cube: np.ndarray, reference: np.ndarray) -> float:
        return float(np.max(np.abs(cube - reference)) / np.max(np.abs(reference)))

    differences = {
        f"{mine}_vs_{other}": relative(ours[mine], theirs[other])
        for mine in ours
        for other in theirs
    }
    if analytic is not None:
        for method in PYUVSIM_SPLINE:
            differences[f"radiosim_{method}_vs_analytic"] = relative(
                ours[method], analytic
            )
            differences[f"pyuvsim_{method}_vs_analytic"] = relative(
                theirs[method], analytic
            )
    return differences


def test_a_scalar_airy_file_matches_pyuvsim_under_each_interpolation(tmp_path):
    """Same spline, same scalar samples: the codes agree to round-off.

    RadioSim's scalar ``peak`` path hands the stored samples to pyuvdata's
    ``az_za_simple`` interpolation unchanged, which is what pyuvsim calls, so
    with pyuvsim's ``spline_interp_opts`` set to the same degrees the two cubes
    must agree to rounding.  On a 2 degree grid the first null (near 15
    degrees at 140 MHz) and the sidelobes beyond it span a few rows each, so
    the two readings differ by about one per cent: that difference is the
    control.

    Measured 2026-12-23 on macOS arm64: 1.0e-14 of the largest visibility for
    both matching readings, 1.3e-2 for both crossed ones.  The tolerance is ten
    times the round-off measured.
    """
    differences = _gridded_beam_differences(tmp_path, "airy", 2.0)
    _emit_metrics("gridded_airy", differences)
    for method in PYUVSIM_SPLINE:
        assert differences[f"{method}_vs_{method}"] < 1e-13, differences
    assert differences["bilinear_vs_bicubic"] > 5e-3, differences
    assert differences["bicubic_vs_bilinear"] > 5e-3, differences


def test_a_full_efield_file_matches_pyuvsim_to_each_interpolation_bound(tmp_path):
    """Same spline, different components: the codes agree to the spline error.

    pyuvsim interpolates the stored (azimuth, zenith-angle) components; RadioSim
    interpolates them turned back by the azimuth, ``K = J R(az)^T``, and turns
    the result forward again.  At a node the two agree; between nodes each
    reading errs by its own interpolation bound, so neither code is the
    reference for the other.  The field is pyuvdata's ``ShortDipoleBeam``,
    which pyuvsim also evaluates analytically, and that is the reference.

    Bounds, per voltage at a 5 degree step ``h``: a linear interpolant errs by
    ``h**2 |f2| / 8`` and a cubic spline by ``5 h**4 |f4| / 384`` per axis,
    ``fn`` the n-th derivative.  Along the zenith angle ``|fn| <= 1``.  Along
    azimuth the stored components vary as ``cos(az)`` (``|fn| <= 1``) and the
    turned-back ones as ``cos(2 az) (1 - cos za) / 2`` (``|fn| <= 2**n 0.463``
    down to the lowest source, 86 degrees from the zenith).  A visibility is a
    product of two voltages, so twice the larger sum: 5.4e-3 for bilinear and
    1.3e-5 for bicubic, the tolerances against the analytic cube; the
    difference between the codes is held to twice that.

    Measured 2026-12-23 on macOS arm64 against the analytic cube: RadioSim
    2.0e-3 (bilinear) and 1.1e-6 (bicubic), pyuvsim 1.8e-3 and 6.5e-7; between
    the codes 1.5e-3 and 8.3e-7.  At a 2.5 degree step: RadioSim 3.7e-4 and
    5.9e-8, pyuvsim 4.5e-4 and 3.8e-8, between them 3.5e-4 and 3.5e-8.  Neither
    basis is the more accurate everywhere: the stored components turn once per
    turn of azimuth, which costs most next to the zenith, and the turned-back
    ones vary twice per turn with an amplitude growing toward the horizon.
    """
    differences = _gridded_beam_differences(tmp_path, "dipoles", 5.0)
    _emit_metrics("gridded_dipoles", differences)
    bound = {"bilinear": 5.4e-3, "bicubic": 1.3e-5}
    for method, tolerance in bound.items():
        assert differences[f"radiosim_{method}_vs_analytic"] < tolerance, differences
        assert differences[f"pyuvsim_{method}_vs_analytic"] < tolerance, differences
        assert differences[f"{method}_vs_{method}"] < 2.0 * tolerance, differences
    assert differences["bicubic_vs_bicubic"] < differences["bilinear_vs_bilinear"] / 100


def _hera_file_with_the_zenith_rule(source: Path, path: Path) -> Path:
    """Write a copy whose ``za = 0`` row is its de-spun azimuth mean.

    This is the replacement ``zenith_row_tolerance`` makes in RadioSim's private
    copy (``core/beam/fits.py``), applied to the stored file before pyuvsim's
    own peak normalization, the order RadioSim uses.
    """
    from pyuvdata import UVBeam

    beam = UVBeam.from_file(str(source))
    azimuth = beam.axis1_array
    cosine, sine = np.cos(azimuth), np.sin(azimuth)
    data = beam.data_array
    along_azimuth = data[0, :, :, 0, :].copy()
    along_zenith = data[1, :, :, 0, :].copy()
    x = (-sine * along_azimuth + cosine * along_zenith).mean(-1, keepdims=True)
    y = (cosine * along_azimuth + sine * along_zenith).mean(-1, keepdims=True)
    data[0, :, :, 0, :] = -sine * x + cosine * y
    data[1, :, :, 0, :] = cosine * x + sine * y
    beam.write_beamfits(str(path), clobber=True)
    return path


def test_the_benchmark_hera_file_matches_pyuvsim_once_spline_and_zenith_agree(
    tmp_path, monkeypatch
):
    """The 1e-4 of the December benchmark, taken apart on its own file.

    ``HERA_NicCST.beamfits`` ships with pyuvsim: a complex full-efield CST
    export on a 1 degree grid with ``data_normalization = 'physical'``.
    RadioSim reads it as the benchmark did, with ``file_normalization:
    physical`` and ``zenith_row_tolerance: 0.001``, and pyuvsim (which reads
    the stored phases as ``exp(-i omega t)``) under the same spline degree, on
    the file's own channels.

    Measured 2026-12-23 on macOS arm64, as a fraction of the largest
    visibility: bilinear 1.7e-4 against the stock file and 5.5e-5 once pyuvsim's
    copy has RadioSim's zenith row; bicubic 1.05e-4 against the stock file and
    8.0e-7 with the zenith row shared.  The two readings differ from each other
    by 5.6e-3 in either code.  So under bicubic what is left is the zenith row
    alone; under bilinear the zenith row and the interpolation basis both
    contribute, and the bicubic spline reduces the basis part by two orders.
    The tolerances are ten times the shared-row values measured; the controls
    hold the two effects apart.
    """
    from astropy.utils import iers
    from pyuvsim.data import DATA_PATH

    assert pyuvsim.__version__ == REFERENCE_PYUVSIM_VERSION
    stock = Path(DATA_PATH) / "HERA_NicCST.beamfits"
    shared_row = _hera_file_with_the_zenith_rule(stock, tmp_path / "shared.beamfits")
    monkeypatch.setattr(
        sys.modules[__name__], "FREQUENCIES_HZ", (1.15e8, 1.30e8, 1.45e8)
    )
    iers_table = iers.IERS_A.open(iers.IERS_A_FILE)
    with (
        iers.conf.set_temp("auto_download", False),
        iers.earth_orientation_table.set(iers_table),
    ):
        skyh5 = tmp_path / "sky.skyh5"
        sky = _write_sky(
            skyh5,
            iquv_by_source=tuple((f, 0.0, 0.0, 0.0) for f in GRIDDED_BEAM_FLUX_JY),
            ra_deg=GRIDDED_BEAM_RA_DEG,
            dec_deg=GRIDDED_BEAM_DEC_DEG,
        )
        layout = _write_layout(tmp_path / "array.txt")
        ours = {}
        theirs = {}
        for method, spline in PYUVSIM_SPLINE.items():
            result = _run_radiosim(
                array=layout,
                beamfits=None,
                skyh5=skyh5,
                jones=None,
                beams={
                    "mode": "shared_fits",
                    "beam": {
                        "kind": "fits",
                        "path": str(stock),
                        "angular_interpolation": method,
                        "normalization": "uvbeam_peak_common_v1",
                        "file_normalization": "physical",
                        "zenith_row_tolerance": 0.001,
                        "frequency_interpolation": "linear",
                        "time_convention": "exp_minus_i_omega_t",
                    },
                },
                output=tmp_path / f"out-{method}",
            )
            assert np.allclose(result.frequencies_hz, FREQUENCIES_HZ, rtol=0, atol=0)
            ours[method] = _unprojected(result)
            for name, path in (("stock", stock), ("shared", shared_row)):
                theirs[method, name] = _pyuvsim_cube(
                    result, path, sky, spline_interp_opts=spline
                )

    def relative(cube: np.ndarray, reference: np.ndarray) -> float:
        return float(np.max(np.abs(cube - reference)) / np.max(np.abs(reference)))

    metrics = {
        f"{method}_{name}": relative(ours[method], theirs[method, name])
        for method in PYUVSIM_SPLINE
        for name in ("stock", "shared")
    }
    metrics["radiosim_bilinear_vs_bicubic"] = relative(
        ours["bilinear"], ours["bicubic"]
    )
    _emit_metrics("hera_niccst", metrics)
    assert metrics["bicubic_shared"] < 8e-6, metrics
    assert metrics["bilinear_shared"] < 5.5e-4, metrics
    assert metrics["bicubic_stock"] > 10.0 * metrics["bicubic_shared"], metrics
    assert metrics["bilinear_shared"] > 10.0 * metrics["bicubic_shared"], metrics
    assert metrics["radiosim_bilinear_vs_bicubic"] > 1e-3, metrics
